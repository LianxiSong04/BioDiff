"""Stage 3: the Phase 1 validation.

    uv run python scripts/03_evaluate.py --config configs/phase1.yaml

Answers the two questions Phase 1 exists to answer:

1. Is generated scalp EEG distributionally realistic (vs held-out simulation)?
2. Does DPS inversion recover known sources -- and does it beat the classical
   linear inverses that already exist?

Both are also run under a *different* head model than generation used, which is
the guard against inversion crime.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import Config, ForwardConfig, load_config  # noqa: E402
from biodiff.evaluation.localization import (  # noqa: E402
    chance_level,
    effective_active_mask,
    evaluate_localization,
)
from biodiff.evaluation.realism import evaluate_realism, focality  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.generate import generate_pairs  # noqa: E402
from biodiff.inverse import dps_sample, solve_mne, solve_sloreta  # noqa: E402
from biodiff.projection import make_pairs  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("evaluate")


def _fmt(d: dict) -> str:
    return " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())


def run_realism(denoiser, fwd, normalizer, cfg, n: int, device: str) -> dict:
    """Generated scalp EEG vs held-out simulated scalp EEG."""
    log.info("generating %d windows from the prior...", n)
    t0 = time.time()
    gen = generate_pairs(denoiser, fwd, normalizer, cfg, n, device=device, seed=cfg.seed + 7)
    log.info("  generated in %.1f s", time.time() - t0)

    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_real = f["s"][:n]
    real = make_pairs(fwd, s_real, cfg.noise, np.random.default_rng(cfg.seed + 8))

    m = evaluate_realism(gen["x"], real["x"], cfg.simulate.fs)
    m["source_std_gen"] = float(np.median(gen["s"].std(-1)))
    m["source_std_real"] = float(np.median(real["s"].std(-1)))
    # Source-space focality. Kept prominent because it is the one metric that
    # caught the prior generating diffuse sources while every scalp-space number
    # looked healthy -- and it is diffuseness, not the guidance, that decides
    # whether DPS can localize anything.
    for k, v in focality(gen["s"]).items():
        m[f"focality_{k}_gen"] = v
    for k, v in focality(real["s"]).items():
        m[f"focality_{k}_real"] = v
    return m


def run_inversion(
    denoiser, fwd_gen, fwd_inv, normalizer, cfg, n: int, device: str, batch: int
) -> dict:
    """DPS source imaging vs linear baselines.

    `fwd_gen` makes the data; `fwd_inv` is what every solver is *told* the head
    is. Passing a different `fwd_inv` is the cross-head-model test.
    """
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_true = f["s"][:n]
        mask_designed = f["active_mask"][:n].astype(bool)

    pairs = make_pairs(fwd_gen, s_true, cfg.noise, np.random.default_rng(cfg.seed + 9))
    mask = effective_active_mask(s_true, mask_designed)
    keep = mask.any(axis=1)  # drop windows whose source never ignites
    log.info(
        "  %d/%d windows have an emitting source; %d/%d designed-active parcels emit",
        int(keep.sum()), n, int(mask.sum()), int(mask_designed.sum()),
    )

    results: dict[str, dict] = {}
    results["oracle"] = evaluate_localization(s_true[keep], mask[keep], fwd_inv)
    results["chance"] = chance_level(mask[keep], fwd_inv, seed=cfg.seed)
    for name, fn in [("mne", solve_mne), ("sloreta", solve_sloreta)]:
        results[name] = evaluate_localization(fn(fwd_inv, pairs["x"])[keep], mask[keep], fwd_inv)

    log.info("  running DPS (%d steps) on %d windows...", cfg.dps.num_steps, n)
    t0 = time.time()
    s_dps = []
    resid = []
    for start in range(0, n, batch):
        xb = torch.tensor(
            pairs["x"][start : start + batch], device=device, dtype=torch.float32
        )
        out = dps_sample(denoiser, fwd_inv, normalizer, xb, cfg.dps, cfg.diffusion)
        s_dps.append(out["s"].float().cpu().numpy())
        resid.append(out["relative_residual"])
    s_dps = np.concatenate(s_dps, axis=0)
    log.info("  DPS done in %.1f s (%.2f s/window)", time.time() - t0, (time.time() - t0) / n)

    results["dps"] = evaluate_localization(s_dps[keep], mask[keep], fwd_inv)
    results["dps"]["relative_residual"] = float(np.mean(resid))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n-realism", type=int, default=64)
    ap.add_argument("--n-inversion", type=int, default=48)
    ap.add_argument("--dps-batch", type=int, default=8)
    ap.add_argument("--skip-mismatch", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config) if args.config else Config()
    if args.name:
        cfg.name = args.name
    device = cfg.train.device

    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    ckpt = Path(args.ckpt) if args.ckpt else cfg.run_dir / "ckpt.pt"
    if not ckpt.exists():
        raise SystemExit(f"no checkpoint at {ckpt} -- run scripts/02_train.py first")
    denoiser, normalizer, ckpt_cfg = load_checkpoint(ckpt, fwd, device=device)
    log.info("loaded checkpoint %s (scale %.4f)", ckpt, normalizer.scale)

    report: dict = {"checkpoint": str(ckpt), "config": cfg.name}

    log.info("=" * 72)
    log.info("1. DISTRIBUTIONAL REALISM  (generated vs held-out simulation)")
    log.info("=" * 72)
    report["realism"] = run_realism(denoiser, fwd, normalizer, cfg, args.n_realism, device)
    log.info("  %s", _fmt(report["realism"]))

    log.info("=" * 72)
    log.info("2. SOURCE RECOVERY  (matched head model)")
    log.info("=" * 72)
    report["inversion_matched"] = run_inversion(
        denoiser, fwd, fwd, normalizer, cfg, args.n_inversion, device, args.dps_batch
    )
    for k, v in report["inversion_matched"].items():
        log.info("  %-8s %s", k, _fmt(v))

    if not args.skip_mismatch:
        log.info("=" * 72)
        log.info("3. CROSS-HEAD-MODEL  (generate with default L, invert with mismatched L)")
        log.info("=" * 72)
        mm_cfg = ForwardConfig(**{**cfg.forward.__dict__, "variant": "mismatch"})
        fwd_mm = load_or_build(mm_cfg, cfg.paths.cache_dir)
        report["inversion_mismatch"] = run_inversion(
            denoiser, fwd, fwd_mm, normalizer, cfg, args.n_inversion, device, args.dps_batch
        )
        for k, v in report["inversion_mismatch"].items():
            log.info("  %-8s %s", k, _fmt(v))

    out = cfg.run_dir / "report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
