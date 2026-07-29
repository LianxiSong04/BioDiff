"""Fix the eval set: localization with bootstrap CIs on >=100 emitting windows.

    uv run python scripts/04b_localization_ci.py --config configs/phase1.yaml --n 400

Every Phase-1/1b localization number rests on n=15 emitting windows -- too few
for a CI on AUC or dispersion, and the plan's named weak point. The fix needs no
new simulation: the test split already holds 512 windows, and at the ~31% ignition
rate that is ~160 with an emitting source. This script scores the *linear*
baselines (oracle / chance / MNE / sLORETA) on that expanded, `effective_active_mask`
set with percentile bootstrap CIs, so the bar DPS must clear finally has error
bars.

DPS is gated behind `--with-dps` and left off by default: running it against the
diffuse prior would just reproduce the known chance-level result at real cost, and
against a concentrating prior it belongs in the tuned sweep (04c), not here. What
this script settles is the *reference* -- sLORETA's median peak, p90 tail, and
dispersion with CIs -- which is the same for every prior.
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

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.evaluation.localization import (  # noqa: E402
    bootstrap_localization,
    chance_level,
    effective_active_mask,
    evaluate_localization,
)
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.inverse import dps_sample, solve_mne, solve_sloreta  # noqa: E402
from biodiff.projection import make_pairs  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("locci")


def _fmt_ci(d: dict, key: str) -> str:
    c = d[key]
    return f"{c['point']:.3g} [{c['lo']:.3g}, {c['hi']:.3g}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=400, help="test windows to draw before the emit filter")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--with-dps", action="store_true", help="also run DPS (needs a concentrating prior to be worth it)")
    ap.add_argument("--sigma-max", type=float, default=None, help="override sampling sigma_max (for a Stage-0 winner)")
    ap.add_argument("--zeta", type=float, default=None, help="override DPS zeta")
    ap.add_argument("--dps-batch", type=int, default=8)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config) if args.config else Config()
    device = cfg.train.device
    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)

    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_true = f["s"][: args.n]
        mask_designed = f["active_mask"][: args.n].astype(bool)

    mask = effective_active_mask(s_true, mask_designed)
    keep = mask.any(axis=1)
    n_emit = int(keep.sum())
    log.info(
        "%d/%d windows have an emitting source (%d/%d designed-active parcels emit)",
        n_emit, args.n, int(mask.sum()), int(mask_designed.sum()),
    )
    if n_emit < 100:
        log.warning("only %d emitting windows -- raise --n for a tighter CI", n_emit)

    pairs = make_pairs(fwd, s_true, cfg.noise, np.random.default_rng(cfg.seed + 9))
    s_keep, mask_keep, x_keep = s_true[keep], mask[keep], pairs["x"][keep]

    report: dict = {"config": cfg.name, "n_emitting": n_emit, "n_drawn": args.n, "arms": {}}

    def score(name: str, s_est: np.ndarray) -> None:
        boot = bootstrap_localization(s_est, mask_keep, fwd, n_boot=args.n_boot, seed=cfg.seed)
        # Carry the one summary field the bootstrap does not produce, without
        # overwriting the {point, lo, hi} CI dicts that share the other keys.
        boot["peak_error_mm_mean"] = evaluate_localization(s_est, mask_keep, fwd)["peak_error_mm_mean"]
        report["arms"][name] = boot
        log.info(
            "  %-9s peak %s mm | p90 %s | AUC %s | disp %s mm | hit@20 %s",
            name,
            _fmt_ci(boot, "peak_error_mm_median"), _fmt_ci(boot, "peak_error_mm_p90"),
            _fmt_ci(boot, "detection_auc_mean"), _fmt_ci(boot, "spatial_dispersion_mm"),
            _fmt_ci(boot, "hit_rate_20mm"),
        )

    log.info("=" * 72)
    log.info("LINEAR BASELINES on %d emitting windows (bootstrap %d)", n_emit, args.n_boot)
    log.info("=" * 72)
    score("oracle", s_keep)
    report["arms"]["chance"] = chance_level(mask_keep, fwd, seed=cfg.seed)
    log.info("  chance    (point) AUC %.3f peak %.1f mm disp %.1f mm",
             report["arms"]["chance"]["detection_auc_mean"],
             report["arms"]["chance"]["peak_error_mm_median"],
             report["arms"]["chance"]["spatial_dispersion_mm"])
    score("mne", solve_mne(fwd, x_keep))
    score("sloreta", solve_sloreta(fwd, x_keep))

    if args.with_dps:
        ckpt = Path(args.ckpt) if args.ckpt else cfg.run_dir / "ckpt.pt"
        denoiser, normalizer, _ = load_checkpoint(ckpt, fwd, device=device)
        if args.sigma_max is not None:
            cfg.diffusion.sigma_max = args.sigma_max
        if args.zeta is not None:
            cfg.dps.zeta = args.zeta
        log.info("DPS: sigma_max=%.3g zeta=%.3g steps=%d", cfg.diffusion.sigma_max, cfg.dps.zeta, cfg.dps.num_steps)
        t0 = time.time()
        s_dps, resid = [], []
        for start in range(0, len(x_keep), args.dps_batch):
            xb = torch.tensor(x_keep[start : start + args.dps_batch], device=device, dtype=torch.float32)
            out = dps_sample(denoiser, fwd, normalizer, xb, cfg.dps, cfg.diffusion)
            s_dps.append(out["s"].float().cpu().numpy())
            resid.append(out["relative_residual"])
        s_dps = np.concatenate(s_dps, axis=0)
        log.info("  DPS %d windows in %.0f s (%.2f s/win)", len(x_keep), time.time() - t0, (time.time() - t0) / len(x_keep))
        score("dps", s_dps)
        report["arms"]["dps"]["relative_residual"] = float(np.mean(resid))
        report["dps_settings"] = {"sigma_max": cfg.diffusion.sigma_max, "zeta": cfg.dps.zeta, "num_steps": cfg.dps.num_steps}

    out = Path(args.out) if args.out else cfg.run_dir / "localization_ci.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
