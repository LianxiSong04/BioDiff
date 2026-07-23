"""The location-conditioning diagnostic.

    uv run python scripts/03b_loccond_eval.py --config configs/phase1_loccond.yaml

Phase 1 left one question unresolved. The prior generates *diffuse* sources
(max/median parcel power 6.3 against the simulator's 41.0, spreading half their
power over 126 parcels where the NMM uses 44), and that -- not the guidance
plumbing -- is why DPS localizes near chance. But the same network reconstructs a
focal source almost exactly when handed a noisy one (rel_err 0.001), so it can
clearly *represent* focality. It just never *creates* it from noise.

This script decides between two explanations by giving the model the location and
seeing what changes:

  A  focal at the conditioned location  -> pure location-selection failure.
                                           Keep the unconditional prior; fix it
                                           with CFG and the sigma schedule.
  B  focal, but somewhere else          -> the conditioning signal is being
                                           under-used; fix the encoding.
  C  still diffuse                      -> creation is blocked even when told
                                           where. Not selection: attack the loss
                                           geometry or the architecture.

The unconditional arm is this model with the condition dropped, *not* the
separately-trained Phase 1 prior. Conditioning dropout during training makes one
set of weights serve both roles, which removes the "different run" confound from
the only comparison that matters here.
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

from biodiff.condition_eval import (  # noqa: E402
    decide_outcome,
    sample_targets,
    trajectory_focality,
)
from biodiff.conditioning import build_conditioner, geodesic_distance_mm  # noqa: E402
from biodiff.config import Config, load_config  # noqa: E402
from biodiff.evaluation.localization import (  # noqa: E402
    location_accuracy,
    location_accuracy_chance,
)
from biodiff.evaluation.realism import evaluate_realism, focality  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.generate import sample_sources  # noqa: E402
from biodiff.projection import make_pairs  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("loccond")


def _fmt(d: dict) -> str:
    return " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=256, help="samples for the primary arms")
    ap.add_argument(
        "--cfg-n", type=int, default=None,
        help="samples for the guidance>1 arms (default: same as --n). Those arms cost "
             "two network calls per step, and they are the bonus sweep rather than the "
             "primary three-way comparison, so they can run smaller.",
    )
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument(
        "--guidance", type=float, nargs="*", default=[1.0, 2.0, 4.0],
        help="classifier-free guidance weights to sweep",
    )
    ap.add_argument("--traj-n", type=int, default=8, help="windows for the trajectory log")
    ap.add_argument(
        "--amp", action="store_true",
        help="run the network in bf16 while sampling (~3x faster); "
             "validate with scripts/check_amp_sampling.py first",
    )
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    cfg = load_config(args.config) if args.config else Config()
    device = cfg.train.device
    if cfg.condition.kind != "location":
        raise SystemExit(
            f"config {args.config} has condition.kind={cfg.condition.kind!r}; "
            "this diagnostic needs a location-conditioned run"
        )

    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    ckpt = Path(args.ckpt) if args.ckpt else cfg.run_dir / "ckpt.pt"
    if not ckpt.exists():
        raise SystemExit(f"no checkpoint at {ckpt} -- run scripts/02_train.py first")
    denoiser, normalizer, _ = load_checkpoint(ckpt, fwd, device=device)
    log.info("loaded %s (scale %.4f nA*m)", ckpt, normalizer.scale)

    conditioner = build_conditioner(cfg, fwd, device=device)
    geo = geodesic_distance_mm(fwd.adjacency, fwd.centroids)
    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))

    # --- targets, drawn from real ignited patches -------------------------
    # Not synthetic single parcels: the conditioning distribution has to match
    # what the model saw in training, or a null result is uninterpretable.
    test_h5 = cfg.paths.data_dir / "sources-test.h5"
    targets = sample_targets(test_h5, cfg, args.n, seed=cfg.seed + 11)
    target_mask = targets["mask"]
    cond = conditioner(torch.from_numpy(target_mask).to(device))
    log.info(
        "%d targets from ignited patches: %.1f parcels each (median), drawn from %d test windows",
        args.n, float(np.median(target_mask.sum(1))), targets["n_source_windows"],
    )

    # --- the real NMM reference ------------------------------------------
    with h5py.File(test_h5, "r") as f:
        s_real = f["s"][: args.n]
    real_focality = focality(s_real)
    real_pairs = make_pairs(fwd, s_real, cfg.noise, np.random.default_rng(cfg.seed + 8))

    report: dict = {
        "checkpoint": str(ckpt),
        "config": cfg.name,
        "n_samples": args.n,
        "condition": {
            "kind": cfg.condition.kind,
            "encoding": cfg.condition.encoding,
            "sigma_geo_mm": cfg.condition.sigma_geo_mm,
            "dropout": cfg.condition.dropout,
            "injection": "input_plane + per_parcel_film",
            "use_effective_mask": cfg.condition.use_effective_mask,
        },
        "real": {"focality": real_focality},
        "chance": {
            "location": location_accuracy_chance(target_mask, geo, seed=cfg.seed)
        },
        "arms": {},
    }

    # The separately-trained Phase 1 prior, for context only -- it is *not* the
    # control. The unconditional arm below is the control, because it shares
    # weights with the conditional one. But the two unconditional numbers are
    # not the same object either: with 15% conditioning dropout this model saw
    # the unconditional task a fraction as often as the baseline did, so a
    # weaker unconditional arm here is expected and must not be read as the
    # conditioning having damaged the prior.
    baseline = cfg.paths.runs_dir / "phase1" / "report.json"
    if baseline.exists():
        with open(baseline) as f:
            b = json.load(f).get("realism", {})
        report["baseline_phase1"] = {
            k.replace("focality_", "").replace("_gen", ""): v
            for k, v in b.items()
            if k.startswith("focality_") and k.endswith("_gen")
        }
        log.info("phase 1 baseline focality (context): %s", _fmt(report["baseline_phase1"]))

    def run_arm(name: str, arm_cond, guidance: float, n: int) -> dict:
        log.info("-" * 72)
        log.info("arm %s (guidance=%.1f, n=%d)", name, guidance, n)
        t0 = time.time()
        s = sample_sources(
            denoiser, normalizer, cfg, n, fwd.n_parcels, n_times,
            device=device, seed=cfg.seed + 7, batch_size=args.batch,
            cond=None if arm_cond is None else arm_cond[:n],
            guidance=guidance, amp=args.amp,
        )
        dt = time.time() - t0
        arm = {"focality": focality(s), "guidance": guidance, "seconds": dt, "n": n}
        if arm_cond is not None:
            arm["location"] = location_accuracy(s, target_mask[:n], geo)
        # Realism is scored on every arm, not just the baseline: raising the
        # guidance weight can manufacture focality by making samples spikier
        # than any real source, and focality alone would score that as success.
        pairs = make_pairs(fwd, s, cfg.noise, np.random.default_rng(cfg.seed + 8))
        arm["realism"] = evaluate_realism(
            pairs["x"], real_pairs["x"][:n], cfg.simulate.fs
        )
        log.info("  %.1f s | focality %s", dt, _fmt(arm["focality"]))
        if "location" in arm:
            log.info("  location %s", _fmt(arm["location"]))
        log.info(
            "  realism  lsd=%.3f slope=%.2f/%.2f mmd=%.4f (null %.4f)",
            arm["realism"]["log_spectral_distance"],
            arm["realism"]["spectral_slope_gen"], arm["realism"]["spectral_slope_real"],
            arm["realism"]["mmd"], arm["realism"]["mmd_null"],
        )
        return arm

    log.info("=" * 72)
    log.info("THREE-WAY FOCALITY  (real target: %s)", _fmt(real_focality))
    log.info("=" * 72)

    cfg_n = args.cfg_n or args.n
    report["arms"]["unconditional"] = run_arm("unconditional", None, 1.0, args.n)
    for w in args.guidance:
        # w=1 is part of the primary comparison and gets the full sample count;
        # the sharpened arms are the bonus sweep.
        n_w = args.n if w == 1.0 else cfg_n
        report["arms"][f"conditional_w{w:g}"] = run_arm(f"conditional_w{w:g}", cond, w, n_w)

    # --- trajectory instrumentation ---------------------------------------
    # Near-free while the sampler is already open, and it feeds the other
    # standing question: at which sigma does the unconditional sampler commit to
    # the diffuse layout it cannot later escape?
    log.info("=" * 72)
    log.info("TRAJECTORY FOCALITY vs sigma")
    log.info("=" * 72)
    report["trajectory"] = {
        "unconditional": trajectory_focality(
            denoiser, normalizer, cfg, fwd.n_parcels, n_times,
            n=args.traj_n, device=device, cond=None, seed=cfg.seed + 13, amp=args.amp,
        ),
        "conditional": trajectory_focality(
            denoiser, normalizer, cfg, fwd.n_parcels, n_times,
            n=args.traj_n, device=device, cond=cond[: args.traj_n], seed=cfg.seed + 13,
            amp=args.amp,
        ),
    }
    for k, tr in report["trajectory"].items():
        log.info("  %s", k)
        for row in tr:
            log.info(
                "    sigma %8.3f  max/median %7.2f  parcels@50%% %6.1f",
                row["sigma"], row["max_over_median_power"], row["parcels_holding_half_power"],
            )

    # --- the decision table -----------------------------------------------
    report["decision"] = decide_outcome(report)
    log.info("=" * 72)
    log.info("DECISION: outcome %s", report["decision"]["outcome"])
    log.info("%s", report["decision"]["rationale"])
    log.info("next action: %s", report["decision"]["next_action"])
    log.info("=" * 72)

    out = Path(args.out) if args.out else cfg.run_dir / "loccond_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
