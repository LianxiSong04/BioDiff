"""Stage 0 of the DPS-imaging plan: the concentration gate (free, no retrain).

    uv run python scripts/04a_concentration_gate.py --config configs/phase1.yaml --amp

Phase 1b settled that the prior's failure is location *selection*, not a failure
to represent focality: told where, the model puts a crisp patch there. Imaging,
though, gets no location -- the data carries it (sLORETA localizes to 0.0mm), so
the prior only has to be *willing to concentrate* rather than hedge. The diffuse
Phase-1 prior is not: it spreads half its power over 116 parcels where the NMM
uses ~44 (max/median parcel power 7.9 against the simulator's 41.0).

`sigma_max` is a *sampling* parameter, not a trained one. The Karras schedule
starts the reverse process at `sigma_max` and steps down; the model, trained with
log-normal noise centred at exp(-1.2)=0.30 and effectively unseen past ~10, spends
the top of the default schedule (80) in a regime it never learned. The Stage-0
hypothesis is that those wasted high-sigma steps are where the sampler settles
into the diffuse layout it cannot later escape -- so starting the schedule nearer
the data's real scale (sigma_data = 1) might let it commit to focal structure
using only the noise band it actually knows.

This is the cheapest possible test of that: pure sampling on the *existing*
checkpoint, no retrain. It gates everything downstream -- tuning DPS against a
prior that cannot express focal modes is the exact mistake 1b already paid for,
run forward. Only a setting whose unconditional samples approach the real target
(~41 / ~44 parcels) earns a DPS run.

Reading the numbers: `max_over_median_power` alone is ambiguous, the same trap as
the 1b trajectory. Lowering `sigma_max` too far starves the sampler of the noise
it needs to seed any structure, collapsing every parcel toward the denoiser's
low-sigma fixed point -- which can *raise* the ratio while the source is really
just going quiet. So absolute peak and median parcel power (nA*m)^2 are logged
next to the ratio; a genuine concentration keeps the peak near real (~334) while
the median falls, a collapse drops both.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.evaluation.realism import focality  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.generate import sample_sources  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("gate")

# Directional, against the Phase-1 baseline -- the same convention as the 1b
# decision table. A setting "passes" if it recovers at least half the gap from
# the diffuse baseline to the real target on the concentration ratio *and* does
# not do so by collapsing amplitude (peak power stays within a factor of the
# real peak rather than going quiet).
GATE_RECOVERY = 0.5
GATE_MIN_PEAK_FRACTION = 0.3  # peak parcel power must stay >= 0.3x real to count


def _power_stats(s: np.ndarray) -> dict:
    """Absolute per-parcel power, median over windows -- the amplitude context
    the concentration ratio cannot supply on its own."""
    power = (s.astype(np.float64) ** 2).mean(axis=-1)  # (n_win, P)
    return {
        "peak_power_nAm2": float(np.median(power.max(axis=1))),
        "median_power_nAm2": float(np.median(np.median(power, axis=1))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=256, help="samples per sigma_max setting")
    ap.add_argument("--batch", type=int, default=16, help="sampling batch (no grad, so larger than training)")
    ap.add_argument(
        "--sigma-max", type=float, nargs="*",
        default=[80.0, 40.0, 20.0, 10.0, 5.0, 3.0, 1.5],
        help="sampling sigma_max grid; 80 is the untouched baseline",
    )
    ap.add_argument("--amp", action="store_true", help="bf16 network while sampling (~agrees to 0.2%% on focality)")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config) if args.config else Config()
    device = cfg.train.device
    # A conditional model (trained with conditioning dropout) is allowed: this
    # samples its *unconditional* arm (cond=None), which is exactly the prior the
    # imaging track cares about. For phase2_concentrate that arm and the
    # generation-facing conditional arm share weights, so one checkpoint answers
    # both -- the point of the unified retrain.
    if cfg.condition.kind != "none":
        log.info(
            "config is conditional (kind=%r); sampling the UNCONDITIONAL arm (cond=None)",
            cfg.condition.kind,
        )

    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    ckpt = Path(args.ckpt) if args.ckpt else cfg.run_dir / "ckpt.pt"
    if not ckpt.exists():
        raise SystemExit(f"no checkpoint at {ckpt} -- run scripts/02_train.py first")
    denoiser, normalizer, _ = load_checkpoint(ckpt, fwd, device=device)
    log.info("loaded %s (scale %.4f nA*m)", ckpt, normalizer.scale)

    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))

    # --- the real target the gate is measured against --------------------
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_real = f["s"][: args.n]
    real_f = focality(s_real)
    real_p = _power_stats(s_real)
    real_ratio = real_f["max_over_median_power"]
    log.info(
        "REAL target: max/median %.2f | parcels@50%% %.1f | peak %.1f median %.3f (nA*m)^2",
        real_ratio, real_f["parcels_holding_half_power"],
        real_p["peak_power_nAm2"], real_p["median_power_nAm2"],
    )

    report: dict = {
        "checkpoint": str(ckpt),
        "n_samples": args.n,
        "amp": args.amp,
        "real": {**real_f, **real_p},
        "gate": {"recovery": GATE_RECOVERY, "min_peak_fraction": GATE_MIN_PEAK_FRACTION},
        "settings": [],
    }

    baseline_ratio: float | None = None
    log.info("=" * 72)
    for sm in args.sigma_max:
        cfg.diffusion.sigma_max = sm
        t0 = time.time()
        s = sample_sources(
            denoiser, normalizer, cfg, args.n, fwd.n_parcels, n_times,
            device=device, seed=cfg.seed + 7, batch_size=args.batch, amp=args.amp,
        )
        dt = time.time() - t0
        f = focality(s)
        p = _power_stats(s)
        ratio = f["max_over_median_power"]
        if baseline_ratio is None:
            baseline_ratio = ratio  # first setting is sigma_max=80 by convention

        span = real_ratio - baseline_ratio
        recovery = (ratio - baseline_ratio) / span if abs(span) > 1e-9 else float("nan")
        peak_frac = p["peak_power_nAm2"] / max(real_p["peak_power_nAm2"], 1e-30)
        passed = recovery >= GATE_RECOVERY and peak_frac >= GATE_MIN_PEAK_FRACTION

        row = {
            "sigma_max": sm,
            **f,
            **p,
            "recovery_fraction": recovery,
            "peak_fraction_of_real": peak_frac,
            "passes_gate": bool(passed),
            "seconds": dt,
        }
        report["settings"].append(row)
        log.info(
            "sigma_max %6.1f | max/median %6.2f (recov %+5.0f%%) | parcels@50%% %6.1f | "
            "peak %6.1f (%.2fx real) median %.3f | %s | %.0fs",
            sm, ratio, recovery * 100, f["parcels_holding_half_power"],
            p["peak_power_nAm2"], peak_frac, p["median_power_nAm2"],
            "PASS" if passed else "----", dt,
        )

    passing = [r for r in report["settings"] if r["passes_gate"]]
    log.info("=" * 72)
    if passing:
        best = max(passing, key=lambda r: r["recovery_fraction"])
        report["decision"] = {
            "gate_passed": True,
            "best_sigma_max": best["sigma_max"],
            "reading": (
                f"Stage 0 clears the gate at sigma_max={best['sigma_max']:g} "
                f"(recovery {best['recovery_fraction']:.0%}, peak {best['peak_fraction_of_real']:.2f}x real). "
                "A sampling-only change concentrates the prior -- no retrain needed; "
                "proceed to DPS re-tune at this sigma_max."
            ),
        }
    else:
        best = max(report["settings"], key=lambda r: r["recovery_fraction"])
        report["decision"] = {
            "gate_passed": False,
            "best_sigma_max": best["sigma_max"],
            "reading": (
                f"No sampling-only sigma_max clears the gate (best: sigma_max={best['sigma_max']:g}, "
                f"recovery {best['recovery_fraction']:.0%}). Concentration is not reachable by "
                "restarting the schedule lower; escalate to Stage 1 (raise p_mean so training "
                "covers the commitment band) or Stage 2 (focality-level CFG)."
            ),
        }
    log.info("DECISION: %s", report["decision"]["reading"])
    log.info("=" * 72)

    out = Path(args.out) if args.out else cfg.run_dir / "concentration_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
