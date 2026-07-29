"""Stage 0, extended: does *stochastic* sampling break the diffuse symmetry?

    uv run python scripts/04e_sampler_sweep.py --config configs/phase1.yaml --amp

The denoiser-vs-sigma probe (04d) localized the failure precisely. The denoiser
amplifies focal structure at sigma <= 10 (returns up to 196% of real focality) but
returns the diffuse marginal at sigma >= 20 -- and the latter is very likely
*correct*: at that noise level, given a focal-source-at-random-location prior, the
posterior mean genuinely is the diffuse average. So the deficit is not that the
denoiser cannot be focal; it is that the *reverse trajectory* never breaks the
symmetry in the commitment band sigma in [10, 20]. Deterministic Heun from
sigma_max=80, with a rho=7 schedule that spends almost all its steps below sigma=10,
crosses that band in one or two steps and sits at the symmetric diffuse fixed point
with no fluctuation to seed a mode.

Two sampler knobs address exactly that, and both are free (no retrain):

  * `s_churn` -- re-injects noise before each step (EDM's stochastic sampler).
    That is precisely the asymmetric fluctuation a deterministic solver lacks, and
    it is what lets the sigma<=10 amplifier catch a seed and commit.
  * `num_steps` -- resolves the [10, 20] band with more than a step or two, giving
    the instability room to grow instead of being stepped over.

If a (steps, churn) setting concentrates the prior, imaging needs no retrain at
all. If not, that is strong evidence the fix must change the *model* (Stage 1/2),
not the sampler -- and this rules the sampler out cheaply first.

Absolute peak power is logged next to the ratio for the same reason as 04a: a
rising max/median means nothing if the source is going quiet.
"""

from __future__ import annotations

import argparse
import itertools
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

log = logging.getLogger("swp")


def _power_stats(s: np.ndarray) -> dict:
    power = (s.astype(np.float64) ** 2).mean(axis=-1)
    return {
        "peak_power_nAm2": float(np.median(power.max(axis=1))),
        "median_power_nAm2": float(np.median(np.median(power, axis=1))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--num-steps", type=int, nargs="*", default=[64, 256])
    ap.add_argument("--s-churn", type=float, nargs="*", default=[0.0, 80.0])
    ap.add_argument("--sigma-max", type=float, default=None, help="optional sigma_max override")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config) if args.config else Config()
    device = cfg.train.device
    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    ckpt = Path(args.ckpt) if args.ckpt else cfg.run_dir / "ckpt.pt"
    denoiser, normalizer, _ = load_checkpoint(ckpt, fwd, device=device)
    log.info("loaded %s (scale %.4f nA*m)", ckpt, normalizer.scale)
    if args.sigma_max is not None:
        cfg.diffusion.sigma_max = args.sigma_max

    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_real = f["s"][: args.n]
    real_f = focality(s_real)
    real_p = _power_stats(s_real)
    log.info("REAL target: max/median %.2f | parcels@50%% %.1f | peak %.1f",
             real_f["max_over_median_power"], real_f["parcels_holding_half_power"], real_p["peak_power_nAm2"])

    report: dict = {
        "checkpoint": str(ckpt), "n": args.n, "sigma_max": cfg.diffusion.sigma_max,
        "real": {**real_f, **real_p}, "settings": [],
    }
    log.info("=" * 72)
    for steps, churn in itertools.product(args.num_steps, args.s_churn):
        cfg.diffusion.num_steps = steps
        cfg.diffusion.s_churn = churn
        t0 = time.time()
        s = sample_sources(
            denoiser, normalizer, cfg, args.n, fwd.n_parcels, n_times,
            device=device, seed=cfg.seed + 7, batch_size=args.batch,
            num_steps=steps, amp=args.amp,
        )
        dt = time.time() - t0
        f = focality(s)
        p = _power_stats(s)
        baseline = 7.9  # the deterministic 64-step max/median, from 04a
        recov = (f["max_over_median_power"] - baseline) / (real_f["max_over_median_power"] - baseline)
        row = {"num_steps": steps, "s_churn": churn, **f, **p, "recovery_vs_baseline": recov, "seconds": dt}
        report["settings"].append(row)
        log.info(
            "steps %4d churn %5.1f | max/median %6.2f (recov %+5.0f%%) | parcels@50%% %6.1f | "
            "peak %6.1f (%.2fx real) | %.0fs",
            steps, churn, f["max_over_median_power"], 100 * recov, f["parcels_holding_half_power"],
            p["peak_power_nAm2"], p["peak_power_nAm2"] / max(real_p["peak_power_nAm2"], 1e-9), dt,
        )

    best = max(report["settings"], key=lambda r: r["max_over_median_power"])
    report["best"] = best
    log.info("=" * 72)
    log.info(
        "best: steps=%d churn=%.0f -> max/median %.2f (%.0f%% of real). %s",
        best["num_steps"], best["s_churn"], best["max_over_median_power"],
        100 * best["max_over_median_power"] / real_f["max_over_median_power"],
        "Sampler can concentrate -- no retrain needed." if best["max_over_median_power"] >= 0.5 * real_f["max_over_median_power"]
        else "Sampler alone does not concentrate -- the fix must be in the model (Stage 1/2).",
    )

    out = Path(args.out) if args.out else cfg.run_dir / "sampler_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
