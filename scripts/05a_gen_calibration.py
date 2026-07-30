"""G0 of the generation track: calibrate the conditional generator before scaling.

    uv run python scripts/05a_gen_calibration.py --config configs/phase1_loccond.yaml --amp

The 1b diagnostic showed controlled focal generation works (peak lands in the
conditioned patch 98.8% of the time). Two things must be calibrated against *real*
before a corpus is worth generating, and both are distribution questions, not
median questions -- the recurring trap is hitting the median while overlapping the
real distribution poorly:

  1. **Focality distribution.** The generated max/median-power and parcels@50%
     distributions must overlap real, not just share a median. Too low a guidance
     `w` leaves them diffuse; too high over-sharpens past real.
  2. **Background excess, jointly with the peak.** 1b measured the conditioned
     peak at ~83% of real but background ~32% high. Raising `w` suppresses
     background but over-sharpens the peak, so this is a *joint* calibration: find
     the `w` that matches BOTH peak focality and background level to real. Reading
     max/median alone cannot see this -- it rises whether the peak sharpens or the
     background collapses -- which is why absolute peak and background power are
     tracked separately (the amplitude confound carried from the imaging work).

Gate: proceed to G1 only when the focality distribution overlaps real and
background sits within a few percent. Otherwise the corpus bakes in a known defect.

Conditioning targets are drawn from real ignited patches (not synthetic single
parcels), matching the distribution the model trained on.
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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.condition_eval import sample_targets  # noqa: E402
from biodiff.conditioning import build_conditioner  # noqa: E402
from biodiff.config import Config, load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import focality_per_window  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.generate import sample_sources  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("g0")


def overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int = 40) -> float:
    """Histogram overlap of two 1-D samples in [0, 1]: 1 = identical, 0 = disjoint.

    The natural read of "does the generated distribution overlap real" -- the
    integral of the pointwise minimum of the two densities, which is exactly the
    fraction of probability mass they share. Both are binned on a shared range so
    the comparison is like-for-like.
    """
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi <= lo:
        return 1.0
    edges = np.linspace(lo, hi, bins + 1)
    da, _ = np.histogram(a, bins=edges, density=True)
    db, _ = np.histogram(b, bins=edges, density=True)
    width = edges[1] - edges[0]
    return float(np.minimum(da, db).sum() * width)


def _summ(x: np.ndarray) -> dict:
    return {
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=100, help="conditioned samples per guidance setting")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--guidance", type=float, nargs="*", default=[1.0, 1.5, 2.0, 2.5, 3.0])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config) if args.config else Config()
    device = cfg.train.device
    if cfg.condition.kind != "location":
        raise SystemExit(f"config is unconditional (kind={cfg.condition.kind!r}); G0 needs the conditional model")

    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    ckpt = Path(args.ckpt) if args.ckpt else cfg.run_dir / "ckpt.pt"
    denoiser, normalizer, _ = load_checkpoint(ckpt, fwd, device=device)
    log.info("loaded %s (scale %.4f nA*m)", ckpt, normalizer.scale)

    conditioner = build_conditioner(cfg, fwd, device=device)
    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))
    test_h5 = cfg.paths.data_dir / "sources-test.h5"

    # --- real reference distribution, from ignited windows ---------------
    with h5py.File(test_h5, "r") as f:
        s_all = f["s"][:]
        designed = f["active_mask"][:].astype(bool)
    keep = effective_active_mask(s_all, designed).any(axis=1)
    s_real = s_all[keep]
    real = focality_per_window(s_real)
    log.info(
        "REAL (n=%d ignited): max/median %.1f | parcels@50%% %.1f | peak %.1f | background %.3f",
        len(s_real), np.median(real["max_over_median_power"]),
        np.median(real["parcels_holding_half_power"]),
        np.median(real["peak_power_nAm2"]), np.median(real["median_power_nAm2"]),
    )

    # --- conditioning targets, from real ignited patches -----------------
    targets = sample_targets(test_h5, cfg, args.n, seed=cfg.seed + 11)
    target_mask = targets["mask"]
    cond = conditioner(torch.from_numpy(target_mask).to(device))
    log.info("%d targets, %.1f parcels each (median active-count in condition)",
             args.n, float(np.median(target_mask.sum(1))))

    real_bg = float(np.median(real["median_power_nAm2"]))
    real_peak = float(np.median(real["peak_power_nAm2"]))

    report: dict = {
        "checkpoint": str(ckpt), "n": args.n,
        "real": {
            "max_over_median_power": _summ(real["max_over_median_power"]),
            "parcels_holding_half_power": _summ(real["parcels_holding_half_power"]),
            "peak_power_nAm2": real_peak, "background_power_nAm2": real_bg,
        },
        "arms": {},
    }

    for w in args.guidance:
        t0 = time.time()
        s = sample_sources(
            denoiser, normalizer, cfg, args.n, fwd.n_parcels, n_times,
            device=device, seed=cfg.seed + 7, batch_size=args.batch,
            cond=cond, guidance=w, amp=args.amp,
        )
        dt = time.time() - t0
        g = focality_per_window(s)
        ov_ratio = overlap_coefficient(g["max_over_median_power"], real["max_over_median_power"])
        ov_n50 = overlap_coefficient(g["parcels_holding_half_power"], real["parcels_holding_half_power"])
        gen_bg = float(np.median(g["median_power_nAm2"]))
        gen_peak = float(np.median(g["peak_power_nAm2"]))
        row = {
            "guidance": w,
            "max_over_median_power": _summ(g["max_over_median_power"]),
            "parcels_holding_half_power": _summ(g["parcels_holding_half_power"]),
            "peak_power_nAm2": gen_peak,
            "background_power_nAm2": gen_bg,
            "focality_overlap": ov_ratio,
            "parcels50_overlap": ov_n50,
            "peak_frac_of_real": gen_peak / real_peak,
            "background_frac_of_real": gen_bg / real_bg,
            "seconds": dt,
            "_dist": {  # kept for the plot, dropped from the logged summary
                "ratio": g["max_over_median_power"].tolist(),
                "background": g["median_power_nAm2"].tolist(),
            },
        }
        report["arms"][f"w{w:g}"] = row
        log.info(
            "w=%.1f | max/median med %5.1f (overlap %.2f) | parcels@50%% %5.1f | "
            "peak %.2fx real | background %.2fx real | %.0fs",
            w, row["max_over_median_power"]["median"], ov_ratio,
            row["parcels_holding_half_power"]["median"],
            row["peak_frac_of_real"], row["background_frac_of_real"], dt,
        )

    # --- pick the best-calibrated w --------------------------------------
    # Joint objective: focality distribution overlaps real AND background is close,
    # AND the peak has not been over-sharpened past real. A single combined penalty
    # so the choice is reproducible; all raw numbers are in the report to override.
    def penalty(r: dict) -> float:
        over_peak = max(0.0, r["peak_frac_of_real"] - 1.0)  # only penalize exceeding real
        return (1 - r["focality_overlap"]) + abs(r["background_frac_of_real"] - 1.0) + 2.0 * over_peak

    best_key = min(report["arms"], key=lambda k: penalty(report["arms"][k]))
    best = report["arms"][best_key]
    report["best"] = {
        "guidance": best["guidance"],
        "focality_overlap": best["focality_overlap"],
        "background_frac_of_real": best["background_frac_of_real"],
        "peak_frac_of_real": best["peak_frac_of_real"],
    }
    gate_pass = best["focality_overlap"] >= 0.6 and abs(best["background_frac_of_real"] - 1.0) <= 0.15
    report["gate_pass"] = bool(gate_pass)
    log.info("=" * 72)
    log.info(
        "BEST w=%.1f: focality overlap %.2f, background %.2fx real, peak %.2fx real -> gate %s",
        best["guidance"], best["focality_overlap"], best["background_frac_of_real"],
        best["peak_frac_of_real"], "PASS" if gate_pass else "NOT MET",
    )

    # --- plot: focality distributions + background bars ------------------
    out_json = Path(args.out) if args.out else cfg.run_dir / "g0_calibration.json"
    out_png = out_json.with_suffix(".png")
    _plot(report, real, out_png)
    log.info("wrote %s", out_png)

    # drop the bulky per-window arrays from the JSON summary
    for r in report["arms"].values():
        r.pop("_dist", None)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out_json)


def _plot(report: dict, real: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    rr = real["max_over_median_power"]
    bins = np.linspace(0, float(np.percentile(rr, 99)) * 1.2, 40)
    ax1.hist(rr, bins=bins, density=True, alpha=0.4, color="k", label="real")
    for key, r in report["arms"].items():
        ax1.hist(np.array(r["_dist"]["ratio"]), bins=bins, density=True, histtype="step",
                 lw=2, label=f"{key} (ov {r['focality_overlap']:.2f})")
    ax1.axvline(np.median(rr), color="k", ls="--", lw=1)
    ax1.set_xlabel("max / median parcel power (focality)")
    ax1.set_ylabel("density")
    ax1.set_title("Focality distribution: generated vs real")
    ax1.legend(fontsize=8)

    ws = [report["arms"][k]["guidance"] for k in report["arms"]]
    peak = [report["arms"][k]["peak_frac_of_real"] for k in report["arms"]]
    bg = [report["arms"][k]["background_frac_of_real"] for k in report["arms"]]
    ax2.plot(ws, peak, "o-", label="peak / real")
    ax2.plot(ws, bg, "s-", label="background / real")
    ax2.axhline(1.0, color="k", ls="--", lw=1, label="real")
    ax2.set_xlabel("guidance w")
    ax2.set_ylabel("fraction of real")
    ax2.set_title("Joint peak/background calibration")
    ax2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
