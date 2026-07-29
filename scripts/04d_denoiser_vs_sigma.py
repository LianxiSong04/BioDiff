"""Where does the denoiser stop holding focal structure? (no retrain)

    uv run python scripts/04d_denoiser_vs_sigma.py --config configs/phase1.yaml --amp

The Stage-1 fix in the imaging plan -- raise `p_mean` so training covers the
high-sigma band -- rests on a specific claim: the network is *undertrained at high
sigma*, so during sampling it hedges toward the diffuse marginal exactly in the
band where the spatial layout gets committed. That claim is testable on the
existing checkpoint, with no retrain and no sampling loop.

The test feeds *real focal* sources through the denoiser at a single, chosen noise
level and asks what comes back:

    s_hat = D(s_norm + sigma * eps ; sigma)

and measures the focality of `s_hat`. A capable denoiser, handed a noised focal
source, returns something focal -- it knows the clean signal was concentrated. The
noise level at which `focality(s_hat)` falls from real toward diffuse is the sigma
above which the network cannot hold concentration. Read against the sampling
schedule (which starts at sigma_max=80 and spends many steps above sigma~5), it
says whether the commitment band lies inside or outside the network's competence:

  * loses focality only above sigma ~ the training tail  -> the commitment band is
    under-trained; raising p_mean is the right lever (Stage 1).
  * loses focality already at sigma ~ 1-2 (mid-training)  -> more high-sigma
    training will not help; the deficit is elsewhere (Stage 2 / loss geometry).

This is a conditional-mean probe, not a sample: one denoiser call per (window,
sigma), so the whole grid is cheap.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import focality  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("dvs")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=64, help="real windows to denoise")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--sigma", type=float, nargs="*",
        default=[0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0, 80.0],
    )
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

    # Real focal sources, filtered to windows that actually emit.
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_all = f["s"][: args.n * 3]
        designed = f["active_mask"][: args.n * 3].astype(bool)
    keep = effective_active_mask(s_all, designed).any(axis=1)
    s_real = s_all[keep][: args.n]
    real_f = focality(s_real)
    log.info(
        "REAL focal target: max/median %.2f | parcels@50%% %.1f (n=%d)",
        real_f["max_over_median_power"], real_f["parcels_holding_half_power"], len(s_real),
    )

    s_norm = torch.from_numpy(s_real).float().to(device) / normalizer.scale
    gen = torch.Generator(device=device).manual_seed(cfg.seed + 3)
    # One fixed noise draw per window, reused across sigma so the curve is not
    # confounded by resampling -- only the level changes.
    eps = torch.randn(s_norm.shape, device=device, generator=gen)

    def denoise(x: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        if not args.amp:
            return denoiser(x, sig)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return denoiser(x, sig).float()

    report: dict = {
        "checkpoint": str(ckpt),
        "n": len(s_real),
        "real": real_f,
        "p_mean": cfg.diffusion.p_mean,
        "p_std": cfg.diffusion.p_std,
        "curve": [],
    }
    # The training noise distribution, for reading the curve against coverage.
    lo = float(np.exp(cfg.diffusion.p_mean - cfg.diffusion.p_std))
    hi = float(np.exp(cfg.diffusion.p_mean + cfg.diffusion.p_std))
    log.info("training sigma ~ lognormal: median %.2f, +-1sd band [%.2f, %.2f]",
             float(np.exp(cfg.diffusion.p_mean)), lo, hi)
    log.info("=" * 72)

    for sig in args.sigma:
        sigma_t = torch.full((s_norm.shape[0],), sig, device=device)
        d_hat = []
        for start in range(0, len(s_norm), args.batch):
            xb = s_norm[start : start + args.batch] + sig * eps[start : start + args.batch]
            sb = sigma_t[start : start + args.batch]
            d_hat.append(denoise(xb, sb))
        d = torch.cat(d_hat, 0)
        s_hat = (d * normalizer.scale).cpu().numpy()
        f = focality(s_hat)
        rel = float((torch.linalg.vector_norm((d - s_norm).reshape(len(d), -1), dim=1)
                     / torch.linalg.vector_norm(s_norm.reshape(len(d), -1), dim=1).clamp_min(1e-9)).median())
        in_band = lo <= sig <= hi
        row = {"sigma": sig, **f, "rel_err_median": rel, "in_training_band": in_band}
        report["curve"].append(row)
        recov = f["max_over_median_power"] / real_f["max_over_median_power"]
        log.info(
            "sigma %6.2f %s | denoised max/median %6.2f (%3.0f%% of real) | parcels@50%% %6.1f | rel_err %.3f",
            sig, "[train]" if in_band else "      ", f["max_over_median_power"],
            100 * recov, f["parcels_holding_half_power"], rel,
        )

    # The crossing: highest sigma at which the denoiser still returns >=50% of
    # real focality. Above it, concentration is lost.
    half = real_f["max_over_median_power"] * 0.5
    holding = [r["sigma"] for r in report["curve"] if r["max_over_median_power"] >= half]
    sigma_hold = max(holding) if holding else 0.0
    report["sigma_focality_halflife"] = sigma_hold
    log.info("=" * 72)
    log.info(
        "The denoiser holds >=50%% of real focality up to sigma ~ %.2f "
        "(training +1sd tail is %.2f, schedule starts at sigma_max=%.0f).",
        sigma_hold, hi, cfg.diffusion.sigma_max,
    )

    out = Path(args.out) if args.out else cfg.run_dir / "denoiser_vs_sigma.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
