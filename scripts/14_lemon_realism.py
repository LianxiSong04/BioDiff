"""Realism baseline: how far is the base prior from real LEMON scalp?

    uv run python scripts/14_lemon_realism.py

The Stage-2 dry-run showed refinement can improve the observable subspace without
touching the dark one. On real data there is no ground-truth source to score, so
the only place the prior can be judged is the scalp -- exactly the observable
subspace. This script measures that gap *before* any refinement, in three
observable-space statistics that a good prior must match and that volume
conduction makes non-trivial:

  * per-channel power spectrum (Welch) -- the spectral shape at each electrode,
  * spatial covariance across channels -- the topography volume conduction
    imposes, summarized by its correlation-matrix distance,
  * amplitude scale -- per-channel RMS in microvolts.

The comparison is base-prior samples projected through the LEMON lead field
(`x_sim = L @ s`, source prior sampled unconditionally) versus held-out real
LEMON windows. This is the number refinement has to move, and the yardstick the
refined prior will be re-scored against. Cheap: unconditional sampling only, no
DPS, no fine-tuning.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet, edm_sample  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402

log = logging.getLogger("realism")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]


def load_prior(ckpt_path: Path, fwd, device: str):
    from biodiff.config import _from_dict
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = _from_dict(Config, ck["config"])
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition).to(device)
    den = EDMDenoiser(net, cfg.diffusion).to(device)
    den.load_state_dict(ck["ema"])
    den.eval()
    return den, Normalizer.from_dict(ck["normalizer"]), cfg


@torch.no_grad()
def sample_scalp(den, normalizer, fwd, diff_cfg, n, batch, steps, seed, device):
    """Unconditional source samples projected to the LEMON scalp (uV). (n, ch, T)."""
    xs = []
    for s0 in range(0, n, batch):
        b = min(batch, n - s0)
        gen = torch.Generator(device=device); gen.manual_seed(seed + s0)
        s = edm_sample(den, (b, fwd.n_parcels, 500), diff_cfg, device,
                       generator=gen, num_steps=steps, cond=None, amp=True)
        s_nAm = normalizer.inverse(s).cpu().numpy()
        xs.append(project_to_scalp(fwd, s_nAm).astype(np.float32))  # uV
    return np.concatenate(xs, 0)


def welch_psd(x: np.ndarray, fs: float = 250.0, nperseg: int = 250):
    """Mean-over-windows Welch PSD per channel. x: (n, ch, T) -> (freqs, (ch, F))."""
    from scipy.signal import welch
    f, p = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    return f, p.mean(0)  # (ch, F)


def spatial_corr(x: np.ndarray) -> np.ndarray:
    """Channel-by-channel correlation matrix, pooled over windows and time."""
    d = x.transpose(1, 0, 2).reshape(x.shape[1], -1)  # (ch, n*T)
    d = d - d.mean(1, keepdims=True)
    c = d @ d.T
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s).clip(1e-12)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--lemon", default="data/lemon_ec.h5")
    ap.add_argument("--n-samples", type=int, default=256)
    ap.add_argument("--sample-batch", type=int, default=8)
    ap.add_argument("--sample-steps", type=int, default=32)
    ap.add_argument("--n-real", type=int, default=1024, help="held-out real windows to compare against")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase3/lemon_realism.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    device = cfg.train.device
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage="standard_1005", channels=LEMON_CHANNELS),
                        cfg.paths.cache_dir)
    log.info("LEMON operator: %d ch x %d parcels", fwd.n_channels, fwd.n_parcels)

    # real held-out (val split) windows
    with h5py.File(args.lemon, "r") as f:
        val = np.flatnonzero(f["split"][:] == 1)
        rng = np.random.default_rng(args.seed)
        take = np.sort(rng.choice(val, size=min(args.n_real, len(val)), replace=False))
        x_real = f["x"][take]  # (n, ch, T) uV
        ch_names = [c.decode() if isinstance(c, bytes) else c for c in f.attrs["ch_names"]]
    assert ch_names == LEMON_CHANNELS, "channel order mismatch between corpus and operator"

    den, normalizer, _ = load_prior(Path(args.ckpt), fwd, device)
    x_sim = sample_scalp(den, normalizer, fwd, cfg.diffusion, args.n_samples,
                         args.sample_batch, args.sample_steps, args.seed, device)
    log.info("sampled %d prior windows -> scalp", len(x_sim))

    # --- amplitude ---
    amp_real = float(np.median(x_real.std(-1)))
    amp_sim = float(np.median(x_sim.std(-1)))

    # --- spectra (normalize each to unit total power: compare SHAPE, not gain) ---
    f_ax, psd_real = welch_psd(x_real)
    _, psd_sim = welch_psd(x_sim)
    pr = psd_real / psd_real.sum(-1, keepdims=True)
    ps = psd_sim / psd_sim.sum(-1, keepdims=True)
    # log-spectral distance, averaged over channels
    lsd = float(np.sqrt(((np.log(ps + 1e-12) - np.log(pr + 1e-12)) ** 2).mean(-1)).mean())

    # --- spatial covariance structure ---
    cr, cs = spatial_corr(x_real), spatial_corr(x_sim)
    iu = np.triu_indices(cr.shape[0], k=1)
    cov_frob = float(np.linalg.norm(cr - cs))
    cov_corr = float(np.corrcoef(cr[iu], cs[iu])[0, 1])  # do the topographies agree?

    report = {
        "operator": {"n_channels": int(fwd.n_channels), "n_parcels": int(fwd.n_parcels)},
        "amplitude_uV": {"real_median_std": amp_real, "sim_median_std": amp_sim,
                         "ratio_real_over_sim": amp_real / max(amp_sim, 1e-12)},
        "spectrum_log_dist": lsd,
        "spatial_corr_frobenius": cov_frob,
        "spatial_corr_agreement": cov_corr,
        "n_real": int(len(x_real)), "n_sim": int(len(x_sim)),
    }
    log.info("AMPLITUDE  real %.2f uV vs sim %.2f uV  (real/sim %.2f)",
             amp_real, amp_sim, report["amplitude_uV"]["ratio_real_over_sim"])
    log.info("SPECTRUM   channel-mean log-spectral distance %.3f (0 = identical shape)", lsd)
    log.info("TOPOGRAPHY spatial-corr Frobenius %.2f | off-diag agreement r=%.2f", cov_frob, cov_corr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(f_ax, pr, ps, cr, cs, ch_names, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))


def _plot(f_ax, pr, ps, cr, cs, ch_names, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    # channel-averaged spectra
    axes[0].semilogy(f_ax, pr.mean(0), color="k", label="real LEMON")
    axes[0].semilogy(f_ax, ps.mean(0), color="C0", label="base prior -> scalp")
    axes[0].set_xlim(0, 45)
    axes[0].set_xlabel("Hz"); axes[0].set_ylabel("normalized power")
    axes[0].set_title("Channel-mean spectrum (shape)")
    axes[0].legend(fontsize=8)
    for c, t in ((cr, "real spatial corr"), (cs, "sim spatial corr")):
        pass
    im1 = axes[1].imshow(cr, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[1].set_title("Real channel corr"); fig.colorbar(im1, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(cs, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[2].set_title("Base-prior channel corr"); fig.colorbar(im2, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
