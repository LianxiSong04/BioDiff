"""Generation benchmarks vs real held-out subjects: B1 (scalp MMD) + B2 (spectrum).

    uv run python scripts/21_gen_benchmarks.py

Evaluates the generation pipeline against REAL EEG on two axes, per population
(adult LEMON / child HBN), always comparing to windows from held-out *subjects*
(the corpora's val split is subject-level, so this is a never-seen-person test):

  B1  Distributional distance in scalp space -- MMD (RBF, log band-power +
      amplitude features) of generated scalp vs real, read against the null level
      (MMD of real-vs-real halves) so it has a scale. Plus the inter-channel
      covariance (topography) distance.

  B2  The specific missing feature -- aperiodic 1/f slope (exponent) + oscillatory
      peaks (theta/alpha/beta), fit FOOOF-style (log-log aperiodic line fit
      excluding peak bands; peaks = residual above it). The base prior is too
      lowpass; this measures whether refinement/SDEdit recovers the real aperiodic
      exponent and the alpha peak.

Methods compared (sources -> average-referenced lead field -> scalp uV):
  base_sample   base prior, sampled from noise (the simulator baseline)
  cond_sample   refined population-conditioned prior, sampled from noise
  cond_sdedit   refined conditioned prior as SDEdit denoiser on NMM inits (the
                diffusion-as-corrector pipeline), sigma_edit in the usable band
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import (  # noqa: E402
    _features, mmd_null_level, mmd_rbf, topography_distance, welch_psd,
)
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sample_sources, sdedit_sources  # noqa: E402
from biodiff.inverse.refine import build_trainable_denoiser, free_cuda, set_requires_grad  # noqa: E402
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet  # noqa: E402
from biodiff.models.diffusion import karras_sigmas  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402

log = logging.getLogger("genbench")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]
HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
CORPORA = {"lemon": ("standard_1005", LEMON_CHANNELS, "data/lemon_ec.h5"),
           "hbn": ("GSN-HydroCel-128", HBN_CHANNELS, "data/hbn_rest.h5")}
PEAK_BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (15.0, 30.0)}


def build_operator(cfg, montage, channels):
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=montage, channels=channels), cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    return fwd, np.array([channels.index(c) for c in names])


def load_real(path, channels, reidx, n, rng):
    with h5py.File(path, "r") as f:
        va = np.flatnonzero(f["split"][:] == 1)
        vi = np.sort(rng.choice(va, size=min(n, len(va)), replace=False))
        return f["x"][vi][:, reidx].astype(np.float32)


def load_conditioned_prior(ckpt_path, fwd, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    from biodiff.config import _from_dict
    cfg = _from_dict(Config, ck["config"])
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition, n_populations=ck["n_populations"]).to(device)
    den = EDMDenoiser(net, cfg.diffusion).to(device)
    den.load_state_dict(ck["model"]); den.eval(); set_requires_grad(den, False)
    return den, Normalizer.from_dict(ck["normalizer"]), ck["pop_map"]


@torch.no_grad()
def sample_cond(den, normalizer, cfg, pop_id, n, steps, batch, seed, n_parcels, device):
    """Unconditional sampling from a population branch of the conditioned prior."""
    den.eval(); set_requires_grad(den, False)
    outs = []
    for s0 in range(0, n, batch):
        b = min(batch, n - s0)
        gen = torch.Generator(device=device); gen.manual_seed(seed + s0)
        sig = karras_sigmas(cfg.diffusion, steps, device)
        x = torch.randn(b, n_parcels, 500, device=device, generator=gen) * sig[0]
        pop = torch.full((b,), pop_id, dtype=torch.long, device=device)

        def dn(xx, ss):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return den(xx, ss.expand(b), pop=pop).float()
        for i in range(steps):
            sc, sn = sig[i], sig[i + 1]
            x0 = dn(x, sc); d = (x - x0) / sc; xn = x + (sn - sc) * d
            if sn > 0:
                xn = x + (sn - sc) * 0.5 * (d + (xn - dn(xn, sn)) / sn)
            x = xn
        outs.append(normalizer.inverse(x).cpu().numpy())
    return np.concatenate(outs, 0)


def fit_aperiodic_peaks(psd_mean: np.ndarray, freqs: np.ndarray, fit=(2.0, 45.0)) -> dict:
    """FOOOF-lite: aperiodic log-log slope (exponent) fit excluding peak bands, then
    oscillatory peaks as the residual above the aperiodic line in each band."""
    b = (freqs >= fit[0]) & (freqs <= fit[1])
    lf, lp = np.log10(freqs[b]), np.log10(psd_mean[b] + 1e-30)
    excl = np.zeros(b.sum(), bool)
    for lo, hi in PEAK_BANDS.values():
        excl |= (freqs[b] >= lo) & (freqs[b] <= hi)
    slope, offset = np.polyfit(lf[~excl], lp[~excl], 1)
    ap = slope * lf + offset
    resid = lp - ap
    out = {"exponent": float(-slope), "offset": float(offset)}
    for name, (lo, hi) in PEAK_BANDS.items():
        m = (freqs[b] >= lo) & (freqs[b] <= hi)
        i = int(np.argmax(resid[m]))
        out[f"{name}_cf"] = float(freqs[b][m][i])
        out[f"{name}_pw"] = float(resid[m][i])  # log10 power above aperiodic
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--base-ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--cond-ckpt", default="runs/phase3/conditioned_prior.pt")
    ap.add_argument("--n-gen", type=int, default=256)
    ap.add_argument("--n-real", type=int, default=1024)
    ap.add_argument("--sigma-edit", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase3/gen_benchmarks.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_gen, args.n_real = 64, 256

    cfg = load_config(args.config); device = cfg.train.device; fs = cfg.simulate.fs
    rng = np.random.default_rng(args.seed)

    fwd_any, _ = build_operator(cfg, *CORPORA["lemon"][:2])
    base_den, base_norm, _ = build_trainable_denoiser(Path(args.base_ckpt), fwd_any, device)
    base_den.eval(); set_requires_grad(base_den, False)
    cond_den, cond_norm, pop_map = load_conditioned_prior(Path(args.cond_ckpt), fwd_any, device)
    P = fwd_any.n_parcels
    log.info("priors loaded | pop_map %s", pop_map)

    # NMM effective-active inits for SDEdit
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_all = f["s"][:].astype(np.float32); amask = f["active_mask"][:].astype(bool)
    eff = effective_active_mask(s_all, amask)
    keep = np.flatnonzero(eff.any(1))
    s_nmm = s_all[np.sort(rng.choice(keep, size=min(args.n_gen, len(keep)), replace=len(keep) < args.n_gen))]

    # source sets shared across populations (montage-independent)
    log.info("generating sources: base_sample, cond_sample(per pop), cond_sdedit(per pop)")
    src_base = sample_sources(base_den, base_norm, cfg, args.n_gen, P, 500, device=device,
                              seed=args.seed + 1, batch_size=args.batch, num_steps=args.steps, amp=True)

    report = {"config": vars(args), "pop_map": pop_map, "sigma_edit": args.sigma_edit, "pops": {}}
    fig, axes = plt.subplots(2, len(CORPORA), figsize=(7 * len(CORPORA), 9))

    for col, (popname, (montage, chans, corpus)) in enumerate(CORPORA.items()):
        fwd, reidx = build_operator(cfg, montage, chans)
        pid = int(pop_map[popname])
        x_real = load_real(corpus, chans, reidx, args.n_real, np.random.default_rng(args.seed + 5))

        src_cond = sample_cond(cond_den, cond_norm, cfg, pid, args.n_gen, args.steps, args.batch,
                               args.seed + 2, P, device)
        src_sdedit, _, _ = sdedit_sources(cond_den, cond_norm, cfg, s_nmm, args.sigma_edit, device=device,
                                          seed=args.seed + 3, batch_size=args.batch, num_steps=args.steps,
                                          amp=True, pop=pid)
        methods = {"base_sample": src_base, "cond_sample": src_cond, "cond_sdedit": src_sdedit}

        # real references (B2 fit + MMD null)
        fr, pr = welch_psd(x_real, fs)
        real_fit = fit_aperiodic_peaks(pr, fr)
        feats_real = _features(x_real, fs)
        null = mmd_null_level(x_real, fs, seed=args.seed)

        popres = {"real": real_fit, "mmd_null": null, "methods": {}}
        ax_spec, ax_bar = axes[0, col], axes[1, col]
        ax_spec.loglog(fr, pr, color="k", lw=2.2, label="real")
        for name, src in methods.items():
            x_gen = project_to_scalp(fwd, src).astype(np.float32)  # uV, avg-ref
            fg, pg = welch_psd(x_gen, fs)
            fit = fit_aperiodic_peaks(pg, fg)
            mmd = mmd_rbf(_features(x_gen, fs), feats_real)
            topo = topography_distance(x_gen, x_real)
            popres["methods"][name] = {
                "mmd": mmd, "mmd_over_null": mmd / max(null, 1e-9),
                "topo_cov_corr": topo["cov_offdiag_corr"], "topo_cov_frob_rel": topo["cov_frobenius_rel"],
                "exponent": fit["exponent"], "exponent_err": abs(fit["exponent"] - real_fit["exponent"]),
                "alpha_cf": fit["alpha_cf"], "alpha_pw": fit["alpha_pw"],
                "alpha_cf_err": abs(fit["alpha_cf"] - real_fit["alpha_cf"]),
            }
            ax_spec.loglog(fg, pg, lw=1.3, label=name)
            log.info("%-5s %-12s | MMD %.4f (%.1fx null) | exponent %.2f (real %.2f, err %.2f) | "
                     "alpha_cf %.1f (real %.1f) | topo_corr %.2f",
                     popname, name, mmd, mmd / max(null, 1e-9), fit["exponent"], real_fit["exponent"],
                     abs(fit["exponent"] - real_fit["exponent"]), fit["alpha_cf"], real_fit["alpha_cf"],
                     topo["cov_offdiag_corr"])
        report["pops"][popname] = popres
        ax_spec.set_xlim(1, 45); ax_spec.set_xlabel("Hz"); ax_spec.set_ylabel("PSD")
        ax_spec.set_title(f"{popname.upper()} spectrum (real=black); exponent real {real_fit['exponent']:.2f}")
        ax_spec.legend(fontsize=8); ax_spec.axvspan(8, 13, color="0.9")
        # bar: MMD/null per method
        names = list(methods)
        ax_bar.bar(names, [popres["methods"][n]["mmd_over_null"] for n in names], color=["C7", "C0", "C2"])
        ax_bar.axhline(1.0, ls=":", color="k", label="null (indistinguishable)")
        ax_bar.set_ylabel("MMD / null"); ax_bar.set_title(f"{popname.upper()} scalp MMD vs real (lower=better)")
        ax_bar.legend(fontsize=8)
        free_cuda()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=110); plt.close(fig)
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    log.info("=" * 88)
    log.info("VERDICT: cond_sdedit should have the LOWEST scalp MMD and the SMALLEST aperiodic-exponent error.")
    for popname, pr in report["pops"].items():
        r = pr["real"]
        log.info("  %s (real exponent %.2f, alpha %.1f Hz):", popname, r["exponent"], r["alpha_cf"])
        best = min(pr["methods"], key=lambda m: pr["methods"][m]["mmd"])
        for name, d in pr["methods"].items():
            log.info("    %-12s MMD/null %.2f | exponent %.2f (err %.2f) | alpha_cf err %.1f%s",
                     name, d["mmd_over_null"], d["exponent"], d["exponent_err"], d["alpha_cf_err"],
                     "  <- lowest MMD" if name == best else "")


if __name__ == "__main__":
    main()
