"""Diffusion-as-corrector: SDEdit with the population-conditioned refined prior.

    uv run python scripts/20_sdedit_conditioned.py

Combines the two results. SDEdit from an NMM start supplies focality and location
(the prior can preserve focality but not create it; scripts/19). The
population-conditioned prior refined on real EEG (scripts/18) supplies real-data
biology in its observable subspace, per population (adult LEMON / child HBN). Using
the refined prior as the SDEdit denoiser should yield output that is BOTH focal
(from the NMM anchor) AND closer to real scalp than the base prior (from the
refinement), with sigma_edit the sim/real trust dial.

Design: NMM effective-active inits are edited at a grid of sigma_edit, twice --
once with the BASE prior (pop=None, simulator biology) and once with the REFINED
CONDITIONED prior at that population's branch. For each, measure
  * focality (max/median power) -- should stay NMM-anchored for both,
  * scalp spectrum log-distance to that population's real EEG, after projecting
    through its average-referenced lead field -- should be LOWER for the refined
    prior (that is the injected biology).

The win is: refined focality ~= base focality (kept the NMM anchor) AND refined
spectrum-LSD < base spectrum-LSD (gained real biology). sigma_edit trades the two.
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
from biodiff.evaluation.realism import focality_per_window  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sdedit_sources  # noqa: E402
from biodiff.inverse.refine import build_trainable_denoiser, free_cuda, set_requires_grad  # noqa: E402
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402

log = logging.getLogger("sdcond")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]
HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
CORPORA = {  # population -> (montage, channels, real corpus)
    "lemon": ("standard_1005", LEMON_CHANNELS, "data/lemon_ec.h5"),
    "hbn": ("GSN-HydroCel-128", HBN_CHANNELS, "data/hbn_rest.h5"),
}


def welch_psd(x, fs=250.0, nperseg=250):
    from scipy.signal import welch
    f, p = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    return f, p.mean(0)


def _norm_psd(p):
    return p / p.sum(-1, keepdims=True)


def build_operator(cfg, montage, channels):
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=montage, channels=channels), cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)  # average reference (match data)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    return fwd, np.array([channels.index(c) for c in names])


def real_spectrum(path, channels, reidx, n, rng):
    with h5py.File(path, "r") as f:
        va = np.flatnonzero(f["split"][:] == 1)
        vi = np.sort(rng.choice(va, size=min(n, len(va)), replace=False))
        x = f["x"][vi][:, reidx].astype(np.float32)
    _, psd = welch_psd(x)
    return _norm_psd(psd)


def load_conditioned_prior(ckpt_path, fwd, device):
    """Rebuild the refined population-conditioned prior from scripts/18's checkpoint."""
    from biodiff.config import _from_dict
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = _from_dict(Config, ck["config"])
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition, n_populations=ck["n_populations"]).to(device)
    den = EDMDenoiser(net, cfg.diffusion).to(device)
    den.load_state_dict(ck["model"])
    den.eval(); set_requires_grad(den, False)
    return den, Normalizer.from_dict(ck["normalizer"]), ck["pop_map"]


def spectrum_lsd(s_src, fwd, ref_psd):
    """Project sources through the operator and log-spectral-distance to real."""
    x = project_to_scalp(fwd, s_src).astype(np.float32)  # uV, avg-ref
    _, psd = welch_psd(x)
    ps = _norm_psd(psd)
    return float(np.sqrt(((np.log(ps + 1e-12) - np.log(ref_psd + 1e-12)) ** 2).mean(-1)).mean()), ps.mean(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--base-ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--cond-ckpt", default="runs/phase3/conditioned_prior.pt")
    ap.add_argument("--n-sources", type=int, default=64)
    ap.add_argument("--n-real", type=int, default=1024)
    ap.add_argument("--sigma-edit", type=float, nargs="+", default=[2.0, 4.0, 6.0])
    ap.add_argument("--num-steps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase3/sdedit_conditioned.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_sources, args.n_real, args.sigma_edit = 16, 256, [4.0]

    if not Path(args.cond_ckpt).exists():
        raise SystemExit(f"conditioned prior not found: {args.cond_ckpt} -- run scripts/18_conditioned_refine.py "
                         "(now saves --save-ckpt) first")

    cfg = load_config(args.config)
    device = cfg.train.device
    rng = np.random.default_rng(args.seed)

    # operators (avg-ref) + real spectra per population; adjacency is shared
    ops, refs = {}, {}
    for popname, (montage, chans, corpus) in CORPORA.items():
        fwd, reidx = build_operator(cfg, montage, chans)
        ops[popname] = fwd
        refs[popname] = real_spectrum(corpus, chans, reidx, args.n_real, np.random.default_rng(args.seed + 1))
        log.info("operator %-5s %s %d ch (avg-ref)", popname, montage, fwd.n_channels)
    adj_fwd = ops["lemon"]

    base_den, base_norm, _ = build_trainable_denoiser(Path(args.base_ckpt), adj_fwd, device)
    base_den.eval(); set_requires_grad(base_den, False)
    cond_den, cond_norm, pop_map = load_conditioned_prior(Path(args.cond_ckpt), adj_fwd, device)
    log.info("loaded base + refined conditioned prior (pop_map %s)", pop_map)

    # NMM effective-active inits (focal starting points)
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_all = f["s"][:].astype(np.float32); amask = f["active_mask"][:].astype(bool)
    eff = effective_active_mask(s_all, amask)
    keep = np.flatnonzero(eff.any(axis=1))
    take = np.sort(rng.choice(keep, size=min(args.n_sources, len(keep)), replace=False))
    s_nmm = s_all[take]
    real_foc = float(np.median(focality_per_window(s_nmm)["max_over_median_power"]))
    log.info("%d NMM inits | init focality %.1f", len(s_nmm), real_foc)

    report = {"config": vars(args), "nmm_focality": real_foc, "pop_map": pop_map, "sweep": []}
    for sig in args.sigma_edit:
        t0 = time.time()
        # BASE prior SDEdit (pop=None): montage-independent, computed once per sigma
        s_base, _, sig_used = sdedit_sources(base_den, base_norm, cfg, s_nmm, sig, device=device,
                                             seed=args.seed + 7, batch_size=args.batch, num_steps=args.num_steps,
                                             amp=True, pop=None)
        base_foc = float(np.median(focality_per_window(s_base)["max_over_median_power"]))
        row = {"sigma_edit": sig, "sigma_used": sig_used, "base_focality": base_foc, "pops": {}}
        for popname, fwd in ops.items():
            # REFINED CONDITIONED prior SDEdit at this population's branch
            s_cond, _, _ = sdedit_sources(cond_den, cond_norm, cfg, s_nmm, sig, device=device,
                                          seed=args.seed + 7, batch_size=args.batch, num_steps=args.num_steps,
                                          amp=True, pop=int(pop_map[popname]))
            cond_foc = float(np.median(focality_per_window(s_cond)["max_over_median_power"]))
            base_lsd, base_psd = spectrum_lsd(s_base, fwd, refs[popname])
            cond_lsd, cond_psd = spectrum_lsd(s_cond, fwd, refs[popname])
            row["pops"][popname] = {
                "cond_focality": cond_foc,
                "base_spectrum_lsd": base_lsd, "cond_spectrum_lsd": cond_lsd,
                "lsd_gain": base_lsd - cond_lsd,
                "_base_psd": base_psd.tolist(), "_cond_psd": cond_psd.tolist(),
                "_real_psd": refs[popname].mean(0).tolist(),
            }
            del s_cond; free_cuda()
            log.info("  sigma %.2f %-5s: focality base %.1f / cond %.1f | spectrum LSD base %.3f -> cond %.3f (gain %+.3f)",
                     sig, popname, base_foc, cond_foc, base_lsd, cond_lsd, base_lsd - cond_lsd)
        report["sweep"].append(row)
        del s_base; free_cuda()
        log.info("  [sigma %.2f done %.0fs]", sig, time.time() - t0)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    log.info("=" * 78)
    log.info("VERDICT: refined-prior SDEdit should keep focality ~= base AND cut spectrum-LSD to real (injected biology).")
    log.info("  NMM init focality %.1f", report["nmm_focality"])
    for row in report["sweep"]:
        for popname, d in row["pops"].items():
            kept = d["cond_focality"] >= 0.7 * report["nmm_focality"]
            gained = d["lsd_gain"] > 0.02
            tag = "WIN" if (kept and gained) else ("focality-lost" if not kept else "no-biology-gain")
            log.info("  sigma %.2f %-5s: focality %.1f (%s) | LSD gain %+.3f -> %s",
                     row["sigma_edit"], popname, d["cond_focality"],
                     "kept" if kept else "LOST", d["lsd_gain"], tag)


def _plot(report, path):
    pops = list(report["sweep"][0]["pops"]) if report["sweep"] else []
    fig, axes = plt.subplots(1, len(pops) + 1, figsize=(6 * (len(pops) + 1), 4.6))
    sig = [r["sigma_edit"] for r in report["sweep"]]
    # per-pop spectrum LSD: base vs cond
    for ax, popname in zip(axes[:len(pops)], pops):
        base_l = [r["pops"][popname]["base_spectrum_lsd"] for r in report["sweep"]]
        cond_l = [r["pops"][popname]["cond_spectrum_lsd"] for r in report["sweep"]]
        ax.plot(sig, base_l, "s--", color="C7", label="base prior")
        ax.plot(sig, cond_l, "o-", color="C0", label="refined conditioned")
        ax.set_xlabel("sigma_edit"); ax.set_ylabel("scalp spectrum LSD to real")
        ax.set_title(f"{popname.upper()}: biology injected?"); ax.legend(fontsize=8)
    # focality: base vs cond (both pops), with NMM ref
    ax = axes[-1]
    ax.plot(sig, [r["base_focality"] for r in report["sweep"]], "s--", color="C7", label="base focality")
    for popname, c in zip(pops, ("C0", "C1")):
        ax.plot(sig, [r["pops"][popname]["cond_focality"] for r in report["sweep"]], "o-", color=c,
                label=f"cond {popname}")
    ax.axhline(report["nmm_focality"], ls=":", color="k", lw=1, label=f"NMM init ({report['nmm_focality']:.0f})")
    ax.set_xlabel("sigma_edit"); ax.set_ylabel("focality (max/median)")
    ax.set_title("Focality kept (NMM anchor)?"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
