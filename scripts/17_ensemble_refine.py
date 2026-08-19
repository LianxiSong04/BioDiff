"""Phase 3 operator-diversity refinement: range-null EM on LEMON + HBN together.

    uv run python scripts/17_ensemble_refine.py --smoke
    uv run python scripts/17_ensemble_refine.py

Stage 0's key escape from the identifiability wall was operator diversity: the
observable subspace is the *union* of the operators' row spaces, which is larger
than any single montage's. LEMON alone (59ch, rank 58) leaves ~390 dark parcel-
directions. Adding HBN (128ch EGI HydroCel, a geometrically different layout)
widens the union row space, so range-null refinement can now touch source
structure LEMON alone could never see.

This run is the LEMON refinement (`15_lemon_refine.py`) generalized to an operator
ensemble:
  * two average-referenced lead fields, one per corpus;
  * `P_obs` = row space of the *stacked* lead fields (the union observable
    subspace) -- reported against each single operator so the widening is
    explicit;
  * E-step: each corpus's scalp windows are inverted through their own operator
    (different channel counts, so separate DPS calls), and the resulting source
    posteriors -- all in the shared 448-parcel space -- are concatenated;
  * M-step: range-null with the union projector, dark from the base pool;
  * realism scored separately on each corpus (prior samples projected through
    each operator vs that corpus's held-out real spectrum).

Arms: base / naive / range_null, as before.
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

from biodiff.config import load_config  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.inverse.refine import (  # noqa: E402
    as_projector_tensor,
    build_trainable_denoiser,
    e_step,
    free_cuda,
    m_step,
    range_null_targets,
    row_space_projector,
    subspace_rms,
)
from biodiff.models import edm_sample  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402

log = logging.getLogger("p3ens")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]
HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]


# --- realism metrics (per corpus) --------------------------------------------
def welch_psd(x, fs=250.0, nperseg=250):
    from scipy.signal import welch
    f, p = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    return f, p.mean(0)


def spatial_corr(x):
    d = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    d = d - d.mean(1, keepdims=True)
    c = d @ d.T
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s).clip(1e-12)


def _norm_psd(p):
    return p / p.sum(-1, keepdims=True)


def build_operator(cfg, montage, channels, device):
    """Average-referenced lead field + its canonical channel reindex."""
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=montage, channels=channels),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    reidx = np.array([channels.index(c) for c in names])
    return fwd, reidx


def load_corpus(path, channels, reidx, n_refine, n_real, rng):
    """Return (x_refine on GPU-ready np, x_real np, realism ref) for one corpus."""
    with h5py.File(path, "r") as f:
        assert [c.decode() if isinstance(c, bytes) else c for c in f.attrs["ch_names"]] == channels
        split = f["split"][:]
        tr = np.flatnonzero(split == 0); va = np.flatnonzero(split == 1)
        ri = np.sort(rng.choice(tr, size=min(n_refine, len(tr)), replace=False))
        vi = np.sort(rng.choice(va, size=min(n_real, len(va)), replace=False))
        x_ref = f["x"][ri][:, reidx].astype(np.float32)
        x_real = f["x"][vi][:, reidx].astype(np.float32)
    f_ax, psd = welch_psd(x_real)
    ref = {"psd": _norm_psd(psd), "corr": spatial_corr(x_real), "amp": float(np.median(x_real.std(-1))),
           "f_ax": f_ax, "psd_real_mean": _norm_psd(psd).mean(0)}
    return x_ref, x_real, ref


@torch.no_grad()
def eval_realism(den, ops, normalizer, diff_cfg, P_obs, refs, n, batch, steps, seed, device):
    """Sample the prior once; score realism through each operator + dark power.

    `ops` : list of (name, fwd); `refs` : name -> realism ref. Returns per-corpus
    spectrum LSD / amp / topo plus the prior's own obs/dark source power.
    """
    from biodiff.inverse.refine import set_requires_grad
    den.eval(); set_requires_grad(den, False)
    src = []
    for s0 in range(0, n, batch):
        b = min(batch, n - s0)
        gen = torch.Generator(device=device); gen.manual_seed(seed + s0)
        src.append(normalizer.inverse(edm_sample(den, (b, ops[0][1].n_parcels, 500), diff_cfg, device,
                                                  generator=gen, num_steps=steps, cond=None, amp=True)))
    s_all = torch.cat(src, 0)
    s_np = s_all.cpu().numpy()
    out = {"obs_rms": float(subspace_rms(s_all, P_obs, dark=False).mean()),
           "dark_rms": float(subspace_rms(s_all, P_obs, dark=True).mean())}
    for name, fwd in ops:
        x_sim = project_to_scalp(fwd, s_np).astype(np.float32)
        _, psd = welch_psd(x_sim)
        ps = _norm_psd(psd)
        ref = refs[name]
        lsd = float(np.sqrt(((np.log(ps + 1e-12) - np.log(ref["psd"] + 1e-12)) ** 2).mean(-1)).mean())
        cs = spatial_corr(x_sim); iu = np.triu_indices(cs.shape[0], k=1)
        out[f"{name}_lsd"] = lsd
        out[f"{name}_amp"] = float(np.median(x_sim.std(-1)))
        out[f"{name}_topo"] = float(np.corrcoef(cs[iu], ref["corr"][iu])[0, 1])
        out[f"_{name}_psd"] = ps.mean(0)
    del s_all
    free_cuda()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--lemon", default="data/lemon_ec.h5")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--n-refine", type=int, default=24, help="E-step windows PER corpus (DPS)")
    ap.add_argument("--n-real", type=int, default=1024)
    ap.add_argument("--n-basepool", type=int, default=512)
    ap.add_argument("--em-iters", type=int, default=3)
    ap.add_argument("--dps-steps", type=int, default=32)
    ap.add_argument("--dps-batch", type=int, default=8)
    ap.add_argument("--dps-zeta", type=float, default=1.0)
    ap.add_argument("--m-steps", type=int, default=400)
    ap.add_argument("--m-batch", type=int, default=8)
    ap.add_argument("--m-lr", type=float, default=1e-4)
    ap.add_argument("--sample-n", type=int, default=192)
    ap.add_argument("--sample-batch", type=int, default=8)
    ap.add_argument("--sample-steps", type=int, default=32)
    ap.add_argument("--arms", nargs="+", default=["naive", "range_null"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase3/ensemble_refine.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_refine, args.n_real, args.n_basepool = 8, 256, 128
        args.em_iters, args.dps_steps, args.m_steps, args.sample_n = 1, 24, 200, 64

    cfg = load_config(args.config)
    device = cfg.train.device

    # --- operators + union observable subspace -------------------------------
    fwd_l, reidx_l = build_operator(cfg, "standard_1005", LEMON_CHANNELS, device)
    fwd_h, reidx_h = build_operator(cfg, "GSN-HydroCel-128", HBN_CHANNELS, device)
    n_parcels = fwd_l.n_parcels
    rank_l = row_space_projector(fwd_l.L)[1]
    rank_h = row_space_projector(fwd_h.L)[1]
    P_union_np, rank_u = row_space_projector(np.vstack([fwd_l.L, fwd_h.L]))
    P_obs = as_projector_tensor(P_union_np, device)
    log.info("operators: LEMON rank %d | HBN rank %d | UNION rank %d / %d (dark %d)",
             rank_l, rank_h, rank_u, n_parcels, n_parcels - rank_u)
    log.info("operator diversity widened observable subspace %d -> %d (+%d dims)",
             rank_l, rank_u, rank_u - rank_l)

    dps_cfg = dataclasses.replace(cfg.dps, num_steps=args.dps_steps, zeta=args.dps_zeta)
    diff_cfg = cfg.diffusion
    rng = np.random.default_rng(args.seed)

    xref_l, xreal_l, ref_l = load_corpus(args.lemon, LEMON_CHANNELS, reidx_l, args.n_refine, args.n_real, rng)
    xref_h, xreal_h, ref_h = load_corpus(args.hbn, HBN_CHANNELS, reidx_h, args.n_refine, args.n_real, rng)
    xref_l = torch.from_numpy(xref_l).to(device)
    xref_h = torch.from_numpy(xref_h).to(device)
    ops = [("lemon", fwd_l), ("hbn", fwd_h)]
    refs = {"lemon": ref_l, "hbn": ref_h}
    log.info("corpora: LEMON %d refine/%d real (amp %.2f) | HBN %d refine/%d real (amp %.2f)",
             len(xref_l), len(xreal_l), ref_l["amp"], len(xref_h), len(xreal_h), ref_h["amp"])

    with h5py.File(cfg.paths.data_dir / "sources-train.h5", "r") as f:
        pool = np.sort(rng.choice(f["s"].shape[0], size=min(args.n_basepool, f["s"].shape[0]), replace=False))
        s_base = torch.from_numpy(f["s"][pool].astype(np.float32)).to(device)

    report = {"config": vars(args),
              "operators": {"lemon_rank": rank_l, "hbn_rank": rank_h, "union_rank": rank_u,
                            "union_dark": n_parcels - rank_u},
              "arms": {}}

    def run_eval(den, seed):
        return eval_realism(den, ops, normalizer, diff_cfg, P_obs, refs,
                            args.sample_n, args.sample_batch, args.sample_steps, seed, device)

    den0, normalizer, _ = build_trainable_denoiser(Path(args.ckpt), fwd_l, device)
    t0 = time.time()
    base = run_eval(den0, args.seed + 100)
    log.info("BASE: LEMON lsd %.3f amp %.2f | HBN lsd %.3f amp %.2f | dark_rms %.3f  [%.0fs]",
             base["lemon_lsd"], base["lemon_amp"], base["hbn_lsd"], base["hbn_amp"],
             base["dark_rms"], time.time() - t0)
    report["base"] = {k: v for k, v in base.items() if not k.startswith("_")}
    base_state = {k: v.detach().clone() for k, v in den0.state_dict().items()}
    psd_curves = {"lemon": {"real": ref_l["psd_real_mean"], "base": base["_lemon_psd"]},
                  "hbn": {"real": ref_h["psd_real_mean"], "base": base["_hbn_psd"]}}

    for arm in args.arms:
        log.info("=" * 78); log.info("ARM: %s", arm)
        den, _, _ = build_trainable_denoiser(Path(args.ckpt), fwd_l, device)
        den.load_state_dict(base_state)
        traj = [{"iter": 0, **{k: v for k, v in base.items() if not k.startswith("_")}}]
        for it in range(1, args.em_iters + 1):
            te = time.time()
            # E-step per operator on its own corpus; posteriors share parcel space
            s_l = e_step(den, fwd_l, normalizer, xref_l, dps_cfg, diff_cfg, args.dps_batch, args.seed + 1000 * it)
            s_h = e_step(den, fwd_h, normalizer, xref_h, dps_cfg, diff_cfg, args.dps_batch, args.seed + 2000 * it)
            s_post = torch.cat([s_l, s_h], 0)
            del s_l, s_h
            targets = s_post if arm == "naive" else range_null_targets(s_post, s_base, P_obs)
            m_loss = m_step(den, normalizer, targets, diff_cfg, args.m_steps, args.m_lr, args.m_batch, args.seed + 7 * it)
            del s_post, targets
            free_cuda()
            m = run_eval(den, args.seed + 100)
            traj.append({"iter": it, "m_loss": m_loss, **{k: v for k, v in m.items() if not k.startswith("_")}})
            log.info("  iter %d: m_loss %.3f | LEMON lsd %.3f | HBN lsd %.3f | dark_rms %.3f  [%.0fs]",
                     it, m_loss, m["lemon_lsd"], m["hbn_lsd"], m["dark_rms"], time.time() - te)
        report["arms"][arm] = traj
        psd_curves["lemon"][arm] = m["_lemon_psd"]
        psd_curves["hbn"][arm] = m["_hbn_psd"]

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, ref_l["f_ax"], psd_curves, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    base = report["base"]
    log.info("=" * 78)
    log.info("VERDICT (final iter vs base): per-corpus spectrum LSD should fall; dark should hold for range_null.")
    log.info("  union observable rank %d (LEMON alone %d) -> %d extra source dims refinable",
             report["operators"]["union_rank"], report["operators"]["lemon_rank"],
             report["operators"]["union_rank"] - report["operators"]["lemon_rank"])
    log.info("  base: LEMON lsd %.3f | HBN lsd %.3f | dark_rms %.3f",
             base["lemon_lsd"], base["hbn_lsd"], base["dark_rms"])
    for arm, traj in report["arms"].items():
        fin = traj[-1]
        log.info("  %-11s LEMON %.3f (%+.3f) | HBN %.3f (%+.3f) | dark_rms %.3f (%+.3f, %s)", arm,
                 fin["lemon_lsd"], fin["lemon_lsd"] - base["lemon_lsd"],
                 fin["hbn_lsd"], fin["hbn_lsd"] - base["hbn_lsd"],
                 fin["dark_rms"], fin["dark_rms"] - base["dark_rms"],
                 "FROZEN" if abs(fin["dark_rms"] - base["dark_rms"]) < 0.15 else "DRIFTS")


def _plot(report, f_ax, psd_curves, path):
    arms = list(report["arms"])
    colors = {"naive": "C3", "range_null": "C0", "base": "0.5", "real": "k"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, corpus in zip(axes[:2], ("lemon", "hbn")):
        for name in ["real", "base"] + arms:
            if name in psd_curves[corpus]:
                ax.semilogy(f_ax, psd_curves[corpus][name], color=colors.get(name), label=name,
                            lw=2 if name == "real" else 1.3)
        ax.set_xlim(0, 45); ax.set_xlabel("Hz"); ax.set_ylabel("normalized power")
        ax.set_title(f"{corpus.upper()} spectrum vs real"); ax.legend(fontsize=8)
    ax = axes[2]
    for arm in arms:
        its = [r["iter"] for r in report["arms"][arm]]
        ax.plot(its, [r["dark_rms"] for r in report["arms"][arm]], "o-", color=colors.get(arm), label=arm)
    ax.axhline(report["base"]["dark_rms"], color="0.6", ls=":", lw=1, label="base (hold)")
    ax.set_xlabel("EM iteration"); ax.set_ylabel("prior dark-subspace RMS (nA*m)")
    ax.set_title(f"Dark drift (union dark={report['operators']['union_dark']})"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
