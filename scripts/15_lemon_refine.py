"""Phase 3 real-data refinement: range-null EM on LEMON scalp.

    uv run python scripts/15_lemon_refine.py --smoke      # quick end-to-end
    uv run python scripts/15_lemon_refine.py              # the real run

The Stage-2 dry-run (`12_phase3_dryrun.py`) validated the range-null machinery
against simulator ground truth. This applies the same loop to *real* EEG, where
there is no source ground truth, so the prior can only be judged in the
observable (scalp) subspace and by the freeze guarantee it carries by
construction.

Setup mirrors the dry-run with two real-data changes:
  * the operator is the LEMON lead field (59 ch), average-referenced to match the
    average-referenced data -- otherwise `x = L s` is off by the common mode the
    data has already removed;
  * evaluation is by *realism* against held-out real windows -- the spectral gap
    the base prior showed (too lowpass; `14_lemon_realism.py`) is the observable
    target refinement should close -- plus the dark-subspace power of the prior's
    own samples, which still exposes freeze (range-null) vs collapse (naive)
    without any ground truth.

Arms: base / naive / range_null, identical to the dry-run.
"""

from __future__ import annotations

import argparse
import dataclasses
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

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.forward.leadfield import ForwardOperator, load_or_build  # noqa: E402
from biodiff.inverse.dps import dps_sample  # noqa: E402
from biodiff.inverse.refine import (  # noqa: E402
    as_projector_tensor,
    range_null_targets,
    row_space_projector,
    subspace_rms,
)
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet, edm_loss, edm_sample  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402

log = logging.getLogger("p3real")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]


# --- shared refinement primitives (compact copies of the dry-run's) ----------
def build_trainable_denoiser(ckpt_path: Path, fwd: ForwardOperator, device: str):
    from biodiff.config import _from_dict
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = _from_dict(Config, ck["config"])
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition).to(device)
    den = EDMDenoiser(net, cfg.diffusion).to(device)
    den.load_state_dict(ck["ema"])
    return den, Normalizer.from_dict(ck["normalizer"]), cfg


def _set_requires_grad(m, flag):
    for p in m.parameters():
        p.requires_grad_(flag)


def e_step(den, fwd, normalizer, x_uV, dps_cfg, diff_cfg, batch, seed):
    den.eval(); _set_requires_grad(den, False)
    outs = []
    for s0 in range(0, x_uV.shape[0], batch):
        gen = torch.Generator(device=x_uV.device); gen.manual_seed(seed + s0)
        outs.append(dps_sample(den, fwd, normalizer, x_uV[s0:s0 + batch],
                               dps_cfg, diff_cfg, generator=gen)["s"])
    return torch.cat(outs, 0)


def m_step(den, normalizer, targets_nAm, diff_cfg, steps, lr, batch, seed):
    den.train(); _set_requires_grad(den, True)
    opt = torch.optim.AdamW(den.parameters(), lr=lr, weight_decay=0.0)
    s_norm = normalizer.forward(targets_nAm.detach())
    n, device = s_norm.shape[0], s_norm.device
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    recent = []
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch, n),), generator=gen, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            per, _ = edm_loss(den, s_norm[idx], diff_cfg, cond=None)
            loss = per.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(den.parameters(), 1.0); opt.step()
        recent.append(float(loss.detach()))
    return float(np.mean(recent[-20:]))


# --- realism metrics ---------------------------------------------------------
def welch_psd(x, fs=250.0, nperseg=250):
    from scipy.signal import welch
    f, p = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    return f, p.mean(0)  # (ch, F)


def spatial_corr(x):
    d = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    d = d - d.mean(1, keepdims=True)
    c = d @ d.T
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s).clip(1e-12)


def _norm_psd(p):
    return p / p.sum(-1, keepdims=True)


@torch.no_grad()
def eval_realism(den, fwd, normalizer, diff_cfg, P_obs, ref, n, batch, steps, seed, device):
    """Sample the prior, project to the LEMON scalp, score realism + dark power.

    Realism (observable subspace): normalized-spectrum log-distance and amplitude
    ratio vs held-out real windows. Freeze/collapse: the prior samples' own dark
    vs observable source power -- range-null holds dark, naive drifts, no ground
    truth needed.
    """
    den.eval(); _set_requires_grad(den, False)
    src, scalp = [], []
    for s0 in range(0, n, batch):
        b = min(batch, n - s0)
        gen = torch.Generator(device=device); gen.manual_seed(seed + s0)
        s = edm_sample(den, (b, fwd.n_parcels, 500), diff_cfg, device,
                       generator=gen, num_steps=steps, cond=None, amp=True)
        s_nAm = normalizer.inverse(s)
        src.append(s_nAm)
        scalp.append(project_to_scalp(fwd, s_nAm.cpu().numpy()).astype(np.float32))
    s_all = torch.cat(src, 0)
    x_sim = np.concatenate(scalp, 0)  # uV, avg-ref (L is avg-ref)

    _, psd_sim = welch_psd(x_sim)
    ps = _norm_psd(psd_sim)
    lsd = float(np.sqrt(((np.log(ps + 1e-12) - np.log(ref["psd"] + 1e-12)) ** 2).mean(-1)).mean())
    cs = spatial_corr(x_sim)
    iu = np.triu_indices(cs.shape[0], k=1)
    topo = float(np.corrcoef(cs[iu], ref["corr"][iu])[0, 1])
    amp = float(np.median(x_sim.std(-1)))
    return {
        "spectrum_lsd": lsd,
        "amp_uV": amp, "amp_ratio_real_over_sim": ref["amp"] / max(amp, 1e-12),
        "topo_agreement": topo,
        "obs_rms": float(subspace_rms(s_all, P_obs, dark=False).mean()),
        "dark_rms": float(subspace_rms(s_all, P_obs, dark=True).mean()),
        "_psd_sim": ps,  # for the overlay plot (stripped before json)
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--lemon", default="data/lemon_ec.h5")
    ap.add_argument("--n-refine", type=int, default=48, help="real windows for the E-step (DPS)")
    ap.add_argument("--n-real", type=int, default=1024, help="held-out real windows for realism target")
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
    ap.add_argument("--out", default="runs/phase3/lemon_refine.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_refine, args.n_real, args.n_basepool = 16, 256, 128
        args.em_iters, args.dps_steps, args.m_steps, args.sample_n = 1, 24, 200, 64

    cfg = load_config(args.config)
    device = cfg.train.device

    # --- LEMON operator, average-referenced to match the data ----------------
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage="standard_1005", channels=LEMON_CHANNELS),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)  # average reference
    P_np, rank = row_space_projector(fwd.L)
    P_obs = as_projector_tensor(P_np, device)
    log.info("LEMON operator (avg-ref): %d ch | rank %d | observable %d / dark %d",
             fwd.n_channels, rank, rank, fwd.n_parcels - rank)

    # channel reindex: corpus stores LEMON_CHANNELS order; operator uses fwd.ch_names
    fwd_names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    reidx = np.array([LEMON_CHANNELS.index(c) for c in fwd_names])

    dps_cfg = dataclasses.replace(cfg.dps, num_steps=args.dps_steps, zeta=args.dps_zeta)
    diff_cfg = cfg.diffusion

    # --- real data: E-step windows (train) + realism target (val) ------------
    rng = np.random.default_rng(args.seed)
    with h5py.File(args.lemon, "r") as f:
        assert [c.decode() if isinstance(c, bytes) else c for c in f.attrs["ch_names"]] == LEMON_CHANNELS
        split = f["split"][:]
        tr = np.flatnonzero(split == 0); va = np.flatnonzero(split == 1)
        ref_idx = np.sort(rng.choice(tr, size=min(args.n_refine, len(tr)), replace=False))
        val_idx = np.sort(rng.choice(va, size=min(args.n_real, len(va)), replace=False))
        x_refine = torch.from_numpy(f["x"][ref_idx][:, reidx].astype(np.float32)).to(device)
        x_real = f["x"][val_idx][:, reidx].astype(np.float32)

    with h5py.File(cfg.paths.data_dir / "sources-train.h5", "r") as f:
        pool = np.sort(rng.choice(f["s"].shape[0], size=min(args.n_basepool, f["s"].shape[0]), replace=False))
        s_base = torch.from_numpy(f["s"][pool].astype(np.float32)).to(device)

    # realism target from real held-out windows
    f_ax, psd_real = welch_psd(x_real)
    ref = {"psd": _norm_psd(psd_real), "corr": spatial_corr(x_real),
           "amp": float(np.median(x_real.std(-1)))}
    log.info("realism target: %d real windows | amp %.2f uV", len(x_real), ref["amp"])

    report = {"config": vars(args),
              "operator": {"n_channels": int(fwd.n_channels), "rank": rank,
                           "dark_dim": fwd.n_parcels - rank},
              "real_amp_uV": ref["amp"], "arms": {}}

    den0, normalizer, _ = build_trainable_denoiser(Path(args.ckpt), fwd, device)
    t0 = time.time()
    base = eval_realism(den0, fwd, normalizer, diff_cfg, P_obs, ref,
                        args.sample_n, args.sample_batch, args.sample_steps, args.seed + 100, device)
    log.info("BASE: spectrum_lsd %.3f | amp %.2f (real/sim %.2f) | topo %.2f | obs_rms %.3f dark_rms %.3f  [%.0fs]",
             base["spectrum_lsd"], base["amp_uV"], base["amp_ratio_real_over_sim"],
             base["topo_agreement"], base["obs_rms"], base["dark_rms"], time.time() - t0)
    report["base"] = {k: v for k, v in base.items() if not k.startswith("_")}
    psd_curves = {"real": _norm_psd(psd_real).mean(0), "base": base["_psd_sim"].mean(0)}
    base_state = {k: v.detach().clone() for k, v in den0.state_dict().items()}

    for arm in args.arms:
        log.info("=" * 78); log.info("ARM: %s", arm)
        den, _, _ = build_trainable_denoiser(Path(args.ckpt), fwd, device)
        den.load_state_dict(base_state)
        traj = [{"iter": 0, **{k: v for k, v in base.items() if not k.startswith("_")}}]
        for it in range(1, args.em_iters + 1):
            te = time.time()
            s_post = e_step(den, fwd, normalizer, x_refine, dps_cfg, diff_cfg, args.dps_batch, args.seed + 1000 * it)
            targets = s_post if arm == "naive" else range_null_targets(s_post, s_base, P_obs)
            m_loss = m_step(den, normalizer, targets, diff_cfg, args.m_steps, args.m_lr, args.m_batch, args.seed + 7 * it)
            m = eval_realism(den, fwd, normalizer, diff_cfg, P_obs, ref,
                             args.sample_n, args.sample_batch, args.sample_steps, args.seed + 100, device)
            traj.append({"iter": it, "m_loss": m_loss, **{k: v for k, v in m.items() if not k.startswith("_")}})
            log.info("  iter %d: m_loss %.3f | spectrum_lsd %.3f | amp %.2f (r/s %.2f) | topo %.2f | dark_rms %.3f  [%.0fs]",
                     it, m_loss, m["spectrum_lsd"], m["amp_uV"], m["amp_ratio_real_over_sim"],
                     m["topo_agreement"], m["dark_rms"], time.time() - te)
        report["arms"][arm] = traj
        psd_curves[arm] = m["_psd_sim"].mean(0)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, f_ax, psd_curves, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    base = report["base"]
    log.info("=" * 78)
    log.info("VERDICT (final iter vs base): spectrum_lsd should FALL; dark_rms should hold for range_null.")
    log.info("  base: spectrum_lsd %.3f | dark_rms %.3f", base["spectrum_lsd"], base["dark_rms"])
    for arm, traj in report["arms"].items():
        fin = traj[-1]
        d_lsd = fin["spectrum_lsd"] - base["spectrum_lsd"]
        d_dark = fin["dark_rms"] - base["dark_rms"]
        log.info("  %-11s spectrum_lsd %.3f (%+.3f, %s) | dark_rms %.3f (%+.3f, %s)", arm,
                 fin["spectrum_lsd"], d_lsd, "closer" if d_lsd < 0 else "worse",
                 fin["dark_rms"], d_dark, "FROZEN" if abs(d_dark) < 0.1 else "DRIFTS")


def _plot(report, f_ax, psd_curves, path):
    arms = list(report["arms"])
    colors = {"naive": "C3", "range_null": "C0", "base": "0.5", "real": "k"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for name in ["real", "base"] + arms:
        if name in psd_curves:
            ax.semilogy(f_ax, psd_curves[name], color=colors.get(name), label=name,
                        lw=2 if name == "real" else 1.3)
    ax.set_xlim(0, 45); ax.set_xlabel("Hz"); ax.set_ylabel("normalized power")
    ax.set_title("Spectrum: refined priors vs real"); ax.legend(fontsize=8)

    ax = axes[1]
    for arm in arms:
        its = [r["iter"] for r in report["arms"][arm]]
        ax.plot(its, [r["spectrum_lsd"] for r in report["arms"][arm]], "o-", color=colors.get(arm), label=arm)
    ax.axhline(report["base"]["spectrum_lsd"], color="k", ls=":", lw=1, label="base")
    ax.set_xlabel("EM iteration"); ax.set_ylabel("spectrum log-distance to real")
    ax.set_title("Observable realism -> real?"); ax.legend(fontsize=8)

    ax = axes[2]
    for arm in arms:
        its = [r["iter"] for r in report["arms"][arm]]
        ax.plot(its, [r["dark_rms"] for r in report["arms"][arm]], "o-", color=colors.get(arm), label=arm)
    ax.axhline(report["base"]["dark_rms"], color="0.6", ls=":", lw=1, label="base (hold)")
    ax.set_xlabel("EM iteration"); ax.set_ylabel("prior dark-subspace RMS (nA*m)")
    ax.set_title("Dark drift (collapse diagnostic)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
