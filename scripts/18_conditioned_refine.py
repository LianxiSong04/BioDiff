"""Phase 3: population-conditioned range-null refinement on LEMON + HBN.

    uv run python scripts/18_conditioned_refine.py --smoke
    uv run python scripts/18_conditioned_refine.py

The two-operator ensemble run (`17_ensemble_refine.py`) proved operator diversity
widens the observable subspace (union rank 185) but found joint refinement of a
single *unconditional* prior nets ~flat realism: LEMON (adults, ~4 uV) and HBN
(children, ~10 uV) have conflicting source spectra and pull the shared prior in
opposite directions.

This resolves that by conditioning the prior on population. A zero-initialized
population embedding adds a per-window offset to the noise embedding (see
`ScoreNet.pop_embed`), so one network holds two population-specific branches
selected by `pop`: adult=0, child=1. Refinement is otherwise identical --
range-null with the union observable projector, dark frozen to the base pool --
but now the observable structure each corpus teaches lands in *its own* branch
instead of overwriting the other's. The E-step inverts unconditionally (pop=None,
the base prior); only the M-step and evaluation are population-conditioned.

Success looks like both LEMON *and* HBN spectral distance falling (vs the ~flat
joint-unconditional run), with the dark subspace still frozen.

Two passive add-ons (neither touches the E-step, M-step, eval order or seeds, so
`--seed 0` reproduces the earlier runs exactly):
  --save-best-dir  keeps, per branch, a CPU snapshot of the weights at the
                   iteration with the lowest {branch}_lsd so far (the trajectory
                   oscillates, so the final iterate is often not the best one)
                   and writes best_lemon.pt / best_hbn.pt / final.pt at the end.
  --ema-decay      maintains an EMA shadow of the denoiser, updated after every
                   M-step optimizer step but never used for the E-step or the
                   per-iteration eval; it gets ONE extra evaluation at the end
                   (report['ema_final']) and rides along in the checkpoints.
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
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.inverse.refine import (  # noqa: E402
    as_projector_tensor,
    e_step,
    free_cuda,
    range_null_targets,
    row_space_projector,
    set_requires_grad,
    subspace_rms,
)
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet, sample_sigma  # noqa: E402
from biodiff.models.diffusion import karras_sigmas  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402
from biodiff.train import EMA  # noqa: E402

log = logging.getLogger("p3cond")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]
HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
POP = {"lemon": 0, "hbn": 1}


# --- realism metrics ---------------------------------------------------------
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


def build_operator(cfg, montage, channels):
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=montage, channels=channels),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    reidx = np.array([channels.index(c) for c in names])
    return fwd, reidx


def load_corpus(path, channels, reidx, n_refine, n_real, rng):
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
    return x_ref, ref


def build_conditioned_denoiser(ckpt_path, fwd, n_pop, device):
    """Base prior loaded into a population-conditioned network (pop_embed fresh 0)."""
    from biodiff.config import _from_dict
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = _from_dict(Config, ck["config"])
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition, n_populations=n_pop).to(device)
    den = EDMDenoiser(net, cfg.diffusion).to(device)
    missing, unexpected = den.load_state_dict(ck["ema"], strict=False)
    # the only fresh params are the per-block population FiLM embeddings
    bad = [k for k in missing if "pop_film" not in k]
    assert not bad and not unexpected, f"unexpected key mismatch: missing {bad} | unexpected {unexpected}"
    return den, Normalizer.from_dict(ck["normalizer"]), cfg


# --- passive bookkeeping: EMA shadow + best-per-branch snapshots ------------
class _RefineEMA(EMA):
    """`biodiff.train.EMA` (deepcopy shadow, lerp_ params, copy_ buffers) minus its warm-up ramp.

    Training ramps the decay in from 0 so the average is not anchored to a
    *random* init. Here the init is the trained base prior, so the decay is
    constant from the first step; the base keeps weight decay**N_steps (0.20 for
    0.999 and 4x400 steps), i.e. the EMA is a mild pull toward the base prior
    plus an average over the last ~1/(1-decay) optimizer steps.
    """

    def __init__(self, model, decay):
        super().__init__(model, decay)
        self.n_updates = 0

    @torch.no_grad()
    def update(self, model, step=None):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.lerp_(p.detach(), 1 - self.decay)
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(p)
        self.n_updates += 1


def _cpu_state(module):
    """state_dict copied to host (snapshots must not hold VRAM)."""
    # copy=True: on a CPU device .cpu() would alias the live parameters and later updates would overwrite the snapshot
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


def _scalars(metrics):
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def _ckpt_payload(model_sd, normalizer, base_cfg, it, metrics, ema_sd=None, **extra):
    """Checkpoint format shared by --save-ckpt, final.pt and best_{branch}.pt."""
    ck = {"model": model_sd, "normalizer": normalizer.to_dict(), "config": base_cfg.to_dict(),
          "n_populations": len(POP), "pop_map": POP, "iter": it, "metrics": _scalars(metrics)}
    if ema_sd is not None:
        ck["ema"] = ema_sd
    ck.update(extra)
    return ck


def m_step_cond(den, normalizer, targets_nAm, pop, diff_cfg, steps, lr, batch, seed, ema=None):
    """Fine-tune with per-sample population conditioning. Returns recent mean loss.

    `ema` (optional) is updated after every optimizer step; it is a separate module
    and never enters the loss or the optimizer, so it cannot alter the trajectory.
    """
    den.train(); set_requires_grad(den, True)
    opt = torch.optim.AdamW(den.parameters(), lr=lr, weight_decay=0.0)
    s_norm = normalizer.forward(targets_nAm.detach())
    pop = pop.to(s_norm.device)
    n, device, sd = s_norm.shape[0], s_norm.device, diff_cfg.sigma_data
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    recent = []
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch, n),), generator=gen, device=device)
        sb, pb = s_norm[idx], pop[idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sigma = sample_sigma(sb.shape[0], diff_cfg, device, gen)
            noise = torch.randn(sb.shape, device=device, generator=gen) * sigma[:, None, None]
            d = den(sb + noise, sigma, pop=pb)
            weight = (sigma ** 2 + sd ** 2) / (sigma * sd) ** 2
            loss = (weight * ((d - sb) ** 2).mean(dim=(1, 2))).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(den.parameters(), 1.0); opt.step()
        if ema is not None:
            ema.update(den)
        recent.append(float(loss.detach()))
    del opt, s_norm
    free_cuda()
    return float(np.mean(recent[-20:]))


@torch.no_grad()
def sample_cond(den, n_parcels, pop_id, diff_cfg, n, steps, batch, seed, device):
    """Heun sampler for a fixed population branch. Returns (n, P, 500) normalized."""
    den.eval(); set_requires_grad(den, False)
    outs = []
    for s0 in range(0, n, batch):
        b = min(batch, n - s0)
        gen = torch.Generator(device=device); gen.manual_seed(seed + s0)
        sig = karras_sigmas(diff_cfg, steps, device)
        x = torch.randn(b, n_parcels, 500, device=device, generator=gen) * sig[0]
        pop = torch.full((b,), pop_id, dtype=torch.long, device=device)

        def denoise(xx, ss):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return den(xx, ss.expand(b), pop=pop).float()

        for i in range(steps):
            sc, sn = sig[i], sig[i + 1]
            x0 = denoise(x, sc)
            d = (x - x0) / sc
            xn = x + (sn - sc) * d
            if sn > 0:
                d2 = (xn - denoise(xn, sn)) / sn
                xn = x + (sn - sc) * 0.5 * (d + d2)
            x = xn
        outs.append(x)
    return torch.cat(outs, 0)


@torch.no_grad()
def eval_cond(den, normalizer, ops, refs, P_obs, diff_cfg, n, batch, steps, seed, device):
    """Per-population: sample that branch, project through its operator, score realism + dark."""
    out = {}
    for name, fwd in ops:
        s = normalizer.inverse(sample_cond(den, fwd.n_parcels, POP[name], diff_cfg, n, steps, batch, seed, device))
        x_sim = project_to_scalp(fwd, s.cpu().numpy()).astype(np.float32)
        _, psd = welch_psd(x_sim); ps = _norm_psd(psd)
        ref = refs[name]
        lsd = float(np.sqrt(((np.log(ps + 1e-12) - np.log(ref["psd"] + 1e-12)) ** 2).mean(-1)).mean())
        cs = spatial_corr(x_sim); iu = np.triu_indices(cs.shape[0], k=1)
        out[f"{name}_lsd"] = lsd
        out[f"{name}_amp"] = float(np.median(x_sim.std(-1)))
        out[f"{name}_topo"] = float(np.corrcoef(cs[iu], ref["corr"][iu])[0, 1])
        out[f"{name}_dark"] = float(subspace_rms(s, P_obs, dark=True).mean())
        out[f"_{name}_psd"] = ps.mean(0)
        del s
        free_cuda()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--lemon", default="data/lemon_ec.h5")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--n-refine", type=int, default=24, help="E-step windows PER corpus")
    ap.add_argument("--n-real", type=int, default=1024)
    ap.add_argument("--n-basepool", type=int, default=512)
    ap.add_argument("--em-iters", type=int, default=None, help="default 4 (1 under --smoke); explicit value wins")
    ap.add_argument("--dps-steps", type=int, default=32)
    ap.add_argument("--dps-batch", type=int, default=8)
    ap.add_argument("--dps-zeta", type=float, default=1.0)
    ap.add_argument("--m-steps", type=int, default=400)
    ap.add_argument("--m-batch", type=int, default=8)
    ap.add_argument("--m-lr", type=float, default=1e-4)
    ap.add_argument("--sample-n", type=int, default=192)
    ap.add_argument("--sample-batch", type=int, default=8)
    ap.add_argument("--sample-steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase3/conditioned_refine.json")
    ap.add_argument("--save-ckpt", default="runs/phase3/conditioned_prior.pt",
                    help="persist the refined conditioned prior (for SDEdit etc.); '' to skip")
    ap.add_argument("--save-best-dir", default=None,
                    help="also write best_lemon.pt / best_hbn.pt (lowest {branch}_lsd over the trajectory, "
                         "incl. iter 0) and final.pt into this dir; None = off")
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="EMA shadow of the denoiser over M-step optimizer steps (evaluated once at the end, "
                         "stored as 'ema' in the checkpoints); 0 disables")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_refine, args.n_real, args.n_basepool = 8, 256, 128
        args.dps_steps, args.m_steps, args.sample_n = 24, 200, 64
    if args.em_iters is None:
        args.em_iters = 1 if args.smoke else 4

    cfg = load_config(args.config)
    device = cfg.train.device

    fwd_l, reidx_l = build_operator(cfg, "standard_1005", LEMON_CHANNELS)
    fwd_h, reidx_h = build_operator(cfg, "GSN-HydroCel-128", HBN_CHANNELS)
    P_union_np, rank_u = row_space_projector(np.vstack([fwd_l.L, fwd_h.L]))
    P_obs = as_projector_tensor(P_union_np, device)
    log.info("union observable rank %d / %d (dark %d)", rank_u, fwd_l.n_parcels, fwd_l.n_parcels - rank_u)

    dps_cfg = dataclasses.replace(cfg.dps, num_steps=args.dps_steps, zeta=args.dps_zeta)
    diff_cfg = cfg.diffusion
    rng = np.random.default_rng(args.seed)

    xref_l, ref_l = load_corpus(args.lemon, LEMON_CHANNELS, reidx_l, args.n_refine, args.n_real, rng)
    xref_h, ref_h = load_corpus(args.hbn, HBN_CHANNELS, reidx_h, args.n_refine, args.n_real, rng)
    xref_l = torch.from_numpy(xref_l).to(device)
    xref_h = torch.from_numpy(xref_h).to(device)
    ops = [("lemon", fwd_l), ("hbn", fwd_h)]
    refs = {"lemon": ref_l, "hbn": ref_h}
    log.info("corpora amps: LEMON %.2f uV | HBN %.2f uV", ref_l["amp"], ref_h["amp"])

    with h5py.File(cfg.paths.data_dir / "sources-train.h5", "r") as f:
        pool = np.sort(rng.choice(f["s"].shape[0], size=min(args.n_basepool, f["s"].shape[0]), replace=False))
        s_base = torch.from_numpy(f["s"][pool].astype(np.float32)).to(device)

    den, normalizer, base_cfg = build_conditioned_denoiser(Path(args.ckpt), fwd_l, len(POP), device)
    report = {"config": vars(args), "union_rank": rank_u, "union_dark": fwd_l.n_parcels - rank_u, "traj": []}
    # EMA shadow: a separate module on the same device (8 MB), touched only inside m_step_cond
    # and evaluated once after the loop -- never the E-step / per-iteration eval.
    ema = _RefineEMA(den, args.ema_decay) if args.ema_decay > 0 else None
    best = {name: None for name in POP}  # per-branch CPU snapshot at the lowest {name}_lsd so far

    def do_eval(seed, model=den):
        return eval_cond(model, normalizer, ops, refs, P_obs, diff_cfg,
                         args.sample_n, args.sample_batch, args.sample_steps, seed, device)

    def track_best(it, metrics):
        if not args.save_best_dir:
            return
        for name in POP:
            lsd = metrics[f"{name}_lsd"]
            if best[name] is None or lsd < best[name]["lsd"]:
                best[name] = {"iter": it, "lsd": lsd, "metrics": metrics,
                              "model": _cpu_state(den), "ema": _cpu_state(ema.shadow) if ema else None}

    t0 = time.time()
    base = do_eval(args.seed + 100)
    log.info("BASE (pop-conditioned, pre-refine): LEMON lsd %.3f amp %.2f | HBN lsd %.3f amp %.2f | dark L %.3f H %.3f  [%.0fs]",
             base["lemon_lsd"], base["lemon_amp"], base["hbn_lsd"], base["hbn_amp"],
             base["lemon_dark"], base["hbn_dark"], time.time() - t0)
    report["base"] = _scalars(base)
    report["traj"].append({"iter": 0, **report["base"]})
    track_best(0, base)
    psd_curves = {"lemon": {"real": ref_l["psd_real_mean"], "base": base["_lemon_psd"]},
                  "hbn": {"real": ref_h["psd_real_mean"], "base": base["_hbn_psd"]}}

    pop_l = torch.zeros(len(xref_l), dtype=torch.long)
    pop_h = torch.ones(len(xref_h), dtype=torch.long)
    for it in range(1, args.em_iters + 1):
        te = time.time()
        # E-step: unconditional inversion per corpus (pop=None); tag by corpus
        s_l = e_step(den, fwd_l, normalizer, xref_l, dps_cfg, diff_cfg, args.dps_batch, args.seed + 1000 * it)
        s_h = e_step(den, fwd_h, normalizer, xref_h, dps_cfg, diff_cfg, args.dps_batch, args.seed + 2000 * it)
        s_post = torch.cat([s_l, s_h], 0)
        pop = torch.cat([pop_l, pop_h], 0)
        del s_l, s_h
        # range-null: observable from posterior, dark frozen to the base pool
        targets = range_null_targets(s_post, s_base, P_obs)
        m_loss = m_step_cond(den, normalizer, targets, pop, diff_cfg, args.m_steps, args.m_lr, args.m_batch,
                             args.seed + 7 * it, ema=ema)
        del s_post, targets
        free_cuda()
        m = do_eval(args.seed + 100)
        report["traj"].append({"iter": it, "m_loss": m_loss, **_scalars(m)})
        track_best(it, m)
        log.info("  iter %d: m_loss %.3f | LEMON lsd %.3f | HBN lsd %.3f | dark L %.3f H %.3f  [%.0fs]",
                 it, m_loss, m["lemon_lsd"], m["hbn_lsd"], m["lemon_dark"], m["hbn_dark"], time.time() - te)
    for name in ("lemon", "hbn"):
        psd_curves[name]["conditioned"] = m[f"_{name}_psd"]

    # best iteration per branch (first minimum), from the trajectory itself so it is
    # reported even when no snapshots were kept
    report["best_iter"] = {}
    for name in POP:
        r = min(report["traj"], key=lambda t: t[f"{name}_lsd"])
        report["best_iter"][name] = {"iter": r["iter"], "lsd": r[f"{name}_lsd"]}

    # ONE extra eval of the EMA shadow, same seed as every other eval, after the loop
    # (nothing downstream of the trajectory depends on it)
    if ema is not None:
        te = time.time()
        em = do_eval(args.seed + 100, model=ema.shadow)
        report["ema_final"] = {"iter": args.em_iters, "ema_decay": args.ema_decay, "n_updates": ema.n_updates, **_scalars(em)}
        for name in ("lemon", "hbn"):
            psd_curves[name]["ema"] = em[f"_{name}_psd"]
        log.info("  EMA(%.4g, %d updates): LEMON lsd %.3f | HBN lsd %.3f | dark L %.3f H %.3f  [%.0fs]",
                 args.ema_decay, ema.n_updates, em["lemon_lsd"], em["hbn_lsd"], em["lemon_dark"], em["hbn_dark"],
                 time.time() - te)
        free_cuda()

    final_ck = _ckpt_payload(_cpu_state(den), normalizer, base_cfg, args.em_iters, m,
                             ema_sd=_cpu_state(ema.shadow) if ema else None)
    if args.save_ckpt:
        ck = Path(args.save_ckpt); ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save(final_ck, ck)
        log.info("saved refined conditioned prior -> %s (pop_map %s%s)", ck, POP, ", +ema" if ema else "")
    if args.save_best_dir:
        bdir = Path(args.save_best_dir); bdir.mkdir(parents=True, exist_ok=True)
        for name in POP:
            b = best[name]
            torch.save(_ckpt_payload(b["model"], normalizer, base_cfg, b["iter"], b["metrics"],
                                     ema_sd=b["ema"], branch=name, lsd=b["lsd"]), bdir / f"best_{name}.pt")
            log.info("saved best_%s.pt: iter %d, %s_lsd %.3f", name, b["iter"], name, b["lsd"])
        torch.save(final_ck, bdir / "final.pt")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, ref_l["f_ax"], psd_curves, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    base = report["base"]; fin = report["traj"][-1]
    best = report.get("best_iter", {}); ema = report.get("ema_final")
    log.info("=" * 78)
    log.info("VERDICT: population conditioning should let BOTH corpora improve (unlike the ~flat joint-unconditional run).")
    for name in ("lemon", "hbn"):
        log.info("  %-6s spectrum LSD %.3f -> %.3f (%+.3f, %s) | dark %.3f -> %.3f (%+.3f)", name,
                 base[f"{name}_lsd"], fin[f"{name}_lsd"], fin[f"{name}_lsd"] - base[f"{name}_lsd"],
                 "closer" if fin[f"{name}_lsd"] < base[f"{name}_lsd"] else "worse",
                 base[f"{name}_dark"], fin[f"{name}_dark"], fin[f"{name}_dark"] - base[f"{name}_dark"])
        if name in best or ema is not None:
            parts = [f"raw final (iter {fin['iter']}) {fin[f'{name}_lsd']:.3f}"]
            if name in best:
                parts.append(f"best iter {best[name]['iter']} {best[name]['lsd']:.3f}")
            if ema is not None:
                parts.append(f"EMA final {ema[f'{name}_lsd']:.3f} (dark {ema[f'{name}_dark']:.3f})")
            log.info("  %-6s   LSD: %s", "", " | ".join(parts))


def _plot(report, f_ax, psd_curves, path):
    colors = {"conditioned": "C2", "base": "0.5", "real": "k", "ema": "C3"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, corpus in zip(axes[:2], ("lemon", "hbn")):
        for name in ("real", "base", "conditioned", "ema"):
            if name in psd_curves[corpus]:
                ax.semilogy(f_ax, psd_curves[corpus][name], color=colors[name], label=name,
                            lw=2 if name == "real" else 1.3, ls="--" if name == "ema" else "-")
        ax.set_xlim(0, 45); ax.set_xlabel("Hz"); ax.set_ylabel("normalized power")
        ax.set_title(f"{corpus.upper()} spectrum vs real"); ax.legend(fontsize=8)
    ax = axes[2]
    its = [r["iter"] for r in report["traj"]]
    ema = report.get("ema_final"); best = report.get("best_iter", {})
    for name, c in (("lemon", "C0"), ("hbn", "C1")):
        ax.plot(its, [r[f"{name}_lsd"] for r in report["traj"]], "o-", color=c, label=f"{name} LSD")
        if name in best:
            ax.plot([best[name]["iter"]], [best[name]["lsd"]], "*", color=c, ms=14, mec="k", label=f"{name} best")
        if ema is not None:
            ax.plot([its[-1]], [ema[f"{name}_lsd"]], "x", color=c, ms=10, mew=2, label=f"{name} EMA final")
    ax.set_xlabel("EM iteration"); ax.set_ylabel("spectrum log-distance to real")
    ax.set_title("Both branches -> real?"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
