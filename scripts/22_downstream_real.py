"""B3: downstream transfer on REAL data.

    uv run python scripts/22_downstream_real.py

The ultimate utility test for the generation pipeline: does pretraining an EEG
encoder on the *synthetic* corpus help a real task on *real* held-out subjects,
and does the refined/SDEdit corpus transfer better than the base-prior one?

Self-supervised pretraining (masked (channel,time)-block reconstruction, the G3
protocol) on synthetic HBN-montage scalp, then a frozen linear probe of a real
HBN label (sex, from participants.tsv) on real held-out-subject windows. Balanced
accuracy (classes ~2:1), bootstrap CIs, subject-level train/val split.

Arms (what the encoder was pretrained on):
  scratch        random init (no pretraining) -- the floor
  base_synth     base prior sampled from noise -> HBN scalp
  cond_sdedit    refined conditioned prior as SDEdit denoiser on NMM inits (the
                 diffusion-as-corrector pipeline) -> HBN scalp
  real_pretrain  real HBN train windows -- the upper bound

Win: cond_sdedit > base_synth > scratch, approaching real_pretrain. That is real,
measurable transfer from the physics+refinement generated data to a real task.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import glob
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
from biodiff.fm import ConvEncoder, MaskedAutoencoder, block_mask  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sample_sources, sdedit_sources  # noqa: E402
from biodiff.inverse.refine import build_trainable_denoiser, free_cuda, set_requires_grad  # noqa: E402
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402

log = logging.getLogger("b3")

HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]


# --- data ---------------------------------------------------------------------
def hbn_sex_per_window(hbn_h5: Path, hbn_dir: str) -> np.ndarray:
    """Reconstruct each window's subject sex (0=F,1=M,-1=unknown) via ingest order."""
    sets = sorted(glob.glob(str(Path(hbn_dir) / "sub-*" / "eeg" / "*task-RestingState_eeg.set")))
    ids = [Path(s).name.split("_")[0] for s in sets]
    meta = {}
    pfile = Path(hbn_dir) / "participants.tsv"
    if not pfile.exists():
        pfile = Path(hbn_dir).parent / "participants.tsv"
    with open(pfile) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            meta[row["participant_id"]] = row["sex"]
    with h5py.File(hbn_h5, "r") as h:
        subj = h["subject"][:]
    code = {"F": 0, "M": 1}
    return np.array([code.get(meta.get(ids[i], "?"), -1) for i in subj], dtype=np.int64)


def build_operator(cfg):
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage="GSN-HydroCel-128", channels=HBN_CHANNELS),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    return fwd, np.array([HBN_CHANNELS.index(c) for c in names])


def load_conditioned_prior(ckpt_path, fwd, device):
    from biodiff.config import _from_dict
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = _from_dict(Config, ck["config"])
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition, n_populations=ck["n_populations"]).to(device)
    den = EDMDenoiser(net, cfg.diffusion).to(device)
    den.load_state_dict(ck["model"]); den.eval(); set_requires_grad(den, False)
    return den, Normalizer.from_dict(ck["normalizer"]), ck["pop_map"]


# --- pretraining + probe ------------------------------------------------------
def pretrain_encoder(corpus_uV, n_ch, epochs, batch, lr, device, seed, mask_ratio=0.5, patch_len=25):
    mae = MaskedAutoencoder(n_ch).to(device)
    opt = torch.optim.Adam(mae.parameters(), lr=lr)
    X = torch.as_tensor(corpus_uV, device=device, dtype=torch.float32)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    mae.train()
    last = 0.0
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=gen, device=device)
        losses = []
        for s0 in range(0, len(X), batch):
            xb = X[perm[s0:s0 + batch]]
            mask = block_mask(xb.shape, mask_ratio, patch_len, gen, device)
            recon, tgt = mae(xb, mask)
            loss = mae.masked_mse(recon, tgt, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        last = float(np.mean(losses))
    del X; free_cuda()
    return mae.encoder, last


@torch.no_grad()
def embed_all(encoder, x_uV, device, batch=256):
    encoder.eval()
    out = []
    for s0 in range(0, len(x_uV), batch):
        xb = torch.as_tensor(x_uV[s0:s0 + batch], device=device, dtype=torch.float32)
        out.append(encoder.embed(xb).cpu().numpy())
    return np.concatenate(out, 0)


def balanced_acc(y_true, y_pred):
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in np.unique(y_true)]))


def fit_probe(emb, y, n_cls, device, seed, steps=400, wd=1e-3):
    torch.manual_seed(seed)
    Xt = torch.as_tensor(emb, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    counts = torch.bincount(yt, minlength=n_cls).float().clamp_min(1.0)
    w = (counts.sum() / (n_cls * counts)).to(device)
    lin = torch.nn.Linear(Xt.shape[1], n_cls).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05, weight_decay=wd)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    for _ in range(steps):
        opt.zero_grad(); lossf(lin(Xt), yt).backward(); opt.step()
    return lin


@torch.no_grad()
def probe_bacc(lin, emb, y, device, n_boot, seed):
    pred = lin(torch.as_tensor(emb, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
    point = balanced_acc(y, pred)
    rng = np.random.default_rng(seed); n = len(y)
    boot = [balanced_acc(y[idx], pred[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--base-ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--cond-ckpt", default="runs/phase3/conditioned_prior.pt")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--hbn-dir", default="C:/Users/lxs10/HBN_EEG_R1/data")
    ap.add_argument("--n-pretrain", type=int, default=1024, help="synthetic (and real-UB) pretraining windows")
    ap.add_argument("--n-probe-train", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--sigma-edit", type=float, default=4.0)
    ap.add_argument("--gen-steps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pre-batch", type=int, default=64)
    ap.add_argument("--pre-lr", type=float, default=1e-3)
    ap.add_argument("--probe-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase3/downstream_real.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_pretrain, args.n_probe_train, args.epochs = 128, 512, 20

    cfg = load_config(args.config); device = cfg.train.device
    rng = np.random.default_rng(args.seed)
    fwd, reidx = build_operator(cfg)
    P, n_ch = fwd.n_parcels, fwd.n_channels

    # --- real HBN with sex labels, subject-level split ----------------------
    sex = hbn_sex_per_window(Path(args.hbn), args.hbn_dir)
    with h5py.File(args.hbn, "r") as h:
        split = h["split"][:]
        tr_idx = np.flatnonzero((split == 0) & (sex >= 0))
        va_idx = np.flatnonzero((split == 1) & (sex >= 0))
        # probe-train subsample; keep all val
        if len(tr_idx) > args.n_probe_train:
            tr_idx = np.sort(rng.choice(tr_idx, args.n_probe_train, replace=False))
        x_tr = h["x"][tr_idx][:, reidx].astype(np.float32); y_tr = sex[tr_idx]
        x_va = h["x"][va_idx][:, reidx].astype(np.float32); y_va = sex[va_idx]
        # real pretraining pool (unlabeled use): subsample train windows
        rp = np.flatnonzero(split == 0)
        rp = np.sort(rng.choice(rp, size=min(args.n_pretrain, len(rp)), replace=False))
        x_real_pre = h["x"][rp][:, reidx].astype(np.float32)
    log.info("real HBN: probe-train %d (F%d/M%d) | val %d (F%d/M%d)",
             len(y_tr), int((y_tr == 0).sum()), int((y_tr == 1).sum()),
             len(y_va), int((y_va == 0).sum()), int((y_va == 1).sum()))

    # --- synthetic pretraining corpora (HBN scalp) --------------------------
    base_den, base_norm, _ = build_trainable_denoiser(Path(args.base_ckpt), fwd, device)
    base_den.eval(); set_requires_grad(base_den, False)
    cond_den, cond_norm, pop_map = load_conditioned_prior(Path(args.cond_ckpt), fwd, device)
    log.info("generating synthetic pretraining corpora (%d windows each)", args.n_pretrain)
    s_base = sample_sources(base_den, base_norm, cfg, args.n_pretrain, P, 500, device=device,
                            seed=args.seed + 1, batch_size=args.batch, num_steps=args.gen_steps, amp=True)
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_all = f["s"][:].astype(np.float32); amask = f["active_mask"][:].astype(bool)
    keep = np.flatnonzero(effective_active_mask(s_all, amask).any(1))
    s_nmm = s_all[np.sort(rng.choice(keep, size=args.n_pretrain, replace=len(keep) < args.n_pretrain))]
    s_sdedit, _, _ = sdedit_sources(cond_den, cond_norm, cfg, s_nmm, args.sigma_edit, device=device,
                                    seed=args.seed + 3, batch_size=args.batch, num_steps=args.gen_steps,
                                    amp=True, pop=int(pop_map["hbn"]))
    corpora = {
        "base_synth": project_to_scalp(fwd, s_base).astype(np.float32),
        "cond_sdedit": project_to_scalp(fwd, s_sdedit).astype(np.float32),
        "real_pretrain": x_real_pre,
    }
    free_cuda()

    # --- arms: pretrain -> freeze -> probe real sex -------------------------
    report = {"config": vars(args), "pop_map": pop_map, "n_val": int(len(y_va)),
              "chance_balanced": 0.5, "arms": {}}
    encoders = {"scratch": (ConvEncoder(n_ch).to(device), float("nan"))}
    for name, corpus in corpora.items():
        t0 = time.time()
        enc, mse = pretrain_encoder(corpus, n_ch, args.epochs, args.pre_batch, args.pre_lr,
                                    device, args.seed + 11, )
        encoders[name] = (enc, mse)
        log.info("pretrained %-12s recon MSE %.3f  [%.0fs]", name, mse, time.time() - t0)

    for name, (enc, mse) in encoders.items():
        emb_tr = embed_all(enc, x_tr, device)
        emb_va = embed_all(enc, x_va, device)
        mu, sd = emb_tr.mean(0), emb_tr.std(0) + 1e-6
        emb_tr = (emb_tr - mu) / sd; emb_va = (emb_va - mu) / sd
        accs, los, his = [], [], []
        for ps in args.probe_seeds:
            lin = fit_probe(emb_tr, y_tr, 2, device, seed=ps)
            pt, lo, hi = probe_bacc(lin, emb_va, y_va, device, args.n_boot, seed=ps)
            accs.append(pt); los.append(lo); his.append(hi)
        report["arms"][name] = {"pretrain_mse": mse, "bacc": float(np.mean(accs)),
                                "bacc_std": float(np.std(accs)),
                                "ci_lo": float(np.mean(los)), "ci_hi": float(np.mean(his))}
        log.info("PROBE %-12s balanced-acc %.3f +-%.3f  CI[%.3f,%.3f]",
                 name, np.mean(accs), np.std(accs), np.mean(los), np.mean(his))

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    a = report["arms"]
    log.info("=" * 78)
    log.info("VERDICT (real HBN sex, balanced acc; chance 0.5): transfer if base_synth/cond_sdedit > scratch.")
    order = [k for k in ("scratch", "base_synth", "cond_sdedit", "real_pretrain") if k in a]
    for k in order:
        log.info("  %-12s %.3f  CI[%.3f,%.3f]", k, a[k]["bacc"], a[k]["ci_lo"], a[k]["ci_hi"])
    if "cond_sdedit" in a and "base_synth" in a:
        log.info("  cond_sdedit - base_synth = %+.3f | cond_sdedit - scratch = %+.3f",
                 a["cond_sdedit"]["bacc"] - a["base_synth"]["bacc"],
                 a["cond_sdedit"]["bacc"] - a["scratch"]["bacc"])


def _plot(report, path):
    a = report["arms"]
    order = [k for k in ("scratch", "base_synth", "cond_sdedit", "real_pretrain") if k in a]
    colors = {"scratch": "C7", "base_synth": "C0", "cond_sdedit": "C2", "real_pretrain": "C3"}
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = np.arange(len(order))
    ax.bar(xs, [a[k]["bacc"] for k in order], color=[colors[k] for k in order])
    for i, k in enumerate(order):
        ax.plot([i, i], [a[k]["ci_lo"], a[k]["ci_hi"]], color="k", lw=1.5)
    ax.axhline(report["chance_balanced"], ls=":", color="k", label="chance")
    ax.set_xticks(xs); ax.set_xticklabels(order, rotation=15)
    ax.set_ylabel("balanced accuracy (real HBN sex)")
    ax.set_title("B3: downstream transfer on real data (pretraining corpus)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
