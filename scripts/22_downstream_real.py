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
def hbn_labels(hbn_h5: Path, hbn_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-window (sex 0=F/1=M/-1=unknown, age float/nan) via the ingest file order.

    age is the spectral target: the aperiodic 1/f exponent flattens across
    development, so if B2's aperiodic-slope gain is real utility it should help age
    where it did not help the spatial sex decode.
    """
    sets = sorted(glob.glob(str(Path(hbn_dir) / "sub-*" / "eeg" / "*task-RestingState_eeg.set")))
    ids = [Path(s).name.split("_")[0] for s in sets]
    sexmap, agemap = {}, {}
    pfile = Path(hbn_dir) / "participants.tsv"
    if not pfile.exists():
        pfile = Path(hbn_dir).parent / "participants.tsv"
    with open(pfile) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sexmap[row["participant_id"]] = row["sex"]
            try:
                agemap[row["participant_id"]] = float(row["age"])
            except (ValueError, KeyError):
                agemap[row["participant_id"]] = np.nan
    with h5py.File(hbn_h5, "r") as h:
        subj = h["subject"][:]
    code = {"F": 0, "M": 1}
    sex = np.array([code.get(sexmap.get(ids[i], "?"), -1) for i in subj], dtype=np.int64)
    age = np.array([agemap.get(ids[i], np.nan) for i in subj], dtype=np.float64)
    return sex, age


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


def fit_regressor(emb, y, device, seed, steps=600, wd=1e-3):
    """Ridge-ish linear regression via full-batch Adam on standardized targets."""
    torch.manual_seed(seed)
    Xt = torch.as_tensor(emb, dtype=torch.float32, device=device)
    ymu, ysd = float(np.mean(y)), float(np.std(y) + 1e-8)
    yt = torch.as_tensor((y - ymu) / ysd, dtype=torch.float32, device=device)[:, None]
    lin = torch.nn.Linear(Xt.shape[1], 1).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); ((lin(Xt) - yt) ** 2).mean().backward(); opt.step()
    return lin, ymu, ysd


@torch.no_grad()
def probe_r(lin, ymu, ysd, emb, y, device, n_boot, seed):
    """Pearson r and MAE (years) of predicted vs true, with bootstrap CI on r."""
    pred = lin(torch.as_tensor(emb, dtype=torch.float32, device=device)).cpu().numpy()[:, 0] * ysd + ymu
    def r(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a @ b) / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))
    point = r(pred, y); mae = float(np.abs(pred - y).mean())
    rng = np.random.default_rng(seed); n = len(y)
    boot = [r(pred[idx], y[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return point, mae, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--base-ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--cond-ckpt", default="runs/phase3/conditioned_prior.pt")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--hbn-dir", default=os.environ.get("BIODIFF_HBN_DIR", "data/raw/HBN_EEG_R1/data"),
                    help="HBN EEG release folder, for the participants table (default: $BIODIFF_HBN_DIR)")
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

    # --- real HBN with sex + age labels, subject-level split ----------------
    sex, age = hbn_labels(Path(args.hbn), args.hbn_dir)
    labeled = (sex >= 0) & np.isfinite(age)
    with h5py.File(args.hbn, "r") as h:
        split = h["split"][:]
        tr_idx = np.flatnonzero((split == 0) & labeled)
        va_idx = np.flatnonzero((split == 1) & labeled)
        if len(tr_idx) > args.n_probe_train:
            tr_idx = np.sort(rng.choice(tr_idx, args.n_probe_train, replace=False))
        x_tr = h["x"][tr_idx][:, reidx].astype(np.float32)
        x_va = h["x"][va_idx][:, reidx].astype(np.float32)
        rp = np.flatnonzero(split == 0)
        rp = np.sort(rng.choice(rp, size=min(args.n_pretrain, len(rp)), replace=False))
        x_real_pre = h["x"][rp][:, reidx].astype(np.float32)
    sex_tr, sex_va = sex[tr_idx], sex[va_idx]
    age_tr, age_va = age[tr_idx], age[va_idx]
    log.info("real HBN: probe-train %d (F%d/M%d) | val %d | age %.1f-%.1f (mean %.1f)",
             len(sex_tr), int((sex_tr == 0).sum()), int((sex_tr == 1).sum()), len(sex_va),
             float(age_va.min()), float(age_va.max()), float(age_va.mean()))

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
    report = {"config": vars(args), "pop_map": pop_map, "n_val": int(len(sex_va)),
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
        # sex (classification, balanced acc)
        accs, los, his = [], [], []
        for ps in args.probe_seeds:
            lin = fit_probe(emb_tr, sex_tr, 2, device, seed=ps)
            pt, lo, hi = probe_bacc(lin, emb_va, sex_va, device, args.n_boot, seed=ps)
            accs.append(pt); los.append(lo); his.append(hi)
        # age (regression, Pearson r + MAE) -- the SPECTRAL target
        rs, maes, rlo, rhi = [], [], [], []
        for ps in args.probe_seeds:
            reg, ym, ys = fit_regressor(emb_tr, age_tr, device, seed=ps)
            r, mae_yr, lo_r, hi_r = probe_r(reg, ym, ys, emb_va, age_va, device, args.n_boot, seed=ps)
            rs.append(r); maes.append(mae_yr); rlo.append(lo_r); rhi.append(hi_r)
        report["arms"][name] = {
            "pretrain_mse": mse,
            "sex_bacc": float(np.mean(accs)), "sex_ci_lo": float(np.mean(los)), "sex_ci_hi": float(np.mean(his)),
            "age_r": float(np.mean(rs)), "age_mae": float(np.mean(maes)),
            "age_ci_lo": float(np.mean(rlo)), "age_ci_hi": float(np.mean(rhi)),
        }
        log.info("PROBE %-12s | sex bacc %.3f CI[%.3f,%.3f] | age r %.3f CI[%.3f,%.3f] MAE %.2fyr",
                 name, np.mean(accs), np.mean(los), np.mean(his),
                 np.mean(rs), np.mean(rlo), np.mean(rhi), np.mean(maes))

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    a = report["arms"]
    order = [k for k in ("scratch", "base_synth", "cond_sdedit", "real_pretrain") if k in a]
    log.info("=" * 78)
    log.info("VERDICT: transfer if synth > scratch. Key Q: does cond_sdedit beat base_synth on AGE")
    log.info("(spectral -- where B2's aperiodic gain should matter) more than on SEX (spatial)?")
    log.info("  %-12s | %-22s | %-22s", "arm", "sex balanced-acc", "age Pearson r (MAE yr)")
    for k in order:
        d = a[k]
        log.info("  %-12s | %.3f [%.3f,%.3f]      | %.3f [%.3f,%.3f]  (%.2f)",
                 k, d["sex_bacc"], d["sex_ci_lo"], d["sex_ci_hi"],
                 d["age_r"], d["age_ci_lo"], d["age_ci_hi"], d["age_mae"])
    if "cond_sdedit" in a and "base_synth" in a:
        cs, bs = a["cond_sdedit"], a["base_synth"]
        log.info("  cond_sdedit - base_synth:  sex %+.3f | age r %+.3f  <- is the age gain bigger?",
                 cs["sex_bacc"] - bs["sex_bacc"], cs["age_r"] - bs["age_r"])


def _plot(report, path):
    a = report["arms"]
    order = [k for k in ("scratch", "base_synth", "cond_sdedit", "real_pretrain") if k in a]
    colors = {"scratch": "C7", "base_synth": "C0", "cond_sdedit": "C2", "real_pretrain": "C3"}
    xs = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # sex (spatial): balanced accuracy
    ax = axes[0]
    ax.bar(xs, [a[k]["sex_bacc"] for k in order], color=[colors[k] for k in order])
    for i, k in enumerate(order):
        ax.plot([i, i], [a[k]["sex_ci_lo"], a[k]["sex_ci_hi"]], color="k", lw=1.5)
    ax.axhline(report["chance_balanced"], ls=":", color="k", label="chance")
    ax.set_xticks(xs); ax.set_xticklabels(order, rotation=15)
    ax.set_ylabel("balanced accuracy"); ax.set_title("SEX (spatial task)"); ax.legend(fontsize=8)
    # age (spectral): Pearson r
    ax = axes[1]
    ax.bar(xs, [a[k]["age_r"] for k in order], color=[colors[k] for k in order])
    for i, k in enumerate(order):
        ax.plot([i, i], [a[k]["age_ci_lo"], a[k]["age_ci_hi"]], color="k", lw=1.5)
    ax.axhline(0, ls=":", color="k")
    ax.set_xticks(xs); ax.set_xticklabels(order, rotation=15)
    ax.set_ylabel("age prediction r"); ax.set_title("AGE (spectral task)")
    fig.suptitle("B3: real-data downstream transfer by pretraining corpus")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
