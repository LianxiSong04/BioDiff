"""Pretext comparison: is the B3 transfer verdict specific to masked reconstruction?

    uv run python scripts/26_pretext_compare.py --smoke   # both caches, a few minutes
    uv run python scripts/26_pretext_compare.py           # the real run (~1 h, NO generation)

Script 23 (runs/phase3/b3_controls.json, runs/phase4/b3_controls.json) found that
random per-parcel 1/f sources pushed through the HBN lead field (pink_synth) beat
every simulator arm on the real downstream probes (sex 0.803 / age r 0.520 against
base_synth 0.731/0.421 under the Phase 1 prior and 0.765/0.450 under the broadband
retrain) and matched real-data pretraining (0.785/0.512). Its corpus statistics
suggest why: every simulator arm carries an alpha peak about +2 log10 above the
aperiodic line at the scalp (real HBN +0.37), so masked block reconstruction of a
near-sinusoid is easy (loss 0.08-0.11) and teaches little, where the broadband
corpora are hard (0.13-0.28) and transfer.

That explanation is about the PRETEXT as much as the corpus: a task that cannot be
won by sinusoid interpolation might rank the arms differently. This script reruns
script 23's probe protocol on the SAME cached corpora under three pretexts, all on
the same ConvEncoder (embed() = mean+std over time of the last feature map):

  masked       script 23's masked block reconstruction, copied exactly (mask ratio 0.5,
               patch 25, 150 epochs, batch 64, Adam 1e-3): the replication control
  contrastive  SimCLR instance discrimination: two augmented views -> embed() -> 2-layer
               MLP projection head -> NT-Xent (tau 0.1) over the 2B views of the batch.
               Views: circular time shift U[-125, 125], 10% channel dropout, Gaussian
               noise at 10% of the window RMS, per-channel scaling U[0.8, 1.2]
  forecast     masked reconstruction whose mask is the FUTURE: the last 20% of samples
               of EVERY channel are hidden and the loss is the MSE on that block only;
               isolates whether the mask structure (scattered blocks vs one future
               block that no other channel can fill in) is what matters

Nothing is generated: the arms are loaded from the caches script 23 wrote (--caches,
one short --tags label each; 'scratch' needs no corpus). The real-HBN probe set is
drawn with script 23's rng order and --seed, so the probe-train windows and the
held-out validation subjects are identical (checked: the replayed real_pretrain draw
must equal the cached arm), and the bootstrap uses the same --boot-seed, so every
contrast is paired across arms, pretexts and tags on shared draws.

Reads, per (tag, pretext, arm): sex balanced accuracy and age Pearson r (point over
pretrain x probe seeds, seed sd, subject-level and window-level bootstrap CIs), the
final pretraining loss, script 23's paired contrasts, each arm's paired contrast
against the masked pretext, and a VERDICT per (pretext, tag): (a) does pink >=
simulator still hold, (b) Spearman rank correlation of the arm means against masked
reconstruction, (c) which pretext gives the best real_pretrain upper bound.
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
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import load_config  # noqa: E402
from biodiff.evaluation.realism import welch_psd  # noqa: E402
from biodiff.fm import (ConvEncoder, MaskedAutoencoder, ProjectionHead, augment_view,  # noqa: E402
                        block_mask, future_mask, make_view_generators, nt_xent, rms_normalize)
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.inverse.refine import free_cuda  # noqa: E402

log = logging.getLogger("pretext")

HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
ARM_ORDER = ["scratch", "pink_synth", "pinkreal_synth", "base_synth", "base_sdedit",
             "cond_sdedit", "spectral_only", "real_pretrain"]
CORPUS_ARMS = ARM_ORDER[1:]  # everything but scratch is a pretraining corpus
SIM_ARMS = ["base_synth", "base_sdedit", "cond_sdedit", "spectral_only"]  # simulator-derived
CONTRASTS = [  # script 23's list + real_pretrain-pink_synth; (A, B) -> A - B on shared draws
    ("pink_synth", "scratch"), ("pinkreal_synth", "scratch"),
    ("base_synth", "pink_synth"), ("base_synth", "pinkreal_synth"),
    ("base_sdedit", "base_synth"), ("cond_sdedit", "base_sdedit"), ("cond_sdedit", "base_synth"),
    ("spectral_only", "base_synth"), ("real_pretrain", "base_synth"),
    ("cond_sdedit", "spectral_only"), ("real_pretrain", "pink_synth"),
]
PRETEXTS = ["masked", "contrastive", "forecast"]
LOSS_KIND = {"masked": "masked-block MSE", "contrastive": "NT-Xent", "forecast": "future-block MSE"}
PEAK_BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (15.0, 30.0)}


# --- data (verbatim from scripts/23_b3_controls.py) -----------------------------
def hbn_labels(hbn_h5: Path, hbn_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-window (sex 0=F/1=M/-1=unknown, age float/nan) via the ingest file order."""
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


# --- pretexts -------------------------------------------------------------------
def pretrain_recon(corpus_uV, n_ch, epochs, batch, lr, device, seed, make_mask):
    """Script 23's pretrain_encoder loop, verbatim, with the mask factory as the only
    parameter: masked -> block_mask (scattered (channel, patch) blocks), forecast ->
    future_mask (the last 20% of every channel). Returns (encoder, final epoch loss)."""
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
            mask = make_mask(xb.shape, gen)
            recon, tgt = mae(xb, mask)
            loss = mae.masked_mse(recon, tgt, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        last = float(np.mean(losses))
    del X; free_cuda()
    return mae.encoder, last


def pretrain_contrastive(corpus_uV, n_ch, epochs, batch, lr, device, seed, temperature=0.1):
    """SimCLR on the same encoder: two augmented views of every window in the batch go
    through ONE forward pass (2B rows, so BatchNorm sees both views), embed() -> head ->
    NT-Xent. Same epochs / batch / optimizer / lr as the reconstruction pretexts."""
    enc = ConvEncoder(n_ch).to(device)
    head = ProjectionHead(enc.embed_dim, 128, 64).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=lr)
    X = torch.as_tensor(corpus_uV, device=device, dtype=torch.float32)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    gens = make_view_generators(seed, device)
    enc.train(); head.train()
    last = 0.0
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=gen, device=device)
        losses = []
        for s0 in range(0, len(X), batch):
            xb = rms_normalize(X[perm[s0:s0 + batch]])
            if len(xb) < 2:
                continue  # NT-Xent needs at least one negative
            views = torch.cat([augment_view(xb, gens), augment_view(xb, gens)], 0)
            z = head(enc.embed(views))
            loss = nt_xent(z[:len(xb)], z[len(xb):], temperature)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        last = float(np.mean(losses))
    del X, head; free_cuda()
    return enc, last


def pretrain(pretext, corpus_uV, n_ch, args, device, seed):
    if pretext == "masked":
        return pretrain_recon(corpus_uV, n_ch, args.epochs, args.pre_batch, args.pre_lr, device, seed,
                              lambda shape, gen: block_mask(shape, args.mask_ratio, args.patch_len, gen, device))
    if pretext == "forecast":
        return pretrain_recon(corpus_uV, n_ch, args.epochs, args.pre_batch, args.pre_lr, device, seed,
                              lambda shape, gen: future_mask(shape, args.future_frac, device))
    if pretext == "contrastive":
        return pretrain_contrastive(corpus_uV, n_ch, args.epochs, args.pre_batch, args.pre_lr, device, seed,
                                    args.temperature)
    raise ValueError(f"unknown pretext {pretext!r}; choose from {PRETEXTS}")


# --- probe (verbatim from scripts/23_b3_controls.py) ----------------------------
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


def pearson_r(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def probe_encoder(enc, x_tr, x_va, sex_tr, age_tr, probe_seeds, device):
    """Script 23's frozen-encoder probe block: -> [(probe_seed, sex pred, age pred)]."""
    emb_tr = embed_all(enc, x_tr, device)
    emb_va = embed_all(enc, x_va, device)
    mu, sd = emb_tr.mean(0), emb_tr.std(0) + 1e-6
    emb_tr = (emb_tr - mu) / sd; emb_va = (emb_va - mu) / sd
    emb_va_t = torch.as_tensor(emb_va, dtype=torch.float32, device=device)
    out = []
    for qs in probe_seeds:
        lin = fit_probe(emb_tr, sex_tr, 2, device, seed=qs)
        reg, ym, ys = fit_regressor(emb_tr, age_tr, device, seed=qs)
        with torch.no_grad():
            p_sex = lin(emb_va_t).argmax(1).cpu().numpy()
            p_age = reg(emb_va_t).cpu().numpy()[:, 0] * ys + ym
        out.append((qs, p_sex, p_age))
    del emb_va_t
    return out


# --- spectral helpers (verbatim from scripts/23_b3_controls.py) -----------------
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


def corpus_stats(x_uV, fs) -> dict:
    """Aperiodic exponent (mean PSD over windows+channels, 2-45 Hz) + amplitude of a corpus."""
    f, p = welch_psd(x_uV, fs)
    fit = fit_aperiodic_peaks(p, f)
    return {"exponent": fit["exponent"], "alpha_pw": fit["alpha_pw"],
            "amp_uV": float(np.median(x_uV.std(-1)))}


def _retry_oom(fn, what, wait=60):
    """The GPU may be shared: on CUDA OOM free the cache, wait, retry exactly once."""
    try:
        return fn()
    except torch.cuda.OutOfMemoryError:
        log.warning("CUDA OOM during %s -- freeing and retrying once in %d s", what, wait)
    # retry OUTSIDE the except block: while the handler runs, the in-flight traceback pins the
    # failed call's frames (and their GPU tensors), so free_cuda() could not release them.
    free_cuda(); time.sleep(wait)
    return fn()


# --- corpus caches (read-only; layout as written by scripts/23 CorpusCache) -----
def load_cache(path: Path, n_windows: int) -> tuple[dict, dict]:
    """-> ({arm: (n, 128, 500) float32 uV}, attrs). n_windows 0 = every window."""
    with h5py.File(path, "r") as h:
        missing = [a for a in CORPUS_ARMS if a not in h]
        if missing:
            raise SystemExit(f"cache {path} lacks arms {missing}; run scripts/23_b3_controls.py first")
        arms = {a: (h[a][:n_windows] if n_windows else h[a][:]).astype(np.float32) for a in CORPUS_ARMS}
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in h.attrs.items()}
    shapes = {a: tuple(x.shape) for a, x in arms.items()}
    if len(set(shapes.values())) != 1:
        raise SystemExit(f"cache {path}: arm shapes differ: {shapes}")
    return arms, attrs


# --- bootstrap machinery (verbatim from scripts/23_b3_controls.py) --------------
def subject_boot_weights(subj, n_boot, seed):
    """(n_boot, n_win) multiplicity weights from resampling SUBJECTS with replacement."""
    uniq, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    counts = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws]).astype(np.float64)
    return counts[:, inv], len(uniq)


def window_boot_weights(n, n_boot, seed):
    """(n_boot, n_win) multiplicity weights from resampling WINDOWS with replacement."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)


def weighted_bacc(W, pred, y):
    """Balanced accuracy on every weighted resample at once. W (B, n) -> (B,)."""
    correct = (pred == y).astype(np.float64)
    terms = []
    for c in np.unique(y):
        m = (y == c).astype(np.float64)
        den = W @ m
        terms.append(np.where(den > 0, (W @ (correct * m)) / np.maximum(den, 1e-12), np.nan))
    return np.nanmean(np.stack(terms, 0), axis=0)


def weighted_r(W, p, y):
    """Pearson r on every weighted resample at once. W (B, n) -> (B,)."""
    sw = W.sum(1)
    mp, my = (W @ p) / sw, (W @ y) / sw
    cov = (W @ (p * y)) / sw - mp * my
    vp = (W @ (p * p)) / sw - mp ** 2
    vy = (W @ (y * y)) / sw - my ** 2
    return cov / np.sqrt(np.maximum(vp * vy, 1e-24))


def _ci(boot):
    return [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))]


def seed_sd(v):
    """Sample SD across pretrain seeds (nan with a single seed)."""
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def _tag(ci):
    lo, hi = ci
    return ">0" if lo > 0 else ("<0" if hi < 0 else "~0")


def summarize_arm(combos, losses, Ws, Ww, sex_va, age_va, pretrain_seeds):
    """Script 23's per-arm metrics block. combos: [(pretrain_seed, probe_seed, p_sex, p_age)].
    -> (json dict, {"sex_subj", "age_subj", "sex_win", "age_win"} bootstrap vectors)."""
    sex_pc = [balanced_acc(sex_va, c[2]) for c in combos]
    age_pc = [pearson_r(c[3], age_va) for c in combos]
    mae_pc = [float(np.abs(c[3] - age_va).mean()) for c in combos]
    per_ps = {ps: [i for i, c in enumerate(combos) if c[0] == ps] for ps in pretrain_seeds}
    sex_ps = [np.mean([sex_pc[i] for i in ix]) for ix in per_ps.values()]
    age_ps = [np.mean([age_pc[i] for i in ix]) for ix in per_ps.values()]
    b = {"sex_subj": np.mean([weighted_bacc(Ws, c[2], sex_va) for c in combos], 0),
         "age_subj": np.mean([weighted_r(Ws, c[3], age_va) for c in combos], 0),
         "sex_win": np.mean([weighted_bacc(Ww, c[2], sex_va) for c in combos], 0),
         "age_win": np.mean([weighted_r(Ww, c[3], age_va) for c in combos], 0)}
    out = {
        "pretrain_loss": losses, "n_combos": len(combos),
        "sex_bacc": float(np.mean(sex_pc)), "sex_seed_sd": seed_sd(sex_ps),
        "sex_subj_ci": _ci(b["sex_subj"]), "sex_win_ci": _ci(b["sex_win"]),
        "sex_per_combo": [{"pretrain_seed": c[0], "probe_seed": c[1], "bacc": v} for c, v in zip(combos, sex_pc)],
        "age_r": float(np.mean(age_pc)), "age_seed_sd": seed_sd(age_ps), "age_mae": float(np.mean(mae_pc)),
        "age_subj_ci": _ci(b["age_subj"]), "age_win_ci": _ci(b["age_win"]),
        "age_per_combo": [{"pretrain_seed": c[0], "probe_seed": c[1], "r": v, "mae": m}
                          for c, v, m in zip(combos, age_pc, mae_pc)],
    }
    return out, b


def paired(arms_out, boot, a, b_):
    return {"a": a, "b": b_,
            "sex_diff": arms_out[a]["sex_bacc"] - arms_out[b_]["sex_bacc"],
            "sex_ci": _ci(boot[a]["sex_subj"] - boot[b_]["sex_subj"]),
            "sex_win_ci": _ci(boot[a]["sex_win"] - boot[b_]["sex_win"]),
            "age_diff": arms_out[a]["age_r"] - arms_out[b_]["age_r"],
            "age_ci": _ci(boot[a]["age_subj"] - boot[b_]["age_subj"]),
            "age_win_ci": _ci(boot[a]["age_win"] - boot[b_]["age_win"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml", help="only for the HBN operator (channel order), fs, device")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--hbn-dir", default=os.environ.get("BIODIFF_HBN_DIR", "data/raw/HBN_EEG_R1/data"),
                    help="HBN EEG release folder, for the participants table (default: $BIODIFF_HBN_DIR)")
    ap.add_argument("--caches", nargs="+", default=["data/phase3/b3_corpora.h5", "data/phase4/b3_corpora.h5"],
                    help="corpus caches written by scripts/23_b3_controls.py (read-only)")
    ap.add_argument("--tags", nargs="+", default=["phase1", "phase4"], help="one short label per cache")
    ap.add_argument("--ref-jsons", nargs="*", default=["runs/phase3/b3_controls.json", "runs/phase4/b3_controls.json"],
                    help="script 23 results per cache, for the masked-pretext replication check (optional)")
    ap.add_argument("--pretexts", nargs="+", default=PRETEXTS, choices=PRETEXTS)
    ap.add_argument("--n-windows", type=int, default=0, help="use only the first n windows of every corpus (0 = all)")
    ap.add_argument("--n-pretrain", type=int, default=1024,
                    help="script 23's n_pretrain: replays its rng draw order (probe-set identity check)")
    ap.add_argument("--n-probe-train", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--pre-batch", type=int, default=64)
    ap.add_argument("--pre-lr", type=float, default=1e-3)
    ap.add_argument("--mask-ratio", type=float, default=0.5)
    ap.add_argument("--patch-len", type=int, default=25)
    ap.add_argument("--future-frac", type=float, default=0.2, help="forecast: fraction of samples hidden at the end")
    ap.add_argument("--temperature", type=float, default=0.1, help="contrastive: NT-Xent temperature")
    ap.add_argument("--pretrain-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--probe-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=1234, help="fixed: same draws for every arm/pretext/tag (paired)")
    ap.add_argument("--seed", type=int, default=0, help="script 23's --seed (same probe windows / val subjects)")
    ap.add_argument("--out", default="runs/phase4/pretext_compare.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:  # shrink everything the user did not set explicitly; caches stay as given
        smoke = {"n_windows": 64, "n_probe_train": 256, "epochs": 5, "n_boot": 100, "pretrain_seeds": [0],
                 "out": "runs/phase4/pretext_compare_smoke.json"}
        for k, v in smoke.items():
            if getattr(args, k) == ap.get_default(k):
                setattr(args, k, v)
    if len(args.caches) != len(args.tags):
        raise SystemExit(f"--caches ({len(args.caches)}) and --tags ({len(args.tags)}) must pair up")
    if len(args.ref_jsons) not in (0, len(args.caches)):
        log.warning("--ref-jsons does not pair with --caches; skipping the replication check")
        args.ref_jsons = []
    t_start = time.time(); timings = {}

    cfg = load_config(args.config); device = cfg.train.device; fs = float(cfg.simulate.fs)
    rng = np.random.default_rng(args.seed)
    fwd, reidx = build_operator(cfg)
    n_ch = fwd.n_channels

    # --- real HBN with sex + age labels, subject-level split: script 23's draw order ----
    # (probe-train -> real-pretrain -> NMM inits). The first draw fixes the probe set; the
    # second is replayed only to prove the stream is script 23's (it must reproduce the
    # cached real_pretrain arm); the third needs no replay (nothing after it is drawn here).
    t0 = time.time()
    sex, age = hbn_labels(Path(args.hbn), args.hbn_dir)
    labeled = (sex >= 0) & np.isfinite(age)
    with h5py.File(args.hbn, "r") as h:
        split, subject = h["split"][:], h["subject"][:]
        tr_idx = np.flatnonzero((split == 0) & labeled)
        va_idx = np.flatnonzero((split == 1) & labeled)
        if len(tr_idx) > args.n_probe_train:
            tr_idx = np.sort(rng.choice(tr_idx, args.n_probe_train, replace=False))
        x_tr = h["x"][tr_idx][:, reidx].astype(np.float32)
        x_va = h["x"][va_idx][:, reidx].astype(np.float32)
        rp = np.flatnonzero(split == 0)
        rp = np.sort(rng.choice(rp, size=min(args.n_pretrain, len(rp)), replace=False))
        n_chk = min(8, len(rp))
        real_replay = h["x"][rp[:n_chk]][:, reidx].astype(np.float32)  # for the identity check
    sex_tr, sex_va = sex[tr_idx], sex[va_idx]
    age_tr, age_va = age[tr_idx], age[va_idx]
    subj_va = subject[va_idx]
    log.info("real HBN: probe-train %d (F%d/M%d) | val %d windows from %d subjects | age %.1f-%.1f (mean %.1f)",
             len(sex_tr), int((sex_tr == 0).sum()), int((sex_tr == 1).sum()), len(sex_va),
             len(np.unique(subj_va)), float(age_va.min()), float(age_va.max()), float(age_va.mean()))
    timings["load_real_s"] = time.time() - t0

    # --- scratch: pretext-independent, computed once and shared by every (tag, pretext) ----
    t0 = time.time()
    scratch_preds = []
    for ps in args.pretrain_seeds:
        torch.manual_seed(args.seed + 11 + ps)  # same init as script 23's scratch arm
        enc = ConvEncoder(n_ch).to(device)
        scratch_preds += [(ps, qs, p_sex, p_age) for qs, p_sex, p_age in
                          probe_encoder(enc, x_tr, x_va, sex_tr, age_tr, args.probe_seeds, device)]
        del enc; free_cuda()
    log.info("arm scratch (shared): sex bacc %.3f | age r %.3f  [%.0fs]",
             np.mean([balanced_acc(sex_va, c[2]) for c in scratch_preds]),
             np.mean([pearson_r(c[3], age_va) for c in scratch_preds]), time.time() - t0)
    timings["scratch_s"] = time.time() - t0

    # --- per cache: load arms, pretrain under every pretext, probe --------------------
    preds = {}  # (tag, pretext) -> arm -> [(pretrain_seed, probe_seed, p_sex, p_age)]
    losses = {}  # (tag, pretext) -> arm -> {pretrain_seed: final loss}
    caches_out, stats_out = {}, {}
    for tag, cache in zip(args.tags, args.caches):
        t0 = time.time()
        arms, attrs = load_cache(Path(cache), args.n_windows)
        n_win = len(next(iter(arms.values())))
        log.info("[%s] loaded %d arms x %d windows from %s (base_ckpt %s, e_base %.3f, e_real %.3f)", tag,
                 len(arms), n_win, cache, attrs.get("base_ckpt"), attrs.get("e_base", np.nan), attrs.get("e_real", np.nan))
        same = bool(np.array_equal(arms["real_pretrain"][:n_chk], real_replay[:min(n_chk, n_win)]))
        if same:
            log.info("[%s] probe-set identity check PASSED: the replayed real_pretrain draw equals the cached arm, "
                     "so this run's probe-train windows and val subjects are script 23's", tag)
        elif args.smoke or args.n_probe_train != 4000 or int(attrs.get("n_pretrain", -1)) != args.n_pretrain:
            log.info("[%s] probe-set identity check not applicable (n_probe_train %d / n_pretrain %d differ from "
                     "the cache's run); the probe set is a different draw", tag, args.n_probe_train, args.n_pretrain)
        else:
            log.warning("[%s] probe-set identity check FAILED: the replayed real_pretrain draw differs from the "
                        "cached arm -> the probe set is NOT script 23's (wrong --seed / --hbn?)", tag)
        stats = {a: corpus_stats(arms[a], fs) for a in CORPUS_ARMS}
        for a in CORPUS_ARMS:
            log.info("[%s] corpus %-14s exponent %.3f | alpha pw %+.3f | median ch std %.2f uV", tag, a,
                     stats[a]["exponent"], stats[a]["alpha_pw"], stats[a]["amp_uV"])
        caches_out[tag] = {"path": str(cache), "n_windows_used": int(n_win), "attrs": attrs,
                           "probe_set_identity_check": "passed" if same else "n/a" if args.smoke else "FAILED"}
        stats_out[tag] = stats
        timings[f"load_{tag}_s"] = time.time() - t0

        for pretext in args.pretexts:
            key = (tag, pretext)
            preds[key] = {"scratch": scratch_preds}
            losses[key] = {"scratch": {str(ps): float("nan") for ps in args.pretrain_seeds}}
            t_pt = time.time()
            for arm in CORPUS_ARMS:
                preds[key][arm], losses[key][arm] = [], {}
                for ps in args.pretrain_seeds:
                    t0 = time.time()

                    def _pretrain(corpus=arms[arm], ps=ps, pretext=pretext):
                        # re-seed inside the callable so an OOM retry reproduces the same init
                        torch.manual_seed(args.seed + 11 + ps)
                        return pretrain(pretext, corpus, n_ch, args, device, args.seed + 11 + ps)
                    enc, loss = _retry_oom(_pretrain, f"{tag}/{pretext} pretraining {arm} seed {ps}")
                    losses[key][arm][str(ps)] = loss
                    combos = [(ps, qs, p_sex, p_age) for qs, p_sex, p_age in
                              probe_encoder(enc, x_tr, x_va, sex_tr, age_tr, args.probe_seeds, device)]
                    preds[key][arm] += combos
                    del enc; free_cuda()
                    log.info("[%s/%s] arm %-14s seed %d | loss %.3f | sex bacc %.3f | age r %.3f  [%.0fs]",
                             tag, pretext, arm, ps, loss, np.mean([balanced_acc(sex_va, c[2]) for c in combos]),
                             np.mean([pearson_r(c[3], age_va) for c in combos]), time.time() - t0)
            timings[f"pretrain_probe_{tag}_{pretext}_s"] = time.time() - t_pt
        del arms; free_cuda()

    # --- metrics: point, seed sd, subject + window bootstrap, paired contrasts ---------
    t0 = time.time()
    Ws, n_subj = subject_boot_weights(subj_va, args.n_boot, args.boot_seed)
    Ww = window_boot_weights(len(sex_va), args.n_boot, args.boot_seed)
    results, boots = {}, {}
    for (tag, pretext), by_arm in preds.items():
        arms_out, boot = {}, {}
        for arm in ARM_ORDER:
            arms_out[arm], boot[arm] = summarize_arm(by_arm[arm], losses[(tag, pretext)][arm], Ws, Ww,
                                                     sex_va, age_va, args.pretrain_seeds)
        contrasts = {f"{a}-{b_}": paired(arms_out, boot, a, b_) for a, b_ in CONTRASTS}
        results.setdefault(tag, {})[pretext] = {"loss_kind": LOSS_KIND[pretext], "arms": arms_out,
                                                "contrasts": contrasts}
        boots[(tag, pretext)] = (arms_out, boot)
    # each arm against the masked pretext (same tag), paired on the shared draws
    for (tag, pretext), (arms_out, boot) in boots.items():
        if "masked" in results[tag] and pretext != "masked":
            m_out, m_boot = boots[(tag, "masked")]
            results[tag][pretext]["vs_masked"] = {
                arm: {"sex_diff": arms_out[arm]["sex_bacc"] - m_out[arm]["sex_bacc"],
                      "sex_ci": _ci(boot[arm]["sex_subj"] - m_boot[arm]["sex_subj"]),
                      "age_diff": arms_out[arm]["age_r"] - m_out[arm]["age_r"],
                      "age_ci": _ci(boot[arm]["age_subj"] - m_boot[arm]["age_subj"])}
                for arm in CORPUS_ARMS}
    timings["bootstrap_s"] = time.time() - t0

    # --- replication check of the masked pretext against script 23's stored numbers -------
    replication = {}
    for tag, ref in zip(args.tags, args.ref_jsons):
        if args.smoke or "masked" not in results.get(tag, {}) or not Path(ref).exists():
            continue
        try:
            ref_arms = json.load(open(ref))["arms"]
        except (OSError, KeyError, json.JSONDecodeError) as e:
            log.warning("[%s] cannot read %s for the replication check: %s", tag, ref, e)
            continue
        mine = results[tag]["masked"]["arms"]
        rows = {a: {"sex_here": mine[a]["sex_bacc"], "sex_ref": ref_arms[a]["sex_bacc"],
                    "age_here": mine[a]["age_r"], "age_ref": ref_arms[a]["age_r"]}
                for a in ARM_ORDER if a in ref_arms}
        replication[tag] = {"ref": str(ref), "arms": rows,
                            "max_abs_sex_diff": max(abs(r["sex_here"] - r["sex_ref"]) for r in rows.values()),
                            "max_abs_age_diff": max(abs(r["age_here"] - r["age_ref"]) for r in rows.values())}

    verdict = _verdict_data(results, args.tags, args.pretexts)
    timings["total_s"] = time.time() - t_start
    report = {
        "config": vars(args), "n_val": int(len(sex_va)), "n_val_subjects": int(n_subj), "chance_balanced": 0.5,
        "arm_order": ARM_ORDER, "sim_arms": SIM_ARMS, "pretexts": args.pretexts, "tags": args.tags,
        "scratch_shared": "scratch is pretext-independent: computed once, shared by every (tag, pretext)",
        "caches": caches_out, "corpus_stats": stats_out, "results": results, "replication_vs_script23": replication,
        "verdict": verdict, "timings": timings,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


# --- verdict --------------------------------------------------------------------
def _verdict_data(results, tags, pretexts):
    """Per (tag, pretext): (a) pink >= simulator, (b) rank agreement with masked, (c) best
    real_pretrain pretext per tag."""
    out = {}
    for tag in tags:
        out[tag] = {}
        masked = results[tag].get("masked")
        for pretext in pretexts:
            r = results[tag][pretext]; a, c = r["arms"], r["contrasts"]
            d = {}
            for task, key in (("sex", "sex_bacc"), ("age", "age_r")):
                best_sim = max(SIM_ARMS, key=lambda k: a[k][key])
                bp, bpr = c["base_synth-pink_synth"], c["base_synth-pinkreal_synth"]
                d[task] = {
                    "pink_point": a["pink_synth"][key], "best_sim_arm": best_sim, "best_sim_point": a[best_sim][key],
                    "pink_ge_every_sim_arm": bool(a["pink_synth"][key] >= a[best_sim][key]),
                    "base_minus_pink": bp[f"{task}_diff"], "base_minus_pink_tag": _tag(bp[f"{task}_ci"]),
                    "base_minus_pinkreal": bpr[f"{task}_diff"], "base_minus_pinkreal_tag": _tag(bpr[f"{task}_ci"]),
                    "real_pretrain_point": a["real_pretrain"][key],
                }
                if masked is not None:
                    x = [masked["arms"][k][key] for k in ARM_ORDER]
                    y = [a[k][key] for k in ARM_ORDER]
                    d[task]["spearman_vs_masked"] = float(spearmanr(x, y).statistic) if pretext != "masked" else 1.0
                    d[task]["arm_ranking"] = sorted(ARM_ORDER, key=lambda k: -a[k][key])
            out[tag][pretext] = d
        out[tag]["best_pretext_for_real_pretrain"] = {
            task: max(pretexts, key=lambda p: results[tag][p]["arms"]["real_pretrain"][key])
            for task, key in (("sex", "sex_bacc"), ("age", "age_r"))}
    return out


def _verdict(report):
    v = report["verdict"]
    log.info("=" * 110)
    log.info("VERDICT  (point = mean over pretrain x probe seeds; [CI] = SUBJECT-level bootstrap over %d held-out "
             "subjects; (sd) = across pretrain seeds; {CI} = window-level)", report["n_val_subjects"])
    for tag in report["tags"]:
        for pretext in report["pretexts"]:
            r = report["results"][tag][pretext]; a, c = r["arms"], r["contrasts"]
            log.info("-" * 110)
            log.info("[%s / %s]  loss = %s", tag, pretext, r["loss_kind"])
            log.info("  %-14s | %-38s | %-38s | %-6s | %s", "arm", "sex balanced-acc", "age Pearson r", "MAE yr", "final loss")
            for k in report["arm_order"]:
                d = a[k]
                lo = [x for x in d["pretrain_loss"].values() if np.isfinite(x)]
                log.info("  %-14s | %.3f [%.3f,%.3f] (%.3f) {%.3f,%.3f} | %.3f [%.3f,%.3f] (%.3f) {%.3f,%.3f} | %.2f   | %s",
                         k, d["sex_bacc"], *d["sex_subj_ci"], d["sex_seed_sd"], *d["sex_win_ci"],
                         d["age_r"], *d["age_subj_ci"], d["age_seed_sd"], *d["age_win_ci"], d["age_mae"],
                         f"{np.mean(lo):.3f}" if lo else "-")
            log.info("  %-30s | %-26s | %s", "contrast (paired, subject CI)", "sex", "age r")
            for k, d in c.items():
                log.info("  %-30s | %+.3f [%+.3f,%+.3f] %-3s | %+.3f [%+.3f,%+.3f] %s",
                         k, d["sex_diff"], *d["sex_ci"], _tag(d["sex_ci"]), d["age_diff"], *d["age_ci"], _tag(d["age_ci"]))
            if "vs_masked" in r:
                log.info("  %-30s | %-26s | %s", "arm: this pretext - masked", "sex", "age r")
                for k, d in r["vs_masked"].items():
                    log.info("  %-30s | %+.3f [%+.3f,%+.3f] %-3s | %+.3f [%+.3f,%+.3f] %s",
                             k, d["sex_diff"], *d["sex_ci"], _tag(d["sex_ci"]), d["age_diff"], *d["age_ci"], _tag(d["age_ci"]))
            d = v[tag][pretext]
            for task in ("sex", "age"):
                t = d[task]
                holds = "HOLDS" if t["pink_ge_every_sim_arm"] else "REVERSED"
                log.info("(a) [%s/%s] pink >= simulator on %s: %s  (pink %.3f vs best simulator arm %s %.3f; "
                         "base-pink %+.3f %s, base-pinkreal %+.3f %s)", tag, pretext, task, holds, t["pink_point"],
                         t["best_sim_arm"], t["best_sim_point"], t["base_minus_pink"], t["base_minus_pink_tag"],
                         t["base_minus_pinkreal"], t["base_minus_pinkreal_tag"])
                if "spearman_vs_masked" in t:
                    log.info("(b) [%s/%s] arm ranking on %s vs masked: Spearman %.2f | %s", tag, pretext, task,
                             t["spearman_vs_masked"], " > ".join(t["arm_ranking"]))
        best = v[tag]["best_pretext_for_real_pretrain"]
        log.info("(c) [%s] best real_pretrain upper bound: sex -> %s (%s) | age -> %s (%s)", tag,
                 best["sex"], " / ".join(f"{p} {report['results'][tag][p]['arms']['real_pretrain']['sex_bacc']:.3f}"
                                         for p in report["pretexts"]),
                 best["age"], " / ".join(f"{p} {report['results'][tag][p]['arms']['real_pretrain']['age_r']:.3f}"
                                         for p in report["pretexts"]))
    rep = report.get("replication_vs_script23", {})
    for tag, d in rep.items():
        log.info("replication [%s] masked pretext vs %s: max |d sex| %.3f, max |d age r| %.3f", tag, d["ref"],
                 d["max_abs_sex_diff"], d["max_abs_age_diff"])


def _plot(report, path):
    order, tags, pretexts = report["arm_order"], report["tags"], report["pretexts"]
    xs = np.arange(len(order)); w = 0.8 / max(len(tags), 1)
    fig, axes = plt.subplots(len(pretexts), 2, figsize=(15, 4.3 * len(pretexts)), squeeze=False)
    for i, pretext in enumerate(pretexts):
        for ax, key, ci_s, ylabel, title in (
            (axes[i, 0], "sex_bacc", "sex_subj_ci", "balanced accuracy", "SEX (spatial task)"),
            (axes[i, 1], "age_r", "age_subj_ci", "age prediction r", "AGE (spectral task)"),
        ):
            lo_all = []
            for j, tag in enumerate(tags):
                a = report["results"][tag][pretext]["arms"]
                pos = xs - 0.4 + w * (j + 0.5)
                vals = [a[k][key] for k in order]
                err = np.array([[v - a[k][ci_s][0], a[k][ci_s][1] - v] for k, v in zip(order, vals)]).T
                ax.bar(pos, vals, width=w * 0.9, color=f"C{j}", alpha=0.85, label=tag,
                       yerr=np.maximum(err, 0), capsize=2, error_kw={"lw": 1})
                lo_all.append(min(a[k][ci_s][0] for k in order))
            if key == "sex_bacc":
                ax.axhline(report["chance_balanced"], ls=":", color="k", label="chance")
                ax.set_ylim(min(0.45, min(lo_all) - 0.02), None)
            else:
                ax.axhline(0, ls=":", color="k")
            ax.set_xticks(xs); ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel(ylabel); ax.set_title(f"{pretext}: {title}"); ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Pretext comparison: real HBN downstream transfer by pretraining corpus "
                 "(bars = tags; error bars = 95% subject-level bootstrap CI)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
