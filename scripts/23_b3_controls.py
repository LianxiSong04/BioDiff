"""B3 with controls: WHERE does the real-data downstream transfer come from?

    uv run python scripts/23_b3_controls.py --smoke     # quick end-to-end (+ cache check)
    uv run python scripts/23_b3_controls.py             # the real run (~6-7 h, generation-bound)

Script 22 showed that pretraining an EEG encoder on the synthetic HBN-montage
corpus transfers to real held-out HBN subjects (sex +0.10, age r +0.07 over
scratch) and that the refined SDEdit corpus helps the spectral target (age) but
not the spatial one (sex). That leaves four confounds open; each gets an arm:

  (a) Simulator or just the lead field?  Any 128-channel signal pushed through L
      carries HBN volume-conduction structure. pink_synth / pinkreal_synth push
      1/f noise (no neural dynamics) through the same L. If base_synth does not
      beat them, the "biophysics" that transfers is L alone.
  (b) Does the sampling path matter?  cond_sdedit differs from base_synth in TWO
      ways (refined weights AND NMM-init SDEdit). base_sdedit runs the base prior
      on the same NMM inits, so base_sdedit - base_synth isolates the path.
  (c) Does refinement matter at a fixed path?  cond_sdedit - base_sdedit.
  (d) Is diffusion needed for the spectral gain?  spectral_only tilts the
      base_synth corpus to the real aperiodic exponent with a fixed FFT filter,
      no network. If it matches cond_sdedit on age, the age gain was a slope
      correction a filter could have done.

Arms (what the encoder was pretrained on; every synthetic arm is n_pretrain
windows of 128-ch HBN-montage scalp in uV through the avg-referenced HBN L):
  scratch         random init, no pretraining (floor)
  pink_synth      independent 1/f^e activity per parcel, e = repo noise exponent (1.0) -> L
  pinkreal_synth  same, e = aperiodic exponent fitted on the real HBN pretraining windows -> L
  base_synth      base prior (runs/phase1) sampled from noise -> L
  base_sdedit     base prior as SDEdit denoiser on NMM inits (sigma_edit) -> L
  cond_sdedit     refined population-conditioned prior as SDEdit denoiser, pop=hbn -> L
  spectral_only   base_synth scalp with its aperiodic slope tilted to the real exponent (FFT only)
  real_pretrain   real HBN train windows (upper bound)

Protocol: as script 22 (masked-block MAE pretraining, frozen linear probe of
real sex = balanced acc and age = Pearson r on real held-out-subject windows),
now with pretrain x probe seeds, SUBJECT-level bootstrap CIs (resample the
held-out subjects, not windows) and PAIRED contrasts on shared bootstrap draws.
Corpora are generated once and cached in an HDF5 file (--cache); a later run
with matching attrs loads them instead of regenerating (--regen overrides).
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
from biodiff.evaluation.realism import welch_psd  # noqa: E402
from biodiff.fm import ConvEncoder, MaskedAutoencoder, block_mask  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sample_sources, sdedit_sources  # noqa: E402
from biodiff.inverse.refine import build_trainable_denoiser, free_cuda, set_requires_grad  # noqa: E402
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet  # noqa: E402
from biodiff.projection import pink_noise, project_to_scalp  # noqa: E402

log = logging.getLogger("b3c")

HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
ARM_ORDER = ["scratch", "pink_synth", "pinkreal_synth", "base_synth", "base_sdedit",
             "cond_sdedit", "spectral_only", "real_pretrain"]
CORPUS_ARMS = ARM_ORDER[1:]  # everything but scratch is a pretraining corpus
CONTRASTS = [  # (A, B) -> A - B, paired on shared bootstrap draws
    ("pink_synth", "scratch"), ("pinkreal_synth", "scratch"),
    ("base_synth", "pink_synth"), ("base_synth", "pinkreal_synth"),
    ("base_sdedit", "base_synth"), ("cond_sdedit", "base_sdedit"), ("cond_sdedit", "base_synth"),
    ("spectral_only", "base_synth"), ("real_pretrain", "base_synth"),
    ("cond_sdedit", "spectral_only"),  # extra: needed to read (d) directly
]
CACHE_KEYS = ("n_pretrain", "sigma_edit", "gen_steps", "seed", "base_ckpt", "cond_ckpt", "pink_exponent", "hbn",
              "init_split", "init_replace")
PEAK_BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (15.0, 30.0)}
F_REF = 10.0  # tilt pivot (Hz): the spectral_only tilt leaves alpha power untouched


# --- data (verbatim from scripts/22_downstream_real.py) -------------------------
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


# --- pretraining + probe (verbatim from scripts/22_downstream_real.py) ----------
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


# --- spectral helpers -----------------------------------------------------------
def fit_aperiodic_peaks(psd_mean: np.ndarray, freqs: np.ndarray, fit=(2.0, 45.0)) -> dict:
    """FOOOF-lite (local copy of scripts/21_gen_benchmarks.py): aperiodic log-log slope
    (exponent) fit excluding peak bands, then oscillatory peaks as the residual above
    the aperiodic line in each band."""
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


def tilt_spectrum(x, fs, delta, chunk=64):
    """Multiply each window's rFFT amplitudes by (f/F_REF)^delta for f > 0 (DC bin untouched),
    then restore the window's original RMS. Pure numpy; no model anywhere."""
    n_t = x.shape[-1]
    f = np.fft.rfftfreq(n_t, d=1.0 / fs)
    mult = np.ones_like(f)
    mult[1:] = (f[1:] / F_REF) ** delta
    out = np.empty_like(x)
    for s0 in range(0, len(x), chunk):
        xb = x[s0:s0 + chunk].astype(np.float64)
        rms0 = np.sqrt((xb ** 2).mean(axis=(-2, -1), keepdims=True))
        yb = np.fft.irfft(np.fft.rfft(xb, axis=-1) * mult, n=n_t, axis=-1)
        rms1 = np.sqrt((yb ** 2).mean(axis=(-2, -1), keepdims=True))
        out[s0:s0 + chunk] = (yb * rms0 / np.maximum(rms1, 1e-12)).astype(np.float32)
    return out


def pink_scalp(fwd, n, n_t, exponent, amp_target, rng, chunk=64):
    """Independent 1/f^exponent activity in every parcel -> L -> scalp (uV); each window
    scaled so its median per-channel std equals `amp_target` (the real corpus median)."""
    out = np.empty((n, fwd.n_channels, n_t), np.float32)
    for s0 in range(0, n, chunk):
        b = min(chunk, n - s0)
        xb = project_to_scalp(fwd, pink_noise((b, fwd.n_parcels, n_t), exponent, rng))
        med = np.median(xb.std(-1), axis=-1)[:, None, None]
        out[s0:s0 + b] = (xb * amp_target / np.maximum(med, 1e-12)).astype(np.float32)
    return out


def draw_nmm_inits(path: Path, n: int, rng, replace_policy: str, cached_idx=None, chunk: int = 512):
    """Effective-active simulator windows as SDEdit starts -> (indices, sources, n_effective, replaced).

    'test' with replace_policy 'auto' reproduces scripts/22: the 512-window split holds ~400
    effective-active windows, so 1024 starts are drawn WITH replacement (~2.5 copies each), which
    limits the edit arms' diversity. 'train' holds ~7k, so every start is a distinct window. The
    split is read in chunks; the effective-active test is per window (its own background median),
    so chunking is exact. A cached index set (from an earlier run of the same cache) wins over a
    fresh draw, as before, because it made the cached arms.
    """
    with h5py.File(path, "r") as f:
        n_win = f["s"].shape[0]
        amask = f["active_mask"][:].astype(bool)
        keep = []
        for s0 in range(0, n_win, chunk):
            s = f["s"][s0:s0 + chunk].astype(np.float32)
            keep.append(s0 + np.flatnonzero(effective_active_mask(s, amask[s0:s0 + chunk]).any(1)))
        keep = np.concatenate(keep)
        replace = (len(keep) < n) if replace_policy == "auto" else False
        if not replace and len(keep) < n:
            raise SystemExit(f"{path}: {len(keep)} effective-active windows < {n} starts and --init-replace never")
        idx = np.sort(rng.choice(keep, size=n, replace=replace))
        if cached_idx is not None:
            if not np.array_equal(cached_idx, idx):
                log.warning("cached nmm_idx differs from this run's draw; using the CACHED inits (they made the cached arms)")
            idx = np.asarray(cached_idx, dtype=np.int64)
        uniq, pos = np.unique(idx, return_inverse=True)
        s_sel = f["s"][uniq].astype(np.float32)  # h5py fancy indexing needs sorted unique indices
    return idx, s_sel[pos], int(len(keep)), bool(replace)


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


# --- corpus cache ---------------------------------------------------------------
def _attr_eq(have, want) -> bool:
    if isinstance(want, float):
        return abs(float(have) - want) < 1e-9
    if isinstance(want, (int, np.integer)):
        return int(have) == int(want)
    return str(have) == str(want)


def read_cache(path: Path, want: dict, regen: bool):
    """-> (arms present, nmm_idx or None, derived attrs, valid). Invalid => rebuild from scratch."""
    if regen or not path.exists():
        if regen and path.exists():
            log.info("cache %s: --regen -> ignoring it and regenerating every arm", path)
        return {}, None, {}, False
    try:
        with h5py.File(path, "r") as h:
            have = {k: h.attrs.get(k) for k in CACHE_KEYS}
            bad = [k for k in CACHE_KEYS if have[k] is None or not _attr_eq(have[k], want[k])]
            if bad:
                log.info("cache %s: attrs differ on %s (have %s) -> regenerating every arm", path, bad,
                         {k: have[k] for k in bad})
                return {}, None, {}, False
            arms = {a: h[a][:] for a in CORPUS_ARMS if a in h}
            nmm = h["nmm_idx"][:] if "nmm_idx" in h else None
            derived = {k: (v.item() if hasattr(v, "item") else v) for k, v in h.attrs.items() if k not in CACHE_KEYS}
    except OSError as e:
        # a run killed mid-write can leave an unreadable file; treat it as absent so the first put rewrites it
        log.warning("cache %s is unreadable (%s) -> regenerating every arm", path, e)
        return {}, None, {}, False
    missing = [a for a in CORPUS_ARMS if a not in arms]
    log.info("CACHE HIT %s: attrs match; LOADED arms %s from cache instead of regenerating%s",
             path, sorted(arms), f"; still missing {missing}" if missing else " (nothing to generate)")
    return arms, nmm, derived, True


class CorpusCache:
    """Append-as-you-go HDF5 cache: every arm is written the moment it exists, so a run
    killed mid-generation (shared GPU) resumes from the arms it already made."""

    def __init__(self, path: Path, want: dict, nmm_idx, valid: bool):
        self.path, self.want, self.nmm_idx, self.valid = path, want, nmm_idx, valid

    def put(self, name: str, array: np.ndarray, derived: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.path, "a" if self.valid else "w") as h:  # first write of an invalid cache wipes it
            self.valid = True
            for k, v in {**self.want, **derived}.items():
                if v is not None:
                    h.attrs[k] = v
            if "nmm_idx" not in h:
                h.create_dataset("nmm_idx", data=np.asarray(self.nmm_idx, dtype=np.int64))
            if name in h:
                del h[name]
            h.create_dataset(name, data=array, dtype=np.float32)
        log.info("cache %s: wrote arm %s", self.path, name)

    def set_attrs(self, derived: dict):
        with h5py.File(self.path, "a") as h:
            for k, v in derived.items():
                if v is not None:
                    h.attrs[k] = v


# --- bootstrap machinery --------------------------------------------------------
def subject_boot_weights(subj, n_boot, seed):
    """(n_boot, n_win) multiplicity weights from resampling SUBJECTS with replacement."""
    uniq, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    counts = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws]).astype(np.float64)
    return counts[:, inv], len(uniq)


def window_boot_weights(n, n_boot, seed):
    """(n_boot, n_win) multiplicity weights from resampling WINDOWS with replacement (script 22 style)."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    ap.add_argument("--pink-exponent", type=float, default=1.0, help="pink_synth 1/f^e (repo noise-model e)")
    ap.add_argument("--pretrain-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--probe-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=1234, help="fixed: same draws for every arm (paired)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="data/phase3/b3_corpora.h5")
    ap.add_argument("--regen", action="store_true", help="ignore the cache and regenerate every corpus")
    ap.add_argument("--skip-arms", nargs="*", default=[],
                    help="arms to leave out entirely, e.g. cond_sdedit when no refined prior exists for this base")
    ap.add_argument("--init-split", choices=["test", "train"], default="test",
                    help="simulator split that supplies the SDEdit starting windows: test = as scripts/22 (512 "
                         "windows, ~400 effective-active, so 1024 starts repeat), train = 8192 windows (distinct starts)")
    ap.add_argument("--init-replace", choices=["auto", "never"], default="auto",
                    help="auto = draw with replacement only when the split has fewer effective-active windows than "
                         "--n-pretrain (scripts/22 behaviour); never = refuse instead")
    ap.add_argument("--out", default="runs/phase3/b3_controls.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.skip_arms:
        global ARM_ORDER, CORPUS_ARMS, CONTRASTS
        unknown = [s for s in args.skip_arms if s not in ARM_ORDER or s == "scratch"]
        if unknown:
            raise SystemExit(f"--skip-arms: cannot skip {unknown}; choose from {ARM_ORDER[1:]}")
        ARM_ORDER = [a for a in ARM_ORDER if a not in args.skip_arms]
        CORPUS_ARMS = ARM_ORDER[1:]
        CONTRASTS = [(a, b) for a, b in CONTRASTS if a in ARM_ORDER and b in ARM_ORDER]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:  # shrink everything the user did not set explicitly
        smoke = {"n_pretrain": 64, "n_probe_train": 256, "epochs": 5, "gen_steps": 8, "n_boot": 100,
                 "pretrain_seeds": [0], "cache": "data/phase3/b3_corpora_smoke.h5",
                 "out": "runs/phase3/b3_controls_smoke.json"}
        for k, v in smoke.items():
            if getattr(args, k) == ap.get_default(k):
                setattr(args, k, v)
    t_start = time.time(); timings = {}

    cfg = load_config(args.config); device = cfg.train.device; fs = float(cfg.simulate.fs)
    rng = np.random.default_rng(args.seed)
    fwd, reidx = build_operator(cfg)
    P, n_ch, n_t = fwd.n_parcels, fwd.n_channels, int(round(cfg.simulate.window_sec * cfg.simulate.fs))

    # --- corpus cache: which arms are already there? -------------------------------
    cache_path = Path(args.cache)
    want = {"n_pretrain": int(args.n_pretrain), "sigma_edit": float(args.sigma_edit), "hbn": str(args.hbn),
            "init_split": str(args.init_split), "init_replace": str(args.init_replace),
            "gen_steps": int(args.gen_steps), "seed": int(args.seed), "base_ckpt": str(args.base_ckpt),
            "cond_ckpt": str(args.cond_ckpt), "pink_exponent": float(args.pink_exponent)}
    corpora, nmm_cached, derived, cache_valid = read_cache(cache_path, want, args.regen)
    new_arms = []

    # --- real HBN with sex + age labels, subject-level split (as script 22) ------
    # The rng draw order (probe-train -> real-pretrain -> NMM inits) is kept identical
    # to script 22 so the same seed selects the same windows and inits.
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
        real_fresh = "real_pretrain" not in corpora  # the cache carries it otherwise (same seed -> same draw)
        if real_fresh:
            corpora["real_pretrain"] = h["x"][rp][:, reidx].astype(np.float32)
    sex_tr, sex_va = sex[tr_idx], sex[va_idx]
    age_tr, age_va = age[tr_idx], age[va_idx]
    subj_va = subject[va_idx]
    log.info("real HBN: probe-train %d (F%d/M%d) | val %d windows from %d subjects | age %.1f-%.1f (mean %.1f)",
             len(sex_tr), int((sex_tr == 0).sum()), int((sex_tr == 1).sum()), len(sex_va),
             len(np.unique(subj_va)), float(age_va.min()), float(age_va.max()), float(age_va.mean()))
    timings["load_real_s"] = time.time() - t0

    # --- NMM inits (effective-active simulator windows as SDEdit starts) --------------
    init_path = cfg.paths.data_dir / f"sources-{args.init_split}.h5"
    nmm_idx, s_nmm, n_keep, replaced = draw_nmm_inits(init_path, args.n_pretrain, rng, args.init_replace,
                                                       cached_idx=nmm_cached)
    init_info = {"split": args.init_split, "path": str(init_path), "n_effective_active": int(n_keep),
                 "with_replacement": bool(replaced), "n_distinct": int(len(np.unique(nmm_idx)))}
    log.info("SDEdit starts: %d windows from %s (%d effective-active, %s replacement, %d distinct)",
             len(nmm_idx), init_path.name, n_keep, "WITH" if replaced else "without", init_info["n_distinct"])

    # --- corpora: load from cache or generate (every synthetic arm -> HBN scalp uV) --
    # Each arm is written to the cache the moment it exists (CorpusCache.put), so a run
    # killed mid-generation resumes from the arms it already made.
    cache = CorpusCache(cache_path, want, nmm_idx, cache_valid)
    x_real_pre = corpora["real_pretrain"]
    amp_real = float(np.median(x_real_pre.std(-1)))
    e_real = corpus_stats(x_real_pre, fs)["exponent"]  # SCALP aperiodic exponent of real HBN
    log.info("real pretraining windows: median per-channel std %.2f uV | aperiodic exponent %.3f", amp_real, e_real)
    derived_out = {"e_real": e_real, "pinkreal_exponent": e_real, "amp_real_uV": amp_real,
                   **{k: derived[k] for k in ("sdedit_start_idx", "sdedit_sigma_start") if k in derived}}
    missing = [a for a in CORPUS_ARMS if a not in corpora]

    def made(name, t0):
        new_arms.append(name); timings[f"gen_{name}_s"] = time.time() - t0
        cache.put(name, corpora[name], derived_out)
        return timings[f"gen_{name}_s"]

    if real_fresh:
        made("real_pretrain", time.time())
    if missing:
        log.info("GENERATING arms %s (%d windows each)", missing, args.n_pretrain)
    # non-biophysical controls (CPU): 1/f^e per parcel through the same L
    if "pink_synth" in missing:
        t0 = time.time()
        corpora["pink_synth"] = pink_scalp(fwd, args.n_pretrain, n_t, args.pink_exponent, amp_real,
                                           np.random.default_rng(args.seed + 21))
        log.info("generated pink_synth (e=%.2f) [%.0fs]", args.pink_exponent, made("pink_synth", t0))
    if "pinkreal_synth" in missing:
        t0 = time.time()
        corpora["pinkreal_synth"] = pink_scalp(fwd, args.n_pretrain, n_t, e_real, amp_real,
                                               np.random.default_rng(args.seed + 22))
        log.info("generated pinkreal_synth (e=%.3f, the real scalp exponent) [%.0fs]", e_real, made("pinkreal_synth", t0))
    # diffusion arms (GPU)
    if "base_synth" in missing or "base_sdedit" in missing:
        base_den, base_norm, _ = build_trainable_denoiser(Path(args.base_ckpt), fwd, device)
        base_den.eval(); set_requires_grad(base_den, False)
        if "base_synth" in missing:
            t0 = time.time()
            s_base = _retry_oom(lambda: sample_sources(
                base_den, base_norm, cfg, args.n_pretrain, P, n_t, device=device, seed=args.seed + 1,
                batch_size=args.batch, num_steps=args.gen_steps, amp=True), "base_synth sampling")
            corpora["base_synth"] = project_to_scalp(fwd, s_base).astype(np.float32); del s_base
            log.info("generated base_synth (from noise, %d steps) [%.0fs]", args.gen_steps, made("base_synth", t0))
        if "base_sdedit" in missing:
            t0 = time.time()
            s_bs, si, ss = _retry_oom(lambda: sdedit_sources(
                base_den, base_norm, cfg, s_nmm, args.sigma_edit, device=device, seed=args.seed + 3,
                batch_size=args.batch, num_steps=args.gen_steps, amp=True, pop=None), "base_sdedit")
            corpora["base_sdedit"] = project_to_scalp(fwd, s_bs).astype(np.float32); del s_bs
            derived_out.update(sdedit_start_idx=int(si), sdedit_sigma_start=float(ss))
            log.info("generated base_sdedit (sigma_edit %.2f -> start idx %d/%d, sigma %.3f) [%.0fs]",
                     args.sigma_edit, si, args.gen_steps, ss, made("base_sdedit", t0))
        del base_den; free_cuda()
    if "cond_sdedit" in missing:
        cond_den, cond_norm, pop_map = load_conditioned_prior(Path(args.cond_ckpt), fwd, device)
        t0 = time.time()
        s_cs, si, ss = _retry_oom(lambda: sdedit_sources(
            cond_den, cond_norm, cfg, s_nmm, args.sigma_edit, device=device, seed=args.seed + 3,
            batch_size=args.batch, num_steps=args.gen_steps, amp=True, pop=int(pop_map["hbn"])), "cond_sdedit")
        corpora["cond_sdedit"] = project_to_scalp(fwd, s_cs).astype(np.float32); del s_cs
        derived_out.update(sdedit_start_idx=int(si), sdedit_sigma_start=float(ss))
        log.info("generated cond_sdedit (pop=hbn, sigma_edit %.2f) [%.0fs]", args.sigma_edit, made("cond_sdedit", t0))
        del cond_den; free_cuda()
    elif "cond_sdedit" in CORPUS_ARMS:
        pop_map = torch.load(Path(args.cond_ckpt), map_location="cpu", weights_only=False)["pop_map"]
    else:
        pop_map = None  # refined-prior arm skipped: no conditioned checkpoint is read
    # spectral_only: base_synth tilted to the real exponent by a fixed filter (no network)
    e_base = corpus_stats(corpora["base_synth"], fs)["exponent"]
    tilt_delta = (e_base - e_real) / 2.0
    derived_out.update(e_base=e_base, tilt_delta=tilt_delta)
    if "spectral_only" in missing:
        t0 = time.time()
        corpora["spectral_only"] = tilt_spectrum(corpora["base_synth"], fs, tilt_delta)
        log.info("generated spectral_only: e_base %.3f -> e_real %.3f, amplitude tilt (f/%.0f)^%+.3f [%.0fs]",
                 e_base, e_real, F_REF, tilt_delta, made("spectral_only", t0))
    free_cuda()
    if new_arms:
        cache.set_attrs(derived_out)
    else:
        log.info("cache %s: every arm loaded from cache -- NO generation this run", cache_path)
    stats = {a: corpus_stats(corpora[a], fs) for a in CORPUS_ARMS}
    for a in CORPUS_ARMS:
        log.info("corpus %-14s exponent %.3f | alpha pw %+.3f | median ch std %.2f uV", a,
                 stats[a]["exponent"], stats[a]["alpha_pw"], stats[a]["amp_uV"])

    # --- arms: pretrain (per seed) -> freeze -> probe real sex + age (per probe seed) ----
    preds = {a: [] for a in ARM_ORDER}
    pre_mse = {a: {} for a in ARM_ORDER}
    t_pre = time.time()
    for arm in ARM_ORDER:
        for ps in args.pretrain_seeds:
            t0 = time.time()
            torch.manual_seed(args.seed + 11 + ps)  # init of the encoder (scratch) / MAE (pretrained)
            if arm == "scratch":
                enc, mse = ConvEncoder(n_ch).to(device), float("nan")
            else:
                def _pretrain(arm=arm, ps=ps):
                    # re-seed inside the callable so an OOM retry reproduces the same init
                    torch.manual_seed(args.seed + 11 + ps)
                    return pretrain_encoder(corpora[arm], n_ch, args.epochs, args.pre_batch, args.pre_lr,
                                            device, args.seed + 11 + ps)
                enc, mse = _retry_oom(_pretrain, f"pretraining {arm}")
            pre_mse[arm][str(ps)] = mse
            emb_tr = embed_all(enc, x_tr, device)
            emb_va = embed_all(enc, x_va, device)
            mu, sd = emb_tr.mean(0), emb_tr.std(0) + 1e-6
            emb_tr = (emb_tr - mu) / sd; emb_va = (emb_va - mu) / sd
            emb_va_t = torch.as_tensor(emb_va, dtype=torch.float32, device=device)
            for qs in args.probe_seeds:
                lin = fit_probe(emb_tr, sex_tr, 2, device, seed=qs)
                reg, ym, ys = fit_regressor(emb_tr, age_tr, device, seed=qs)
                with torch.no_grad():
                    p_sex = lin(emb_va_t).argmax(1).cpu().numpy()
                    p_age = reg(emb_va_t).cpu().numpy()[:, 0] * ys + ym
                preds[arm].append((ps, qs, p_sex, p_age))
            del enc, emb_va_t; free_cuda()
            log.info("arm %-14s pretrain seed %d | recon MSE %.3f | probes: sex bacc %.3f | age r %.3f  [%.0fs]",
                     arm, ps, mse, np.mean([balanced_acc(sex_va, c[2]) for c in preds[arm][-len(args.probe_seeds):]]),
                     np.mean([pearson_r(c[3], age_va) for c in preds[arm][-len(args.probe_seeds):]]), time.time() - t0)
    timings["pretrain_probe_s"] = time.time() - t_pre

    # --- metrics: point, seed sd, subject-level + window-level bootstrap, paired contrasts --
    t0 = time.time()
    Ws, n_subj = subject_boot_weights(subj_va, args.n_boot, args.boot_seed)
    Ww = window_boot_weights(len(sex_va), args.n_boot, args.boot_seed)
    boot = {}  # arm -> {"sex_subj", "age_subj", "sex_win", "age_win"} (n_boot,) averaged over combos
    arms_out = {}
    for arm in ARM_ORDER:
        combos = preds[arm]
        sex_pc = [balanced_acc(sex_va, c[2]) for c in combos]
        age_pc = [pearson_r(c[3], age_va) for c in combos]
        mae_pc = [float(np.abs(c[3] - age_va).mean()) for c in combos]
        per_ps = {ps: [i for i, c in enumerate(combos) if c[0] == ps] for ps in args.pretrain_seeds}
        sex_ps = [np.mean([sex_pc[i] for i in ix]) for ix in per_ps.values()]
        age_ps = [np.mean([age_pc[i] for i in ix]) for ix in per_ps.values()]
        b = {"sex_subj": np.mean([weighted_bacc(Ws, c[2], sex_va) for c in combos], 0),
             "age_subj": np.mean([weighted_r(Ws, c[3], age_va) for c in combos], 0),
             "sex_win": np.mean([weighted_bacc(Ww, c[2], sex_va) for c in combos], 0),
             "age_win": np.mean([weighted_r(Ww, c[3], age_va) for c in combos], 0)}
        boot[arm] = b
        arms_out[arm] = {
            "pretrain_mse": pre_mse[arm], "n_combos": len(combos),
            "sex_bacc": float(np.mean(sex_pc)), "sex_seed_sd": seed_sd(sex_ps),
            "sex_subj_ci": _ci(b["sex_subj"]), "sex_win_ci": _ci(b["sex_win"]),
            "sex_per_combo": [{"pretrain_seed": c[0], "probe_seed": c[1], "bacc": v} for c, v in zip(combos, sex_pc)],
            "age_r": float(np.mean(age_pc)), "age_seed_sd": seed_sd(age_ps), "age_mae": float(np.mean(mae_pc)),
            "age_subj_ci": _ci(b["age_subj"]), "age_win_ci": _ci(b["age_win"]),
            "age_per_combo": [{"pretrain_seed": c[0], "probe_seed": c[1], "r": v, "mae": m}
                              for c, v, m in zip(combos, age_pc, mae_pc)],
        }
    contrasts = {}
    for a, b_ in CONTRASTS:
        if a in arms_out and b_ in arms_out:
            contrasts[f"{a}-{b_}"] = {
                "a": a, "b": b_,
                "sex_diff": arms_out[a]["sex_bacc"] - arms_out[b_]["sex_bacc"],
                "sex_ci": _ci(boot[a]["sex_subj"] - boot[b_]["sex_subj"]),
                "sex_win_ci": _ci(boot[a]["sex_win"] - boot[b_]["sex_win"]),
                "age_diff": arms_out[a]["age_r"] - arms_out[b_]["age_r"],
                "age_ci": _ci(boot[a]["age_subj"] - boot[b_]["age_subj"]),
                "age_win_ci": _ci(boot[a]["age_win"] - boot[b_]["age_win"]),
            }
    timings["bootstrap_s"] = time.time() - t0
    timings["total_s"] = time.time() - t_start

    report = {
        "config": vars(args), "pop_map": pop_map, "n_val": int(len(sex_va)), "n_val_subjects": int(n_subj),
        "chance_balanced": 0.5, "arm_order": ARM_ORDER,
        "spectral": {"e_real": e_real, "e_base": e_base, "tilt_delta": tilt_delta, "f_ref_hz": F_REF,
                     "pink_exponent": args.pink_exponent, "pinkreal_exponent": e_real, "amp_real_uV": amp_real,
                     "sdedit_start_idx": derived_out.get("sdedit_start_idx"),
                     "sdedit_sigma_start": derived_out.get("sdedit_sigma_start")},
        "corpus_stats": stats,
        "cache": {"path": str(cache_path), "loaded": [a for a in CORPUS_ARMS if a not in new_arms],
                  "generated": new_arms, "nmm_idx": [int(i) for i in nmm_idx]},
        "timings": timings, "arms": arms_out, "contrasts": contrasts, "init": init_info,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _tag(ci):
    lo, hi = ci
    return ">0" if lo > 0 else ("<0" if hi < 0 else "~0")


def _verdict(report):
    a, c, sp = report["arms"], report["contrasts"], report["spectral"]
    log.info("=" * 100)
    log.info("VERDICT  (point = mean over pretrain x probe seeds; [CI] = SUBJECT-level bootstrap over %d held-out "
             "subjects; (sd) = across pretrain seeds; {CI} = window-level, for comparability with script 22)",
             report["n_val_subjects"])
    log.info("spectral: e_real %.3f | e_base %.3f | spectral_only tilt (f/%.0f)^%+.3f | pink e %.2f | pinkreal e %.3f",
             sp["e_real"], sp["e_base"], sp["f_ref_hz"], sp["tilt_delta"], sp["pink_exponent"], sp["pinkreal_exponent"])
    log.info("  %-14s | %-38s | %-38s | %s", "arm", "sex balanced-acc", "age Pearson r", "MAE yr")
    for k in report["arm_order"]:
        d = a[k]
        log.info("  %-14s | %.3f [%.3f,%.3f] (%.3f) {%.3f,%.3f} | %.3f [%.3f,%.3f] (%.3f) {%.3f,%.3f} | %.2f",
                 k, d["sex_bacc"], *d["sex_subj_ci"], d["sex_seed_sd"], *d["sex_win_ci"],
                 d["age_r"], *d["age_subj_ci"], d["age_seed_sd"], *d["age_win_ci"], d["age_mae"])
    log.info("  %-30s | %-26s | %s", "contrast (paired, subject CI)", "sex", "age r")
    for k, d in c.items():
        log.info("  %-30s | %+.3f [%+.3f,%+.3f] %-3s | %+.3f [%+.3f,%+.3f] %s",
                 k, d["sex_diff"], *d["sex_ci"], _tag(d["sex_ci"]), d["age_diff"], *d["age_ci"], _tag(d["age_ci"]))

    def tags(name):
        d = c.get(name)
        return (None, None) if d is None else (_tag(d["sex_ci"]), _tag(d["age_ci"]))

    log.info("-" * 100)
    # (a) simulator beyond the lead field
    s1, g1 = tags("base_synth-pink_synth"); s2, g2 = tags("base_synth-pinkreal_synth")
    for task, t1, t2 in (("sex", s1, s2), ("age", g1, g2)):
        n_pos = sum(t == ">0" for t in (t1, t2)); n_neg = sum(t == "<0" for t in (t1, t2))
        word = ("SUPPORTED" if n_pos == 2 else "partly supported (beats one pink arm)" if n_pos == 1
                else "CONTRADICTED (pink >= simulator)" if n_neg else "NOT supported (CIs include 0)")
        log.info("(a) simulator carries utility beyond L on %s: %s  [base-pink %s, base-pinkreal %s]", task, word, t1, t2)
    sp1, gp1 = tags("pink_synth-scratch"); sp2, gp2 = tags("pinkreal_synth-scratch")
    log.info("    (lead field alone vs scratch: pink %s/%s, pinkreal %s/%s on sex/age)", sp1, gp1, sp2, gp2)
    # (b) sampling path
    sb, gb = tags("base_sdedit-base_synth")
    for task, t in (("sex", sb), ("age", gb)):
        word = {">0": "YES, SDEdit-from-NMM helps", "<0": "YES, but SDEdit-from-NMM HURTS", "~0": "NO (CI includes 0)"}.get(t, "n/a (arm skipped)")
        log.info("(b) sampling path matters on %s (base_sdedit vs base_synth): %s", task, word)
    # (c) refinement at a fixed path
    sc, gc = tags("cond_sdedit-base_sdedit")
    for task, t in (("sex", sc), ("age", gc)):
        word = {">0": "YES, refinement helps", "<0": "YES, but refinement HURTS", "~0": "NO (CI includes 0)"}.get(t, "n/a (arm skipped)")
        log.info("(c) refinement matters at fixed path on %s (cond_sdedit vs base_sdedit): %s", task, word)
    # (d) is diffusion needed for the spectral (age) gain?
    _, g_so = tags("spectral_only-base_synth"); _, g_cs = tags("cond_sdedit-base_synth"); _, g_d = tags("cond_sdedit-spectral_only")
    if g_cs == ">0" and g_d == ">0":
        word = "YES: cond_sdedit beats both base_synth and the filter-tilted spectral_only on age"
    elif g_so == ">0" and g_d in ("~0", "<0"):
        word = "NO: a fixed spectral tilt recovers the age gain; cond_sdedit adds nothing beyond it"
    elif g_cs == "~0" and g_so == "~0":
        word = "MOOT: neither cond_sdedit nor spectral_only beats base_synth on age"
    else:
        word = f"MIXED (spectral_only-base {g_so}, cond_sdedit-base {g_cs}, cond_sdedit-spectral_only {g_d})"
    log.info("(d) diffusion needed for the spectral gain (age): %s", word)
    log.info("    age r: %s", " | ".join(f"{k} {a[k]['age_r']:.3f}" for k in
                                        ("base_synth", "spectral_only", "cond_sdedit", "real_pretrain") if k in a))


def _plot(report, path):
    a, order = report["arms"], report["arm_order"]
    colors = {"scratch": "C7", "pink_synth": "C8", "pinkreal_synth": "C9", "base_synth": "C0", "base_sdedit": "C1",
              "cond_sdedit": "C2", "spectral_only": "C4", "real_pretrain": "C3"}
    xs = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, key, ci_s, ci_w, ylabel, title in (
        (axes[0], "sex_bacc", "sex_subj_ci", "sex_win_ci", "balanced accuracy", "SEX (spatial task)"),
        (axes[1], "age_r", "age_subj_ci", "age_win_ci", "age prediction r", "AGE (spectral task)"),
    ):
        ax.bar(xs, [a[k][key] for k in order], color=[colors[k] for k in order], alpha=0.85)
        for i, k in enumerate(order):
            ax.plot([i, i], a[k][ci_s], color="k", lw=2, label="95% CI, subject bootstrap" if i == 0 else None)
            ax.plot([i + 0.18, i + 0.18], a[k][ci_w], color="0.45", lw=1, label="95% CI, window bootstrap" if i == 0 else None)
        if key == "sex_bacc":
            ax.axhline(report["chance_balanced"], ls=":", color="k", label="chance")
            lo = min(a[k][ci_s][0] for k in order)
            ax.set_ylim(min(0.45, lo - 0.02), None)
        else:
            ax.axhline(0, ls=":", color="k")
        ax.set_xticks(xs); ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=7, loc="upper left")
    sp = report["spectral"]
    fig.suptitle(f"B3 with controls: real HBN downstream transfer by pretraining corpus "
                 f"(e_real {sp['e_real']:.2f}, e_base {sp['e_base']:.2f}, tilt {sp['tilt_delta']:+.2f})")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
