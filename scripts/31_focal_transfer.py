"""Focal clinical target: does the neural-mass simulator carry utility beyond the lead field?

    uv run python scripts/31_focal_transfer.py --windows data/chbmit/windows.h5 --smoke
    uv run python scripts/31_focal_transfer.py --windows data/chbmit/windows.h5   # ~3-4 h, generation-bound

Every spectrally calibrated simulator sits at parity with the shaped-noise control on the
HBN sex/age probe (scripts/23; README claims 9 and 11): a target the lead field alone can
serve cannot separate them. This script probes a target tied to focal activity instead:
ictal vs interictal 2 s windows of real scalp EEG from patients with focal epilepsy
(CHB-MIT or Siena, ingested by scripts/30), scored across held-out patients. The
simulator's active patches are Jansen-Rit spike/seizure regimes (focal epileptiform
dynamics); the shaped-noise control has the same lead field and 1/f spectrum and no
dynamics at all. If biophysics beyond L exists anywhere in this pipeline, this is where it
should show.

Arms (pretraining corpora of n_pretrain windows, every synthetic arm through the dataset's
own lead field: the 19-electrode 10-20 forward model, differenced into the database's
bipolar derivations or average-referenced over the electrode set):
  scratch          random init, no pretraining (floor)
  pink_synth       independent 1/f^1 activity per parcel -> L (the repo noise exponent)
  pinkreal_synth   same at the aperiodic exponent of the real interictal windows -> L
  sim_bg           raw simulator, background regime only (no active patches) -> L
  sim_nmm          raw simulator windows with their spike/seizure patches (train split,
                   effective-active, drawn without replacement) -> L
  base_synth       base prior sampled from noise -> L
  base_sdedit      base prior as SDEdit denoiser on the sim_nmm windows (sigma_edit) -> L
  alt_synth        a second prior (another simulator regime) sampled from noise -> L
  real_pretrain    real interictal windows of the training-fold patients (upper bound;
                   trained per fold, so no held-out patient is ever seen in pretraining)

Protocol: masked-block MAE pretraining (the scripts/23 helpers, unchanged), frozen
encoder, class-weighted linear probe, K-fold cross-validation over PATIENTS (every
patient is held out exactly once), pretrain x probe seeds. Primary metric: AUROC of the
probe score computed per patient and averaged over patients (macro); secondary:
per-patient balanced accuracy. CIs: bootstrap over patients on shared draws; paired
contrasts on the same draws.

Pre-registered reads:
  (a) biophysics beyond L on a focal target:  sim_nmm - pinkreal_synth > 0
  (b) the epileptiform patches specifically:  sim_nmm - sim_bg > 0
  (c) what the diffusion prior does to it:    base_sdedit - sim_nmm, base_synth - sim_nmm
  (d) the real upper bound:                   real_pretrain - best synthetic arm
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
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
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import load_config  # noqa: E402
from biodiff.fm import ConvEncoder  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sample_sources, sdedit_sources  # noqa: E402
from biodiff.inverse.refine import build_trainable_denoiser, free_cuda, set_requires_grad  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402
from biodiff.simulate import simulate_dataset  # noqa: E402

b3 = importlib.import_module("23_b3_controls")  # pretraining, probe, spectral and start-drawing helpers

log = logging.getLogger("focal")

ARM_ORDER = ["scratch", "pink_synth", "pinkreal_synth", "sim_bg", "sim_nmm", "base_synth", "base_sdedit",
             "alt_synth", "real_pretrain"]
CONTRASTS = [
    ("pink_synth", "scratch"), ("pinkreal_synth", "scratch"),
    ("sim_nmm", "pinkreal_synth"), ("sim_nmm", "pink_synth"), ("sim_nmm", "sim_bg"), ("sim_bg", "pinkreal_synth"),
    ("base_synth", "pinkreal_synth"), ("base_synth", "sim_nmm"),
    ("base_sdedit", "sim_nmm"), ("base_sdedit", "base_synth"), ("base_sdedit", "pinkreal_synth"),
    ("alt_synth", "base_synth"), ("alt_synth", "pinkreal_synth"),
    ("real_pretrain", "pinkreal_synth"), ("real_pretrain", "sim_nmm"), ("real_pretrain", "base_sdedit"),
]
CACHE_KEYS = ("n_pretrain", "gen_steps", "seed", "base_ckpt", "alt_ckpt", "sigma_edit", "pink_exponent", "windows")


# --- data -----------------------------------------------------------------------
def load_windows(path: Path, max_per_subject: int, rng):
    with h5py.File(path, "r") as h:
        x = h["x"][:].astype(np.float32); y = h["y"][:].astype(np.int64); subj = h["subject"][:].astype(np.int64)
        attrs = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in h.attrs.items()}
    attrs = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in attrs.items()}
    if max_per_subject:
        keep = []
        for s in np.unique(subj):
            idx = np.flatnonzero(subj == s)
            keep.append(idx if len(idx) <= max_per_subject else np.sort(rng.choice(idx, max_per_subject, replace=False)))
        keep = np.concatenate(keep); x, y, subj = x[keep], y[keep], subj[keep]
    return x, y, subj, attrs


def dataset_operator(cfg, attrs):
    """The dataset's lead field: 10-20 electrodes -> bipolar pairs or average reference, as ingested."""
    electrodes = [str(e) for e in attrs["electrodes"]]
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=str(attrs["montage"]), channels=electrodes),
                        cfg.paths.cache_dir)
    names = [c.decode() if isinstance(c, bytes) else str(c) for c in fwd.ch_names]
    order = np.array([names.index(e) for e in electrodes])
    L = fwd.L[order]; L = L - L.mean(axis=0, keepdims=True); pos = fwd.ch_pos[order]
    if bool(attrs["bipolar"]):
        pa, pb = np.asarray(attrs["pairs_a"], dtype=int), np.asarray(attrs["pairs_b"], dtype=int)
        L = L[pa] - L[pb]; pos = 0.5 * (pos[pa] + pos[pb])
    return dataclasses.replace(fwd, L=np.ascontiguousarray(L), ch_names=[str(c) for c in attrs["ch_names"]], ch_pos=pos)


# --- corpus cache -----------------------------------------------------------------
class Cache:
    """One HDF5 per (dataset, settings): x/<arm> scalp uV, s/<arm> sources (float16) for reuse on
    another montage. Written arm by arm, so a killed run resumes."""

    def __init__(self, path: Path, want: dict, regen: bool):
        self.path, self.want = path, want
        if path.exists() and not regen:
            with h5py.File(path, "r") as f:
                ok = all(k in f.attrs and b3._attr_eq(f.attrs[k], v) for k, v in want.items())
            if not ok:
                log.warning("cache %s: settings differ -> rebuilding", path); path.unlink()
        elif path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "a") as f:
            for k, v in want.items():
                f.attrs[k] = v
            f.require_group("x"); f.require_group("s")

    def arms(self):
        with h5py.File(self.path, "r") as f:
            return list(f["x"].keys())

    def get(self, arm):
        with h5py.File(self.path, "r") as f:
            x = f["x"][arm][:].astype(np.float32)
            s = f["s"][arm][:].astype(np.float32) if arm in f["s"] else None
        return x, s

    def put(self, arm, x, s=None):
        with h5py.File(self.path, "a") as f:
            if arm in f["x"]:
                del f["x"][arm]
            f["x"].create_dataset(arm, data=x.astype(np.float32), compression="lzf")
            if s is not None:
                if arm in f["s"]:
                    del f["s"][arm]
                f["s"].create_dataset(arm, data=s.astype(np.float16), compression="lzf")


# --- metrics ----------------------------------------------------------------------
def auroc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def per_subject(metric, score_or_pred, y, subj, subjects):
    return np.array([metric(score_or_pred[subj == s], y[subj == s]) for s in subjects])


def _ci(v):
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def _tag(ci):
    return ">0" if ci[0] > 0 else ("<0" if ci[1] < 0 else "~0")


# --- main -------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", default="data/chbmit/windows.h5")
    ap.add_argument("--config", default="configs/phase6_regime.yaml")
    ap.add_argument("--base-ckpt", default="runs/phase6_regime/ckpt.pt")
    ap.add_argument("--alt-config", default="configs/phase5_alpha.yaml")
    ap.add_argument("--alt-ckpt", default="runs/phase5_alpha/ckpt.pt")
    ap.add_argument("--n-pretrain", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--pre-batch", type=int, default=64)
    ap.add_argument("--pre-lr", type=float, default=1e-3)
    ap.add_argument("--sigma-edit", type=float, default=4.0)
    ap.add_argument("--gen-steps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pink-exponent", type=float, default=1.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pretrain-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--probe-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=1234)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-win-per-subject", type=int, default=0, help="subsample the probe windows (smoke)")
    ap.add_argument("--skip-arms", nargs="*", default=[])
    ap.add_argument("--merge", nargs="*", default=None,
                    help="'keep=absorb' patient pairs treated as ONE patient for folds and bootstrap "
                         "(default for chbmit: chb01=chb21, the same child recorded 1.5 years apart)")
    ap.add_argument("--cache", default=None, help="default data/<dataset>/corpora.h5")
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--sources-from", default=None,
                    help="another dataset's corpora cache: reuse its SOURCE samples (same prior, seed, steps) and "
                         "only re-project them through this dataset's lead field (saves the ~5 h of sampling)")
    ap.add_argument("--reuse-arms", nargs="*", default=["sim_bg", "sim_nmm", "base_synth", "base_sdedit", "alt_synth"],
                    help="which arms --sources-from may supply (the rest are regenerated)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="default runs/phase7/focal_<dataset>.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ds_name = Path(args.windows).parent.name
    if args.smoke:
        smoke = {"n_pretrain": 64, "epochs": 5, "gen_steps": 8, "n_boot": 100, "folds": 2, "pretrain_seeds": [0],
                 "probe_seeds": [0], "max_win_per_subject": 120, "cache": f"data/{ds_name}/corpora_smoke.h5",
                 "out": f"runs/phase7/focal_{ds_name}_smoke.json"}
        for k, v in smoke.items():
            if getattr(args, k) == ap.get_default(k):
                setattr(args, k, v)
    args.cache = args.cache or f"data/{ds_name}/corpora.h5"
    args.out = args.out or f"runs/phase7/focal_{ds_name}.json"
    arms = [a for a in ARM_ORDER if a not in args.skip_arms]
    if "alt_synth" in arms and not Path(args.alt_ckpt).exists():
        log.warning("alt checkpoint %s missing -> alt_synth skipped", args.alt_ckpt); arms.remove("alt_synth")
    contrasts = [(a, b) for a, b in CONTRASTS if a in arms and b in arms]
    t_start = time.time(); timings = {}

    cfg = load_config(args.config)
    device = args.device or cfg.train.device
    if args.device:
        cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, device=device),
                                  simulate=dataclasses.replace(cfg.simulate, device=device))
    fs = float(cfg.simulate.fs); n_t = int(round(cfg.simulate.window_sec * fs))
    rng = np.random.default_rng(args.seed)

    # --- real windows + folds over patients -----------------------------------------
    t0 = time.time()
    X, y, subj, attrs = load_windows(Path(args.windows), args.max_win_per_subject, rng)
    names = [str(s) for s in attrs["subject_names"]]
    if args.merge is None:
        args.merge = ["chb01=chb21"] if ds_name == "chbmit" else []
    for pair in args.merge:
        keep, absorb = pair.split("=")
        if keep in names and absorb in names:
            subj[subj == names.index(absorb)] = names.index(keep)
            log.info("patient %s merged into %s (same person)", absorb, keep)
    subjects = np.unique(subj); n_subj = len(subjects)
    n_ch = X.shape[1]
    perm = rng.permutation(subjects)
    folds = [np.sort(f) for f in np.array_split(perm, args.folds)]
    log.info("%s: %d windows (%d ictal / %d interictal), %d channels, %d patients -> %d folds of %s",
             ds_name, len(X), int((y == 1).sum()), int((y == 0).sum()), n_ch, n_subj, args.folds,
             [len(f) for f in folds])
    for s in subjects:
        log.info("  %-6s ictal %4d interictal %4d", names[s], int(((subj == s) & (y == 1)).sum()),
                 int(((subj == s) & (y == 0)).sum()))
    fwd = dataset_operator(cfg, attrs)
    fwd_std = load_or_build(cfg.forward, cfg.paths.cache_dir)  # the simulator's network geometry
    P = fwd.n_parcels
    log.info("dataset lead field: %d derivations x %d parcels (%s, %s)", fwd.n_channels, P,
             attrs["montage"], attrs["reference"])
    timings["load_s"] = time.time() - t0

    # --- corpora --------------------------------------------------------------------
    want = {"n_pretrain": int(args.n_pretrain), "gen_steps": int(args.gen_steps), "seed": int(args.seed),
            "base_ckpt": str(args.base_ckpt), "alt_ckpt": str(args.alt_ckpt), "sigma_edit": float(args.sigma_edit),
            "pink_exponent": float(args.pink_exponent), "windows": str(args.windows), "config": str(args.config)}
    cache = Cache(Path(args.cache), want, args.regen)
    corpora, sources = {}, {}
    for a in cache.arms():
        corpora[a], sources[a] = cache.get(a)
    if corpora:
        log.info("cache %s: loaded %s", cache.path, sorted(corpora))
    x_ref = X[y == 0]
    amp_real = float(np.median(x_ref.std(-1)))
    e_real = b3.corpus_stats(x_ref, fs)["exponent"]
    log.info("real interictal windows: median per-channel std %.2f uV | aperiodic exponent %.3f", amp_real, e_real)
    synth = [a for a in arms if a not in ("scratch", "real_pretrain")]
    missing = [a for a in synth if a not in corpora]
    new_arms = []
    reprojected = []
    if args.sources_from and missing:
        # Montage-independent arms: re-project another dataset's cached source samples.
        # Each arm's sources depend on a subset of the settings; an arm is reused only when
        # that subset matches (so a cache made with another base prior still lends its
        # simulator and alt-prior arms).
        needs = {"sim_bg": ("n_pretrain", "seed", "config"), "sim_nmm": ("n_pretrain", "seed", "config"),
                 "base_synth": ("n_pretrain", "seed", "gen_steps", "base_ckpt"),
                 "base_sdedit": ("n_pretrain", "seed", "gen_steps", "base_ckpt", "sigma_edit", "config"),
                 "alt_synth": ("n_pretrain", "seed", "gen_steps", "alt_ckpt")}
        with h5py.File(args.sources_from, "r") as f:
            for a in list(missing):
                if a not in needs or a not in args.reuse_arms or a not in f["s"]:
                    continue
                bad = [k for k in needs[a] if k not in f.attrs or not b3._attr_eq(f.attrs[k], want[k])]
                if bad:
                    log.warning("--sources-from %s: %s not reused, attrs differ: %s", args.sources_from, a,
                                {k: (f.attrs.get(k), want[k]) for k in bad})
                    continue
                s = f["s"][a][:].astype(np.float32)
                corpora[a] = project_to_scalp(fwd, s).astype(np.float32)
                cache.put(a, corpora[a], s); sources[a] = s; reprojected.append(a); missing.remove(a)
        log.info("re-projected %s from the sources cached in %s", reprojected, args.sources_from)

    def made(name, t0, s=None):
        new_arms.append(name); timings[f"gen_{name}_s"] = time.time() - t0
        cache.put(name, corpora[name], s)
        if s is not None:
            sources[name] = s
        return timings[f"gen_{name}_s"]

    if missing:
        log.info("GENERATING arms %s (%d windows each)", missing, args.n_pretrain)
    if "pink_synth" in missing:
        t0 = time.time()
        corpora["pink_synth"] = b3.pink_scalp(fwd, args.n_pretrain, n_t, args.pink_exponent, amp_real,
                                              np.random.default_rng(args.seed + 21))
        log.info("generated pink_synth (e=%.2f) [%.0fs]", args.pink_exponent, made("pink_synth", t0))
    if "pinkreal_synth" in missing:
        t0 = time.time()
        corpora["pinkreal_synth"] = b3.pink_scalp(fwd, args.n_pretrain, n_t, e_real, amp_real,
                                                  np.random.default_rng(args.seed + 22))
        log.info("generated pinkreal_synth (e=%.3f) [%.0fs]", e_real, made("pinkreal_synth", t0))
    need_nmm = ("sim_nmm" in missing) or ("base_sdedit" in missing and "sim_nmm" not in sources)
    if need_nmm:
        t0 = time.time()
        init_path = cfg.paths.data_dir / "sources-train.h5"
        nmm_idx, s_nmm, n_keep, _ = b3.draw_nmm_inits(init_path, args.n_pretrain, np.random.default_rng(args.seed + 2),
                                                       "never")
        corpora["sim_nmm"] = project_to_scalp(fwd, s_nmm).astype(np.float32)
        log.info("generated sim_nmm: %d of %d effective-active train windows of %s, no replacement [%.0fs]",
                 len(nmm_idx), n_keep, init_path, made("sim_nmm", t0, s_nmm))
    if "sim_bg" in missing:
        t0 = time.time()
        # named by the simulator config too: the simulator changed on 2026-10-15 (decimation fix)
        bg_path = cache.path.with_name(f"sim_bg_sources_{Path(args.config).stem}_n{args.n_pretrain}_s{args.seed}.h5")
        if not bg_path.exists():
            cfg_bg = dataclasses.replace(cfg, simulate=dataclasses.replace(cfg.simulate, n_active_min=0, n_active_max=0))
            simulate_dataset(cfg_bg, fwd_std, bg_path, n_windows=args.n_pretrain, seed=args.seed + 7)
        with h5py.File(bg_path, "r") as f:
            s_bg = f["s"][:].astype(np.float32)
        corpora["sim_bg"] = project_to_scalp(fwd, s_bg).astype(np.float32)
        log.info("generated sim_bg: %d background-only simulator windows [%.0fs]", len(s_bg), made("sim_bg", t0, s_bg))
        del s_bg
    if "base_synth" in missing or "base_sdedit" in missing:
        den, norm, _ = build_trainable_denoiser(Path(args.base_ckpt), fwd, device)
        den.eval(); set_requires_grad(den, False)
        if "base_synth" in missing:
            t0 = time.time()
            s_b = b3._retry_oom(lambda: sample_sources(den, norm, cfg, args.n_pretrain, P, n_t, device=device,
                                                       seed=args.seed + 1, batch_size=args.batch,
                                                       num_steps=args.gen_steps, amp=True), "base_synth")
            corpora["base_synth"] = project_to_scalp(fwd, s_b).astype(np.float32)
            log.info("generated base_synth (%d steps) [%.0fs]", args.gen_steps, made("base_synth", t0, s_b)); del s_b
        if "base_sdedit" in missing:
            t0 = time.time()
            s_e, si, ss = b3._retry_oom(lambda: sdedit_sources(den, norm, cfg, sources["sim_nmm"], args.sigma_edit,
                                                               device=device, seed=args.seed + 3, batch_size=args.batch,
                                                               num_steps=args.gen_steps, amp=True, pop=None), "base_sdedit")
            corpora["base_sdedit"] = project_to_scalp(fwd, s_e).astype(np.float32)
            log.info("generated base_sdedit (sigma_edit %.2f -> start %d/%d, sigma %.3f) [%.0fs]", args.sigma_edit, si,
                     args.gen_steps, ss, made("base_sdedit", t0, s_e)); del s_e
        del den; free_cuda()
    if "alt_synth" in missing:
        alt_cfg = load_config(args.alt_config)
        den, norm, _ = build_trainable_denoiser(Path(args.alt_ckpt), fwd, device)
        den.eval(); set_requires_grad(den, False)
        t0 = time.time()
        s_a = b3._retry_oom(lambda: sample_sources(den, norm, alt_cfg, args.n_pretrain, P, n_t, device=device,
                                                   seed=args.seed + 5, batch_size=args.batch, num_steps=args.gen_steps,
                                                   amp=True), "alt_synth")
        corpora["alt_synth"] = project_to_scalp(fwd, s_a).astype(np.float32)
        log.info("generated alt_synth from %s [%.0fs]", args.alt_ckpt, made("alt_synth", t0, s_a)); del s_a, den
        free_cuda()
    stats = {a: b3.corpus_stats(corpora[a], fs) for a in synth}
    stats["real_interictal"] = b3.corpus_stats(x_ref, fs)
    stats["real_ictal"] = b3.corpus_stats(X[y == 1], fs)
    for a, st in stats.items():
        log.info("corpus %-15s exponent %.3f | alpha pw %+.3f | median ch std %.2f uV", a, st["exponent"],
                 st["alpha_pw"], st["amp_uV"])

    # --- pretrain -> freeze -> probe, K folds over patients -----------------------------
    t_pre = time.time()
    results = {a: [] for a in arms}  # (ps, qs, score (n,), pred (n,))
    pre_mse = {a: {} for a in arms}
    interictal_idx = np.flatnonzero(y == 0)

    def _pretrain(corpus, seed):
        def fn():
            torch.manual_seed(seed)
            return b3.pretrain_encoder(corpus, n_ch, args.epochs, args.pre_batch, args.pre_lr, device, seed)
        return b3._retry_oom(fn, "pretraining")

    for arm in arms:
        for ps in args.pretrain_seeds:
            t0 = time.time(); seed = args.seed + 11 + ps
            score = {qs: np.full(len(X), np.nan, np.float32) for qs in args.probe_seeds}
            pred = {qs: np.full(len(X), -1, np.int64) for qs in args.probe_seeds}
            emb_shared = None
            if arm == "scratch":
                torch.manual_seed(seed); enc = ConvEncoder(n_ch).to(device); pre_mse[arm][str(ps)] = float("nan")
                emb_shared = b3.embed_all(enc, X, device); del enc
            elif arm != "real_pretrain":
                enc, mse = _pretrain(corpora[arm], seed); pre_mse[arm][str(ps)] = mse
                emb_shared = b3.embed_all(enc, X, device); del enc
            mses = []
            for k, held in enumerate(folds):
                te = np.isin(subj, held); tr = ~te
                if arm == "real_pretrain":
                    pool = interictal_idx[tr[interictal_idx]]
                    draw = np.random.default_rng([args.seed, ps, k]).choice(pool, min(args.n_pretrain, len(pool)), replace=False)
                    enc, mse = _pretrain(X[np.sort(draw)], seed + 100 * k); mses.append(mse)
                    emb = b3.embed_all(enc, X, device); del enc
                else:
                    emb = emb_shared
                mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
                emb_tr = (emb[tr] - mu) / sd; emb_te = (emb[te] - mu) / sd
                emb_te_t = torch.as_tensor(emb_te, dtype=torch.float32, device=device)
                for qs in args.probe_seeds:
                    lin = b3.fit_probe(emb_tr, y[tr], 2, device, seed=qs)
                    with torch.no_grad():
                        logits = lin(emb_te_t)
                        score[qs][te] = torch.softmax(logits, 1)[:, 1].cpu().numpy()
                        pred[qs][te] = logits.argmax(1).cpu().numpy()
                del emb_te_t
            if arm == "real_pretrain":
                pre_mse[arm][str(ps)] = float(np.mean(mses))
            free_cuda()
            for qs in args.probe_seeds:
                results[arm].append((ps, qs, score[qs], pred[qs]))
            auc_s = np.mean([np.nanmean(per_subject(auroc, results[arm][-1 - i][2], y, subj, subjects))
                             for i in range(len(args.probe_seeds))])
            bacc_s = np.mean([np.nanmean(per_subject(b3.balanced_acc, results[arm][-1 - i][3], y, subj, subjects))
                              for i in range(len(args.probe_seeds))])
            log.info("arm %-15s pretrain seed %d | recon MSE %.3f | per-patient AUROC %.3f | bacc %.3f  [%.0fs]",
                     arm, ps, pre_mse[arm][str(ps)], auc_s, bacc_s, time.time() - t0)
    timings["pretrain_probe_s"] = time.time() - t_pre

    # --- metrics: per-patient matrices, bootstrap over patients AND pretraining seeds, paired contrasts ---
    # Two bootstraps on shared draws: patients only (the seed mean held fixed, as scripts/23) and the
    # joint one that also resamples the pretraining seeds, which the 2026-10-15 audit showed carry
    # variance as large as the patient half-width for the small contrasts. Tags use the joint CI.
    t0 = time.time()
    brng = np.random.default_rng(args.boot_seed)
    draws = brng.integers(0, n_subj, size=(args.n_boot, n_subj))
    n_ps = len(args.pretrain_seeds)
    seed_draws = brng.integers(0, n_ps, size=(args.n_boot, n_ps))  # pretraining seeds with replacement
    boot, arms_out = {}, {}
    for arm in arms:
        combos = results[arm]
        A = np.stack([per_subject(auroc, c[2], y, subj, subjects) for c in combos])  # (n_combos, n_subj)
        B = np.stack([per_subject(b3.balanced_acc, c[3], y, subj, subjects) for c in combos])
        pooled = [auroc(c[2], y) for c in combos]
        per_ps = {ps: [i for i, c in enumerate(combos) if c[0] == ps] for ps in args.pretrain_seeds}
        A_ps = np.stack([np.nanmean(A[ix], 0) for ix in per_ps.values()])  # (n_ps, n_subj): probe seeds averaged
        B_ps = np.stack([np.nanmean(B[ix], 0) for ix in per_ps.values()])
        boot[arm] = {"auc": np.nanmean(A[:, draws], axis=(0, 2)), "bacc": np.nanmean(B[:, draws], axis=(0, 2)),
                     "auc_joint": np.nanmean(A_ps[seed_draws[:, :, None], draws[:, None, :]], axis=(1, 2)),
                     "bacc_joint": np.nanmean(B_ps[seed_draws[:, :, None], draws[:, None, :]], axis=(1, 2))}
        arms_out[arm] = {
            "pretrain_mse": pre_mse[arm], "n_combos": len(combos),
            "auc_macro": float(np.nanmean(A)), "auc_seed_sd": b3.seed_sd([np.nanmean(A[ix]) for ix in per_ps.values()]),
            "auc_subj_ci": _ci(boot[arm]["auc"]), "auc_joint_ci": _ci(boot[arm]["auc_joint"]),
            "auc_pooled": float(np.mean(pooled)),
            "auc_per_seed": {str(ps): float(np.nanmean(A_ps[k])) for k, ps in enumerate(args.pretrain_seeds)},
            "bacc_macro": float(np.nanmean(B)), "bacc_seed_sd": b3.seed_sd([np.nanmean(B[ix]) for ix in per_ps.values()]),
            "bacc_subj_ci": _ci(boot[arm]["bacc"]), "bacc_joint_ci": _ci(boot[arm]["bacc_joint"]),
            "per_subject": {names[s]: {"auc": float(np.nanmean(A[:, i])), "bacc": float(np.nanmean(B[:, i]))}
                            for i, s in enumerate(subjects)},
            "per_combo": [{"pretrain_seed": c[0], "probe_seed": c[1], "auc_macro": float(np.nanmean(A[i])),
                           "bacc_macro": float(np.nanmean(B[i])), "auc_pooled": pooled[i]} for i, c in enumerate(combos)],
        }
    contrasts_out = {}
    for a, b_ in contrasts:
        d_seed = [arms_out[a]["auc_per_seed"][str(ps)] - arms_out[b_]["auc_per_seed"][str(ps)] for ps in args.pretrain_seeds]
        contrasts_out[f"{a}-{b_}"] = {
            "a": a, "b": b_,
            "auc_diff": arms_out[a]["auc_macro"] - arms_out[b_]["auc_macro"],
            "auc_ci": _ci(boot[a]["auc"] - boot[b_]["auc"]),
            "auc_joint_ci": _ci(boot[a]["auc_joint"] - boot[b_]["auc_joint"]),
            "auc_per_seed": d_seed, "auc_seeds_agree": bool(all(v > 0 for v in d_seed) or all(v < 0 for v in d_seed)),
            "bacc_diff": arms_out[a]["bacc_macro"] - arms_out[b_]["bacc_macro"],
            "bacc_ci": _ci(boot[a]["bacc"] - boot[b_]["bacc"]),
            "bacc_joint_ci": _ci(boot[a]["bacc_joint"] - boot[b_]["bacc_joint"]),
        }
    timings["bootstrap_s"] = time.time() - t0
    timings["total_s"] = time.time() - t_start

    report = {
        "config": vars(args), "dataset": ds_name, "n_windows": int(len(X)), "n_ictal": int((y == 1).sum()),
        "n_subjects": int(n_subj), "folds": [[names[s] for s in f] for f in folds], "n_channels": int(n_ch),
        "montage": {"electrodes": attrs["electrodes"], "reference": attrs["reference"], "ch_names": attrs["ch_names"]},
        "chance": {"auc": 0.5, "bacc": 0.5}, "arm_order": arms,
        "spectral": {"e_real": e_real, "pinkreal_exponent": e_real, "amp_real_uV": amp_real,
                     "pink_exponent": args.pink_exponent},
        "corpus_stats": stats, "cache": {"path": str(cache.path), "generated": new_arms, "reprojected": reprojected,
                                         "sources_from": args.sources_from,
                                         "loaded": [a for a in synth if a not in new_arms and a not in reprojected]},
        "timings": timings, "arms": arms_out, "contrasts": contrasts_out,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2, default=float)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    arms, con = report["arms"], report["contrasts"]
    n_ps = len(report["config"]["pretrain_seeds"])
    print("\n=== focal clinical target (%s): per-patient AUROC [95%% joint patient+seed bootstrap CI], bacc; %d pretraining seeds ==="
          % (report["dataset"], n_ps))
    for a in report["arm_order"]:
        r = arms[a]
        print("  %-15s AUROC %.3f [%.3f, %.3f] (patient-only [%.3f, %.3f]; seed sd %.3f; pooled %.3f) | bacc %.3f [%.3f, %.3f]" % (
            a, r["auc_macro"], *r["auc_joint_ci"], *r["auc_subj_ci"], r["auc_seed_sd"], r["auc_pooled"],
            r["bacc_macro"], *r["bacc_joint_ci"]))
    print("--- paired contrasts (A - B): AUROC [joint CI] tag, seeds agreeing on the sign, bacc [joint CI]")
    for k, c in con.items():
        n_agree = max(sum(v > 0 for v in c["auc_per_seed"]), sum(v < 0 for v in c["auc_per_seed"]))
        print("  %-30s AUROC %+.3f [%+.3f, %+.3f] %s (patient-only %s; %d/%d seeds) | bacc %+.3f [%+.3f, %+.3f] %s" % (
            k, c["auc_diff"], *c["auc_joint_ci"], _tag(c["auc_joint_ci"]), _tag(c["auc_ci"]), n_agree, n_ps,
            c["bacc_diff"], *c["bacc_joint_ci"], _tag(c["bacc_joint_ci"])))

    def t(k):
        return _tag(con[k]["auc_joint_ci"]) if k in con else "n/a"
    print("--- reads (AUROC)")
    print("  (a) biophysics beyond L on a focal target  sim_nmm - pinkreal_synth: %s" % t("sim_nmm-pinkreal_synth"))
    print("  (b) epileptiform patches specifically      sim_nmm - sim_bg:         %s" % t("sim_nmm-sim_bg"))
    print("  (c) diffusion prior on the simulator       base_sdedit - sim_nmm: %s | base_synth - sim_nmm: %s" % (
        t("base_sdedit-sim_nmm"), t("base_synth-sim_nmm")))
    synth = [a for a in report["arm_order"] if a not in ("scratch", "real_pretrain")]
    if synth and "real_pretrain" in arms:
        best = max(synth, key=lambda a: arms[a]["auc_macro"])
        print("  (d) real upper bound: best synthetic %s %.3f vs real_pretrain %.3f" % (
            best, arms[best]["auc_macro"], arms["real_pretrain"]["auc_macro"]))


def _plot(report, path):
    arms = report["arm_order"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, lab in zip(axes, ("auc", "bacc"), ("per-patient AUROC", "per-patient balanced acc")):
        v = [report["arms"][a][f"{key}_macro"] for a in arms]
        lo = [report["arms"][a][f"{key}_macro"] - report["arms"][a][f"{key}_subj_ci"][0] for a in arms]
        hi = [report["arms"][a][f"{key}_subj_ci"][1] - report["arms"][a][f"{key}_macro"] for a in arms]
        ax.bar(range(len(arms)), v, yerr=[lo, hi], capsize=3, color=["0.6" if a in ("scratch", "real_pretrain") else "C0"
                                                                      if "pink" in a else "C1" for a in arms])
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=45, ha="right")
        ax.axhline(0.5, color="k", lw=0.5); ax.set_ylabel(lab)
        ax.set_ylim(0.4, 1.0)
    fig.suptitle(f"ictal vs interictal transfer, {report['dataset']} ({report['n_subjects']} patients)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
