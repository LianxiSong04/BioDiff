#!/usr/bin/env python
"""Hand-made-feature audit of the seizure target on the corrected ingest (CPU only).

Same features, patient folds, linear probe and patient bootstrap as the first
audit (runs/phase7/audit/features.py, which read the first ingest), but on
data/{chbmit,siena}/windows_v2.h5 with the folds of
runs/phase7/focal_{ds}_v2.json. Also stores the per-class median window RMS and
the max-channel excess kurtosis of 2,000 real windows per class, which the
first audit took from other files.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/34_seizure_feature_audit.py

Writes runs/phase7/audit/features_{chbmit,siena}_v2.json.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.signal import welch
from scipy.stats import kurtosis, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
b3 = importlib.import_module("23_b3_controls")

torch.set_num_threads(8)

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
MERGE = {"chbmit": [("chb21", "chb01")]}  # the same child, as in the transfer runs


def auroc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def per_subject(score, y, subj, subjects):
    return np.array([auroc(score[subj == s], y[subj == s]) for s in subjects])


def ci(v):
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def quantiles(a):
    return {"median": float(np.median(a)), "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75))}


def run(ds: str) -> dict:
    t0 = time.time()
    rep = json.load(open(ROOT / f"runs/phase7/focal_{ds}_v2.json", encoding="utf-8"))
    with h5py.File(ROOT / f"data/{ds}/windows_v2.h5", "r") as h:
        X = h["x"][:].astype(np.float32)
        y = h["y"][:].astype(int)
        subj = h["subject"][:].astype(int)
        names = [str(s) for s in h.attrs["subject_names"]]
        fs = float(h.attrs["fs"])
    for src, dst in MERGE.get(ds, []):
        subj[subj == names.index(src)] = names.index(dst)
    subjects = np.unique(subj)
    n_subj = len(subjects)
    folds = [np.array([names.index(n) for n in f]) for f in rep["folds"]]

    # --- features (identical to the first audit)
    rms = np.sqrt((X.astype(np.float64) ** 2).mean(axis=(1, 2)))
    logrms = np.log(rms)
    Xn = (X / rms[:, None, None]).astype(np.float32)  # == rms_normalize
    f, P = welch(Xn, fs=fs, nperseg=250, axis=-1)  # (n, C, F)
    Pm = P.mean(1)
    expo = np.empty(len(X))
    alpha_pw = np.empty(len(X))
    for i in range(len(X)):
        fit = b3.fit_aperiodic_peaks(Pm[i], f)
        expo[i], alpha_pw[i] = fit["exponent"], fit["alpha_pw"]
    tot = P[:, :, (f >= 1) & (f <= 45)].sum(-1)
    bp = np.stack([P[:, :, (f >= lo) & (f < hi)].sum(-1) / tot for lo, hi in BANDS.values()], -1)
    rel_alpha = Pm[:, (f >= 8) & (f < 13)].sum(-1) / Pm[:, (f >= 1) & (f <= 45)].sum(-1)
    ch_frac = (Xn ** 2).mean(-1)
    line_len = np.abs(np.diff(Xn, axis=-1)).mean(-1)
    shape_feats = np.concatenate(
        [np.log(bp.reshape(len(X), -1) + 1e-9), np.log(ch_frac + 1e-9), np.log(line_len + 1e-9),
         expo[:, None], alpha_pw[:, None]], 1).astype(np.float32)
    print(f"[{ds}] n={len(X)} ictal={int(y.sum())} patients={n_subj} features {shape_feats.shape} in {time.time() - t0:.0f}s")

    out = {
        "windows": f"data/{ds}/windows_v2.h5", "folds_from": f"runs/phase7/focal_{ds}_v2.json",
        "n": int(len(X)), "n_ictal": int(y.sum()), "n_patients": int(n_subj),
        "median_rms_ictal_uV": float(np.median(rms[y == 1])),
        "median_rms_inter_uV": float(np.median(rms[y == 0])),
    }

    # --- single-feature direct scores (no fitting, global sign)
    for nm, sc in [("logrms", logrms), ("exponent", expo), ("rel_alpha", rel_alpha), ("alpha_pw", alpha_pw)]:
        ps = per_subject(sc, y, subj, subjects)
        out[nm] = {"macro": float(np.nanmean(ps)), "min": float(np.nanmin(ps)), "max": float(np.nanmax(ps)),
                   "n_below_0.5": int((ps < 0.5).sum()), "pooled": auroc(sc, y)}
        print(f"  single {nm:10s} macro {out[nm]['macro']:.3f} below-chance {out[nm]['n_below_0.5']}/{n_subj}")

    # --- linear probes under the transfer runs' patient folds
    def cv_probe(F, seeds=(0, 1, 2)):
        A = []
        for qs in seeds:
            score = np.full(len(X), np.nan, np.float32)
            for held in folds:
                te = np.isin(subj, held)
                tr = ~te
                mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
                lin = b3.fit_probe((F[tr] - mu) / sd, y[tr], 2, "cpu", seed=qs)
                with torch.no_grad():
                    z = torch.as_tensor((F[te] - mu) / sd, dtype=torch.float32)
                    score[te] = torch.softmax(lin(z), 1)[:, 1].numpy()
            A.append(per_subject(score, y, subj, subjects))
        return np.stack(A)

    draws = np.random.default_rng(1234).integers(0, n_subj, size=(2000, n_subj))
    for nm, F in [("probe_logrms_only", logrms[:, None].astype(np.float32)),
                  ("probe_shape_only", shape_feats),
                  ("probe_shape+logrms", np.concatenate([shape_feats, logrms[:, None]], 1).astype(np.float32))]:
        A = cv_probe(F)
        boot = np.nanmean(A[:, draws], axis=(0, 2))
        out[nm] = {"macro": float(np.nanmean(A)), "ci": ci(boot),
                   "per_patient": {names[s]: float(np.nanmean(A[:, i])) for i, s in enumerate(subjects)}}
        print(f"  {nm:22s} macro {out[nm]['macro']:.3f} CI [{out[nm]['ci'][0]:.3f}, {out[nm]['ci'][1]:.3f}]")

    # --- waveform sharpness of real windows (2,000 per class, as the first audit)
    for label, key in ((1, "ictal"), (0, "interictal")):
        pool = np.flatnonzero(y == label)
        sel = np.sort(np.random.default_rng(label).choice(pool, size=min(2000, len(pool)), replace=False))
        k = kurtosis(X[sel].astype(np.float64), axis=-1, fisher=True, bias=True).max(1)
        out[f"max_kurt_{key}"] = {"n": int(len(sel)), **quantiles(k), "frac_gt5": float((k > 5).mean())}
        print(f"  max-channel kurtosis {key:10s} median {np.median(k):.2f} frac>5 {(k > 5).mean():.3f}")

    # --- spectral distance of each cached synthetic corpus to real interictal EEG, against its AUROC
    from scipy.stats import spearmanr
    from biodiff.evaluation.realism import welch_psd

    f_r, P_real = welch_psd(X[y == 0], fs)
    band = (f_r >= 2) & (f_r <= 45)

    def shape_lsd(P):
        a, b = np.log10(P[band] + 1e-30), np.log10(P_real[band] + 1e-30)
        return float(np.sqrt(np.mean(((a - a.mean()) - (b - b.mean())) ** 2)))

    i50 = np.argmin(np.abs(f_r - 50))
    nb = ((f_r >= 46) & (f_r <= 48)) | ((f_r >= 52) & (f_r <= 54))
    spec = {"line50_ratio_real_interictal": float(P_real[i50] / P_real[nb].mean()), "arms": {}}
    with h5py.File(ROOT / f"data/{ds}/corpora_v2.h5", "r") as h:
        for a in h["x"].keys():
            if a not in rep["arms"]:
                continue
            _, P = welch_psd(h["x"][a][:].astype(np.float32), fs)
            spec["arms"][a] = {"lsd": shape_lsd(P), "auc": rep["arms"][a]["auc_macro"]}
    arms = sorted(spec["arms"])
    rho, p = spearmanr([spec["arms"][a]["lsd"] for a in arms], [spec["arms"][a]["auc"] for a in arms])
    spec["spearman_lsd_auc"] = [float(rho), float(p)]
    out["spectral_distance"] = spec
    print(f"  spectral distance vs AUROC over {len(arms)} synthetic arms: Spearman {rho:+.3f} (p {p:.2f}); "
          f"50 Hz line ratio of real interictal {spec['line50_ratio_real_interictal']:.2f}")

    out["time_s"] = time.time() - t0
    return out


if __name__ == "__main__":
    for ds in ("chbmit", "siena"):
        res = run(ds)
        p = ROOT / f"runs/phase7/audit/features_{ds}_v2.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        print(f"[write] {p.relative_to(ROOT)}")
