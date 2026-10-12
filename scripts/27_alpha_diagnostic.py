"""Alpha diagnostic: WHY is the simulated scalp alpha peak ~50x too dominant?

    uv run python scripts/27_alpha_diagnostic.py --smoke
    uv run python scripts/27_alpha_diagnostic.py            # cheap: ~2 min, numpy + projections

Script 23 printed the corpus statistics behind the B3-controls verdict: on the
clean HBN projection every simulator arm carries an alpha peak ~+2 log10 units
above the aperiodic line (FOOOF-lite `alpha_pw`) where real HBN scalp sits at
+0.37, and the per-parcel pink controls that beat it on sex/age carry no peak
at all. Masked reconstruction of a near-sinusoid is easy and teaches little.
Before retuning the simulator, this script asks WHICH mechanism puts the
excess there, by removing each one from the existing test corpora and
re-measuring:

  (i)   inter-parcel COHERENCE. The background Jansen-Rit parcels are coupled
        through the connectome and oscillate in phase, so their alpha adds
        coherently at the scalp (~N^2) while the asynchronous 1/f floor adds
        incoherently (~N). Manipulation: per-parcel random circular time shift
        (uniform 0..n_times samples) of the NON-active parcels. Every parcel's
        spectrum is kept exactly; the phase relations between parcels are gone
        (`simulate.dataset.shape_background`, the simulator's jitter knob).
  (ii)  per-parcel AMPLITUDE. The background parcels are simply too strong for
        the patches. Manipulation: non-active parcels x g, g in {0.5, 0.25}
        (the simulator's gain knob). NB on a stored corpus this scales the
        Jansen-Rit part and the floor together, so it moves the patch-vs-
        background balance, not the background's own spectral shape.
  (iii) both, at g = 0.5.

Two controls keep the reading honest:
  * global shift: the SAME random shift for every non-active parcel of a
    window. It has exactly the wrap-around seam of (i) (the window is not
    periodic, so a roll creates one discontinuity per rolled parcel) but keeps
    coherence, so (i) minus this control is the coherence effect alone.
  * analytic incoherent sum: scalp PSD = coherent projection of the active
    parcels + sum_p L[c,p]^2 PSD_p(f) over the non-active parcels. The
    seam-free prediction of what (i) should give.

Also measured directly: magnitude-squared coherence at the alpha peak between
random pairs of non-active parcels, two ways -- per window as specified
(scipy.signal.coherence, nperseg 250: only 3 segments, so a between-window
null gives its bias floor) and pooled over all windows for fixed parcel pairs
(null ~1/250, readable) -- and the "coherent-sum ratio" = per-window scalp
alpha power raw / after (i).

Outputs runs/phase4/alpha_diagnostic.json + .png and logs a VERDICT: the
excess alpha is mainly coherence (decoherence alone brings alpha_pw within
`--tol` of real), mainly amplitude (gain alone does), both, or neither. In
the "neither" case the scalp alpha_pw is compared with the background
parcels' own source-level alpha_pw, and a floor model (aperiodic line at the
peak set by the 1/f floor, so alpha_pw ~ C - log10(f/(1-f))) estimates the
`background_1f_fraction` that would reach the real value.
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
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import focality  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.projection import _NAM_TO_UV, project_to_scalp  # noqa: E402
from biodiff.simulate.dataset import shape_background  # noqa: E402

log = logging.getLogger("alphadiag")

HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
PEAK_BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (15.0, 30.0)}
ALPHA = PEAK_BANDS["alpha"]
ARM_ORDER = ["raw", "decohere", "gain0.50", "gain0.25", "both_g0.50", "global_shift", "incoherent_analytic"]


# --- spectrum fit (local copies of scripts/21; do not import the benchmark script) --
def welch_mean(x: np.ndarray, fs: float, nperseg: int | None = None):
    """Mean PSD over windows and channels. x: (n_win, n_ch, n_t)."""
    nperseg = nperseg or int(fs)
    f, P = signal.welch(x.reshape(-1, x.shape[-1]), fs=fs, nperseg=nperseg)
    return f, P.reshape(*x.shape[:-1], -1).mean(axis=(0, 1))


def welch_rows(x: np.ndarray, fs: float, nperseg: int | None = None):
    """Per-row PSD. x: (..., n_t) -> (freqs, (..., n_f))."""
    nperseg = nperseg or int(fs)
    return signal.welch(x, fs=fs, nperseg=nperseg, axis=-1)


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


# --- operator / data ------------------------------------------------------------
def build_operator(cfg):
    """HBN GSN-HydroCel-128 lead field, average-referenced (as in scripts/22/23)."""
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage="GSN-HydroCel-128", channels=HBN_CHANNELS),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    return fwd, np.array([HBN_CHANNELS.index(c) for c in names])


def load_sim(path: Path, idx: np.ndarray):
    with h5py.File(path, "r") as f:
        s = f["s"][idx].astype(np.float32)
        m = f["active_mask"][idx].astype(bool)
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()
                 if k.startswith("background") or k == "seed"}
    return s, m, attrs


def load_real(path: Path, reidx: np.ndarray, n: int, seed: int):
    with h5py.File(path, "r") as f:
        va = np.flatnonzero(f["split"][:] == 1)
        vi = np.sort(np.random.default_rng(seed).choice(va, size=min(n, len(va)), replace=False))
        return f["x"][vi][:, reidx].astype(np.float32)


# --- measurements ---------------------------------------------------------------
def scalp_stats(x: np.ndarray, fs: float) -> dict:
    """FOOOF-lite fit on the mean PSD + per-window alpha-band power (mean over channels)."""
    fr, pr = welch_mean(x, fs)
    fit = fit_aperiodic_peaks(pr, fr)
    _, P = welch_rows(x, fs)  # (n, ch, F)
    band = (fr >= ALPHA[0]) & (fr <= ALPHA[1])
    alpha_win = P[..., band].sum(-1).mean(1)  # (n,) uV^2 per window
    return {"exponent": fit["exponent"], "alpha_pw": fit["alpha_pw"], "alpha_cf": fit["alpha_cf"],
            "theta_pw": fit["theta_pw"], "beta_pw": fit["beta_pw"],
            "amp_uV": float(np.median(x.std(-1))), "_psd": pr, "_freqs": fr, "_alpha_win": alpha_win}


def source_stats(s: np.ndarray, amask: np.ndarray, fs: float) -> dict:
    """Focality, peak-in-patch rates and the per-parcel (source-level) spectrum fit."""
    foc = focality(s)
    eff = effective_active_mask(s, amask)
    power = (s.astype(np.float64) ** 2).mean(-1)
    peak = power.argmax(1)
    n = len(s)
    ignited = eff.any(1)
    in_eff = np.array([bool(eff[i, peak[i]]) for i in range(n)])
    patch_pow = np.array([power[i][amask[i]].max() for i in range(n)])
    bg_med = np.array([np.median(power[i][~amask[i]]) for i in range(n)])
    fsrc, psrc = welch_mean(s, fs)
    src_fit = fit_aperiodic_peaks(psrc, fsrc)
    # background parcels only: the spectrum an incoherent sum is made of
    _, Pp = welch_rows(s, fs)  # (n, p, F)
    pbg = (Pp * (~amask)[:, :, None]).sum((0, 1)) / max((~amask).sum(), 1)
    bg_fit = fit_aperiodic_peaks(pbg, fsrc)
    return {"focality_max_over_median": foc["max_over_median_power"],
            "parcels_holding_half_power": foc["parcels_holding_half_power"],
            "patch_over_background_median": float(np.median(patch_pow / np.maximum(bg_med, 1e-30))),
            "ignition_rate": float(ignited.mean()),
            "peak_in_effective_patch": float(in_eff[ignited].mean()) if ignited.any() else float("nan"),
            "peak_in_designed_patch": float(amask[np.arange(n), peak].mean()),
            "source_exponent": src_fit["exponent"], "source_alpha_pw": src_fit["alpha_pw"],
            "background_parcel_exponent": bg_fit["exponent"], "background_parcel_alpha_pw": bg_fit["alpha_pw"],
            "background_parcel_alpha_cf": bg_fit["alpha_cf"]}


def global_shift(s: np.ndarray, amask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Seam control: ONE random circular shift per window, applied to every non-active parcel."""
    out = np.array(s, copy=True)
    n_t = s.shape[-1]
    shifts = rng.integers(0, n_t + 1, size=len(s))
    for i in range(len(s)):
        rows = np.flatnonzero(~amask[i])
        out[i, rows] = np.roll(s[i, rows], int(shifts[i]), axis=-1)
    return out


def incoherent_sum_psd(fwd, s: np.ndarray, amask: np.ndarray, fs: float):
    """Mean scalp PSD if the non-active parcels added incoherently (no shift, no seam):
    coherent projection of the active parcels + sum_p L[c,p]^2 PSD_p(f) over background."""
    s_act = np.where(amask[:, :, None], s, np.float32(0.0))
    fr, p_act = welch_mean(project_to_scalp(fwd, s_act).astype(np.float32), fs)
    _, Pp = welch_rows(s.astype(np.float64), fs)  # (n, p, F) in (nA*m)^2/Hz
    w = (fwd.L.astype(np.float64) ** 2).mean(0) * _NAM_TO_UV ** 2  # (p,) mean over channels
    p_bg = np.einsum("p,npf->f", w, Pp * (~amask)[:, :, None]) / len(s)
    return fr, p_act + p_bg


def alpha_coherence(s: np.ndarray, amask: np.ndarray, pairs, cf: float, fs: float) -> dict:
    """Mean magnitude-squared coherence at the alpha peak over the given pairs.
    pairs: (i, a, j, b) -> parcel a of window i against parcel b of window j."""
    i, a, j, b = (np.asarray(v) for v in zip(*pairs))
    f, C = signal.coherence(s[i, a].astype(np.float64), s[j, b].astype(np.float64), fs=fs, nperseg=250, axis=-1)
    k = int(np.argmin(np.abs(f - cf)))
    band = (f >= ALPHA[0]) & (f <= ALPHA[1])
    return {"f_hz": float(f[k]), "msc_mean": float(C[:, k].mean()), "msc_median": float(np.median(C[:, k])),
            "msc_band_mean": float(C[:, band].mean()), "_msc": C[:, k]}


def pooled_msc(s: np.ndarray, amask: np.ndarray, parcel_pairs, cf: float, fs: float,
               rng: np.random.Generator, seg: int = 250) -> dict:
    """Magnitude-squared coherence at the alpha peak for fixed PARCEL pairs, pooling the
    cross-spectra over every window in which both parcels are non-active (Hann segments
    of `seg` samples, no overlap). The per-window estimate above has only 3 segments
    and a bias floor near 0.5; pooling ~250 segments puts the null near 1/250, so the
    same number is readable. `null`: the second parcel's windows are permuted."""
    n_t = s.shape[-1]
    nseg = n_t // seg
    win = np.hanning(seg)
    f = np.fft.rfftfreq(seg, 1.0 / fs)
    k = int(np.argmin(np.abs(f - cf)))
    msc, null = [], []
    for a, b in parcel_pairs:
        ok = np.flatnonzero(~amask[:, a] & ~amask[:, b])
        if ok.size < 2:
            continue
        xa = s[ok, a, : nseg * seg].astype(np.float64).reshape(-1, seg) * win
        xb = s[ok, b, : nseg * seg].astype(np.float64).reshape(-1, seg) * win
        Xa = np.fft.rfft(xa, axis=-1)[:, k]
        Xb = np.fft.rfft(xb, axis=-1)[:, k]
        sxx, syy = (np.abs(Xa) ** 2).sum(), (np.abs(Xb) ** 2).sum()
        msc.append(np.abs((Xa * np.conj(Xb)).sum()) ** 2 / max(sxx * syy, 1e-30))
        Xb_perm = Xb.reshape(-1, nseg)[rng.permutation(len(ok))].reshape(-1)
        null.append(np.abs((Xa * np.conj(Xb_perm)).sum()) ** 2 / max(sxx * syy, 1e-30))
    msc, null = np.array(msc), np.array(null)
    return {"f_hz": float(f[k]), "n_pairs": int(len(msc)), "msc_mean": float(msc.mean()),
            "msc_median": float(np.median(msc)), "msc_p90": float(np.percentile(msc, 90)),
            "null_mean": float(null.mean()), "null_p90": float(np.percentile(null, 90)),
            "frac_pairs_above_null_p99": float((msc > np.percentile(null, 99)).mean())}


def draw_pairs(amask: np.ndarray, n_pairs: int, rng: np.random.Generator):
    """2000 random (window, non-active a, non-active b) pairs, plus a between-window null
    with the same first members and b taken from a different window."""
    n = len(amask)
    within, between = [], []
    for _ in range(n_pairs):
        i = int(rng.integers(n))
        bg = np.flatnonzero(~amask[i])
        a, b = rng.choice(bg, size=2, replace=False)
        within.append((i, int(a), i, int(b)))
        j = int((i + 1 + rng.integers(n - 1)) % n)
        bj = np.flatnonzero(~amask[j])
        between.append((i, int(a), j, int(rng.choice(bj))))
    return within, between


# --- one corpus -------------------------------------------------------------------
def run_corpus(name, s, amask, attrs, fwd, fs, gains, rng, n_pairs, real_pw, tol):
    n_t = s.shape[-1]
    arms: dict[str, dict] = {}

    def measure(key, s_arm, note):
        t0 = time.time()
        x = project_to_scalp(fwd, s_arm).astype(np.float32)
        st = {**scalp_stats(x, fs), **source_stats(s_arm, amask, fs), "note": note}
        arms[key] = st
        log.info("  %-10s %-20s | exponent %.2f | alpha_pw %+.2f @ %.0f Hz | amp %.2f uV | focality %.1f "
                 "(n50 %.0f) | patch/bg %.1f | peak-in-eff %.2f | src bg alpha_pw %+.2f  [%.0fs]",
                 name, key, st["exponent"], st["alpha_pw"], st["alpha_cf"], st["amp_uV"],
                 st["focality_max_over_median"], st["parcels_holding_half_power"],
                 st["patch_over_background_median"], st["peak_in_effective_patch"],
                 st["background_parcel_alpha_pw"], time.time() - t0)
        return st

    measure("raw", s, "corpus as stored")
    s_dec = shape_background(s, amask, 1.0, n_t, np.random.default_rng([rng.integers(2**31), 1]))
    measure("decohere", s_dec, "(i) per-parcel circular shift U[0, n_t] on non-active parcels")
    for g in gains:
        measure(f"gain{g:.2f}", shape_background(s, amask, g, 0, rng), f"(ii) non-active parcels x {g}")
    g0 = gains[0]
    s_both = shape_background(s, amask, g0, n_t, np.random.default_rng([rng.integers(2**31), 2]))
    measure(f"both_g{g0:.2f}", s_both, f"(iii) decoherence + gain {g0}")
    measure("global_shift", global_shift(s, amask, np.random.default_rng([rng.integers(2**31), 3])),
            "control: same shift for all non-active parcels (seam without decoherence)")
    # analytic incoherent sum: scalp PSD only
    fr, p_inc = incoherent_sum_psd(fwd, s, amask, fs)
    fit = fit_aperiodic_peaks(p_inc, fr)
    arms["incoherent_analytic"] = {"exponent": fit["exponent"], "alpha_pw": fit["alpha_pw"], "alpha_cf": fit["alpha_cf"],
                                   "theta_pw": fit["theta_pw"], "beta_pw": fit["beta_pw"], "_psd": p_inc, "_freqs": fr,
                                   "note": "control: active coherent + sum_p L^2 PSD_p (no shift, no seam)"}
    log.info("  %-10s %-20s | exponent %.2f | alpha_pw %+.2f @ %.0f Hz   (PSD-only control)",
             name, "incoherent_analytic", fit["exponent"], fit["alpha_pw"], fit["alpha_cf"])

    # coherence between non-active parcels at the raw scalp alpha peak
    cf = arms["raw"]["alpha_cf"]
    within, between = draw_pairs(amask, n_pairs, rng)
    coh = {"raw": alpha_coherence(s, amask, within, cf, fs),
           "decohere": alpha_coherence(s_dec, amask, within, cf, fs),
           "global_shift": alpha_coherence(global_shift(s, amask, np.random.default_rng(99)), amask, within, cf, fs),
           "between_window_null": alpha_coherence(s, amask, between, cf, fs),
           "n_pairs": n_pairs, "nperseg": 250}
    log.info("  %-10s alpha MSC @ %.0f Hz over %d non-active pairs: raw %.3f | decohered %.3f | "
             "global-shift %.3f | between-window null %.3f", name, coh["raw"]["f_hz"], n_pairs,
             coh["raw"]["msc_mean"], coh["decohere"]["msc_mean"], coh["global_shift"]["msc_mean"],
             coh["between_window_null"]["msc_mean"])
    n_p = amask.shape[1]
    parcel_pairs = [tuple(rng.choice(n_p, size=2, replace=False)) for _ in range(min(n_pairs, 500))]
    coh["pooled"] = {"raw": pooled_msc(s, amask, parcel_pairs, cf, fs, np.random.default_rng(5)),
                     "decohere": pooled_msc(s_dec, amask, parcel_pairs, cf, fs, np.random.default_rng(5))}
    pr, pd = coh["pooled"]["raw"], coh["pooled"]["decohere"]
    log.info("  %-10s POOLED alpha MSC (%d parcel pairs x all windows): raw mean %.4f (median %.4f, p90 %.4f; "
             "null mean %.4f, p90 %.4f; %.0f%% of pairs above null p99) | decohered mean %.4f", name,
             pr["n_pairs"], pr["msc_mean"], pr["msc_median"], pr["msc_p90"], pr["null_mean"], pr["null_p90"],
             100 * pr["frac_pairs_above_null_p99"], pd["msc_mean"])

    # coherent-sum ratio: scalp alpha power raw / decohered, per window
    a_raw = arms["raw"]["_alpha_win"]
    ratio = {k: {"mean": float((a_raw / np.maximum(arms[k]["_alpha_win"], 1e-30)).mean()),
                 "median": float(np.median(a_raw / np.maximum(arms[k]["_alpha_win"], 1e-30)))}
             for k in ("decohere", "global_shift", f"gain{g0:.2f}", f"both_g{g0:.2f}")}
    log.info("  %-10s coherent-sum ratio (scalp alpha power raw / arm): decohere %.1f (median %.1f) | "
             "global-shift %.2f | gain%.2f %.1f | both %.1f", name, ratio["decohere"]["mean"],
             ratio["decohere"]["median"], ratio["global_shift"]["mean"], g0, ratio[f"gain{g0:.2f}"]["mean"],
             ratio[f"both_g{g0:.2f}"]["mean"])

    return {"arms": arms, "coherence": coh, "coherent_sum_ratio": ratio,
            "verdict": verdict(arms, real_pw, tol, gains, attrs.get("background_1f_fraction", 0.0))}


def verdict(arms, real_pw, tol, gains, frac_1f: float) -> dict:
    a0 = arms["raw"]["alpha_pw"]
    excess = a0 - real_pw
    dec = arms["decohere"]["alpha_pw"]
    seam = arms["global_shift"]["alpha_pw"] - a0  # what the wrap seam alone does to alpha_pw
    g_keys = [f"gain{g:.2f}" for g in gains]
    g_best = min(g_keys, key=lambda k: abs(arms[k]["alpha_pw"] - real_pw))
    gain = arms[g_best]["alpha_pw"]
    both = arms[f"both_g{gains[0]:.2f}"]["alpha_pw"]
    ana = arms["incoherent_analytic"]["alpha_pw"]
    bg = arms["raw"]["background_parcel_alpha_pw"]  # the parcels' own spectrum, before any summing

    def near(v):
        return abs(v - real_pw) <= tol

    def share(v):
        return float((a0 - v) / excess) if abs(excess) > 1e-9 else float("nan")

    # If the scalp alpha_pw is the parcel-level ratio, the one lever at the source is the
    # floor: with the aperiodic line at the peak set by the floor, PSD_floor(cf) ~ f/(1-f)
    # per unit Jansen-Rit power while the peak itself is fixed, so
    # alpha_pw(f) ~ C - log10(f/(1-f)). Calibrate C on this corpus and solve for real.
    frac_needed = float("nan")
    if 0.0 < frac_1f < 1.0:
        C = a0 + np.log10(frac_1f / (1.0 - frac_1f))
        r = 10.0 ** (C - real_pw)
        frac_needed = float(r / (1.0 + r))

    if near(dec):
        word = "mainly inter-parcel COHERENCE: decoherence alone brings alpha_pw near real"
    elif near(gain):
        word = "mainly per-parcel AMPLITUDE: background gain alone brings alpha_pw near real"
    elif near(both):
        word = "BOTH: neither manipulation alone suffices, decoherence + gain does"
    else:
        word = ("NEITHER: decoherence removes %.0f%% of the excess (seam alone %+.2f), gain %.0f%%, both %.0f%%. "
                "The scalp alpha_pw %+.2f equals the background parcels' OWN alpha_pw %+.2f and the analytic "
                "incoherent sum %+.2f: the excess is the per-parcel Jansen-Rit spectrum (a sharp alpha resonator "
                "over a steep tail), not how the parcels add. Lever: the broadband fraction (%s) or the background "
                "operating point, not gain or jitter." %
                (100 * share(dec), seam, 100 * share(gain), 100 * share(both), a0, bg, ana,
                 f"~{frac_needed:.2f} needed for real alpha_pw by the floor model" if np.isfinite(frac_needed)
                 else "no floor in this corpus to calibrate on"))
    return {"real_alpha_pw": real_pw, "tol": tol, "raw_alpha_pw": a0, "excess": excess,
            "background_parcel_alpha_pw": bg,
            "decohere_alpha_pw": dec, "decohere_share_of_excess": share(dec),
            "seam_effect_on_alpha_pw": seam, "decohere_minus_seam_alpha_pw": dec - seam,
            "incoherent_analytic_alpha_pw": ana, "incoherent_analytic_share_of_excess": share(ana),
            "best_gain_arm": g_best, "gain_alpha_pw": gain, "gain_share_of_excess": share(gain),
            "both_alpha_pw": both, "both_share_of_excess": share(both),
            "decohere_near_real": near(dec), "gain_near_real": near(gain), "both_near_real": near(both),
            "floor_model_fraction_needed": frac_needed, "corpus_1f_fraction": frac_1f,
            "verdict": word}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--phase1", default="data/sources-test.h5", help="Phase 1 simulator test corpus")
    ap.add_argument("--broadband", default="data/broadband/sources-test.h5", help="broadband simulator test corpus")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--n-sim", type=int, default=128, help="windows per simulated corpus (same indices in both)")
    ap.add_argument("--n-real", type=int, default=512)
    ap.add_argument("--n-pairs", type=int, default=2000, help="random non-active parcel pairs for the coherence")
    ap.add_argument("--gains", type=float, nargs="+", default=[0.5, 0.25], help="first one is also used in (iii)")
    ap.add_argument("--tol", type=float, default=0.3, help="'near real' = |alpha_pw - real| <= tol log10 units (2x)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase4/alpha_diagnostic.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_sim, args.n_real, args.n_pairs = 16, 64, 200
        args.out = str(Path(args.out).with_name(Path(args.out).stem + "_smoke.json"))
    t_start = time.time()

    cfg = load_config(args.config)
    fs = float(cfg.simulate.fs)
    fwd, reidx = build_operator(cfg)
    rng = np.random.default_rng(args.seed)

    # real reference
    x_real = load_real(Path(args.hbn), reidx, args.n_real, args.seed)
    real = scalp_stats(x_real, fs)
    log.info("real HBN (%d held-out windows): exponent %.2f | alpha_pw %+.2f @ %.0f Hz | amp %.1f uV",
             len(x_real), real["exponent"], real["alpha_pw"], real["alpha_cf"], real["amp_uV"])

    # simulated corpora: the broadband corpus is the Phase 1 corpus window-for-window
    # plus the floor, so the SAME indices give paired windows.
    with h5py.File(args.phase1, "r") as f:
        n_avail = f["s"].shape[0]
    idx = np.sort(rng.choice(n_avail, size=min(args.n_sim, n_avail), replace=False))
    corpora = {}
    for name, path in (("phase1", args.phase1), ("broadband", args.broadband)):
        if not Path(path).exists():
            log.warning("%s not found: skipping corpus %s", path, name)
            continue
        s, amask, attrs = load_sim(Path(path), idx)
        log.info("corpus %s: %d windows from %s, attrs %s", name, len(s), path, attrs)
        corpora[name] = run_corpus(name, s, amask, attrs, fwd, fs, args.gains, rng, args.n_pairs,
                                   real["alpha_pw"], args.tol)
        corpora[name]["attrs"] = attrs
        corpora[name]["n_windows"] = int(len(s))

    report = {
        "config": vars(args), "sim_indices": [int(i) for i in idx],
        "real": {k: v for k, v in real.items() if not k.startswith("_")},
        "corpora": {name: {
            "attrs": c["attrs"], "n_windows": c["n_windows"],
            "arms": {k: {kk: vv for kk, vv in a.items() if not kk.startswith("_")} for k, a in c["arms"].items()},
            "coherence": {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v)
                          for k, v in c["coherence"].items()},
            "coherent_sum_ratio": c["coherent_sum_ratio"], "verdict": c["verdict"],
        } for name, c in corpora.items()},
        "seconds": time.time() - t_start,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(real, corpora, args.gains[0], out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    real = report["real"]
    log.info("=" * 100)
    log.info("VERDICT: real HBN scalp alpha_pw %+.2f (exponent %.2f, alpha %.0f Hz); tolerance %.2f log10",
             real["alpha_pw"], real["exponent"], real["alpha_cf"], report["config"]["tol"])
    log.info("  %-10s %-20s | %-8s | %-8s | %-5s | %-8s | %-5s | %-11s | %-8s",
             "corpus", "arm", "exponent", "alpha_pw", "cf", "focality", "n50", "peak-in-eff", "amp uV")
    for name, c in report["corpora"].items():
        for k in ARM_ORDER:
            a = c["arms"].get(k)
            if a is None:
                continue
            log.info("  %-10s %-20s | %8.2f | %+8.2f | %5.0f | %8s | %5s | %11s | %8s", name, k, a["exponent"],
                     a["alpha_pw"], a["alpha_cf"],
                     f"{a['focality_max_over_median']:.1f}" if "focality_max_over_median" in a else "-",
                     f"{a['parcels_holding_half_power']:.0f}" if "parcels_holding_half_power" in a else "-",
                     f"{a['peak_in_effective_patch']:.2f}" if "peak_in_effective_patch" in a else "-",
                     f"{a['amp_uV']:.2f}" if "amp_uV" in a else "-")
        co, r = c["coherence"], c["coherent_sum_ratio"]
        log.info("  %-10s alpha MSC per window: raw %.3f | decohered %.3f | global-shift %.3f | null %.3f ; "
                 "pooled: raw %.4f (null %.4f, %.0f%% pairs > null p99) | decohered %.4f ; coherent-sum ratio "
                 "%.2f (median %.2f); seam alone %.2f", name, co["raw"]["msc_mean"], co["decohere"]["msc_mean"],
                 co["global_shift"]["msc_mean"], co["between_window_null"]["msc_mean"],
                 co["pooled"]["raw"]["msc_mean"], co["pooled"]["raw"]["null_mean"],
                 100 * co["pooled"]["raw"]["frac_pairs_above_null_p99"], co["pooled"]["decohere"]["msc_mean"],
                 r["decohere"]["mean"], r["decohere"]["median"], r["global_shift"]["mean"])
        v = c["verdict"]
        log.info("  %-10s excess %+.2f: decohere -> %+.2f (%.0f%% of excess; seam alone %+.2f; analytic incoherent "
                 "%+.2f; background parcels' own alpha_pw %+.2f) | %s -> %+.2f (%.0f%%) | both -> %+.2f (%.0f%%) | "
                 "floor model: fraction ~%.2f for real", name, v["excess"], v["decohere_alpha_pw"],
                 100 * v["decohere_share_of_excess"], v["seam_effect_on_alpha_pw"], v["incoherent_analytic_alpha_pw"],
                 v["background_parcel_alpha_pw"], v["best_gain_arm"], v["gain_alpha_pw"],
                 100 * v["gain_share_of_excess"], v["both_alpha_pw"], 100 * v["both_share_of_excess"],
                 v["floor_model_fraction_needed"])
        log.info("  %-10s VERDICT: %s", name, v["verdict"])


def _plot(real, corpora, g0, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    ax.loglog(real["_freqs"], real["_psd"], color="k", lw=2.4, label=f"real HBN ({real['alpha_pw']:+.2f})")
    styles = {"phase1": ("C0", "-"), "broadband": ("C1", "-")}
    for name, c in corpora.items():
        col, _ = styles.get(name, ("C2", "-"))
        a = c["arms"]
        ax.loglog(a["raw"]["_freqs"], a["raw"]["_psd"], color=col, lw=1.8, label=f"{name} raw ({a['raw']['alpha_pw']:+.2f})")
        if name == "broadband":
            ax.loglog(a["decohere"]["_freqs"], a["decohere"]["_psd"], color=col, ls="--", lw=1.6,
                      label=f"{name} + decohere ({a['decohere']['alpha_pw']:+.2f})")
            k = f"gain{g0:.2f}"
            ax.loglog(a[k]["_freqs"], a[k]["_psd"], color=col, ls=":", lw=1.6,
                      label=f"{name} + gain {g0} ({a[k]['alpha_pw']:+.2f})")
            ax.loglog(a["incoherent_analytic"]["_freqs"], a["incoherent_analytic"]["_psd"], color="0.5", ls="-.", lw=1.2,
                      label=f"{name} incoherent (analytic, {a['incoherent_analytic']['alpha_pw']:+.2f})")
    ax.set_xlim(1, 60)
    ax.axvspan(*ALPHA, color="0.92")
    ax.set_xlabel("Hz")
    ax.set_ylabel("scalp PSD (uV^2/Hz)")
    ax.set_title("Clean HBN projection: mean PSD (alpha_pw in legend)")
    ax.legend(fontsize=7)

    ax = axes[1]
    names = list(corpora)
    width = 0.8 / max(len(names), 1)
    xs = np.arange(len(ARM_ORDER))
    for j, name in enumerate(names):
        vals = [corpora[name]["arms"][k]["alpha_pw"] if k in corpora[name]["arms"] else np.nan for k in ARM_ORDER]
        ax.bar(xs + j * width, vals, width, color=styles.get(name, ("C2",))[0], label=name)
    ax.axhline(real["alpha_pw"], color="k", ls="--", label=f"real HBN {real['alpha_pw']:+.2f}")
    ax.axhspan(real["alpha_pw"] - 0.3, real["alpha_pw"] + 0.3, color="k", alpha=0.08)
    ax.set_xticks(xs + width * (len(names) - 1) / 2)
    ax.set_xticklabels(ARM_ORDER, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("alpha_pw (log10 above aperiodic)")
    ax.set_title("Alpha excess by manipulation")
    ax.legend(fontsize=8)

    ax = axes[2]
    if "broadband" in corpora:
        co = corpora["broadband"]["coherence"]
        bins = np.linspace(0, 1, 41)
        for k, col in (("raw", "C1"), ("decohere", "C0"), ("between_window_null", "0.5")):
            ax.hist(co[k]["_msc"], bins=bins, histtype="step", lw=1.8, color=col,
                    label=f"{k} (mean {co[k]['msc_mean']:.2f})")
        ax.set_xlabel(f"MSC at {co['raw']['f_hz']:.0f} Hz, non-active parcel pairs (broadband corpus)")
        ax.set_ylabel("pairs")
        ax.set_title("Inter-parcel alpha coherence")
        ax.legend(fontsize=8)
    fig.suptitle("Why is the simulated scalp alpha ~50x too dominant? (scripts/27)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
