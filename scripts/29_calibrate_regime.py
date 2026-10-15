"""Phase 6 calibration: move the Jansen-Rit BACKGROUND regime (slower, less resonant alpha).

    uv run python scripts/29_calibrate_regime.py --smoke --device cpu
    uv run python scripts/29_calibrate_regime.py

The simulated alpha peak sits at ~11 Hz where real EEG peaks at ~9 Hz (HBN children)
to ~10 Hz (LEMON adults), and every background parcel is a sharp resonator: its own
alpha-over-aperiodic ratio (`alpha_pw`, FOOOF-lite) is +3.6 log10 at the Phase 1
settings and +2.2 with a 0.3 broadband floor, which is why `background_1f_fraction`
had to reach 0.95 to pull the scalp peak down to the real +0.44 (scripts/25, 27).
Instead of drowning the background in floor, this script moves the regime itself:
`SimulateConfig.background_a_rate` / `background_b_rate` give each NON-active parcel
its own PSP rate constants (a column's alpha frequency scales with them), and the
background gain / drive ranges set how resonant the column is. Active parcels keep
the global constants, so the epileptiform regimes are untouched by construction.

What an isolated column does (tests/test_invariants, same measurement): scaling a
and b by s at FIXED A, B, p is a time stretch by 1/s with effective gains A/s, B/s
(the PSP integral is A/a), so a rate scale <= 0.9 alone flips the classic point
into the ~5 Hz spike-wave regime; co-scaling the gains (A s, B s) is the exact
stretch (11 -> 9.7 -> 9.0 -> 8.0 Hz at s = 1, 0.9, 0.82, 0.75, sharpness unchanged);
and lowering A alone at s = 1 is the "slower AND less resonant" direction (A 2.9 ->
10 Hz / +2.6, A 2.5 -> 9 Hz / +1.7). In the coupled network the drive from firing
neighbours shifts all of this, which is what the grid is for.

Grid (CLI lists): --rate-scales (applied to both a and b of the background parcels)
x --bg-A x --bg-B x --bg-p (range CENTRES, each with the default half-width: A
3.3 +- 0.3, B 22 +- 2, p 220 +- 100), at --fraction / --exponent / --gain. Every arm
simulates the SAME 64 windows (one batch, seed cfg.seed + 5000: the specs, patches
and coupling are identical across arms; the rate draws come from their own stream)
and reports:
  * SOURCE level, background parcels only (mean Welch PSD over non-active parcels):
    alpha_pw, alpha_cf (1 Hz grid, the standard fit), a 0.5 Hz-resolution alpha_cf,
    aperiodic exponent, the dominant frequency 2-30 Hz, per-parcel kurtosis / |skew|;
  * scalp, clean HBN projection (GSN-HydroCel-128, avg-ref, no measurement noise):
    aperiodic exponent 2-45 Hz, alpha_pw, alpha_cf, raw slope, amplitude;
  * patch dominance: max/median focality, parcels holding half the power (n50),
    peak-in-effective-patch, peak-in-designed-patch, patch/background power ratio;
  * the ACTIVE parcels' regime statistics: per-parcel kurtosis and |skew| over the
    designed-active and over the effective (ignited) parcels.

Regime rule: background alpha_cf within --cf-band (8.5-10 Hz), then the LOWEST
source-level background alpha_pw subject to peak-in-effective-patch >= 0.9 and the
ignited parcels' median kurtosis within 20% of the default regime's; plus one guard
the brief did not name, --bg-dominant-band (7-13 Hz) on the background's dominant
frequency, because a spike-wave background at ~4.5 Hz carries a 9 Hz harmonic that
passes the alpha_cf test (seen on the isolated column). Arms rejected by each guard
are listed in the JSON. Then the best regime is re-run at each --fractions-at-best
with --gain-at-best (0.25) and the floor --exponent, and the fraction rule picks the
smallest fraction whose scalp alpha_pw is within 0.3 of real (+0.44) with the scalp
exponent in 1.5-1.9. --also-ref-fractions runs the same fractions at the default
regime for a paired "how much floor did we save" read.

Outputs runs/phase6/regime_calibration.json / .png and a VERDICT block. --smoke:
2 rate scales x 1 A x 1 B x 1 p, 8 windows, one fraction; CPU-able with
--device cpu. The config files are not modified; the choice is the caller's.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import h5py
import numpy as np
from scipy import signal
from scipy.stats import kurtosis, skew

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import SimulateConfig, load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import focality, focality_per_window  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402
from biodiff.simulate.dataset import build_network, simulate_dataset  # noqa: E402
from biodiff.simulate.jansen_rit import JRParams  # noqa: E402

log = logging.getLogger("calibregime")

HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
PEAK_BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (15.0, 30.0)}
REAL_ALPHA_PW_FALLBACK = 0.44  # real HBN scalp alpha_pw (scripts/25 reference fit), without an HBN file
REAL_ALPHA_CF_FALLBACK = 9.0
REAL_EXPONENT_FALLBACK = 1.78
CF_BAND = (8.5, 10.0)  # background alpha_cf the regime rule admits (HBN ~9, LEMON ~10)
EXP_BAND = (1.5, 1.9)  # scalp exponent the fraction rule admits
MIN_PEAK_IN_EFF = 0.9
KURT_TOL = 0.2  # ignited-parcel median kurtosis within this fraction of the default regime's
ALPHA_TOL = 0.3  # |scalp alpha_pw - real| the fraction rule admits (2x in power)
BG_DOMINANT_BAND = (7.0, 13.0)  # background dominant frequency must stay in the alpha regime
_SC = SimulateConfig()
DEFAULTS = {"A": tuple(_SC.background_A), "B": tuple(_SC.background_B), "p": tuple(_SC.background_p)}
_JR = JRParams()


# --- spectrum fit (local copies of scripts/25; do not import the benchmark scripts) ---
def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None):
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


def raw_slope(psd_mean: np.ndarray, freqs: np.ndarray, fit=(2.0, 45.0)) -> float:
    """Plain 2-45 Hz log-log slope, peaks included (the `realism.spectral_slope` view)."""
    b = (freqs >= fit[0]) & (freqs <= fit[1])
    return float(np.polyfit(np.log10(freqs[b]), np.log10(psd_mean[b] + 1e-30), 1)[0])


def dominant_hz(psd: np.ndarray, freqs: np.ndarray, band=(2.0, 30.0)) -> float:
    """Frequency of the largest raw PSD value within `band`."""
    m = (freqs >= band[0]) & (freqs <= band[1])
    return float(freqs[m][np.argmax(psd[m])])


# --- operator / real reference ----------------------------------------------------
def build_operator(cfg):
    """HBN GSN-HydroCel-128 lead field, average-referenced (as in scripts/22/25)."""
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage="GSN-HydroCel-128", channels=HBN_CHANNELS),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    return fwd, np.array([HBN_CHANNELS.index(c) for c in names])


def load_real_psd(path: Path, reidx: np.ndarray, n: int, fs: float, seed: int):
    """Mean PSD of real HBN held-out windows (same channel order as the operator)."""
    with h5py.File(path, "r") as f:
        va = np.flatnonzero(f["split"][:] == 1)
        vi = np.sort(np.random.default_rng(seed).choice(va, size=min(n, len(va)), replace=False))
        x = f["x"][vi][:, reidx].astype(np.float32)
    fr, pr = welch_psd(x, fs)
    return fr, pr, float(np.median(x.std(-1)))


# --- regimes ------------------------------------------------------------------------
def _r(x: float, nd: int = 9) -> float:
    """Round away float dust so a centre of 3.3 gives exactly the (3.0, 3.6) default range."""
    return float(round(float(x), nd))


def centred_range(centre: float, default: tuple[float, float]) -> tuple[float, float]:
    """The default range shifted to `centre`, keeping its half-width."""
    hw = 0.5 * (default[1] - default[0])
    return (_r(centre - hw), _r(centre + hw))


def default_centre(default: tuple[float, float]) -> float:
    return _r(0.5 * (default[0] + default[1]))


@dataclasses.dataclass(frozen=True)
class Regime:
    rate_scale: float
    A_c: float
    B_c: float
    p_c: float

    @classmethod
    def make(cls, rate_scale: float, A_c: float, B_c: float, p_c: float) -> "Regime":
        return cls(_r(rate_scale), _r(A_c), _r(B_c), _r(p_c))

    def apply(self, sc, rate_spread: float) -> None:
        """Write this regime's background ranges into a SimulateConfig."""
        sc.background_a_rate = (_r(_JR.a * self.rate_scale * (1 - rate_spread)),
                                _r(_JR.a * self.rate_scale * (1 + rate_spread)))
        sc.background_b_rate = (_r(_JR.b * self.rate_scale * (1 - rate_spread)),
                                _r(_JR.b * self.rate_scale * (1 + rate_spread)))
        sc.background_A = centred_range(self.A_c, DEFAULTS["A"])
        sc.background_B = centred_range(self.B_c, DEFAULTS["B"])
        sc.background_p = centred_range(self.p_c, DEFAULTS["p"])

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def default_regime() -> Regime:
    return Regime.make(1.0, default_centre(DEFAULTS["A"]), default_centre(DEFAULTS["B"]), default_centre(DEFAULTS["p"]))


def arm_key(r: Regime, frac: float, gain: float) -> str:
    return f"s{r.rate_scale:.2f}_A{r.A_c:.2f}_B{r.B_c:.1f}_p{r.p_c:.0f}_f{frac:.2f}_g{gain:.2f}"


def _free(device: str) -> None:
    """Drop refs; hand cached blocks back to the driver only when this run uses the GPU
    (touching CUDA from a CPU run would create a context on a possibly busy card)."""
    gc.collect()
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.empty_cache()


def _retry_oom(fn, what, device, wait=60):
    """The GPU may be shared: on CUDA OOM free the cache, wait, retry exactly once."""
    if not str(device).startswith("cuda"):
        return fn()
    import torch

    try:
        return fn()
    except torch.cuda.OutOfMemoryError:
        log.warning("CUDA OOM during %s -- freeing and retrying once in %d s", what, wait)
    _free(device)
    time.sleep(wait)
    return fn()


def _stats(rows: np.ndarray) -> dict:
    """Median / mean per-row kurtosis and |skew|; rows: (k, n_t), DC-removed.

    Pearson kurtosis (a Gaussian is 3, a sinusoid 1.5), the convention of the
    `SimulateConfig` regime notes ("background kurtosis ~1.8, patch ~12.8 at K=3"),
    which also keeps the 20% guard away from zero."""
    if rows.shape[0] == 0:
        return {"kurtosis_median": float("nan"), "kurtosis_mean": float("nan"),
                "abs_skew_median": float("nan"), "abs_skew_mean": float("nan"), "n": 0}
    k = kurtosis(rows.astype(np.float64), axis=-1, fisher=False)
    s = np.abs(skew(rows.astype(np.float64), axis=-1))
    return {"kurtosis_median": float(np.median(k)), "kurtosis_mean": float(k.mean()),
            "abs_skew_median": float(np.median(s)), "abs_skew_mean": float(s.mean()), "n": int(rows.shape[0])}


# --- one arm ------------------------------------------------------------------------
def run_arm(cfg, fwd_sim, fwd_hbn, net, regime: Regime, frac, exponent, gain, rate_spread,
            n_windows, sim_batch, seed, scratch) -> dict:
    """Simulate one small corpus at (regime, frac, exponent, gain), project, and score it."""
    cfg_arm = copy.deepcopy(cfg)
    sc = cfg_arm.simulate
    regime.apply(sc, rate_spread)
    sc.background_1f_fraction = frac
    sc.background_1f_exponent = exponent
    sc.background_gain = gain
    sc.background_phase_jitter_ms = 0.0
    sc.sim_batch = sim_batch
    key = arm_key(regime, frac, gain)
    path = scratch / f"regime-{key}.h5"
    t0 = time.time()
    _retry_oom(lambda: simulate_dataset(cfg_arm, fwd_sim, path, n_windows, seed=seed, net=net),
               f"simulating {key}", sc.device)
    with h5py.File(path, "r") as h:
        s = h["s"][:].astype(np.float32)
        amask = h["active_mask"][:].astype(bool)
        assert float(h.attrs["background_1f_fraction"]) == frac
        assert float(h.attrs["background_gain"]) == gain
        assert np.allclose(h.attrs["background_a_rate"], sc.background_a_rate)
        assert np.allclose(h.attrs["background_b_rate"], sc.background_b_rate)
        per_parcel = bool(h.attrs["rate_constants_per_parcel"])
    _free(sc.device)
    fs = cfg.simulate.fs
    n = len(s)
    sim_seconds = time.time() - t0

    # --- source level: the background parcels' own spectrum (what the scalp alpha mirrors)
    fsrc, Pp = welch_rows(s, fs)  # (n, p, F) at 1 Hz
    bg_w = (~amask)[:, :, None]
    p_bg = (Pp * bg_w).sum((0, 1)) / max((~amask).sum(), 1)
    bg_fit = fit_aperiodic_peaks(p_bg, fsrc)
    fsrc2, Pp2 = welch_rows(s, fs, nperseg=2 * int(fs))  # 0.5 Hz: one segment per window
    p_bg2 = (Pp2 * bg_w).sum((0, 1)) / max((~amask).sum(), 1)
    bg_fit2 = fit_aperiodic_peaks(p_bg2, fsrc2)
    p_all = Pp.mean((0, 1))
    src_fit = fit_aperiodic_peaks(p_all, fsrc)

    # --- regime statistics: are the active parcels still epileptiform, the background still alpha?
    eff = effective_active_mask(s, amask)
    act_stats = _stats(s[amask])
    eff_stats = _stats(s[eff])
    bg_stats = _stats(s[~amask])

    # --- scalp: clean HBN projection, no measurement noise
    x = project_to_scalp(fwd_hbn, s).astype(np.float32)  # (n, 128, T) uV, avg-ref
    fr, pr = welch_psd(x, fs)
    fit = fit_aperiodic_peaks(pr, fr)

    # --- patch dominance
    foc = focality(s)
    per = focality_per_window(s)
    power = (s.astype(np.float64) ** 2).mean(-1)
    peak = power.argmax(1)
    ignited = eff.any(1)
    in_eff = np.array([bool(eff[i, peak[i]]) for i in range(n)])
    in_designed = amask[np.arange(n), peak]
    patch_pow = np.array([power[i][amask[i]].max() for i in range(n)])
    bg_med = np.array([np.median(power[i][~amask[i]]) for i in range(n)])
    bg_rms = float(np.median(np.sqrt(bg_med)))

    return {
        "key": key, "regime": regime.as_dict(),
        "background_a_rate": list(sc.background_a_rate), "background_b_rate": list(sc.background_b_rate),
        "background_A": list(sc.background_A), "background_B": list(sc.background_B),
        "background_p": list(sc.background_p), "rate_constants_per_parcel": per_parcel,
        "fraction": frac, "exponent_1f": exponent, "gain": gain, "rate_spread": rate_spread,
        "n_windows": int(n), "h5": str(path), "sim_seconds": sim_seconds,
        # source level, background parcels
        "bg_alpha_pw": bg_fit["alpha_pw"], "bg_alpha_cf": bg_fit["alpha_cf"],
        "bg_alpha_cf_fine": bg_fit2["alpha_cf"], "bg_alpha_pw_fine": bg_fit2["alpha_pw"],
        "bg_exponent": bg_fit["exponent"], "bg_dominant_hz": dominant_hz(p_bg2, fsrc2),
        "bg_theta_pw": bg_fit["theta_pw"], "bg_beta_pw": bg_fit["beta_pw"],
        "bg_rms_nAm": bg_rms,
        "bg_kurtosis_median": bg_stats["kurtosis_median"], "bg_abs_skew_median": bg_stats["abs_skew_median"],
        "source_exponent": src_fit["exponent"], "source_alpha_pw": src_fit["alpha_pw"],
        # active parcels' regime
        "active_kurtosis_median": act_stats["kurtosis_median"], "active_kurtosis_mean": act_stats["kurtosis_mean"],
        "active_abs_skew_median": act_stats["abs_skew_median"], "active_abs_skew_mean": act_stats["abs_skew_mean"],
        "active_n_parcels": act_stats["n"],
        "eff_kurtosis_median": eff_stats["kurtosis_median"], "eff_kurtosis_mean": eff_stats["kurtosis_mean"],
        "eff_abs_skew_median": eff_stats["abs_skew_median"], "eff_abs_skew_mean": eff_stats["abs_skew_mean"],
        "eff_n_parcels": eff_stats["n"],
        # scalp
        "scalp_exponent": fit["exponent"], "scalp_raw_slope": raw_slope(pr, fr),
        "scalp_alpha_cf": fit["alpha_cf"], "scalp_alpha_pw": fit["alpha_pw"],
        "scalp_theta_pw": fit["theta_pw"], "scalp_beta_pw": fit["beta_pw"],
        "scalp_amp_uV": float(np.median(x.std(-1))),
        # patch dominance
        "focality_max_over_median": foc["max_over_median_power"],
        "parcels_holding_half_power": foc["parcels_holding_half_power"],
        "patch_over_background_median": float(np.median(patch_pow / np.maximum(bg_med, 1e-30))),
        "ignition_rate": float(ignited.mean()),
        "peak_in_effective_patch": float(in_eff[ignited].mean()) if ignited.any() else float("nan"),
        "peak_in_designed_patch": float(in_designed.mean()),
        "_psd": pr, "_freqs": fr, "_psd_bg": p_bg, "_freqs_src": fsrc,
        "_per_window_focality": per["max_over_median_power"],
    }


# --- selection ----------------------------------------------------------------------
def _within(v: float, band) -> bool:
    return bool(np.isfinite(v)) and band[0] <= v <= band[1]


def select_regime(arms: dict, grid_keys: list[str], ref_key: str, cf_band, bg_band, kurt_tol, min_peak) -> dict:
    """Regime rule over the grid arms (all at the grid's fraction/gain). Guards are applied one
    by one so the JSON says which arm fell at which. Fallbacks: no arm admitted -> among the
    cf-band arms the lowest bg_alpha_pw (rule 'cf_band_only'); none in the cf band -> the arm
    with bg_alpha_cf nearest the band centre (rule 'none_in_cf_band')."""
    ref = arms[ref_key]
    ref_k = ref["eff_kurtosis_median"] if np.isfinite(ref["eff_kurtosis_median"]) else ref["active_kurtosis_median"]
    rejected = {"cf_band": [], "bg_dominant_band": [], "peak_in_effective_patch": [], "active_kurtosis": []}
    admitted = []
    for k in grid_keys:
        a = arms[k]
        ok = True
        if not _within(a["bg_alpha_cf_fine"], cf_band):  # 0.5 Hz fit: the 1 Hz bins would admit 10.4 and reject 8.4
            rejected["cf_band"].append(k)
            ok = False
        if not _within(a["bg_dominant_hz"], bg_band):
            rejected["bg_dominant_band"].append(k)
            ok = False
        if not (np.isfinite(a["peak_in_effective_patch"]) and a["peak_in_effective_patch"] >= min_peak):
            rejected["peak_in_effective_patch"].append(k)
            ok = False
        kk = a["eff_kurtosis_median"] if np.isfinite(a["eff_kurtosis_median"]) else a["active_kurtosis_median"]
        if not (np.isfinite(kk) and np.isfinite(ref_k) and abs(kk - ref_k) <= kurt_tol * abs(ref_k)):
            rejected["active_kurtosis"].append(k)
            ok = False
        if ok:
            admitted.append(k)

    def lowest_alpha(cands):
        # lowest background alpha_pw; ties -> cf nearest the band centre, then larger focality
        mid = 0.5 * (cf_band[0] + cf_band[1])
        return min(cands, key=lambda k: (round(arms[k]["bg_alpha_pw"], 6), abs(arms[k]["bg_alpha_cf"] - mid),
                                         -arms[k]["focality_max_over_median"]))

    rule = "lowest_bg_alpha_pw_within_guards"
    cands = admitted
    if not cands:
        rule = "cf_band_only"
        cands = [k for k in grid_keys if _within(arms[k]["bg_alpha_cf_fine"], cf_band)]
    if cands:
        best = lowest_alpha(cands)
    else:
        rule = "none_in_cf_band"
        mid = 0.5 * (cf_band[0] + cf_band[1])
        best = min(grid_keys, key=lambda k: (abs(arms[k]["bg_alpha_cf"] - mid), arms[k]["bg_alpha_pw"]))
    a = arms[best]
    return {
        "rule": rule, "cf_band": list(cf_band), "bg_dominant_band": list(bg_band), "kurtosis_tol": kurt_tol,
        "min_peak_in_effective_patch": min_peak, "reference_key": ref_key, "reference_eff_kurtosis_median": ref_k,
        "admitted": sorted(admitted), "rejected_by": {k: sorted(v) for k, v in rejected.items()},
        "best_key": best, "regime": a["regime"],
        "background_a_rate": a["background_a_rate"], "background_b_rate": a["background_b_rate"],
        "background_A": a["background_A"], "background_B": a["background_B"], "background_p": a["background_p"],
        "bg_alpha_pw": a["bg_alpha_pw"], "bg_alpha_cf": a["bg_alpha_cf"], "bg_alpha_cf_fine": a["bg_alpha_cf_fine"],
        "bg_dominant_hz": a["bg_dominant_hz"], "scalp_alpha_pw": a["scalp_alpha_pw"],
        "scalp_alpha_cf": a["scalp_alpha_cf"], "scalp_exponent": a["scalp_exponent"],
        "focality_max_over_median": a["focality_max_over_median"],
        "peak_in_effective_patch": a["peak_in_effective_patch"], "eff_kurtosis_median": a["eff_kurtosis_median"],
        "bg_alpha_pw_drop_vs_reference": a["bg_alpha_pw"] - ref["bg_alpha_pw"],
    }


def select_fraction(arms: dict, keys: list[str], real_alpha_pw: float, alpha_tol, exp_band) -> dict:
    """Fraction rule: the SMALLEST fraction with |scalp alpha_pw - real| <= alpha_tol and scalp
    exponent in exp_band. Fallback: smallest alpha_pw_err with the exponent in band
    ('nearest_in_exp_band'), then smallest alpha_pw_err overall ('nearest_overall')."""
    if not keys:
        return {"rule": "no_fraction_arms", "best_key": None}
    admitted = [k for k in keys if abs(arms[k]["scalp_alpha_pw"] - real_alpha_pw) <= alpha_tol
                and _within(arms[k]["scalp_exponent"], exp_band)]
    rule = "smallest_fraction_within_guards"
    if admitted:
        best = min(admitted, key=lambda k: arms[k]["fraction"])
    else:
        in_band = [k for k in keys if _within(arms[k]["scalp_exponent"], exp_band)]
        rule = "nearest_in_exp_band" if in_band else "nearest_overall"
        best = min(in_band or keys, key=lambda k: abs(arms[k]["scalp_alpha_pw"] - real_alpha_pw))
    a = arms[best]
    return {"rule": rule, "alpha_tol": alpha_tol, "exp_band": list(exp_band), "real_alpha_pw": real_alpha_pw,
            "admitted": sorted(admitted), "best_key": best, "fraction": a["fraction"], "gain": a["gain"],
            "exponent_1f": a["exponent_1f"], "scalp_alpha_pw": a["scalp_alpha_pw"],
            "alpha_pw_err": abs(a["scalp_alpha_pw"] - real_alpha_pw), "scalp_alpha_cf": a["scalp_alpha_cf"],
            "scalp_exponent": a["scalp_exponent"], "focality_max_over_median": a["focality_max_over_median"],
            "parcels_holding_half_power": a["parcels_holding_half_power"],
            "peak_in_effective_patch": a["peak_in_effective_patch"], "scalp_amp_uV": a["scalp_amp_uV"]}


# --- main ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--rate-scales", type=float, nargs="+", default=[1.0, 0.9, 0.82, 0.75],
                    help="scale on BOTH a and b of the background parcels (active parcels keep a=100, b=50)")
    ap.add_argument("--rate-spread", type=float, default=0.0,
                    help="fractional half-width of the per-parcel rate draw around scale*global (0 = all equal)")
    ap.add_argument("--bg-A", type=float, nargs="+", default=[3.3, 2.9, 2.5],
                    help=f"background_A range centres, half-width {0.5 * (DEFAULTS['A'][1] - DEFAULTS['A'][0]):.2f}")
    ap.add_argument("--bg-B", type=float, nargs="+", default=[default_centre(DEFAULTS["B"])],
                    help=f"background_B range centres, half-width {0.5 * (DEFAULTS['B'][1] - DEFAULTS['B'][0]):.1f}")
    ap.add_argument("--bg-p", type=float, nargs="+", default=[220.0, 320.0],
                    help=f"background_p range centres, half-width {0.5 * (DEFAULTS['p'][1] - DEFAULTS['p'][0]):.0f}")
    ap.add_argument("--fraction", type=float, default=0.0, help="broadband floor fraction for the grid")
    ap.add_argument("--exponent", type=float, default=1.5, help="floor 1/f exponent (grid and fraction stage)")
    ap.add_argument("--gain", type=float, default=1.0, help="background_gain for the grid")
    ap.add_argument("--fractions-at-best", type=float, nargs="*", default=[0.5, 0.7, 0.8, 0.9],
                    help="re-run the chosen regime at these floor fractions (empty list skips the stage)")
    ap.add_argument("--gain-at-best", type=float, default=0.25, help="background_gain for the fraction stage")
    ap.add_argument("--also-ref-fractions", action="store_true",
                    help="run the same fractions at the DEFAULT regime too (paired floor-saved read)")
    ap.add_argument("--cf-band", type=float, nargs=2, default=list(CF_BAND))
    ap.add_argument("--bg-dominant-band", type=float, nargs=2, default=list(BG_DOMINANT_BAND),
                    help="background dominant frequency (2-30 Hz raw PSD peak) must stay in this band")
    ap.add_argument("--kurtosis-tol", type=float, default=KURT_TOL)
    ap.add_argument("--min-peak-in-eff", type=float, default=MIN_PEAK_IN_EFF)
    ap.add_argument("--alpha-tol", type=float, default=ALPHA_TOL)
    ap.add_argument("--exp-band", type=float, nargs=2, default=list(EXP_BAND))
    ap.add_argument("--n-windows", type=int, default=64)
    ap.add_argument("--sim-batch", type=int, default=64, help="keep == n-windows: one batch per arm")
    ap.add_argument("--hbn", default="data/hbn_rest.h5", help="real HBN corpus for the reference fit")
    ap.add_argument("--n-real", type=int, default=512)
    ap.add_argument("--device", default=None, help="override simulate.device (e.g. cpu for the smoke)")
    ap.add_argument("--scratch", default="data/_calib_regime")
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="seed for the real-window draw only")
    ap.add_argument("--out", default="runs/phase6/regime_calibration.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.rate_scales, args.bg_A, args.bg_B, args.bg_p = [1.0, 0.82], [3.3], [22.0], [220.0]
        args.fractions_at_best = [0.9]
        args.n_windows, args.sim_batch, args.n_real = 8, 8, 64
        args.out = str(Path(args.out).with_name(Path(args.out).stem + "_smoke.json"))
    if args.sim_batch < args.n_windows:
        log.warning("sim_batch %d < n_windows %d: later windows' specs will differ across arms",
                    args.sim_batch, args.n_windows)
    t_start = time.time()

    cfg = load_config(args.config)
    if args.device:
        cfg.simulate.device = args.device
    fs = cfg.simulate.fs
    device = cfg.simulate.device
    # Simulator geometry from the corpus' own head model (montage-independent); scalp through HBN.
    fwd_sim = load_or_build(cfg.forward, cfg.paths.cache_dir)
    fwd_hbn, reidx = build_operator(cfg)
    assert list(fwd_hbn.parcel_names) == list(fwd_sim.parcel_names)
    net, _ = build_network(cfg, fwd_sim)
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    seed = cfg.seed + 5000  # distinct from train/val/test (1000/2000/3000) and scripts/25 (4000)

    real = None
    real_alpha_pw, real_alpha_cf, real_exp = REAL_ALPHA_PW_FALLBACK, REAL_ALPHA_CF_FALLBACK, REAL_EXPONENT_FALLBACK
    if Path(args.hbn).exists():
        fr_real, pr_real, amp_real = load_real_psd(Path(args.hbn), reidx, args.n_real, fs, args.seed)
        rf = fit_aperiodic_peaks(pr_real, fr_real)
        real = {"exponent": rf["exponent"], "raw_slope": raw_slope(pr_real, fr_real), "alpha_cf": rf["alpha_cf"],
                "alpha_pw": rf["alpha_pw"], "amp_uV": amp_real, "n": args.n_real, "_psd": pr_real, "_freqs": fr_real}
        real_alpha_pw, real_alpha_cf, real_exp = rf["alpha_pw"], rf["alpha_cf"], rf["exponent"]
        log.info("real HBN reference (same fit): exponent %.2f | raw slope %.2f | alpha %.1f Hz (pw %+.2f) | amp %.1f uV",
                 rf["exponent"], real["raw_slope"], rf["alpha_cf"], rf["alpha_pw"], amp_real)
    else:
        log.warning("%s not found: using fallback real references (alpha_pw %+.2f @ %.0f Hz, exponent %.2f)",
                    args.hbn, real_alpha_pw, real_alpha_cf, real_exp)

    arms: dict[str, dict] = {}
    written: list[Path] = []

    def do(regime: Regime, frac: float, gain: float) -> str:
        k = arm_key(regime, frac, gain)
        if k in arms:
            return k
        a = run_arm(cfg, fwd_sim, fwd_hbn, net, regime, frac, args.exponent, gain, args.rate_spread,
                    args.n_windows, args.sim_batch, seed, scratch)
        a["alpha_pw_err"] = abs(a["scalp_alpha_pw"] - real_alpha_pw)
        arms[k] = a
        written.append(Path(a["h5"]))
        log.info("ARM %s | src bg: alpha_pw %+.2f @ %.0f Hz (fine %.1f, dominant %.1f) exp %.2f rms %.2f "
                 "kurt %.2f |skew| %.2f | scalp: exp %.2f alpha_pw %+.2f @ %.0f Hz (err %.2f) amp %.1f uV | "
                 "focality %.1f (n50 %.0f) patch/bg %.1f peak-in-eff %.2f (ignited %.2f) | active kurt %.2f "
                 "(ignited %.2f, n %d) |skew| %.2f  [%.0fs]",
                 k, a["bg_alpha_pw"], a["bg_alpha_cf"], a["bg_alpha_cf_fine"], a["bg_dominant_hz"],
                 a["bg_exponent"], a["bg_rms_nAm"], a["bg_kurtosis_median"], a["bg_abs_skew_median"],
                 a["scalp_exponent"], a["scalp_alpha_pw"], a["scalp_alpha_cf"], a["alpha_pw_err"], a["scalp_amp_uV"],
                 a["focality_max_over_median"], a["parcels_holding_half_power"], a["patch_over_background_median"],
                 a["peak_in_effective_patch"], a["ignition_rate"], a["active_kurtosis_median"],
                 a["eff_kurtosis_median"], a["eff_n_parcels"], a["eff_abs_skew_median"], a["sim_seconds"])
        return k

    # --- stage 1: the regime grid (plus the default regime as the kurtosis reference) ----
    ref = default_regime()
    ref_key = do(ref, args.fraction, args.gain)  # the kurtosis reference, in the grid or added to it
    grid_keys: list[str] = []
    for s in args.rate_scales:
        for A_c in args.bg_A:
            for B_c in args.bg_B:
                for p_c in args.bg_p:
                    k = do(Regime.make(s, A_c, B_c, p_c), args.fraction, args.gain)
                    if k not in grid_keys:
                        grid_keys.append(k)
    if ref_key not in grid_keys:
        grid_keys.insert(0, ref_key)
    regime_sel = select_regime(arms, grid_keys, ref_key, tuple(args.cf_band), tuple(args.bg_dominant_band),
                               args.kurtosis_tol, args.min_peak_in_eff)
    log.info("REGIME rule=%s best %s: bg alpha_pw %+.2f (ref %+.2f) @ %.0f Hz (fine %.1f), scalp exp %.2f, "
             "focality %.1f, peak-in-eff %.2f, ignited kurt %.2f (ref %.2f); admitted %s; rejected %s",
             regime_sel["rule"], regime_sel["best_key"], regime_sel["bg_alpha_pw"], arms[ref_key]["bg_alpha_pw"],
             regime_sel["bg_alpha_cf"], regime_sel["bg_alpha_cf_fine"], regime_sel["scalp_exponent"],
             regime_sel["focality_max_over_median"], regime_sel["peak_in_effective_patch"],
             regime_sel["eff_kurtosis_median"], regime_sel["reference_eff_kurtosis_median"], regime_sel["admitted"],
             {k: v for k, v in regime_sel["rejected_by"].items() if v})

    # --- stage 2: the floor fraction at the chosen regime (and optionally at the default) ----
    best_regime = Regime.make(**regime_sel["regime"])
    if regime_sel["rule"] != "lowest_bg_alpha_pw_within_guards":
        log.warning("NO regime met every guard (rule %s): the fraction stage runs on the fallback pick %s, "
                    "read it as a demonstration, not a recommendation", regime_sel["rule"], regime_sel["best_key"])
    frac_keys = [do(best_regime, f, args.gain_at_best) for f in args.fractions_at_best]
    ref_frac_keys = [do(ref, f, args.gain_at_best) for f in args.fractions_at_best] if args.also_ref_fractions else []
    frac_sel = select_fraction(arms, frac_keys, real_alpha_pw, args.alpha_tol, tuple(args.exp_band))
    ref_frac_sel = (select_fraction(arms, ref_frac_keys, real_alpha_pw, args.alpha_tol, tuple(args.exp_band))
                    if ref_frac_keys else None)

    report = {
        "config": vars(args), "seed_used": seed, "device": device,
        "real_reference": None if real is None else {k: v for k, v in real.items() if not k.startswith("_")},
        "real_alpha_pw_used": real_alpha_pw, "real_alpha_cf_used": real_alpha_cf, "real_exponent_used": real_exp,
        "defaults": {"regime": ref.as_dict(), "ranges": {k: list(v) for k, v in DEFAULTS.items()},
                     "a": _JR.a, "b": _JR.b},
        "grid_keys": grid_keys, "fraction_keys": frac_keys, "reference_fraction_keys": ref_frac_keys,
        "arms": {k: {kk: vv for kk, vv in a.items() if not kk.startswith("_")} for k, a in arms.items()},
        "regime_selection": regime_sel, "fraction_selection": frac_sel, "reference_fraction_selection": ref_frac_sel,
        "recommendation": _recommend(arms, regime_sel, frac_sel, args),
        "seconds": time.time() - t_start,
        "note": ("Grid arms share one batch of windows (specs, patches, coupling identical; only the background "
                 "regime differs). bg_* are source-level statistics of the NON-active parcels; eff_* are the "
                 "ignited (effective-active) parcels, the kurtosis guard uses eff_kurtosis_median. "
                 "--bg-dominant-band is a guard beyond the stated rule (a spike-wave background's harmonic "
                 "can pass the alpha_cf test). Config files are not modified; the choice is the caller's."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2, default=_json_default)
    _plot(arms, grid_keys, frac_keys, ref_frac_keys, ref_key, regime_sel, frac_sel, real, real_alpha_pw,
          args, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)

    if not args.keep_scratch:
        for p in written:
            p.unlink(missing_ok=True)
        try:
            scratch.rmdir()  # only if nothing else lives there
        except OSError:
            log.info("left %s in place (not empty)", scratch)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _recommend(arms, regime_sel, frac_sel, args) -> dict:
    a = arms[regime_sel["best_key"]]
    rec = {"background_a_rate": a["background_a_rate"], "background_b_rate": a["background_b_rate"],
           "background_A": a["background_A"], "background_B": a["background_B"], "background_p": a["background_p"],
           "background_1f_exponent": args.exponent, "regime_rule": regime_sel["rule"],
           "regime_admitted": regime_sel["rule"] == "lowest_bg_alpha_pw_within_guards"}
    if frac_sel.get("best_key"):
        rec.update({"background_1f_fraction": frac_sel["fraction"], "background_gain": frac_sel["gain"],
                    "fraction_rule": frac_sel["rule"], "fraction_admitted": bool(frac_sel["admitted"])})
    return rec


def _verdict(report):
    arms, rs, fsel, real = report["arms"], report["regime_selection"], report["fraction_selection"], report["real_reference"]
    rpw, rcf, rex = report["real_alpha_pw_used"], report["real_alpha_cf_used"], report["real_exponent_used"]
    log.info("=" * 150)
    log.info("VERDICT: real HBN scalp alpha_pw %+.2f @ %.0f Hz, exponent %.2f%s | regime guards: bg alpha_cf in %s, "
             "bg dominant in %s, peak-in-eff >= %.2f, ignited kurtosis within %.0f%% of the default's (%.2f)",
             rpw, rcf, rex, "" if real else " (fallback values)", rs["cf_band"], rs["bg_dominant_band"],
             rs["min_peak_in_effective_patch"], 100 * rs["kurtosis_tol"], rs["reference_eff_kurtosis_median"])
    hdr = ("  %-34s | %-8s %-4s %-4s %-5s %-6s | %-8s %-4s %-6s %-5s %-6s | %-8s %-8s %-6s %-5s %-7s | "
           "%-8s %-5s %-8s %-11s")
    log.info(hdr, "arm", "frac", "gain", "s", "A_c", "p_c", "bg_a_pw", "cf", "cf.5", "dom", "bg_rms",
             "sc_expo", "sc_a_pw", "sc_cf", "amp", "a_err", "focality", "n50", "peak-eff", "ignited kurt")
    tagged = {rs["best_key"]: "  <- regime choice"}
    if fsel.get("best_key"):
        tagged[fsel["best_key"]] = tagged.get(fsel["best_key"], "") + "  <- fraction choice"
    for section, keys in (("grid", report["grid_keys"]), ("fractions at best regime", report["fraction_keys"]),
                          ("fractions at default regime", report["reference_fraction_keys"])):
        if not keys:
            continue
        log.info("  -- %s --", section)
        for k in keys:
            a = arms[k]
            log.info("  %-34s | %8.2f %4.2f %4.2f %5.2f %6.0f | %+8.2f %4.0f %6.1f %5.1f %6.2f | %8.2f %+8.2f %6.0f %5.1f "
                     "%7.2f | %8.1f %5.0f %8.2f %11.2f%s", k, a["fraction"], a["gain"], a["regime"]["rate_scale"],
                     a["regime"]["A_c"], a["regime"]["p_c"], a["bg_alpha_pw"], a["bg_alpha_cf"], a["bg_alpha_cf_fine"],
                     a["bg_dominant_hz"], a["bg_rms_nAm"], a["scalp_exponent"], a["scalp_alpha_pw"], a["scalp_alpha_cf"],
                     a["scalp_amp_uV"], a["alpha_pw_err"], a["focality_max_over_median"], a["parcels_holding_half_power"],
                     a["peak_in_effective_patch"], a["eff_kurtosis_median"], tagged.get(k, ""))
    log.info("  regime rule: %s | admitted %s | rejected: %s", rs["rule"], rs["admitted"],
             {k: v for k, v in rs["rejected_by"].items() if v} or "none")
    admitted_regime = rs["rule"] == "lowest_bg_alpha_pw_within_guards"
    log.info("  REGIME %s: background_a_rate=%s background_b_rate=%s background_A=%s background_B=%s background_p=%s "
             "-> bg alpha_pw %+.2f (default %+.2f, drop %.2f) @ %.0f Hz (fine %.1f), scalp alpha %+.2f @ %.0f Hz, "
             "exponent %.2f, focality %.1f, peak-in-eff %.2f, ignited kurtosis %.2f%s",
             "CHOICE" if admitted_regime else "FALLBACK (no arm met every guard)",
             rs["background_a_rate"], rs["background_b_rate"], rs["background_A"], rs["background_B"],
             rs["background_p"], rs["bg_alpha_pw"], arms[rs["reference_key"]]["bg_alpha_pw"],
             -rs["bg_alpha_pw_drop_vs_reference"], rs["bg_alpha_cf"], rs["bg_alpha_cf_fine"], rs["scalp_alpha_pw"],
             rs["scalp_alpha_cf"], rs["scalp_exponent"], rs["focality_max_over_median"], rs["peak_in_effective_patch"],
             rs["eff_kurtosis_median"], "" if admitted_regime else "  -- NOT a recommendation; widen the grid")
    if fsel.get("best_key"):
        log.info("  fraction rule: %s | admitted %s", fsel["rule"], fsel["admitted"])
        log.info("  FRACTION CHOICE at that regime: background_1f_fraction=%.2f background_1f_exponent=%.1f "
                 "background_gain=%.2f -> scalp alpha_pw %+.2f (real %+.2f, err %.2f) @ %.0f Hz, exponent %.2f, "
                 "focality %.1f (n50 %.0f), peak-in-eff %.2f, amp %.1f uV%s", fsel["fraction"], fsel["exponent_1f"],
                 fsel["gain"], fsel["scalp_alpha_pw"], fsel["real_alpha_pw"], fsel["alpha_pw_err"], fsel["scalp_alpha_cf"],
                 fsel["scalp_exponent"], fsel["focality_max_over_median"], fsel["parcels_holding_half_power"],
                 fsel["peak_in_effective_patch"], fsel["scalp_amp_uV"],
                 "" if fsel["admitted"] else "  (NO fraction met both guards; nearest shown)")
        rsel = report.get("reference_fraction_selection")
        if rsel and rsel.get("best_key"):
            log.info("  same fractions at the DEFAULT regime: rule %s -> fraction %.2f, alpha_pw %+.2f (err %.2f), "
                     "exponent %.2f, focality %.1f", rsel["rule"], rsel["fraction"], rsel["scalp_alpha_pw"],
                     rsel["alpha_pw_err"], rsel["scalp_exponent"], rsel["focality_max_over_median"])
    log.info("  (the choice is the caller's; no config file is modified)")


def _plot(arms, grid_keys, frac_keys, ref_frac_keys, ref_key, rs, fsel, real, real_alpha_pw, args, path):
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    axes = axes.ravel()
    best = rs["best_key"]
    G = [arms[k] for k in grid_keys]

    def series(key_fn, x_fn, y_fn):
        """Group grid arms by key_fn, return {label: (xs, ys)} sorted by x."""
        out: dict[str, tuple[list, list]] = {}
        for a in G:
            out.setdefault(key_fn(a), ([], []))
            out[key_fn(a)][0].append(x_fn(a))
            out[key_fn(a)][1].append(y_fn(a))
        return {k: tuple(zip(*sorted(zip(xs, ys)))) for k, (xs, ys) in out.items()}

    # 1. background alpha_cf vs rate scale
    ax = axes[0]
    for lab, (xs, ys) in series(lambda a: f"A{a['regime']['A_c']:.2f} B{a['regime']['B_c']:.0f} p{a['regime']['p_c']:.0f}",
                                lambda a: a["regime"]["rate_scale"], lambda a: a["bg_alpha_cf_fine"]).items():
        ax.plot(xs, ys, "o-", label=lab)
    ax.axhspan(*args.cf_band, color="C2", alpha=0.15, label=f"target {args.cf_band[0]}-{args.cf_band[1]} Hz")
    if real is not None:
        ax.axhline(real["alpha_cf"], color="k", ls=":", lw=1, label="real HBN")
    ax.set_xlabel("rate scale (a, b of background parcels)")
    ax.set_ylabel("background alpha_cf (0.5 Hz grid)")
    ax.set_title("Background alpha frequency vs rate scale")
    ax.legend(fontsize=6)

    # 2. background alpha_pw vs bg-A
    ax = axes[1]
    for lab, (xs, ys) in series(lambda a: f"s{a['regime']['rate_scale']:.2f} p{a['regime']['p_c']:.0f} B{a['regime']['B_c']:.0f}",
                                lambda a: a["regime"]["A_c"], lambda a: a["bg_alpha_pw"]).items():
        ax.plot(xs, ys, "o-", label=lab)
    ax.axhline(arms[ref_key]["bg_alpha_pw"], color="k", ls="--", lw=1, label="default regime")
    ax.set_xlabel("background_A centre (mV)")
    ax.set_ylabel("source bg alpha_pw (log10 above aperiodic)")
    ax.set_title("Background resonance vs excitatory gain")
    ax.legend(fontsize=6)

    # 3. background alpha_pw vs bg-p
    ax = axes[2]
    for lab, (xs, ys) in series(lambda a: f"s{a['regime']['rate_scale']:.2f} A{a['regime']['A_c']:.2f} B{a['regime']['B_c']:.0f}",
                                lambda a: a["regime"]["p_c"], lambda a: a["bg_alpha_pw"]).items():
        ax.plot(xs, ys, "s-", label=lab)
    ax.axhline(arms[ref_key]["bg_alpha_pw"], color="k", ls="--", lw=1, label="default regime")
    ax.set_xlabel("background_p centre (pulses/s)")
    ax.set_ylabel("source bg alpha_pw")
    ax.set_title("Background resonance vs drive")
    ax.legend(fontsize=6)

    def bars(ax, keys, y_fn, ylabel, title, hline=None, hlabel=None, band=None):
        xs = np.arange(len(keys))
        cols = ["C3" if k == best else ("C1" if k in rs["admitted"] else "C0") for k in keys]
        ax.bar(xs, [y_fn(arms[k]) for k in keys], color=cols, alpha=0.85)
        if hline is not None:
            ax.axhline(hline, color="k", ls="--", lw=1, label=hlabel)
        if band is not None:
            ax.axhspan(*band, color="C2", alpha=0.15)
        ax.set_xticks(xs)
        ax.set_xticklabels([k.split("_f")[0] for k in keys], rotation=70, ha="right", fontsize=6)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if hlabel:
            ax.legend(fontsize=7)

    # 4. scalp exponent per grid arm
    bars(axes[3], grid_keys, lambda a: a["scalp_exponent"], "scalp aperiodic exponent 2-45 Hz",
         "Scalp exponent (grid; red = choice, orange = admitted)",
         hline=real["exponent"] if real else None, hlabel="real HBN" if real else None, band=tuple(args.exp_band))
    # 5. focality per grid arm
    ax = axes[4]
    bars(ax, grid_keys, lambda a: a["focality_max_over_median"], "max/median parcel power", "Focality (grid)")
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(grid_keys)), [arms[k]["peak_in_effective_patch"] for k in grid_keys], "k.", ms=5)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("peak-in-effective-patch (dots)")
    # 6. ignited-parcel kurtosis per grid arm, with the +-tol band around the default
    ref_k = rs["reference_eff_kurtosis_median"]
    ax = axes[5]
    bars(ax, grid_keys, lambda a: a["eff_kurtosis_median"], "median per-parcel kurtosis (ignited parcels)",
         "Active regime unchanged? (grid)", hline=ref_k, hlabel="default regime",
         band=(ref_k * (1 - args.kurtosis_tol), ref_k * (1 + args.kurtosis_tol)) if np.isfinite(ref_k) else None)
    ax.plot(np.arange(len(grid_keys)), [arms[k]["bg_abs_skew_median"] * 10 for k in grid_keys], "kx", ms=4,
            label="background |skew| x10")
    ax.legend(fontsize=7)

    # 7. source background PSDs (grid)
    ax = axes[6]
    for k in grid_keys:
        a = arms[k]
        ax.loglog(a["_freqs_src"], a["_psd_bg"], lw=2 if k == best else 0.9, alpha=1.0 if k == best else 0.7,
                  label=f"{k.split('_f')[0]} ({a['bg_alpha_pw']:+.2f} @ {a['bg_alpha_cf_fine']:.1f})")
    ax.axvspan(8, 13, color="0.92")
    ax.set_xlim(1, 60)
    ax.set_xlabel("Hz")
    ax.set_ylabel("background parcel PSD (nAm^2/Hz)")
    ax.set_title("Source-level background spectrum (grid)")
    ax.legend(fontsize=5)

    # 8. the fraction stage
    ax = axes[7]
    if frac_keys:
        fr = [arms[k]["fraction"] for k in frac_keys]
        ax.plot(fr, [arms[k]["scalp_alpha_pw"] for k in frac_keys], "o-", color="C3",
                label=f"scalp alpha_pw, chosen regime (g={args.gain_at_best})")
        ax.plot(fr, [arms[k]["scalp_exponent"] for k in frac_keys], "s--", color="C0", label="scalp exponent, chosen regime")
        if ref_frac_keys:
            ax.plot([arms[k]["fraction"] for k in ref_frac_keys], [arms[k]["scalp_alpha_pw"] for k in ref_frac_keys],
                    "o:", color="C1", label="scalp alpha_pw, default regime")
            ax.plot([arms[k]["fraction"] for k in ref_frac_keys], [arms[k]["scalp_exponent"] for k in ref_frac_keys],
                    "s:", color="C4", label="scalp exponent, default regime")
        ax.axhspan(real_alpha_pw - args.alpha_tol, real_alpha_pw + args.alpha_tol, color="C3", alpha=0.1)
        ax.axhline(real_alpha_pw, color="C3", ls=":", lw=1, label=f"real alpha_pw {real_alpha_pw:+.2f}")
        ax.axhspan(*args.exp_band, color="C0", alpha=0.08)
        if fsel.get("best_key"):
            ax.axvline(fsel["fraction"], color="k", lw=1, ls="--", label=f"fraction choice {fsel['fraction']:.2f}")
        ax.set_xlabel("background_1f_fraction")
        ax.set_title("Floor fraction at the chosen regime")
        ax.legend(fontsize=7)
    else:
        ax.set_axis_off()
    title = f"Phase 6 regime calibration: regime {best}"
    if fsel.get("best_key"):
        title += f" | fraction {fsel['fraction']:.2f} (alpha_pw {fsel['scalp_alpha_pw']:+.2f}, exp {fsel['scalp_exponent']:.2f})"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
