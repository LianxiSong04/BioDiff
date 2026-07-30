"""Distributional realism of generated scalp EEG.

Phase 1 is fully simulated, so "realistic" here means *distributionally
indistinguishable from held-out NMM simulations projected through the same lead
field* -- not from real clinical EEG. That is a genuinely weaker claim, and the
right one for this phase: it asks whether the diffusion prior has learned the
simulator's manifold, which is exactly what Phase 1 sets out to prove. Comparing
against real EEG only becomes meaningful once the prior is refined on real data
(Phase 3).

No single number settles this (generative-quality evaluation for EEG is itself
unsolved), so these are several complementary views:

* **Spectral** -- does it get the rhythms right?
* **Topographic** -- does it get the volume conduction right? This one is the
  point: scalp covariance is imposed by `L`, so it tests whether the generated
  *sources* are anatomically sane, not just whether the traces look like EEG.
* **Two-sample (MMD)** -- an omnibus check that catches what the first two miss.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Average PSD over windows and channels. x: (n_win, n_ch, n_t)."""
    nperseg = nperseg or int(fs)
    f, P = signal.welch(x.reshape(-1, x.shape[-1]), fs=fs, nperseg=nperseg)
    return f, P.reshape(*x.shape[:-1], -1).mean(axis=(0, 1))


def log_spectral_distance(
    x_gen: np.ndarray, x_real: np.ndarray, fs: float, fmin: float = 1.0, fmax: float = 45.0
) -> float:
    """Mean |log10 PSD_gen - log10 PSD_real| over the EEG band, in decades.

    Compared in the log domain because EEG power spans orders of magnitude
    across frequency; a linear difference would be dominated entirely by the
    delta/alpha peak and blind to everything above 15 Hz.
    """
    f, Pg = welch_psd(x_gen, fs)
    _, Pr = welch_psd(x_real, fs)
    b = (f >= fmin) & (f <= fmax)
    return float(np.abs(np.log10(Pg[b] + 1e-30) - np.log10(Pr[b] + 1e-30)).mean())


def band_powers(x: np.ndarray, fs: float) -> dict[str, float]:
    """Relative power in the canonical EEG bands."""
    f, P = welch_psd(x, fs)
    b = (f >= 1) & (f <= 45)
    total = P[b].sum()
    out = {}
    for lo, hi, name in [(1, 4, "delta"), (4, 8, "theta"), (8, 13, "alpha"), (13, 30, "beta"), (30, 45, "gamma")]:
        m = (f >= lo) & (f < hi)
        out[name] = float(P[m].sum() / max(total, 1e-30))
    return out


def spectral_slope(x: np.ndarray, fs: float, fmin: float = 5.0, fmax: float = 45.0) -> float:
    """log-log PSD slope. Real EEG sits between -1 and -2."""
    f, P = welch_psd(x, fs)
    b = (f >= fmin) & (f <= fmax)
    return float(np.polyfit(np.log10(f[b]), np.log10(P[b] + 1e-30), 1)[0])


def channel_covariance(x: np.ndarray) -> np.ndarray:
    """Correlation matrix across channels, pooled over windows."""
    flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    return np.corrcoef(flat)


def topography_distance(x_gen: np.ndarray, x_real: np.ndarray) -> dict:
    """How closely does generated scalp EEG reproduce the real spatial structure?

    The inter-channel correlation matrix is a direct fingerprint of volume
    conduction. A sensor-space generative model has to *learn* this from data
    and can get it subtly wrong; here it is imposed by construction, since every
    generated window is a real source configuration pushed through the true `L`.
    So this metric is less a test of the generator than of whether its sources
    are anatomically plausible -- an implausible source still yields a valid
    topography, just the wrong one.
    """
    Cg, Cr = channel_covariance(x_gen), channel_covariance(x_real)
    iu = np.triu_indices(Cg.shape[0], 1)
    return {
        "cov_frobenius_rel": float(np.linalg.norm(Cg - Cr) / max(np.linalg.norm(Cr), 1e-30)),
        "cov_offdiag_corr": float(np.corrcoef(Cg[iu], Cr[iu])[0, 1]),
        "cov_offdiag_mae": float(np.abs(Cg[iu] - Cr[iu]).mean()),
    }


def focality(s: np.ndarray) -> dict:
    """How spatially concentrated is source activity? `s`: (n_win, n_parcels, n_times).

    The single most diagnostic view of a *source* prior, and the one that scalp-
    space metrics cannot see. Spectral, topographic and amplitude statistics can
    all match while the spatial structure is completely wrong: a diffuse source
    and a focal one produce scalp EEG with similar spectra and (because both go
    through the same `L`) plausible topographies, so those metrics pass while the
    thing that matters for source imaging is absent.

    Measured on the step-3000 prior: generated sources reached max/median parcel
    power of 6.3 against the simulator's 41.0, spreading half their power over
    126 parcels where the NMM uses 44 -- despite per-parcel std (3.15 vs 2.77)
    and per-window peak amplitude (34.4 vs 34.4 nA*m) matching almost exactly.
    That gap is why DPS localized at chance: a prior that cannot express a focal
    patch cannot let the posterior find one.
    """
    per = focality_per_window(s)
    return {
        "max_over_median_power": float(np.median(per["max_over_median_power"])),
        "parcels_holding_half_power": float(np.median(per["parcels_holding_half_power"])),
        "n_parcels": int(s.shape[1]),
    }


def focality_per_window(s: np.ndarray) -> dict[str, np.ndarray]:
    """Per-window focality arrays behind `focality`.

    The generation track calibrates the focality *distribution*, not its median
    (the recurring trap: a generator can hit the median while overlapping real
    poorly). This returns the raw per-window quantities so a caller can compare
    whole distributions and read peak against background separately -- `max/median`
    rising is meaningless if the background collapsed rather than the peak
    sharpening (the same amplitude confound as the imaging trajectory work).
    """
    power = (s.astype(np.float64) ** 2).mean(axis=-1)  # (n_win, n_parcels)
    ratio = power.max(axis=1) / np.maximum(np.median(power, axis=1), 1e-30)
    # Parcel count holding half the total power: a direct read of concentration.
    srt = np.sort(power, axis=1)[:, ::-1]
    cum = np.cumsum(srt, axis=1) / np.maximum(srt.sum(axis=1, keepdims=True), 1e-30)
    n50 = np.array([int(np.searchsorted(c, 0.5)) + 1 for c in cum])
    return {
        "max_over_median_power": ratio,
        "parcels_holding_half_power": n50.astype(np.float64),
        "peak_power_nAm2": power.max(axis=1),
        "median_power_nAm2": np.median(power, axis=1),
    }


def _features(x: np.ndarray, fs: float) -> np.ndarray:
    """Per-window summary features for the two-sample test.

    Log band-power per channel plus the channel amplitude profile. Raw traces
    are useless for MMD -- they are phase-random, so two samples from the *same*
    distribution look maximally far apart in the raw space.
    """
    f, P = signal.welch(x, fs=fs, nperseg=int(fs), axis=-1)
    feats = []
    for lo, hi in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]:
        m = (f >= lo) & (f < hi)
        feats.append(np.log10(P[..., m].sum(axis=-1) + 1e-30))
    feats.append(np.log10(x.std(axis=-1) + 1e-30))
    return np.concatenate(feats, axis=-1)  # (n_win, n_ch * 6)


def mmd_rbf(a: np.ndarray, b: np.ndarray, gamma: float | None = None) -> float:
    """Unbiased MMD^2 with an RBF kernel; 0 means indistinguishable.

    Bandwidth defaults to the median heuristic. Read it against
    `mmd_null_level`, never on its own -- MMD^2 has no absolute scale, and a
    finite sample from a distribution against *itself* does not give 0.
    """
    # Standardize with *pooled* statistics. Scaling each sample by its own mean
    # and std would subtract away precisely the differences MMD exists to
    # detect: a generator whose output is systematically larger than the real
    # data would be rescaled to match it and score as identical. Pooling puts
    # both samples in one common frame, which only equalizes units.
    ab = np.vstack([a, b])
    mu, sd = ab.mean(0), ab.std(0) + 1e-12
    a, b = (a - mu) / sd, (b - mu) / sd
    ab = np.vstack([a, b])
    d2 = ((ab[:, None, :] - ab[None, :, :]) ** 2).sum(-1)
    if gamma is None:
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / max(med, 1e-12)
    K = np.exp(-gamma * d2)
    n, m = len(a), len(b)
    Kaa, Kbb, Kab = K[:n, :n], K[n:, n:], K[:n, n:]
    # Unbiased: drop the diagonal self-similarity terms.
    s_aa = (Kaa.sum() - np.trace(Kaa)) / (n * (n - 1))
    s_bb = (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1))
    return float(s_aa + s_bb - 2 * Kab.mean())


def mmd_null_level(x: np.ndarray, fs: float, n_perm: int = 8, seed: int = 0) -> float:
    """MMD between two halves of the *same* set -- the "indistinguishable" reference.

    Without this the MMD number is uninterpretable: it says what value a
    genuinely perfect generator would score at this sample size.
    """
    rng = np.random.default_rng(seed)
    feats = _features(x, fs)
    vals = []
    for _ in range(n_perm):
        idx = rng.permutation(len(feats))
        h = len(idx) // 2
        vals.append(mmd_rbf(feats[idx[:h]], feats[idx[h : 2 * h]]))
    return float(np.mean(vals))


def evaluate_realism(x_gen: np.ndarray, x_real: np.ndarray, fs: float) -> dict:
    """All distributional-realism metrics for generated vs held-out scalp EEG."""
    out = {
        "log_spectral_distance": log_spectral_distance(x_gen, x_real, fs),
        "spectral_slope_gen": spectral_slope(x_gen, fs),
        "spectral_slope_real": spectral_slope(x_real, fs),
        "ptp_uV_gen": float(np.median(x_gen.max(-1) - x_gen.min(-1))),
        "ptp_uV_real": float(np.median(x_real.max(-1) - x_real.min(-1))),
    }
    out.update(topography_distance(x_gen, x_real))
    n = min(len(x_gen), len(x_real))
    out["mmd"] = mmd_rbf(_features(x_gen[:n], fs), _features(x_real[:n], fs))
    out["mmd_null"] = mmd_null_level(x_real[: 2 * n], fs)
    bg, br = band_powers(x_gen, fs), band_powers(x_real, fs)
    for k in bg:
        out[f"band_{k}_gen"] = bg[k]
        out[f"band_{k}_real"] = br[k]
    return out
