"""Source-recovery metrics against known ground truth.

Only meaningful on simulated data, where the active patch is known by
construction. That is the whole reason Phase 1 is fully simulated: it is the one
setting where "did the inversion find the right source?" has an exact answer.
"""

from __future__ import annotations

import numpy as np

from biodiff.forward.leadfield import ForwardOperator


def parcel_power(s: np.ndarray) -> np.ndarray:
    """Per-parcel signal power. (..., n_parcels, n_times) -> (..., n_parcels).

    Power, not amplitude: the sign of a dipole is arbitrary under the fixed
    orientation convention (it flips with the surface normal), so any metric
    that respects the physics must be sign-invariant.
    """
    return (s.astype(np.float64) ** 2).mean(axis=-1)


def effective_active_mask(
    s_true: np.ndarray,
    active_mask: np.ndarray,
    factor: float = 3.0,
) -> np.ndarray:
    """Restrict the ground-truth label to patches that actually emit signal.

    The simulator labels a parcel "active" by *intent* -- it was given
    epileptiform gains. But Jansen-Rit has a quiescent fixed point, and a patch
    that lands there sits silent: measured on the test split, 13.5% of
    labelled-active parcels carry *less* power than the median background
    parcel (5th percentile: 0.04x background), while the ones that do ignite
    average ~39x. Whether a patch fires turns out to hinge on network drive
    (median coupling K=6.2 for firing patches vs 3.1 for silent ones).

    Both masks are worth reporting, and they answer different questions:

    * `active_mask` (intent) is the clinically meaningful target -- an
      epileptogenic zone is the thing you want to find whether or not it
      happens to be discharging in this 2-second window.
    * `effective` (this function) is the fair target for an inverse solver.
      Scoring a solver on finding a source that emits no field is not a hard
      test, it is an impossible one: that source is not merely in the
      operator's null space, it is not there at all.

    Reporting only intent understates every method by the same ~13.5%; the
    oracle itself scores AUC 0.874 rather than 1.0 against it, which is the
    clearest possible sign the label -- not the method -- is what is off.
    """
    power = parcel_power(s_true)
    out = np.zeros_like(active_mask, dtype=bool)
    for i in range(len(power)):
        bg = power[i][~active_mask[i]]
        thresh = (np.median(bg) if len(bg) else 0.0) * factor
        out[i] = active_mask[i] & (power[i] > thresh)
    return out


def peak_localization_error(
    s_est: np.ndarray,
    active_mask: np.ndarray,
    fwd: ForwardOperator,
) -> np.ndarray:
    """Distance in mm from the estimated peak parcel to the nearest true active parcel.

    Reported per window. Using the *nearest* true parcel rather than a specific
    seed keeps the metric well-defined when a window contains several patches:
    finding any one of them correctly should not be punished for not being the
    other.
    """
    power = parcel_power(s_est)
    peak = np.argmax(power, axis=-1)  # (n_windows,)
    out = np.empty(len(peak))
    for i, p in enumerate(peak):
        true_idx = np.flatnonzero(active_mask[i])
        if len(true_idx) == 0:
            out[i] = np.nan
            continue
        d = np.linalg.norm(fwd.centroids[true_idx] - fwd.centroids[p], axis=1)
        out[i] = d.min() * 1000.0  # metres -> mm
    return out


def detection_auc(s_est: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """AUC for ranking active parcels above inactive ones, by estimated power.

    Computed via the rank-sum identity rather than a sweep over thresholds.
    Complements localization error: a solver can put its single peak in the
    right place while smearing power everywhere (high AUC is then a genuinely
    different claim from low peak error), or vice versa.
    """
    power = parcel_power(s_est)
    out = np.empty(len(power))
    for i in range(len(power)):
        pos = active_mask[i]
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        if n_pos == 0 or n_neg == 0:
            out[i] = np.nan
            continue
        # Average ranks handle ties correctly; scipy's rankdata is overkill here.
        order = np.argsort(power[i], kind="stable")
        ranks = np.empty(len(power[i]), dtype=np.float64)
        ranks[order] = np.arange(1, len(power[i]) + 1)
        vals, inv, counts = np.unique(power[i], return_inverse=True, return_counts=True)
        mean_rank = np.zeros(len(vals))
        np.add.at(mean_rank, inv, ranks)
        mean_rank /= counts
        ranks = mean_rank[inv]
        out[i] = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return out


def spatial_dispersion(
    s_est: np.ndarray,
    active_mask: np.ndarray,
    fwd: ForwardOperator,
) -> np.ndarray:
    """Power-weighted mean distance (mm) from estimated activity to the true source.

    Penalizes smeared reconstructions that a peak-only metric would let pass:
    sLORETA in particular is known to peak in the right place while spreading
    power broadly, and this is what separates those two behaviours.
    """
    power = parcel_power(s_est)
    out = np.empty(len(power))
    for i in range(len(power)):
        true_idx = np.flatnonzero(active_mask[i])
        if len(true_idx) == 0:
            out[i] = np.nan
            continue
        d = np.linalg.norm(
            fwd.centroids[:, None, :] - fwd.centroids[None, true_idx, :], axis=-1
        ).min(axis=1) * 1000.0
        w = power[i] / max(power[i].sum(), 1e-30)
        out[i] = float((w * d).sum())
    return out


def evaluate_localization(
    s_est: np.ndarray,
    active_mask: np.ndarray,
    fwd: ForwardOperator,
) -> dict:
    """All source-recovery metrics for a batch of estimates."""
    ple = peak_localization_error(s_est, active_mask, fwd)
    auc = detection_auc(s_est, active_mask)
    disp = spatial_dispersion(s_est, active_mask, fwd)
    return {
        "peak_error_mm_median": float(np.nanmedian(ple)),
        "peak_error_mm_mean": float(np.nanmean(ple)),
        "peak_error_mm_p90": float(np.nanpercentile(ple, 90)),
        "hit_rate_20mm": float(np.nanmean(ple <= 20.0)),
        "detection_auc_mean": float(np.nanmean(auc)),
        "spatial_dispersion_mm": float(np.nanmedian(disp)),
        "n": int(len(ple)),
    }


def chance_level(active_mask: np.ndarray, fwd: ForwardOperator, seed: int = 0) -> dict:
    """Metrics for a random source estimate.

    The number that makes every other number interpretable. With 448 parcels on
    a compact cortical sheet, a *random* peak is not 100mm from the truth --
    it is much closer than intuition suggests, so an inverse solver has to beat
    a surprisingly strong floor before it has shown anything.
    """
    rng = np.random.default_rng(seed)
    fake = rng.standard_normal((len(active_mask), fwd.n_parcels, 8))
    return evaluate_localization(fake, active_mask, fwd)
