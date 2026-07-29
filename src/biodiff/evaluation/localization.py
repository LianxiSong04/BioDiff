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


def localization_per_window(
    s_est: np.ndarray,
    active_mask: np.ndarray,
    fwd: ForwardOperator,
) -> dict[str, np.ndarray]:
    """The per-window arrays behind `evaluate_localization`.

    Exposed separately because the summary statistics hide the very thing the
    imaging plan flagged as the weak point: with only ~15 emitting windows, a
    bare median has no error bar, and two solvers can differ by a number that is
    inside the noise. `bootstrap_localization` resamples these arrays to attach a
    CI to every metric; keeping the raw per-window values also lets a caller pair
    windows across solvers (they see identical sources) rather than compare
    unpaired summaries.
    """
    return {
        "peak_error_mm": peak_localization_error(s_est, active_mask, fwd),
        "detection_auc": detection_auc(s_est, active_mask),
        "spatial_dispersion_mm": spatial_dispersion(s_est, active_mask, fwd),
    }


def _summarize_localization(per: dict[str, np.ndarray]) -> dict:
    """Collapse per-window arrays to the reported point statistics."""
    ple, auc, disp = per["peak_error_mm"], per["detection_auc"], per["spatial_dispersion_mm"]
    return {
        "peak_error_mm_median": float(np.nanmedian(ple)),
        "peak_error_mm_mean": float(np.nanmean(ple)),
        "peak_error_mm_p90": float(np.nanpercentile(ple, 90)),
        "hit_rate_20mm": float(np.nanmean(ple <= 20.0)),
        "detection_auc_mean": float(np.nanmean(auc)),
        "spatial_dispersion_mm": float(np.nanmedian(disp)),
        "n": int(len(ple)),
    }


def evaluate_localization(
    s_est: np.ndarray,
    active_mask: np.ndarray,
    fwd: ForwardOperator,
) -> dict:
    """All source-recovery metrics for a batch of estimates."""
    return _summarize_localization(localization_per_window(s_est, active_mask, fwd))


def bootstrap_localization(
    s_est: np.ndarray,
    active_mask: np.ndarray,
    fwd: ForwardOperator,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Point estimates plus percentile bootstrap CIs, resampling *windows*.

    The resampling unit is the window, because that is the unit of independence
    here -- each emitting source is drawn independently, but the parcels within a
    window are not. A CI from resampling parcels would be dishonestly tight.

    Each metric's point value is recomputed on every resample with the *same*
    reduction it uses in the summary (median for peak/dispersion, mean for AUC
    and hit-rate), so the interval is around the statistic actually reported, not
    a proxy. Returns, per metric, `{point, lo, hi}` at the central `1 - alpha`
    percentile interval.
    """
    per = localization_per_window(s_est, active_mask, fwd)
    ple, auc, disp = per["peak_error_mm"], per["detection_auc"], per["spatial_dispersion_mm"]
    n = len(ple)
    rng = np.random.default_rng(seed)

    reducers = {
        "peak_error_mm_median": (ple, np.nanmedian),
        "peak_error_mm_p90": (ple, lambda a: np.nanpercentile(a, 90)),
        "hit_rate_20mm": (ple, lambda a: np.nanmean(a <= 20.0)),
        "detection_auc_mean": (auc, np.nanmean),
        "spatial_dispersion_mm": (disp, np.nanmedian),
    }
    idx = rng.integers(0, n, size=(n_boot, n))
    out: dict = {"n": int(n), "n_boot": int(n_boot), "alpha": alpha}
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for name, (arr, reduce) in reducers.items():
        point = float(reduce(arr))
        with np.errstate(all="ignore"):
            boot = np.array([reduce(arr[i]) for i in idx])
        out[name] = {
            "point": point,
            "lo": float(np.nanpercentile(boot, lo_q)),
            "hi": float(np.nanpercentile(boot, hi_q)),
        }
    return out


def location_accuracy(
    s_gen: np.ndarray,
    target_mask: np.ndarray,
    geodesic_mm: np.ndarray,
    top_k: int = 5,
) -> dict:
    """Did a *conditioned* generation put its activity where it was told?

    This is what separates outcome B ("focal, but not at `c`") from outcome A
    ("focal, at `c`") in the location-conditioning diagnostic. Focality alone
    cannot: a model that generates a crisp patch in the wrong place scores
    identically to one that generates it in the right place, and those two
    results mean opposite things -- the first says the conditioning signal is
    being ignored (fixable in the encoding), the second says the whole
    selection story holds.

    Distances are geodesic along the cortical graph, matching how the condition
    was built. `target_mask` is the set of parcels the sample was conditioned
    on, so a "hit" means the peak landed inside the intended patch, not merely
    on its centroid -- the patch is the generator, and any parcel of it is a
    correct answer.

    Cross-hemisphere misses need care. The hemispheres are disconnected
    components of the cortical graph, so their geodesic distance is `inf`, and
    an `inf` propagates into the percentiles as `nan` (percentile interpolates,
    and `inf - inf` is undefined) -- silently destroying the summary rather than
    reporting a bad result. They are clipped to the graph's finite diameter
    instead: a peak in the wrong hemisphere is scored as the worst possible
    on-sheet miss, which is the honest reading, and never dropped, which would
    flatter the metric by discarding its largest errors. The rate is reported
    separately so the clipping stays visible.
    """
    power = parcel_power(s_gen)
    peak = np.argmax(power, axis=-1)
    n = len(peak)
    finite = geodesic_mm[np.isfinite(geodesic_mm)]
    diameter = float(finite.max()) if finite.size else 0.0
    unreachable = np.zeros(n, dtype=bool)
    hit1 = np.zeros(n, dtype=bool)
    hit_k = np.zeros(n, dtype=bool)
    dist = np.full(n, np.nan)
    prec_k = np.full(n, np.nan)

    for i in range(n):
        tgt = np.flatnonzero(target_mask[i])
        if len(tgt) == 0:
            continue
        d_to_target = geodesic_mm[:, tgt].min(axis=1)  # (P,) per-parcel distance
        hit1[i] = bool(target_mask[i][peak[i]])
        unreachable[i] = not np.isfinite(d_to_target[peak[i]])
        dist[i] = min(d_to_target[peak[i]], diameter)
        # hit@k: the peak is among the k parcels closest to the target set
        # (the set itself counts). A rank-based tolerance rather than a fixed
        # radius, so it does not silently change meaning with patch size.
        near = np.argsort(d_to_target, kind="stable")[: len(tgt) + top_k]
        hit_k[i] = peak[i] in near
        top = np.argsort(power[i], kind="stable")[::-1][:top_k]
        prec_k[i] = float(target_mask[i][top].mean())

    return {
        "hit_at_1": float(hit1.mean()),
        f"hit_at_{top_k}": float(hit_k.mean()),
        "peak_geodesic_mm_median": float(np.nanmedian(dist)),
        "peak_geodesic_mm_p90": float(np.nanpercentile(dist, 90)),
        f"top{top_k}_precision": float(np.nanmean(prec_k)),
        # Peaks that landed in the other hemisphere, i.e. clipped above.
        "unreachable_rate": float(unreachable.mean()),
        "geodesic_diameter_mm": diameter,
        "n": int(n),
    }


def location_accuracy_chance(
    target_mask: np.ndarray,
    geodesic_mm: np.ndarray,
    top_k: int = 5,
    seed: int = 0,
) -> dict:
    """`location_accuracy` for a random source estimate.

    Indispensable here: with 448 parcels and a ~7-parcel patch, chance hit@1 is
    about 1.5%, but chance *distance* is nowhere near the cortex's diameter --
    a random parcel is typically a few centimetres from any given patch, so the
    distance metric has a much stronger floor than intuition suggests.
    """
    rng = np.random.default_rng(seed)
    fake = rng.standard_normal((len(target_mask), geodesic_mm.shape[0], 8))
    return location_accuracy(fake, target_mask, geodesic_mm, top_k)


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
