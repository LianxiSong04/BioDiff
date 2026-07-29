"""Metric C: the lead-field coherence floor (resolution limit of the operator).

    uv run python scripts/04c_coherence_floor.py --config configs/phase1.yaml

Dispersion cannot be judged against 0. Even a perfect inverse cannot make a
reconstruction tighter than the operator's own point-spread: 64 electrodes see a
448-parcel cortex through a lead field whose 385-dimensional null space blurs any
point source into a patch. This script measures that blur directly, with no prior
and no diffusion involved, so the DPS dispersion number has an *operator* ceiling
to be read against rather than the unreachable 0.

Method. The resolution matrix `R = M @ L` (with `M` the best linear inverse's
kernel and `L` in matching units) has, in column `j`, exactly the estimate a
solver returns when the truth is a unit point source at parcel `j` -- the
point-spread function. Its power-weighted spread is the resolution limit; its
peak offset is the localization bias. Euclidean centroid distance (mm) is used
throughout, matching `spatial_dispersion`, so the floor is directly comparable to
the sLORETA dispersion measured on real windows.

Two-source separability is read off the normalized off-diagonal of `R`: how much
a point source at `j` leaks into the estimate at `i`. Binned by distance, this is
the crosstalk curve, and the distance at which it falls through 0.5 is the
separation two sources need before the operator can tell them apart at all.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.inverse.baselines import mne_kernel, sloreta_kernel  # noqa: E402
from biodiff.projection import _NAM_TO_UV  # noqa: E402

log = logging.getLogger("cfloor")


def _dist_mm(centroids: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean centroid distance in mm (matches spatial_dispersion)."""
    d = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
    return d * 1000.0


def _psf_stats(R: np.ndarray, D: np.ndarray) -> dict:
    """Per-source point-spread statistics from a resolution matrix `R`.

    Column j of R is the estimate for a unit point source at j. Power (R^2) is
    used, not amplitude: the dipole sign is arbitrary, exactly as in every other
    source-space metric here.
    """
    P = R**2  # (n_est, n_true); column j = PSF power for true source j
    total = P.sum(axis=0, keepdims=True)
    w = P / np.maximum(total, 1e-30)  # power-normalized PSF per column
    peak = np.argmax(P, axis=0)  # estimated peak for each true source
    n = R.shape[1]
    peak_err = D[peak, np.arange(n)]  # localization bias of the PSF
    # Power-weighted spread of each column's PSF (w and D are both (n_est, n_true)).
    disp = np.array([(w[:, j] * D[:, j]).sum() for j in range(n)])
    # spillover: PSF power landing further than 20 mm from the true source
    spill20 = np.array([w[:, j][D[:, j] > 20.0].sum() for j in range(n)])
    # parcels holding half the PSF power: a direct width read
    half = []
    for j in range(n):
        srt = np.sort(w[:, j])[::-1]
        half.append(int(np.searchsorted(np.cumsum(srt), 0.5)) + 1)
    return {
        "psf_peak_error_mm_median": float(np.median(peak_err)),
        "psf_dispersion_mm_median": float(np.median(disp)),
        "psf_dispersion_mm_p90": float(np.percentile(disp, 90)),
        "psf_spillover_20mm_median": float(np.median(spill20)),
        "psf_parcels_half_power_median": float(np.median(half)),
    }


def _crosstalk_curve(R: np.ndarray, D: np.ndarray, edges: np.ndarray) -> dict:
    """Normalized PSF leakage `|R_ij| / sqrt(R_ii R_jj)` binned by distance.

    A value near 1 means a source at j is reconstructed almost identically to a
    source at i -- they are unresolvable. The separation at which the median
    crosstalk drops below 0.5 is the operator's two-source resolution distance.
    """
    d = np.sqrt(np.maximum(np.diag(R), 1e-30))
    norm = np.abs(R) / np.outer(d, d)
    iu, ju = np.triu_indices_from(norm, k=1)
    dist = D[iu, ju]
    val = norm[iu, ju]
    centers, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (dist >= a) & (dist < b)
        if m.sum() >= 20:
            centers.append(float((a + b) / 2))
            med.append(float(np.median(val[m])))
    # Resolution distance: the crosstalk curve is non-monotonic near the origin
    # (immediately-adjacent parcels can share less PSF than ones a little further
    # out), so "first bin below 0.5" mis-reads the near field. Take the crossing
    # *after* the curve's peak -- the separation past which leakage has decayed
    # below half and stays there.
    peak_i = int(np.argmax(med)) if med else 0
    res_dist = next((c for c, v in list(zip(centers, med))[peak_i:] if v < 0.5), None)
    return {
        "bin_centers_mm": centers,
        "median_crosstalk": med,
        "resolution_distance_mm": res_dist,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1.yaml")
    ap.add_argument("--snr", type=float, default=3.0, help="assumed SNR for the linear kernels")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config) if args.config else Config()
    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    D = _dist_mm(fwd.centroids)
    L_uV = fwd.L * _NAM_TO_UV  # nA*m -> uV, so R is dimensionless (nA*m -> nA*m)

    report: dict = {"config": cfg.name, "snr": args.snr, "n_parcels": fwd.n_parcels, "inverses": {}}
    edges = np.arange(0, 120, 10.0)

    log.info("=" * 72)
    log.info("COHERENCE FLOOR  (operator resolution, no prior)")
    log.info("=" * 72)
    for name, kern in [("sloreta", sloreta_kernel), ("mne", mne_kernel)]:
        R = kern(fwd, snr=args.snr) @ L_uV  # (n_parcels, n_parcels)
        stats = _psf_stats(R, D)
        cross = _crosstalk_curve(R, D, edges)
        report["inverses"][name] = {**stats, "crosstalk": cross}
        log.info(
            "  %-8s PSF: peak-err %.1f mm | dispersion %.1f mm (p90 %.1f) | "
            "spill>20mm %.0f%% | half-power %.0f parcels | resolution ~%s mm",
            name, stats["psf_peak_error_mm_median"], stats["psf_dispersion_mm_median"],
            stats["psf_dispersion_mm_p90"], 100 * stats["psf_spillover_20mm_median"],
            stats["psf_parcels_half_power_median"],
            f"{cross['resolution_distance_mm']:.0f}" if cross["resolution_distance_mm"] else ">100",
        )
        log.info("    crosstalk vs mm: %s",
                 " ".join(f"{c:.0f}:{v:.2f}" for c, v in zip(cross["bin_centers_mm"], cross["median_crosstalk"])))

    floor = report["inverses"]["sloreta"]["psf_dispersion_mm_median"]
    report["reading"] = {
        "linear_psf_floor_mm": floor,
        "oracle_dispersion_mm": 44.3,  # measured in 04b: dispersion of the true source itself
        "sloreta_dispersion_mm": 51.8,
        "note": (
            "The ~35 mm PSF floor binds LINEAR inverses (s_est = R @ s_true is blurred by "
            "the operator); a generative inverse is not a fixed kernel and CAN cross below it "
            "-- that is the dispersion win to chase. But dispersion also rewards over-focality: "
            "a delta-at-one-parcel estimate scores ~0 mm, beating even the oracle (44 mm, the "
            "true source's own spread from its real background). So the honest dispersion target "
            "is the oracle's ~44 mm, not 0, and below it is over-sharpening, not accuracy."
        ),
    }
    log.info("-" * 72)
    log.info("READING: %s", report["reading"]["note"])

    out = Path(args.out) if args.out else cfg.run_dir / "coherence_floor.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
