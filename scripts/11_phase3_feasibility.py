"""Phase 3 Stage 0: the identifiability feasibility calculation (do this first).

    uv run python scripts/11_phase3_feasibility.py

Phase 3 wants to refine the source prior on *real scalp EEG*. The obstruction is
information-theoretic, not algorithmic: with a single rank-deficient lead field,
the null-space component of the source is never observed by any sample, so no
estimator can learn it (Tachella, Chen & Davies, JMLR 2023). Their escape hatch
is **operator diversity** -- G distinct lead fields, with identifiability
generically restored when `m > k + n/G` (m measurements per operator, n=448
ambient source dimension, k the intrinsic dimension of the signal model).

That budget is only as good as its two unknowns, and both are measurable here
without a single byte of real EEG:

  1. **k -- the intrinsic dimension of cortical source activity.** Estimated from
     the simulator's own sources by participation ratio and PCA variance
     thresholds. A *linear* proxy (the true manifold dimension can be lower), so
     it is an upper bound on the k that matters -- which is the conservative
     direction for a feasibility check.
  2. **The EFFECTIVE operator diversity.** This is the number the report warns
     about: EEG lead fields share strong common structure (smooth volume
     conduction, depth/radial bias), so G distinct montages do NOT buy G
     independent row spaces. Measured directly as (a) the dimension of the
     *common* null space -- directions no operator in the ensemble observes, which
     stay unidentifiable no matter how much data is collected -- and (b) the
     eigenspectrum of the ENSURE weighting `W = E[P_g]`, whose small eigenvalues
     are the directions barely penalized by any training objective.

The budget is then evaluated per montage class, which is the decision-relevant
cut: a 19-channel clinical montage (TUEG) has m~18, so if k > 18 that data is
individually *useless* for identifiability at any G, and the high-density
research corpora become mandatory rather than merely nicer.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import load_config  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402

log = logging.getLogger("p3s0")

# The classic 19-electrode clinical 10-20 set -- what most of TUEG actually is.
CLINICAL_19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
               "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

# (label, montage, explicit channel list or None for the montage's own set)
MONTAGE_SPECS = [
    ("clinical19", "standard_1020", CLINICAL_19),
    ("standard_1020_64", "standard_1020", None),
    ("biosemi64", "biosemi64", "auto"),
    ("biosemi128", "biosemi128", "auto"),
    ("GSN-HydroCel-128", "GSN-HydroCel-128", "auto"),
    ("standard_1005", "standard_1005", "auto"),
]


def _mchans(montage: str) -> list[str]:
    import mne
    mo = mne.channels.make_standard_montage(montage)
    fids = {"lpa", "rpa", "nasion", "nz", "fidnz", "fidt9", "fidt10"}
    return [ch for ch in mo.ch_names if ch.lower() not in fids]


def row_space_projector(L: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, int]:
    """`P = V_r^T V_r`, the orthogonal projector onto L's row space, and its rank.

    The source decomposes as `s = P s + (I - P) s`; measurements constrain only
    the first term. `I - P` is the null-space component -- invisible at the scalp
    under this operator, and the whole subject of the feasibility question.
    """
    _, S, Vh = np.linalg.svd(L, full_matrices=False)
    rank = int((S > S[0] * tol).sum())
    Vr = Vh[:rank]
    return Vr.T @ Vr, rank


def intrinsic_dimension(s: np.ndarray) -> dict:
    """Linear intrinsic-dimension estimates of the source distribution.

    Each time sample is a point in R^448; the participation ratio
    `(sum lambda)^2 / sum lambda^2` is the standard "effective number of
    dimensions" of the covariance spectrum, and is insensitive to the long tail
    of tiny eigenvalues that variance thresholds are sensitive to. Both are
    reported because they answer slightly different questions and the budget is
    sensitive to k.
    """
    x = s.transpose(0, 2, 1).reshape(-1, s.shape[1]).astype(np.float64)  # (n_win*n_t, P)
    x -= x.mean(0, keepdims=True)
    # Covariance eigenvalues via SVD of the centered data (P=448 is small).
    cov = (x.T @ x) / max(len(x) - 1, 1)
    lam = np.linalg.eigvalsh(cov)[::-1].clip(min=0.0)
    total = lam.sum()
    frac = np.cumsum(lam) / max(total, 1e-30)
    return {
        "participation_ratio": float(total**2 / max((lam**2).sum(), 1e-30)),
        "n_components_90pct": int(np.searchsorted(frac, 0.90) + 1),
        "n_components_95pct": int(np.searchsorted(frac, 0.95) + 1),
        "n_components_99pct": int(np.searchsorted(frac, 0.99) + 1),
        "n_samples": int(len(x)),
        "eigenvalues_top50": lam[:50].tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--n-windows", type=int, default=256, help="windows for the intrinsic-dimension estimate")
    ap.add_argument("--variants", type=str, nargs="+", default=["default", "mismatch"],
                    help="head-model variants; 'mismatch' stands in for inter-subject anatomy")
    ap.add_argument("--cover-tol", type=float, default=1e-3,
                    help="W eigenvalue below this counts as an unobserved direction")
    ap.add_argument("--out", type=str, default="runs/phase3/stage0_feasibility.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    n = None

    # === 1. intrinsic dimension k ========================================
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s = f["s"][: args.n_windows]
    k_est = intrinsic_dimension(s)
    n = s.shape[1]
    k_pr = k_est["participation_ratio"]
    log.info("INTRINSIC DIMENSION (n=%d parcels, %d samples): participation ratio %.1f | "
             "90%% %d comps | 95%% %d | 99%% %d",
             n, k_est["n_samples"], k_pr, k_est["n_components_90pct"],
             k_est["n_components_95pct"], k_est["n_components_99pct"])

    # === 2. the operator ensemble ========================================
    operators, meta = [], []
    for label, montage, chans in MONTAGE_SPECS:
        channels = _mchans(montage) if chans == "auto" else chans
        for variant in args.variants:
            fwd = load_or_build(dataclasses.replace(cfg.forward, montage=montage,
                                                    channels=channels, variant=variant),
                                cfg.paths.cache_dir)
            P, rank = row_space_projector(fwd.L)
            operators.append(P)
            meta.append({"label": label, "variant": variant,
                         "n_channels": int(fwd.n_channels), "rank": rank})
            log.info("operator %-18s %-8s | %3d ch | rank %3d | null-space %3d",
                     label, variant, fwd.n_channels, rank, n - rank)
        if label == "standard_1020_64":
            ch_pos_ref, centroids_ref = fwd.ch_pos, fwd.centroids

    G = len(operators)
    W = np.mean(operators, axis=0)
    w_eig = np.linalg.eigvalsh(W)[::-1].clip(min=0.0)
    common_null = int((w_eig < args.cover_tol).sum())
    stacked_rank = n - common_null

    log.info("=" * 78)
    log.info("ENSEMBLE of G=%d operators: union row-space rank %d / %d | "
             "COMMON NULL SPACE %d dims (unidentifiable at any sample size)",
             G, stacked_rank, n, common_null)
    log.info("W = E[P_g] eigenvalues: max %.3f | median %.3f | min %.2e | "
             "%d dims below 0.01 (barely constrained)",
             w_eig[0], float(np.median(w_eig)), w_eig[-1], int((w_eig < 0.01).sum()))

    # coverage as operators accumulate: does adding montages actually help?
    curve = []
    for g in range(1, G + 1):
        Wg = np.mean(operators[:g], axis=0)
        eg = np.linalg.eigvalsh(Wg)[::-1].clip(min=0.0)
        curve.append({"G": g, "union_rank": int((eg >= args.cover_tol).sum()),
                      "min_eig": float(eg[-1]), "median_eig": float(np.median(eg))})

    # === 3. the sensing-theorem budget ===================================
    # m > k + n/G  =>  required G = ceil(n / (m - k)), infeasible if m <= k.
    budget = {}
    for row in {m["label"]: m for m in meta}.values():
        m_g, label = row["rank"], row["label"]
        for k_name, k_val in (("participation_ratio", k_pr),
                              ("pca_95pct", float(k_est["n_components_95pct"]))):
            feasible = m_g > k_val
            req_G = int(np.ceil(n / (m_g - k_val))) if feasible else None
            budget.setdefault(label, {})[k_name] = {
                "m": m_g, "k": k_val, "feasible_at_any_G": bool(feasible),
                "required_G": req_G,
            }
        b = budget[label]
        log.info("BUDGET %-18s m=%3d | k_PR=%.0f -> %s | k_95=%d -> %s", label, m_g, k_pr,
                 f"G>={b['participation_ratio']['required_G']}" if b["participation_ratio"]["feasible_at_any_G"]
                 else "INFEASIBLE (m<=k)",
                 k_est["n_components_95pct"],
                 f"G>={b['pca_95pct']['required_G']}" if b["pca_95pct"]["feasible_at_any_G"]
                 else "INFEASIBLE (m<=k)")

    # === 3b. how much does the dark subspace actually COST? ==============
    # The budget verdict is sensitive to k, and k measured on this simulator is
    # inflated by construction (every background parcel is an independent
    # oscillator, so the source covariance is nearly spatially white). This
    # measurement is not: it asks what fraction of actual source *variance* lives
    # in directions no operator observes. That is the quantity a scoped-down
    # Phase 3 would have to give up, and it decides whether scoping down is still
    # worth doing.
    Wsub = np.linalg.eigh(W)
    dark_basis = Wsub[1][:, Wsub[0] < args.cover_tol]          # (P, n_dark)
    x = s.transpose(0, 2, 1).reshape(-1, n).astype(np.float64)
    x -= x.mean(0, keepdims=True)
    total_var = float((x**2).sum())
    dark_var = float(((x @ dark_basis) ** 2).sum()) / max(total_var, 1e-30)
    # the status quo for comparison: null space of ONE 64-channel operator
    single_null_frac = None
    for row, P_g in zip(meta, operators):
        if row["label"] == "standard_1020_64" and row["variant"] == "default":
            resid = x - x @ P_g
            single_null_frac = float((resid**2).sum()) / max(total_var, 1e-30)
            break
    log.info("VARIANCE IN THE DARK: ensemble common null space holds %.1f%% of source variance "
             "(single 64ch operator's null space holds %.1f%%)",
             dark_var * 100, (single_null_frac or float("nan")) * 100)

    # === 4. which directions stay dark, and are they the deep ones? ======
    coverage = np.diag(W)  # per-parcel observability, averaged over the ensemble
    depth_mm = np.array([np.linalg.norm(centroids_ref[i] - ch_pos_ref, axis=1).min()
                         for i in range(n)]) * 1000.0
    rho = float(np.corrcoef(coverage, depth_mm)[0, 1])
    worst = np.argsort(coverage)[:10]
    log.info("per-parcel coverage vs depth (distance to nearest electrode): r = %+.2f "
             "(negative => deep parcels are the poorly observed ones)", rho)
    log.info("least-observed parcels: %s",
             [(cfg_name(fwd.parcel_names[i]), round(float(coverage[i]), 3),
               round(float(depth_mm[i]), 0)) for i in worst[:5]])

    report = {
        "n_parcels": n,
        "intrinsic_dimension": k_est,
        "operators": meta,
        "ensemble": {
            "G": G, "union_row_space_rank": stacked_rank, "common_nullspace_dim": common_null,
            "cover_tol": args.cover_tol,
            "W_eig_max": float(w_eig[0]), "W_eig_min": float(w_eig[-1]),
            "W_eig_median": float(np.median(w_eig)),
            "dims_below_0.01": int((w_eig < 0.01).sum()),
            "coverage_curve": curve,
            # 3b: the dark-variance figure the commit message quotes (84.4% -> 14.5%)
            "dark_variance_fraction": dark_var,
            "single_64ch_null_variance_fraction": single_null_frac,
            # 4: where the dark lives
            "coverage_depth_corr": rho,
            "least_observed_parcels": [
                [cfg_name(fwd.parcel_names[i]), float(coverage[i]), float(depth_mm[i])]
                for i in worst
            ],
        },
        "budget": budget,
        "coverage_depth_corr": rho,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _plot(k_est, w_eig, curve, coverage, depth_mm, out.with_suffix(".png"))
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s and %s", out, out.with_suffix(".png"))


def cfg_name(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def _plot(k_est, w_eig, curve, coverage, depth_mm, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    lam = np.array(k_est["eigenvalues_top50"])
    axes[0].semilogy(np.arange(1, len(lam) + 1), lam / lam[0], "o-", ms=3)
    axes[0].axvline(k_est["participation_ratio"], color="C3", ls="--",
                    label=f"PR = {k_est['participation_ratio']:.0f}")
    axes[0].axvline(k_est["n_components_95pct"], color="C0", ls=":",
                    label=f"95% var = {k_est['n_components_95pct']}")
    axes[0].set_xlabel("component")
    axes[0].set_ylabel("relative eigenvalue")
    axes[0].set_title("Source intrinsic dimension")
    axes[0].legend(fontsize=8)

    axes[1].semilogy(np.arange(1, len(w_eig) + 1), np.clip(w_eig, 1e-18, None))
    axes[1].axhline(1e-3, color="C3", ls="--", label="coverage tol 1e-3")
    axes[1].set_xlabel("direction (sorted)")
    axes[1].set_ylabel("eigenvalue of W = E[P_g]")
    axes[1].set_title("Ensemble observability spectrum")
    axes[1].legend(fontsize=8)

    gs = [c["G"] for c in curve]
    axes[2].plot(gs, [c["union_rank"] for c in curve], "o-")
    axes[2].axhline(len(w_eig), color="k", ls=":", label="full 448")
    axes[2].set_xlabel("G (operators in ensemble)")
    axes[2].set_ylabel("observed dimensions")
    axes[2].set_title("Does adding operators buy coverage?")
    axes[2].legend(fontsize=8)

    axes[3].scatter(depth_mm, coverage, s=8, alpha=0.5)
    axes[3].set_xlabel("distance to nearest electrode (mm)")
    axes[3].set_ylabel("per-parcel coverage, diag(W)")
    axes[3].set_title("Deep parcels are the dark ones")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
