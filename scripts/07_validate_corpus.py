"""G2: validate the generated corpus before it is used for pretraining.

    uv run python scripts/07_validate_corpus.py --corpus data/corpus/g1.h5

G1 wrote 2000 windows x 5 montages with settings that G0 validated on 100. G2 is
the at-scale check that the corpus is actually fit to pretrain on, across the
three things a labeled paired corpus has to get right:

  1. **Source fidelity (distribution).** The whole corpus's focality distribution
     must overlap real, with peak and background on real -- the G0 result, now
     over 2000 windows instead of 100. A median match is not enough; a corpus
     that hits the median but misses the tails bakes a covariate shift into
     pretraining.
  2. **Label fidelity + diversity.** The conditioning patch is the ground-truth
     label, so the generated peak must actually land in it (else the label lies).
     And the corpus must not be mode-collapsed: peaks have to cover the cortex,
     not pile onto a few easy parcels, or an FM pretrained on it learns a
     degenerate spatial prior.
  3. **Per-montage scalp realism.** Each cap's scalp is `L_m @ s + eta`; compared
     against real sources pushed through the *same* `L_m` and noise, the noisy
     spectrum, band powers, and inter-channel topography must match. This is what
     certifies that swapping montages produced physically valid EEG, not just
     valid sources.

Everything is measured against real ignited windows (the simulator's held-out
test split), the same reference G0 used. Writes a JSON verdict + a summary plot.
"""

from __future__ import annotations

import argparse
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
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import (  # noqa: E402
    _features,
    band_powers,
    focality_per_window,
    log_spectral_distance,
    mmd_null_level,
    mmd_rbf,
    topography_distance,
)
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.projection import add_measurement_noise, project_to_scalp  # noqa: E402

log = logging.getLogger("g2")


def overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int = 40) -> float:
    lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    if hi <= lo:
        return 1.0
    edges = np.linspace(lo, hi, bins + 1)
    da, _ = np.histogram(a, bins=edges, density=True)
    db, _ = np.histogram(b, bins=edges, density=True)
    return float(np.minimum(da, db).sum() * (edges[1] - edges[0]))


def _summ(x: np.ndarray) -> dict:
    return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90)), "mean": float(np.mean(x))}


def _mchans(name: str, ref_montage: str) -> list[str] | None:
    if name == ref_montage:
        return None
    import mne
    mo = mne.channels.make_standard_montage(name)
    fids = {"lpa", "rpa", "nasion", "nz", "fidnz", "fidt9", "fidt10"}
    return [ch for ch in mo.ch_names if ch.lower() not in fids]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=str, default="data/corpus/g1.h5")
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--mmd-n", type=int, default=400, help="windows per side for the MMD (cost control)")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    fs = cfg.simulate.fs
    import dataclasses

    ref_fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)

    # --- real reference: ignited test windows ----------------------------
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_all = f["s"][:]
        designed = f["active_mask"][:].astype(bool)
    keep = effective_active_mask(s_all, designed).any(axis=1)
    s_real = s_all[keep]
    real = focality_per_window(s_real)
    real_peak = float(np.median(real["peak_power_nAm2"]))
    real_bg = float(np.median(real["median_power_nAm2"]))
    log.info("real reference: %d ignited windows", len(s_real))

    # --- load corpus sources + labels ------------------------------------
    with h5py.File(args.corpus, "r") as h5:
        s = h5["s"][:]
        target_mask = h5["target_mask"][:].astype(bool)
        montage_names = [m.decode() if isinstance(m, bytes) else str(m) for m in h5.attrs["montages"]]
        alpha = float(h5.attrs["alpha"])
        guidance = float(h5.attrs["guidance"])
        corpus_x = {m: h5["montages"][m]["x"][:] for m in montage_names}
    n = len(s)
    log.info("corpus: %d windows, montages %s, w=%.1f alpha=%.4f", n, montage_names, guidance, alpha)

    report: dict = {"corpus": args.corpus, "n": n, "guidance": guidance, "alpha": alpha,
                    "real_n_ignited": int(len(s_real))}

    # === 1. source fidelity ==============================================
    g = focality_per_window(s)
    src = {
        "focality_overlap": overlap_coefficient(g["max_over_median_power"], real["max_over_median_power"]),
        "parcels50_overlap": overlap_coefficient(g["parcels_holding_half_power"], real["parcels_holding_half_power"]),
        "peak_frac_of_real": float(np.median(g["peak_power_nAm2"])) / real_peak,
        "background_frac_of_real": float(np.median(g["median_power_nAm2"])) / real_bg,
        "max_over_median_power": {"corpus": _summ(g["max_over_median_power"]), "real": _summ(real["max_over_median_power"])},
        "parcels_holding_half_power": {"corpus": _summ(g["parcels_holding_half_power"]), "real": _summ(real["parcels_holding_half_power"])},
    }
    report["source_fidelity"] = src
    log.info("SOURCE: focality overlap %.2f | peak %.2fx | background %.2fx | parcels@50%% overlap %.2f",
             src["focality_overlap"], src["peak_frac_of_real"], src["background_frac_of_real"], src["parcels50_overlap"])

    # === 2. label fidelity + diversity ===================================
    power = (s.astype(np.float64) ** 2).mean(-1)  # (n, P)
    peak_parcel = power.argmax(1)
    peak_in_patch = float(np.mean([target_mask[i, peak_parcel[i]] for i in range(n)]))
    # diversity: how much of the cortex do peaks cover, and how evenly
    P = s.shape[1]
    counts = np.bincount(peak_parcel, minlength=P).astype(np.float64)
    p = counts / counts.sum()
    nz = p[p > 0]
    peak_entropy_frac = float(-(nz * np.log(nz)).sum() / np.log(P))  # 1 = uniform over all parcels
    real_patch = designed[keep]
    lab = {
        "peak_in_conditioned_patch": peak_in_patch,
        "distinct_peak_parcels": int((counts > 0).sum()),
        "n_parcels": int(P),
        "peak_coverage_frac": float((counts > 0).mean()),
        "peak_entropy_frac": peak_entropy_frac,
        "patch_size": {"corpus": _summ(target_mask.sum(1).astype(float)), "real": _summ(real_patch.sum(1).astype(float))},
    }
    report["label_fidelity"] = lab
    log.info("LABEL: peak-in-patch %.1f%% | peaks cover %d/%d parcels (%.0f%%, entropy %.2f) | patch size med %.0f (real %.0f)",
             peak_in_patch * 100, lab["distinct_peak_parcels"], P, lab["peak_coverage_frac"] * 100,
             peak_entropy_frac, lab["patch_size"]["corpus"]["median"], lab["patch_size"]["real"]["median"])

    # === 3. per-montage scalp realism ====================================
    rng = np.random.default_rng(cfg.seed + 777)
    montage_report = {}
    for name in montage_names:
        fwd = load_or_build(dataclasses.replace(cfg.forward, montage=name,
                                                channels=_mchans(name, cfg.forward.montage)), cfg.paths.cache_dir)
        real_scalp_noisy, _ = add_measurement_noise(fwd, project_to_scalp(fwd, s_real), cfg.noise, rng)
        x = corpus_x[name]
        lsd = log_spectral_distance(x, real_scalp_noisy, fs)
        topo = topography_distance(x, real_scalp_noisy)
        bg_c, bg_r = band_powers(x, fs), band_powers(real_scalp_noisy, fs)
        m = min(args.mmd_n, len(x), len(real_scalp_noisy))
        fx, fr = _features(x[:m], fs), _features(real_scalp_noisy[:m], fs)
        mmd = mmd_rbf(fx, fr)
        mmd_null = mmd_null_level(real_scalp_noisy[: 2 * m], fs)
        montage_report[name] = {
            "n_channels": int(fwd.n_channels),
            "scalp_lsd_noisy": lsd,
            "topography_offdiag_corr": topo["cov_offdiag_corr"],
            "topography_frobenius_rel": topo["cov_frobenius_rel"],
            "mmd": mmd, "mmd_null": mmd_null, "mmd_over_null": float(mmd / max(mmd_null, 1e-12)),
            "band_power_max_abs_delta": float(max(abs(bg_c[k] - bg_r[k]) for k in bg_c)),
        }
        log.info("MONTAGE %-18s %3dch | LSD %.3f | topo corr %.3f | MMD %.2e (null %.2e, %.1fx) | band dmax %.3f",
                 name, fwd.n_channels, lsd, topo["cov_offdiag_corr"], mmd, mmd_null,
                 montage_report[name]["mmd_over_null"], montage_report[name]["band_power_max_abs_delta"])
    report["montage_scalp_realism"] = montage_report

    # === verdict =========================================================
    worst_topo = min(v["topography_offdiag_corr"] for v in montage_report.values())
    worst_lsd = max(v["scalp_lsd_noisy"] for v in montage_report.values())
    verdict = {
        "source_focality_overlap_ok": src["focality_overlap"] >= 0.6,
        "background_on_real": abs(src["background_frac_of_real"] - 1.0) <= 0.15,
        "peak_not_oversharp": src["peak_frac_of_real"] <= 1.10,
        "label_faithful": peak_in_patch >= 0.95,
        "diverse": lab["peak_coverage_frac"] >= 0.5,
        "scalp_realistic_all_montages": worst_topo >= 0.9 and worst_lsd <= 0.15,
    }
    verdict["all_pass"] = all(verdict.values())
    report["verdict"] = verdict
    log.info("=" * 78)
    for k, v in verdict.items():
        log.info("  %-32s %s", k, "PASS" if v else "FAIL")
    log.info("G2 VERDICT: %s", "CORPUS VALIDATED -> proceed to G3" if verdict["all_pass"] else "issues found, inspect")

    out_json = Path(args.out) if args.out else Path(args.corpus).with_name("g2_validation.json")
    _plot(g, real, montage_report, target_mask, real_patch, peak_parcel, P, out_json.with_suffix(".png"))
    log.info("wrote %s", out_json.with_suffix(".png"))
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out_json)


def _plot(g, real, montage_report, target_mask, real_patch, peak_parcel, P, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    rr = real["max_over_median_power"]
    bins = np.linspace(0, float(np.percentile(rr, 99)) * 1.2, 40)
    axes[0, 0].hist(rr, bins=bins, density=True, alpha=0.4, color="k", label="real")
    axes[0, 0].hist(g["max_over_median_power"], bins=bins, density=True, histtype="step", lw=2, color="C0", label="corpus")
    axes[0, 0].set_title("Source focality: corpus vs real"); axes[0, 0].set_xlabel("max/median power"); axes[0, 0].legend()

    names = list(montage_report)
    lsd = [montage_report[k]["scalp_lsd_noisy"] for k in names]
    topo = [montage_report[k]["topography_offdiag_corr"] for k in names]
    xpos = np.arange(len(names))
    ax = axes[0, 1]
    ax.bar(xpos - 0.2, lsd, 0.4, label="scalp LSD (noisy)", color="C1")
    ax.axhline(0.15, color="C1", ls=":", lw=1)
    ax2 = ax.twinx()
    ax2.bar(xpos + 0.2, topo, 0.4, label="topo off-diag corr", color="C0")
    ax2.axhline(0.9, color="C0", ls=":", lw=1); ax2.set_ylim(0, 1)
    ax.set_xticks(xpos); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_title("Per-montage scalp realism"); ax.set_ylabel("LSD"); ax2.set_ylabel("topo corr")
    ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)

    axes[1, 0].hist(target_mask.sum(1), bins=np.arange(0, 20), density=True, alpha=0.5, color="C0", label="corpus")
    axes[1, 0].hist(real_patch.sum(1), bins=np.arange(0, 20), density=True, histtype="step", lw=2, color="k", label="real")
    axes[1, 0].set_title("Patch size (conditioning label)"); axes[1, 0].set_xlabel("parcels"); axes[1, 0].legend()

    counts = np.bincount(peak_parcel, minlength=P)
    axes[1, 1].bar(np.arange(P), np.sort(counts)[::-1], color="C0")
    axes[1, 1].set_title(f"Peak-parcel coverage: {int((counts>0).sum())}/{P} parcels used")
    axes[1, 1].set_xlabel("parcel (sorted by peak count)"); axes[1, 1].set_ylabel("# windows peaking here")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
