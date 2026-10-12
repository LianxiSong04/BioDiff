"""Phase 4 calibration: how much asynchronous 1/f background does the simulator need?

    uv run python scripts/25_calibrate_broadband.py --smoke
    uv run python scripts/25_calibrate_broadband.py

The base prior is too lowpass because Jansen-Rit is a lowpass system: the clean
projected scalp has a log-log slope near -4.8 where real EEG sits at -1 to -2
(HBN aperiodic exponent 2-45 Hz ~1.76, LEMON ~1.62; the base prior's generated
scalp fits ~2.4). `simulate.background_1f_fraction` adds asynchronous 1/f
activity at the SOURCE level so the prior can learn it (DPS can only inject what
the denoiser can produce). This script picks the fraction.

Arms: fractions {0.0, 0.3, 0.5, 0.7} at exponent 1.0, plus exponent 1.5 at the
best fraction of that sweep. Every arm is simulated with the SAME seed in a
SINGLE batch, so the Jansen-Rit part of every window is identical across arms
and only the injected component differs (with several batches the rng draws of
the injection would shift the later windows' specs).

Reads, per arm:
  * scalp aperiodic exponent 2-45 Hz on the mean Welch PSD of the clean HBN
    projection (GSN-HydroCel-128, avg-ref, NO measurement noise), FOOOF-lite
    (local copy of `21_gen_benchmarks.fit_aperiodic_peaks`), plus the raw
    2-45 Hz slope without peak exclusion and the same fit on real HBN windows
    for a same-method reference;
  * source focality: max/median parcel power and parcels holding half the
    power (`evaluation.realism.focality`);
  * peak-in-patch rate: the fraction of windows whose peak parcel lies inside
    the effective-active mask (`evaluation.localization.effective_active_mask`,
    over windows where some patch ignited) and inside the designed mask.

Choice: the fraction whose exponent is nearest the real 1.6-1.8 band while
max/median focality stays within ~20% of the fraction-0 value. Note that this
guard is mechanical: the floor lifts the median background power to
r_bg^2 / (1 - f) while the peak barely moves, so max/median falls as (1 - f)
by construction and the guard admits only f <~ 0.2 whatever the data. The
script applies the literal rule, and if it rejects every nonzero fraction it
falls back to the peak-in-patch rate (the actual "patch still dominates"
guard) and says so in the JSON and the verdict.

Alpha grid (Phase 4b). The B3 controls (scripts/23) found every simulator arm
carrying a scalp alpha peak ~+2 log10 above the aperiodic line (`alpha_pw`)
where real HBN sits near +0.37, and `scripts/27_alpha_diagnostic.py` traced
it to the background parcels' own spectrum rather than to how they add. The
sweep therefore also takes `--gains` (`simulate.background_gain`) and
`--jitters-ms` (`simulate.background_phase_jitter_ms`) and runs the full grid
fractions x gains x jitters at `--exponent`; every arm reports `alpha_pw`, its
centre frequency and `alpha_pw_err = |alpha_pw - real alpha_pw|` (real from
the same fit on the HBN windows). A second, independent selection
(`alpha_selection`) takes, among arms with scalp exponent in [1.5, 2.0] and
peak-in-effective-patch >= 0.9, the smallest `alpha_pw_err`, ties broken by
higher focality. The original selection keeps running on the baseline cell
(gain 1, jitter 0) exactly as before, with its fraction-0 reference arm added
to that cell if the grid does not contain it. Both are printed; the final
choice is the caller's (this script does not touch the Phase 4 config).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import focality, focality_per_window  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.inverse.refine import free_cuda  # noqa: E402
from biodiff.projection import project_to_scalp  # noqa: E402
from biodiff.simulate.dataset import build_network, simulate_dataset  # noqa: E402

log = logging.getLogger("calib1f")

HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
PEAK_BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (15.0, 30.0)}
REAL_BAND = (1.6, 1.8)  # HBN 1.76 / LEMON 1.62, fitted 2-45 Hz with the function below
REAL_ALPHA_PW_FALLBACK = 0.37  # real HBN scalp alpha_pw (scripts/23), used only without an HBN file
ALPHA_EXP_BAND = (1.5, 2.0)  # alpha_selection admits scalp exponents in this band ...
ALPHA_MIN_PEAK_IN_EFF = 0.9  # ... with at least this peak-in-effective-patch rate


# --- spectrum fit (local copies; do not import the benchmark script) ------------
def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None):
    """Mean PSD over windows and channels. x: (n_win, n_ch, n_t)."""
    nperseg = nperseg or int(fs)
    f, P = signal.welch(x.reshape(-1, x.shape[-1]), fs=fs, nperseg=nperseg)
    return f, P.reshape(*x.shape[:-1], -1).mean(axis=(0, 1))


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


# --- operator ---------------------------------------------------------------------
def build_operator(cfg):
    """HBN GSN-HydroCel-128 lead field, average-referenced (as in 22_downstream_real)."""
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


# --- one arm ----------------------------------------------------------------------
def arm_key(frac: float, exponent: float, gain: float = 1.0, jitter_ms: float = 0.0) -> str:
    return f"f{frac:.2f}_e{exponent:.2f}_g{gain:.2f}_j{jitter_ms:03.0f}"


def _retry_oom(fn, what, wait=60):
    """The GPU may be shared: on CUDA OOM free the cache, wait, retry exactly once."""
    import torch

    try:
        return fn()
    except torch.cuda.OutOfMemoryError:
        log.warning("CUDA OOM during %s -- freeing and retrying once in %d s", what, wait)
    # retry OUTSIDE the except block: the in-flight traceback would pin the failed call's tensors
    free_cuda()
    time.sleep(wait)
    return fn()


def run_arm(cfg, fwd_sim, fwd_hbn, net, frac, exponent, n_windows, sim_batch, seed, scratch,
            gain=1.0, jitter_ms=0.0):
    """Simulate one small corpus at (frac, exponent, gain, jitter), project, and score it."""
    cfg_arm = copy.deepcopy(cfg)
    cfg_arm.simulate.background_1f_fraction = frac
    cfg_arm.simulate.background_1f_exponent = exponent
    cfg_arm.simulate.background_gain = gain
    cfg_arm.simulate.background_phase_jitter_ms = jitter_ms
    cfg_arm.simulate.sim_batch = sim_batch
    path = scratch / f"calib-{arm_key(frac, exponent, gain, jitter_ms)}.h5"
    t0 = time.time()
    _retry_oom(lambda: simulate_dataset(cfg_arm, fwd_sim, path, n_windows, seed=seed, net=net),
               f"simulating {arm_key(frac, exponent, gain, jitter_ms)}")
    with h5py.File(path, "r") as h:
        s = h["s"][:].astype(np.float32)
        amask = h["active_mask"][:].astype(bool)
        assert float(h.attrs["background_1f_fraction"]) == frac
        assert float(h.attrs["background_gain"]) == gain
        assert float(h.attrs["background_phase_jitter_ms"]) == jitter_ms
    free_cuda()
    fs = cfg.simulate.fs

    # scalp: clean HBN projection, no measurement noise
    x = project_to_scalp(fwd_hbn, s).astype(np.float32)  # (n, 128, T) uV, avg-ref
    fr, pr = welch_psd(x, fs)
    fit = fit_aperiodic_peaks(pr, fr)
    # source-level spectrum too (mean over parcels), for the record
    fsrc, psrc = welch_psd(s, fs)
    src_fit = fit_aperiodic_peaks(psrc, fsrc)

    # source focality + does the patch still dominate?
    foc = focality(s)
    per = focality_per_window(s)
    eff = effective_active_mask(s, amask)
    power = (s.astype(np.float64) ** 2).mean(-1)
    peak = power.argmax(1)
    n = len(s)
    ignited = eff.any(1)
    in_eff = np.array([bool(eff[i, peak[i]]) for i in range(n)])
    in_designed = amask[np.arange(n), peak]
    # peak vs background on the designed patch, per window (the quantity the
    # max/median focality is a noisy proxy of)
    patch_pow = np.array([power[i][amask[i]].max() for i in range(n)])
    bg_med = np.array([np.median(power[i][~amask[i]]) for i in range(n)])

    out = {
        "fraction": frac, "exponent_1f": exponent, "gain": gain, "jitter_ms": jitter_ms, "n_windows": int(n),
        "h5": str(path), "sim_seconds": time.time() - t0,
        "scalp_exponent": fit["exponent"], "scalp_raw_slope": raw_slope(pr, fr),
        "scalp_alpha_cf": fit["alpha_cf"], "scalp_alpha_pw": fit["alpha_pw"],
        "scalp_amp_uV": float(np.median(x.std(-1))),
        "source_exponent": src_fit["exponent"],
        "focality_max_over_median": foc["max_over_median_power"],
        "parcels_holding_half_power": foc["parcels_holding_half_power"],
        "patch_over_background_median": float(np.median(patch_pow / np.maximum(bg_med, 1e-30))),
        "ignition_rate": float(ignited.mean()),
        "peak_in_effective_patch": float(in_eff[ignited].mean()) if ignited.any() else float("nan"),
        "peak_in_designed_patch": float(in_designed.mean()),
        "_psd": pr, "_freqs": fr, "_psd_src": psrc,
        "_per_window_focality": per["max_over_median_power"],
    }
    return out


# --- selection --------------------------------------------------------------------
def band_distance(e: float, band=REAL_BAND) -> float:
    return 0.0 if band[0] <= e <= band[1] else float(min(abs(e - band[0]), abs(e - band[1])))


def _baseline(a: dict) -> bool:
    return a["gain"] == 1.0 and a["jitter_ms"] == 0.0


def select(arms: dict, exponent: float, tol: float) -> dict:
    """Literal rule: nearest-to-band exponent among fractions whose max/median focality is
    within `tol` of fraction 0
    fallback to the peak-in-patch guard when that admits
    nothing but fraction 0. Runs on the baseline cell (gain 1, jitter 0) only."""
    ref = arms[arm_key(0.0, exponent)]
    keys = [k for k, a in arms.items() if a["exponent_1f"] == exponent and _baseline(a)]
    foc_ok = [k for k in keys
              if arms[k]["focality_max_over_median"] >= (1 - tol) * ref["focality_max_over_median"]]
    patch_ok = [k for k in keys
                if arms[k]["peak_in_effective_patch"] >= (1 - tol) * ref["peak_in_effective_patch"]]

    def best(cands):
        # nearest to the band; ties -> smaller fraction (least intervention)
        return min(cands, key=lambda k: (round(band_distance(arms[k]["scalp_exponent"]), 4),
                                         arms[k]["fraction"]))

    rule = "focality_max_over_median"
    cands = [k for k in foc_ok if arms[k]["fraction"] > 0]
    if not cands:
        rule = "fallback_peak_in_patch"
        cands = [k for k in patch_ok if arms[k]["fraction"] > 0]
    if not cands:
        rule = "none_admitted"
        cands = keys
    k = best(cands)
    return {
        "rule": rule, "tolerance": tol, "band": list(REAL_BAND),
        "admitted_by_focality": sorted(foc_ok), "admitted_by_peak_in_patch": sorted(patch_ok),
        "best_key": k, "fraction": arms[k]["fraction"], "exponent_1f": arms[k]["exponent_1f"],
        "scalp_exponent": arms[k]["scalp_exponent"],
        "reached_band": band_distance(arms[k]["scalp_exponent"]) == 0.0,
        "band_distance": band_distance(arms[k]["scalp_exponent"]),
    }


def alpha_select(arms: dict, exponent: float, real_alpha_pw: float) -> dict:
    """Second selection over the WHOLE grid at `exponent`: among arms with scalp exponent in
    ALPHA_EXP_BAND and peak-in-effective-patch >= ALPHA_MIN_PEAK_IN_EFF, the smallest
    alpha_pw_err; ties -> higher max/median focality. If nothing is admitted the nearest
    alpha_pw over all arms is reported with rule 'none_admitted'."""
    keys = [k for k, a in arms.items() if a["exponent_1f"] == exponent]
    admitted = [k for k in keys
                if ALPHA_EXP_BAND[0] <= arms[k]["scalp_exponent"] <= ALPHA_EXP_BAND[1]
                and arms[k]["peak_in_effective_patch"] >= ALPHA_MIN_PEAK_IN_EFF]
    rule = "alpha_pw_err_within_guards"
    cands = admitted
    if not cands:
        rule = "none_admitted"
        cands = keys
    k = min(cands, key=lambda k: (round(arms[k]["alpha_pw_err"], 6), -arms[k]["focality_max_over_median"]))
    a = arms[k]
    return {
        "rule": rule, "exponent_band": list(ALPHA_EXP_BAND), "min_peak_in_effective_patch": ALPHA_MIN_PEAK_IN_EFF,
        "real_alpha_pw": real_alpha_pw, "admitted": sorted(admitted), "best_key": k,
        "fraction": a["fraction"], "exponent_1f": a["exponent_1f"], "gain": a["gain"], "jitter_ms": a["jitter_ms"],
        "scalp_exponent": a["scalp_exponent"], "scalp_alpha_pw": a["scalp_alpha_pw"], "alpha_pw_err": a["alpha_pw_err"],
        "focality_max_over_median": a["focality_max_over_median"],
        "peak_in_effective_patch": a["peak_in_effective_patch"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7])
    ap.add_argument("--exponent", type=float, default=1.0, help="1/f exponent for the sweep")
    ap.add_argument("--extra-exponent", type=float, default=1.5,
                    help="also run this exponent at the sweep's best fraction (0 disables)")
    ap.add_argument("--gains", type=float, nargs="+", default=[1.0],
                    help="simulate.background_gain values; grid fractions x gains x jitters at --exponent")
    ap.add_argument("--jitters-ms", type=float, nargs="+", default=[0.0],
                    help="simulate.background_phase_jitter_ms values")
    ap.add_argument("--n-windows", type=int, default=64)
    ap.add_argument("--sim-batch", type=int, default=64, help="keep == n-windows: one batch per arm")
    ap.add_argument("--hbn", default="data/hbn_rest.h5", help="real HBN corpus for the reference fit")
    ap.add_argument("--n-real", type=int, default=512)
    ap.add_argument("--focality-tol", type=float, default=0.2)
    ap.add_argument("--scratch", default="data/_calib")
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase4/broadband_calibration.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.fractions, args.n_windows, args.sim_batch, args.n_real = [0.0, 0.5], 16, 16, 128
        args.gains, args.jitters_ms = [1.0], [0.0]
        args.out = str(Path(args.out).with_name(Path(args.out).stem + "_smoke.json"))
    # select() needs the fraction-0 reference arm in the baseline cell (gain 1, jitter 0);
    # it is added as ONE extra arm rather than forcing 0.0 into every grid cell.
    need_ref = 0.0 not in args.fractions or 1.0 not in args.gains or 0.0 not in args.jitters_ms
    if args.sim_batch < args.n_windows:
        log.warning("sim_batch %d < n_windows %d: later windows' specs will differ across arms",
                    args.sim_batch, args.n_windows)

    cfg = load_config(args.config)
    fs = cfg.simulate.fs
    # The simulator only needs parcel geometry (adjacency / centroids), which is
    # montage-independent; build it from the corpus' own head model so the NMM
    # part is exactly what 01_simulate produces, and project through HBN.
    fwd_sim = load_or_build(cfg.forward, cfg.paths.cache_dir)
    fwd_hbn, reidx = build_operator(cfg)
    assert list(fwd_hbn.parcel_names) == list(fwd_sim.parcel_names)
    net, _ = build_network(cfg, fwd_sim)
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    seed = cfg.seed + 4000  # distinct from the train/val/test seeds (1000/2000/3000)

    real = None
    real_alpha_pw = REAL_ALPHA_PW_FALLBACK
    if Path(args.hbn).exists():
        fr_real, pr_real, amp_real = load_real_psd(Path(args.hbn), reidx, args.n_real, fs, args.seed)
        rf = fit_aperiodic_peaks(pr_real, fr_real)
        real = {"exponent": rf["exponent"], "raw_slope": raw_slope(pr_real, fr_real),
                "alpha_cf": rf["alpha_cf"], "alpha_pw": rf["alpha_pw"], "amp_uV": amp_real, "n": args.n_real,
                "_psd": pr_real}
        real_alpha_pw = rf["alpha_pw"]
        log.info("real HBN reference (same fit): exponent %.2f | raw slope %.2f | alpha %.1f Hz (pw %+.2f) | amp %.1f uV",
                 rf["exponent"], real["raw_slope"], rf["alpha_cf"], rf["alpha_pw"], amp_real)
    else:
        log.warning("%s not found: no real reference curve (band %s and alpha_pw %+.2f still used)",
                    args.hbn, REAL_BAND, REAL_ALPHA_PW_FALLBACK)

    arms: dict[str, dict] = {}
    written: list[Path] = []

    def do(frac, exponent, gain=1.0, jitter_ms=0.0):
        k = arm_key(frac, exponent, gain, jitter_ms)
        if k in arms:
            return
        a = run_arm(cfg, fwd_sim, fwd_hbn, net, frac, exponent, args.n_windows, args.sim_batch, seed, scratch,
                    gain=gain, jitter_ms=jitter_ms)
        a["alpha_pw_err"] = abs(a["scalp_alpha_pw"] - real_alpha_pw)
        arms[k] = a
        written.append(Path(a["h5"]))
        log.info("ARM frac %.2f exp %.1f gain %.2f jitter %3.0f ms | scalp exponent %.2f (raw slope %.2f) | "
                 "alpha_pw %+.2f @ %.0f Hz (err %.2f) | amp %.1f uV | focality %.1f (n50 %.0f) | patch/bg %.1f | "
                 "peak-in-eff %.2f (ignited %.2f) | peak-in-designed %.2f  [%.0fs]",
                 frac, exponent, gain, jitter_ms, a["scalp_exponent"], a["scalp_raw_slope"],
                 a["scalp_alpha_pw"], a["scalp_alpha_cf"], a["alpha_pw_err"], a["scalp_amp_uV"],
                 a["focality_max_over_median"], a["parcels_holding_half_power"],
                 a["patch_over_background_median"], a["peak_in_effective_patch"], a["ignition_rate"],
                 a["peak_in_designed_patch"], a["sim_seconds"])

    if need_ref:
        do(0.0, args.exponent)  # the baseline-cell reference arm
    for frac in args.fractions:
        for gain in args.gains:
            for jitter_ms in args.jitters_ms:
                do(frac, args.exponent, gain, jitter_ms)
    sweep = select(arms, args.exponent, args.focality_tol)
    alpha_sel = alpha_select(arms, args.exponent, real_alpha_pw)
    log.info("alpha_selection @ exponent %.1f: rule=%s best %s (alpha_pw %+.2f vs real %+.2f, err %.2f; scalp exponent "
             "%.2f, focality %.1f, peak-in-eff %.2f); admitted %s", args.exponent, alpha_sel["rule"],
             alpha_sel["best_key"], alpha_sel["scalp_alpha_pw"], real_alpha_pw, alpha_sel["alpha_pw_err"],
             alpha_sel["scalp_exponent"], alpha_sel["focality_max_over_median"], alpha_sel["peak_in_effective_patch"],
             alpha_sel["admitted"])
    log.info("sweep @ exponent %.1f: rule=%s best frac %.2f (scalp exponent %.2f, %s)",
             args.exponent, sweep["rule"], sweep["fraction"], sweep["scalp_exponent"],
             "IN band" if sweep["reached_band"] else f"band distance {sweep['band_distance']:.2f}")

    extra = None
    if args.extra_exponent and args.extra_exponent != args.exponent and sweep["fraction"] > 0:
        do(sweep["fraction"], args.extra_exponent)
        extra = arms[arm_key(sweep["fraction"], args.extra_exponent)]

    # final choice: the sweep's pick, unless the extra-exponent arm at that fraction
    # is strictly nearer the band (ties keep exponent 1.0, the simpler default)
    final = dict(sweep)
    if extra is not None and band_distance(extra["scalp_exponent"]) < sweep["band_distance"]:
        final.update({"best_key": arm_key(extra["fraction"], extra["exponent_1f"]),
                      "exponent_1f": extra["exponent_1f"], "scalp_exponent": extra["scalp_exponent"],
                      "reached_band": band_distance(extra["scalp_exponent"]) == 0.0,
                      "band_distance": band_distance(extra["scalp_exponent"])})

    report = {
        "config": vars(args), "seed_used": seed, "real_reference": None if real is None else
        {k: v for k, v in real.items() if not k.startswith("_")},
        "real_alpha_pw_used": real_alpha_pw,
        "arms": {k: {kk: vv for kk, vv in a.items() if not kk.startswith("_")} for k, a in arms.items()},
        "sweep_selection": sweep, "final_choice": final, "alpha_selection": alpha_sel,
        "note": ("max/median focality falls as (1 - fraction) by construction (the floor lifts the "
                 "median background power); the peak-in-patch rate is the guard that says whether "
                 "the patch still dominates. `sweep_selection`/`final_choice` run on the baseline cell "
                 "(gain 1, jitter 0); `alpha_selection` runs over the whole grid. The final choice is the caller's."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(arms, real, final, out.with_suffix(".png"), alpha_sel, real_alpha_pw)
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)

    if not args.keep_scratch:
        for p in written:
            p.unlink(missing_ok=True)
        try:
            scratch.rmdir()  # only if nothing else lives there
        except OSError:
            log.info("left %s in place (not empty)", scratch)


def _verdict(report):
    arms, fin, real, asel = report["arms"], report["final_choice"], report["real_reference"], report["alpha_selection"]
    log.info("=" * 118)
    log.info("VERDICT: real HBN scalp exponent %s, alpha_pw %+.2f; exponent target band %s; alpha guards: exponent in %s, "
             "peak-in-eff >= %.2f", f"{real['exponent']:.2f}" if real else "n/a", report["real_alpha_pw_used"],
             REAL_BAND, ALPHA_EXP_BAND, ALPHA_MIN_PEAK_IN_EFF)
    log.info("  %-5s %-4s %-5s %-6s | %-8s | %-9s | %-8s | %-5s | %-9s | %-8s | %-5s | %-11s | %-8s", "frac", "e1f",
             "gain", "jitter", "exponent", "raw slope", "alpha_pw", "cf", "alpha_err", "focality", "n50",
             "peak-in-eff", "patch/bg")
    for k, a in arms.items():
        tags = ("  <- exponent choice" if k == fin["best_key"] else "") + ("  <- alpha choice" if k == asel["best_key"] else "")
        log.info("  %5.2f %4.1f %5.2f %6.0f | %8.2f | %9.2f | %+8.2f | %5.0f | %9.2f | %8.1f | %5.0f | %11.2f | %8.1f%s",
                 a["fraction"], a["exponent_1f"], a["gain"], a["jitter_ms"], a["scalp_exponent"], a["scalp_raw_slope"],
                 a["scalp_alpha_pw"], a["scalp_alpha_cf"], a["alpha_pw_err"], a["focality_max_over_median"],
                 a["parcels_holding_half_power"], a["peak_in_effective_patch"], a["patch_over_background_median"], tags)
    log.info("  exponent rule: %s | admitted by focality: %s | by peak-in-patch: %s", fin["rule"],
             fin["admitted_by_focality"], fin["admitted_by_peak_in_patch"])
    log.info("  EXPONENT CHOICE (baseline cell): background_1f_fraction=%.2f background_1f_exponent=%.1f -> scalp "
             "exponent %.2f (%s)", fin["fraction"], fin["exponent_1f"], fin["scalp_exponent"],
             "reaches the band" if fin["reached_band"] else
             f"does NOT reach the band; nearest, distance {fin['band_distance']:.2f}")
    log.info("  alpha rule: %s | admitted: %s", asel["rule"], asel["admitted"])
    log.info("  ALPHA CHOICE (whole grid): background_1f_fraction=%.2f background_1f_exponent=%.1f background_gain=%.2f "
             "background_phase_jitter_ms=%.0f -> alpha_pw %+.2f (real %+.2f, err %.2f), scalp exponent %.2f, focality "
             "%.1f, peak-in-eff %.2f", asel["fraction"], asel["exponent_1f"], asel["gain"], asel["jitter_ms"],
             asel["scalp_alpha_pw"], asel["real_alpha_pw"], asel["alpha_pw_err"], asel["scalp_exponent"],
             asel["focality_max_over_median"], asel["peak_in_effective_patch"])
    log.info("  (the final choice is the caller's; configs/phase4_broadband.yaml is not modified)")


def _plot(arms, real, final, path, alpha_sel=None, real_alpha_pw=None):
    keys = list(arms)
    chosen = {final["best_key"]} | ({alpha_sel["best_key"]} if alpha_sel else set())
    fig, axes = plt.subplots(1, 4, figsize=(23, 4.8))
    ax = axes[0]
    if real is not None:
        ax.loglog(arms[keys[0]]["_freqs"], real["_psd"], color="k", lw=2.2, label=f"real HBN ({real['exponent']:.2f})")
    for k in keys:
        a = arms[k]
        lab = f"f={a['fraction']:.2f} e={a['exponent_1f']:.1f}"
        if not _baseline(a):
            lab += f" g={a['gain']:.2f} j={a['jitter_ms']:.0f}"
        ax.loglog(a["_freqs"], a["_psd"], lw=2 if k in chosen else 1.0, alpha=1.0 if k in chosen else 0.75,
                  label=f"{lab} ({a['scalp_exponent']:.2f}, alpha {a['scalp_alpha_pw']:+.2f})")
    ax.set_xlim(1, 60)
    ax.set_xlabel("Hz")
    ax.set_ylabel("scalp PSD (uV^2/Hz)")
    ax.set_title("Clean HBN projection: mean PSD (exponent, alpha_pw)")
    ax.legend(fontsize=6)
    ax.axvspan(8, 13, color="0.92")

    e0 = arms[keys[0]]["exponent_1f"]
    sweep = [k for k in keys if arms[k]["exponent_1f"] == e0 and _baseline(arms[k])]
    fr = [arms[k]["fraction"] for k in sweep]
    ax = axes[1]
    ax.plot(fr, [arms[k]["scalp_exponent"] for k in sweep], "o-", color="C0", label=f"scalp exponent (e={e0:.1f}, g=1, j=0)")
    for k in keys:
        if k not in sweep and _baseline(arms[k]):
            ax.plot(arms[k]["fraction"], arms[k]["scalp_exponent"], "s", color="C1",
                    label=f"e={arms[k]['exponent_1f']:.1f}")
    ax.axhspan(*REAL_BAND, color="C2", alpha=0.2, label="real band 1.6-1.8")
    if real is not None:
        ax.axhline(real["exponent"], color="k", ls=":", lw=1, label="real HBN")
    ax.set_xlabel("background_1f_fraction")
    ax.set_ylabel("aperiodic exponent 2-45 Hz")
    ax.set_title("Scalp exponent vs fraction")
    ax.legend(fontsize=8)

    ax = axes[2]
    f0 = arms[sweep[0]]
    ax.plot(fr, [arms[k]["focality_max_over_median"] / f0["focality_max_over_median"] for k in sweep],
            "o-", color="C3", label="focality max/median (rel. to f=0)")
    ax.plot(fr, [arms[k]["peak_in_effective_patch"] / max(f0["peak_in_effective_patch"], 1e-9) for k in sweep],
            "s-", color="C2", label="peak-in-effective-patch (rel.)")
    ax.plot(fr, [1 - f for f in fr], ":", color="0.5", label="(1 - f): mechanical floor")
    ax.axhline(0.8, color="k", ls="--", lw=1, label="20% tolerance")
    ax.set_xlabel("background_1f_fraction")
    ax.set_ylabel("relative to fraction 0")
    ax.set_title("Does the patch still dominate?")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.15)

    ax = axes[3]
    xs = np.arange(len(keys))
    cols = ["C3" if (alpha_sel and k == alpha_sel["best_key"]) else ("C0" if _baseline(arms[k]) else "C1") for k in keys]
    ax.bar(xs, [arms[k]["scalp_alpha_pw"] for k in keys], color=cols, alpha=0.85)
    if real_alpha_pw is not None:
        ax.axhline(real_alpha_pw, color="k", ls="--", lw=1, label=f"real HBN alpha_pw {real_alpha_pw:+.2f}")
    for i, k in enumerate(keys):
        a = arms[k]
        ok = ALPHA_EXP_BAND[0] <= a["scalp_exponent"] <= ALPHA_EXP_BAND[1] and \
            a["peak_in_effective_patch"] >= ALPHA_MIN_PEAK_IN_EFF
        ax.text(i, a["scalp_alpha_pw"] + 0.02, "ok" if ok else "x", ha="center", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"f{arms[k]['fraction']:.1f} g{arms[k]['gain']:.2f} j{arms[k]['jitter_ms']:.0f}" for k in keys],
                       rotation=60, ha="right", fontsize=6)
    ax.set_ylabel("scalp alpha_pw (log10 above aperiodic)")
    ax.set_title("Alpha excess per arm (ok = within alpha guards; red = alpha choice)")
    ax.legend(fontsize=8)
    title = f"Phase 4 broadband calibration: exponent choice f={final['fraction']:.2f}, e={final['exponent_1f']:.1f}"
    if alpha_sel:
        title += (f" | alpha choice f={alpha_sel['fraction']:.2f} g={alpha_sel['gain']:.2f} "
                  f"j={alpha_sel['jitter_ms']:.0f} (alpha_pw {alpha_sel['scalp_alpha_pw']:+.2f})")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
