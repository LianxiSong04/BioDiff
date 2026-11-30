"""Ingest HBN RestingState EEG into scalp windows for the operator-diversity run.

    uv run python scripts/16_hbn_ingest.py --hbn <dir> --out data/hbn_rest.h5

HBN is the second corpus that widens the observable subspace (Stage 0's operator-
diversity lever): a 128-channel EGI HydroCel montage, geometrically distinct from
LEMON's 59-channel 10-10 layout, so the *union* of their lead-field row spaces is
larger than either alone.

Unlike LEMON, the HBN release here is essentially raw: 500 Hz, 129 channels
(E1-E128 + the Cz reference), unfiltered, with large drift/DC offsets (raw
per-channel std ~thousands of uV). So this does the preprocessing LEMON already
had, chosen to land HBN in the same state as the LEMON corpus so the two operators
see comparably-conditioned data:

  * drop the Cz reference channel (it is the recording reference, ~0),
  * band-pass 1-45 Hz (removes the drift that dominates the raw amplitude and the
    line noise; matches LEMON's effective band),
  * resample 500 -> 250 Hz (the source prior's rate; 2 s -> 500 samples),
  * average reference (to match the average-referenced lead field),
  * 2 s non-overlapping windows, amplitude-screened,
  * channels in the canonical E1..E128 order.

Subjects missing any of the 128 are skipped (interpolation adds no independent
lead-field row), same policy as LEMON.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

log = logging.getLogger("hbn")

HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]  # 128 EGI HydroCel electrodes, Cz dropped


def _read_subject(set_path: Path, target_fs: float, bad_mad: float = 6.0) -> tuple[np.ndarray, int]:
    """Preprocess one RestingState recording to (128, T) uV, average-referenced.

    Returns (data, n_bad_interpolated). HBN is raw children's EEG with railing /
    flat channels; a single bad channel poisons the average reference across all
    128, so bad channels are detected (robust MAD outliers on band-passed
    per-channel std) and spline-interpolated from the montage *before*
    referencing. Subjects that are mostly bad survive as very low window yield and
    fall out at the window-rejection stage.
    """
    import mne
    r = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose=False)
    if "Cz" in r.ch_names:
        r.drop_channels(["Cz"])
    present = set(r.ch_names)
    missing = [c for c in HBN_CHANNELS if c not in present]
    if missing:
        raise ValueError(f"missing {len(missing)} channels e.g. {missing[:4]}")
    r.reorder_channels(HBN_CHANNELS)
    r.set_montage("GSN-HydroCel-128", match_case=False, on_missing="ignore", verbose=False)
    r.filter(1.0, 45.0, verbose=False)  # drift + line noise

    # robust bad-channel flag on per-channel std, then interpolate from neighbours
    s = r.get_data().std(1)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) + 1e-12
    bad = np.where((s > med + bad_mad * mad) | (s < med / 5.0) | (s < 1e-12))[0]
    r.info["bads"] = [HBN_CHANNELS[i] for i in bad]
    if len(bad):
        r.interpolate_bads(reset_bads=True, verbose=False)

    if r.info["sfreq"] != target_fs:
        r.resample(target_fs, verbose=False)
    r.set_eeg_reference("average", verbose=False)
    return r.get_data() * 1e6, len(bad)  # V -> uV


def _windowize(x: np.ndarray, win: int, ptp_uv: float, flat_uv: float) -> np.ndarray:
    n = x.shape[1] // win
    if n == 0:
        return np.empty((0, x.shape[0], win), np.float32)
    w = x[:, : n * win].reshape(x.shape[0], n, win).transpose(1, 0, 2)
    ptp = w.max(-1) - w.min(-1)
    std = w.std(-1)
    keep = (ptp.max(1) < ptp_uv) & (std.min(1) > flat_uv)
    return w[keep].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hbn", default=os.environ.get("BIODIFF_HBN_DIR", "data/raw/HBN_EEG_R1/data"),
                    help="HBN EEG release folder (default: $BIODIFF_HBN_DIR)")
    ap.add_argument("--task", default="RestingState")
    ap.add_argument("--out", default="data/hbn_rest.h5")
    ap.add_argument("--win-sec", type=float, default=2.0)
    ap.add_argument("--fs", type=float, default=250.0)
    ap.add_argument("--ptp-uv", type=float, default=600.0)  # children's EEG runs higher than adult LEMON
    ap.add_argument("--flat-uv", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-subjects", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    win = int(round(args.win_sec * args.fs))
    sets = sorted(glob.glob(str(Path(args.hbn) / "sub-*" / "eeg" / f"*task-{args.task}_eeg.set")))
    if args.max_subjects:
        sets = sets[: args.max_subjects]
    if not sets:
        raise SystemExit(f"no {args.task} .set files under {args.hbn}")

    subjects = [Path(s).name.split("_")[0] for s in sets]
    rng = np.random.default_rng(args.seed)
    val_mask = rng.random(len(subjects)) < args.val_frac
    log.info("%d %s recordings (%d val) | %d-sample windows @ %.0f Hz",
             len(sets), args.task, int(val_mask.sum()), win, args.fs)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        dx = f.create_dataset("x", shape=(0, len(HBN_CHANNELS), win), maxshape=(None, len(HBN_CHANNELS), win),
                              dtype=np.float32, chunks=(32, len(HBN_CHANNELS), win), compression="lzf")
        d_subj = f.create_dataset("subject", shape=(0,), maxshape=(None,), dtype=np.int32)
        d_split = f.create_dataset("split", shape=(0,), maxshape=(None,), dtype=np.uint8)
        f.attrs["ch_names"] = np.array(HBN_CHANNELS, dtype=h5py.string_dtype())
        f.attrs["fs"] = args.fs
        f.attrs["task"] = args.task
        f.attrs["units"] = "uV"
        f.attrs["reference"] = "average"
        f.attrs["montage"] = "GSN-HydroCel-128"

        total = kept = 0
        for si, (sp, subj) in enumerate(zip(sets, subjects)):
            try:
                x, n_bad = _read_subject(Path(sp), args.fs)
                w = _windowize(x, win, args.ptp_uv, args.flat_uv)
            except Exception as e:
                log.warning("%s: failed (%s), skipping", subj, str(e)[:90])
                continue
            n = len(w); total += x.shape[1] // win; kept += n
            if n:
                k = dx.shape[0]
                dx.resize(k + n, axis=0); dx[k:] = w
                d_subj.resize(k + n, axis=0); d_subj[k:] = si
                d_split.resize(k + n, axis=0); d_split[k:] = int(val_mask[si])
            if (si + 1) % 20 == 0 or si == len(sets) - 1:
                log.info("[%3d/%d] %s: kept %d/%d | corpus %d windows | amp uV med %.1f",
                         si + 1, len(sets), subj, n, x.shape[1] // win, dx.shape[0],
                         float(np.median(w.std(-1))) if n else float("nan"))

        n_val = int(np.asarray(d_split).sum())
        log.info("DONE: %d windows kept of %d (%.0f%%) | %d train, %d val -> %s",
                 dx.shape[0], total, 100 * kept / max(total, 1), dx.shape[0] - n_val, n_val, out)


if __name__ == "__main__":
    main()
