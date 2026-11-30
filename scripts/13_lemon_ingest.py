"""Ingest the LEMON preprocessed EEG into scalp windows for Phase 3 refinement.

    uv run python scripts/13_lemon_ingest.py --archives <dir> --out data/lemon_ec.h5

The LEMON preprocessed release ships one gzipped tar per subject, each holding
EEGLAB `.set`/`.fdt` pairs for eyes-closed (EC) and eyes-open (EO) resting EEG:
59 channels at 250 Hz, ~8 min continuous. That rate and a 2 s window give exactly
the 500-sample windows the source prior was trained on, and the standard 10-10
labels let us build a matching lead field (`standard_1005` template positions).

What this produces is the *real* `x` for the refinement E-step -- measured scalp,
no source labels. So unlike the simulator, there is no ground truth here; the
value of this data is that it is the distribution the prior must actually be
refined toward. Everything ground-truth-verifiable was settled in the Stage-2
dry-run.

Processing per subject/condition:
  * average reference (the LEMON release is not average-referenced; the lead
    field is built average-referenced, so both must live in the same reference
    or the likelihood `x = L s` is off by a rank-1 offset),
  * split into non-overlapping 2 s windows,
  * drop windows with a peak-to-peak or amplitude excursion above threshold
    (residual artifact after their pipeline), or any flat channel,
  * store in microvolts, channels in a fixed canonical order.

Subjects are split train/val at the *subject* level -- windows from one subject
never straddle the split, so val realism is a real held-out-person estimate.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

log = logging.getLogger("lemon")

# Canonical channel order for the stored windows and the matching lead field.
# These are exactly the 59 EEG channels in the LEMON preprocessed .set files.
LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]


def _read_condition(set_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (data_uV (59, T), boundary_samples).

    LEMON removes bad segments and concatenates, marking each splice with a
    'boundary' annotation. Those sample indices are returned so windowing can
    avoid straddling a discontinuity (a splice looks like a step artifact and
    would poison the window's spectrum).
    """
    import mne
    r = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose=False)
    r.set_eeg_reference("average", verbose=False)
    present = set(r.ch_names)
    missing = [c for c in LEMON_CHANNELS if c not in present]
    if missing:
        raise ValueError(f"{set_path.name}: missing channels {missing}")
    r.reorder_channels(LEMON_CHANNELS)
    fs = r.info["sfreq"]
    bounds = np.array([int(round(o * fs)) for o, d in
                       zip(r.annotations.onset, r.annotations.description) if d == "boundary"],
                      dtype=np.int64)
    return r.get_data() * 1e6, bounds  # V -> uV


def _windowize(x: np.ndarray, win: int, ptp_uv: float, flat_uv: float,
               bounds: np.ndarray) -> np.ndarray:
    """Non-overlapping windows within each continuous segment, artifact-screened.

    Segments are the spans between consecutive boundaries (plus the two ends); a
    window is only emitted if it lies wholly inside one segment. Returns
    (n_kept, 59, win).
    """
    edges = np.concatenate([[0], bounds[(bounds > 0) & (bounds < x.shape[1])], [x.shape[1]]])
    edges = np.unique(edges)
    wins = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = x[:, a:b]
        n = seg.shape[1] // win
        if n:
            wins.append(seg[:, : n * win].reshape(seg.shape[0], n, win).transpose(1, 0, 2))
    if not wins:
        return np.empty((0, x.shape[0], win), np.float32)
    w = np.concatenate(wins, 0)                # (n, ch, win)
    ptp = w.max(-1) - w.min(-1)                # (n, ch)
    std = w.std(-1)                            # (n, ch)
    keep = (ptp.max(1) < ptp_uv) & (std.min(1) > flat_uv)
    return w[keep].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives",
                    default=os.environ.get("BIODIFF_LEMON_DIR", "data/raw/LEMON/EEG_Preprocessed/archives"),
                    help="folder of LEMON preprocessed-EEG archives (default: $BIODIFF_LEMON_DIR)")
    ap.add_argument("--condition", choices=["EC", "EO"], default="EC")
    ap.add_argument("--out", default="data/lemon_ec.h5")
    ap.add_argument("--win-sec", type=float, default=2.0)
    ap.add_argument("--fs", type=float, default=250.0)
    ap.add_argument("--ptp-uv", type=float, default=150.0, help="drop windows exceeding this peak-to-peak")
    ap.add_argument("--flat-uv", type=float, default=0.1, help="drop windows with any channel flatter than this std")
    ap.add_argument("--val-frac", type=float, default=0.15, help="fraction of subjects held out for val")
    ap.add_argument("--max-subjects", type=int, default=0, help="0 = all; else cap (for smoke)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    win = int(round(args.win_sec * args.fs))
    archives = sorted(glob.glob(str(Path(args.archives) / "*.tar.gz")))
    if args.max_subjects:
        archives = archives[: args.max_subjects]
    if not archives:
        raise SystemExit(f"no archives under {args.archives}")

    subjects = [Path(a).name.replace(".tar.gz", "") for a in archives]
    rng = np.random.default_rng(args.seed)
    val_mask = rng.random(len(subjects)) < args.val_frac
    log.info("%d subjects (%d val) | condition %s | %d-sample windows",
             len(subjects), int(val_mask.sum()), args.condition, win)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        dx = f.create_dataset("x", shape=(0, len(LEMON_CHANNELS), win), maxshape=(None, len(LEMON_CHANNELS), win),
                              dtype=np.float32, chunks=(64, len(LEMON_CHANNELS), win), compression="lzf")
        d_subj = f.create_dataset("subject", shape=(0,), maxshape=(None,), dtype=np.int32)
        d_split = f.create_dataset("split", shape=(0,), maxshape=(None,), dtype=np.uint8)  # 0 train, 1 val
        f.attrs["ch_names"] = np.array(LEMON_CHANNELS, dtype=h5py.string_dtype())
        f.attrs["fs"] = args.fs
        f.attrs["condition"] = args.condition
        f.attrs["units"] = "uV"
        f.attrs["reference"] = "average"

        total, kept_total = 0, 0
        for si, (arc, subj) in enumerate(zip(archives, subjects)):
            try:
                with tempfile.TemporaryDirectory() as td:
                    member = f"{subj}/{subj}_{args.condition}.set"
                    with tarfile.open(arc, "r:gz") as t:
                        names = t.getnames()
                        if member not in names and f"{subj}/{subj}_{args.condition}.fdt" not in names:
                            log.warning("%s: no %s condition, skipping", subj, args.condition)
                            continue
                        t.extractall(td)
                    x, bounds = _read_condition(Path(td) / subj / f"{subj}_{args.condition}.set")
                w = _windowize(x, win, args.ptp_uv, args.flat_uv, bounds)
            except Exception as e:  # one bad subject must not sink the corpus
                log.warning("%s: failed (%s), skipping", subj, str(e)[:100])
                continue

            n = len(w)
            total += x.shape[1] // win
            kept_total += n
            if n == 0:
                continue
            k = dx.shape[0]
            dx.resize(k + n, axis=0); dx[k:] = w
            d_subj.resize(k + n, axis=0); d_subj[k:] = si
            d_split.resize(k + n, axis=0); d_split[k:] = int(val_mask[si])
            if (si + 1) % 20 == 0 or si == len(archives) - 1:
                log.info("[%3d/%d] %s: kept %d/%d windows | corpus %d windows",
                         si + 1, len(archives), subj, n, x.shape[1] // win, dx.shape[0])

        log.info("DONE: %d windows kept of %d possible (%.0f%%) -> %s",
                 dx.shape[0], total, 100 * kept_total / max(total, 1), out)
        n_val = int(np.asarray(d_split).sum())
        log.info("split: %d train, %d val windows", dx.shape[0] - n_val, n_val)


if __name__ == "__main__":
    main()
