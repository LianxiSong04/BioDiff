"""Ingest a public scalp-EEG seizure database into labelled 2 s windows.

    uv run python scripts/30_seizure_ingest.py --dataset chbmit --download      # fetch + ingest
    uv run python scripts/30_seizure_ingest.py --dataset siena  --download

The clinical focal target for the transfer test (scripts/31): ictal vs
interictal windows of real scalp EEG from patients with focal epilepsy,
scored across held-out patients. Two PhysioNet databases are supported:

  chbmit  CHB-MIT Scalp EEG Database v1.0.0 (23 paediatric subjects, 256 Hz,
          longitudinal bipolar 10-20). The 18 standard "double banana"
          derivations are kept; the bipolar lead field is D @ L over the 19
          referential electrodes, so the montage is reproduced exactly.
  siena   Siena Scalp EEG Database v1.0.0 (14 adults with focal epilepsy, 512
          Hz, referential 10-20 + a few 10-10 sites). The 19 electrodes shared
          by every patient are kept (old names mapped: T3->T7 ...) and both the
          real data and the lead field are average-referenced over that set.

Per record: the seizure intervals from the database's annotation file are the
ictal segments; interictal segments are random 40 s chunks at least
--margin-sec from any seizure in the same record (same patient, same session,
same electrodes, so the label is the seizure and not the recording). Each
segment is band-passed 1-45 Hz, resampled to 250 Hz and cut into 2 s
non-overlapping windows (the source prior's window). Interictal windows are
capped at --interictal-ratio times the record's ictal windows (floor
--interictal-min). Windows with a channel peak-to-peak above --ptp-uv or a
flat channel are dropped.

Output: an HDF5 with x (n, C, 500) float32 uV, y (1 ictal / 0 interictal),
subject, file index, t0, and the montage spec needed to build the matching
lead field (electrodes, bipolar pairs or average reference).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import logging
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import h5py
import numpy as np

log = logging.getLogger("ingest")

# PhysioNet's own host throttles to ~20 KB/s from here; its public AWS mirror serves the
# same tree (data + annotation files) at >10 MB/s.
PHYSIONET = "https://physionet-open.s3.amazonaws.com"

# --- CHB-MIT ---------------------------------------------------------------------
CHB_PAIRS = [  # the 18 standard longitudinal bipolar derivations, CHB-MIT spelling
    ("FP1", "F7"), ("F7", "T7"), ("T7", "P7"), ("P7", "O1"),
    ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
    ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
    ("FP2", "F8"), ("F8", "T8"), ("T8", "P8"), ("P8", "O2"),
    ("FZ", "CZ"), ("CZ", "PZ"),
]
MNE_NAME = {"FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz"}  # others are upper-case already


def chb_mne(name: str) -> str:
    return MNE_NAME.get(name, name)


def parse_chb_summary(text: str) -> dict[str, dict]:
    """-> {file: {"channels": [...], "seizures": [(t0, t1), ...]}} from chbXX-summary.txt."""
    files, channels, cur = {}, [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Channels in EDF Files") or line.startswith("Channels changed"):
            channels = []
            continue
        m = re.match(r"Channel \d+:\s*(.+)$", line)
        if m:
            channels.append(m.group(1).strip())
            continue
        m = re.match(r"File Name:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            files[cur] = {"channels": list(channels), "seizures": []}
            continue
        m = re.match(r"Seizure(?: \d+)? Start Time:\s*(\d+)\s*seconds", line)
        if m and cur:
            files[cur]["seizures"].append([float(m.group(1)), None])
            continue
        m = re.match(r"Seizure(?: \d+)? End Time:\s*(\d+)\s*seconds", line)
        if m and cur:
            files[cur]["seizures"][-1][1] = float(m.group(1))
    for f in files.values():
        f["seizures"] = [(a, b) for a, b in f["seizures"] if b is not None]
    return files


def chb_pick(raw_names: list[str]) -> list[int] | None:
    """Indices of the 18 derivations in an EDF's channel list (first copy of duplicates), or None."""
    norm = []
    for n in raw_names:
        n = n.strip().upper().replace(" ", "")
        n = re.sub(r"-\d$", "", n)  # 'T8-P8-0' / 'T8-P8-1' duplicates
        norm.append(n)
    idx = []
    for a, b in CHB_PAIRS:
        key = f"{a}-{b}"
        if key not in norm:
            return None
        idx.append(norm.index(key))
    return idx


# --- Siena -----------------------------------------------------------------------
SIENA_ELECTRODES = ["Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5", "Fz", "Cz", "Pz",
                    "Fp2", "F4", "C4", "P4", "O2", "F8", "T4", "T6"]  # shared by all 14 patients
OLD_TO_MNE = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def _hms(s: str) -> float | None:
    m = re.match(r"\s*(\d{1,2})[.:](\d{2})[.:](\d{2})", s)
    if not m:
        return None
    h, mi, sec = (int(v) for v in m.groups())
    return h * 3600 + mi * 60 + sec


def siena_key(name: str) -> str:
    """Normalise a Siena record name: 'PNO6-1.edf' (letter O), 'PN11-.edf', 'PN01.edf' all map onto
    the on-disk spelling's stem family ('PN06-1', 'PN11', 'PN01')."""
    n = name.strip().upper().replace("PNO", "PN0")
    n = re.sub(r"\.EDF$", "", n)
    return re.sub(r"-$", "", n)


def parse_siena_list(text: str) -> dict[str, dict]:
    """-> {normalised file key: {"seizures": [(t0, t1)]}} from Seizures-list-PNxx.txt, times in
    seconds from the registration start. Tolerates the lists' typos: 'Start time:' without
    'Seizure', mixed '.'/':' separators, trailing notes after the time, a file repeated for its
    second seizure without its registration line, and an end time one hour off (PN00-3)."""
    files, cur, reg = {}, None, None
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"File name:\s*(\S+)", line, re.I)
        if m:
            key = siena_key(m.group(1))
            if key != cur:
                cur, reg = key, None
            files.setdefault(cur, {"seizures": []})
            continue
        m = re.match(r"Registration start time:\s*([\d.:]+)", line, re.I)
        if m:
            reg = _hms(m.group(1)); continue
        if line.lower().startswith("registration"):
            continue
        m = re.match(r"(?:Seizure\s+)?start time:\s*([\d.:]+)", line, re.I)
        if m and cur is not None and reg is not None and _hms(m.group(1)) is not None:
            t0 = (_hms(m.group(1)) - reg) % 86400
            files[cur]["seizures"].append([t0, None]); continue
        m = re.match(r"(?:Seizure\s+)?end time:\s*([\d.:]+)", line, re.I)
        if m and cur is not None and reg is not None and files[cur]["seizures"] and _hms(m.group(1)) is not None:
            t1 = (_hms(m.group(1)) - reg) % 86400
            files[cur]["seizures"][-1][1] = t1
    for f in files.values():
        out = []
        for a, b in f["seizures"]:
            if b is None or b <= a:
                continue
            if b - a > 600 and 5 <= b - a - 3600 <= 600:  # an end time typed one hour late
                b -= 3600
            if b - a > 600:
                log.warning("dropping a %.0f s 'seizure' (annotation typo?)", b - a); continue
            out.append((a, b))
        f["seizures"] = out
    return files


def siena_pick(raw_names: list[str]) -> list[int] | None:
    norm = [re.sub(r"^EEG\s*", "", n.strip(), flags=re.I).upper() for n in raw_names]
    idx = []
    for e in SIENA_ELECTRODES:
        if e.upper() not in norm:
            return None
        idx.append(norm.index(e.upper()))
    return idx


# --- download --------------------------------------------------------------------
def _fetch(url: str, dst: Path, retries: int = 3) -> tuple[str, int]:
    url = urllib.parse.quote(url, safe=":/")  # 'chb02_16+.edf': the '+' must be %2B on S3
    dst.parent.mkdir(parents=True, exist_ok=True)
    for k in range(retries):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                size = int(r.headers.get("Content-Length", "0"))
            if dst.exists() and size and dst.stat().st_size == size:
                return str(dst), 0
            tmp = dst.with_suffix(dst.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dst)
            return str(dst), size
        except Exception as e:  # noqa: BLE001
            log.warning("fetch %s failed (%s), retry %d/%d", url, e, k + 1, retries)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"could not fetch {url}")


def _get_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read().decode("utf-8", "replace")


# --- windows ---------------------------------------------------------------------
def _segments(duration: float, seizures: list[tuple[float, float]], margin: float, n_chunks: int,
              chunk_sec: float, rng) -> list[tuple[float, float]]:
    """Random non-overlapping interictal chunks at least `margin` from every seizure."""
    allowed = [(0.0, duration)]
    for a, b in seizures:
        nxt = []
        for lo, hi in allowed:
            if b + margin <= lo or a - margin >= hi:
                nxt.append((lo, hi)); continue
            if a - margin > lo:
                nxt.append((lo, a - margin))
            if b + margin < hi:
                nxt.append((b + margin, hi))
        allowed = nxt
    allowed = [(lo, hi) for lo, hi in allowed if hi - lo >= chunk_sec]
    out = []
    for _ in range(50 * n_chunks):
        if len(out) >= n_chunks or not allowed:
            break
        lens = np.array([hi - lo - chunk_sec for lo, hi in allowed])
        i = int(rng.choice(len(allowed), p=lens / lens.sum()))
        lo, hi = allowed[i]
        t0 = float(rng.uniform(lo, hi - chunk_sec))
        if any(t0 < e and t0 + chunk_sec > s for s, e in out):
            continue
        out.append((t0, t0 + chunk_sec))
    return sorted(out)


def _read_segment(raw, picks: list[int], t0: float, t1: float, fs_out: float, pad: float, bipolar: bool,
                  avg_ref: bool) -> np.ndarray:
    """(C, T) uV at fs_out for [t0, t1), filtered 1-45 Hz with `pad` s of context on each side."""
    import mne
    tmax = raw.times[-1]
    a, b = max(0.0, t0 - pad), min(tmax, t1 + pad)
    seg = raw.copy().crop(a, b).load_data()
    seg.pick([seg.ch_names[i] for i in picks])
    # Narrow upper transition band: MNE's default (11.25 Hz at 512 Hz) leaves the -6 dB
    # point at 50.6 Hz, so Siena's 50 Hz mains passed at -4.5 dB in the first ingest
    # (2026-10-15 audit); 2 Hz puts 50 Hz well into the stopband. CHB-MIT's 60 Hz
    # mains was already at -59 dB.
    seg.filter(1.0, 45.0, h_trans_bandwidth=2.0, verbose=False)
    if seg.info["sfreq"] != fs_out:
        seg.resample(fs_out, verbose=False)
    x = seg.get_data() * 1e6
    if avg_ref:
        x = x - x.mean(0, keepdims=True)
    i0 = int(round((t0 - a) * fs_out)); i1 = i0 + int(round((t1 - t0) * fs_out))
    return x[:, i0:i1].astype(np.float32)


def _windowize(x: np.ndarray, win: int, ptp_uv: float, flat_uv: float):
    n = x.shape[1] // win
    if n == 0:
        return np.empty((0, x.shape[0], win), np.float32), np.zeros(0, int), 0
    w = x[:, : n * win].reshape(x.shape[0], n, win).transpose(1, 0, 2)
    ptp = (w.max(-1) - w.min(-1)).max(1)
    std = w.std(-1).min(1)
    keep = (ptp < ptp_uv) & (std > flat_uv)
    return w[keep].astype(np.float32), np.flatnonzero(keep), int((~keep).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["chbmit", "siena"], required=True)
    ap.add_argument("--raw-dir", default=None, help="default data/<dataset>/raw")
    ap.add_argument("--out", default=None, help="default data/<dataset>/windows.h5")
    ap.add_argument("--download", action="store_true", help="fetch the needed records from PhysioNet")
    ap.add_argument("--mirror", default=PHYSIONET, help="PhysioNet file host (default: the public AWS mirror)")
    ap.add_argument("--max-files-per-subject", type=int, default=6, help="seizure records per subject (0 = all)")
    ap.add_argument("--max-bytes-per-file", type=float, default=0, help="skip records larger than this (0 = no cap)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fs", type=float, default=250.0)
    ap.add_argument("--win-sec", type=float, default=2.0)
    ap.add_argument("--margin-sec", type=float, default=300.0, help="interictal distance from any seizure")
    ap.add_argument("--chunk-sec", type=float, default=40.0)
    ap.add_argument("--interictal-ratio", type=float, default=3.0)
    ap.add_argument("--interictal-min", type=int, default=60)
    ap.add_argument("--ptp-uv", type=float, default=3000.0)
    ap.add_argument("--flat-uv", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import mne
    mne.set_log_level("ERROR")

    root = Path(f"data/{args.dataset}")
    raw_dir = Path(args.raw_dir) if args.raw_dir else root / "raw"
    out = Path(args.out) if args.out else root / "windows.h5"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = root / "meta"; meta_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    win = int(round(args.win_sec * args.fs))

    # --- annotations + record selection ---------------------------------------------
    records: list[tuple[str, str, list[tuple[float, float]]]] = []  # (subject, relpath, seizures)
    if args.dataset == "chbmit":
        base = f"{args.mirror}/chbmit/1.0.0"
        lst = meta_dir / "RECORDS-WITH-SEIZURES"
        if not lst.exists():
            lst.write_text(_get_text(f"{base}/RECORDS-WITH-SEIZURES"))
        seiz_files = [ln.strip() for ln in lst.read_text().splitlines() if ln.strip()]
        subjects = sorted({r.split("/")[0] for r in seiz_files})
        summaries = {}
        for s in subjects:
            p = meta_dir / f"{s}-summary.txt"
            if not p.exists():
                p.write_text(_get_text(f"{base}/{s}/{s}-summary.txt"))
            summaries[s] = parse_chb_summary(p.read_text())
        per_subj: dict[str, list] = {}
        for rel in seiz_files:
            s, fn = rel.split("/")
            info = summaries[s].get(fn)
            if info is None or not info["seizures"]:
                log.warning("%s: no seizure annotation in summary, skipped", rel); continue
            if chb_pick(info["channels"]) is None:
                log.warning("%s: montage lacks a standard derivation, skipped", rel); continue
            per_subj.setdefault(s, []).append((s, rel, info["seizures"]))
        for s in subjects:
            recs = per_subj.get(s, [])
            if args.max_files_per_subject:
                recs = recs[: args.max_files_per_subject]
            records.extend(recs)
        electrodes = list(dict.fromkeys(chb_mne(e) for pr in CHB_PAIRS for e in pr))  # first-appearance order
        ch_names = [f"{a}-{b}" for a, b in CHB_PAIRS]
        pairs_a = [electrodes.index(chb_mne(a)) for a, _ in CHB_PAIRS]
        pairs_b = [electrodes.index(chb_mne(b)) for _, b in CHB_PAIRS]
        bipolar, avg_ref = True, False
    else:
        base = f"{args.mirror}/siena-scalp-eeg/1.0.0"
        lst = meta_dir / "RECORDS"
        if not lst.exists():
            lst.write_text(_get_text(f"{base}/RECORDS"))
        all_files = [ln.strip() for ln in lst.read_text().splitlines() if ln.strip()]
        subjects = sorted({r.split("/")[0] for r in all_files})
        per_subj = {}
        for s in subjects:
            p = meta_dir / f"Seizures-list-{s}.txt"
            if not p.exists():
                p.write_text(_get_text(f"{base}/{s}/Seizures-list-{s}.txt"))
            ann = parse_siena_list(p.read_text())
            for rel in all_files:
                if rel.split("/")[0] != s:
                    continue
                fn = rel.split("/")[1]
                key = siena_key(fn)
                if key not in ann:  # 'PN01-1.edf' on disk is listed as 'PN01.edf'
                    key = re.sub(r"-\d+$", "", key)
                if key in ann and ann[key]["seizures"]:
                    per_subj.setdefault(s, []).append((s, rel, ann[key]["seizures"]))
                else:
                    log.warning("%s: no seizure annotation matched, skipped", rel)
        for s in subjects:
            recs = per_subj.get(s, [])
            if args.max_files_per_subject:
                recs = recs[: args.max_files_per_subject]
            records.extend(recs)
        electrodes = [OLD_TO_MNE.get(e, e) for e in SIENA_ELECTRODES]
        ch_names = list(electrodes)
        pairs_a, pairs_b = [], []
        bipolar, avg_ref = False, True
    log.info("%s: %d records from %d subjects selected", args.dataset, len(records), len({r[0] for r in records}))

    # --- download -----------------------------------------------------------------
    if args.download:
        todo = []
        for _, rel, _ in records:
            dst = raw_dir / rel
            url = f"{base}/{rel}"
            todo.append((url, dst))
        if args.max_bytes_per_file:
            kept = []
            for url, dst in todo:
                with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
                    size = int(r.headers.get("Content-Length", "0"))
                if size <= args.max_bytes_per_file:
                    kept.append((url, dst))
                else:
                    log.info("skip %s (%.0f MB > cap)", dst.name, size / 1e6)
            todo = kept
        t0 = time.time(); total = 0; failed = 0
        with cf.ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(_fetch, url, dst): dst for url, dst in todo}
            for fut in cf.as_completed(futs):
                try:
                    path, size = fut.result()
                except Exception as e:  # noqa: BLE001  (a missing record is skipped at ingest)
                    log.warning("giving up on %s: %s", futs[fut].name, e); failed += 1; continue
                total += size
                if size:
                    log.info("fetched %s (%.0f MB, %.1f MB/s so far)", Path(path).name, size / 1e6,
                             total / 1e6 / max(time.time() - t0, 1e-6))
        log.info("downloaded %.2f GB in %.0f s (%d failed)", total / 1e9, time.time() - t0, failed)

    # --- windows --------------------------------------------------------------------
    subj_names = sorted({r[0] for r in records})
    xs, ys, subj, fidx, t0s, file_names = [], [], [], [], [], []
    n_rej = {"ictal": 0, "interictal": 0}
    pad = 2.0
    for k, (s, rel, seizures) in enumerate(records):
        path = raw_dir / rel
        if not path.exists():
            log.warning("%s missing on disk, skipped", rel); continue
        try:
            raw = mne.io.read_raw_edf(str(path), preload=False, verbose=False)
        except Exception as e:  # noqa: BLE001
            log.warning("%s unreadable (%s), skipped", rel, e); continue
        picks = chb_pick(raw.ch_names) if args.dataset == "chbmit" else siena_pick(raw.ch_names)
        if picks is None:
            log.warning("%s: channels %s lack the standard set, skipped", rel, raw.ch_names[:6]); continue
        dur = float(raw.times[-1])
        seizures = [(a, min(b, dur)) for a, b in seizures if a < dur]
        file_names.append(rel); fi = len(file_names) - 1
        n_ict = 0
        for a, b in seizures:
            if b - a < args.win_sec:
                continue
            x = _read_segment(raw, picks, a, b, args.fs, pad, bipolar, avg_ref)
            w, keep, rej = _windowize(x, win, args.ptp_uv, args.flat_uv)
            n_rej["ictal"] += rej
            xs.append(w); ys.append(np.ones(len(w), np.int8)); subj.append(np.full(len(w), subj_names.index(s), np.int16))
            fidx.append(np.full(len(w), fi, np.int16)); t0s.append((a + keep * args.win_sec).astype(np.float32))
            n_ict += len(w)
        target = max(args.interictal_min, int(round(args.interictal_ratio * n_ict)))
        per_chunk = int(args.chunk_sec // args.win_sec)
        n_chunks = int(np.ceil(target / per_chunk))
        chunks = _segments(dur, seizures, args.margin_sec, n_chunks, args.chunk_sec, np.random.default_rng([args.seed, k]))
        n_int = 0
        for a, b in chunks:
            x = _read_segment(raw, picks, a, b, args.fs, pad, bipolar, avg_ref)
            w, keep, rej = _windowize(x, win, args.ptp_uv, args.flat_uv)
            n_rej["interictal"] += rej
            xs.append(w); ys.append(np.zeros(len(w), np.int8)); subj.append(np.full(len(w), subj_names.index(s), np.int16))
            fidx.append(np.full(len(w), fi, np.int16)); t0s.append((a + keep * args.win_sec).astype(np.float32))
            n_int += len(w)
        log.info("[%3d/%d] %-18s %5.0f s, %d seizures | ictal %4d | interictal %4d (%d chunks)",
                 k + 1, len(records), rel, dur, len(seizures), n_ict, n_int, len(chunks))
    X = np.concatenate(xs, 0); Y = np.concatenate(ys); S = np.concatenate(subj); F = np.concatenate(fidx); T0 = np.concatenate(t0s)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.create_dataset("x", data=X, chunks=(64, X.shape[1], X.shape[2]), compression="lzf")
        f.create_dataset("y", data=Y); f.create_dataset("subject", data=S)
        f.create_dataset("file", data=F); f.create_dataset("t0", data=T0)
        f.attrs["dataset"] = args.dataset; f.attrs["fs"] = args.fs; f.attrs["units"] = "uV"
        f.attrs["ch_names"] = np.array(ch_names, dtype=object)
        f.attrs["electrodes"] = np.array(electrodes, dtype=object)
        f.attrs["montage"] = "standard_1020"
        f.attrs["bipolar"] = bool(bipolar)
        f.attrs["pairs_a"] = np.array(pairs_a, dtype=np.int64); f.attrs["pairs_b"] = np.array(pairs_b, dtype=np.int64)
        f.attrs["reference"] = "bipolar" if bipolar else "average"
        f.attrs["subject_names"] = np.array(subj_names, dtype=object)
        f.attrs["file_names"] = np.array(file_names, dtype=object)
        f.attrs["filter"] = "1-45 Hz"; f.attrs["margin_sec"] = args.margin_sec
        f.attrs["ptp_uv"] = args.ptp_uv; f.attrs["seed"] = args.seed
    per_s = {s: (int(((S == i) & (Y == 1)).sum()), int(((S == i) & (Y == 0)).sum())) for i, s in enumerate(subj_names)}
    log.info("DONE: %d windows (%d ictal, %d interictal) from %d subjects / %d files | rejected %s | "
             "median ch std ictal %.1f uV, interictal %.1f uV -> %s",
             len(X), int((Y == 1).sum()), int((Y == 0).sum()), len(subj_names), len(file_names), n_rej,
             float(np.median(X[Y == 1].std(-1))) if (Y == 1).any() else float("nan"),
             float(np.median(X[Y == 0].std(-1))), out)
    for s, (ni, nn) in per_s.items():
        log.info("  %-6s ictal %4d  interictal %4d", s, ni, nn)


if __name__ == "__main__":
    main()
