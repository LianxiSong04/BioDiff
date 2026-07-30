"""G3 downstream data: fresh simulated, labeled, single-patch windows.

    uv run python scripts/08_make_downstream.py --n 7000 --montage biosemi128

The downstream tasks must be evaluated on data the FM never saw in pretraining,
with unambiguous labels. Simulating with exactly one active patch per window
(n_active = 1) gives both:

  * spatial label  -- the lobe x hemisphere of the patch (from the seed parcel).
    The label lives in the scalp topography, so this is where injected volume
    conduction should pay off.
  * temporal label -- the patch's regime (spike vs seizure). This is a dynamics/
    spectral distinction, largely readable per channel, so physics should not
    specially help.

One simulated set serves both tasks. Sources are projected through the chosen
montage's lead field with the validated measurement-noise model, exactly as the
corpus was, so the only difference from pretraining is the (held-out) content.
An optional OOD copy of the test split is projected through the `mismatch` head
model (perturbed skull conductivity + electrode jitter).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import load_config  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.projection import make_pairs  # noqa: E402
from biodiff.simulate.dataset import simulate_dataset  # noqa: E402

log = logging.getLogger("mkds")

# Desikan-Killiany base region -> lobe. Covers every base in the aparc_sub names.
LOBE = {
    "frontal": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
                "precentral", "paracentral", "frontalpole", "rostralanteriorcingulate",
                "caudalanteriorcingulate"],
    "parietal": ["superiorparietal", "inferiorparietal", "supramarginal", "postcentral",
                 "precuneus", "posteriorcingulate", "isthmuscingulate"],
    "temporal": ["superiortemporal", "middletemporal", "inferiortemporal", "bankssts", "fusiform",
                 "transversetemporal", "entorhinal", "temporalpole", "parahippocampal"],
    "occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
    "insula": ["insula"],
}
BASE_TO_LOBE = {base: lobe for lobe, bases in LOBE.items() for base in bases}
LOBES = list(LOBE)


def _mchans(name: str, ref: str) -> list[str] | None:
    if name == ref:
        return None
    import mne
    mo = mne.channels.make_standard_montage(name)
    fids = {"lpa", "rpa", "nasion", "nz", "fidnz", "fidt9", "fidt10"}
    return [ch for ch in mo.ch_names if ch.lower() not in fids]


def _region_label(parcel_name: str) -> tuple[int, int]:
    """(lobe_idx, hemi_idx) from a parcel name like 'superiorfrontal_3-lh'."""
    body, hemi = parcel_name.rsplit("-", 1)
    base = body.rsplit("_", 1)[0]
    return LOBES.index(BASE_TO_LOBE[base]), (0 if hemi == "lh" else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--montage", type=str, default="biosemi128")
    ap.add_argument("--n", type=int, default=7000, help="total windows (split 4:1:2 train:val:test)")
    ap.add_argument("--seed", type=int, default=5000, help="disjoint from corpus/train/test seeds")
    ap.add_argument("--ood", action="store_true", help="also project the test split through the mismatch head model")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    cfg.simulate.n_active_min = 1  # single patch -> unambiguous location + regime
    cfg.simulate.n_active_max = 1

    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=args.montage,
                                            channels=_mchans(args.montage, cfg.forward.montage)),
                        cfg.paths.cache_dir)
    log.info("montage %s: %d channels x %d parcels", args.montage, fwd.n_channels, fwd.n_parcels)

    # --- simulate single-patch sources to a temp file, then project ------
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "src.h5"
        simulate_dataset(cfg, fwd, src_path, args.n, seed=args.seed)
        with h5py.File(src_path, "r") as f:
            s = f["s"][:]
            seed_idx = f["seed_idx"][:]      # (n, max_active), -1 padded
            seed_regime = f["seed_regime"][:]

    parcel_names = list(fwd.parcel_names)
    y_region = np.array([_region_label(parcel_names[si[0]]) for si in seed_idx])  # (n, 2): lobe, hemi
    y_lobehemi = y_region[:, 0] * 2 + y_region[:, 1]                              # 10-class spatial label
    y_regime = seed_regime[:, 0].astype(np.int64)                                # spike=0 seizure=1

    rng = np.random.default_rng(args.seed + 1)
    x = make_pairs(fwd, s, cfg.noise, rng)["x"].astype(np.float32)

    # deterministic 4:1:2 split
    n = args.n
    perm = np.random.default_rng(args.seed + 2).permutation(n)
    n_tr, n_va = int(n * 4 / 7), int(n * 1 / 7)
    split = np.empty(n, dtype=np.int8)
    split[perm[:n_tr]] = 0
    split[perm[n_tr:n_tr + n_va]] = 1
    split[perm[n_tr + n_va:]] = 2

    out = Path(args.out) if args.out else cfg.paths.data_dir / f"downstream_{args.montage}.h5"
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as h5:
        h5.attrs["montage"] = args.montage
        h5.attrs["ch_names"] = np.array(fwd.ch_names, dtype=object)
        h5.attrs["fs"] = cfg.simulate.fs
        h5.attrs["lobe_names"] = np.array(LOBES, dtype=object)
        h5.attrs["region_class_names"] = np.array([f"{lo}-{h}" for lo in LOBES for h in ("lh", "rh")], dtype=object)
        h5.attrs["regime_names"] = np.array(["spike", "seizure"], dtype=object)
        h5.attrs["seed"] = args.seed
        h5.create_dataset("x", data=x, compression="lzf")
        h5.create_dataset("y_region", data=y_lobehemi.astype(np.int64))
        h5.create_dataset("y_regime", data=y_regime)
        h5.create_dataset("seed_parcel", data=seed_idx[:, 0].astype(np.int64))
        h5.create_dataset("split", data=split)
        if args.ood:
            ood_fwd = load_or_build(dataclasses.replace(cfg.forward, montage=args.montage, variant="mismatch",
                                                        channels=_mchans(args.montage, cfg.forward.montage)),
                                    cfg.paths.cache_dir)
            test = split == 2
            x_ood = make_pairs(ood_fwd, s[test], cfg.noise, np.random.default_rng(args.seed + 3))["x"].astype(np.float32)
            h5.create_dataset("x_ood_test", data=x_ood, compression="lzf")
            h5.attrs["ood_variant"] = "mismatch"
            log.info("OOD test split projected through mismatch head model: %d windows", int(test.sum()))

    # label balance report
    rc = np.bincount(y_lobehemi, minlength=2 * len(LOBES))
    log.info("wrote %s | %d windows (%d/%d/%d tr/va/te)", out, n, n_tr, n_va, n - n_tr - n_va)
    log.info("region classes (lobe x hemi): %s", dict(zip(h5_region_names(LOBES), rc.tolist())))
    log.info("regime: spike %d, seizure %d", int((y_regime == 0).sum()), int((y_regime == 1).sum()))


def h5_region_names(lobes):
    return [f"{lo}-{h}" for lo in lobes for h in ("lh", "rh")]


if __name__ == "__main__":
    main()
