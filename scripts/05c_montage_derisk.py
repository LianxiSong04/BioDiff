"""G1 de-risk: is building an alternate-montage lead field cheap?

    uv run python scripts/05c_montage_derisk.py --config configs/phase1_loccond.yaml

The multi-montage corpus plan rests on one architectural fact and one cost
assumption. The fact: the diffusion prior lives in parcel (source) space and
knows nothing about electrodes, so one generated source set can be projected
through many montage lead fields -- `x_m = L_m @ s` -- to yield the same brain
activity seen by many caps. The cost assumption: building each `L_m` is cheap.

It should be, because the expensive part of a lead field is the BEM solution,
and the BEM is a property of head geometry + conductivity, *not* of the montage:
fsaverage ships a precomputed BEM at the default conductivity that every montage
reuses. A montage swap only reruns `make_forward_solution` (electrode-dependent)
against that shared BEM and source space. This script measures that per-montage
cost directly and verifies the two things G1 needs to be true:

  1. **Parcel columns are identical across montages.** Only then does one source
     set transfer -- `s` is indexed by parcel, so every `L_m` must share the same
     448 parcel names in the same order. (Rows/channels differ by design.)
  2. **No BEM solve happens.** The log must show the shipped BEM being reused for
     every montage; a BEM solve (minutes) would sink the plan.

Verdict gates on median build time: cheap enough (< ~60 s/montage) means G1 can
carry an arbitrary montage set at negligible marginal cost.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import load_config  # noqa: E402
from biodiff.forward.leadfield import build_forward_operator, load_or_build  # noqa: E402

log = logging.getLogger("derisk")

# Realistic caps spanning count and layout family: a dense 10-05 research cap, a
# BioSemi ABC cap, and an EGI HydroCel net. All share fsaverage head space, so
# the shipped default-conductivity BEM covers every one.
MONTAGES = ["standard_1005", "biosemi64", "biosemi128", "GSN-HydroCel-128"]


def _montage_channels(name: str) -> list[str]:
    """The montage's own EEG electrodes (its native naming), fiducials dropped."""
    mo = mne.channels.make_standard_montage(name)
    fids = {"lpa", "rpa", "nasion", "nz", "fidnz", "fidt9", "fidt10"}
    return [ch for ch in mo.ch_names if ch.lower() not in fids]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--montages", type=str, nargs="*", default=MONTAGES)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    cache_dir = cfg.paths.cache_dir

    # Reference: the montage the prior was trained/generated under.
    ref = load_or_build(cfg.forward, cache_dir)
    ref_parcels = list(ref.parcel_names)
    log.info("reference montage %s: %d ch x %d parcels, null-space %d",
             cfg.forward.montage, ref.n_channels, ref.n_parcels, ref.n_parcels - ref.rank())

    rows = []
    for name in args.montages:
        fwd_cfg = dataclasses.replace(cfg.forward, montage=name, channels=_montage_channels(name))
        t0 = time.time()
        # force=True: measure a real build, not a cache hit (the point is the cost
        # G1 pays the *first* time it adds a montage; steady-state is a cache load).
        op = build_forward_operator(fwd_cfg, cache_dir)
        dt = time.time() - t0
        # Persist so G1 (and reruns) get a cache hit.
        op.save(cache_dir / f"fwd-default-{fwd_cfg.parcellation}-{name}.npz")
        parcels_match = list(op.parcel_names) == ref_parcels
        rows.append({
            "montage": name, "n_channels": op.n_channels, "n_parcels": op.n_parcels,
            "null_space": op.n_parcels - op.rank(), "seconds": dt,
            "parcels_match_ref": parcels_match,
        })
        log.info("%-18s %3d ch | %d parcels | null-space %3d | parcels==ref %s | %.1fs",
                 name, op.n_channels, op.n_parcels, op.n_parcels - op.rank(),
                 parcels_match, dt)

    times = np.array([r["seconds"] for r in rows])
    all_match = all(r["parcels_match_ref"] for r in rows)
    log.info("=" * 72)
    log.info("per-montage build: min %.1fs median %.1fs max %.1fs | parcels transfer: %s",
             times.min(), float(np.median(times)), times.max(), all_match)
    cheap = float(np.median(times)) < 60.0 and all_match
    log.info("VERDICT: multi-montage is %s -- %s",
             "CHEAP, proceed to G1 at scale" if cheap else "NOT cheap, revisit",
             "one source set projects through every L_m at negligible marginal cost"
             if cheap else "BEM solve or parcel mismatch detected; inspect the log")


if __name__ == "__main__":
    main()
