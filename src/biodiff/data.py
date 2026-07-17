"""Streaming access to the simulated source corpus."""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from biodiff.models.diffusion import Normalizer

log = logging.getLogger(__name__)


class SourceWindows(Dataset):
    """Source windows from an HDF5 file written by `simulate.dataset`.

    The file handle is opened lazily *per worker* rather than in `__init__`:
    HDF5 handles are not fork/spawn-safe, and sharing one across DataLoader
    workers yields silent data corruption rather than an error.
    """

    def __init__(self, path: str | Path, normalizer: Normalizer | None = None) -> None:
        self.path = Path(path)
        self.normalizer = normalizer
        self._f: h5py.File | None = None
        with h5py.File(self.path, "r") as f:
            self.n = f["s"].shape[0]
            self.n_parcels = f["s"].shape[1]
            self.n_times = f["s"].shape[2]
            self.fs = float(f.attrs["fs"])
            self.parcel_names = [str(x) for x in f.attrs["parcel_names"]]

    def _handle(self) -> h5py.File:
        if self._f is None:
            self._f = h5py.File(self.path, "r")
        return self._f

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        f = self._handle()
        s = torch.from_numpy(f["s"][i].astype(np.float32))
        if self.normalizer is not None:
            s = self.normalizer.forward(s)
        return {
            "s": s,
            "active_mask": torch.from_numpy(f["active_mask"][i].astype(np.bool_)),
            "seed_idx": torch.from_numpy(f["seed_idx"][i].astype(np.int64)),
            "seed_regime": torch.from_numpy(f["seed_regime"][i].astype(np.int64)),
            "index": i,
        }

    def __getstate__(self):
        # Drop the handle when pickled to a worker process.
        state = self.__dict__.copy()
        state["_f"] = None
        return state


def compute_scale(path: str | Path, n_sample: int = 512, seed: int = 0) -> Normalizer:
    """Estimate the global normalization scale from a subsample of the corpus.

    Uses the RMS over *all* parcels and times pooled together, giving
    `sigma_data ~= 1` after scaling. See `Normalizer` for why this is a single
    global scalar and not per-parcel statistics.
    """
    with h5py.File(path, "r") as f:
        n = f["s"].shape[0]
        idx = np.sort(np.random.default_rng(seed).choice(n, size=min(n_sample, n), replace=False))
        # h5py fancy-indexing needs sorted, unique indices.
        chunk = f["s"][idx]
    scale = float(np.sqrt((chunk.astype(np.float64) ** 2).mean()))
    log.info(
        "normalization scale from %d windows: %.4f nA*m (=> sigma_data ~ 1)", len(idx), scale
    )
    return Normalizer(scale=scale)


def make_loader(
    path: str | Path,
    batch_size: int,
    normalizer: Normalizer,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = True,
) -> DataLoader:
    ds = SourceWindows(path, normalizer)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def infinite(loader: DataLoader):
    """Cycle a loader forever, for step-based (rather than epoch-based) training."""
    while True:
        yield from loader
