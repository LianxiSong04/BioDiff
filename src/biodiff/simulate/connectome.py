"""Structural connectivity and conduction delays over the cortical parcellation.

The neural mass model needs a connectome to couple parcels. No real
diffusion-MRI connectome exists at `aparc_sub` resolution on the fsaverage
template, so this builds a geometric surrogate with the two features that
dominate real cortico-cortical connectivity:

1. **Distance decay.** Connection density between cortical patches falls off
   roughly exponentially with separation.
2. **Homotopic links.** Mirrored parcels across hemispheres are unusually
   strongly connected via the corpus callosum -- the single most prominent
   off-diagonal feature of real connectomes, and not something distance decay
   captures (mirror parcels are far apart in Euclidean terms).

This is deliberately a stand-in. It gives the prior physically plausible
spatiotemporal structure to learn, but the connectome is *not* the object under
study in Phase 1 -- the lead field is. Substituting a real tractography
connectome is a self-contained upgrade that touches only this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from biodiff.config import ConnectomeConfig

log = logging.getLogger(__name__)


@dataclass
class Connectome:
    """Structural connectivity and delays between parcels.

    Attributes
    ----------
    W : (n, n) float64
        Row-normalized connection weights. `W[i, j]` is the influence of parcel
        `j` on parcel `i`. Rows sum to 1 (for parcels with any input), so the
        global coupling constant in the NMM has the same meaning regardless of
        how many neighbours a parcel happens to have.
    delay_steps : (n, n) int32
        Conduction delay from `j` to `i`, in integration steps.
    names : list[str]
    """

    W: np.ndarray
    delay_steps: np.ndarray
    names: list[str]

    @property
    def n(self) -> int:
        return self.W.shape[0]

    @property
    def max_delay_steps(self) -> int:
        return int(self.delay_steps.max())

    def summary(self) -> str:
        nz = self.W > 0
        deg = nz.sum(axis=1)
        d = self.delay_steps[nz]
        return (
            f"Connectome: {self.n} parcels, {int(nz.sum())} directed edges\n"
            f"  in-degree: min={deg.min()} median={int(np.median(deg))} max={deg.max()}\n"
            f"  delay (steps): min={d.min()} median={int(np.median(d))} max={d.max()}"
        )


def _homotopic_pairs(names: list[str]) -> list[tuple[int, int]]:
    """Match `<base>-lh` to `<base>-rh`.

    Not every parcel has a mirror -- `aparc_sub` subdivides each hemisphere
    independently, so the two hemispheres end up with slightly different parcel
    counts (225 vs 223) and ~213 of 448 parcels pair up. Unmatched parcels
    simply get no callosal link.
    """
    index: dict[str, dict[str, int]] = {}
    for i, name in enumerate(names):
        if "-" not in name:
            continue
        base, hemi = name.rsplit("-", 1)
        index.setdefault(base, {})[hemi] = i
    pairs = [
        (d["lh"], d["rh"]) for d in index.values() if "lh" in d and "rh" in d
    ]
    return pairs


def build_connectome(
    centroids: np.ndarray,
    names: list[str],
    cfg: ConnectomeConfig,
) -> Connectome:
    """Build structural connectivity from parcel geometry.

    Parameters
    ----------
    centroids : (n, 3) in metres
    names : parcel names, used to find homotopic pairs
    """
    n = len(names)
    if centroids.shape != (n, 3):
        raise ValueError(f"centroids {centroids.shape} inconsistent with {n} names")

    dist_mm = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1) * 1000.0

    # --- local, distance-decaying connectivity -------------------------------
    W = np.exp(-dist_mm / cfg.decay_mm)
    W[dist_mm > cfg.cutoff_mm] = 0.0
    np.fill_diagonal(W, cfg.self_connection)

    # Path length for delays. Local connections follow the straight line; the
    # callosal detour is applied below only to the homotopic edges we add.
    path_mm = dist_mm.copy()

    # --- homotopic connections ----------------------------------------------
    pairs = _homotopic_pairs(names)
    for i, j in pairs:
        W[i, j] = W[j, i] = cfg.homotopic_weight
        detour = dist_mm[i, j] * cfg.callosal_detour
        path_mm[i, j] = path_mm[j, i] = detour
    log.info("connectome: %d homotopic pairs out of %d parcels", len(pairs), n)

    # --- normalize -----------------------------------------------------------
    # Row-normalizing decouples the global coupling constant from parcel degree.
    # Without it a parcel in a densely-tiled region would receive several times
    # the drive of one in a sparsely-tiled region purely as an artefact of how
    # the atlas was subdivided.
    row_sum = W.sum(axis=1, keepdims=True)
    W = np.divide(W, row_sum, out=np.zeros_like(W), where=row_sum > 0)

    isolated = int((row_sum.squeeze() == 0).sum())
    if isolated:
        log.warning("%d parcels receive no structural input", isolated)

    # --- delays --------------------------------------------------------------
    delay_ms = path_mm / (cfg.conduction_speed_m_s * 1000.0) * 1000.0  # mm / (mm/s) -> s -> ms
    delay_ms = np.clip(delay_ms, 0.0, cfg.max_delay_ms)

    return Connectome(W=W, delay_steps=delay_ms, names=list(names))


def discretize_delays(conn: Connectome, dt_ms: float) -> Connectome:
    """Convert delays from milliseconds to integer integration steps.

    Kept separate from `build_connectome` so the connectome itself is
    independent of the integrator's step size.
    """
    steps = np.rint(conn.delay_steps / dt_ms).astype(np.int32)
    steps = np.maximum(steps, 0)
    return Connectome(W=conn.W, delay_steps=steps, names=conn.names)


def grow_patch(
    adjacency: sparse.csr_matrix,
    seed: int,
    hops: int,
) -> np.ndarray:
    """Return the parcel indices within `hops` graph steps of `seed`.

    Used to turn a seed parcel into a spatially extended source patch. A
    breadth-first expansion on the cortical adjacency graph keeps the patch
    anatomically contiguous, which a Euclidean ball around the centroid would
    not -- opposite banks of a sulcus are millimetres apart in space but far
    apart along the cortical sheet, and they project to the scalp very
    differently.
    """
    frontier = {int(seed)}
    seen = {int(seed)}
    for _ in range(hops):
        nxt: set[int] = set()
        for node in frontier:
            nxt.update(adjacency.indices[adjacency.indptr[node] : adjacency.indptr[node + 1]].tolist())
        nxt -= seen
        if not nxt:
            break
        seen |= nxt
        frontier = nxt
    return np.array(sorted(seen), dtype=np.int64)
