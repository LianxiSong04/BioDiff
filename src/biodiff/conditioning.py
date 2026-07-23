"""Location conditioning: turning "which parcels are active" into a field the net can read.

This exists for one diagnostic (see `scripts/03b_loccond_eval.py`): the Phase 1
prior generates *diffuse* sources (max/median parcel power 6.3 against the
simulator's 41), yet the same network reconstructs a focal source almost exactly
when handed a noisy one (preserve-test rel_err 0.001). So the network can
represent focality but does not create it from noise. The open question is
whether that is a **location-selection** failure -- with no reason to prefer any
one location, the sampler hedges across all of them and lands on the blurred
average -- or a deeper representational one.

Conditioning on location removes the tie. If focality returns, the deficit was
selection; if it does not, the problem is in the loss geometry or architecture.

Why a soft field rather than a binary mask
------------------------------------------
A hard one-hot indicator invites the network to key on exact bits, and it is a
discontinuous function of position: two neighbouring parcels get maximally
different codes. The graph convolutions propagate smooth fields, so a smooth
input is what they are equipped to use, and "near here" is what location
physically means for a cortical generator that spans several cm^2.

Distances are **geodesic along the cortical graph**, not Euclidean between
centroids. This matters and is the same issue `grow_patch` faces: opposite banks
of a sulcus are a couple of millimetres apart in space but far apart along the
sheet, and they are separate generators. A Euclidean bump would leak across the
sulcal wall and -- worse -- across the midline into the other hemisphere, which
a graph distance forbids outright (the hemispheres are disconnected components,
so their distance is infinite and the bump is exactly zero).
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

log = logging.getLogger(__name__)


def geodesic_distance_mm(adjacency: sparse.csr_matrix, centroids: np.ndarray) -> np.ndarray:
    """Shortest-path distance between parcels along the cortical sheet, in mm.

    Edges are weighted by the Euclidean distance between the centroids they
    join, so a path's length approximates arc length along the surface. Parcels
    in different connected components (i.e. opposite hemispheres) come back as
    `inf`, which is the intended answer rather than a failure.

    448 nodes, so the all-pairs solve is milliseconds and is done once.
    """
    A = sparse.csr_matrix(adjacency, dtype=bool)
    A = ((A + A.T) > 0).astype(np.float64)
    src, dst = A.nonzero()
    w = np.linalg.norm(centroids[src] - centroids[dst], axis=1) * 1000.0  # m -> mm
    W = sparse.csr_matrix((w, (src, dst)), shape=A.shape)
    return dijkstra(W, directed=False)


def bump_kernel(
    adjacency: sparse.csr_matrix, centroids: np.ndarray, sigma_geo_mm: float
) -> np.ndarray:
    """`(P, P)` Gaussian of geodesic distance: `exp(-d^2 / 2 sigma^2)`.

    Row `p` is the conditioning field produced by a single active parcel `p`.
    Unreachable pairs have `d = inf` and so contribute exactly 0.
    """
    d = geodesic_distance_mm(adjacency, centroids)
    with np.errstate(over="ignore"):
        k = np.exp(-(d**2) / (2.0 * sigma_geo_mm**2))
    return np.nan_to_num(k, nan=0.0, posinf=0.0).astype(np.float32)


class LocationConditioner:
    """Builds the `(B, P)` location field from a `(B, P)` active-parcel mask.

    The field is the **max** over the bumps of all active parcels, not their sum.
    A sum would encode patch *size* -- a five-parcel patch would produce a field
    five times taller than a one-parcel patch at its centre -- and size is
    amplitude-adjacent information we are deliberately withholding. The max
    saturates at 1.0 across the patch and decays outward regardless of how many
    parcels are in it, so it carries location and extent but not intensity.
    """

    def __init__(
        self,
        adjacency: sparse.csr_matrix,
        centroids: np.ndarray,
        sigma_geo_mm: float,
        device: str | torch.device = "cpu",
    ) -> None:
        self.sigma_geo_mm = sigma_geo_mm
        self.bump = torch.from_numpy(bump_kernel(adjacency, centroids, sigma_geo_mm)).to(device)
        self.n_parcels = self.bump.shape[0]

    def to(self, device) -> "LocationConditioner":
        self.bump = self.bump.to(device)
        return self

    def __call__(self, mask: torch.Tensor) -> torch.Tensor:
        """mask: (B, P) bool/float -> field: (B, P) float in [0, 1]."""
        if mask.shape[-1] != self.n_parcels:
            raise ValueError(f"expected {self.n_parcels} parcels, got {mask.shape[-1]}")
        m = mask.to(self.bump.dtype).to(self.bump.device)
        # (B, 1, P_active) * (1, P, P_active) -> max over the active axis.
        return (m[:, None, :] * self.bump[None]).amax(dim=-1)

    def field_for_parcels(
        self, parcels: list[int] | np.ndarray, batch: int = 1, device=None
    ) -> torch.Tensor:
        """Convenience: the field produced by an explicit set of parcel indices."""
        mask = torch.zeros(1, self.n_parcels, device=self.bump.device)
        mask[0, list(parcels)] = 1.0
        f = self(mask).expand(batch, -1)
        return f if device is None else f.to(device)


def build_conditioner(cfg, fwd, device: str = "cuda") -> "LocationConditioner | None":
    """The conditioner implied by a config, or None if the run is unconditional."""
    if cfg.condition.kind == "none":
        return None
    return LocationConditioner(
        fwd.adjacency, fwd.centroids, cfg.condition.sigma_geo_mm, device=device
    )


def batch_condition(
    batch: dict,
    conditioner: "LocationConditioner | None",
    cfg,
    s_norm: torch.Tensor,
    generator: torch.Generator | None = None,
    dropout: float | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Build `(cond, cond_valid)` for one training batch.

    `s_norm` is the (already device-resident, already normalized) source batch;
    it is needed because the ignition test is a property of the signal, not of
    the label.
    """
    if conditioner is None:
        return None, None

    cc = cfg.condition
    mask = batch["active_mask"].to(s_norm.device)
    if cc.use_effective_mask:
        mask = effective_active_mask_torch(s_norm, mask, cc.ignition_factor)

    if cc.encoding == "binary":
        cond = mask.to(s_norm.dtype)
    elif cc.encoding == "soft_field":
        cond = conditioner(mask).to(s_norm.dtype)
    else:
        raise ValueError(f"unknown cond encoding {cc.encoding!r}")

    p = cc.dropout if dropout is None else dropout
    if p <= 0:
        return cond, None
    keep = (
        torch.rand(cond.shape[0], device=cond.device, generator=generator) >= p
    ).to(cond.dtype)
    return cond, keep


def effective_active_mask_torch(
    s: torch.Tensor, active_mask: torch.Tensor, factor: float = 3.0
) -> torch.Tensor:
    """Torch mirror of `evaluation.localization.effective_active_mask`.

    Kept in lockstep with the numpy version deliberately: the conditioning must
    be drawn from parcels that *actually ignited*, not merely intended ones.
    13.5% of designed-active parcels sit at Jansen-Rit's quiescent fixed point
    and emit nothing, and conditioning on those would teach the model that the
    location signal is sometimes pure noise -- confounding a "still diffuse"
    result with a conditioning channel that was never reliable in the first
    place.

    Scale-free: the threshold is relative to the window's own background median,
    so it gives the same answer on normalized or physical units.

    s : (B, P, T);  active_mask : (B, P) bool -> (B, P) bool
    """
    power = (s.double() ** 2).mean(dim=-1)  # (B, P)
    bg = power.masked_fill(active_mask.bool(), float("nan"))
    # `nanquantile(0.5)`, not `nanmedian`: torch's median returns the *lower* of
    # the two middle values on an even count, while numpy's averages them
    # (2.0 vs 2.5 on [1,2,3,4]). The background parcel count is even about half
    # the time, so the two implementations would disagree on the threshold for
    # no reason -- and a threshold that differs between the conditioning path
    # and the scoring path is exactly the silent drift this function exists to
    # prevent. The 3x factor happens to absorb the difference on most data,
    # which makes it worse, not better: it would surface rarely and look random.
    thresh = torch.nanquantile(bg, 0.5, dim=-1, keepdim=True) * factor
    return active_mask.bool() & (power > thresh)
