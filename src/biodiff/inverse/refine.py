"""Range-null refinement of the source prior (Phase 3 Stage 2).

Stage 0 established the obstruction: the null space of the lead field is never
observed at the scalp, so no amount of real data can teach the prior about it
(Tachella/Chen/Davies, JMLR 2023). Refining the prior on real EEG therefore has
to be *scoped*: learn the observable (row-space) component from data, and hold
the unobservable (null-space) component fixed at whatever the base prior --
trained on simulation -- already believes.

This module carries the two pieces that scoping needs:

  * `row_space_projector` -- the orthogonal projector `P_obs` onto the operator's
    row space, so a source splits as `s = P_obs s + (I - P_obs) s`. `P_obs s` is
    what any measurement can constrain; the remainder is dark.
  * `range_null_targets` -- the M-step target construction. Observable component
    from the posterior sample (data-informed), null component from a base-regime
    pool (prior-anchored). Fine-tuning on this mixture moves the prior toward the
    target distribution *only where the data can see*, and provably cannot drift
    in the dark -- which is the safeguard the naive "retrain on posterior
    samples" loop lacks, and where model collapse otherwise accumulates.

The projector is a dense (P, P) matrix. P=448 here, so this is cheap; at larger
P one would keep the rank-r basis `V_r` and apply `V_r (V_r^T s)` instead.
"""

from __future__ import annotations

import numpy as np
import torch


def row_space_projector(L: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, int]:
    """`P_obs = V_r^T V_r`, the projector onto L's row space, plus its rank.

    Identical construction to `scripts/11_phase3_feasibility.py`; kept here so
    the refinement path does not import a script. For an operator *ensemble*,
    pass the vertically-stacked lead fields -- the row space of the stack is the
    union row space, which is the subspace operator diversity actually restores.
    """
    _, S, Vh = np.linalg.svd(L, full_matrices=False)
    rank = int((S > S[0] * tol).sum())
    Vr = Vh[:rank]
    return (Vr.T @ Vr).astype(np.float64), rank


def row_space_basis(L: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis `V_r` (rank, P) of L's row space.

    Rows are the observable directions themselves, so `V_r @ s` gives the source's
    coordinates in the observable subspace -- used to read off *per-direction*
    power and check that a refined prior matches the target's observable
    structure, not merely its total observable energy.
    """
    _, S, Vh = np.linalg.svd(L, full_matrices=False)
    rank = int((S > S[0] * tol).sum())
    return Vh[:rank].astype(np.float64)


def as_projector_tensor(P: np.ndarray, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(P, device=device, dtype=dtype)


def split_obs_dark(s: torch.Tensor, P_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose sources into (observable, dark) along the parcel axis.

    `s` : (..., P, T);  `P_obs` : (P, P).  Returns two tensors of the same shape,
    summing back to `s` up to floating point.
    """
    obs = torch.einsum("pq,...qt->...pt", P_obs, s)
    return obs, s - obs


def subspace_rms(s: torch.Tensor, P_obs: torch.Tensor, dark: bool = False) -> torch.Tensor:
    """RMS of the (observable | dark) component of `s`, over parcels+time.

    Per-window scalar (shape (...,)). Used both to report how much source
    variance lives in each subspace and to normalize subspace errors.
    """
    o, d = split_obs_dark(s, P_obs)
    comp = d if dark else o
    return comp.pow(2).mean(dim=(-2, -1)).sqrt()


def range_null_targets(
    s_post: torch.Tensor,
    s_base: torch.Tensor,
    P_obs: torch.Tensor,
) -> torch.Tensor:
    """The range-null M-step target: observable from data, null from the base pool.

    `s_post` : (B, P, T) posterior samples for target-domain scalp (data-informed).
    `s_base` : (B, P, T) windows from the base-regime pool (the prior's own null
        belief; any B' >= B works, we take the first B).
    `P_obs`  : (P, P) row-space projector.

    Returns (B, P, T): `P_obs s_post + (I - P_obs) s_base`. All in nA*m; the caller
    normalizes before feeding EDM.
    """
    if s_base.shape[0] < s_post.shape[0]:
        raise ValueError("need at least as many base-pool windows as posterior samples")
    obs, _ = split_obs_dark(s_post, P_obs)
    _, dark = split_obs_dark(s_base[: s_post.shape[0]], P_obs)
    return obs + dark
