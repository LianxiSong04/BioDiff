"""Classical linear inverse solvers, as comparators for DPS.

Without these, "DPS localizes the source" is an unfalsifiable claim. Minimum-norm
and sLORETA are the standard reference points in EEG source imaging, they are
cheap, and they are what a reviewer will ask about first.

Both are linear: `s_hat = M @ x` for a kernel `M` that depends only on `L`, a
noise model, and a regularization constant. That is exactly their limitation --
the kernel is fixed before the data arrives, so no amount of structure in `x`
changes how the estimate is formed. They also return a single point estimate
with no notion of its own uncertainty, which is the specific gap the generative
posterior is meant to fill.
"""

from __future__ import annotations

import logging

import numpy as np

from biodiff.forward.leadfield import ForwardOperator
from biodiff.projection import _NAM_TO_UV

log = logging.getLogger(__name__)


def _regularized_gram(L: np.ndarray, snr: float) -> tuple[np.ndarray, float]:
    """`(L L^T + lam I)^-1` with lam set from an assumed SNR.

    The standard choice: `lam = trace(L L^T) / (n_channels * snr^2)`, i.e. the
    regularizer matches the expected noise power. This is the single most
    consequential knob in a linear inverse -- too small and the estimate chases
    noise through the operator's near-null directions, too large and everything
    collapses toward the few best-observed parcels.
    """
    G = L @ L.T
    lam = np.trace(G) / (L.shape[0] * max(snr, 1e-6) ** 2)
    return np.linalg.inv(G + lam * np.eye(L.shape[0])), lam


def mne_kernel(fwd: ForwardOperator, snr: float = 3.0) -> np.ndarray:
    """Minimum-norm estimate kernel, mapping microvolts -> nA*m.

    `s_hat = L^T (L L^T + lam I)^-1 x`: of all sources consistent with the data,
    pick the one with least total power. That bias is why MNE is famously
    superficial -- deep sources need more current to produce the same scalp
    field, so the least-power explanation prefers to put activity on the
    surface.
    """
    L = fwd.L * _NAM_TO_UV  # so the kernel consumes uV and returns nA*m
    Ginv, lam = _regularized_gram(L, snr)
    return L.T @ Ginv


def sloreta_kernel(fwd: ForwardOperator, snr: float = 3.0) -> np.ndarray:
    """sLORETA kernel: MNE standardized by the resolution matrix diagonal.

    Dividing each parcel's MNE estimate by its own resolution-matrix variance
    corrects the depth bias, giving zero localization error for a single point
    source in the noiseless case. It does not make the estimate focal -- sLORETA
    maps are famously smooth -- but it puts the peak in the right place, which
    is what localization metrics score.
    """
    L = fwd.L * _NAM_TO_UV
    Ginv, _ = _regularized_gram(L, snr)
    M = L.T @ Ginv  # (n_parcels, n_channels)
    # Resolution matrix diagonal: S_pp = (M L)_pp, the variance of parcel p's
    # estimate under the assumed noise model.
    S_diag = np.einsum("pc,cp->p", M, L)
    return M / np.sqrt(np.maximum(S_diag, 1e-30))[:, None]


def apply_kernel(kernel: np.ndarray, x_uV: np.ndarray) -> np.ndarray:
    """Apply a linear inverse kernel. `x_uV`: (..., n_channels, n_times)."""
    return np.einsum("pc,...ct->...pt", kernel, x_uV)


def solve_mne(fwd: ForwardOperator, x_uV: np.ndarray, snr: float = 3.0) -> np.ndarray:
    return apply_kernel(mne_kernel(fwd, snr), x_uV)


def solve_sloreta(fwd: ForwardOperator, x_uV: np.ndarray, snr: float = 3.0) -> np.ndarray:
    return apply_kernel(sloreta_kernel(fwd, snr), x_uV)
