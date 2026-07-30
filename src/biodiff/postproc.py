"""Post-hoc correction of conditioned generations (generation track, G0 fix).

G0 pinned the conditional generator's one calibrated defect. The peak lands in
the conditioned patch and is tunable onto real via guidance, but the background
haze sits ~24% above real at *every* guidance: location-CFG amplifies
`D_cond - D_uncond` (the located patch), and the background is
location-*independent*, so it cancels in that difference and never moves. A
concentration retrain does not touch it either -- the diffuse marginal is
Bayes-correct at high sigma (the phase2 negative), so more high-sigma training
just reinforces it.

The corpus owns the label, though. The conditioning patch is the ground-truth
source location for every generated window, not an estimate, so the background
is separable without solving any inverse problem: scale off-patch amplitude down
by a single factor that lands the background power distribution on real, leaving
the on-patch peak alone. The membership weight is the *same* soft geodesic field
the model was conditioned on, so the transition is smooth (no spatial
discontinuity at the patch boundary) and the operation is amplitude-only per
parcel -- every parcel's temporal waveform, and hence its spectrum, is preserved
exactly. Only the spatial *mixing weights* at the scalp change, and they change
in the direction that reduces the excess background.
"""

from __future__ import annotations

import numpy as np


def _median_background_power(s: np.ndarray) -> float:
    """Median over windows of the median-parcel power -- the G0 gate's background
    read. The median parcel of ~448 is a far-background one (a handful ignite),
    so this is the haze level, and matching it here keeps the calibration in the
    exact units the gate scores."""
    power = (s.astype(np.float64) ** 2).mean(axis=-1)  # (n_win, P)
    return float(np.median(np.median(power, axis=1)))


def background_alpha(s: np.ndarray, real_bg_power: float) -> float:
    """Off-patch amplitude scale that lands median background power on real.

    The median parcel sits where the geodesic patch field is ~0, so the rescale
    multiplies its amplitude by ~alpha and its power by ~alpha^2. Setting that
    equal to real gives `alpha = sqrt(real_bg / gen_bg)`. First-order because the
    field is not exactly 0 at every background parcel; the caller re-measures
    after applying and can correct, but for a patch of a few parcels in 448 the
    residual is well under the gate tolerance.
    """
    gen_bg = _median_background_power(s)
    return float(np.sqrt(real_bg_power / max(gen_bg, 1e-30)))


def rescale_off_patch(
    s: np.ndarray, patch_field: np.ndarray, alpha: float
) -> np.ndarray:
    """Scale off-patch amplitude by `alpha`, preserving on-patch, smoothly.

    `s`: (n_win, P, T). `patch_field`: (n_win, P) in [0, 1] -- the soft geodesic
    membership the window was conditioned on (1 on the patch, decaying to 0). The
    per-parcel scale is `alpha + (1 - alpha) * field`: exactly 1.0 on the patch
    (peak untouched) and `alpha` far from it (background suppressed), interpolated
    smoothly by the same falloff the model already respects. Amplitude-only and
    constant in time, so no spectrum is reshaped.
    """
    if patch_field.shape != s.shape[:2]:
        raise ValueError(f"patch_field {patch_field.shape} must be (n_win, P) = {s.shape[:2]}")
    # alpha < 1 is the intended regime (background too high), but alpha marginally
    # above 1 is legitimate (background already at/below real); only reject values
    # that betray a units bug or would flip a parcel's sign.
    if not 0.0 < alpha < 5.0:
        raise ValueError(f"alpha must be in (0, 5), got {alpha}")
    scale = (alpha + (1.0 - alpha) * patch_field.astype(np.float64))[:, :, None]
    return (s.astype(np.float64) * scale).astype(s.dtype, copy=False)
