"""Diffusion posterior sampling: source imaging by putting `L` in the denoising loop.

This is the inverse direction of the core loop. The prior `p(s)` is trained once
on simulated sources and never sees scalp data; here we condition it on a
measured `x` by adding a likelihood-gradient term at every denoising step:

    grad_s log p(x | s) = (1 / sigma_meas^2) * L^T (x - L @ s)

The same fixed operator that generates scalp EEG in the forward direction serves
as the measurement operator in the reverse one. Nothing is retrained to invert.

The DPS approximation
---------------------
`p(x | s_t)` is intractable at noise level `sigma_t` -- the likelihood is only
defined for a *clean* source. DPS (Chung et al., 2023) approximates it by
plugging in the denoiser's posterior-mean estimate,
`p(x | s_t) ~= p(x | s_hat_0(s_t))`, and differentiating **through the
denoiser**. That chain rule matters: `d(s_hat_0)/d(s_t)` is what converts "this
source patch would explain the data better" into a correction on the current
noisy iterate. Dropping it (see `backprop_through_denoiser=False`) leaves a
cheaper heuristic that ignores how the prior would reshape the correction, and
is provided only for comparison.
"""

from __future__ import annotations

import logging

import torch

from biodiff.config import DPSConfig, DiffusionConfig
from biodiff.forward.leadfield import ForwardOperator
from biodiff.models.diffusion import EDMDenoiser, Normalizer, karras_sigmas
from biodiff.projection import _NAM_TO_UV

log = logging.getLogger(__name__)


def leadfield_for_normalized_sources(
    fwd: ForwardOperator, normalizer: Normalizer, device, dtype=torch.float32
) -> torch.Tensor:
    """The lead field expressed in the units the model actually works in.

    The denoiser lives in normalized source units (`s_norm = s_nAm / scale`),
    while `x` is in microvolts. Folding both conversions into one matrix means
    `x_uV = L_norm @ s_norm` holds exactly, and no stray unit factor can drift
    into the likelihood gradient -- which would silently rescale the guidance
    strength and look like a badly-tuned `zeta` rather than a bug.

    This is only well-defined because the normalizer is a single global scalar:
    `L @ (scale * s_norm) == scale * (L @ s_norm)`.
    """
    L = fwd.L * _NAM_TO_UV * normalizer.scale
    return torch.tensor(L, device=device, dtype=dtype)


def estimate_measurement_sigma(x: torch.Tensor, snr_db: float = 10.0) -> float:
    """Fallback noise level when the true one is unknown, from an assumed SNR."""
    rms = float(torch.sqrt((x**2).mean()))
    return rms * 10.0 ** (-snr_db / 20.0)


@torch.no_grad()
def _edm_step(
    s: torch.Tensor,
    s_hat0: torch.Tensor,
    sigma_cur: torch.Tensor,
    sigma_next: torch.Tensor,
) -> torch.Tensor:
    """One Euler step of the probability-flow ODE, reusing a precomputed denoise.

    First-order rather than the Heun step used for unconditional sampling: the
    guidance term already needs a denoiser call plus a backward pass per step,
    and Heun would double that for a correction that the likelihood term
    immediately perturbs anyway.
    """
    d = (s - s_hat0) / sigma_cur
    return s + (sigma_next - sigma_cur) * d


def dps_sample(
    denoiser: EDMDenoiser,
    fwd: ForwardOperator,
    normalizer: Normalizer,
    x_obs: torch.Tensor,
    dps_cfg: DPSConfig,
    diff_cfg: DiffusionConfig,
    generator: torch.Generator | None = None,
    backprop_through_denoiser: bool = True,
    return_trace: bool = False,
) -> dict:
    """Sample `s ~ p(s | x)` for a batch of observed scalp windows.

    Parameters
    ----------
    x_obs : (B, n_channels, n_times) in microvolts.

    Returns
    -------
    dict with `s` (B, n_parcels, n_times) in **nA*m**, plus diagnostics.
    """
    device = x_obs.device
    B, n_ch, n_t = x_obs.shape
    if n_ch != fwd.n_channels:
        raise ValueError(f"expected {fwd.n_channels} channels, got {n_ch}")

    L = leadfield_for_normalized_sources(fwd, normalizer, device)
    sigmas = karras_sigmas(diff_cfg, dps_cfg.num_steps, device)

    sigma_meas = dps_cfg.sigma_measurement
    if sigma_meas is None:
        sigma_meas = estimate_measurement_sigma(x_obs)

    s = torch.randn(
        (B, fwd.n_parcels, n_t), device=device, generator=generator
    ) * sigmas[0]

    trace: list[dict] = []
    for i in range(dps_cfg.num_steps):
        sig_cur, sig_next = sigmas[i], sigmas[i + 1]
        sig_b = sig_cur.expand(B)

        if backprop_through_denoiser:
            # PERF: measured >8 s per step at batch 8, versus ~1.7 s for a
            # comparable training step -- a 48-window / 128-step run took over
            # two hours. Reasons, in order of size:
            #   1. This runs in fp32. Training wraps its step in bf16 autocast;
            #      nothing here does, so every matmul gives up the tensor-core
            #      path. This is most of the gap.
            #   2. Every parameter still has `requires_grad=True`, so autograd
            #      walks the whole parameter graph even though only
            #      d(loss)/d(s_in) is used. Freezing the denoiser's parameters
            #      for the duration of sampling would trim it further.
            #   3. Gradient checkpointing is active (it must be -- see
            #      ScoreNet._run), so blocks are recomputed in backward.
            # Left in fp32 deliberately for now: correctness was the Phase 1
            # question, and the guidance gradient's precision is not something
            # to trade away before the prior itself works. Fix (1) and (2)
            # before scaling the evaluation up.
            with torch.enable_grad():
                s_in = s.detach().requires_grad_(True)
                s_hat0 = denoiser(s_in, sig_b)
                x_pred = torch.einsum("cp,bpt->bct", L, s_hat0)
                resid = x_obs - x_pred
                # Sum over the batch: samples are independent, so the gradient
                # w.r.t. each s_in[b] only sees its own residual anyway, and one
                # backward pass serves the whole batch.
                loss = (resid**2).sum()
                grad = torch.autograd.grad(loss, s_in)[0]
            s_hat0 = s_hat0.detach()
        else:
            with torch.no_grad():
                s_hat0 = denoiser(s, sig_b)
                x_pred = torch.einsum("cp,bpt->bct", L, s_hat0)
                resid = x_obs - x_pred
                # L^T (x - L s_hat0), lifted straight back to source space.
                grad = -2.0 * torch.einsum("cp,bct->bpt", L, resid)

        with torch.no_grad():
            s_next = _edm_step(s, s_hat0, sig_cur, sig_next)

            # DPS normalizes the step by the residual norm, per sample. This is
            # what keeps guidance stable across the trajectory: early on the
            # residual is huge (the iterate is nearly pure noise) and an
            # unnormalized gradient would blow the sample apart; late on it is
            # tiny and a fixed step would stall.
            #
            # No division by sigma_measurement here, deliberately. Chung et al.
            # define zeta_i = zeta'/||resid||, so zeta_i * grad||r||^2 =
            # 2*zeta' * grad||r|| -- the measurement noise level is already
            # absorbed into zeta', and dividing again double-counts it.
            # `sigma_meas` is retained for reporting only.
            #
            # zeta is set by measurement, not by the back-of-envelope. Bounding
            # the update as ~2*zeta*||L_norm||_op (=14.6 here) predicts that
            # zeta=1 takes steps of ~29 against a source of O(1) and destroys
            # the sample. That prediction is wrong: it ignores the denoiser
            # Jacobian d(s_hat_0)/d(s_t), which the gradient passes through and
            # which is far below 1 at high sigma. Measured over zeta in
            # [0.001, 1], the relative data residual falls monotonically from
            # 1.30 to 0.344 -- and 0.344 is the noise floor at these SNRs, so
            # zeta=1 is fitting the data as well as the noise permits.
            rnorm = resid.reshape(B, -1).norm(dim=1).clamp_min(1e-12)
            step = dps_cfg.zeta / rnorm
            s = s_next - step[:, None, None] * grad

        if return_trace and (i % max(1, dps_cfg.num_steps // 16) == 0):
            trace.append(
                {
                    "step": i,
                    "sigma": float(sig_cur),
                    "residual_rms": float(torch.sqrt((resid**2).mean())),
                }
            )

    with torch.no_grad():
        s_final = s
        x_fit = torch.einsum("cp,bpt->bct", L, s_final)
        resid_rms = float(torch.sqrt(((x_obs - x_fit) ** 2).mean()))
        data_rms = float(torch.sqrt((x_obs**2).mean()))

    return {
        "s": normalizer.inverse(s_final),  # -> nA*m
        "x_fit": x_fit,
        "residual_rms_uV": resid_rms,
        "relative_residual": resid_rms / max(data_rms, 1e-12),
        "sigma_measurement": sigma_meas,
        "trace": trace,
    }


def posterior_samples(
    denoiser: EDMDenoiser,
    fwd: ForwardOperator,
    normalizer: Normalizer,
    x_obs: torch.Tensor,
    dps_cfg: DPSConfig,
    diff_cfg: DiffusionConfig,
    n_samples: int | None = None,
    seed: int = 0,
    **kwargs,
) -> dict:
    """Draw several posterior samples for a *single* observation.

    Returns `s` of shape (n_samples, n_parcels, n_times) plus the per-parcel
    posterior spread. The spread is the point of doing this generatively: a
    linear inverse returns one map with no notion of its own uncertainty,
    whereas 385 of this operator's 448 source dimensions are in its null space
    and genuinely unconstrained by the data. A calibrated posterior can say so.
    """
    if x_obs.ndim == 2:
        x_obs = x_obs[None]
    if x_obs.shape[0] != 1:
        raise ValueError("posterior_samples expects a single observation")

    n = n_samples or dps_cfg.n_posterior_samples
    gen = torch.Generator(device=x_obs.device)
    gen.manual_seed(seed)

    out = dps_sample(
        denoiser, fwd, normalizer,
        x_obs.expand(n, -1, -1).contiguous(),
        dps_cfg, diff_cfg, generator=gen, **kwargs,
    )
    s = out["s"]  # (n, P, T)
    power = (s**2).mean(dim=-1)  # (n, P) per-parcel power
    out["s_mean"] = s.mean(dim=0)
    out["parcel_power_mean"] = power.mean(dim=0)
    out["parcel_power_std"] = power.std(dim=0)
    return out
