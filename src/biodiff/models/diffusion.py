"""EDM-style diffusion (Karras et al., 2022) over cortical source windows.

Follows the EDM formulation rather than DDPM's discrete beta schedule for two
reasons that matter downstream:

1. It parameterizes the model as a *denoiser* `D(x; sigma)` at a continuous
   noise level, from which the score is `(D(x; sigma) - x) / sigma^2`. Diffusion
   posterior sampling needs exactly this: an explicit estimate of the clean
   source `s_hat` at every step, to push through the lead field and compare to
   the measured scalp EEG.
2. Its preconditioning keeps the network's input and target unit-variance across
   the whole noise range, which is what makes a single network cover
   sigma in [0.002, 80] without a schedule to tune.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from biodiff.config import DiffusionConfig
from biodiff.models.score_net import ScoreNet


@dataclass
class Normalizer:
    """Maps physical source units (nA*m) to the model's working units.

    A **single global scalar**, deliberately -- not per-parcel statistics. Two
    reasons:

    * The forward operator has to keep working. `L @ (scale * s_norm) ==
      scale * (L @ s_norm)`, so a global scale commutes with `L` and the DPS
      likelihood term stays valid with one cheap correction. Per-parcel scaling
      would require rescaling every column of `L` to match, and would no longer
      commute with the noise model.
    * Per-parcel normalization would destroy the signal. Active patches are ~6x
      background amplitude, and that contrast *is* the ground truth; dividing it
      out would make an active parcel look identical to a background one.
    """

    scale: float

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return s / self.scale

    def inverse(self, s_norm: torch.Tensor) -> torch.Tensor:
        return s_norm * self.scale

    def to_dict(self) -> dict:
        return {"scale": float(self.scale)}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls(scale=float(d["scale"]))


class EDMDenoiser(nn.Module):
    """Preconditioned denoiser `D(x; sigma)` wrapping the raw score network."""

    def __init__(self, net: ScoreNet, cfg: DiffusionConfig) -> None:
        super().__init__()
        self.net = net
        self.cfg = cfg
        self.sigma_data = cfg.sigma_data

    def _coeffs(self, sigma: torch.Tensor):
        sd = self.sigma_data
        c_skip = sd**2 / (sigma**2 + sd**2)
        c_out = sigma * sd / torch.sqrt(sigma**2 + sd**2)
        c_in = 1.0 / torch.sqrt(sigma**2 + sd**2)
        c_noise = torch.log(sigma) / 4.0
        return c_skip, c_out, c_in, c_noise

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        cond: torch.Tensor | None = None,
        cond_valid: torch.Tensor | None = None,
        pop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Estimate the clean source given a noisy one.

        x : (B, P, T);  sigma : (B,) or scalar;  cond : (B, P) or None;
        pop : (B,) long or None (global population id) -> returns (B, P, T)
        """
        if sigma.ndim == 0:
            sigma = sigma.expand(x.shape[0])
        c_skip, c_out, c_in, c_noise = self._coeffs(sigma)
        b = (slice(None), None, None)
        # The condition is *not* scaled by c_in. Preconditioning exists to hold
        # the network's input at unit variance as the noise level sweeps five
        # orders of magnitude; the location field is noiseless side information
        # in [0, 1], and scaling it by c_in would shrink it to nothing at high
        # sigma -- precisely the end of the trajectory where the sampler is
        # choosing *where* to put activity and most needs to be told.
        f = self.net(c_in[b] * x, c_noise, cond=cond, cond_valid=cond_valid, pop=pop)
        return c_skip[b] * x + c_out[b] * f

    def score(
        self, x: torch.Tensor, sigma: torch.Tensor, cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`grad_x log p(x; sigma)`, via Tweedie's formula."""
        if sigma.ndim == 0:
            sigma = sigma.expand(x.shape[0])
        return (self(x, sigma, cond=cond) - x) / (sigma[:, None, None] ** 2)


def sample_sigma(batch: int, cfg: DiffusionConfig, device, generator=None) -> torch.Tensor:
    """Draw training noise levels from the EDM log-normal distribution.

    Concentrates samples in the mid-range where the denoising task is hardest
    and most informative, rather than spending capacity on trivially-easy (tiny
    sigma) or trivially-hard (huge sigma) levels.
    """
    rnd = torch.randn(batch, device=device, generator=generator)
    return (rnd * cfg.p_std + cfg.p_mean).exp()


def edm_loss(
    denoiser: EDMDenoiser,
    s: torch.Tensor,
    cfg: DiffusionConfig,
    generator=None,
    cond: torch.Tensor | None = None,
    cond_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EDM denoising loss on a batch of clean (normalized) source windows.

    Returns (per-sample loss, sigma) so the caller can log loss-vs-noise-level.
    """
    sigma = sample_sigma(s.shape[0], cfg, s.device, generator)
    b = (slice(None), None, None)
    noise = torch.randn(s.shape, device=s.device, generator=generator) * sigma[b]
    d = denoiser(s + noise, sigma, cond=cond, cond_valid=cond_valid)
    # lambda(sigma) makes the effective loss magnitude uniform across sigma;
    # without it the large-sigma samples dominate the gradient.
    weight = (sigma**2 + cfg.sigma_data**2) / (sigma * cfg.sigma_data) ** 2
    per_sample = weight * ((d - s) ** 2).mean(dim=(1, 2))
    return per_sample, sigma


def karras_sigmas(cfg: DiffusionConfig, n: int, device) -> torch.Tensor:
    """The EDM sampling schedule: `n` levels from sigma_max down to sigma_min, then 0."""
    i = torch.arange(n, device=device, dtype=torch.float64)
    inv_rho = 1.0 / cfg.rho
    sigmas = (
        cfg.sigma_max**inv_rho + i / max(n - 1, 1) * (cfg.sigma_min**inv_rho - cfg.sigma_max**inv_rho)
    ) ** cfg.rho
    return torch.cat([sigmas, torch.zeros(1, device=device, dtype=torch.float64)]).float()


def guided_denoise(
    denoiser: EDMDenoiser,
    x: torch.Tensor,
    sigma: torch.Tensor,
    cond: torch.Tensor | None,
    guidance: float,
) -> torch.Tensor:
    """Classifier-free guidance: `D_uncond + w (D_cond - D_uncond)`.

    `w = 1` is the plain conditional denoiser and costs one network call;
    anything else costs two, so the fast path is kept explicit. `w > 1`
    extrapolates away from the unconditional prediction, sharpening whatever the
    condition contributes -- which is exactly the fix to test if the diagnostic
    lands on outcome A, since "the model can be focal when told where" and "the
    model commits to a location unaided" are different claims and CFG is the
    bridge between them.

    Over-sharpening is a real failure mode and is why the CFG sweep is scored on
    realism as well as focality: a sample can be made arbitrarily spiky by
    raising `w`, and past a point that is no longer EEG.
    """
    if cond is None or guidance == 1.0:
        return denoiser(x, sigma, cond=cond)
    d_cond = denoiser(x, sigma, cond=cond)
    d_uncond = denoiser(x, sigma, cond=None)
    return d_uncond + guidance * (d_cond - d_uncond)


@torch.no_grad()
def edm_sample(
    denoiser: EDMDenoiser,
    shape: tuple[int, ...],
    cfg: DiffusionConfig,
    device,
    generator=None,
    num_steps: int | None = None,
    callback=None,
    cond: torch.Tensor | None = None,
    guidance: float = 1.0,
    amp: bool = False,
) -> torch.Tensor:
    """Sampling with Heun's 2nd-order solver, optionally location-conditioned.

    This is the *generation* direction: draw `s ~ p(s)` (or `p(s | c)`).
    Projecting the result through `L` is what turns it into a paired
    (source, scalp) example.

    `callback(i, x, sigma, x0)` receives the current iterate *and* the
    denoiser's clean-source estimate. The latter is the useful one for
    instrumenting the trajectory: `x` at high sigma is mostly noise, so its
    focality is meaningless, whereas `x0` is the model's actual running answer
    and is what reveals the sigma at which the sampler commits to a spatial
    layout.

    `amp` runs the *network* in bf16 while the ODE state stays fp32; the
    denoiser's output is cast straight back, so the integration never sees
    reduced precision.

    Measured, and worth recording because the expectation was wrong: this buys
    only **1.19x** (288 s -> 242 s for 32 windows), not the ~3x that "fp32 gives
    up the tensor-core path" predicts. So precision is *not* the main cost of
    sampling here. The likely reason is that the graph convolution's
    `(P, P) x (B, C, P, T)` einsum is bandwidth-bound rather than FLOP-bound, and
    bf16 does not help a kernel that is waiting on memory. Anyone chasing
    sampling speed should profile that einsum rather than the precision.

    Focality agrees to 0.2% between the two, so the speedup is real if small.
    Still opt-in: verify on the metric you care about (`scripts/check_amp_sampling.py`).
    """
    n = num_steps or cfg.num_steps
    sigmas = karras_sigmas(cfg, n, device)
    x = torch.randn(shape, device=device, generator=generator) * sigmas[0]

    def denoise(xx: torch.Tensor, ss: torch.Tensor) -> torch.Tensor:
        if not amp:
            return guided_denoise(denoiser, xx, ss, cond, guidance)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return guided_denoise(denoiser, xx, ss, cond, guidance).float()

    for i in range(n):
        s_cur, s_next = sigmas[i], sigmas[i + 1]
        sig = s_cur.expand(shape[0])

        # Optional stochasticity: nudge back up to a slightly higher noise level
        # before the step, which lets the sampler correct earlier mistakes.
        if cfg.s_churn > 0:
            gamma = min(cfg.s_churn / n, np.sqrt(2) - 1)
            s_hat = s_cur * (1 + gamma)
            x = x + torch.randn(x.shape, device=device, generator=generator) * torch.sqrt(
                torch.clamp(s_hat**2 - s_cur**2, min=0)
            )
            s_cur, sig = s_hat, s_hat.expand(shape[0])

        x0 = denoise(x, sig)
        d = (x - x0) / s_cur  # dx/dsigma
        x_next = x + (s_next - s_cur) * d

        # Heun correction, skipped on the final step into sigma=0 where the
        # derivative is not defined.
        if s_next > 0:
            d2 = (x_next - denoise(x_next, s_next.expand(shape[0]))) / s_next
            x_next = x + (s_next - s_cur) * 0.5 * (d + d2)

        x = x_next
        if callback is not None:
            callback(i, x, float(s_cur), x0)
    return x
