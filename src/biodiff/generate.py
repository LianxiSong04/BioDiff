"""Generation: sample the prior, push through `L`, emit paired (source, scalp) data.

The forward half of the core loop, and the reason for the whole architecture:

    s ~ p_theta(s)          # the one learned component
    x = L @ s + eta         # fixed physics
    -> emit (s, x)

Two properties fall out for free, and neither is available to a sensor-space
generative model:

* **Exact pairing.** `x` is by construction what `s` produces at the scalp, so
  the source labels are ground truth rather than an estimate.
* **Montage-agnosticism.** The prior lives in anatomical source space and knows
  nothing about electrodes. Generating for a different cap is a matter of
  swapping `L` at projection time -- no retraining. `generate_pairs` takes the
  forward operator as an argument precisely to make that explicit.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from biodiff.config import Config
from biodiff.forward.leadfield import ForwardOperator
from biodiff.models.diffusion import EDMDenoiser, Normalizer, edm_sample
from biodiff.projection import make_pairs

log = logging.getLogger(__name__)


@torch.no_grad()
def sample_sources(
    denoiser: EDMDenoiser,
    normalizer: Normalizer,
    cfg: Config,
    n: int,
    n_parcels: int,
    n_times: int,
    device: str = "cuda",
    seed: int = 0,
    batch_size: int = 8,
    num_steps: int | None = None,
    cond: torch.Tensor | None = None,
    guidance: float = 1.0,
    callback=None,
    amp: bool = False,
) -> np.ndarray:
    """Draw `n` source windows from the prior. Returns (n, n_parcels, n_times) in nA*m.

    `cond` is a `(n, n_parcels)` location field (or `None` for unconditional
    sampling); it is sliced alongside the batch so every window keeps its own
    condition.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    if cond is not None and len(cond) != n:
        raise ValueError(f"cond must have {n} rows, got {len(cond)}")
    out: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        b = min(batch_size, n - start)
        cb = None if cond is None else cond[start : start + b].to(device)
        s = edm_sample(
            denoiser,
            (b, n_parcels, n_times),
            cfg.diffusion,
            device,
            generator=gen,
            num_steps=num_steps,
            cond=cb,
            guidance=guidance,
            callback=callback,
            amp=amp,
        )
        out.append(normalizer.inverse(s).float().cpu().numpy())
        log.debug("sampled %d/%d", start + b, n)
    return np.concatenate(out, axis=0)


@torch.no_grad()
def sdedit_sources(
    denoiser: EDMDenoiser,
    normalizer: Normalizer,
    cfg: Config,
    s_nmm: np.ndarray,
    sigma_edit: float,
    device: str = "cuda",
    seed: int = 0,
    batch_size: int = 8,
    num_steps: int = 64,
    amp: bool = False,
    pop: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """SDEdit: noise NMM sources to `sigma_edit` and denoise back to 0.

    `pop` (optional) selects a population branch of a population-conditioned prior
    (`ScoreNet.pop_embed`): the NMM init supplies focality/location while the
    refined branch supplies that population's real-data biology, sigma_edit the
    sim/real trust dial. Requires a denoiser built with population conditioning.

    The generation path that routes around the prior's dominant failure -- it can
    *preserve* focality but not *create* it from noise (see scripts/19_sdedit.py).
    Location and focal structure come from the NMM initialization, so no
    conditioning is needed. All windows share one Karras schedule; the trajectory
    starts at the schedule index whose sigma is nearest `sigma_edit` and runs Heun
    to 0, so step density matches full sampling and `sigma_edit -> sigma_max`
    recovers sampling-from-noise.

    `s_nmm`: (n, P, T) in nA*m. Returns (edited (n, P, T) nA*m, start_idx, the
    schedule sigma actually used).
    """
    from biodiff.models.diffusion import karras_sigmas

    sigmas = karras_sigmas(cfg.diffusion, num_steps, device)
    start_idx = int(torch.argmin((sigmas[:-1] - float(sigma_edit)).abs()))
    sigma_start = float(sigmas[start_idx])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def denoise(xx: torch.Tensor, s_scalar: torch.Tensor) -> torch.Tensor:
        sig = s_scalar.expand(xx.shape[0])
        pop_b = None if pop is None else torch.full((xx.shape[0],), int(pop), dtype=torch.long, device=device)
        if not amp:
            return denoiser(xx, sig, pop=pop_b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return denoiser(xx, sig, pop=pop_b).float()

    out: list[np.ndarray] = []
    for start in range(0, len(s_nmm), batch_size):
        chunk = torch.as_tensor(s_nmm[start : start + batch_size], device=device, dtype=torch.float32)
        s0 = normalizer.forward(chunk)
        noise = torch.randn(s0.shape, device=device, generator=gen)
        x = s0 + sigmas[start_idx] * noise
        for i in range(start_idx, num_steps):
            sc, sn = sigmas[i], sigmas[i + 1]
            x0 = denoise(x, sc)
            d = (x - x0) / sc
            xn = x + (sn - sc) * d
            if sn > 0:
                d2 = (xn - denoise(xn, sn)) / sn
                xn = x + (sn - sc) * 0.5 * (d + d2)
            x = xn
        out.append(normalizer.inverse(x).float().cpu().numpy())
    return np.concatenate(out, axis=0), start_idx, sigma_start


def generate_pairs(
    denoiser: EDMDenoiser,
    fwd: ForwardOperator,
    normalizer: Normalizer,
    cfg: Config,
    n: int,
    device: str = "cuda",
    seed: int = 0,
    batch_size: int = 8,
    num_steps: int | None = None,
    cond: torch.Tensor | None = None,
    guidance: float = 1.0,
) -> dict:
    """Generate `n` paired (source, scalp) examples."""
    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))
    s = sample_sources(
        denoiser, normalizer, cfg, n, fwd.n_parcels, n_times,
        device=device, seed=seed, batch_size=batch_size, num_steps=num_steps,
        cond=cond, guidance=guidance,
    )
    rng = np.random.default_rng(seed)
    pairs = make_pairs(fwd, s, cfg.noise, rng)
    pairs["head_model"] = fwd.meta.get("variant", "?")
    pairs["montage"] = fwd.meta.get("montage", "?")
    return pairs
