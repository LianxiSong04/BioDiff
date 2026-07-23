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
