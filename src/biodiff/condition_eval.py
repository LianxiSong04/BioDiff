"""Support for the location-conditioning diagnostic (`scripts/03b_loccond_eval.py`).

Kept out of the script so the pieces are importable and testable; the script
stays a readable sequence of steps.
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import torch

from biodiff.config import Config
from biodiff.evaluation.localization import effective_active_mask
from biodiff.evaluation.realism import focality
from biodiff.models.diffusion import edm_sample

log = logging.getLogger(__name__)


def sample_targets(
    test_h5: str | Path,
    cfg: Config,
    n: int,
    seed: int = 0,
    chunk: int = 128,
) -> dict:
    """Draw `n` conditioning targets from patches that actually ignited.

    The conditioning distribution at evaluation has to match the one the model
    trained on, or a null result cannot be read. Two ways this can go wrong, both
    avoided here:

    * **Synthetic targets.** Conditioning on a single arbitrary parcel would test
      a configuration the model never saw -- real patches are a seed grown 0-1
      hops (~7 parcels), and a one-parcel target is out of distribution.
    * **Intended-but-silent patches.** 13.5% of designed-active parcels sit at
      Jansen-Rit's quiescent fixed point and emit nothing. Conditioning on those
      would ask the model to place power where its training data had none, and a
      diffuse result would then be indistinguishable from the model correctly
      refusing.

    Windows are streamed in chunks: the test split is ~460 MB and only the masks
    are retained.
    """
    rng = np.random.default_rng(seed)
    masks: list[np.ndarray] = []
    with h5py.File(test_h5, "r") as f:
        n_win = f["s"].shape[0]
        for start in range(0, n_win, chunk):
            stop = min(start + chunk, n_win)
            s = f["s"][start:stop]
            designed = f["active_mask"][start:stop].astype(bool)
            eff = effective_active_mask(s, designed)
            masks.append(eff[eff.any(axis=1)])
    pool = np.concatenate(masks, axis=0)
    if len(pool) == 0:
        raise ValueError(f"no window in {test_h5} has an igniting patch")
    idx = rng.choice(len(pool), size=n, replace=len(pool) < n)
    return {
        "mask": pool[idx].astype(bool),
        "n_source_windows": int(len(pool)),
        "pool_size": int(len(pool)),
    }


@torch.no_grad()
def trajectory_focality(
    denoiser,
    normalizer,
    cfg: Config,
    n_parcels: int,
    n_times: int,
    n: int = 8,
    device: str = "cuda",
    cond: torch.Tensor | None = None,
    guidance: float = 1.0,
    seed: int = 0,
    n_probe: int = 16,
    amp: bool = False,
) -> list[dict]:
    """Focality of the denoiser's running clean estimate, as sigma descends.

    Measured on `x0` (the denoiser's estimate of the clean source) rather than on
    the iterate `x`. At high sigma the iterate is almost entirely noise, so its
    focality is a property of the noise and says nothing; `x0` is the model's
    actual current answer at every step.

    The shape of this curve is the point: if focality is present early and then
    decays, the sampler is losing it on the way down; if it is never there, the
    model is not producing it at any noise level. Those imply different fixes.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    steps = cfg.diffusion.num_steps
    every = max(1, steps // n_probe)
    rows: list[dict] = []

    def cb(i: int, x: torch.Tensor, sigma: float, x0: torch.Tensor) -> None:
        if i % every and i != steps - 1:
            return
        s = normalizer.inverse(x0).float().cpu().numpy()
        # Absolute powers alongside the ratio. `max/median` falling can mean the
        # patch is shrinking *or* the background is growing, and those imply
        # opposite fixes -- the ratio alone cannot tell them apart, so log the
        # numerator and denominator separately.
        power = (s.astype(np.float64) ** 2).mean(axis=-1)  # (n, P)
        rows.append({
            "step": i,
            "sigma": sigma,
            **focality(s),
            "peak_power_nAm2": float(np.median(power.max(axis=1))),
            "median_power_nAm2": float(np.median(np.median(power, axis=1))),
        })

    edm_sample(
        denoiser, (n, n_parcels, n_times), cfg.diffusion, device,
        generator=gen, callback=cb, cond=cond, guidance=guidance, amp=amp,
    )
    return rows


# Thresholds are **directional**, set against the Phase 1 baselines rather than
# derived from a null distribution. They are written down so the call is
# reproducible, not because they are exact; every raw number they consume is
# carried through into the output so the verdict can be overridden by eye.
RECOVERY_FRACTION_A = 0.5  # at least halfway from the diffuse baseline to real
HIT_ABSOLUTE = 0.25  # peak lands inside the conditioned patch this often
HIT_OVER_CHANCE = 5.0  # ...and this many times the random floor


def decide_outcome(report: dict) -> dict:
    """Resolve the diagnostic's decision table from a finished report."""
    real = report["real"]["focality"]["max_over_median_power"]
    uncond = report["arms"]["unconditional"]["focality"]["max_over_median_power"]

    # The diagnostic proper is the *pure* conditional arm. CFG is a candidate
    # fix, not evidence about representability: w > 1 extrapolates beyond the
    # model's own conditional distribution, so letting it decide the outcome
    # would credit the model with focality it does not actually generate.
    key = "conditional_w1"
    if key not in report["arms"]:
        key = next(k for k in report["arms"] if k.startswith("conditional"))
    arm = report["arms"][key]
    cond_f = arm["focality"]["max_over_median_power"]

    span = real - uncond
    recovery = (cond_f - uncond) / span if abs(span) > 1e-9 else float("nan")

    hit = arm["location"]["hit_at_1"]
    hit_chance = max(report["chance"]["location"]["hit_at_1"], 1e-6)
    focal = recovery >= RECOVERY_FRACTION_A
    located = hit >= HIT_ABSOLUTE and hit / hit_chance >= HIT_OVER_CHANCE

    if focal and located:
        outcome = "A"
        next_action = (
            "Deficit is pure location-selection. Keep the unconditional prior and "
            "deploy CFG + sigma-schedule fixes so it commits unaided; the CFG sweep "
            "in this report is the first check of whether that clears the sLORETA bar."
        )
    elif focal:
        outcome = "B"
        next_action = (
            "Representability is fine but the conditioning signal is under-used. "
            "Fix the encoding/injection (sweep sigma_geo, try the binary encoding, "
            "strengthen the FiLM path), re-run, then treat as A."
        )
    else:
        outcome = "C"
        next_action = (
            "Creation is blocked even when the location is given, so this is not a "
            "selection problem. Attack the loss geometry (background-dominated MSE) "
            "and the graph-conv smoothing bias; consider latent diffusion."
        )

    rationale = (
        f"max/median parcel power: unconditional {uncond:.2f} -> conditioned "
        f"{cond_f:.2f} against real {real:.2f} (recovery {recovery:.0%} of the gap, "
        f"threshold {RECOVERY_FRACTION_A:.0%}). "
        f"hit@1 {hit:.1%} vs chance {hit_chance:.1%} "
        f"(thresholds: >={HIT_ABSOLUTE:.0%} and >={HIT_OVER_CHANCE:g}x chance). "
        f"focal={focal} located={located}."
    )
    return {
        "outcome": outcome,
        "rationale": rationale,
        "next_action": next_action,
        "arm_used": key,
        "focality_real": real,
        "focality_unconditional": uncond,
        "focality_conditional": cond_f,
        "recovery_fraction": recovery,
        "hit_at_1": hit,
        "hit_at_1_chance": hit_chance,
        "thresholds": {
            "recovery_fraction": RECOVERY_FRACTION_A,
            "hit_absolute": HIT_ABSOLUTE,
            "hit_over_chance": HIT_OVER_CHANCE,
        },
    }
