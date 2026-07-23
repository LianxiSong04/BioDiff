"""Training loop for the diffusion prior over cortical source dynamics.

This is the only thing in the project that is trained. The forward operator is
fixed physics, and both downstream uses -- generation and source imaging --
consume this one artifact.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from biodiff.conditioning import batch_condition, build_conditioner
from biodiff.config import Config
from biodiff.data import compute_scale, infinite, make_loader
from biodiff.forward.leadfield import ForwardOperator
from biodiff.models import EDMDenoiser, Normalizer, ScoreNet, edm_loss

log = logging.getLogger(__name__)


class EMA:
    """Exponential moving average of model weights.

    Diffusion sample quality depends on this far more than is intuitive -- the
    raw weights at any single step are noticeably worse than their average, so
    the EMA copy is what gets checkpointed for sampling.
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        # Ramp the decay in from 0 so the average is not anchored to the random
        # initialization for the first few thousand steps.
        d = min(self.decay, (1 + step) / (10 + step))
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.lerp_(p.detach(), 1 - d)
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(p)


def _lr_at(step: int, cfg: Config) -> float:
    """Linear warmup, then constant.

    No decay schedule: EDM's loss weighting already equalizes gradient
    magnitude across noise levels, and the EMA smooths the endpoint, so the
    usual cosine decay adds a knob without adding much.
    """
    if step < cfg.train.warmup_steps:
        return cfg.train.lr * (step + 1) / cfg.train.warmup_steps
    return cfg.train.lr


@torch.no_grad()
def evaluate(
    denoiser: EDMDenoiser,
    loader,
    cfg: Config,
    max_batches: int = 16,
    conditioner=None,
) -> dict:
    """Validation loss, reported both overall and split by noise level.

    The per-band split is the useful part: a model can look fine on average
    while being useless at the high-sigma end that sampling actually starts
    from.

    Seeded, deliberately. `edm_loss` draws both the noise levels and the noise
    itself at random, and the EDM sigma distribution is log-normal -- heavy
    enough that an unseeded 128-sample estimate wanders by more than the
    training signal it is meant to track. Without a fixed seed, successive
    validations differ in *which sigmas they scored*, so the curve is not a
    comparison of models at all and will invent trends that are not there.
    """
    denoiser.eval()
    device = cfg.train.device
    gen = torch.Generator(device=device)  # re-seeded per batch below

    losses: list[np.ndarray] = []
    sigmas: list[np.ndarray] = []
    losses_uncond: list[np.ndarray] = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        s = batch["s"].to(device, non_blocking=True)
        # No conditioning dropout at validation: the two arms are scored
        # separately and deliberately, so each number means one thing.
        cond, _ = batch_condition(batch, conditioner, cfg, s, dropout=0.0)
        gen.manual_seed(cfg.seed + i)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.train.amp):
            per, sig = edm_loss(denoiser, s, cfg.diffusion, generator=gen, cond=cond)
        losses.append(per.float().cpu().numpy())
        sigmas.append(sig.float().cpu().numpy())
        if cond is not None:
            # The unconditional arm of the *same weights*. Reported because it
            # is the number that compares directly against the unconditional
            # baseline run -- the conditional loss is a different, easier task,
            # and comparing that to the baseline would flatter this model.
            #
            # Re-seeded identically, so both arms see the same sigmas and the
            # same noise on the same windows. The difference between them is
            # then attributable to the condition and nothing else; drawing fresh
            # noise would fold the log-normal sigma spread (larger than the
            # effect being measured) into the comparison.
            gen.manual_seed(cfg.seed + i)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.train.amp):
                per_u, _ = edm_loss(denoiser, s, cfg.diffusion, generator=gen, cond=None)
            losses_uncond.append(per_u.float().cpu().numpy())
    denoiser.train()

    loss = np.concatenate(losses)
    sigma = np.concatenate(sigmas)
    out = {"val_loss": float(loss.mean())}
    for lo, hi, name in [(0, 0.1, "lo"), (0.1, 2.0, "mid"), (2.0, 1e9, "hi")]:
        m = (sigma >= lo) & (sigma < hi)
        if m.any():
            out[f"val_loss_sigma_{name}"] = float(loss[m].mean())
    if losses_uncond:
        out["val_loss_uncond"] = float(np.concatenate(losses_uncond).mean())
    return out


def train(cfg: Config, fwd: ForwardOperator) -> Path:
    """Train the prior; returns the run directory."""
    device = cfg.train.device
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")

    train_h5 = cfg.paths.data_dir / "sources-train.h5"
    val_h5 = cfg.paths.data_dir / "sources-val.h5"

    # Normalize so the data has unit RMS, which is what `sigma_data = 1`
    # assumes. Getting this wrong silently mis-scales every EDM coefficient.
    normalizer = compute_scale(train_h5, seed=cfg.seed)
    cfg.diffusion.sigma_data = 1.0

    train_loader = make_loader(
        train_h5, cfg.train.batch_size, normalizer, shuffle=True,
        num_workers=cfg.train.num_workers,
    )
    val_loader = make_loader(
        val_h5, cfg.train.batch_size, normalizer, shuffle=False,
        num_workers=0, drop_last=False,
    )

    conditioner = build_conditioner(cfg, fwd, device=device)
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition).to(device)
    denoiser = EDMDenoiser(net, cfg.diffusion).to(device)
    ema = EMA(denoiser, cfg.train.ema_decay)
    opt = torch.optim.AdamW(
        denoiser.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )

    log.info(
        "training: %.2f M params | batch %d | %d steps | scale %.4f nA*m | %d parcels x %d samples",
        net.num_params() / 1e6, cfg.train.batch_size, cfg.train.max_steps,
        normalizer.scale, fwd.n_parcels, int(cfg.simulate.window_sec * cfg.simulate.fs),
    )
    if conditioner is not None:
        log.info(
            "conditioning: %s/%s sigma_geo=%.1fmm dropout=%.2f effective_mask=%s",
            cfg.condition.kind, cfg.condition.encoding, cfg.condition.sigma_geo_mm,
            cfg.condition.dropout, cfg.condition.use_effective_mask,
        )

    def save_ckpt(step: int, name: str) -> None:
        torch.save(
            {
                "step": step,
                "model": denoiser.state_dict(),
                "ema": ema.shadow.state_dict(),
                "normalizer": normalizer.to_dict(),
                "config": cfg.to_dict(),
                "model_cfg": asdict(cfg.model),
            },
            run_dir / name,
        )

    history: list[dict] = []
    it = infinite(train_loader)
    t0 = time.time()
    running: list[float] = []

    for step in range(cfg.train.max_steps):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg)

        batch = next(it)
        s = batch["s"].to(device, non_blocking=True)
        cond, cond_valid = batch_condition(batch, conditioner, cfg, s)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.train.amp):
            per, _ = edm_loss(denoiser, s, cfg.diffusion, cond=cond, cond_valid=cond_valid)
            loss = per.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(denoiser.parameters(), cfg.train.grad_clip)
        opt.step()
        ema.update(denoiser, step)
        running.append(float(loss.detach()))

        if (step + 1) % cfg.train.log_every == 0:
            el = time.time() - t0
            rec = {
                "step": step + 1,
                "train_loss": float(np.mean(running[-cfg.train.log_every :])),
                "grad_norm": float(gnorm),
                "lr": _lr_at(step, cfg),
                "sec_per_step": el / (step + 1),
                "eta_min": (cfg.train.max_steps - step - 1) * el / (step + 1) / 60,
            }
            log.info(
                "step %6d/%d loss %.4f gnorm %.2f %.2fs/step eta %.0fmin",
                rec["step"], cfg.train.max_steps, rec["train_loss"], rec["grad_norm"],
                rec["sec_per_step"], rec["eta_min"],
            )
            history.append(rec)

        if (step + 1) % cfg.train.val_every == 0:
            m = evaluate(ema.shadow, val_loader, cfg, conditioner=conditioner)
            log.info("step %6d %s", step + 1, {k: round(v, 4) for k, v in m.items()})
            history.append({"step": step + 1, **m})
            with open(run_dir / "history.json", "w") as f:
                json.dump(history, f, indent=2)

        if (step + 1) % cfg.train.ckpt_every == 0:
            save_ckpt(step + 1, "ckpt.pt")

    save_ckpt(cfg.train.max_steps, "ckpt.pt")
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    log.info("training done in %.1f min -> %s", (time.time() - t0) / 60, run_dir)
    return run_dir


def load_checkpoint(
    path: str | Path, fwd: ForwardOperator, device: str = "cuda", use_ema: bool = True
) -> tuple[EDMDenoiser, Normalizer, Config]:
    """Rebuild a denoiser from a checkpoint.

    Defaults to the EMA weights -- the raw weights are for resuming training,
    not for sampling.
    """
    from biodiff.config import _from_dict

    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = _from_dict(Config, ck["config"])
    # `cfg.condition` defaults to kind="none" when absent, so checkpoints
    # written before conditioning existed still rebuild the exact architecture
    # they were trained with.
    net = ScoreNet(cfg.model, fwd.adjacency, cfg.condition).to(device)
    denoiser = EDMDenoiser(net, cfg.diffusion).to(device)
    denoiser.load_state_dict(ck["ema" if use_ema else "model"])
    denoiser.eval()
    return denoiser, Normalizer.from_dict(ck["normalizer"]), cfg
