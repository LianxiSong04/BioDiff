"""Does bf16 sampling give the same answer as fp32?

    uv run python scripts/check_amp_sampling.py --ckpt runs/phase1_loccond/ckpt.pt

Sampling runs in fp32 by default, which costs ~0.56 s per network call and turns
a 256-sample CFG sweep into a multi-hour job. Running the network in bf16 (with
the ODE state kept in fp32) is roughly 3x faster -- but the metric this whole
diagnostic turns on is *focality*, a ratio of the largest parcel power to the
median one, and reduced precision in the tail of that distribution is exactly
the kind of thing that could shift it without shifting anything else.

So this is checked rather than assumed. Same seed, same condition, both
precisions; the comparison that matters is not whether the two draws are
bitwise close (they will not be -- the sampler is chaotic, and a tiny early
difference compounds) but whether they agree *distributionally* on focality,
which is what gets reported.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.condition_eval import sample_targets  # noqa: E402
from biodiff.conditioning import build_conditioner  # noqa: E402
from biodiff.config import load_config  # noqa: E402
from biodiff.evaluation.realism import focality  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.generate import sample_sources  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("amp-check")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    cfg = load_config(args.config)
    device = cfg.train.device
    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    ckpt = Path(args.ckpt) if args.ckpt else cfg.run_dir / "ckpt.pt"
    denoiser, normalizer, _ = load_checkpoint(ckpt, fwd, device=device)

    cond = None
    if cfg.condition.kind == "location":
        conditioner = build_conditioner(cfg, fwd, device=device)
        targets = sample_targets(
            cfg.paths.data_dir / "sources-test.h5", cfg, args.n, seed=cfg.seed + 11
        )
        cond = conditioner(torch.from_numpy(targets["mask"]).to(device))

    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))
    out = {}
    for amp in (False, True):
        t0 = time.time()
        s = sample_sources(
            denoiser, normalizer, cfg, args.n, fwd.n_parcels, n_times,
            device=device, seed=cfg.seed + 7, batch_size=args.batch,
            cond=cond, amp=amp,
        )
        out["bf16" if amp else "fp32"] = {
            "s": s, "focality": focality(s), "seconds": time.time() - t0
        }

    a, b = out["fp32"], out["bf16"]
    log.info("fp32: %.1f s  %s", a["seconds"], a["focality"])
    log.info("bf16: %.1f s  %s", b["seconds"], b["focality"])
    log.info("speedup: %.2fx", a["seconds"] / max(b["seconds"], 1e-9))

    fa = a["focality"]["max_over_median_power"]
    fb = b["focality"]["max_over_median_power"]
    rel = abs(fa - fb) / max(abs(fa), 1e-12)
    # Per-window, not just the median: a shift concentrated in a few windows
    # would barely move the median while changing what the report means.
    pa = (a["s"] ** 2).mean(-1)
    pb = (b["s"] ** 2).mean(-1)
    ra = pa.max(1) / np.maximum(np.median(pa, 1), 1e-30)
    rb = pb.max(1) / np.maximum(np.median(pb, 1), 1e-30)
    log.info(
        "focality max/median: fp32 %.2f vs bf16 %.2f (rel %.1f%%); "
        "per-window median |diff| %.1f%%, p90 %.1f%%",
        fa, fb, 100 * rel,
        100 * float(np.median(np.abs(ra - rb) / np.maximum(ra, 1e-12))),
        100 * float(np.percentile(np.abs(ra - rb) / np.maximum(ra, 1e-12), 90)),
    )
    verdict = "AGREE -- safe to use --amp" if rel < 0.05 else "DISAGREE -- keep fp32"
    log.info("%s (threshold 5%% on the reported median)", verdict)


if __name__ == "__main__":
    main()
