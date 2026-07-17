"""Stage 2: train the diffusion prior over cortical source dynamics.

    uv run python scripts/02_train.py --config configs/phase1.yaml

Requires `data/sources-{train,val}.h5` from stage 1. Writes `runs/{name}/ckpt.pt`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.train import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--name", type=str, default=None, help="override run name")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    cfg = load_config(args.config) if args.config else Config()
    if args.name:
        cfg.name = args.name
    if args.max_steps:
        cfg.train.max_steps = args.max_steps
    if args.batch_size:
        cfg.train.batch_size = args.batch_size
    cfg.paths.mkdirs()

    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    train(cfg, fwd)


if __name__ == "__main__":
    main()
