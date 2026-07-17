"""Stage 1: build the forward operator and simulate the NMM source corpus.

    uv run python scripts/01_simulate.py --config configs/phase1.yaml

Writes `data/sources-{split}.h5` plus the cached lead field. This is the only
stage that needs the head model, and it is the slowest -- everything downstream
streams from the HDF5 files it produces.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import Config, load_config  # noqa: E402
from biodiff.forward import load_or_build  # noqa: E402
from biodiff.simulate import build_network, simulate_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--force-forward", action="store_true", help="rebuild the lead field")
    ap.add_argument(
        "--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"]
    )
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    log = logging.getLogger("simulate")

    cfg = load_config(args.config) if args.config else Config()
    cfg.paths.mkdirs()
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.run_dir / "config.yaml")

    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir, force=args.force_forward)
    log.info("forward operator:\n%s", fwd.summary())

    net, conn = build_network(cfg, fwd)

    counts = {"train": cfg.simulate.n_train, "val": cfg.simulate.n_val, "test": cfg.simulate.n_test}
    for i, split in enumerate(args.splits):
        # Distinct seeds per split so val/test are not redraws of train.
        simulate_dataset(
            cfg,
            fwd,
            cfg.paths.data_dir / f"sources-{split}.h5",
            n_windows=counts[split],
            seed=cfg.seed + 1000 * (i + 1),
            net=net,
        )
    log.info("done")


if __name__ == "__main__":
    main()
