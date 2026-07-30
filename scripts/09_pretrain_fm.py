"""G3 pretraining: masked reconstruction on the synthetic corpus (one ladder arm).

    uv run python scripts/09_pretrain_fm.py --arm biophysical
    uv run python scripts/09_pretrain_fm.py --arm ablated      # topography destroyed
    uv run python scripts/09_pretrain_fm.py --arm scratch      # random init, no pretraining

Each arm is a frozen encoder the probe stage evaluates. `biophysical` pretrains
on the corpus scalp; `ablated` pretrains on the *same* scalp with channels
permuted per window (identical per-channel spectra, no consistent topography),
so a probe gap between them is attributable to the volume-conduction structure;
`scratch` is random init, the no-pretraining floor. All three share the encoder
architecture exactly, so only the weights differ.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import load_config  # noqa: E402
from biodiff.fm import MaskedAutoencoder, block_mask, channel_permute  # noqa: E402

log = logging.getLogger("pretrain")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["biophysical", "ablated", "scratch"], required=True)
    ap.add_argument("--corpus", type=str, default="data/corpus/g1.h5")
    ap.add_argument("--montage", type=str, default="biosemi128")
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mask-ratio", type=float, default=0.5)
    ap.add_argument("--patch-len", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="runs/g3")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    device = cfg.train.device
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"encoder_{args.arm}.pt"

    with h5py.File(args.corpus, "r") as f:
        x = f["montages"][args.montage]["x"][:]  # (N, C, T)
    n_channels = x.shape[1]
    log.info("arm=%s | corpus %s montage %s: %s", args.arm, args.corpus, args.montage, x.shape)

    ae = MaskedAutoencoder(n_channels).to(device)

    if args.arm == "scratch":
        # No pretraining -- the floor. Save random init so the probe stage treats
        # every arm identically (load a frozen encoder from a checkpoint).
        torch.save({"encoder": ae.encoder.state_dict(), "n_channels": n_channels,
                    "arm": args.arm}, ckpt)
        log.info("scratch: saved random-init encoder -> %s (no training)", ckpt)
        return

    if args.arm == "ablated":
        x = channel_permute(x, seed=args.seed + 1)
        log.info("ablated: channels permuted per window (topography destroyed)")

    xt = torch.from_numpy(x.astype(np.float32))
    n = len(xt)
    opt = torch.optim.Adam(ae.parameters(), lr=args.lr)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    perm_gen = torch.Generator().manual_seed(args.seed)

    ae.train()
    t0 = time.time()
    for epoch in range(args.epochs):
        order = torch.randperm(n, generator=perm_gen)
        tot, nb = 0.0, 0
        for s in range(0, n, args.batch):
            xb = xt[order[s:s + args.batch]].to(device)
            mask = block_mask(xb.shape, args.mask_ratio, args.patch_len, gen, device)
            recon, target = ae(xb, mask)
            loss = ae.masked_mse(recon, target, mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        if epoch == 0 or (epoch + 1) % 10 == 0:
            log.info("epoch %3d/%d | masked recon MSE %.4f | %.0fs",
                     epoch + 1, args.epochs, tot / nb, time.time() - t0)

    torch.save({"encoder": ae.encoder.state_dict(), "n_channels": n_channels,
                "arm": args.arm, "epochs": args.epochs, "final_mse": tot / nb}, ckpt)
    log.info("saved %s encoder -> %s (final MSE %.4f)", args.arm, ckpt, tot / nb)


if __name__ == "__main__":
    main()
