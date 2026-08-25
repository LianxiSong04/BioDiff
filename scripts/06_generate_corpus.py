"""G1: generate the labeled, multi-montage paired (source, scalp) corpus.

    uv run python scripts/06_generate_corpus.py --config configs/phase1_loccond.yaml \
        --n 1000 --amp --out data/corpus/g1.h5

The payoff of putting the operator in the loop. The diffusion prior is sampled
once in parcel (source) space, conditioned on real ignited patches, corrected by
the G0 post-hoc rescale, and then projected through *several* montage lead fields
-- so every window ships as the same brain activity seen by many caps, with the
source and its ground-truth location label attached. No sensor-space generator
can offer paired labels; no retraining is needed per montage (05c measured the
marginal cost at ~18 s/cap, and all caps share the 448 parcel columns).

Each window carries, exactly:

  * `s`            -- the rescaled cortical source (nA*m), shared across montages
  * `target_mask`  -- the conditioning patch = ground-truth active parcels
  * per montage    -- `x` (scalp uV, `L_m @ s + eta`) and the SNR it was drawn at

The generation settings are the G0 result: guidance w=1.5 (peak lands ~1.0x real,
not over-sharpened) and off-patch amplitude scaled by `alpha` = sqrt(real_bg /
gen_bg), calibrated on a held-out draw so the background power distribution sits
on real. Streaming to HDF5 in batches keeps memory flat as `n` scales.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.condition_eval import sample_targets  # noqa: E402
from biodiff.conditioning import build_conditioner  # noqa: E402
from biodiff.config import load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask  # noqa: E402
from biodiff.evaluation.realism import focality_per_window  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sample_sources, sdedit_sources  # noqa: E402
from biodiff.postproc import background_alpha, rescale_off_patch  # noqa: E402
from biodiff.projection import make_pairs  # noqa: E402
from biodiff.train import load_checkpoint  # noqa: E402

log = logging.getLogger("g1")

DEFAULT_MONTAGES = ["standard_1020", "biosemi64", "biosemi128", "GSN-HydroCel-128", "standard_1005"]


def _real_background(test_h5: Path) -> float:
    """Median background power over real ignited windows -- the rescale target."""
    with h5py.File(test_h5, "r") as f:
        s_all = f["s"][:]
        designed = f["active_mask"][:].astype(bool)
    keep = effective_active_mask(s_all, designed).any(axis=1)
    return float(np.median(focality_per_window(s_all[keep])["median_power_nAm2"]))


def _draw_nmm_inits(pool_h5: Path, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw `n` effective-active NMM source windows + their effective masks.

    SDEdit's init pool: only windows whose patch actually ignited, so the label
    (the effective-active parcels) is meaningful and SDEdit has real focal
    structure to preserve. Samples with replacement only if `n` exceeds the pool.
    """
    with h5py.File(pool_h5, "r") as f:
        s_all = f["s"][:].astype(np.float32)
        designed = f["active_mask"][:].astype(bool)
    eff = effective_active_mask(s_all, designed)
    keep = np.flatnonzero(eff.any(axis=1))
    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(keep, size=n, replace=n > len(keep)))
    return s_all[take], eff[take]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--n", type=int, default=1000, help="corpus windows")
    ap.add_argument("--batch", type=int, default=32, help="sampling batch (no grad)")
    ap.add_argument("--guidance", type=float, default=1.5, help="G0 pick: peak ~1.0x real (loccond mode)")
    ap.add_argument("--n-cal", type=int, default=64, help="held-out draw to calibrate alpha")
    # SDEdit mode: set --sigma-edit to generate by editing noised NMM starts
    # instead of location-conditioned sampling from noise. Location/focality come
    # free from the NMM init (scripts/19_sdedit.py: usable band ~2.3-6.8, knee 6.8).
    ap.add_argument("--sigma-edit", type=float, default=None,
                    help="if set, SDEdit mode at this sigma_edit (3-5 recommended); else loccond mode")
    ap.add_argument("--nmm-pool", type=str, default="sources-train.h5",
                    help="NMM source pool (in data_dir) supplying SDEdit init windows")
    ap.add_argument("--num-steps", type=int, default=64, help="Karras schedule length (SDEdit)")
    ap.add_argument("--no-rescale", action="store_true",
                    help="skip the G0 off-patch rescale (default in SDEdit mode: init carries real background)")
    ap.add_argument("--montages", type=str, nargs="*", default=DEFAULT_MONTAGES)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="defaults to cfg.seed")
    ap.add_argument("--out", type=str, default="data/corpus/g1.h5")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    device = cfg.train.device
    sdedit = args.sigma_edit is not None
    if not sdedit and cfg.condition.kind != "location":
        raise SystemExit(f"config is unconditional (kind={cfg.condition.kind!r}); loccond G1 needs the conditional "
                         "model (or pass --sigma-edit for SDEdit mode, which needs no conditioning)")
    seed = args.seed if args.seed is not None else cfg.seed
    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))
    test_h5 = cfg.paths.data_dir / "sources-test.h5"

    # reference forward (training montage) drives parcel geometry + the conditioner
    ref_fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    # SDEdit uses the unconditional prior (location comes from the NMM init);
    # loccond uses the conditional run's checkpoint.
    if args.ckpt:
        ckpt = Path(args.ckpt)
    elif sdedit:
        ckpt = cfg.paths.runs_dir / "phase1" / "ckpt.pt"
    else:
        ckpt = cfg.run_dir / "ckpt.pt"
    denoiser, normalizer, _ = load_checkpoint(ckpt, ref_fwd, device=device)
    conditioner = None if sdedit else build_conditioner(cfg, ref_fwd, device=device)
    mode = f"SDEdit sigma_edit={args.sigma_edit:.2f}" if sdedit else f"loccond w={args.guidance}"
    log.info("loaded %s (scale %.4f nA*m) | mode: %s", ckpt, normalizer.scale, mode)

    # every target montage's lead field (cache hits after 05c); all share parcels
    montages: dict[str, object] = {}
    for name in args.montages:
        fwd_cfg = dataclasses.replace(cfg.forward, montage=name,
                                      channels=None if name == cfg.forward.montage else _mchans(name))
        fwd = load_or_build(fwd_cfg, cfg.paths.cache_dir)
        if list(fwd.parcel_names) != list(ref_fwd.parcel_names):
            raise SystemExit(f"montage {name} has different parcels than the reference -- sources would not transfer")
        montages[name] = fwd
        log.info("montage %-18s %3d ch | null-space %d", name, fwd.n_channels, fwd.n_parcels - fwd.rank())

    real_bg = _real_background(test_h5)
    log.info("real background power: %.3f (nA*m)^2", real_bg)

    # rescale is a loccond fix (its off-patch background ran 32% high); SDEdit is
    # anchored to the NMM init, whose background is real by construction, so it is
    # skipped there.
    rescale_on = not args.no_rescale and not sdedit
    alpha = 1.0

    if sdedit:
        # SDEdit inits: real NMM source windows that actually ignited; their
        # effective-active parcels ARE the ground-truth location label.
        s_nmm, target_mask = _draw_nmm_inits(cfg.paths.data_dir / args.nmm_pool, args.n, seed + 11)
        patch_field = None
        log.info("SDEdit: %d effective-active NMM inits from %s (labels = init active parcels)",
                 len(s_nmm), args.nmm_pool)
    else:
        # --- calibrate alpha on a held-out draw --------------------------
        cal = sample_targets(test_h5, cfg, args.n_cal, seed=seed + 101)
        cal_cond = conditioner(torch.from_numpy(cal["mask"]).to(device))
        s_cal = sample_sources(denoiser, normalizer, cfg, args.n_cal, ref_fwd.n_parcels, n_times,
                               device=device, seed=seed + 202, batch_size=args.batch,
                               cond=cal_cond, guidance=args.guidance, amp=args.amp)
        alpha = background_alpha(s_cal, real_bg)
        log.info("calibrated alpha = %.4f on %d held-out windows (gen_bg -> real_bg)", alpha, args.n_cal)
        # --- corpus conditioning targets ---------------------------------
        targets = sample_targets(test_h5, cfg, args.n, seed=seed + 11)
        target_mask = targets["mask"]  # (n, P) bool
        patch_field = conditioner(torch.from_numpy(target_mask).to(device)).cpu().numpy()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    P, T = ref_fwd.n_parcels, n_times
    t_start = time.time()
    with h5py.File(out, "w") as h5:
        h5.attrs["config"] = args.config
        h5.attrs["checkpoint"] = str(ckpt)
        h5.attrs["mode"] = "sdedit" if sdedit else "loccond"
        h5.attrs["sigma_edit"] = float(args.sigma_edit) if sdedit else float("nan")
        h5.attrs["guidance"] = args.guidance
        h5.attrs["alpha"] = alpha
        h5.attrs["real_background_nAm2"] = real_bg
        h5.attrs["montages"] = np.array(list(montages), dtype=object)
        h5.attrs["parcel_names"] = np.array(ref_fwd.parcel_names, dtype=object)
        h5.attrs["fs"] = cfg.simulate.fs
        h5.attrs["snr_db_range"] = (cfg.noise.snr_db_min, cfg.noise.snr_db_max)

        ds_s = h5.create_dataset("s", (args.n, P, T), dtype="f4",
                                 chunks=(min(args.batch, args.n), P, T), compression="lzf")
        h5.create_dataset("target_mask", data=target_mask, compression="lzf")
        grp = h5.create_group("montages")
        ds_x, ds_snr = {}, {}
        for name, fwd in montages.items():
            g = grp.create_group(name)
            g.attrs["ch_names"] = np.array(fwd.ch_names, dtype=object)
            ds_x[name] = g.create_dataset("x", (args.n, fwd.n_channels, T), dtype="f4",
                                          chunks=(min(args.batch, args.n), fwd.n_channels, T),
                                          compression="lzf")
            ds_snr[name] = g.create_dataset("snr_db", (args.n,), dtype="f4")

        rng = np.random.default_rng(seed + 303)
        for start in range(0, args.n, args.batch):
            stop = min(start + args.batch, args.n)
            b = stop - start
            if sdedit:
                s, start_idx, sig_used = sdedit_sources(
                    denoiser, normalizer, cfg, s_nmm[start:stop], args.sigma_edit,
                    device=device, seed=seed + 7 + start, batch_size=args.batch,
                    num_steps=args.num_steps, amp=args.amp)
                if start == 0:
                    h5.attrs["sdedit_start_idx"] = start_idx
                    h5.attrs["sdedit_sigma_used"] = sig_used
            else:
                cond_b = conditioner(torch.from_numpy(target_mask[start:stop]).to(device))
                s = sample_sources(denoiser, normalizer, cfg, b, P, T, device=device,
                                   seed=seed + 7 + start, batch_size=args.batch,
                                   cond=cond_b, guidance=args.guidance, amp=args.amp)
            s_rs = rescale_off_patch(s, patch_field[start:stop], alpha) if rescale_on else s
            ds_s[start:stop] = s_rs.astype(np.float32)
            for name, fwd in montages.items():
                pairs = make_pairs(fwd, s_rs, cfg.noise, rng)
                ds_x[name][start:stop] = pairs["x"].astype(np.float32)
                ds_snr[name][start:stop] = pairs["snr_db"]
            done = stop
            rate = done / max(time.time() - t_start, 1e-9)
            log.info("  %d/%d windows (%.2f win/s, eta %.0f min)",
                     done, args.n, rate, (args.n - done) / max(rate, 1e-9) / 60)

    dt = time.time() - t_start
    total_ch = sum(f.n_channels for f in montages.values())
    log.info("=" * 72)
    log.info("wrote %s: %d windows x %d montages (%d total channels) in %.1f min",
             out, args.n, len(montages), total_ch, dt / 60)
    log.info("  s (source) + target_mask (label) shared; per-montage x + snr_db; mode=%s", mode)


def _mchans(name: str) -> list[str]:
    import mne
    mo = mne.channels.make_standard_montage(name)
    fids = {"lpa", "rpa", "nasion", "nz", "fidnz", "fidt9", "fidt10"}
    return [ch for ch in mo.ch_names if ch.lower() not in fids]


if __name__ == "__main__":
    main()
