"""SDEdit from NMM starting points: does noised-NMM init preserve focality?

    uv run python scripts/19_sdedit.py --smoke
    uv run python scripts/19_sdedit.py

Phase 1 split the prior's behaviour precisely: the denoiser *preserves* focality
(rel_err ~0.001 handed a real focal source + noise) but cannot *create* it from
pure noise (focality 5.7 vs real ~42). SDEdit only ever asks for preserve: start
the reverse trajectory from a partially-noised NMM source rather than from noise,
so location and focal structure are present in the initialization and the sampler
never has to break symmetry from nothing.

Inference only, no retraining. The deliverable is the focality-vs-sigma_edit
curve: how large a `sigma_edit` still holds focality near real (~42) before it
collapses toward the from-noise value (~5.7).

Implementation note: all trajectories share ONE 64-step Karras schedule; SDEdit
starts at the schedule index whose sigma is `sigma_edit` and runs Heun down to 0.
Varying the *start index* (not a separate schedule) keeps step density identical
across the sweep, and the from-noise arm is exactly start_idx=0.

Arms/metrics per the plan: focality (primary, distributions), fidelity to the NMM
init, diversity across edits of one init, the change s_edit - s_nmm and its
row/null split (the Phase-3-relevant read), and a noise-only control (the init
without denoising) so low-sigma focality is not trivially self-fulfilling.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import load_config  # noqa: E402
from biodiff.evaluation.localization import effective_active_mask, peak_localization_error  # noqa: E402
from biodiff.evaluation.realism import focality_per_window  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.inverse.refine import (  # noqa: E402
    as_projector_tensor,
    build_trainable_denoiser,
    free_cuda,
    row_space_projector,
    set_requires_grad,
    split_obs_dark,
)
from biodiff.models.diffusion import karras_sigmas  # noqa: E402

log = logging.getLogger("sdedit")

# References measured on the imaging track (Phase 1/1b), drawn as horizontal lines.
REF = {"real_nmm": 42.0, "from_noise": 5.7, "loccond_w2": 37.8}


@torch.no_grad()
def _heun_from(denoiser, x, sigmas, start_idx, generator=None):
    """Heun reverse from sigmas[start_idx] down to 0. `x` already at sigmas[start_idx]."""
    n = len(sigmas) - 1
    for i in range(start_idx, n):
        sc, sn = sigmas[i], sigmas[i + 1]
        sig = sc.expand(x.shape[0])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x0 = denoiser(x, sig).float()
        d = (x - x0) / sc
        xn = x + (sn - sc) * d
        if sn > 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x0b = denoiser(xn, sn.expand(x.shape[0])).float()
            d2 = (xn - x0b) / sn
            xn = x + (sn - sc) * 0.5 * (d + d2)
        x = xn
    return x


@torch.no_grad()
def sdedit_batch(denoiser, s_norm, sigmas, start_idx, seed, device):
    """SDEdit a batch: x = s_norm + sigma_edit*noise, then denoise to 0.

    Returns (edited_norm, init_norm). init is the noised start (the noise-only
    control before denoising).
    """
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    noise = torch.randn(s_norm.shape, device=device, generator=gen)
    x_init = s_norm + sigmas[start_idx] * noise
    x_edit = _heun_from(denoiser, x_init.clone(), sigmas, start_idx, gen)
    return x_edit, x_init


def _row_null_fraction(delta: torch.Tensor, P_obs: torch.Tensor) -> tuple[float, float]:
    """Fraction of the change's power in the row space vs null space of L."""
    obs, dark = split_obs_dark(delta, P_obs)
    po = float(obs.pow(2).sum()); pd = float(dark.pow(2).sum())
    tot = po + pd + 1e-30
    return po / tot, pd / tot


def _timecourse_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Mean correlation of active-parcel time courses between a and b, per window."""
    out = []
    for i in range(len(a)):
        idx = np.flatnonzero(mask[i])
        if len(idx) == 0:
            continue
        x, y = a[i][idx].ravel(), b[i][idx].ravel()
        x = x - x.mean(); y = y - y.mean()
        d = np.sqrt((x @ x) * (y @ y))
        out.append(float((x @ y) / d) if d > 0 else 0.0)
    return float(np.mean(out)) if out else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--n-sources", type=int, default=64, help="held-out effective-active NMM windows")
    ap.add_argument("--n-edits", type=int, default=4, help="independent noise draws per source (diversity)")
    ap.add_argument("--num-steps", type=int, default=64, help="shared Karras schedule length")
    ap.add_argument("--start-idx", type=int, nargs="+", default=[0, 8, 16, 24, 32, 40, 48, 56],
                    help="schedule indices to start SDEdit from (0 = from-noise, high = near-fidelity)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phase3/sdedit.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.smoke:
        args.n_sources, args.n_edits, args.start_idx = 16, 2, [0, 24, 48]

    cfg = load_config(args.config)
    device = cfg.train.device
    fwd = load_or_build(cfg.forward, cfg.paths.cache_dir)
    P_obs = as_projector_tensor(row_space_projector(fwd.L)[0], device)
    rank = row_space_projector(fwd.L)[1]
    log.info("operator %s: %d ch | row rank %d | null %d", cfg.forward.montage, fwd.n_channels, rank,
             fwd.n_parcels - rank)

    den, normalizer, _ = build_trainable_denoiser(Path(args.ckpt), fwd, device)
    den.eval(); set_requires_grad(den, False)
    sigmas = karras_sigmas(cfg.diffusion, args.num_steps, device)

    # --- held-out NMM sources that actually ignite ---------------------------
    with h5py.File(cfg.paths.data_dir / "sources-test.h5", "r") as f:
        s_all = f["s"][:].astype(np.float32)
        amask = f["active_mask"][:].astype(bool)
    eff = effective_active_mask(s_all, amask)
    keep = np.flatnonzero(eff.any(axis=1))
    rng = np.random.default_rng(args.seed)
    take = np.sort(rng.choice(keep, size=min(args.n_sources, len(keep)), replace=False))
    s_nmm = s_all[take]                 # (N, P, T) nA*m
    eff_take = eff[take]
    log.info("%d effective-active NMM sources (of %d emitting / %d total)", len(take), len(keep), len(s_all))

    # reference arms (computed once)
    real_foc = focality_per_window(s_nmm)
    log.info("REAL NMM focality: max/med %.1f | parcels@50%% %.1f",
             float(np.median(real_foc["max_over_median_power"])),
             float(np.median(real_foc["parcels_holding_half_power"])))

    s_nmm_t = torch.from_numpy(s_nmm).to(device)
    s_norm = normalizer.forward(s_nmm_t)            # (N, P, T) normalized
    P = fwd.n_parcels

    report = {"config": vars(args), "operator": {"row_rank": rank, "null": P - rank},
              "references": REF,
              "real_nmm": {"max_over_median": float(np.median(real_foc["max_over_median_power"])),
                           "parcels_at_50": float(np.median(real_foc["parcels_holding_half_power"]))},
              "sweep": []}

    N, K = len(take), args.n_edits
    # index arrangement: repeat each source K times -> (N*K, P, T)
    rep = torch.repeat_interleave(s_norm, K, dim=0)
    eff_rep = np.repeat(eff_take, K, axis=0)
    s_nmm_rep = np.repeat(s_nmm, K, axis=0)

    for si in args.start_idx:
        t0 = time.time()
        sigma_edit = float(sigmas[si])
        edits, inits = [], []
        for b0 in range(0, rep.shape[0], args.batch):
            xe, xi = sdedit_batch(den, rep[b0:b0 + args.batch], sigmas, si, args.seed + si * 1000 + b0, device)
            edits.append(normalizer.inverse(xe)); inits.append(normalizer.inverse(xi))
        s_edit = torch.cat(edits, 0)                # (N*K, P, T) nA*m
        s_init = torch.cat(inits, 0)
        se_np = s_edit.cpu().numpy(); si_np = s_init.cpu().numpy()

        # A. focality of edit + noise-only control
        foc_e = focality_per_window(se_np)
        foc_ctrl = focality_per_window(si_np)
        # B. fidelity: peak lands in the init's effective-active set; time-course corr
        ple = peak_localization_error(se_np, eff_rep, fwd)
        hit1 = float(np.mean([eff_rep[i][np.argmax((se_np[i] ** 2).mean(-1))] for i in range(len(se_np))]))
        tc_corr = _timecourse_corr(se_np, s_nmm_rep, eff_rep)
        # C. diversity across the K edits of each source (RMS distance in nA*m)
        ed = s_edit.reshape(N, K, P, -1)
        div = []
        for a in range(K):
            for b in range(a + 1, K):
                div.append((ed[:, a] - ed[:, b]).pow(2).mean(dim=(1, 2)).sqrt())
        diversity = float(torch.stack(div).mean()) if div else 0.0
        src_rms = float(s_edit.pow(2).mean(dim=(1, 2)).sqrt().mean())
        # D/E. the change and its row/null split
        delta = s_edit - torch.from_numpy(s_nmm_rep).to(device)
        change_rms = float(delta.pow(2).mean(dim=(1, 2)).sqrt().mean())
        row_frac, null_frac = _row_null_fraction(delta, P_obs)

        row = {
            "start_idx": int(si), "sigma_edit": sigma_edit,
            "focality_max_over_median": float(np.median(foc_e["max_over_median_power"])),
            "focality_p25": float(np.percentile(foc_e["max_over_median_power"], 25)),
            "focality_p75": float(np.percentile(foc_e["max_over_median_power"], 75)),
            "parcels_at_50": float(np.median(foc_e["parcels_holding_half_power"])),
            "control_max_over_median": float(np.median(foc_ctrl["max_over_median_power"])),
            "peak_err_mm_median": float(np.nanmedian(ple)),
            "hit_at_1": hit1,
            "timecourse_corr": tc_corr,
            "diversity_rms": diversity, "source_rms": src_rms,
            "diversity_rel": diversity / max(src_rms, 1e-9),
            "change_rms": change_rms,
            "change_row_frac": row_frac, "change_null_frac": null_frac,
        }
        report["sweep"].append(row)
        log.info("sigma_edit %.3f (idx %2d): focality %.1f (ctrl %.1f) | par@50 %.0f | hit@1 %.2f corr %.2f | "
                 "div_rel %.2f | change_rms %.2f row/null %.2f/%.2f  [%.0fs]",
                 sigma_edit, si, row["focality_max_over_median"], row["control_max_over_median"],
                 row["parcels_at_50"], hit1, tc_corr, row["diversity_rel"], change_rms,
                 row_frac, null_frac, time.time() - t0)
        del s_edit, s_init, delta
        free_cuda()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    sw = sorted(report["sweep"], key=lambda r: r["sigma_edit"])
    log.info("=" * 78)
    log.info("VERDICT: focality should hold near real (%.0f) at low sigma_edit and collapse toward from-noise (%.1f).",
             REF["real_nmm"], REF["from_noise"])
    knee = None
    for r in sw:
        holds = r["focality_max_over_median"] >= 0.7 * report["real_nmm"]["max_over_median"]
        useful = holds and r["diversity_rel"] > 0.05 and r["control_max_over_median"] < r["focality_max_over_median"]
        if useful:
            knee = r["sigma_edit"]
        log.info("  sigma %.3f: focality %.1f | div_rel %.2f | %s",
                 r["sigma_edit"], r["focality_max_over_median"], r["diversity_rel"],
                 "USABLE" if useful else "")
    log.info("knee (largest usable sigma_edit with focality+diversity+non-trivial-denoising): %s",
             f"{knee:.3f}" if knee else "none found")


def _plot(report, path):
    sw = sorted(report["sweep"], key=lambda r: r["sigma_edit"])
    sig = [r["sigma_edit"] for r in sw]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    ax.plot(sig, [r["focality_max_over_median"] for r in sw], "o-", color="C0", label="SDEdit")
    ax.fill_between(sig, [r["focality_p25"] for r in sw], [r["focality_p75"] for r in sw], color="C0", alpha=0.15)
    ax.plot(sig, [r["control_max_over_median"] for r in sw], "s--", color="C7", label="noise-only control")
    for name, val in report["references"].items():
        ax.axhline(val, ls=":", lw=1, label=f"{name} ({val})")
    ax.set_xscale("log"); ax.set_xlabel("sigma_edit"); ax.set_ylabel("focality (max/median power)")
    ax.set_title("Focality vs sigma_edit"); ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(sig, [r["hit_at_1"] for r in sw], "o-", label="hit@1 (peak in init patch)")
    ax.plot(sig, [r["timecourse_corr"] for r in sw], "s-", label="active time-course corr")
    ax.plot(sig, [r["diversity_rel"] for r in sw], "^-", label="diversity (rel RMS)")
    ax.set_xscale("log"); ax.set_xlabel("sigma_edit"); ax.set_ylim(-0.05, 1.05)
    ax.set_title("Fidelity & diversity"); ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(sig, [r["change_row_frac"] for r in sw], "o-", color="C2", label="row space (observable)")
    ax.plot(sig, [r["change_null_frac"] for r in sw], "s-", color="C3", label="null space (dark)")
    ax.set_xscale("log"); ax.set_xlabel("sigma_edit"); ax.set_ylabel("fraction of change power")
    ax.set_title("Where SDEdit writes (change decomposition)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
