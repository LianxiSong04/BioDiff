"""Phase 3: the missing dark-RMS reference for the refinement trajectories.

    uv run python scripts/24_dark_reference.py --smoke
    uv run python scripts/24_dark_reference.py

Every refinement run (`15_lemon_refine.py`, `17_ensemble_refine.py`,
`18_conditioned_refine.py`) reports the prior's dark-subspace RMS per EM
iteration and calls it FROZEN when it stays near the base prior's own samples.
But that is not what the range-null M-step anchors the dark component to: the
target's null part comes from the base-regime POOL (sources-train.h5 windows,
`range_null_targets`), not from the prior's samples. If the pool's dark RMS
differs from the prior's, "frozen" and "pulled toward the pool" are
indistinguishable until the pool level is on the plot -- and a naive endpoint
below *both* is collapse, not a move toward either anchor.

This script measures the three reference levels under each operator the runs
used and lines the trajectories up against them.

Operators (built exactly as the refinement scripts build them; all avg-ref):
  lemon   standard_1005 / LEMON_CHANNELS (59 ch)          -- 15_lemon_refine.py
  hbn     GSN-HydroCel-128 / HBN_CHANNELS (128 ch)         -- 17 / 18
  union   row space of vstack([L_lemon, L_hbn])           -- 17 / 18

References per operator (dark and observable RMS, nA*m, mean over windows):
  pool        the base-regime pool: n_basepool windows of sources-train.h5, drawn
              as `rng = default_rng(seed); sorted(rng.choice(n, size, replace=False))`
              for seeds 0,1,2 (mean +- sd across seeds); plus the EXACT pool each
              run drew (its rng had already served the real-data index draws) and
              the first-B subset of it that `range_null_targets` actually used
  nmm_test    all held-out NMM windows of sources-test.h5
  base_prior  the base prior's own samples (runs/phase1/ckpt.pt, `sample_sources`)

Then per run: final dark RMS next to the matching pool and base-prior references
with signed distances, and a VERDICT on which anchor the refined prior sits
nearer and whether naive's endpoint fell below both.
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
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sample_sources  # noqa: E402
from biodiff.inverse.refine import (  # noqa: E402
    as_projector_tensor,
    build_trainable_denoiser,
    free_cuda,
    row_space_projector,
    set_requires_grad,
    subspace_rms,
)

log = logging.getLogger("p3dark")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]
HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]

# name -> (json file, operator its dark RMS was measured under, corpora its rng
# served before drawing the pool, how its trajectories are laid out)
RUNS = {
    "lemon_refine": ("runs/phase3/lemon_refine.json", "lemon", ("lemon",), "arms"),
    "ensemble_refine": ("runs/phase3/ensemble_refine.json", "union", ("lemon", "hbn"), "arms"),
    "conditioned_refine": ("runs/phase3/conditioned_refine.json", "union", ("lemon", "hbn"), "traj"),
    "conditioned_refine_v2": ("runs/phase3/conditioned_refine_v2.json", "union", ("lemon", "hbn"), "traj"),
}
# fixed series colors, shared with the refinement plots (identity never cycled)
COLORS = {"naive": "C3", "range_null": "C0", "lemon_branch": "C0", "hbn_branch": "C1"}


# --- operators ---------------------------------------------------------------
def build_operator(cfg, montage, channels):
    """Average-referenced lead field, as 15/17/18 build it (`L -= L.mean(0)`)."""
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=montage, channels=channels),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    return fwd


def build_projectors(cfg, device):
    fwd_l = build_operator(cfg, "standard_1005", LEMON_CHANNELS)
    fwd_h = build_operator(cfg, "GSN-HydroCel-128", HBN_CHANNELS)
    n_parcels = fwd_l.n_parcels
    P_l, rank_l = row_space_projector(fwd_l.L)
    P_h, rank_h = row_space_projector(fwd_h.L)
    P_u, rank_u = row_space_projector(np.vstack([fwd_l.L, fwd_h.L]))
    projectors = {"lemon": as_projector_tensor(P_l, device),
                  "hbn": as_projector_tensor(P_h, device),
                  "union": as_projector_tensor(P_u, device)}
    meta = {"lemon": {"n_channels": int(fwd_l.n_channels), "rank": rank_l, "dark_dim": n_parcels - rank_l},
            "hbn": {"n_channels": int(fwd_h.n_channels), "rank": rank_h, "dark_dim": n_parcels - rank_h},
            "union": {"n_channels": int(fwd_l.n_channels + fwd_h.n_channels), "rank": rank_u,
                      "dark_dim": n_parcels - rank_u}}
    for name, m in meta.items():
        log.info("operator %-5s | %3d ch | rank %3d | dark %3d", name, m["n_channels"], m["rank"], m["dark_dim"])
    return fwd_l, projectors, meta, n_parcels


# --- scoring -----------------------------------------------------------------
@torch.no_grad()
def score_windows(s_np, projectors, device, chunk=64):
    """Per-window dark/obs RMS under every operator. `s_np` (N, P, T) nA*m."""
    acc = {name: {"dark": [], "obs": []} for name in projectors}
    for s0 in range(0, len(s_np), chunk):
        s = torch.as_tensor(s_np[s0:s0 + chunk], device=device, dtype=torch.float32)
        for name, P in projectors.items():
            acc[name]["dark"].append(subspace_rms(s, P, dark=True).cpu().numpy())
            acc[name]["obs"].append(subspace_rms(s, P, dark=False).cpu().numpy())
        del s
    return {name: {k: np.concatenate(v) for k, v in d.items()} for name, d in acc.items()}


def summarize(per_window):
    """operator -> {dark_rms, obs_rms (means over windows), their window-sd, n}."""
    return {name: {"dark_rms": float(d["dark"].mean()), "obs_rms": float(d["obs"].mean()),
                   "dark_rms_window_sd": float(d["dark"].std()), "obs_rms_window_sd": float(d["obs"].std()),
                   "n": int(len(d["dark"]))} for name, d in per_window.items()}


def _sd(v):
    """Sample sd across seeds (0 when there is only one)."""
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def load_windows(h5_path, idx=None):
    """Windows `idx` (sorted 1-D, as h5py requires) or every window when None."""
    with h5py.File(h5_path, "r") as f:
        return (f["s"][:] if idx is None else f["s"][np.asarray(idx)]).astype(np.float32)


def fresh_pool(h5_path, n_basepool, seed):
    """The refinement scripts' pool pattern from a fresh generator."""
    rng = np.random.default_rng(seed)
    with h5py.File(h5_path, "r") as f:
        n = f["s"].shape[0]
    return np.sort(rng.choice(n, size=min(n_basepool, n), replace=False))


def exact_pool(h5_path, run_cfg, corpora, splits):
    """Replay the run's rng: its real-data index draws came first, then the pool.

    `splits` : corpus -> (train_idx, val_idx) of the real corpus; the draws are
    `choice(tr, n_refine)` then `choice(va, n_real)` per corpus (15 / 17 / 18 all
    do exactly this, in corpus order), so state consumption is reproduced by
    repeating them on the same arrays.
    """
    rng = np.random.default_rng(run_cfg["seed"])
    for c in corpora:
        tr, va = splits[c]
        rng.choice(tr, size=min(run_cfg["n_refine"], len(tr)), replace=False)
        rng.choice(va, size=min(run_cfg["n_real"], len(va)), replace=False)
    with h5py.File(h5_path, "r") as f:
        n = f["s"].shape[0]
    return np.sort(rng.choice(n, size=min(run_cfg["n_basepool"], n), replace=False))


def sample_base_prior(ckpt, fwd, cfg, n, steps, batch, seed, device):
    """Base prior samples (nA*m); one OOM retry after 60 s since the GPU may be shared."""
    den, normalizer, _ = build_trainable_denoiser(Path(ckpt), fwd, device)
    den.eval()
    set_requires_grad(den, False)
    n_times = int(round(cfg.simulate.window_sec * cfg.simulate.fs))
    for attempt in (0, 1):
        try:
            s = sample_sources(den, normalizer, cfg, n, fwd.n_parcels, n_times, device=device,
                               seed=seed, batch_size=batch, num_steps=steps, amp=True)
            break
        except torch.cuda.OutOfMemoryError:
            if attempt:
                raise
            log.warning("CUDA OOM while sampling; waiting 60 s and retrying once")
            free_cuda()
            time.sleep(60)
    del den
    free_cuda()
    return s


# --- trajectories ------------------------------------------------------------
def load_trajectories(path, layout):
    """series name -> list of dark RMS per EM iteration (iter 0 = base), plus base."""
    with open(path) as f:
        rep = json.load(f)
    if layout == "arms":
        series = {arm: [r["dark_rms"] for r in traj] for arm, traj in rep["arms"].items()}
        base = rep["base"]["dark_rms"]
    else:  # 18: one range-null run, two population branches scored under the union projector
        series = {"lemon_branch": [r["lemon_dark"] for r in rep["traj"]],
                  "hbn_branch": [r["hbn_dark"] for r in rep["traj"]]}
        base = rep["base"]["lemon_dark"]
    return rep["config"], series, base


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--ckpt", default="runs/phase1/ckpt.pt")
    ap.add_argument("--lemon", default="data/lemon_ec.h5", help="real corpus (split only, for exact pools)")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--n-basepool", type=int, default=512)
    ap.add_argument("--pool-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sample-n", type=int, default=192)
    ap.add_argument("--sample-batch", type=int, default=8)
    ap.add_argument("--num-steps", type=int, default=32)
    ap.add_argument("--sample-seed", type=int, default=100)
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--out", default="runs/phase3/dark_reference.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("biodiff.generate").setLevel(logging.DEBUG)  # per-batch sampling progress
    if args.smoke:
        args.n_basepool, args.sample_n, args.num_steps = 64, 16, 8
        if args.out == "runs/phase3/dark_reference.json":
            args.out = "runs/phase3/dark_reference_smoke.json"

    cfg = load_config(args.config)
    device = cfg.train.device if torch.cuda.is_available() else "cpu"
    train_h5 = cfg.paths.data_dir / "sources-train.h5"
    test_h5 = cfg.paths.data_dir / "sources-test.h5"

    fwd_l, projectors, op_meta, n_parcels = build_projectors(cfg, device)
    report = {"config": vars(args), "operators": op_meta, "references": {}, "exact_pools": {}, "runs": {}}

    # === 1. references ======================================================
    t0 = time.time()
    per_seed = []
    for seed in args.pool_seeds:
        idx = fresh_pool(train_h5, args.n_basepool, seed)
        sc = summarize(score_windows(load_windows(train_h5, idx), projectors, device))
        per_seed.append({"seed": seed, "idx_head": idx[:5].tolist(), **sc})
        log.info("pool seed %d (%d win): %s  [%.0fs]", seed, len(idx),
                 " | ".join(f"{op} dark {sc[op]['dark_rms']:.3f} obs {sc[op]['obs_rms']:.3f}" for op in sc),
                 time.time() - t0)
    nmm = summarize(score_windows(load_windows(test_h5), projectors, device))
    log.info("nmm_test (%d win): %s", nmm["lemon"]["n"],
             " | ".join(f"{op} dark {nmm[op]['dark_rms']:.3f} obs {nmm[op]['obs_rms']:.3f}" for op in nmm))
    free_cuda()

    t0 = time.time()
    s_prior = sample_base_prior(args.ckpt, fwd_l, cfg, args.sample_n, args.num_steps,
                                args.sample_batch, args.sample_seed, device)
    prior = summarize(score_windows(s_prior, projectors, device))
    log.info("base_prior (%d win, %d steps, seed %d): %s  [%.0fs]", len(s_prior), args.num_steps,
             args.sample_seed, " | ".join(f"{op} dark {prior[op]['dark_rms']:.3f} obs {prior[op]['obs_rms']:.3f}"
                                         for op in prior), time.time() - t0)
    del s_prior
    free_cuda()

    for op in projectors:
        dark = np.array([p[op]["dark_rms"] for p in per_seed])
        obs = np.array([p[op]["obs_rms"] for p in per_seed])
        report["references"][op] = {
            "pool": {"dark_rms": float(dark.mean()), "dark_rms_sd_seeds": _sd(dark),
                     "obs_rms": float(obs.mean()), "obs_rms_sd_seeds": _sd(obs),
                     "n_per_seed": args.n_basepool, "per_seed": [{"seed": p["seed"], **p[op]} for p in per_seed]},
            "nmm_test": nmm[op],
            "base_prior": prior[op],
        }

    # === 2. the exact pool each run drew ===================================
    splits = {}
    for name, path in (("lemon", args.lemon), ("hbn", args.hbn)):
        if Path(path).exists():
            with h5py.File(path, "r") as f:
                sp = f["split"][:]
            splits[name] = (np.flatnonzero(sp == 0), np.flatnonzero(sp == 1))
        else:
            log.warning("%s missing: exact pools for runs that used it will be skipped", path)
    exact_cache = {}

    # === 3. trajectories vs references =====================================
    for run in args.runs:
        path, op, corpora, layout = RUNS[run]
        if not Path(path).exists():
            log.warning("%s missing, skipping run %s", path, run)
            continue
        run_cfg, series, run_base = load_trajectories(path, layout)
        ref = report["references"][op]
        entry = {"operator": op, "run_base_dark_rms": run_base, "series": {}}

        if all(c in splits for c in corpora):
            idx = exact_pool(train_h5, run_cfg, corpora, splits)
            n_anchor = run_cfg["n_refine"] * len(corpora)  # posterior count -> s_base[:B]
            key = (tuple(idx.tolist()), n_anchor)
            if key not in exact_cache:
                pw = score_windows(load_windows(train_h5, idx), projectors, device)
                exact_cache[key] = {"all": summarize(pw),
                                    "anchor": summarize({o: {k: v[:n_anchor] for k, v in d.items()} for o, d in pw.items()})}
            ex = exact_cache[key]
            entry["exact_pool"] = {"n": int(len(idx)), "idx_head": idx[:5].tolist(), **ex["all"][op]}
            entry["exact_anchor"] = {"n": n_anchor, **ex["anchor"][op]}
            report["exact_pools"][run] = {"operator": op, "pool": ex["all"][op], "anchor_first_B": ex["anchor"][op]}
            pool_level, pool_kind = ex["all"][op]["dark_rms"], "exact_pool"
        else:
            pool_level, pool_kind = ref["pool"]["dark_rms"], "seed_mean"

        for sname, traj in series.items():
            fin = traj[-1]
            d_pool, d_prior = fin - pool_level, fin - ref["base_prior"]["dark_rms"]
            entry["series"][sname] = {
                "dark_rms_traj": traj, "final_dark_rms": fin, "d_run_base": fin - run_base,
                "pool_dark_rms": pool_level, "pool_level_kind": pool_kind,
                "base_prior_dark_rms": ref["base_prior"]["dark_rms"],
                "d_pool": d_pool, "d_base_prior": d_prior,
                "nearer": "pool" if abs(d_pool) < abs(d_prior) else "base_prior",
                "below_both": bool(fin < min(pool_level, ref["base_prior"]["dark_rms"])),
            }
        report["runs"][run] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    _plot(report, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    _verdict(report)


def _verdict(report):
    log.info("=" * 78)
    log.info("REFERENCES (dark RMS, nA*m): pool = the range-null M-step's dark anchor; base_prior = the prior's own samples")
    for op, r in report["references"].items():
        log.info("  %-5s (dark %3d) pool %.3f +- %.3f (seeds) | nmm_test %.3f | base_prior %.3f || obs: pool %.3f nmm %.3f prior %.3f",
                 op, report["operators"][op]["dark_dim"], r["pool"]["dark_rms"], r["pool"]["dark_rms_sd_seeds"],
                 r["nmm_test"]["dark_rms"], r["base_prior"]["dark_rms"],
                 r["pool"]["obs_rms"], r["nmm_test"]["obs_rms"], r["base_prior"]["obs_rms"])
    log.info("=" * 78)
    log.info("VERDICT: does each refined prior's dark RMS sit nearer the pool (M-step anchor) or the base prior's samples?")
    for run, e in report["runs"].items():
        ex = e.get("exact_pool")
        log.info("  %s [%s]: run's own base %.3f | base_prior ref %.3f | pool %s%s", run, e["operator"],
                 e["run_base_dark_rms"], e["series"][next(iter(e["series"]))]["base_prior_dark_rms"],
                 f"exact {ex['dark_rms']:.3f} (first-B anchor {e['exact_anchor']['dark_rms']:.3f})" if ex
                 else f"{report['references'][e['operator']]['pool']['dark_rms']:.3f} (seed-mean)",
                 "" if ex else "")
        for sname, s in e["series"].items():
            log.info("    %-12s final %.3f (%+.3f from run base) | d_pool %+.3f | d_base_prior %+.3f -> nearer %s | below both refs: %s",
                     sname, s["final_dark_rms"], s["d_run_base"], s["d_pool"], s["d_base_prior"],
                     s["nearer"].upper(), "YES" if s["below_both"] else "no")


def _plot(report, path):
    runs = list(report["runs"])
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.6), squeeze=False)
    for ax, run in zip(axes[0], runs):
        e = report["runs"][run]
        op = e["operator"]
        ref = report["references"][op]
        for sname, s in e["series"].items():
            its = np.arange(len(s["dark_rms_traj"]))
            ax.plot(its, s["dark_rms_traj"], "o-", color=COLORS.get(sname, "k"), lw=2, ms=5, label=sname)
        pool = e["exact_pool"]["dark_rms"] if "exact_pool" in e else ref["pool"]["dark_rms"]
        sd = ref["pool"]["dark_rms_sd_seeds"]
        ax.axhspan(pool - sd, pool + sd, color="0.85", lw=0)
        ax.axhline(pool, color="0.35", ls="-", lw=1.2, label="pool (M-step anchor)")
        ax.axhline(ref["base_prior"]["dark_rms"], color="0.35", ls=":", lw=1.4, label="base prior samples")
        ax.axhline(ref["nmm_test"]["dark_rms"], color="0.35", ls="-.", lw=1, label="NMM test set")
        ax.set_xlabel("EM iteration")
        ax.set_ylabel("prior dark-subspace RMS (nA*m)")
        ax.set_title(f"{run}\n{op} operator, dark dim {report['operators'][op]['dark_dim']}", fontsize=10)
        ax.set_xticks(np.arange(max(len(s["dark_rms_traj"]) for s in e["series"].values())))
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
