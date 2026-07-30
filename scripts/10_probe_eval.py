"""G3 evaluation: linear-probe a frozen encoder on the downstream tasks.

    uv run python scripts/10_probe_eval.py --arms scratch biophysical ablated

The decisive comparison. Each arm's frozen encoder produces a fixed embedding
per window; a linear probe (logistic regression) is fit on the downstream train
split at several label budgets and scored on the held-out test split. Because
the encoder is frozen, what differs across arms is representation quality, not
fine-tuning capacity.

The thesis lives in the interaction: biophysical pretraining should lift the
spatial (lobe x hemi) task more than the temporal (regime) one, and should beat
the topography-ablated arm specifically on the spatial task. Metrics are balanced
accuracy (classes are imbalanced by cortical area) with bootstrap CIs over the
test split, averaged across probe seeds.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiff.config import load_config  # noqa: E402
from biodiff.fm import ConvEncoder  # noqa: E402

log = logging.getLogger("probe")

TASKS = {"region": "y_region", "regime": "y_regime"}


def balanced_accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class recall -- robust to the cortical-area class imbalance."""
    recalls = []
    for c in np.unique(y_true):
        m = y_true == c
        recalls.append(float((y_pred[m] == c).mean()))
    return float(np.mean(recalls))


def fit_linear_probe(emb_tr: np.ndarray, y_tr: np.ndarray, n_classes: int,
                     device: str, seed: int, steps: int = 400, wd: float = 1e-3) -> torch.Tensor:
    """Class-balanced multinomial logistic regression (frozen-encoder linear probe).

    Full-batch Adam on a single linear layer -- the training set is small (<=full
    downstream split) so this is exact and deterministic given the seed. Class
    weights invert class frequency, the torch equivalent of `class_weight=balanced`.
    """
    torch.manual_seed(seed)
    Xt = torch.from_numpy(emb_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    counts = torch.bincount(yt, minlength=n_classes).float().clamp_min(1.0)
    weight = (counts.sum() / (n_classes * counts)).to(device)
    lin = torch.nn.Linear(Xt.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05, weight_decay=wd)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)
    for _ in range(steps):
        opt.zero_grad()
        lossf(lin(Xt), yt).backward()
        opt.step()
    return lin


@torch.no_grad()
def probe_predict(lin: torch.nn.Module, emb: np.ndarray, device: str) -> np.ndarray:
    return lin(torch.from_numpy(emb.astype(np.float32)).to(device)).argmax(1).cpu().numpy()


@torch.no_grad()
def embed_all(encoder: ConvEncoder, x: np.ndarray, device: str, batch: int = 128) -> np.ndarray:
    encoder.eval()
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch].astype(np.float32)).to(device)
        out.append(encoder.embed(xb).cpu().numpy())
    return np.concatenate(out, 0)


def _bootstrap_bacc(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = [balanced_accuracy_score(y_true[idx], y_pred[idx])
            for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--downstream", type=str, default="data/downstream_biosemi128.h5")
    ap.add_argument("--arms", type=str, nargs="+", default=["scratch", "biophysical", "ablated"])
    ap.add_argument("--tasks", type=str, nargs="+", default=["region", "regime"])
    ap.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 500, -1], help="-1 = full train split")
    ap.add_argument("--probe-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--config", type=str, default="configs/phase1_loccond.yaml")
    ap.add_argument("--ckpt-dir", type=str, default="runs/g3")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    device = cfg.train.device

    with h5py.File(args.downstream, "r") as f:
        x = f["x"][:]
        split = f["split"][:]
        labels = {t: f[TASKS[t]][:] for t in args.tasks}
        n_region = len(f.attrs["region_class_names"])
        x_ood = f["x_ood_test"][:] if "x_ood_test" in f else None  # test split, mismatch head model
    tr, te = split == 0, split == 2
    log.info("downstream %s: %d train, %d test | region chance %.2f | OOD %s",
             args.downstream, int(tr.sum()), int(te.sum()), 1.0 / n_region,
             "yes" if x_ood is not None else "no")

    report: dict = {"downstream": args.downstream, "arms": {}, "chance": {"region": 1.0 / n_region, "regime": 0.5}}

    for arm in args.arms:
        ckpt = torch.load(Path(args.ckpt_dir) / f"encoder_{arm}.pt", map_location=device, weights_only=False)
        enc = ConvEncoder(ckpt["n_channels"]).to(device)
        enc.load_state_dict(ckpt["encoder"])
        emb = embed_all(enc, x, device)  # (N, E)
        # standardize embedding dims on the train split (probe conditioning)
        mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
        emb = (emb - mu) / sd
        emb_ood = (embed_all(enc, x_ood, device) - mu) / sd if x_ood is not None else None
        report["arms"][arm] = {}
        for task in args.tasks:
            y = labels[task]
            n_cls = int(y.max()) + 1
            report["arms"][arm][task] = {}
            for bud in args.budgets:
                accs, los, his, ood_accs = [], [], [], []
                for ps in args.probe_seeds:
                    rng = np.random.default_rng(ps)
                    tr_idx = np.flatnonzero(tr)
                    if bud > 0 and bud < len(tr_idx):
                        sub = rng.choice(tr_idx, bud, replace=False)
                    else:
                        sub = tr_idx
                    lin = fit_linear_probe(emb[sub], y[sub], n_cls, device, seed=ps)
                    pred = probe_predict(lin, emb[te], device)
                    accs.append(balanced_accuracy_score(y[te], pred))
                    lo, hi = _bootstrap_bacc(y[te], pred, args.n_boot, seed=ps)
                    los.append(lo)
                    his.append(hi)
                    if emb_ood is not None:
                        ood_accs.append(balanced_accuracy_score(y[te], probe_predict(lin, emb_ood, device)))
                b = len(tr_idx) if bud < 0 else bud
                cell = {
                    "balanced_acc_mean": float(np.mean(accs)),
                    "balanced_acc_std": float(np.std(accs)),
                    "ci_lo": float(np.mean(los)), "ci_hi": float(np.mean(his)),
                    "n_seeds": len(args.probe_seeds),
                }
                if ood_accs:
                    cell["ood_balanced_acc_mean"] = float(np.mean(ood_accs))
                report["arms"][arm][task][str(b)] = cell
                log.info("%-12s %-7s budget %5d | bal-acc %.3f +-%.3f  CI[%.3f,%.3f]%s",
                         arm, task, b, np.mean(accs), np.std(accs), np.mean(los), np.mean(his),
                         "" if not ood_accs else f" | OOD {np.mean(ood_accs):.3f}")

    # --- the interaction: biophysical lift on spatial vs temporal --------
    if {"scratch", "biophysical"}.issubset(report["arms"]) and {"region", "regime"}.issubset(args.tasks):
        interaction = {}
        for task in ("region", "regime"):
            buds = report["arms"]["biophysical"][task]
            lifts = {b: report["arms"]["biophysical"][task][b]["balanced_acc_mean"]
                     - report["arms"]["scratch"][task][b]["balanced_acc_mean"] for b in buds}
            interaction[task] = lifts
        report["interaction_biophysical_minus_scratch"] = interaction
        log.info("=" * 78)
        for task in ("region", "regime"):
            log.info("lift (biophysical - scratch) %-7s: %s", task,
                     {b: round(v, 3) for b, v in interaction[task].items()})
        if "ablated" in report["arms"]:
            phys = {b: report["arms"]["biophysical"]["region"][b]["balanced_acc_mean"]
                    - report["arms"]["ablated"]["region"][b]["balanced_acc_mean"]
                    for b in report["arms"]["biophysical"]["region"]}
            report["physics_effect_region_biophysical_minus_ablated"] = phys
            log.info("physics effect (biophysical - ablated) region: %s", {b: round(v, 3) for b, v in phys.items()})

    out = Path(args.out) if args.out else Path(args.downstream).with_name("g3_probe.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    log.info("wrote %s", out)
    try:
        _plot(report, args.tasks, out.with_suffix(".png"))
        log.info("wrote %s", out.with_suffix(".png"))
    except Exception as e:  # plotting is a convenience, never fail the eval on it
        log.warning("plot skipped: %s", e)


def _plot(report: dict, tasks: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = list(report["arms"])
    colors = {"scratch": "C7", "biophysical": "C0", "ablated": "C3"}
    fig, axes = plt.subplots(1, len(tasks) + 1, figsize=(6 * (len(tasks) + 1), 5))
    for ax, task in zip(axes[:len(tasks)], tasks):
        for arm in arms:
            cells = report["arms"][arm][task]
            buds = sorted(int(b) for b in cells)
            mean = [cells[str(b)]["balanced_acc_mean"] for b in buds]
            lo = [cells[str(b)]["ci_lo"] for b in buds]
            hi = [cells[str(b)]["ci_hi"] for b in buds]
            ax.plot(buds, mean, "o-", color=colors.get(arm, None), label=arm)
            ax.fill_between(buds, lo, hi, color=colors.get(arm, None), alpha=0.15)
        ax.axhline(report["chance"][task], color="k", ls=":", lw=1, label="chance")
        ax.set_xscale("log")
        ax.set_xlabel("labeled training windows")
        ax.set_ylabel("balanced accuracy")
        ax.set_title(f"{task} ({'spatial' if task == 'region' else 'temporal'})")
        ax.legend(fontsize=8)

    ax = axes[-1]
    inter = report.get("interaction_biophysical_minus_scratch", {})
    for task in tasks:
        if task in inter:
            buds = sorted(int(b) for b in inter[task])
            ax.plot(buds, [inter[task][str(b)] for b in buds], "s-", label=f"{task}")
    ax.axhline(0, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("labeled training windows")
    ax.set_ylabel("balanced-acc lift (biophysical - scratch)")
    ax.set_title("Pretraining lift: spatial vs temporal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
