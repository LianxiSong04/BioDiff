#!/usr/bin/env python
"""Paper tables and figures from the result JSONs (CPU only, matplotlib Agg).

Reads the files named in the README's claims and writes

    paper/tables/b3_transfer.md   T1  HBN sex / age for every arm of every simulator generation
    paper/tables/seizure.md       T2  CHB-MIT and Siena per-patient AUROC, pre-registered contrasts
    paper/tables/realism.md       T3  B1 MMD over null, B2 spectral errors, corpus spectra of every B3 arm
    paper/tables/pretexts.md      T4  masked vs hardened contrastive vs short forecast
    paper/tables/collapse.md      T5  ten-generation self-retraining, six arms
    paper/figures/realism_vs_utility.png  F1
    paper/figures/transfer_bars.png       F2
    paper/figures/seizure_bars.png        F3
    paper/figures/collapse.png            F4

Every block tolerates a missing file: it logs and skips. Nothing here touches
CUDA or any repo file outside paper/. Run from the repo root:

    CUDA_VISIBLE_DEVICES="" uv run python scripts/32_paper_figures.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
TAB_DIR = ROOT / "paper" / "tables"

# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

NOTES: list[str] = []


def log(msg: str) -> None:
    print(msg)
    NOTES.append(msg)


def load(rel: str):
    p = ROOT / rel
    if not p.exists():
        log(f"[skip] missing {rel}")
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        log(f"[skip] unreadable {rel}: {e}")
        return None


def f3(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.3f}"


def s3(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.3f}"


def ci(l) -> str:
    if not l:
        return ""
    return f"[{l[0]:.3f}, {l[1]:.3f}]"


def sci(l) -> str:
    if not l:
        return ""
    return f"[{l[0]:+.3f}, {l[1]:+.3f}]"


def val_ci(x, l) -> str:
    return f"{f3(x)} {ci(l)}".strip()


def diff_ci(x, l) -> str:
    return f"{s3(x)} {sci(l)}".strip()


def mean_sd(vals):
    """Mean and population sd over training seeds (the README's seed sd)."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = statistics.mean(vals)
    sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def md_table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_table(name: str, parts) -> Path:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    p = TAB_DIR / name
    p.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    log(f"[write] {p.relative_to(ROOT)}")
    return p


def save_fig(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"[write] {p.relative_to(ROOT)}")
    return p


# palette (fixed categorical order; see the dataviz reference palette)
PAL = {
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "magenta": "#e87ba4",
    "green": "#008300",
    "violet": "#6250d6",
    "red": "#e34948",
}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"

plt.rcParams.update(
    {
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "figure.dpi": 150,
    }
)

# ----------------------------------------------------------------------------
# arm vocabularies
# ----------------------------------------------------------------------------

B3_ARMS = [
    "scratch",
    "pink_synth",
    "pinkreal_synth",
    "base_synth",
    "base_sdedit",
    "cond_sdedit",
    "spectral_only",
    "real_pretrain",
]
B3_LABEL = {
    "scratch": "scratch (no pretraining)",
    "pink_synth": "pink 1/f sources through L",
    "pinkreal_synth": "pink sources at the real exponent",
    "base_synth": "prior from noise",
    "base_sdedit": "prior, edit path",
    "base_sdedit_repeat": "prior, edit path (repeated test-split starts)",
    "cond_sdedit": "refined prior, edit path (corrector)",
    "cond_sdedit_repeat": "refined prior, edit path (repeated test-split starts)",
    "spectral_only": "prior, spectrum tilted, no diffusion",
    "real_pretrain": "real HBN",
}
B3_SHORT = {
    "scratch": "scratch",
    "pink_synth": "pink",
    "pinkreal_synth": "pink@real",
    "base_synth": "prior/noise",
    "base_sdedit": "prior/edit",
    "base_sdedit_repeat": "prior/edit (repeat)",
    "cond_sdedit": "refined/edit",
    "cond_sdedit_repeat": "refined/edit (repeat)",
    "spectral_only": "tilted",
    "real_pretrain": "real HBN",
}
EDIT_ARMS = {"base_sdedit", "cond_sdedit"}
SIM_ARMS = ["base_synth", "base_sdedit", "cond_sdedit", "spectral_only"]

B3_GENS = [
    dict(key="phase1", label="Phase 1", files=["runs/phase3/b3_controls.json"], edit_files=None, marker="o"),
    dict(key="broadband", label="Broadband", files=["runs/phase4/b3_controls.json"], edit_files=None, marker="s"),
    dict(
        key="alpha",
        label="Alpha-tamed",
        files=[
            "runs/phase5/b3_controls.json",
            "runs/phase5/b3_controls_s1.json",
            "runs/phase5/b3_controls_s2.json",
        ],
        edit_files=[
            "runs/phase5/b3_controls_trainstarts.json",
            "runs/phase5/b3_controls_trainstarts_s1.json",
            "runs/phase5/b3_controls_trainstarts_s2.json",
        ],
        marker="^",
    ),
    dict(key="regime", label="9 Hz regime", files=["runs/phase6/b3_controls.json"], edit_files=None, marker="D"),
    dict(
        key="regime_clean",
        label="9 Hz clean (Phase 6b), recalibrated corpus",
        files=["runs/phase6b/b3_controls.json"],
        edit_files=None,
        marker="P",
        optional=True,
    ),
]

SEIZ_ARMS = [
    "scratch",
    "pink_synth",
    "pinkreal_synth",
    "sim_bg",
    "sim_nmm",
    "base_synth",
    "base_sdedit",
    "alt_synth",
    "real_pretrain",
]
SEIZ_LABEL = {
    "scratch": "scratch (no pretraining)",
    "pink_synth": "pink 1/f sources through L",
    "pinkreal_synth": "pink sources at the real exponent",
    "sim_bg": "simulator, background only (no patches)",
    "sim_nmm": "simulator with its spike and seizure patches",
    "base_synth": "9 Hz regime prior from noise",
    "base_sdedit": "9 Hz regime prior, edit path on the simulator windows",
    "alt_synth": "alpha-tamed prior from noise",
    "real_pretrain": "real interictal EEG of the training-fold patients",
}
SEIZ_SHORT = {
    "scratch": "scratch",
    "pink_synth": "pink",
    "pinkreal_synth": "pink@real",
    "sim_bg": "sim, no patches",
    "sim_nmm": "sim + patches",
    "base_synth": "9 Hz/noise",
    "base_sdedit": "9 Hz/edit",
    "alt_synth": "alpha-tamed/noise",
    "real_pretrain": "real interictal",
}
PREREG_CONTRASTS = [
    "sim_nmm-pinkreal_synth",
    "sim_nmm-sim_bg",
    "base_synth-sim_nmm",
    "base_sdedit-sim_nmm",
    "real_pretrain-pinkreal_synth",
]


def short_label(key: str, vocab) -> str:
    a, b = key.split("-", 1)
    return f"{vocab.get(a, a)} minus {vocab.get(b, b)}"


# ----------------------------------------------------------------------------
# B3 collection
# ----------------------------------------------------------------------------


def arm_rec(d, arm, seed, src):
    a = d["arms"][arm]
    cs = d.get("corpus_stats", {}).get(arm, {})
    return dict(
        seed=seed,
        src=src,
        sex=a["sex_bacc"],
        sex_ci=a.get("sex_subj_ci"),
        sex_sd=a.get("sex_seed_sd"),
        age=a["age_r"],
        age_ci=a.get("age_subj_ci"),
        age_sd=a.get("age_seed_sd"),
        exp=cs.get("exponent"),
        alpha=cs.get("alpha_pw"),
        amp=cs.get("amp_uV"),
        mse=a.get("pretrain_mse"),
    )


def con_rec(key, c, seed, src, note=""):
    return dict(
        key=key,
        seed=seed,
        src=src,
        note=note,
        sex=c["sex_diff"],
        sex_ci=c.get("sex_ci"),
        age=c["age_diff"],
        age_ci=c.get("age_ci"),
    )


def collect_b3(gen):
    arms: dict[str, list] = {}
    contrasts: list = []
    meta = None
    multi = len(gen["files"]) > 1
    for i, f in enumerate(gen["files"]):
        d = load(f)
        if d is None:
            continue
        seed = i if multi else 0
        if meta is None:
            rp = d.get("corpus_stats", {}).get("real_pretrain", {})
            meta = dict(
                n_val=d.get("n_val"),
                n_subj=d.get("n_val_subjects"),
                real_exp=rp.get("exponent"),
                real_alpha=rp.get("alpha_pw"),
                pre_seeds=d.get("config", {}).get("pretrain_seeds"),
                probe_seeds=d.get("config", {}).get("probe_seeds"),
                config=d.get("config", {}).get("config"),
                ckpt=d.get("config", {}).get("base_ckpt"),
            )
        for a in d["arms"]:
            if gen["edit_files"] and a in EDIT_ARMS:
                arms.setdefault(a + "_repeat", []).append(arm_rec(d, a, seed, f))
            else:
                arms.setdefault(a, []).append(arm_rec(d, a, seed, f))
        for k, c in d.get("contrasts", {}).items():
            touches_edit = c["a"] in EDIT_ARMS or c["b"] in EDIT_ARMS
            note = " (repeated test-split starts)" if (gen["edit_files"] and touches_edit) else ""
            contrasts.append(con_rec(k, c, seed, f, note))
    for i, f in enumerate(gen["edit_files"] or []):
        d = load(f)
        if d is None:
            continue
        for a in d["arms"]:
            if a in EDIT_ARMS:
                arms.setdefault(a, []).append(arm_rec(d, a, i, f))
        for k, c in d.get("contrasts", {}).items():
            if c["a"] in EDIT_ARMS or c["b"] in EDIT_ARMS:
                contrasts.append(con_rec(k, c, i, f, " (distinct training-split starts)"))
    return dict(arms=arms, contrasts=contrasts, meta=meta, label=gen["label"], key=gen["key"], marker=gen["marker"])


def cell_score(recs, which):
    """Format a sex or age cell: single seed -> value [CI]; several -> mean (sd) over seeds."""
    if not recs:
        return "n/a"
    vals = [r[which] for r in recs]
    if len(recs) == 1 or max(vals) - min(vals) < 1e-9:
        # one seed, or a cached control that is identical across seed files
        return val_ci(recs[0][which], recs[0][which + "_ci"])
    m, sd = mean_sd(vals)
    return f"{f3(m)} (sd {f3(sd)}, {len(vals)} seeds)"


# ----------------------------------------------------------------------------
# T1 b3_transfer.md
# ----------------------------------------------------------------------------


def build_t1(gens):
    parts = ["# T1. Transfer to real HBN: sex balanced accuracy and age Pearson r, every arm of every simulator generation"]
    meta = next((g["meta"] for g in gens if g["meta"]), None)
    if meta:
        parts.append(
            f"Held-out set: {meta['n_val']} windows from {meta['n_subj']} subjects; pretraining seeds "
            f"{meta['pre_seeds']} x probe seeds {meta['probe_seeds']} per arm; 95% subject-level bootstrap CIs. "
            "Controls (scratch, pink, pink at the real exponent, real HBN) are cached once and identical across generations."
        )
    srcs = []
    for g in B3_GENS:
        srcs += g["files"] + (g["edit_files"] or [])
    parts.append("Sources: " + ", ".join(srcs))

    # T1a headline
    rows = []
    for g in gens:
        if not g["arms"]:
            continue
        order = B3_ARMS + ["base_sdedit_repeat", "cond_sdedit_repeat"]
        for a in order:
            recs = g["arms"].get(a)
            if not recs:
                continue
            rows.append([g["label"], B3_LABEL.get(a, a), cell_score(recs, "sex"), cell_score(recs, "age"), len(recs)])
    parts.append(
        "## T1a. Arm scores\n\nSingle-seed cells: value [subject CI]. Multi-seed cells: mean over training seeds (population sd); the per-seed values with their CIs are in T1b. "
        "Cached controls appear once per generation with their CI even where several seed files were read.\n\n"
        + md_table(["Generation", "Pretraining corpus", "Sex balanced accuracy", "Age Pearson r", "Files read"], rows)
    )

    # T1b per seed for multi-seed arms
    rows = []
    for g in gens:
        for a, recs in g["arms"].items():
            if len(recs) < 2:
                continue
            for r in recs:
                rows.append(
                    [g["label"], B3_LABEL.get(a, a), r["seed"], val_ci(r["sex"], r["sex_ci"]), val_ci(r["age"], r["age_ci"]), r["src"]]
                )
    if rows:
        parts.append(
            "## T1b. Per training seed, arms with several seeds\n\n"
            + md_table(["Generation", "Pretraining corpus", "Seed", "Sex [subject CI]", "Age r [subject CI]", "Source"], rows)
        )

    # T1c contrasts
    order = [
        "base_synth-pink_synth",
        "base_synth-pinkreal_synth",
        "base_sdedit-base_synth",
        "cond_sdedit-base_sdedit",
        "cond_sdedit-base_synth",
        "spectral_only-base_synth",
        "real_pretrain-base_synth",
        "pink_synth-scratch",
        "pinkreal_synth-scratch",
    ]
    rows = []
    for g in gens:
        multi = len({c["seed"] for c in g["contrasts"]}) > 1
        for key in order:
            for c in sorted([c for c in g["contrasts"] if c["key"] == key], key=lambda c: (c["note"], c["seed"])):
                rows.append(
                    [
                        g["label"],
                        c["seed"] if multi else "",
                        short_label(key, B3_SHORT) + c["note"],
                        diff_ci(c["sex"], c["sex_ci"]),
                        diff_ci(c["age"], c["age_ci"]),
                    ]
                )
    parts.append(
        "## T1c. Paired contrasts with subject-level CIs (simulator minus control and the path / refinement contrasts)\n\n"
        + md_table(["Generation", "Seed", "Contrast", "Sex diff [CI]", "Age diff [CI]"], rows)
    )
    # Summary of simulator-minus-control across seeds for the multi-seed generation
    rows = []
    for g in gens:
        for key in ("base_synth-pink_synth", "base_synth-pinkreal_synth"):
            cs = [c for c in g["contrasts"] if c["key"] == key and not c["note"]]
            if len(cs) > 1:
                ms, ss = mean_sd([c["sex"] for c in cs])
                ma, sa = mean_sd([c["age"] for c in cs])
                n_sex0 = sum(1 for c in cs if c["sex_ci"][0] <= 0 <= c["sex_ci"][1])
                n_age0 = sum(1 for c in cs if c["age_ci"][0] <= 0 <= c["age_ci"][1])
                rows.append(
                    [g["label"], short_label(key, B3_SHORT), f"{s3(ms)} (sd {f3(ss)})", f"{n_sex0}/{len(cs)}", f"{s3(ma)} (sd {f3(sa)})", f"{n_age0}/{len(cs)}"]
                )
    if rows:
        parts.append(
            "## T1d. Simulator minus control, mean over training seeds\n\n"
            + md_table(["Generation", "Contrast", "Sex diff mean (sd)", "Sex CIs including 0", "Age diff mean (sd)", "Age CIs including 0"], rows)
        )
    return parts


# ----------------------------------------------------------------------------
# T2 seizure.md
# ----------------------------------------------------------------------------


def seeds_list(v):
    if isinstance(v, dict):
        return list(v.values())
    return list(v or [])


def patients_positive(d, key):
    a, b = key.split("-", 1)
    pa = d["arms"].get(a, {}).get("per_subject", {})
    pb = d["arms"].get(b, {}).get("per_subject", {})
    common = [s for s in pa if s in pb]
    if not common:
        return ""
    n = sum(1 for s in common if pa[s]["auc"] > pb[s]["auc"])
    return f"{n}/{len(common)}"


def seiz_arm_cell(d, arm):
    if d is None or arm not in d["arms"]:
        return "n/a", "", "n/a"
    v = d["arms"][arm]
    joint = v.get("auc_joint_ci") or v.get("auc_subj_ci")
    bj = v.get("bacc_joint_ci") or v.get("bacc_subj_ci")
    return val_ci(v["auc_macro"], joint), f3(v.get("auc_seed_sd")), val_ci(v["bacc_macro"], bj)


def seiz_contrast_cells(d, key):
    if d is None or key not in d.get("contrasts", {}):
        return ["n/a", "", "", "", "n/a"]
    c = d["contrasts"][key]
    joint = c.get("auc_joint_ci")
    pat = c.get("auc_ci")
    ps = seeds_list(c.get("auc_per_seed"))
    sign = ""
    if ps:
        npos = sum(1 for x in ps if x > 0)
        nneg = sum(1 for x in ps if x < 0)
        sign = f"{max(npos, nneg)}/{len(ps)} {'positive' if npos >= nneg else 'negative'}"
        if c.get("auc_seeds_agree"):
            sign += " (all agree)"
    bj = c.get("bacc_joint_ci") or c.get("bacc_ci")
    return [
        diff_ci(c["auc_diff"], joint) if joint else s3(c["auc_diff"]),
        sci(pat) if pat else "",
        sign,
        patients_positive(d, key),
        diff_ci(c["bacc_diff"], bj),
    ]


def seiz_block(title, chb, sie, note):
    parts = [f"## {title}", note]
    rows = []
    for a in SEIZ_ARMS:
        c1, s1, b1 = seiz_arm_cell(chb, a)
        c2, s2, b2 = seiz_arm_cell(sie, a)
        rows.append([SEIZ_LABEL[a], c1, s1, c2, s2, b1, b2])
    parts.append(
        md_table(
            [
                "Pretraining corpus",
                "CHB-MIT AUROC [joint CI]",
                "seed sd",
                "Siena AUROC [joint CI]",
                "seed sd",
                "CHB-MIT bacc [joint CI]",
                "Siena bacc [joint CI]",
            ],
            rows,
        )
    )
    header = [
        "Contrast",
        "CHB-MIT AUROC diff [joint CI]",
        "patient-only CI",
        "seeds",
        "patients a>b",
        "CHB-MIT bacc diff [joint CI]",
        "Siena AUROC diff [joint CI]",
        "patient-only CI",
        "seeds",
        "patients a>b",
        "Siena bacc diff [joint CI]",
    ]
    rows = []
    for key in PREREG_CONTRASTS:
        rows.append([short_label(key, SEIZ_SHORT)] + seiz_contrast_cells(chb, key) + seiz_contrast_cells(sie, key))
    parts.append("Pre-registered contrasts:\n\n" + md_table(header, rows))
    others = []
    for d in (chb, sie):
        if d:
            for k in d.get("contrasts", {}):
                if k not in PREREG_CONTRASTS and k not in others:
                    others.append(k)
    if others:
        rows = [[short_label(k, SEIZ_SHORT)] + seiz_contrast_cells(chb, k) + seiz_contrast_cells(sie, k) for k in others]
        parts.append("Other contrasts in the files:\n\n" + md_table(header, rows))
    return parts


def seiz_note(chb, sie, tag):
    bits = []
    for name, d in (("CHB-MIT", chb), ("Siena", sie)):
        if d is None:
            bits.append(f"{name}: file missing")
            continue
        cfg = d.get("config", {})
        bits.append(
            f"{name}: {d.get('n_subjects')} patients, {d.get('n_windows')} windows ({d.get('n_ictal')} ictal), "
            f"{d.get('n_channels')} channels, {cfg.get('folds')} patient folds, pretraining seeds {cfg.get('pretrain_seeds')}, "
            f"probe seeds {cfg.get('probe_seeds')}; real exponent {f3(d.get('spectral', {}).get('e_real'))}"
        )
    return f"{tag}. " + "; ".join(bits) + ". AUROC is the per-patient AUROC averaged over patients; joint CI = bootstrap over patients and pretraining seeds together; patient-only CI = bootstrap over patients."


def build_t2():
    chb = load("runs/phase7/focal_chbmit_v2.json")
    sie = load("runs/phase7/focal_siena_v2.json")
    parts = ["# T2. Seizure detection in real clinical EEG across held-out patients"]
    parts.append("Sources: runs/phase7/focal_chbmit_v2.json, runs/phase7/focal_siena_v2.json (corrected rerun); optional runs/phase7/focal_{chbmit,siena}_v3.json; first run runs/phase7/focal_{chbmit,siena}.json")
    if chb or sie:
        parts += seiz_block("T2a. Corrected rerun (v2)", chb, sie, seiz_note(chb, sie, "Corrected rerun"))
        # corpus spectra of the arms
        rows = []
        for name, d in (("CHB-MIT", chb), ("Siena", sie)):
            if not d:
                continue
            for a, cs in d.get("corpus_stats", {}).items():
                rows.append([name, a, f3(cs.get("exponent")), f3(cs.get("alpha_pw")), f3(cs.get("amp_uV"))])
        parts.append("Corpus spectra under each dataset's montage (exponent, alpha peak over the aperiodic line in log10 units, amplitude in uV):\n\n" + md_table(["Dataset", "Arm", "Exponent", "Alpha peak", "Amplitude uV"], rows))
    chb3 = load("runs/phase7/focal_chbmit_v3.json")
    sie3 = load("runs/phase7/focal_siena_v3.json")
    if chb3 or sie3:
        parts += seiz_block("T2b. Optional v3 (Phase 6b clean-decimation prior)", chb3, sie3, seiz_note(chb3, sie3, "v3"))
    else:
        parts.append("## T2b. Optional v3\n\nNot present at run time (Phase 6b chain not finished).")
    chb1 = load("runs/phase7/focal_chbmit.json")
    sie1 = load("runs/phase7/focal_siena.json")
    if chb1 or sie1:
        parts += seiz_block("T2c. First run (before the Siena 50 Hz fix; three seeds, patient-only CIs)", chb1, sie1, seiz_note(chb1, sie1, "First run"))
    return parts


# ----------------------------------------------------------------------------
# T3 realism.md
# ----------------------------------------------------------------------------

GB_PRIOR = {"phase3": "Phase 1 prior", "phase4": "Broadband prior", "phase5": "Alpha-tamed prior"}
GB_METHOD = {
    "base_sample": "base prior, from noise",
    "cond_sample": "refined prior, from noise",
    "cond_sdedit": "refined prior, edit path (corrector)",
}


def build_t3(gens):
    parts = ["# T3. Realism: B1 MMD over the real-vs-real null, B2 spectral errors, and the pretraining-corpus spectra of every B3 arm"]
    rows = []
    reals = {}
    for ph in ("phase3", "phase4", "phase5"):
        d = load(f"runs/{ph}/gen_benchmarks.json")
        if d is None:
            continue
        for pop in ("lemon", "hbn"):
            p = d["pops"][pop]
            real = p["real"]
            reals[pop] = real
            for m, v in p["methods"].items():
                rows.append(
                    [
                        GB_PRIOR.get(ph, ph),
                        GB_METHOD.get(m, m),
                        pop.upper(),
                        f"{v['mmd_over_null']:.0f}x",
                        f3(v["exponent"]),
                        f3(v["exponent_err"]),
                        f3(v["alpha_pw"]),
                        s3(v["alpha_pw"] - real["alpha_pw"]),
                        f3(v.get("alpha_cf_err")),
                        f3(v.get("topo_cov_corr")),
                    ]
                )
    if rows:
        real_line = "; ".join(
            f"real {pop.upper()}: exponent {f3(r['exponent'])}, alpha peak {f3(r['alpha_pw'])} at {r['alpha_cf']:.0f} Hz" for pop, r in reals.items()
        )
        parts.append(
            "## T3a. Generated scalp against held-out real subjects (256 generated windows vs 1024 real per population)\n\n"
            "Sources: runs/phase{3,4,5}/gen_benchmarks.json. " + real_line + ". MMD is reported as a multiple of the real-vs-real null. Alpha peak is log10 power over the aperiodic line; alpha excess is generated minus real.\n\n"
            + md_table(
                ["Prior", "Sampler", "Population", "MMD / null", "Exponent", "Exponent error", "Alpha peak", "Alpha excess over real", "Alpha cf error (Hz)", "Channel-cov corr"],
                rows,
            )
        )
    rows = []
    real_exp = real_alpha = None
    for g in gens:
        if not g["meta"]:
            continue
        real_exp = g["meta"]["real_exp"]
        real_alpha = g["meta"]["real_alpha"]
        multi = any(len(r) > 1 for r in g["arms"].values())
        for a in B3_ARMS + ["base_sdedit_repeat", "cond_sdedit_repeat"]:
            for r in g["arms"].get(a, []):
                if r["exp"] is None:
                    continue
                rows.append(
                    [
                        g["label"],
                        r["seed"] if multi else "",
                        B3_LABEL.get(a, a),
                        f3(r["exp"]),
                        f3(abs(r["exp"] - real_exp)),
                        f3(r["alpha"]),
                        s3(r["alpha"] - real_alpha),
                        f3(r["amp"]),
                        f3(r["sex"]),
                        f3(r["age"]),
                    ]
                )
    if rows:
        parts.append(
            "## T3b. Pretraining-corpus spectra of every B3 arm under the HBN montage, next to real HBN\n\n"
            f"Sources: corpus_stats of the b3_controls files listed in T1. Real HBN pretraining corpus: exponent {f3(real_exp)}, alpha peak {f3(real_alpha)}. "
            "The pink controls and the real corpus are shared across generations and listed once per generation for completeness.\n\n"
            + md_table(
                ["Generation", "Seed", "Pretraining corpus", "Exponent", "|exp - real|", "Alpha peak", "Alpha excess over real", "Amplitude uV", "Sex", "Age r"],
                rows,
            )
        )
    return parts


# ----------------------------------------------------------------------------
# T4 pretexts.md
# ----------------------------------------------------------------------------

CACHE_LABEL = {"phase1": "Phase 1 corpora", "phase4": "Broadband corpora", "phase5": "Alpha-tamed corpora (seed 0)"}


def pretext_arm_cells(blk, arm):
    if blk is None or arm not in blk["arms"]:
        return "n/a"
    v = blk["arms"][arm]
    return f"{val_ci(v['sex_bacc'], v['sex_subj_ci'])} / {val_ci(v['age_r'], v['age_subj_ci'])}"


def pretext_contrast_cells(blk, key):
    if blk is None or key not in blk.get("contrasts", {}):
        return "n/a"
    c = blk["contrasts"][key]
    return f"{diff_ci(c['sex_diff'], c['sex_ci'])} / {diff_ci(c['age_diff'], c['age_ci'])}"


def build_t4():
    parts = ["# T4. Pretext tasks: masked reconstruction, hardened contrastive, short-horizon forecast"]
    parts.append(
        "Sources: runs/phase5/pretext_compare.json (masked; first contrastive and forecast configurations), "
        "runs/phase5/pretext_contrastive_hard.json, runs/phase5/pretext_forecast_short.json, with runs/phase4/pretext_compare.json as the fallback for the Phase 1 and broadband caches. "
        "Same cached corpora, probes and held-out subjects as T1. Cells are sex balanced accuracy [subject CI] / age r [subject CI]."
    )
    comp5 = load("runs/phase5/pretext_compare.json")
    comp4 = load("runs/phase4/pretext_compare.json")
    hard = load("runs/phase5/pretext_contrastive_hard.json")
    short = load("runs/phase5/pretext_forecast_short.json")

    def get(d, tag, pt):
        if d is None:
            return None
        return d.get("results", {}).get(tag, {}).get(pt)

    def cfg_str(d, keys):
        if d is None:
            return ""
        c = d.get("config", {})
        return ", ".join(f"{k} {c.get(k)}" for k in keys if k in c)

    tags = ["phase1", "phase4", "phase5"]
    cols = [
        ("Masked reconstruction (" + cfg_str(comp5 or comp4, ["mask_ratio", "patch_len", "epochs"]) + ")", lambda t: get(comp5, t, "masked") or get(comp4, t, "masked")),
        ("Contrastive, hardened (" + cfg_str(hard, ["pre_batch", "temperature", "epochs"]) + ")", lambda t: get(hard, t, "contrastive")),
        ("Forecast, short horizon (" + cfg_str(short, ["future_frac", "epochs"]) + ")", lambda t: get(short, t, "forecast")),
    ]
    arm_order = (comp5 or comp4 or {}).get("arm_order", B3_ARMS)
    rows = []
    for t in tags:
        blks = [fn(t) for _, fn in cols]
        if all(b is None for b in blks):
            continue
        for a in arm_order:
            rows.append([CACHE_LABEL.get(t, t), B3_LABEL.get(a, a)] + [pretext_arm_cells(b, a) for b in blks])
    if rows:
        parts.append("## T4a. Arm transfer by pretext\n\n" + md_table(["Cache", "Pretraining corpus"] + [c[0] for c in cols], rows))
    keys = ["base_synth-pink_synth", "base_synth-pinkreal_synth", "real_pretrain-pink_synth", "real_pretrain-base_synth", "base_sdedit-base_synth"]
    rows = []
    for t in tags:
        for name, fn in cols:
            b = fn(t)
            if b is None:
                continue
            rows.append([CACHE_LABEL.get(t, t), name.split(" (")[0]] + [pretext_contrast_cells(b, k) for k in keys])
    if rows:
        parts.append(
            "## T4b. Paired contrasts by pretext (sex / age)\n\n"
            + md_table(["Cache", "Pretext"] + [short_label(k, B3_SHORT) for k in keys], rows)
        )
    # cautionary first configurations
    rows = []
    for t in tags:
        c0 = get(comp5, t, "contrastive") or get(comp4, t, "contrastive")
        f0 = get(comp5, t, "forecast") or get(comp4, t, "forecast")
        if c0 is None and f0 is None:
            continue
        for a in arm_order:
            rows.append([CACHE_LABEL.get(t, t), B3_LABEL.get(a, a), pretext_arm_cells(c0, a), pretext_arm_cells(f0, a)])
    if rows:
        parts.append(
            "## T4c. First contrastive (" + cfg_str(comp5 or comp4, ["pre_batch", "temperature", "epochs"]) + ") and forecast (" + cfg_str(comp5 or comp4, ["future_frac"]) + ") configurations, reported as a cautionary comparison\n\n"
            + md_table(["Cache", "Pretraining corpus", "Contrastive, first configuration", "Forecast, first configuration"], rows)
        )
    return parts


# ----------------------------------------------------------------------------
# T5 collapse.md and F4
# ----------------------------------------------------------------------------

COLLAPSE_ARMS = ["self", "naive", "range_null", "mix", "self_rn", "eval_noise"]
COLLAPSE_LABEL = {
    "self": "self-consuming",
    "naive": "naive EM",
    "range_null": "range-null EM",
    "mix": "whole-space mixing (25% simulator)",
    "self_rn": "projector-only partner",
    "eval_noise": "evaluation noise (tolerance)",
}


def build_t5(col):
    parts = ["# T5. Ten-generation self-retraining of the alpha-tamed prior, six arms"]
    if col is None:
        parts.append("runs/phase5/collapse.json missing.")
        return parts
    cfg = col.get("config", {})
    parts.append(
        f"Source: runs/phase5/collapse.json. Generations {cfg.get('generations')}, M-step {cfg.get('m_steps')} steps at lr {cfg.get('m_lr')}, "
        f"{cfg.get('n_self')} self windows and {cfg.get('n_refine')} refinement windows per generation, union operator rank {col.get('union_rank')} / dark {col.get('union_dark')}. "
        "Variance ratios are medians over directions relative to the simulator pool (1.0 = pool level) and relative to generation 0. "
        "Downstream probe: within-run sex / age at generation 10 with the paired delta against generation 0 on shared bootstrap draws."
    )
    rows = []
    for a in COLLAPSE_ARMS:
        arm = col["arms"].get(a)
        if not arm:
            continue
        t0, tN = arm["traj"][0], arm["traj"][-1]
        p0, pN = t0.get("probe", {}), tN.get("probe", {})
        fam = col.get("verdict", {}).get("arms", {}).get(a, {}).get("families", {})
        sex_fam = fam.get("probe.sex_bacc", {})
        age_fam = fam.get("probe.age_r", {})
        rows.append(
            [
                COLLAPSE_LABEL[a],
                tN["generation"],
                f"{f3(t0['obs_ratio_pool_median'])} -> {f3(tN['obs_ratio_pool_median'])}",
                f"{f3(t0['dark_ratio_pool_median'])} -> {f3(tN['dark_ratio_pool_median'])}",
                f3(tN["obs_ratio_vs_g0_median"]),
                f3(tN["dark_ratio_vs_g0_median"]),
                f"{f3(t0['exponent_err'])} -> {f3(tN['exponent_err'])}",
                f"{f3(t0['mmd_lemon'])} -> {f3(tN['mmd_lemon'])}",
                f"{f3(t0['nn_ratio'])} -> {f3(tN['nn_ratio'])}",
                f"{f3(pN.get('sex_bacc'))} ({diff_ci(sex_fam.get('paired_delta'), sex_fam.get('paired_ci'))})" if pN else "n/a",
                f"{f3(pN.get('age_r'))} ({diff_ci(age_fam.get('paired_delta'), age_fam.get('paired_ci'))})" if pN else "n/a",
            ]
        )
    parts.append(
        md_table(
            [
                "Arm",
                "Final generation",
                "Observable var / pool (g0 -> g10)",
                "Dark var / pool (g0 -> g10)",
                "Observable var vs g0 (g10)",
                "Dark var vs g0 (g10)",
                "Exponent error (g0 -> g10)",
                "MMD to LEMON (g0 -> g10)",
                "Diversity NN ratio (g0 -> g10)",
                "Sex at g10 (paired delta vs g0 [CI])",
                "Age r at g10 (paired delta vs g0 [CI])",
            ],
            rows,
        )
    )
    nf = col.get("verdict", {}).get("noise_floor", {})
    tol = nf.get("tol", {})
    absf = nf.get("abs", {})
    v = col.get("verdict", {})
    parts.append(
        "Noise floor from the evaluation-noise arm (max relative change over ten fresh-seed evaluations of the base prior): "
        f"observable variance {f3(tol.get('obs_ratio_pool_median'))}, dark variance {f3(tol.get('dark_ratio_pool_median'))}, "
        f"MMD {f3(absf.get('mmd_lemon'))}, exponent error {f3(absf.get('exponent_err'))}. "
        f"Script decision: range_null_is_remedy = {v.get('range_null_is_remedy')}; criteria = {json.dumps(v.get('criteria'))}."
    )
    da = v.get("dark_anchor_vs", {})
    if da:
        parts.append(
            "Distance of the generation-10 dark variance from the pool anchor: range-null "
            f"{f3(da.get('mix', {}).get('range_null_abs_dev'))}, mixing {f3(da.get('mix', {}).get('mix_abs_dev'))}, projector-only {f3(da.get('self_rn', {}).get('self_rn_abs_dev'))}."
        )
    return parts


def fig_collapse(col):
    if col is None:
        log("[skip] F4 collapse.png: no collapse.json")
        return None
    colors = [PAL["blue"], PAL["orange"], PAL["aqua"], PAL["yellow"], PAL["magenta"], PAL["green"]]
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 4.4), sharex=True)
    for ax, key, title in zip(axes, ("obs_ratio_pool_median", "dark_ratio_pool_median"), ("Observable subspace (185 directions)", "Dark subspace (263 directions)")):
        ax.axhline(1.0, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.text(10.1, 1.0, "pool", va="center", ha="left", fontsize=6, color=INK2)
        for a, c in zip(COLLAPSE_ARMS, colors):
            arm = col["arms"].get(a)
            if not arm:
                continue
            g = [t["generation"] for t in arm["traj"]]
            y = [t[key] for t in arm["traj"]]
            ax.plot(g, y, color=c, lw=1.4, marker="o", ms=2.5, label=COLLAPSE_LABEL[a], zorder=3)
        ax.set_title(title, loc="left")
        ax.set_ylabel("variance / pool (median)")
        ax.set_xlim(-0.3, 11.2)
        ax.set_ylim(0.5, 1.35)
    axes[1].set_xlabel("generation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0), handlelength=1.5, fontsize=5.5, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_fig(fig, "collapse.png")


# ----------------------------------------------------------------------------
# F1 realism vs utility, F2 transfer bars
# ----------------------------------------------------------------------------

ARM_COLOR = {
    "base_synth": PAL["blue"],
    "base_sdedit": PAL["orange"],
    "cond_sdedit": PAL["aqua"],
    "spectral_only": PAL["violet"],
    "pink_synth": PAL["magenta"],
    "pinkreal_synth": PAL["red"],
    "real_pretrain": PAL["green"],
}


def fig_realism_vs_utility(gens):
    gens = [g for g in gens if g["arms"] and g["meta"]]
    if not gens:
        log("[skip] F1: no b3 data")
        return None
    real_exp = gens[0]["meta"]["real_exp"]
    real_alpha = gens[0]["meta"]["real_alpha"]
    fig, axes = plt.subplots(2, 2, figsize=(3.7, 5.3), sharey="row")
    xfun = [lambda r: abs(r["exp"] - real_exp), lambda r: r["alpha"] - real_alpha]
    xlab = ["|exponent - real|", "alpha excess over real (log10)"]
    ctrl_offset = {"pink_synth": (4, 4), "pinkreal_synth": (4, -8), "real_pretrain": (4, 5)}
    yk = ["sex", "age"]
    ylab = ["sex balanced accuracy", "age Pearson r"]
    for i, which in enumerate(yk):
        for j in range(2):
            ax = axes[i, j]
            for g in gens:
                for a in SIM_ARMS:
                    for r in g["arms"].get(a, []):
                        if r["exp"] is None:
                            continue
                        x = xfun[j](r)
                        y = r[which]
                        lo, hi = r[which + "_ci"]
                        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=ARM_COLOR[a], elinewidth=0.5, alpha=0.35, capsize=0, zorder=2)
                        ax.plot(x, y, marker=g["marker"], ms=4.2, mfc=ARM_COLOR[a], mec="white", mew=0.5, ls="none", zorder=4)
            # controls, from the first generation with them (cached, identical across generations)
            for a in ("pink_synth", "pinkreal_synth", "real_pretrain"):
                recs = next((g["arms"][a] for g in gens if g["arms"].get(a)), None)
                if not recs:
                    continue
                r = recs[0]
                x = xfun[j](r)
                y = r[which]
                lo, hi = r[which + "_ci"]
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=ARM_COLOR[a], elinewidth=0.6, alpha=0.5, capsize=0, zorder=2)
                ax.plot(x, y, marker="*", ms=8, mfc=ARM_COLOR[a], mec="white", mew=0.5, ls="none", zorder=5)
                ax.annotate(B3_SHORT[a], (x, y), xytext=ctrl_offset[a], textcoords="offset points", fontsize=5.5, color=INK2, zorder=6)
            scr = next((g["arms"]["scratch"] for g in gens if g["arms"].get("scratch")), None)
            if scr:
                ax.axhline(scr[0][which], color=INK2, lw=0.7, ls=":", zorder=1)
                ax.text(0.5, scr[0][which], "scratch", transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontsize=5.5, color=INK2)
            if i == 1:
                ax.set_xlabel(xlab[j])
            if j == 0:
                ax.set_ylabel(ylab[i])
            ax.grid(True, lw=0.4)
    # legends
    arm_handles = [Line2D([], [], marker="o", ls="none", mfc=ARM_COLOR[a], mec="white", ms=4.5, label=B3_SHORT[a]) for a in SIM_ARMS]
    gen_handles = [Line2D([], [], marker=g["marker"], ls="none", mfc=INK2, mec="white", ms=4.5, label=g["label"].split(",")[0]) for g in gens]
    ctrl_handles = [Line2D([], [], marker="*", ls="none", mfc=INK2, mec="white", ms=7, label="control / real")]
    axes[0, 0].legend(handles=arm_handles, title="simulator arm", frameon=False, loc="lower right", fontsize=5.5, title_fontsize=5.5, handlelength=1.0)
    axes[0, 1].legend(handles=gen_handles + ctrl_handles, title="generation", frameon=False, loc="lower right", fontsize=5.5, title_fontsize=5.5, handlelength=1.0)
    fig.suptitle("Spectral distance to real HBN vs transfer (subject CIs)", fontsize=7.5, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save_fig(fig, "realism_vs_utility.png")


def fig_transfer_bars(gens):
    gens = [g for g in gens if g["arms"]]
    if not gens:
        log("[skip] F2: no b3 data")
        return None
    gen_colors = [PAL["blue"], PAL["orange"], PAL["aqua"], PAL["yellow"], PAL["magenta"]]
    arms = [a for a in B3_ARMS if any(g["arms"].get(a) for g in gens)]
    n = len(gens)
    w = 0.8 / n
    x = np.arange(len(arms))
    fig, axes = plt.subplots(2, 1, figsize=(3.7, 4.6), sharex=True)
    for ax, which, ylab, lo_y in zip(axes, ("sex", "age"), ("sex balanced accuracy", "age Pearson r"), (0.5, 0.0)):
        for k, g in enumerate(gens):
            for ii, a in enumerate(arms):
                recs = g["arms"].get(a)
                if not recs:
                    continue
                r0 = recs[0]
                xx = x[ii] - 0.4 + w * (k + 0.5)
                y = r0[which]
                lo, hi = r0[which + "_ci"]
                ax.bar(xx, y - lo_y, bottom=lo_y, width=w * 0.92, color=gen_colors[k % len(gen_colors)], edgecolor="white", linewidth=0.4, zorder=3, label=g["label"].split(",")[0] if ii == 0 else None)
                ax.errorbar(xx, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.2, zorder=4)
                for r in recs[1:]:
                    ax.plot(xx, r[which], marker="_", ms=4, color=INK, mew=0.9, ls="none", zorder=5)
        ax.set_ylabel(ylab)
        ax.set_ylim(lo_y, 0.95 if which == "sex" else 0.75)
        ax.grid(axis="x", visible=False)
    axes[0].axhline(0.5, color=INK2, lw=0.6, ls=":", zorder=2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([B3_SHORT[a] for a in arms], rotation=35, ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK2, lw=0.6, ls=":", label="chance (sex)"))
    labels.append("chance (sex)")
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=5.5, handlelength=1.0, columnspacing=0.8)
    axes[0].set_title("Bars: first training seed with its subject CI; ticks: other seeds", loc="left", fontsize=6)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save_fig(fig, "transfer_bars.png")


# ----------------------------------------------------------------------------
# F3 seizure bars
# ----------------------------------------------------------------------------


def fig_seizure_bars():
    chb = load("runs/phase7/focal_chbmit_v2.json")
    sie = load("runs/phase7/focal_siena_v2.json")
    if chb is None and sie is None:
        log("[skip] F3: no focal v2 files")
        return None
    sets = [("CHB-MIT (23 patients)", chb, PAL["blue"], None), ("Siena (14 patients)", sie, PAL["orange"], None)]
    chb3 = load("runs/phase7/focal_chbmit_v3.json")
    sie3 = load("runs/phase7/focal_siena_v3.json")
    if chb3 is not None or sie3 is not None:
        sets += [("CHB-MIT v3", chb3, PAL["blue"], "//"), ("Siena v3", sie3, PAL["orange"], "//")]
    sets = [s for s in sets if s[1] is not None]
    n = len(sets)
    w = 0.8 / n
    x = np.arange(len(SEIZ_ARMS))
    fig, ax = plt.subplots(figsize=(3.7, 2.9))
    for k, (name, d, c, hatch) in enumerate(sets):
        for ii, a in enumerate(SEIZ_ARMS):
            if a not in d["arms"]:
                continue
            v = d["arms"][a]
            y = v["auc_macro"]
            lo, hi = v.get("auc_joint_ci") or v.get("auc_subj_ci")
            xx = x[ii] - 0.4 + w * (k + 0.5)
            ax.bar(xx, y - 0.4, bottom=0.4, width=w * 0.92, color=c, edgecolor="white", linewidth=0.4, hatch=hatch, zorder=3, label=name if ii == 0 else None)
            ax.errorbar(xx, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.2, zorder=4)
    ax.axhline(0.5, color=INK2, lw=0.7, ls="--", zorder=2, label="chance (0.5)")
    ax.set_ylim(0.4, 0.9)
    ax.set_ylabel("per-patient AUROC (mean over patients)")
    ax.set_xticks(x)
    ax.set_xticklabels([SEIZ_SHORT[a] for a in SEIZ_ARMS], rotation=35, ha="right")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left", fontsize=5.5, ncol=3, handlelength=1.2, columnspacing=0.8)
    ax.set_title("Seizure detection, held-out patients, joint patient + seed CIs", loc="left", fontsize=6.5)
    fig.tight_layout()
    return save_fig(fig, "seizure_bars.png")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    gens = [collect_b3(g) for g in B3_GENS]
    for g, spec in zip(gens, B3_GENS):
        if not g["arms"]:
            log(f"[skip] generation {spec['label']}: no b3 file present" + (" (optional)" if spec.get("optional") else ""))

    outputs = {}
    t1 = build_t1(gens)
    outputs["T1"] = write_table("b3_transfer.md", t1)
    t2 = build_t2()
    outputs["T2"] = write_table("seizure.md", t2)
    outputs["T3"] = write_table("realism.md", build_t3(gens))
    outputs["T4"] = write_table("pretexts.md", build_t4())
    col = load("runs/phase5/collapse.json")
    outputs["T5"] = write_table("collapse.md", build_t5(col))

    outputs["F1"] = fig_realism_vs_utility(gens)
    outputs["F2"] = fig_transfer_bars(gens)
    outputs["F3"] = fig_seizure_bars()
    outputs["F4"] = fig_collapse(col)

    print("\n" + "=" * 78 + "\nT1\n" + "=" * 78)
    print("\n\n".join(t1))
    print("\n" + "=" * 78 + "\nT2\n" + "=" * 78)
    print("\n\n".join(t2))
    print("\n" + "=" * 78)
    for k, p in outputs.items():
        print(f"{k}: {p.relative_to(ROOT) if p else 'not written'} {'exists' if p and p.exists() else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
