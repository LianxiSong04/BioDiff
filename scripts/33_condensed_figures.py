#!/usr/bin/env python
"""Figures and tables for the condensed manuscript (paper/condensed/main.tex), CPU only.

Reads the same result JSONs as scripts/32_paper_figures.py and writes LaTeX
table bodies to paper/condensed/tables/ (tab1_hbn, tab2_seizure, tab3_features)
and vector PDFs (and PNG previews) to paper/condensed/figures/:

    fig1_hbn_contrasts      prior from noise minus the shaped-noise control, per simulator generation
    fig2_seizure_contrasts  every arm minus the exponent-matched control, CHB-MIT and Siena
    fig3_realism_utility    transfer against spectral distance to real and against the pretext loss

Nothing is recomputed: every plotted value is a stored point estimate or CI.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/33_condensed_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "condensed" / "figures"

# Categorical slots (validated with the dataviz palette checker, light surface).
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, MUTED, GRID = "#0b0b0b", "#6f6e69", "#e4e3df"

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "pdf.fonttype": 42,
})


def load(rel: str) -> dict:
    with open(ROOT / "runs" / rel, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] paper/condensed/figures/{name}.pdf")


def forest_row(ax, y, diff, ci, color, filled=True, ms=5.0):
    ax.plot(ci, [y, y], color=color, lw=1.4, solid_capstyle="round", zorder=2)
    ax.plot([diff], [y], "o", ms=ms, mfc=color if filled else "white", mec=color, mew=1.2, zorder=3)


# ----------------------------------------------------------------------------
# Figure 1: HBN, prior from noise minus the pink control, by generation
# ----------------------------------------------------------------------------

def fig1() -> None:
    gens = [
        ("Baseline", "phase3/b3_controls.json"),
        ("Broadband", "phase4/b3_controls.json"),
        ("Alpha-tamed, seed 0", "phase5/b3_controls.json"),
        ("Alpha-tamed, seed 1", "phase5/b3_controls_s1.json"),
        ("Alpha-tamed, seed 2", "phase5/b3_controls_s2.json"),
        ("9 Hz regime", "phase6/b3_controls.json"),
        ("9 Hz regime, clean", "phase6b/b3_controls.json"),
    ]
    rows = []
    for label, rel in gens:
        d = load(rel)
        c = d["contrasts"]["base_synth-pink_synth"]
        rows.append((label, d["corpus_stats"]["base_synth"]["alpha_pw"], c, BLUE))
    real = load("phase4/pretext_compare.json")["results"]["phase1"]["masked"]["contrasts"]["real_pretrain-pink_synth"]
    real_alpha = load("phase3/b3_controls.json")["corpus_stats"]["real_pretrain"]["alpha_pw"]
    rows.append(("Real HBN pretraining", real_alpha, real, ORANGE))

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
    fig.subplots_adjust(left=0.37, right=0.985, wspace=0.09, top=0.86, bottom=0.17)
    n = len(rows)
    for ax, key, title in zip(axes, ("sex", "age"), ("Sex, balanced accuracy", "Age, Pearson r")):
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        for i, (_, _, c, color) in enumerate(rows):
            forest_row(ax, n - 1 - i, c[f"{key}_diff"], c[f"{key}_ci"], color)
        ax.axhline(0.5, color=GRID, lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("difference from control")
        ax.set_ylim(-0.6, n - 0.4)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(-0.14, 0.06)
    axes[1].set_xlim(-0.19, 0.09)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([""] * n)
    # row labels and the alpha-peak column, in figure-relative text
    tr = axes[0].get_yaxis_transform()
    for i, (label, alpha, _, _) in enumerate(rows):
        y = n - 1 - i
        axes[0].text(-1.14, y, label, transform=tr, ha="left", va="center", color=INK, clip_on=False)
        axes[0].text(-0.04, y, f"{alpha:+.2f}", transform=tr, ha="right", va="center", color=MUTED, clip_on=False)
    axes[0].text(-1.14, n - 0.25, "Pretraining corpus", transform=tr, ha="left", va="bottom",
                 color=MUTED, fontsize=7.5, clip_on=False)
    axes[0].text(-0.04, n - 0.25, "alpha peak", transform=tr, ha="right", va="bottom",
                 color=MUTED, fontsize=7.5, clip_on=False)
    save(fig, "fig1_hbn_contrasts")


# ----------------------------------------------------------------------------
# Figure 2: seizure detection, every arm minus the exponent-matched control
# ----------------------------------------------------------------------------

def fig2() -> None:
    arms = [
        ("Scratch (untrained encoder)", "scratch", MUTED),
        ("Simulator, background only", "sim_bg", BLUE),
        ("Simulator with patches", "sim_nmm", BLUE),
        ("9 Hz prior, from noise", "base_synth", BLUE),
        ("9 Hz prior, edit path", "base_sdedit", BLUE),
        ("Alpha-tamed prior", "alt_synth", BLUE),
        ("Real interictal EEG", "real_pretrain", ORANGE),
    ]

    def contrast(d, arm):
        if arm == "scratch":
            c = d["contrasts"]["pinkreal_synth-scratch"]
            lo, hi = c["auc_joint_ci"]
            return -c["auc_diff"], [-hi, -lo]
        c = d["contrasts"][f"{arm}-pinkreal_synth"]
        return c["auc_diff"], c["auc_joint_ci"]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    fig.subplots_adjust(left=0.30, right=0.985, wspace=0.09, top=0.80, bottom=0.17)
    n = len(arms)
    for ax, ds, title in zip(axes, ("chbmit", "siena"), ("CHB-MIT (23 patients)", "Siena (14 patients)")):
        main, rep = load(f"phase7/focal_{ds}_v2.json"), load(f"phase7/focal_{ds}_v3.json")
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        for i, (_, arm, color) in enumerate(arms):
            y = n - 1 - i
            forest_row(ax, y + 0.16, *contrast(main, arm), color)
            if arm not in ("scratch", "real_pretrain"):  # identical arms in the replication
                forest_row(ax, y - 0.16, *contrast(rep, arm), color, filled=False, ms=4.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("AUROC difference from control")
        ax.set_xlim(-0.125, 0.085)
        ax.set_ylim(-0.6, n - 0.4)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([a[0] for a in arms][::-1], color=INK, fontsize=8)
    handles = [
        Line2D([0], [0], marker="o", color=INK, mfc=INK, ms=5, lw=1.4, label="main run"),
        Line2D([0], [0], marker="o", color=INK, mfc="white", ms=4.5, lw=1.4, label="replication with the clean 9 Hz corpus and prior"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.30, 1.0), ncol=2, frameon=False,
               handlelength=2.2, columnspacing=1.6)
    save(fig, "fig2_seizure_contrasts")


# ----------------------------------------------------------------------------
# Figure 3: transfer against spectral distance to real and against pretext loss
# ----------------------------------------------------------------------------

def fig3() -> None:
    early = ["phase3/b3_controls.json", "phase4/b3_controls.json"]
    calibrated = [
        "phase5/b3_controls_trainstarts.json", "phase5/b3_controls_trainstarts_s1.json",
        "phase5/b3_controls_trainstarts_s2.json", "phase6/b3_controls.json", "phase6b/b3_controls.json",
    ]
    sim_arms = ("base_synth", "base_sdedit", "cond_sdedit", "spectral_only")
    ref = load(early[0])
    real_stats = ref["corpus_stats"]["real_pretrain"]

    def point(d, arm):
        a, s = d["arms"][arm], d["corpus_stats"][arm]
        mse = [v for v in a["pretrain_mse"].values() if v == v]
        return {
            "dexp": abs(s["exponent"] - real_stats["exponent"]),
            "dalpha": s["alpha_pw"] - real_stats["alpha_pw"],
            "loss": sum(mse) / len(mse) if mse else None,
            "sex": a["sex_bacc"], "age": a["age_r"],
        }

    groups = [
        ("Baseline and broadband simulators", ORANGE, "s", [point(load(r), a) for r in early for a in sim_arms if a in load(r)["arms"]]),
        ("Calibrated simulators", BLUE, "o", [point(load(r), a) for r in calibrated for a in sim_arms if a in load(r)["arms"]]),
        ("Shaped-noise controls", AQUA, "^", [point(ref, "pink_synth"), point(ref, "pinkreal_synth")]),
        ("Real HBN pretraining", VIOLET, "D", [point(ref, "real_pretrain")]),
    ]
    scratch = ref["arms"]["scratch"]

    cols = [("dexp", "|aperiodic exponent − real|"), ("dalpha", "alpha peak − real (log10)"),
            ("loss", "masked-reconstruction loss")]
    rows = [("sex", "sex balanced accuracy", (0.70, 0.82)), ("age", "age Pearson r", (0.32, 0.57))]
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.9), sharey="row", sharex="col")
    fig.subplots_adjust(left=0.09, right=0.985, wspace=0.08, hspace=0.12, top=0.90, bottom=0.12)
    for r, (ykey, ylabel, ylim) in enumerate(rows):
        for c, (xkey, xlabel) in enumerate(cols):
            ax = axes[r, c]
            ax.axhline(scratch["sex_bacc" if ykey == "sex" else "age_r"], color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=1)
            for _, color, marker, pts in groups:
                ax.plot([p[xkey] for p in pts], [p[ykey] for p in pts], marker, ms=5, mfc=color, mec="white",
                        mew=0.7, ls="none", zorder=3)
            ax.set_ylim(*ylim)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if r == 1:
                ax.set_xlabel(xlabel)
            if c == 0:
                ax.set_ylabel(ylabel)
    axes[0, 2].text(0.285, scratch["sex_bacc"] + 0.004, "scratch", ha="right", va="bottom", color=MUTED, fontsize=7)
    axes[1, 2].text(0.285, scratch["age_r"] + 0.006, "scratch", ha="right", va="bottom", color=MUTED, fontsize=7)
    handles = [Line2D([0], [0], marker=m, ls="none", mfc=col, mec="white", mew=0.7, ms=6, label=lab)
               for lab, col, m, _ in groups]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 1.0), ncol=4, frameon=False,
               handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig3_realism_utility")


# ----------------------------------------------------------------------------
# Tables (LaTeX bodies, \input by main.tex)
# ----------------------------------------------------------------------------

TAB = ROOT / "paper" / "condensed" / "tables"


def vci(x, ci) -> str:
    return f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def write_tex(name: str, lines: list[str]) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] paper/condensed/tables/{name}.tex")


def mean_loss(arm: dict):
    v = [x for x in arm["pretrain_mse"].values() if x == x]
    return sum(v) / len(v) if v else None


def tab1() -> None:
    ref = load("phase3/b3_controls.json")

    def row(label, d, arm):
        a, s = d["arms"][arm], d["corpus_stats"].get(arm)
        spec = f"{s['exponent']:.2f} & ${s['alpha_pw']:+.2f}$" if s else "-- & --"
        loss = mean_loss(a)
        return (f"{label} & {spec} & {loss:.3f} & " if loss else f"{label} & {spec} & -- & ") + \
            f"{vci(a['sex_bacc'], a['sex_subj_ci'])} & {vci(a['age_r'], a['age_subj_ci'])} \\\\"

    seeds = [load(f"phase5/b3_controls{t}.json") for t in ("", "_s1", "_s2")]
    sex = [d["arms"]["base_synth"]["sex_bacc"] for d in seeds]
    age = [d["arms"]["base_synth"]["age_r"] for d in seeds]
    exps = [d["corpus_stats"]["base_synth"]["exponent"] for d in seeds]
    alph = [d["corpus_stats"]["base_synth"]["alpha_pw"] for d in seeds]
    loss = [mean_loss(d["arms"]["base_synth"]) for d in seeds]
    import statistics as st
    tamed = (f"Alpha-tamed prior (3 seeds) & {min(exps):.2f}--{max(exps):.2f} & ${min(alph):+.2f}$ to ${max(alph):+.2f}$ & "
             f"{st.mean(loss):.3f} & {st.mean(sex):.3f} (sd {st.pstdev(sex):.3f}) & {st.mean(age):.3f} (sd {st.pstdev(age):.3f}) \\\\")
    lines = [
        row("Scratch (untrained encoder)", ref, "scratch"),
        row("Pink control (exponent 1.0)", ref, "pink_synth"),
        row("Matched control (real exponent)", ref, "pinkreal_synth"),
        r"\addlinespace",
        row("Baseline prior", ref, "base_synth"),
        row("Broadband prior", load("phase4/b3_controls.json"), "base_synth"),
        tamed,
        row("9 Hz prior", load("phase6/b3_controls.json"), "base_synth"),
        row("9 Hz prior, clean corpus", load("phase6b/b3_controls.json"), "base_synth"),
        r"\addlinespace",
        row("Real HBN pretraining", ref, "real_pretrain"),
    ]
    write_tex("tab1_hbn", lines)


def tab2() -> None:
    c, s = load("phase7/focal_chbmit_v2.json"), load("phase7/focal_siena_v2.json")
    arms = [
        ("Scratch (untrained encoder)", "scratch"), ("Pink control (exponent 1.0)", "pink_synth"),
        ("Matched control (real exponent)", "pinkreal_synth"), None,
        ("Simulator, background only", "sim_bg"), ("Simulator with patches", "sim_nmm"),
        ("9 Hz prior, from noise", "base_synth"), ("9 Hz prior, edit path", "base_sdedit"),
        ("Alpha-tamed prior, from noise", "alt_synth"), None, ("Real interictal EEG", "real_pretrain"),
    ]
    lines = []
    for a in arms:
        if a is None:
            lines.append(r"\addlinespace")
            continue
        label, key = a
        lines.append(f"{label} & {vci(c['arms'][key]['auc_macro'], c['arms'][key]['auc_joint_ci'])} & "
                     f"{vci(s['arms'][key]['auc_macro'], s['arms'][key]['auc_joint_ci'])} \\\\")
    write_tex("tab2_seizure", lines)


def tab3() -> None:
    # corrected ingest (scripts/34_seizure_feature_audit.py)
    f = {ds: load(f"phase7/audit/features_{ds}_v2.json") for ds in ("chbmit", "siena")}
    v2 = {ds: load(f"phase7/focal_{ds}_v2.json") for ds in ("chbmit", "siena")}
    synth = ["pink_synth", "pinkreal_synth", "sim_bg", "sim_nmm", "base_synth", "base_sdedit", "alt_synth"]

    def probe(key):
        return " & ".join(vci(f[ds][key]["macro"], f[ds][key]["ci"]) for ds in ("chbmit", "siena"))

    def rng(ds):
        v = [v2[ds]["arms"][a]["auc_macro"] for a in synth]
        return f"{min(v):.3f}--{max(v):.3f}"

    lines = [
        f"Log-RMS alone & {probe('probe_logrms_only')} \\\\",
        f"Amplitude-free features & {probe('probe_shape_only')} \\\\",
        f"Amplitude-free features + log-RMS & {probe('probe_shape+logrms')} \\\\",
        f"Aperiodic exponent alone (no probe) & {f['chbmit']['exponent']['macro']:.3f} & {f['siena']['exponent']['macro']:.3f} \\\\",
        r"\addlinespace",
        f"Encoders pretrained on synthetic EEG (7 arms) & {rng('chbmit')} & {rng('siena')} \\\\",
        f"Encoder pretrained on real interictal EEG & {v2['chbmit']['arms']['real_pretrain']['auc_macro']:.3f} & "
        f"{v2['siena']['arms']['real_pretrain']['auc_macro']:.3f} \\\\",
    ]
    write_tex("tab3_features", lines)


if __name__ == "__main__":
    tab1()
    tab2()
    tab3()
    fig1()
    fig2()
    fig3()
