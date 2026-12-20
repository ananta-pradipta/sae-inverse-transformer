"""Build the figures of the final report from the result tables.

Usage: python scripts/make_report_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "drafts" / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})


def study2_figure() -> None:
    """Test-period readout scores of Study 2 (seed 42)."""
    d = pd.read_csv(ROOT / "outputs/study2_b4/tables/readout_scores_test.csv")
    d = d[(d.seed == 42) & (d.split == "test")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw={"width_ratios": [1.15, 1]})

    t = d[(d.model == "itransformer") & (d.site == "block1.output") & (d.k == "4")]
    methods = [("sae", "SAE", BLUE), ("pca", "PCA", ORANGE), ("dense_ae", "Dense AE", AQUA), ("raw", "Raw neurons", YELLOW)]
    width = 0.19
    for m, (key, label, colour) in enumerate(methods):
        vals = [t[(t.method == key) & (t.concept == c)].score.iloc[0] for c in ["T1", "T2", "T3"]]
        a.bar(np.arange(3) + (m - 1.5) * width, vals, width * 0.88, color=colour, label=label)
    a.axhline(0.30, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
    a.text(2.47, 0.315, "threshold 0.30", ha="right", va="bottom", fontsize=6.5, color=INK)
    a.set_xticks(np.arange(3), ["T1 level", "T2 downside", "T3 shock"])
    a.set_ylabel("Within-industry Spearman")
    a.set_title("(a) Own-history concepts, block 1, k = 4", fontsize=8, loc="left")
    a.legend(fontsize=6.5, ncol=2, loc="upper right", handlelength=1.0, columnspacing=0.8)
    a.set_ylim(0, 0.82)
    a.grid(axis="x", visible=False)

    c = d[(d.site == "block2.output") & (d.concept == "C1")]
    ks = ["1", "2", "4", "8", "all"]
    series = [("itransformer", "sae", "SAE, full model", BLUE, "o"), ("itransformer", "pca", "PCA, full model", ORANGE, "s"),
              ("twin", "sae", "SAE, no-cross-attention model", AQUA, "^"), ("masked", "sae", "SAE, attention masked", YELLOW, "D")]
    for model, method, label, colour, marker in series:
        s = c[(c.model == model) & (c.method == method)].set_index("k").conditional_score
        b.plot(range(5), [s[k] for k in ks], color=colour, marker=marker, markersize=3.5, linewidth=1.3, label=label)
    b.set_xticks(range(5), ["1", "2", "4", "8", "all"])
    b.set_xlabel("Coordinates in the readout (k)")
    b.set_ylabel("Conditional Spearman")
    b.set_title("(b) Market-wide volatility C1, block 2", fontsize=8, loc="left")
    b.legend(fontsize=6.5, loc="upper left", handlelength=1.4)
    b.set_ylim(-0.08, 0.72)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT / "study2_readouts.pdf")
    plt.close(fig)


def study3_figure() -> None:
    """Validation results of the exploratory Study 3 (three seeds)."""
    d = pd.read_csv(ROOT / "outputs/study3_r4_main/tables/readout_scores.csv")
    d = d[(d.split == "val") & (d.k == "4") & (d.concept == "C1")]
    rows = [("itransformer", "block2.output", "pca", "Residual\nPCA"), ("itransformer", "block2.output", "sae", "Residual\nSAE"),
            ("itransformer", "block2.attention", "sae", "Attention\nSAE"), ("itransformer", "block2.peer", "sae", "Peer msg.\nSAE"),
            ("twin", "block2.output", "sae", "No-cross-\nattention SAE")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.15), gridspec_kw={"width_ratios": [1.5, 1]})
    for j, (col, label, colour) in enumerate([("score", "Within industry (partial)", BLUE), ("within_date_score", "Across industries, per date", ORANGE)]):
        for i, (model, site, method, _) in enumerate(rows):
            v = d[(d.model == model) & (d.site == site) & (d.method == method)][col].to_numpy()
            x = i + (j - 0.5) * 0.36
            a.bar(x, v.mean(), 0.32, color=colour, label=label if i == 0 else None)
            a.scatter([x] * len(v), v, s=7, color=INK, zorder=3, linewidths=0)
    a.axhline(0, color=MUTED, linewidth=0.6)
    a.set_xticks(range(len(rows)), [r[3] for r in rows], fontsize=6.5)
    a.set_ylabel("Spearman, k = 4")
    a.set_title("(a) Relative co-movement readouts", fontsize=8, loc="left")
    a.legend(fontsize=6.5, loc="upper right", handlelength=1.0)
    a.grid(axis="x", visible=False)

    s = pd.read_csv(ROOT / "outputs/study3_r4_main/tables/intervention_scores.csv")
    s = s[(s.alpha == -1.0) & (s.method == "sae")]
    cells = [("T1", "block1.output", "T1"), ("T2", "block1.output", "T2"), ("T3", "block1.output", "T3"),
             ("C1", "block2.output", "C1"), ("C2", "block2.output", "C2")]
    for i, (concept, site, label) in enumerate(cells):
        r = s[(s.concept == concept) & (s.site == site)]
        v = (r.targeted_all_abs / r.random_all_abs).to_numpy()
        b.bar(i, v.mean(), 0.6, color=BLUE)
        b.scatter([i] * len(v), v, s=7, color=INK, zorder=3, linewidths=0)
    b.axhline(1.0, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
    b.set_xticks(range(len(cells)), [c[2] for c in cells])
    b.set_ylabel("Targeted / random change")
    b.set_title("(b) Ablating four SAE features", fontsize=8, loc="left")
    b.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT / "study3_exploratory.pdf")
    plt.close(fig)


def analysis_figure() -> None:
    """Feature ablation (test), shared variance of the attention output (validation), and attention masking (test)."""
    s = pd.read_csv(ROOT / "outputs/study2_b4/tables/intervention_summary_test.csv")
    s = s[s.alpha == -1.0]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 2.0), gridspec_kw={"width_ratios": [0.85, 1, 1.1]})

    feats = [("T1", "362\n(T1, C2)"), ("T2", "216\n(T2)"), ("T3", "206\n(T3, C1)")]
    for i, (concept, _) in enumerate(feats):
        r = s[s.concept == concept].set_index("control").all_abs
        v = float(r["targeted"] / r["random_direction"])
        a.bar(i, v, 0.6, color=BLUE)
        a.text(i, v + 0.25, f"{v:.1f}", ha="center", fontsize=6.5, color=INK)
    a.axhline(1.0, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
    a.set_xticks(range(3), [f[1] for f in feats], fontsize=6.5)
    a.set_ylim(0, 11.5)
    a.set_xlabel("SAE feature")
    a.set_ylabel("Change / random")
    a.set_title("(a) Feature ablation", fontsize=8, loc="left")
    a.grid(axis="x", visible=False)

    v = pd.read_csv(ROOT / "outputs/study3_pilot/contrast_variance.csv")
    v = v[(v.run == "study2_b1") & (v.block == 2) & (v.split == "val")]
    seeds = [42, 123, 456]
    x = np.arange(3)
    for j, (key, label, colour) in enumerate([("h", "Block input", AQUA), ("a_full", "Attention output", ORANGE)]):
        vals = [float(v[(v.seed == sd) & (v.quantity == key)].date_common_share.iloc[0]) for sd in seeds]
        b.bar(x + (j - 0.5) * 0.38, vals, 0.34, color=colour, label=label)
        for xi, val in zip(x + (j - 0.5) * 0.38, vals):
            b.text(xi, val + 0.02, f"{val:.2f}", ha="center", fontsize=6, color=INK)
    b.set_xticks(x, [str(sd) for sd in seeds], fontsize=6.5)
    b.set_xlabel("Seed")
    b.set_ylim(0, 1.55)
    b.set_yticks([0, 0.5, 1.0])
    b.set_ylabel("Shared variance $\\eta$")
    b.set_title("(b) Shared variance", fontsize=8, loc="left")
    b.legend(fontsize=6, loc="upper left", handlelength=0.8, ncol=1, borderaxespad=0.1, labelspacing=0.2)
    b.grid(axis="x", visible=False)

    m = pd.read_csv(ROOT / "outputs/study2_b4/tables/masked_attention_diagnostics_test.csv")
    m = m[(m.split == "test") & (m.site == "block2.output")].set_index("condition")
    cols = [("C1_sae_k4", "4 SAE\nfeatures"), ("C1_sae_whole", "SAE\ncode"), ("C1_activation_whole", "Activation")]
    for j, (cond, label, colour) in enumerate([("full", "Attention on", BLUE), ("masked", "Attention masked", YELLOW)]):
        vals = [float(m.loc[cond, col]) for col, _ in cols]
        c.bar(x + (j - 0.5) * 0.38, vals, 0.34, color=colour, label=label)
        for xi, val in zip(x + (j - 0.5) * 0.38, vals):
            c.text(xi, max(val, 0) + 0.015, f"{val:.2f}", ha="center", fontsize=6, color=INK)
    c.axhline(0, color=MUTED, linewidth=0.6)
    c.set_xticks(x, [col[1] for col in cols], fontsize=6.5)
    c.set_ylim(-0.08, 0.9)
    c.set_ylabel("Conditional score, C1")
    c.set_title("(c) Masking attention", fontsize=8, loc="left")
    c.legend(fontsize=6.5, loc="upper left", handlelength=1.0)
    c.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(OUT / "analysis.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def overview_figure() -> None:
    """Schematic of the two models with the SAE sites, and the calendar splits."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(5.5, 3.25))
    ax = fig.add_axes([0.01, 0.37, 0.98, 0.58])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.set_title("(a) Models and SAE sites", fontsize=8, loc="left", pad=2)

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, linewidth=0.7, color=INK))

    def box(x: float, label: str, w: float = 11.0, shade: str = "white") -> None:
        ax.add_patch(Rectangle((x, 26.5), w, 8, facecolor=shade, edgecolor=INK, linewidth=0.7))
        ax.text(x + w / 2, 30.5, label, ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.15)

    def inset(x: float, y: float, w: float, h: float):
        a = ax.inset_axes([x, y, w, h], transform=ax.transData)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for side in a.spines.values():
            side.set_visible(True)
            side.set_linewidth(0.5)
            side.set_color(MUTED)
        return a

    series = inset(0.5, 25.5, 10.5, 10)
    for k, colour in enumerate([BLUE, ORANGE, AQUA]):
        series.plot(rng.standard_normal(60) * (0.6 + 0.3 * k) + 4.5 * k, color=colour, linewidth=0.5)
    ax.text(5.75, 24.3, "60 daily returns\nof 49 industries", ha="center", va="top", fontsize=6, color=INK)
    arrow(11.3, 30.5, 14.3, 30.5)
    box(14.5, "Linear\nembedding", w=10)
    ax.text(19.5, 25.6, "one token\nper industry", ha="center", va="top", fontsize=6, color=INK, linespacing=1.1)
    arrow(24.7, 30.5, 27.8, 30.5)
    for k, x in enumerate([28.0, 44.0, 60.0]):
        box(x, f"Block {k + 1}", w=11.5, shade="#e8eef8")
    arrow(39.7, 30.5, 43.8, 30.5)
    arrow(55.7, 30.5, 59.8, 30.5)
    arrow(71.7, 30.5, 74.8, 30.5)
    box(75.0, "Linear\nhead", w=8)
    arrow(83.2, 30.5, 86.3, 30.5)
    out = inset(86.5, 25.5, 12.5, 10)
    vals = rng.standard_normal(12)
    vals -= vals.mean()
    out.bar(range(12), vals, color=[BLUE if v > 0 else ORANGE for v in vals], width=0.8)
    out.axhline(0, color=MUTED, linewidth=0.4)
    ax.text(92.75, 24.3, "relative volatility\nforecasts", ha="center", va="top", fontsize=6, color=INK)

    for x, site, reads in [(41.75, "read $h^{(1)}$", "SAE at block 1\nT1, T2, T3"), (56.9, "read $h^{(2)}$", "SAE at block 2\nC1, C2")]:
        arrow(x, 30.5, x, 17.3)
        ax.text(x - 0.8, 22.5, site, ha="right", va="center", fontsize=6.5, color=INK)
        code = inset(x - 7, 9.0, 14, 8)
        z = np.zeros(64)
        idx = rng.choice(64, 6, replace=False)
        z[idx] = rng.uniform(0.3, 1.0, 6)
        code.vlines(range(64), 0, z, color=ORANGE, linewidth=1.0)
        code.set_ylim(0, 1.1)
        code.set_xlim(-1, 64)
        ax.text(x, 7.8, reads, ha="center", va="top", fontsize=6, color=INK, linespacing=1.15)
    ax.add_patch(FancyArrowPatch((58.7, 17.3), (58.7, 30.3), arrowstyle="-|>", mutation_scale=6, linewidth=0.9, color=ORANGE))
    ax.text(59.6, 23.3, "write back\n$h + \\alpha z_j d_j$", ha="left", va="center", fontsize=6.5, color=ORANGE, linespacing=1.15)
    ax.text(26.0, 13.0, "sparse code:\n512 latents,\n32 active", ha="center", va="center", fontsize=6, color=MUTED)

    ax.text(49.75, 37.3, "each block: attention across industries, then MLP", ha="center", va="center", fontsize=6, color=MUTED)
    for x, mask, label in [(72.5, np.ones((7, 7)), "full model"), (86.5, np.eye(7), "no-cross-attention\nmodel")]:
        m = inset(x, 6.0, 8.5, 11.3)
        m.imshow(mask, cmap="Blues", vmin=0, vmax=1.6, aspect="auto")
        ax.text(x + 4.25, 5.0, label, ha="center", va="top", fontsize=6, color=INK, linespacing=1.1)
    ax.text(83.75, 19.2, "attention allowed between industries", ha="center", va="center", fontsize=6, color=MUTED)

    b = fig.add_axes([0.12, 0.09, 0.86, 0.2])
    rows = [("Main split", [(1990, 28, "train"), (2018, 3, "val"), (2021, 5, "test")]),
            ("Fold 1", [(1990, 14, "train"), (2004, 3, "val")]),
            ("Fold 2", [(1990, 21, "train"), (2011, 3, "val")])]
    colours = {"train": BLUE, "val": ORANGE, "test": AQUA}
    names = {"train": "Training", "val": "Validation", "test": "Test (read once)"}
    seen = set()
    for r, (_, spans) in enumerate(rows):
        for start, length, kind in spans:
            b.barh(2 - r, length, left=start, height=0.62, color=colours[kind], label=None if kind in seen else names[kind])
            seen.add(kind)
    b.set_yticks([2, 1, 0], [r[0] for r in rows], fontsize=6.5)
    b.set_xlim(1990, 2026)
    b.set_xticks([1990, 1995, 2000, 2005, 2010, 2015, 2020, 2026], ["1990", "1995", "2000", "2005", "2010", "2015", "2020", "2026"], fontsize=6.5)
    b.grid(axis="y", visible=False)
    b.legend(fontsize=6, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 0.98), handlelength=1.0, columnspacing=1.0, borderaxespad=0.1)
    b.set_title("(b) Calendar splits", fontsize=8, loc="left", pad=2)
    fig.savefig(OUT / "overview.pdf")
    plt.close(fig)


def feature_timeseries_figure() -> None:
    """Volatility level and activation of feature 362 for the industry with the median validation correlation."""
    d = pd.read_csv(ROOT / "outputs/study2_b4/tables/feature_timeseries_T1_362.csv", parse_dates=["date"])
    val = d[d.split == "val"]
    rho = val.groupby("industry")[["concept", "activation"]].apply(
        lambda g: g.concept.corr(g.activation, method="spearman")).sort_values()
    name = rho.index[len(rho) // 2]
    g = d[d.industry == name].sort_values("date")
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 2.5), sharex=True)
    rows = [("concept", "T1 volatility level", INK), ("activation", "Feature 362 activation", ORANGE)]
    for ax, (col, label, colour) in zip(axes, rows):
        for split, shade in [("val", "#eeeeee"), ("test", "#fde9df")]:
            part = g[g.split == split]
            ax.axvspan(part.date.min(), part.date.max(), color=shade, linewidth=0)
            ax.plot(part.date, part[col], color=colour, linewidth=0.7)
        ax.set_ylabel(label, fontsize=7)
        ax.grid(axis="x", visible=False)
    top = axes[0].get_ylim()[1]
    for split, text in [("val", "validation"), ("test", "test")]:
        part = g[g.split == split]
        axes[0].text(part.date.min() + (part.date.max() - part.date.min()) / 2, top, text,
                     ha="center", va="bottom", fontsize=7, color=MUTED)
    axes[1].set_xlabel(f"Forecast origin (industry: {name})")
    fig.align_ylabels(axes)
    fig.tight_layout(pad=0.4, h_pad=0.6)
    fig.savefig(OUT / "feature_timeseries.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    study2_figure()
    study3_figure()
    analysis_figure()
    overview_figure()
    feature_timeseries_figure()
