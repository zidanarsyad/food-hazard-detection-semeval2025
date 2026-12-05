"""Charts for the redesigned poster (A1, two 266 mm columns), recoloured to the logo palette.

Labels, titles and axis texts follow the original poster in poster_html/.
Data: the CSVs shipped with poster_html/assets/paper_figures (values from experiments/LOG.md and results/).

  python -I poster_html_v2/make_charts.py   # reads assets/paper_figures (CSV copies from poster_html/), writes assets/charts
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
for f in sorted(x for x in os.listdir(os.path.join(HERE, "assets", "fonts")) if x.endswith((".ttf", ".otf"))):
    font_manager.fontManager.addfont(os.path.join(HERE, "assets", "fonts", f))

INK, MUTED, GRID = "#14213D", "#5F6B7A", "#E3E8EC"
OURS = "#03B8DE"      # IMT Atlantique logo blue (bars)
OURS_TXT = "#0A7FA8"  # darker shade for text
COL = {
    "Ours (full system)": OURS,
    "Ours (before re-ranking)": OURS,
    "TF-IDF SVM + augmentation": "#0B4F6C",
    "TF-IDF SVM": "#5B8BA6",
    "DeBERTa, focal loss": "#9FBACB",
    "DeBERTa, logit-adjusted": "#CFDDE6",
    "published": "#EEF1F3",
}
EDGE_PUB = "#B8C2C8"
W = 246 / 25.4  # panel width in inches

plt.rcParams.update({
    "font.family": "Inter", "font.size": 18, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 19, "axes.titlelocation": "left",
    "svg.fonttype": "path", "axes.linewidth": 1.2, "legend.frameon": False,
})


def save(fig, out, name):
    # tight bbox: nothing is clipped whatever the panel height
    fig.savefig(os.path.join(out, name + ".svg"), transparent=True, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def longtail(src, out, h):
    d = pd.read_csv(os.path.join(src, "fig_longtail.csv"))
    labs = [("hazard-category", "Hazard category"), ("product-category", "Product category"), ("hazard", "Hazard"),
            ("product", "Product")]
    fig, axes = plt.subplots(1, 4, figsize=(W, h), sharey=True, gridspec_kw={"wspace": 0.10})
    for ax, (lab, title) in zip(axes, labs):
        n = np.sort(d.loc[d.label == lab, "dev_reports"].to_numpy())[::-1]
        x = np.arange(1, len(n) + 1)
        rare = n < 10
        wbar = 0.8 if len(n) <= 30 else 1.0
        ax.bar(x[~rare], n[~rare], width=wbar, color="#9FBACB", lw=0)
        ax.bar(x[rare], n[rare], width=wbar, color=OURS, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(0.8, 4000)
        ax.set_xlim(0.4, len(n) + 0.6)
        ax.axhline(10, color=INK, lw=1.3, ls=(0, (3, 2)))
        ax.set_title(f"{title}\n{len(n):,} classes", fontsize=17, pad=6)
        ax.text(0.97, 0.95, f"{rare.sum():,} below 10", transform=ax.transAxes, ha="right", va="top",
                color=OURS_TXT, fontsize=16, fontweight="bold")
        ax.set_xlabel("class rank", fontsize=15)
        ticks = {10: [5, 10], 22: [10, 20], 128: [0, 50, 100], 1068: [0, 500, 1000]}[len(n)]
        ax.set_xticks(ticks)
        ax.tick_params(axis="both", labelsize=15)
    axes[0].set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    axes[0].set_ylabel("dev reports per class", fontsize=15)
    axes[3].text(0.97, 0.36, "10 reports", transform=axes[3].transAxes, ha="right", fontsize=14, color=MUTED)
    fig.subplots_adjust(left=0.1, right=0.975, top=0.80, bottom=0.17)
    save(fig, out, "longtail")


def test_results(src, out, h):
    d = pd.read_csv(os.path.join(src, "fig_test_results.csv"))
    order = list(d.system)  # original order and labels
    d = d.set_index("system")
    ci = {"ST1": (0.7273, 0.8515), "ST2": (0.4815, 0.5353)}
    fig, axes = plt.subplots(1, 2, figsize=(W, h), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(order))[::-1]
    for ax, st, title in ((axes[0], "ST1", "ST1: categories"), (axes[1], "ST2", "ST2: exact hazard and product")):
        for yi, s in zip(y, order):
            pub = d.loc[s, "source"] == "published"
            c = COL["published"] if pub else COL.get(s, OURS)
            v = d.loc[s, st]
            ax.barh(yi, v, color=c, height=0.72, edgecolor=EDGE_PUB if pub else c, lw=1)
            bold = s == "Ours (full system)"
            xt = ci[st][1] + 0.015 if bold else v + 0.012
            ax.text(xt, yi, f"{v:.3f}", va="center", fontsize=16, fontweight="bold" if bold else "normal",
                    color=OURS_TXT if bold else INK)
        o = d.loc["Ours (full system)", st]
        ax.errorbar(o, y[order.index("Ours (full system)")], xerr=[[o - ci[st][0]], [ci[st][1] - o]], color=INK,
                    capsize=6, lw=2)
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])
        ax.tick_params(axis="x", labelsize=14)
        ax.set_title(title, fontsize=16)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, order, fontsize=15)
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == "Ours (full system)":
            lab.set_fontweight("bold"); lab.set_color(OURS_TXT)
    fig.text(0.64, -0.02, "official score on the test set (997 reports)", ha="center", fontsize=15)
    top = 1 - 0.75 / h
    fig.subplots_adjust(left=0.315, right=0.965, top=top, bottom=0.13)
    fig.legend(handles=[Patch(facecolor=COL["published"], edgecolor=EDGE_PUB, label="published systems (Randl et al., 2025)")],
               loc="lower center", bbox_to_anchor=(0.64, top + 0.38 / h), fontsize=15)
    save(fig, out, "test_results")


def freq_groups(src, out, h):
    d = pd.read_csv(os.path.join(src, "fig_frequency_groups.csv"))
    systems = ["Ours (before re-ranking)", "TF-IDF SVM + augmentation", "TF-IDF SVM", "DeBERTa, logit-adjusted",
               "DeBERTa, focal loss"]
    fig, axes = plt.subplots(1, 2, figsize=(W, h), sharey=True, gridspec_kw={"wspace": 0.06})
    names = {"tail": "tail (1–9)", "medium": "medium (10–49)", "head": "head (50+)"}
    for ax, lab, title in ((axes[0], "hazard", "Hazard (128 classes)"), (axes[1], "product", "Product (1,068 classes)")):
        g = d[d.label == lab]
        groups = ["tail", "medium", "head"]
        w = 0.16
        for i, s in enumerate(systems):
            vals = [g[(g.group == gr) & (g.system == s)].macro_f1.iloc[0] for gr in groups]
            ax.bar(np.arange(3) + (i - 2) * w, vals, width=w, color=COL[s], label=s)
        ours = [g[(g.group == gr) & (g.system == systems[0])].macro_f1.iloc[0] for gr in groups]
        for xi, v in enumerate(ours):
            ax.text(xi - 2 * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=14, fontweight="bold", color=OURS_TXT)
        ncls = [g[g.group == gr].classes.iloc[0] for gr in groups]
        ax.set_xticks(range(3), [f"{names[gr]}\n{n} classes" for gr, n in zip(groups, ncls)], fontsize=14)
        ax.set_title(title, fontsize=17)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=14)
        ax.tick_params(axis="x", length=0)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])
    axes[0].set_ylabel("macro-F1 (dev, out-of-fold)", fontsize=14)
    h_, l_ = axes[0].get_legend_handles_labels()
    top = 1 - 1.1 / h
    fig.subplots_adjust(left=0.085, right=0.995, top=top, bottom=0.19)
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=14, bbox_to_anchor=(0.53, top + 0.38 / h), columnspacing=1.2,
               handlelength=1.2)
    save(fig, out, "freq_groups")


def stage_c(src, out, h):
    d = pd.read_csv(os.path.join(src, "fig_stage_c.csv")).set_index("label")
    fig, ax = plt.subplots(figsize=(W, h))
    for lab, yi in (("hazard", 1), ("product", 0)):
        fx, br = d.loc[lab, "wrong_to_right"], d.loc[lab, "right_to_wrong"]
        ax.barh(yi, fx, color=OURS, height=0.6)
        ax.barh(yi, -br, color="#9FBACB", height=0.6)
        ax.text(fx + 2, yi, f"{fx} fixed", va="center", fontsize=16, fontweight="bold", color=OURS_TXT)
        ax.text(-br - 2, yi, f"{br} broken", va="center", ha="right", fontsize=16, color=INK)
    a = d["accuracy_before"]; b = d["accuracy_after"]
    ax.set_yticks([1, 0], [f"hazard: accuracy\n{a['hazard']:.3f} → {b['hazard']:.3f}",
                           f"product: accuracy\n{a['product']:.3f} → {b['product']:.3f}"], fontsize=14)
    ax.axvline(0, color=INK, lw=1.3)
    ax.set_xlim(-62, 135)
    ax.set_xticks([-50, -25, 0, 25, 50, 75, 100, 125], ["50", "25", "0", "25", "50", "75", "100", "125"])
    ax.tick_params(axis="x", labelsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("fold-4 reports whose label the re-ranker changed", fontsize=14)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=OURS, label="wrong → right (fixed)"),
                       Patch(color="#9FBACB", label="right → wrong (broken)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=14)
    fig.subplots_adjust(left=0.215, right=0.98, top=1 - 0.45 / h, bottom=0.27)
    save(fig, out, "stage_c")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "assets", "paper_figures")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "assets", "charts")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        if f.endswith((".svg", ".png")):
            os.remove(os.path.join(out, f))
    longtail(src, out, 3.1)
    test_results(src, out, 3.45)
    freq_groups(src, out, 3.0)
    stage_c(src, out, 1.85)
    print("ok")
