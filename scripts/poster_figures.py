"""Poster versions of the result figures and the long-tail figure, and the system diagram, for the A1 poster in
poster_html/.

    python -I scripts/poster_figures.py     # writes poster_html/assets/paper_figures/<name>.png and <name>.csv

The data and marks are those of scripts/result_figures.py (paper) and of the long-tail figure in
scripts/make_figures.py (proposal), redrawn at print size: every figure is 10 in wide, the inner width of a poster
column, so its text prints at the point sizes set below (the paper figures would print at about 10 pt). The poster
drops the two ablation rows from the test-results chart (the poster's ablation table carries them) and names the
systems by what they are instead of by run ID. Reads results/ and the dev reports (train + valid) only, never test
labels.
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

import result_figures as RF  # noqa: E402  (palette, rounded bars, axis style, published scores)

OUT = os.path.join(ROOT, "poster_html", "assets", "paper_figures")
WIDTH = 10.0  # inches: the inner width of a card in a poster column (257 mm)
FS = {"base": 16, "title": 18, "label": 15, "small": 14}  # points at print size
DPI = 400  # PNG resolution: at least 300 ppi at print size, also after scripts/poster_print.py adds the tape margin

# The UGM brand sans (as on the poster) when installed, else the paper figures' font. A list of families (not the
# generic "sans-serif") lets matplotlib take the glyphs Gama-Sans lacks (en dash, arrows) from the next font.
_installed = {f.name for f in font_manager.fontManager.ttflist}
SANS = [f for f in ("Gama-Sans", "Segoe UI", "DejaVu Sans") if f in _installed or f == "DejaVu Sans"]
plt.rcParams.update({"font.family": SANS, "font.size": FS["base"], "axes.titlesize": FS["title"],
                     "axes.labelsize": FS["label"], "xtick.labelsize": FS["label"], "ytick.labelsize": FS["label"],
                     "legend.fontsize": FS["label"], "axes.linewidth": 1.2, "axes.titlepad": 10})

# Poster palette, drawn from the poster's teal and saffron and checked with the dataviz validator (light mode on
# white: lightness band, chroma floor, CVD and normal-vision separation, contrast all pass). Each system keeps its
# colour in every chart; published systems are neutral gray.
PAL = {"D2-final": "#00939A", "E0aug": "#C8870F", "E0": "#3D74C4", "A1": "#C2506F", "A2": "#7A63B5"}
PUBLISHED_GRAY = "#9AA3A1"
FIXED, BROKEN = "#00939A", "#C8472F"  # validated diverging pair
# cool neutrals on a white plot surface, to sit on the poster's white page
RF.SURFACE, RF.GRID, RF.AXIS = "#FFFFFF", "#E3E8E7", "#B8C2C0"
RF.INK, RF.INK2, RF.MUTED = "#1A1A1A", "#4B5755", "#7D8886"
plt.rcParams.update({"axes.edgecolor": RF.AXIS, "axes.labelcolor": RF.INK2, "xtick.color": RF.INK2,
                     "ytick.color": RF.INK2, "text.color": RF.INK, "axes.titlecolor": RF.INK,
                     "axes.facecolor": RF.SURFACE, "figure.facecolor": RF.SURFACE, "savefig.facecolor": RF.SURFACE})

# system names on the poster (run IDs in brackets): E0, E0-aug, A1, A2, D2-final
NAMES = {"D2-final": "Ours (full system)", "E0aug": "TF-IDF SVM + augmentation", "E0": "TF-IDF SVM",
         "A1": "DeBERTa, logit-adjusted", "A2": "DeBERTa, focal loss"}
RUN = {"E0aug": "E0-tfidf-svm-aug", "E0": "E0-tfidf-svm", "A1": "A1-debv3l-la-e10-rerun",
       "A2": "A2-debv3l-focal-rerun"}


def new_figure(height, ncols=1, **kw):
    """Constrained layout, so figure-level legends and labels get their own space."""
    return plt.subplots(1, ncols, figsize=(WIDTH, height), layout="constrained", **kw)


def save(fig, name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=DPI, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", os.path.relpath(os.path.join(OUT, name), ROOT) + ".{png,csv}")


def fig_longtail(dev):
    """Reports per class in dev, one panel per label, log scale; dashed line at the tail threshold (10 reports)."""
    titles = {"hazard-category": "Hazard category", "product-category": "Product category",
              "hazard": "Hazard", "product": "Product"}
    fig, axes = new_figure(2.75, ncols=4, sharey=True)
    rows = []
    for ax, lab in zip(axes, titles):
        counts = dev[lab].value_counts()
        c = counts.to_numpy()
        x = np.arange(1, len(c) + 1)
        tail = int((c < 10).sum())
        if len(c) <= 30:
            ax.bar(x, c, width=0.78, color=PAL["D2-final"], linewidth=0)
            ax.set_xlim(0.3, len(c) + 0.7)
        else:
            ax.fill_between(x, c, step="mid", color=PAL["D2-final"], linewidth=0)
            ax.set_xlim(0, len(c) + 1)
        ax.set_yscale("log")
        ax.set_ylim(0.8, 4000)
        ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(10, color=RF.INK2, linewidth=1.3, linestyle=(0, (4, 3)))
        ax.set_title(f"{titles[lab]}\n{len(c):,} classes", loc="left", fontsize=FS["title"], linespacing=1.15)
        ax.text(0.97, 0.96, f"{tail:,} below 10", transform=ax.transAxes, ha="right", va="top",
                fontsize=FS["small"], color=RF.INK, fontweight="bold")
        ax.set_xlabel("class rank", fontsize=FS["small"])
        RF.style(ax, "y")
        ax.tick_params(labelsize=FS["small"])
        rows += [(lab, cls, int(n), "tail" if n < 10 else "") for cls, n in counts.items()]
    axes[0].set_ylabel("dev reports per class", fontsize=FS["small"])
    # name the dashed line where it crosses empty space: right end of the product panel (the tail sits below it)
    axes[3].text(0.97, 10 * 1.15, "10 reports", transform=axes[3].get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=FS["small"], color=RF.INK2)
    save(fig, "fig_longtail", ["label", "class", "dev_reports", "tail (<10)"], rows)


def fig_test_results(scores):
    """Test ST1 / ST2: the final system (with 95% CI), its members, the official baselines, the best submissions."""
    r = scores["D2-final"]
    vs = r["vs_baselines"]
    pub = {name: (s1, s2) for name, s1, s2 in RF.PUBLISHED}
    member = lambda key: (NAMES[key], vs[RUN[key]]["ST1"]["baseline_score"],  # noqa: E731
                          vs[RUN[key]]["ST2"]["baseline_score"], key)
    rows = [("Best submissions", *pub["Best submitted (Anastasia / SRCB)"], "published"),
            (NAMES["D2-final"], r["ST1"]["score"], r["ST2"]["score"], "D2-final"),
            member("E0aug"), member("E0"), member("A2"), member("A1"),
            ("Baseline: BERT", *pub["Official baseline: BERT"], "published"),
            ("Baseline: TF-IDF + LR", *pub["Official baseline: TF-IDF + LR"], "published")]
    cis = (r["ST1"]["ci95"], r["ST2"]["ci95"])
    fig, axes = new_figure(4.35, ncols=2, sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for ax, title in zip(axes, ("ST1: categories", "ST2: exact hazard and product")):
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(title, loc="left")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])
        RF.style(ax, "x")
    axes[0].set_yticks(ypos, [row[0] for row in rows])
    for lbl in axes[0].get_yticklabels():
        if lbl.get_text() == NAMES["D2-final"]:
            lbl.set_fontweight("bold")
            lbl.set_color(RF.INK)
    fig.supxlabel("official score on the test set (997 reports)", fontsize=FS["label"], color=RF.INK2)
    # rows are labelled by name and coloured as in the frequency chart; the legend only explains gray
    fig.legend([Rectangle((0, 0), 1, 1, color=PUBLISHED_GRAY)], ["published systems (Randl et al., 2025)"],
               loc="outside upper center", ncol=1, handlelength=1.0)
    fig.get_layout_engine().set(wspace=0.06)  # keeps the "1" of ST1 clear of the "0" of ST2
    fig.canvas.draw()  # final axes geometry before the rounded bars (their corner radius is set in pixels)
    for k, ax in enumerate(axes):
        ci = cis[k]
        for y, row in zip(ypos, rows):
            val, ours = row[1 + k], row[0] == NAMES["D2-final"]
            RF.rbar(ax, y, 0, val, 0.62, PAL.get(row[3], PUBLISHED_GRAY), horizontal=True)
            ax.text((max(val, ci[1]) if ours else val) + 0.015, y, f"{val:.3f}", va="center", ha="left",
                    fontsize=FS["small"], color=RF.INK if ours else RF.INK2,
                    fontweight="bold" if ours else "normal")
        y0 = ypos[1]
        ax.plot(ci, [y0, y0], color=RF.INK, linewidth=1.6, solid_capstyle="butt")
        for c in ci:
            ax.plot([c, c], [y0 - 0.2, y0 + 0.2], color=RF.INK, linewidth=1.6)
    save(fig, "fig_test_results", ["system", "ST1", "ST2", "source"], rows)


def fig_frequency_groups(ea):
    """Dev out-of-fold macro-F1 by class-frequency group, members and the final ensemble."""
    order = ["D2-final", "E0aug", "E0", "A1", "A2"]
    # on dev the frozen system's bars are the tuned ensemble WITHOUT Stage C (LLM answers exist for fold 4 only)
    names = {**NAMES, "D2-final": "Ours (before re-ranking)"}
    groups = ("tail", "medium", "head")
    bounds = {"tail": "1–9", "medium": "10–49", "head": "50+"}
    mfg = ea["members_frequency_groups"]
    counts = {(r["label"], r["group"]): r["classes"] for r in mfg["D2-final"]}
    fig, axes = new_figure(2.85, ncols=2, sharey=True)
    for ax, lab in zip(axes, ("hazard", "product")):
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(range(3), [f"{grp} ({bounds[grp]})\n{counts[(lab, grp)]:,} classes" for grp in groups])
        ax.set_title(f"{lab.capitalize()} ({'128' if lab == 'hazard' else '1,068'} classes)", loc="left")
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])
        RF.style(ax, "y")
    axes[0].set_ylabel("macro-F1 (dev, out-of-fold)")
    handles = [Rectangle((0, 0), 1, 1, color=PAL[k]) for k in order]
    # the legend fills column by column; this order makes its rows read in bar order (rows: 0 1 2 / 3 4)
    pick = [0, 3, 1, 4, 2]
    fig.legend([handles[i] for i in pick], [names[order[i]] for i in pick], loc="outside upper center", ncol=3,
               handlelength=1.0, columnspacing=1.4)
    fig.get_layout_engine().set(wspace=0.05)
    fig.canvas.draw()
    rows = []
    width, gap = 0.16, 0.02
    for ax, lab in zip(axes, ("hazard", "product")):
        for s, key in enumerate(order):
            vals = {r["group"]: r["macro_f1"] for r in mfg[key] if r["label"] == lab}
            for g, grp in enumerate(groups):
                x = g + (s - 2) * width
                RF.rbar(ax, x, 0, vals[grp], width - gap, PAL[key], horizontal=False)
                if key == "D2-final":
                    ax.text(x, vals[grp] + 0.02, f"{vals[grp]:.2f}", ha="center", va="bottom",
                            fontsize=FS["small"], color=RF.INK, fontweight="bold")
                rows.append((lab, grp, counts[(lab, grp)], names[key], round(vals[grp], 4)))
    save(fig, "fig_frequency_groups", ["label", "group", "classes", "system", "macro_f1"], rows)


def fig_stage_c(ea):
    """What the Stage C re-ranker fixed (wrong -> right) and broke (right -> wrong) on dev fold 4."""
    sc = ea["stage_c_fold4"]
    labs = ("hazard", "product")
    fig, ax = new_figure(2.05)
    lim = max(sc[lab]["wrong_to_right"] for lab in labs) * 1.32
    ax.set_xlim(-lim * 0.42, lim)
    ax.set_ylim(-0.6, 1.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set_yticks((1, 0), [f"{lab}: accuracy\n{sc[lab]['accuracy_fold4_before']:.3f} → "
                           f"{sc[lab]['accuracy_fold4_after']:.3f}" for lab in labs])
    ax.set_xlabel("fold-4 reports whose label the re-ranker changed")
    RF.style(ax, "x")
    handles = [Rectangle((0, 0), 1, 1, color=FIXED), Rectangle((0, 0), 1, 1, color=BROKEN)]
    fig.legend(handles, ["wrong → right (fixed)", "right → wrong (broken)"], loc="outside upper center", ncol=2,
               handlelength=1.0)
    fig.canvas.draw()
    rows = []
    for y, lab in zip((1, 0), labs):
        t = sc[lab]
        RF.rbar(ax, y, 0, t["wrong_to_right"], 0.56, FIXED, horizontal=True)
        RF.rbar(ax, y, 0, -t["right_to_wrong"], 0.56, BROKEN, horizontal=True)
        ax.text(t["wrong_to_right"] + 2, y, f"{t['wrong_to_right']} fixed", va="center", fontsize=FS["small"],
                color=RF.INK, fontweight="bold")
        ax.text(-t["right_to_wrong"] - 2, y, f"{t['right_to_wrong']} broken", va="center", ha="right",
                fontsize=FS["small"], color=RF.INK)
        rows.append((lab, t["changed"], t["wrong_to_right"], t["right_to_wrong"], t["wrong_to_wrong"],
                     round(t["accuracy_fold4_before"], 4), round(t["accuracy_fold4_after"], 4)))
    ax.axvline(0, color=RF.AXIS, linewidth=1.2)
    save(fig, "fig_stage_c", ["label", "changed", "wrong_to_right", "right_to_wrong", "wrong_to_wrong",
                              "accuracy_before", "accuracy_after"], rows)


def fig_pipeline():
    """System overview for the Methodology section: how one report is labelled (solid arrows) and where the
    synthetic notices enter training (dashed). It draws the final system of paper/main.tex, Section 4, in the
    poster's colours: teal for the classifiers and the ensemble, saffron for the LLM (Qwen2.5-7B-Instruct), deep teal
    for the output. The numbers come from experiments/LOG.md (B1-qwen7b-aug, C1-qwen7b-qlora) and
    results/final_config.json. Coordinates are in 0.1 in, so text prints at the point sizes given."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: PLC0415
    teal, teal_deep, teal_light = "#1F7479", "#0E4A4E", "#E7F1F1"  # poster tokens: accent, accent-deep, accent-light
    gold, gold_soft, grey = "#C8870F", "#FBF0D9", PUBLISHED_GRAY  # poster tokens: gold, gold-soft
    title_fs, text_fs, note_fs = 15.5, 14, 13.5
    width, height = 100.0, 32.4
    fig = plt.figure(figsize=(width / 10, height / 10))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    rows = []

    def lines_at(lines, cx, cy, ink, n_bold=1):
        """Centre a block of lines on (cx, cy): the first n_bold in bold, the rest regular. Baselines are placed
        from font metrics in units (ascent 0.72 em, descent 0.23 em, 1.17 em line pitch)."""
        sizes = [title_fs if i < n_bold else text_fs for i in range(len(lines))]
        pitch = [0.0] + [1.17 * sizes[i] / 7.2 for i in range(1, len(lines))]
        total = 0.72 * sizes[0] / 7.2 + sum(pitch) + 0.23 * sizes[-1] / 7.2
        base = cy + total / 2 - 0.72 * sizes[0] / 7.2
        for i, (line, fs) in enumerate(zip(lines, sizes)):
            base -= pitch[i]
            ax.text(cx, base, line, ha="center", va="baseline", fontsize=fs, color=ink, zorder=6,
                    fontweight="bold" if i < n_bold else "normal")

    def box(name, x0, y0, x1, y1, face, edge, lines, ink=RF.INK, n_bold=1, dashed=False):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.1",
                                    facecolor=face, edgecolor=edge, linewidth=1.8, zorder=2,
                                    linestyle=(0, (4, 2.2)) if dashed else "-"))
        if lines:
            lines_at(lines, (x0 + x1) / 2, (y0 + y1) / 2, ink, n_bold)
        rows.append((name, "box", " | ".join(lines)))

    def pill(x0, y0, x1, y1, label):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor="#FFFFFF", edgecolor=teal, linewidth=1.3, zorder=3))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, ha="center", va="center", fontsize=text_fs, color=RF.INK,
                zorder=6)
        rows.append((label, "classifier", ""))

    def arrow(p, q, color=RF.INK2, dashed=False):
        """Shaft from p to q with a solid head at q; a dashed shaft stops at the head, so the head stays solid."""
        head = 1.25  # head length in units
        (x0, y0), (x1, y1) = p, q
        d = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        base = (x1 - ux * head, y1 - uy * head)
        ax.plot([x0, base[0]], [y0, base[1]], color=color, linewidth=2.2, solid_capstyle="butt",
                dash_capstyle="butt", linestyle=(0, (3.2, 2.0)) if dashed else "-", zorder=5)
        ax.add_patch(FancyArrowPatch((base[0] - ux * 0.3, base[1] - uy * 0.3), q, arrowstyle="-|>,head_length=0.7,"
                                     "head_width=0.4", mutation_scale=18, color=color, linewidth=0.1,
                                     shrinkA=0, shrinkB=0, zorder=5))

    def note(x, y, lines, ha="left"):
        pitch = 1.17 * note_fs / 7.2
        for i, line in enumerate(lines):
            ax.text(x, y + (len(lines) - 1) * pitch / 2 - i * pitch, line, ha=ha, va="center_baseline",
                    fontsize=note_fs, style="italic", color=RF.INK2, zorder=6)
        rows.append((" ".join(lines), "arrow label", ""))

    # top lane: report -> four classifiers -> weighted vote
    top0, top1, mid = 17.9, 32.1, 25.0
    box("report", 0.3, 20.5, 9.4, 29.5, "#FFFFFF", grey, ["Recall", "notice"], n_bold=2)
    box("classifiers", 13.0, top0, 69.0, top1, teal_light, teal, [])
    ax.text(41.0, top1 - 1.25 - 0.72 * title_fs / 7.2, "Four classifiers, trained on dev", ha="center",
            va="baseline", fontsize=title_fs, fontweight="bold", color=RF.INK, zorder=6)
    rows.append(("classifiers", "box", "Four classifiers, trained on dev"))
    col1, col2, row1, row2 = (14.4, 41.4), (42.6, 67.6), (24.35, 27.95), (19.6, 23.2)
    pill(*col1[:1], row1[0], col1[1], row1[1], NAMES["A1"])
    pill(col2[0], row1[0], col2[1], row1[1], NAMES["A2"])
    pill(col1[0], row2[0], col1[1], row2[1], NAMES["E0aug"])
    pill(col2[0], row2[0], col2[1], row2[1], NAMES["E0"])
    box("vote", 73.0, top0, 99.7, top1, teal_light, teal,
        ["Weighted vote", "per-label weights", "tuned out of fold;", "hierarchy-aware", "category decoding"])
    arrow((9.4, mid), (13.0, mid))
    arrow((69.0, mid), (73.0, mid))

    # bottom lane: synthetic notices (training only), the re-ranker, the final labels
    bot0, bot1 = 0.3, 12.3
    box("augmentation", 0.3, bot0, 30.6, bot1, gold_soft, gold,
        ["Qwen2.5-7B, used as is", "writes 6,053 synthetic", "notices for rare classes", "(< 10 dev examples)"],
        dashed=True)
    box("re-ranker", 34.6, bot0, 69.0, bot1, gold_soft, gold,
        ["Qwen2.5-7B, QLoRA-fine-tuned", "reads the report, the SVM’s", "shortlist and 3 similar dev",
         "reports; writes hazard, product"])
    box("final", 73.0, bot0, 99.7, bot1, teal_deep, teal_deep,
        ["Final labels", "the vote; the LLM’s", "hazard and product", "where the vote is unsure"], ink="#FFFFFF")
    arrow((86.35, top0), (86.35, bot1))                          # vote -> final labels
    arrow((sum(col2) / 2, row2[0]), (sum(col2) / 2, bot1))     # TF-IDF SVM -> re-ranker
    arrow((69.0, (bot0 + bot1) / 2), (73.0, (bot0 + bot1) / 2))  # re-ranker -> final labels
    arrow((24.0, bot1), (24.0, row2[0]), color=gold, dashed=True)  # synthetic notices -> SVM + augmentation
    gap = (bot1 + top0) / 2
    note(25.4, gap, ["training data"])
    note(sum(col2) / 2 + 1.4, gap, ["for the ≈ 50% of reports", "the SVM is least sure of"])
    save(fig, "fig_pipeline", ["element", "kind", "text"], rows)


# provenance for poster_html/FIGURE_MANIFEST.json (the poster's asset gate): what each figure redraws, from what
PROVENANCE = {
    "fig_longtail": ("proposal/figures/fig_longtail.png (scripts/make_figures.py)",
                     ["data/raw train + valid via fhd.load_dev() (dev only)"],
                     "Reports per class in dev, log scale; dashed line at 10 reports"),
    "fig_test_results": ("paper/figures/fig_test_results.pdf (scripts/result_figures.py)",
                         ["results/test_scores.json", "published scores of Randl et al. (2025)"],
                         "Test ST1/ST2 of the full system, its members, the official baselines, the best submissions"),
    "fig_frequency_groups": ("paper/figures/fig_frequency_groups.pdf (scripts/result_figures.py)",
                             ["results/error_analysis/D2-final.json"],
                             "Dev out-of-fold macro-F1 by class-frequency group"),
    "fig_stage_c": ("paper/figures/fig_stage_c.pdf (scripts/result_figures.py)",
                    ["results/error_analysis/D2-final.json"],
                    "What the Stage C re-ranker fixed and broke on dev fold 4"),
    "fig_pipeline": ("the system of paper/main.tex, Section 4 (Stages A-D); the proposal drew the planned version in "
                     "proposal/figures/fig_architecture.png",
                     ["experiments/LOG.md rows B1-qwen7b-aug, C1-qwen7b-qlora and D2-final",
                      "results/final_config.json", "results/C1-qwen7b-qlora/stage_c_summary.json"],
                     "System overview: how one report is labelled (solid arrows) and where the synthetic notices "
                     "enter training (dashed)"),
}


def write_manifest():
    """poster_html/FIGURE_MANIFEST.json: one entry per figure, with sha256 and pixel size (the asset gate checks
    both). These are re-renders of the paper/proposal figures from the same data, not crops of a PDF, so page and
    bbox are null."""
    import hashlib  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    figures = []
    for name, (counterpart, data, hint) in PROVENANCE.items():
        path = os.path.join(OUT, f"{name}.png")
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        with Image.open(path) as im:
            size = list(im.size)
        figures.append({"asset_id": name, "file": f"assets/paper_figures/{name}.png", "from_paper": True,
                        "page": None, "bbox": None, "dpi": DPI, "sha256": digest, "natural_px": size,
                        "caption_hint": hint, "generator": "scripts/poster_figures.py",
                        "paper_counterpart": counterpart, "data": data, "plotted_numbers": f"{name}.csv"})
    manifest = {"schema_version": 1,
                "source_pdf": {"path": None, "sha256": None,
                               "note": "figures are re-rendered at poster scale from the data behind the paper "
                                       "and proposal figures (see paper_counterpart); no PDF crops"},
                "figures": figures}
    out = os.path.join(ROOT, "poster_html", "FIGURE_MANIFEST.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("wrote", os.path.relpath(out, ROOT))


def main():
    import fhd  # noqa: PLC0415  (dev reports only; test labels are never loaded)
    with open(os.path.join(ROOT, "results", "test_scores.json"), encoding="utf-8") as f:
        scores = json.load(f)
    with open(os.path.join(ROOT, "results", "error_analysis", "D2-final.json"), encoding="utf-8") as f:
        ea = json.load(f)
    print("font:", SANS[0])
    fig_longtail(fhd.load_dev())
    fig_test_results(scores)
    fig_frequency_groups(ea)
    fig_stage_c(ea)
    fig_pipeline()
    write_manifest()


if __name__ == "__main__":
    main()
