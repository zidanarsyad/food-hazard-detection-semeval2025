"""Result figures for the paper and the A1 poster, from results/ only (never test labels).

    python -I scripts/result_figures.py        # writes paper/figures/fig_*.pdf, fig_*.png and fig_*.csv

  fig_test_results       test ST1 / ST2 of the frozen system, its ablations and members (results/test_scores.json)
                         beside the published baselines and best submissions (Randl et al., 2025; CLAUDE.md)
  fig_frequency_groups   dev OOF macro-F1 by class-frequency group (results/error_analysis/D2-final.json)
  fig_stage_c            what the Stage C re-ranker fixed and broke on dev fold 4 (same file)
  fig_hazard_confusion   dev OOF hazard-category confusion of the frozen system (same file)

Every figure has a CSV with the plotted numbers next to it (the table view). PDF is vector (poster); PNG is 300 dpi.
Palette and marks follow the dataviz reference instance: categorical slots in fixed order, one sequential blue ramp,
the blue/red diverging pair, hairline grids, thin bars with a rounded data end, legends for two or more series.
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures")

# reference palette (light mode): surfaces, ink, categorical slots, sequential blue, diverging pair
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
FIXED, BROKEN = "#2a78d6", "#e34948"

# published test scores, Randl et al. (2025) Tables 2-3, as in CLAUDE.md "Key numbers"
PUBLISHED = [("Best submitted (Anastasia / SRCB)", 0.8223, 0.5473),
             ("Official baseline: BERT", 0.667, 0.165),
             ("Official baseline: TF-IDF + LR", 0.498, 0.183)]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "legend.frameon": False, "axes.titleweight": "semibold", "axes.titlesize": 9,
    "axes.titlecolor": INK, "pdf.fonttype": 42})


def rbar(ax, pos, base, length, thick, color, horizontal, radius_frac=0.3):
    """A thin bar from `base`: one path, square at the baseline, rounded at the data end. The corner radius is set in
    display pixels, so it stays circular whatever the axis scales; set the axis limits BEFORE calling this."""
    if length == 0:
        return
    p0 = ax.transData.transform((0, 0))
    ppx = abs(ax.transData.transform((1, 0))[0] - p0[0])  # pixels per x data unit
    ppy = abs(ax.transData.transform((0, 1))[1] - p0[1])  # pixels per y data unit
    pp_len, pp_th = (ppx, ppy) if horizontal else (ppy, ppx)
    span, half = abs(length), thick / 2
    r_px = min(radius_frac * thick * pp_th, span * pp_len, half * pp_th)
    ru, rv, k = r_px / pp_len, r_px / pp_th, 0.5523  # radius along / across the bar; cubic quarter-circle factor
    local = [(0, -half), (span - ru, -half), (span - ru + k * ru, -half), (span, -half + rv - k * rv),
             (span, -half + rv), (span, half - rv), (span, half - rv + k * rv), (span - ru + k * ru, half),
             (span - ru, half), (0, half), (0, -half)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
             Path.CURVE4, Path.LINETO, Path.CLOSEPOLY]
    sign = 1 if length > 0 else -1
    verts = [(base + sign * u, pos + v) if horizontal else (pos + v, base + sign * u) for u, v in local]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, linewidth=0))


def style(ax, grid_axis):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", os.path.relpath(os.path.join(OUT, name), ROOT) + ".{pdf,png,csv}")


def fig_test_results(scores, pub_label="published (Randl et al., 2025)"):
    """pub_label: legend entry of the published scores (report/ cites the overview by number, so it passes its own)."""
    r = scores["D2-final"]
    vs = r["vs_baselines"]
    ours = [("Ours: D2-final (4 members + Stage C)", r["ST1"]["score"], r["ST2"]["score"], r["ST1"]["ci95"], r["ST2"]["ci95"]),
            ("D2 without Stage C", vs["D2-without-StageC"]["ST1"]["baseline_score"], vs["D2-without-StageC"]["ST2"]["baseline_score"]),
            ("D2 with equal weights", vs["D2-equal-weights"]["ST1"]["baseline_score"], vs["D2-equal-weights"]["ST2"]["baseline_score"]),
            ("E0 + Stage B data (TF-IDF + SVM)", vs["E0-tfidf-svm-aug"]["ST1"]["baseline_score"], vs["E0-tfidf-svm-aug"]["ST2"]["baseline_score"]),
            ("E0 TF-IDF + SVM", vs["E0-tfidf-svm"]["ST1"]["baseline_score"], vs["E0-tfidf-svm"]["ST2"]["baseline_score"]),
            ("A2 DeBERTa-v3-large, focal", vs["A2-debv3l-focal-rerun"]["ST1"]["baseline_score"], vs["A2-debv3l-focal-rerun"]["ST2"]["baseline_score"]),
            ("A1 DeBERTa-v3-large, logit-adj.", vs["A1-debv3l-la-e10-rerun"]["ST1"]["baseline_score"], vs["A1-debv3l-la-e10-rerun"]["ST2"]["baseline_score"])]
    rows = [(PUBLISHED[0][0], PUBLISHED[0][1], PUBLISHED[0][2], "published")] + \
           [(o[0], o[1], o[2], "ours") for o in ours] + \
           [(p[0], p[1], p[2], "published") for p in PUBLISHED[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for k, (ax, st) in enumerate(zip(axes, ("ST1", "ST2"))):
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ci = ours[0][3 + k]
        for y, row in zip(ypos, rows):
            val = row[1 + k]
            rbar(ax, y, 0, val, 0.56, SLOTS[0] if row[3] == "ours" else SLOTS[1], horizontal=True)
            bold = row[0].startswith("Ours")
            ax.text((max(val, ci[1]) if bold else val) + 0.012, y, f"{val:.3f}", va="center", ha="left", fontsize=7,
                    color=INK if bold else INK2, fontweight="semibold" if bold else "normal")
        y0 = ypos[1]
        ax.plot(ci, [y0, y0], color=INK, linewidth=0.9, solid_capstyle="butt")
        for c in ci:
            ax.plot([c, c], [y0 - 0.16, y0 + 0.16], color=INK, linewidth=0.9)
        ax.set_title(f"{st} ({'categories' if st == 'ST1' else 'exact hazard and product'})", loc="left")
        ax.set_xlabel("official score on the test set (hazard-weighted macro-F1)")
        style(ax, "x")
    axes[0].set_yticks(ypos, [row[0] for row in rows])
    for lbl in axes[0].get_yticklabels():
        if lbl.get_text().startswith("Ours"):
            lbl.set_fontweight("semibold")
            lbl.set_color(INK)
    handles = [Rectangle((0, 0), 1, 1, color=SLOTS[0]), Rectangle((0, 0), 1, 1, color=SLOTS[1])]
    fig.legend(handles, ["our systems (single test evaluation)", pub_label],
               loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.04), handlelength=1.0, fontsize=7.5)
    fig.text(0.99, -0.02, "Whiskers: 95% bootstrap CI of the final system (1,000 resamples).", ha="right",
             fontsize=6.5, color=MUTED)
    save(fig, "fig_test_results", ["system", "ST1", "ST2", "source"], rows)


def fig_frequency_groups(ea, d2_name="D2-final (ensemble)"):
    """d2_name: legend entry of the ensemble; its dev numbers are out-of-fold, without Stage C (report/ passes that)."""
    order = [("D2-final", d2_name), ("E0aug", "E0 + Stage B data"), ("E0", "E0 TF-IDF + SVM"),
             ("A1", "A1 DeBERTa, logit-adj."), ("A2", "A2 DeBERTa, focal")]
    groups = ("tail", "medium", "head")
    mfg = ea["members_frequency_groups"]
    counts = {(r["label"], r["group"]): r["classes"] for r in mfg["D2-final"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    rows = []
    width, gap = 0.15, 0.01
    for ax, lab in zip(axes, ("hazard", "product")):
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0, 1.0)
        for s, (key, name) in enumerate(order):
            vals = {r["group"]: r["macro_f1"] for r in mfg[key] if r["label"] == lab}
            for g, grp in enumerate(groups):
                x = g + (s - 2) * width
                rbar(ax, x, 0, vals[grp], width - gap, SLOTS[s], horizontal=False)
                if key == "D2-final":
                    ax.text(x, vals[grp] + 0.015, f"{vals[grp]:.2f}", ha="center", va="bottom", fontsize=6.5,
                            color=INK, fontweight="semibold")
                rows.append((lab, grp, counts[(lab, grp)], name, round(vals[grp], 4)))
        ax.set_xticks(range(3), [f"{grp}\n{'1-9' if grp == 'tail' else '10-49' if grp == 'medium' else '50+'} "
                                 f"reports\n{counts[(lab, grp)]} classes" for grp in groups])
        ax.set_title(f"{lab.capitalize()} ({'128' if lab == 'hazard' else '1,068'} classes)", loc="left")
        style(ax, "y")
    axes[0].set_ylabel("macro-F1 (dev, out-of-fold)")
    handles = [Rectangle((0, 0), 1, 1, color=SLOTS[s]) for s in range(len(order))]
    fig.legend(handles, [n for _, n in order], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07),
               handlelength=1.0, fontsize=7)
    save(fig, "fig_frequency_groups", ["label", "group", "classes", "system", "macro_f1"], rows)


def fig_stage_c(ea):
    sc = ea["stage_c_fold4"]
    labs = ("hazard", "product")
    fig, ax = plt.subplots(figsize=(5.2, 1.9))
    lim = max(sc[lab]["wrong_to_right"] for lab in labs) * 1.35
    ax.set_xlim(-lim * 0.45, lim)
    ax.set_ylim(-0.6, 1.6)
    rows = []
    for y, lab in zip((1, 0), labs):
        t = sc[lab]
        rbar(ax, y, 0, t["wrong_to_right"], 0.5, FIXED, horizontal=True)
        rbar(ax, y, 0, -t["right_to_wrong"], 0.5, BROKEN, horizontal=True)
        ax.text(t["wrong_to_right"] + 2, y, f"{t['wrong_to_right']} fixed", va="center", fontsize=7, color=INK)
        ax.text(-t["right_to_wrong"] - 2, y, f"{t['right_to_wrong']} broken", va="center", ha="right", fontsize=7,
                color=INK)
        rows.append((lab, t["changed"], t["wrong_to_right"], t["right_to_wrong"], t["wrong_to_wrong"],
                     round(t["accuracy_fold4_before"], 4), round(t["accuracy_fold4_after"], 4)))
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set_yticks((1, 0), [f"{lab}\naccuracy {sc[lab]['accuracy_fold4_before']:.3f} → "
                           f"{sc[lab]['accuracy_fold4_after']:.3f}" for lab in labs])
    ax.set_xlabel("fold-4 dev reports whose label the LLM re-ranker changed")
    s = ea["scores"]
    ax.set_title(f"Stage C on dev fold 4: ST2 {s['fold4_without_stage_c']['ST2']:.3f} → "
                 f"{s['fold4_with_stage_c']['ST2']:.3f}", loc="left")
    style(ax, "x")
    handles = [Rectangle((0, 0), 1, 1, color=FIXED), Rectangle((0, 0), 1, 1, color=BROKEN)]
    ax.legend(handles, ["wrong → right (fixed)", "right → wrong (broken)"], loc="upper right", fontsize=7,
              handlelength=1.0)
    save(fig, "fig_stage_c", ["label", "changed", "wrong_to_right", "right_to_wrong", "wrong_to_wrong",
                              "accuracy_before", "accuracy_after"], rows)


def fig_hazard_confusion(ea):
    m = ea["hazard_category_confusion_matrix"]
    classes, cols = m["classes"], m["columns"]
    counts = np.array(m["counts"], dtype=float)
    full = np.zeros((len(classes), len(classes)))  # predicted columns aligned to the true classes
    for j, c in enumerate(cols):
        full[:, classes.index(c)] = counts[:, j]
    share = full / full.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if share[i, j] >= 0.05:
                ax.text(j, i, f"{share[i, j] * 100:.0f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if share[i, j] > 0.55 else INK)
    names = [c.replace(" and ", " & ").replace("food additives & flavourings", "additives & flavourings")
             for c in classes]
    ax.set_xticks(range(len(classes)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), [f"{n} ({int(full[i].sum())})" for i, n in enumerate(names)])
    ax.set_xlabel("predicted hazard category")
    ax.set_ylabel("true hazard category (dev reports)")
    ax.set_title("Hazard-category confusion, % of each true category (dev OOF)", loc="left")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6.5)
    cb.set_label("share of the true category", fontsize=7, color=INK2)
    rows = [(t, p, int(full[i, j]), round(share[i, j], 4)) for i, t in enumerate(classes)
            for j, p in enumerate(classes) if full[i, j] > 0]
    save(fig, "fig_hazard_confusion", ["true", "predicted", "reports", "share_of_true"], rows)


def main():
    with open(os.path.join(ROOT, "results", "test_scores.json"), encoding="utf-8") as f:
        scores = json.load(f)
    with open(os.path.join(ROOT, "results", "error_analysis", "D2-final.json"), encoding="utf-8") as f:
        ea = json.load(f)
    fig_test_results(scores)
    fig_frequency_groups(ea)
    fig_stage_c(ea)
    fig_hazard_confusion(ea)


if __name__ == "__main__":
    main()
