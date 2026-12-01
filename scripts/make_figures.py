"""Figures for the proposal (static, print). Palette: validated categorical slots
blue #2a78d6, orange #eb6834, aqua #1baf7a; neutrals for text/grid.
Usage: python -I scripts/make_figures.py data/raw proposal/figures
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
TINT = {BLUE: "#e6effa", ORANGE: "#fdebe3", AQUA: "#e1f5ee", MUTED: "#f1f0ec"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "savefig.dpi": 300})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ---------- Figure: leaderboard (two panels, one axis each) ----------
st1 = [("TF-IDF + LR (baseline)", .498, "b"), ("BERT-base (baseline)", .667, "b"),
       ("Fossils", .7815, "t"), ("MINDS", .7857, "t"), ("CSECU-Learners", .7863, "t"),
       ("BitsAndBites", .7873, "t"), ("HU", .7882, "t"), ("PATeam", .8017, "t"),
       ("SRCB", .8039, "t"), ("MyMy", .8112, "t"), ("Anastasia", .8223, "t")]
st2 = [("BERT-base (baseline)", .165, "b"), ("TF-IDF + LR (baseline)", .183, "b"),
       ("BitsAndBites", .4456, "t"), ("CSECU-Learners", .4797, "t"), ("Fossils", .4848, "t"),
       ("MINDS", .4862, "t"), ("HU", .5099, "t"), ("PATeam", .5266, "t"),
       ("MyMy", .5278, "t"), ("SRCB", .5473, "t")]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3))
for ax, data, title, best, xmax in [(axes[0], st1, "ST1 (categories)", .8223, 1.0),
                                    (axes[1], st2, "ST2 (vectors)", .5473, 0.7)]:
    names = [d[0] for d in data]
    vals = [d[1] for d in data]
    cols = [MUTED if d[2] == "b" else BLUE for d in data]
    y = np.arange(len(data))
    ax.barh(y, vals, color=cols, height=0.62, edgecolor="white", linewidth=0.8)
    for yi, v in zip(y, vals):
        if v > 0.3:
            ax.text(v - 0.012, yi, f"{v:.3f}", va="center", ha="right", fontsize=7, color="white",
                    weight="bold")
        else:
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=7, color=INK2)
    ax.axvline(best, color=ORANGE, lw=1.2, ls="--")
    ax.text(best - 0.01, len(data) - 0.45, "target: beat best", color=INK2, fontsize=7,
            ha="right", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(data) + 0.2)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Official score on the test set (997 reports)", fontsize=8)
    clean(ax)
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{OUT}/fig_leaderboard.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure: long tail (four small multiples) ----------
tr = pd.concat([pd.read_csv(f"{D}/incidents_train.csv", index_col=0),
                pd.read_csv(f"{D}/incidents_valid.csv", index_col=0)])
fig, axes = plt.subplots(1, 4, figsize=(6.6, 2.35), sharey=True)
for ax, lab in zip(axes, ["hazard-category", "product-category", "hazard", "product"]):
    c = tr[lab].value_counts().values
    x = np.arange(1, len(c) + 1)
    if len(c) <= 30:
        ax.bar(x, c, color=BLUE, width=0.8, edgecolor="white", linewidth=0.5)
    else:
        ax.fill_between(x, c, step="mid", color=BLUE, alpha=0.9, lw=0)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 3000)
    ax.set_title(f"{lab}\n({len(c):,} classes)", fontsize=8.5, loc="left")
    ax.set_xlabel("class rank", fontsize=8)
    sing = int((c == 1).sum())
    le5 = int((c <= 5).sum())
    ax.text(0.97, 0.95, f"largest: {c[0]:,}\n≤5 samples: {le5:,}\nsingletons: {sing:,}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("samples per class (log)", fontsize=8)
fig.tight_layout(w_pad=0.6)
fig.savefig(f"{OUT}/fig_longtail.png", bbox_inches="tight")
plt.close(fig)


# ---------- diagram helpers ----------
def canvas(w_in, h_in):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(-0.012, 1.012); ax.set_ylim(-0.015, 1.015); ax.axis("off")
    ax._h_pt = h_in * 72 * 0.992 / 1.03
    return fig, ax


def box(ax, x, y, w, h, text, fc, ec, fs=7.2, bold_first=True, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.9))
    lines = text.split("\n")
    if bold_first:
        t_h = (fs + 0.6) * 1.25 / ax._h_pt
        gap = 2.5 / ax._h_pt
        b_h = (len(lines) - 1) * fs * 1.32 / ax._h_pt
        top = y + h / 2 + (t_h + gap + b_h) / 2
        ax.text(x + w / 2, top, lines[0], ha="center", va="top", fontsize=fs + 0.6,
                weight="bold", color=tc)
        if len(lines) > 1:
            ax.text(x + w / 2, top - t_h - gap, "\n".join(lines[1:]), ha="center", va="top",
                    fontsize=fs, color=tc, linespacing=1.32)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=INK2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=1.0, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---------- Figure: label hierarchy ----------
fig, ax = canvas(6.4, 2.5)
box(ax, 0.005, 0.58, 0.465, 0.41,
    "ST1: hazard-category (10 classes)\nallergens · biological · foreign bodies · fraud\n"
    "chemical · other hazard · packaging defect\norganoleptic aspects · food additives "
    "and flavourings · migration", TINT[BLUE], BLUE, fs=6.6)
box(ax, 0.53, 0.58, 0.465, 0.41,
    "ST1: product-category (22 classes)\nmeat, egg and dairy products · cereals and bakery products\n"
    "fruits and vegetables · prepared dishes and snacks\nseafood · … · honey and royal jelly",
    TINT[BLUE], BLUE, fs=6.6)
box(ax, 0.005, 0.005, 0.465, 0.42,
    "ST2: hazard (128 classes)\nbiological → listeria monocytogenes, salmonella, …\n"
    "allergens → milk and products thereof, peanuts and …\n"
    "foreign bodies → plastic fragment, glass fragment, …\n"
    "42 classes have ≤5 samples in train+valid", TINT[ORANGE], ORANGE, fs=6.6)
box(ax, 0.53, 0.005, 0.465, 0.42,
    "ST2: product (1,142 classes in total)\nmeat, egg and dairy → ice cream, chicken based products\n"
    "cereals and bakery → cakes, cookies, gluten free bread\n"
    "460 singletons in train+valid; 74 test classes never\nseen in train+valid (7.6% of test reports)",
    TINT[ORANGE], ORANGE, fs=6.6)
arrow(ax, 0.24, 0.425, 0.24, 0.58)
arrow(ax, 0.76, 0.425, 0.76, 0.58)
ax.text(0.255, 0.51, "is-a (many-to-one)", fontsize=6.5, color=INK2, va="center")
ax.text(0.775, 0.51, "is-a (many-to-one)", fontsize=6.5, color=INK2, va="center")
fig.savefig(f"{OUT}/fig_hierarchy.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure: architecture ----------
fig, ax = canvas(6.6, 4.3)
box(ax, 0.003, 0.80, 0.235, 0.19, "Input report\ntitle + full text\n(+ country, date)", TINT[MUTED], MUTED)
box(ax, 0.285, 0.80, 0.33, 0.19, "Pre-processing\nHTML / boilerplate cleaning\nreason-focused sentence selection\n"
    "→ ≤512-token title + context input", TINT[MUTED], MUTED)
box(ax, 0.66, 0.80, 0.337, 0.19, "Stage B · LLM tail augmentation\nQwen2.5-7B-Instruct paraphrases\n"
    "for classes with <10 samples\n+ label-consistency filter", TINT[ORANGE], ORANGE)
box(ax, 0.003, 0.47, 0.467, 0.24, "Stage A · Hierarchical multi-task encoders\n"
    "DeBERTa-v3-large · RoBERTa-large · ModernBERT-large\n"
    "shared encoder + 4 heads (hazard-category, product-\ncategory, hazard, product); "
    "logit-adjusted / focal loss\n5-fold CV → out-of-fold (OOF) probabilities", TINT[BLUE], BLUE)
box(ax, 0.53, 0.47, 0.467, 0.24, "Stage C · Conformal LLM re-ranking (ST2)\n"
    "split-conformal candidate sets for hazard / product\n+ k nearest training reports as demonstrations\n"
    "QLoRA-tuned Qwen2.5-7B selects or generates the label\n(invoked only for low-confidence reports)",
    TINT[ORANGE], ORANGE)
box(ax, 0.003, 0.155, 0.994, 0.215, "Stage D · Ensemble and hierarchy-consistent, metric-aware decoding\n"
    "weighted soft voting over encoder backbones × folds + a TF-IDF linear model (weights tuned on OOF)\n"
    "post-hoc logit adjustment (τ tuned on OOF) · coarse–fine marginalisation: category probability mixes\n"
    "the category head with the summed fine-label probabilities · open-vocabulary product kept only when\n"
    "the encoder ensemble is unsure · consistency check between ST1 and ST2 outputs", TINT[AQUA], AQUA)
box(ax, 0.003, 0.005, 0.467, 0.085, "ST1 output: hazard-category, product-category", "#ffffff", INK2,
    fs=7.4, bold_first=False)
box(ax, 0.53, 0.005, 0.467, 0.085, "ST2 output: hazard, product → submission.zip", "#ffffff", INK2,
    fs=7.4, bold_first=False)
arrow(ax, 0.238, 0.895, 0.285, 0.895)
arrow(ax, 0.40, 0.80, 0.30, 0.71)
arrow(ax, 0.80, 0.80, 0.42, 0.71, color=ORANGE, ls="--")
ax.text(0.81, 0.745, "synthetic tail samples\n(training folds only)", fontsize=6.4, color=INK2,
        ha="left", va="center")
arrow(ax, 0.47, 0.59, 0.53, 0.59)
ax.text(0.50, 0.60, "OOF\nprobs", fontsize=6.0, color=INK2, ha="center", va="bottom")
arrow(ax, 0.236, 0.47, 0.236, 0.37)
arrow(ax, 0.763, 0.47, 0.763, 0.37)
arrow(ax, 0.236, 0.155, 0.236, 0.09)
arrow(ax, 0.763, 0.155, 0.763, 0.09)
fig.savefig(f"{OUT}/fig_architecture.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure: evaluation protocol ----------
fig, ax = canvas(6.6, 2.6)
box(ax, 0.003, 0.56, 0.217, 0.40, "Development data\ntrain 5,082 + valid 565\n= 5,647 reports", TINT[MUTED], MUTED)
box(ax, 0.26, 0.56, 0.23, 0.40, "Stratified 5-fold CV\nstratified by hazard;\naugmented copies stay\nin their source's fold",
    TINT[BLUE], BLUE)
box(ax, 0.53, 0.56, 0.22, 0.40, "OOF predictions\nmodel selection, ablations,\nensemble weights, τ, α,\nconfidence threshold",
    TINT[BLUE], BLUE)
box(ax, 0.79, 0.56, 0.207, 0.40, "Frozen system\nfold models averaged;\nconfiguration fixed\nbefore test access",
    TINT[AQUA], AQUA)
box(ax, 0.003, 0.01, 0.217, 0.40, "Test data (sealed)\n997 reports; labels\nused only for the\nfinal scoring", TINT[ORANGE], ORANGE)
box(ax, 0.26, 0.01, 0.49, 0.40, "Single final evaluation\nofficial ST1 / ST2 score · per-label macro-F1\n"
    "95% bootstrap CI (1,000 resamples)\npaired approximate-randomisation test", TINT[AQUA], AQUA)
box(ax, 0.79, 0.01, 0.207, 0.40, "Comparison\nofficial baselines and\nbest leaderboard scores\n(0.8223 / 0.5473)",
    TINT[MUTED], MUTED)
arrow(ax, 0.22, 0.76, 0.26, 0.76)
arrow(ax, 0.49, 0.76, 0.53, 0.76)
arrow(ax, 0.75, 0.76, 0.79, 0.76)
arrow(ax, 0.22, 0.23, 0.26, 0.23)
arrow(ax, 0.75, 0.23, 0.79, 0.23)
arrow(ax, 0.893, 0.56, 0.62, 0.41)
fig.savefig(f"{OUT}/fig_protocol.png", bbox_inches="tight")
plt.close(fig)
print("ok", sorted(os.listdir(OUT)))
