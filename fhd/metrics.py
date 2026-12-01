"""Official SemEval-2025 Task 9 score plus uncertainty tools.

official_score() is a verbatim port of the organisers' scoring function
(https://food-hazard-detection-semeval-2025.github.io/): macro-F1 on the hazard,
plus macro-F1 on the product restricted to reports whose hazard is correct.
"""
import numpy as np
from sklearn.metrics import f1_score


def official_score(hazards_true, products_true, hazards_pred, products_pred):
    """Returns (score, f1_hazard, f1_product_given_hazard)."""
    hazards_true, products_true = np.asarray(hazards_true, dtype=object), np.asarray(products_true, dtype=object)
    hazards_pred, products_pred = np.asarray(hazards_pred, dtype=object), np.asarray(products_pred, dtype=object)
    f1_h = f1_score(hazards_true, hazards_pred, average="macro")
    ok = hazards_pred == hazards_true
    f1_p = f1_score(products_true[ok], products_pred[ok], average="macro") if ok.any() else 0.0
    return (f1_h + f1_p) / 2.0, f1_h, f1_p


def score_subtasks(true_df, pred_df):
    """Both subtasks from DataFrames with the four label columns (same row order)."""
    st1 = official_score(true_df["hazard-category"], true_df["product-category"],
                         pred_df["hazard-category"], pred_df["product-category"])
    st2 = official_score(true_df["hazard"], true_df["product"], pred_df["hazard"], pred_df["product"])
    return {"ST1": st1[0], "ST1_hazard_f1": st1[1], "ST1_product_f1": st1[2],
            "ST2": st2[0], "ST2_hazard_f1": st2[1], "ST2_product_f1": st2[2]}


def bootstrap_ci(h_true, p_true, h_pred, p_pred, n_boot=1000, alpha=0.05, seed=2026):
    """Percentile bootstrap CI of the official score (resampling reports with replacement)."""
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(a, dtype=object) for a in (h_true, p_true, h_pred, p_pred)]
    n = len(arrs[0])
    scores = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        scores.append(official_score(*(a[ix] for a in arrs))[0])
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return official_score(*arrs)[0], lo, hi


def paired_randomization(h_true, p_true, pred_a, pred_b, n_perm=10000, seed=2026):
    """Paired approximate randomisation test (Dror et al., 2018) for the official score.
    pred_a / pred_b are (hazard_pred, product_pred) tuples. Returns (delta, p_value)."""
    rng = np.random.default_rng(seed)
    h_true, p_true = np.asarray(h_true, dtype=object), np.asarray(p_true, dtype=object)
    ha, pa = (np.asarray(x, dtype=object) for x in pred_a)
    hb, pb = (np.asarray(x, dtype=object) for x in pred_b)
    delta = official_score(h_true, p_true, ha, pa)[0] - official_score(h_true, p_true, hb, pb)[0]
    hits = 0
    for _ in range(n_perm):
        swap = rng.random(len(h_true)) < 0.5
        h1, p1 = np.where(swap, hb, ha), np.where(swap, pb, pa)
        h2, p2 = np.where(swap, ha, hb), np.where(swap, pa, pb)
        d = official_score(h_true, p_true, h1, p1)[0] - official_score(h_true, p_true, h2, p2)[0]
        hits += abs(d) >= abs(delta)
    return delta, (hits + 1) / (n_perm + 1)
