"""Split-conformal candidate sets for the Stage C re-ranker (proposal Section 3.5 and Table 4.2, HANDOVER Stage C).

Non-conformity of a calibration report i: s_i = 1 - p(y_i | x_i), computed on Stage A out-of-fold (OOF)
probabilities (HANDOVER section 5: float16, shape (5647, n_classes), dev order, class order of data/labels.json).
With the ceil((n + 1)(1 - alpha)) / n empirical quantile q of the calibration scores, the set of a report is

    C(x) = {c : 1 - p(c | x) <= q},

cut to the `max_size` most probable classes (5 hazards, 10 products) and never empty (the top-1 class is always
included). Calibration avoids leakage:

- a dev report in fold k gets the threshold calibrated on the OOF scores of the other folds;
- a test report gets the threshold calibrated on all dev reports.

The coverage guarantee holds for the uncapped sets; the caps trade some coverage for short prompts, so
`coverage_table` reports both.
"""
import numpy as np
import pandas as pd

ALPHAS = (0.05, 0.10)
MAX_SET = {"hazard": 5, "product": 10}
_EPS = 1e-9


def _as_probs(probs):
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim != 2:
        raise ValueError(f"expected a 2-D probability array, got shape {probs.shape}")
    return probs


def valid_rows(probs):
    """Rows that contain a prediction (a fold that has not run yet leaves rows of zeros)."""
    return _as_probs(probs).sum(axis=1) > 0.5


def nonconformity(probs, y):
    """s = 1 - p(true class). `y` are class indices (fhd.encode); -1 (unseen label) is not allowed."""
    probs, y = _as_probs(probs), np.asarray(y, dtype=np.int64)
    if len(y) != len(probs):
        raise ValueError("probs and y have different lengths")
    if (y < 0).any() or (y >= probs.shape[1]).any():
        raise ValueError("y must contain class indices in [0, n_classes); dev labels never map to -1")
    return 1.0 - probs[np.arange(len(y)), y].astype(np.float64)


def conformal_quantile(scores, alpha):
    """The ceil((n + 1)(1 - alpha)) / n empirical quantile, i.e. the k-th smallest score with
    k = ceil((n + 1)(1 - alpha)). Returns +inf when k > n (too few scores for the requested coverage), which makes
    every class a candidate."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))  # the epsilon guards against 90.00000000000001 -> 91
    if k > n:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


def candidate_sets(probs, qhat, max_size=None, min_size=1):
    """Conformal sets for each row of `probs`, as int arrays of class indices sorted by decreasing probability.

    Returns (sets, uncapped_sizes). The set keeps the classes with 1 - p <= qhat, at most `max_size` of them
    (the most probable) and at least `min_size` (the top classes, so the top-1 class is always included)."""
    probs = _as_probs(probs)
    n, n_classes = probs.shape
    max_size = n_classes if max_size is None else int(min(max_size, n_classes))
    min_size = int(max(1, min(min_size, max_size)))
    member = (1.0 - probs.astype(np.float64)) <= qhat + _EPS
    sizes = member.sum(axis=1)
    if max_size < n_classes:
        top = np.argpartition(-probs, max_size - 1, axis=1)[:, :max_size]
    else:
        top = np.tile(np.arange(n_classes), (n, 1))
    rows = np.arange(n)[:, None]
    top = top[rows, np.argsort(-probs[rows, top], axis=1, kind="stable")]
    keep = np.clip(sizes, min_size, max_size)
    return [top[i, :keep[i]].copy() for i in range(n)], sizes


def crossfold_sets(probs, y, folds, alpha, max_size, min_size=1):
    """Candidate sets for dev reports: fold k is calibrated on the OOF scores of the other folds.

    Returns (sets, uncapped_sizes, qhat_by_fold). Rows without a prediction (all zeros) are left out of the
    calibration and get the top-`min_size` classes."""
    probs, y, folds = _as_probs(probs), np.asarray(y), np.asarray(folds)
    ok = valid_rows(probs)
    sets, sizes = [None] * len(probs), np.zeros(len(probs), dtype=np.int64)
    qhat = {}
    for k in np.unique(folds):
        cal = (folds != k) & ok
        qhat[int(k)] = conformal_quantile(nonconformity(probs[cal], y[cal]), alpha)
        rows = np.flatnonzero(folds == k)
        s, z = candidate_sets(probs[rows], qhat[int(k)], max_size, min_size)
        for r, si, zi in zip(rows, s, z):
            sets[r], sizes[r] = si, zi
    return sets, sizes, qhat


def test_sets(probs_dev, y_dev, probs_test, alpha, max_size, min_size=1):
    """Candidate sets for test reports, calibrated on all dev OOF scores. Returns (sets, uncapped_sizes, qhat)."""
    probs_dev = _as_probs(probs_dev)
    ok = valid_rows(probs_dev)
    q = conformal_quantile(nonconformity(probs_dev[ok], np.asarray(y_dev)[ok]), alpha)
    s, z = candidate_sets(probs_test, q, max_size, min_size)
    return s, z, q


def coverage_table(sets, y, folds, uncapped_sizes=None, probs=None, qhat_by_fold=None):
    """Empirical coverage and mean set size per fold (plus an 'all' row).

    coverage: true class inside the (capped) candidate set; coverage_uncapped: p(true) >= 1 - qhat (needs `probs`
    and `qhat_by_fold`); size: mean capped set size; size_uncapped: mean uncapped size."""
    y, folds = np.asarray(y), np.asarray(folds)
    hit = np.array([yi in set(s.tolist()) for s, yi in zip(sets, y)])
    size = np.array([len(s) for s in sets])
    hit_unc = None
    if probs is not None and qhat_by_fold is not None:
        p_true = _as_probs(probs)[np.arange(len(y)), y].astype(np.float64)
        q = np.array([qhat_by_fold[int(f)] for f in folds])
        hit_unc = (1.0 - p_true) <= q + _EPS
    rows = []
    for k in list(np.unique(folds)) + ["all"]:
        m = np.ones(len(y), bool) if k == "all" else folds == k
        row = {"fold": k if k == "all" else int(k), "n": int(m.sum()), "coverage": float(hit[m].mean()),
               "size": float(size[m].mean())}
        if hit_unc is not None:
            row["coverage_uncapped"] = float(hit_unc[m].mean())
        if uncapped_sizes is not None:
            row["size_uncapped"] = float(np.asarray(uncapped_sizes)[m].mean())
        if qhat_by_fold is not None and k != "all":
            row["qhat"] = float(qhat_by_fold[int(k)])
        rows.append(row)
    return pd.DataFrame(rows)


def build_dev_candidates(oof, y, folds, alpha, label):
    """Convenience wrapper for one label ('hazard' or 'product'): sets, coverage table and thresholds."""
    sets, sizes, qhat = crossfold_sets(oof, y, folds, alpha, MAX_SET[label])
    table = coverage_table(sets, y, folds, sizes, oof, qhat)
    return sets, table, qhat
