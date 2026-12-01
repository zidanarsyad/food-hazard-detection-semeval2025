"""Unit tests for fhd.conformal (run: python -I -m pytest tests -q)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhd import conformal as cf  # noqa: E402


def _calibrated(n, n_classes, seed=0, conc=0.3):
    """Dirichlet probabilities with labels drawn from them (a perfectly calibrated classifier)."""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(n_classes, conc), size=n).astype(np.float32)
    y = np.array([rng.choice(n_classes, p=row / row.sum()) for row in p])
    return p, y


def test_quantile_formula():
    s = np.arange(1, 100) / 100.0  # 99 scores 0.01 .. 0.99
    # level = ceil(100 * 0.9) / 99 = 90 / 99 -> 'higher' empirical quantile = 90th smallest score
    assert cf.conformal_quantile(s, 0.10) == pytest.approx(0.90)
    assert cf.conformal_quantile(s[:5], 0.05) == float("inf")  # n too small for 95% coverage
    with pytest.raises(ValueError):
        cf.conformal_quantile([], 0.1)


def test_nonconformity_rejects_unseen():
    p = np.full((2, 3), 1 / 3, dtype=np.float32)
    assert np.allclose(cf.nonconformity(p, [0, 2]), 2 / 3)
    with pytest.raises(ValueError):
        cf.nonconformity(p, [0, -1])


def test_sets_sorted_capped_and_never_empty():
    p = np.array([[0.6, 0.3, 0.1, 0.0], [0.25, 0.25, 0.3, 0.2]], dtype=np.float32)
    sets, sizes = cf.candidate_sets(p, qhat=-1.0, max_size=3)  # nothing passes -> top-1 only
    assert [s.tolist() for s in sets] == [[0], [2]] and sizes.tolist() == [0, 0]
    sets, sizes = cf.candidate_sets(p, qhat=float("inf"), max_size=3)
    assert [len(s) for s in sets] == [3, 3] and sizes.tolist() == [4, 4]
    assert sets[0].tolist() == [0, 1, 2]
    sets, _ = cf.candidate_sets(p, qhat=0.72)  # p >= 0.28 kept
    assert sets[0].tolist() == [0, 1] and sets[1].tolist() == [2]


def test_marginal_coverage_holds_uncapped():
    p, y = _calibrated(4000, 20, seed=1)
    cal, new = slice(0, 2000), slice(2000, None)
    for alpha in cf.ALPHAS:
        q = cf.conformal_quantile(cf.nonconformity(p[cal], y[cal]), alpha)
        sets, _ = cf.candidate_sets(p[new], q)
        cov = np.mean([yi in s for s, yi in zip(sets, y[new])])
        assert cov >= 1 - alpha - 0.025, (alpha, cov)


def test_crossfold_threshold_ignores_own_fold():
    p, y = _calibrated(500, 10, seed=2)
    folds = np.arange(500) % 5
    _, _, q1 = cf.crossfold_sets(p, y, folds, 0.1, max_size=5)
    p2 = p.copy()
    p2[folds == 3] = np.roll(p2[folds == 3], 1, axis=1)  # change only fold 3
    _, _, q2 = cf.crossfold_sets(p2, y, folds, 0.1, max_size=5)
    assert q1[3] == q2[3]
    assert any(q1[k] != q2[k] for k in (0, 1, 2, 4))


def test_zero_rows_left_out_of_calibration():
    p, y = _calibrated(300, 6, seed=3)
    folds = np.arange(300) % 5
    p_missing = p.copy()
    p_missing[folds == 4] = 0.0  # fold 4 not predicted yet
    sets, _, q = cf.crossfold_sets(p_missing, y, folds, 0.1, max_size=3)
    q_ref = cf.conformal_quantile(cf.nonconformity(p[folds < 3], y[folds < 3]), 0.1)
    assert q[3] == q_ref
    assert all(len(sets[i]) >= 1 for i in range(300))


def test_test_sets_and_coverage_table():
    p, y = _calibrated(600, 8, seed=4)
    folds = np.arange(600) % 5
    sets, sizes, qhat = cf.crossfold_sets(p, y, folds, 0.1, max_size=4)
    tab = cf.coverage_table(sets, y, folds, sizes, p, qhat)
    assert list(tab["fold"]) == [0, 1, 2, 3, 4, "all"]
    assert {"coverage", "size", "coverage_uncapped", "size_uncapped", "qhat"} <= set(tab.columns)
    assert (tab["size"] <= 4).all() and (tab["size"] >= 1).all()
    assert (tab["coverage"] <= tab["coverage_uncapped"] + 1e-12).all()
    t_sets, _, q = cf.test_sets(p, y, p[:10], 0.1, max_size=4)
    assert len(t_sets) == 10 and q == cf.conformal_quantile(cf.nonconformity(p, y), 0.1)
