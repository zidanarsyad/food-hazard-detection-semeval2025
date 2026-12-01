"""Unit tests for Stage D (fhd/ensemble.py) on synthetic data; no dataset files are needed.

  python -I -m pytest -p no:cacheprovider tests/test_ensemble.py -q
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fhd import ensemble as E  # noqa: E402

HAZ_CAT = {"h0": "A", "h1": "A", "h2": "B", "h3": "B", "h4": "C"}
PROD_CAT = {"p0": "X", "p1": "X", "p2": "Y", "p3": "Y", "p4": "Z", "p5": "Z", "p6": "W", "p7": "W"}


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    hazards = rng.choice(["h0", "h1", "h2", "h3", "h4", "other"], size=n, p=[.4, .25, .15, .1, .05, .05])
    products = rng.choice(list(PROD_CAT), size=n, p=[.3, .2, .15, .1, .1, .07, .05, .03])
    hcat = [HAZ_CAT.get(h) or rng.choice(["A", "C"]) for h in hazards]
    dev = pd.DataFrame({"split": "train", "idx": np.arange(n), "fold": np.arange(n) % 5,
                        "hazard": hazards, "hazard-category": hcat,
                        "product": products, "product-category": [PROD_CAT[p] for p in products]})
    vocab = {lab: sorted(dev[lab].unique().tolist()) for lab in E.LABELS}
    return dev, vocab


def member(dev, vocab, strength, seed, n_test=50):
    rng = np.random.default_rng(seed)
    run = {}
    for lab in E.LABELS:
        k = len(vocab[lab])
        onehot = np.eye(k)[[vocab[lab].index(v) for v in dev[lab]]]
        oof = strength * onehot + rng.dirichlet(np.ones(k), size=len(dev))
        test = rng.dirichlet(np.ones(k), size=n_test)
        run[lab] = {"oof": (oof / oof.sum(1, keepdims=True)).astype(np.float32), "test": test.astype(np.float32)}
    return run


def test_hierarchy_matrix_rows_and_other_split():
    dev, vocab = synthetic()
    m = E.hierarchy_matrix(dev, vocab, "hazard-category")
    assert np.allclose(m.sum(axis=1), 1.0)
    other = m[vocab["hazard"].index("other")]
    assert other[vocab["hazard-category"].index("A")] > 0 and other[vocab["hazard-category"].index("C")] > 0
    h0 = m[vocab["hazard"].index("h0")]
    assert h0[vocab["hazard-category"].index("A")] == 1.0
    mp = E.hierarchy_matrix(dev, vocab, "product-category")
    assert set(np.unique(mp)) <= {0.0, 1.0}


def test_logit_adjustment_favours_rare_class():
    probs = np.array([[0.55, 0.45]])
    priors = np.array([0.9, 0.1])
    assert E.decode(probs, priors, 0.0)[0] == 0
    assert E.decode(probs, priors, 1.0)[0] == 1


def test_tune_prefers_the_informative_member_and_never_gets_worse():
    dev, vocab = synthetic()
    members = {"good": member(dev, vocab, 1.5, 1), "noise": member(dev, vocab, 0.0, 2)}
    cfg = E.tune(members, dev, vocab, log=lambda *a: None)
    for lab, w in cfg["weights"].items():
        assert w["good"] >= w["noise"], (lab, w)
    steps = [t for t in cfg["trace"] if "ST1" in t]
    for a, b in zip(steps, steps[1:]):
        assert b["ST1"] >= a["ST1"] - 1e-9 and b["ST2"] >= a["ST2"] - 1e-9


def test_mixing_uses_fine_evidence_when_the_coarse_head_is_useless():
    dev, vocab = synthetic()
    run = member(dev, vocab, 2.0, 5)
    noise = member(dev, vocab, 0.0, 6)
    for coarse in E.FINE_OF:  # informative fine heads, random coarse heads
        run[coarse] = noise[coarse]
    cfg = E.tune({"m": run}, dev, vocab, log=lambda *a: None)
    assert cfg["beta"]["hazard-category"] < 1.0 and cfg["beta"]["product-category"] < 1.0
    steps = {t["step"]: t for t in cfg["trace"] if "ST1" in t}
    assert steps["+ coarse-fine mixing"]["ST1"] > steps["+ logit adjustment"]["ST1"]


def test_nested_cv_reports_every_fold():
    dev, vocab = synthetic(n=300)
    members = {"good": member(dev, vocab, 1.0, 3), "noise": member(dev, vocab, 0.0, 4)}
    res = E.nested_cv(members, dev, vocab, log=lambda *a: None)
    assert len(res["per_fold"]) == 5
    assert {"ST1_equal", "ST1_tuned", "ST2_equal", "ST2_tuned"} <= set(res["mean"])


def test_choose_subtasks_and_untuned_subtask_keeps_defaults():
    nested = {"mean": {"ST1_equal": 0.60, "ST1_tuned": 0.62, "ST2_equal": 0.30, "ST2_tuned": 0.29}}
    assert E.choose_subtasks(nested) == ("ST1",)
    dev, vocab = synthetic()
    members = {"good": member(dev, vocab, 1.5, 7), "noise": member(dev, vocab, 0.0, 8)}
    cfg = E.tune(members, dev, vocab, log=lambda *a: None, subtasks=("ST1",))
    for lab in ("hazard", "product"):
        assert cfg["weights"][lab] == {"good": 1.0, "noise": 1.0} and cfg["tau"][lab] == 0.0
    assert cfg["tuned_subtasks"] == ["ST1"]


def test_llm_replaces_only_unsure_rows():
    dev, vocab = synthetic(n=20)
    ctx = E.Context(dev, vocab)
    pred = {lab: np.array([vocab[lab][0]] * 3, dtype=object) for lab in E.LABELS}
    P = {"hazard": np.array([[0.9, .02, .02, .02, .02, .02], [0.3, .3, .1, .1, .1, .1], [0.3, .3, .1, .1, .1, .1]]),
         "product": np.full((3, len(vocab["product"])), 1.0 / len(vocab["product"]))}
    llm = E.align_llm(pd.DataFrame({"split": "test", "idx": [0, 1, 2], "hazard_llm": ["h2", "h2", "not-a-hazard"],
                                    "product_llm": ["p5", "p5", "brand new product"], "in_candidates": True}),
                      [("test", 0), ("test", 1), ("test", 2)])
    cfg = {"delta": {"hazard": 0.5, "product": 0.5}, "require_in_candidates": True, "allow_new_products": False}
    out = E.apply_llm(pred, P, llm, cfg, ctx)
    assert list(out["hazard"]) == [vocab["hazard"][0], "h2", vocab["hazard"][0]]
    assert list(out["product"]) == ["p5", "p5", vocab["product"][0]]
    cfg["allow_new_products"] = True
    assert E.apply_llm(pred, P, llm, cfg, ctx)["product"][2] == "brand new product"


def test_write_submission_matches_codalab_format(tmp_path):
    pred = {lab: np.array([f"{lab}-{i}" for i in range(4)], dtype=object) for lab in E.LABELS}
    csv_path, zip_path = E.write_submission(pred, np.arange(4), str(tmp_path))
    df = pd.read_csv(csv_path, index_col=0)
    assert list(df.columns) == E.LABELS and list(df.index) == [0, 1, 2, 3]
    with zipfile.ZipFile(zip_path) as z:
        assert z.namelist() == ["submission.csv"]


def test_freeze_refuses_overwrite_and_detects_changed_runs(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    np.save(run_dir / "test_hazard.npy", np.ones((2, 3), dtype=np.float16))
    out = tmp_path / "final_config.json"
    frozen = E.freeze_config({"weights": {}}, {"r": str(run_dir)}, str(out), str(tmp_path))
    with pytest.raises(FileExistsError):
        E.freeze_config({"weights": {}}, {"r": str(run_dir)}, str(out), str(tmp_path))
    E.check_digests(frozen["frozen"], {"r": str(run_dir)})
    np.save(run_dir / "test_hazard.npy", np.zeros((2, 3), dtype=np.float16))
    with pytest.raises(ValueError):
        E.check_digests(frozen["frozen"], {"r": str(run_dir)})


def test_load_run_rejects_unfinished_folds(tmp_path):
    dev, vocab = synthetic(n=10)
    oof = np.full((10, len(vocab["hazard"])), 0.1, dtype=np.float16)
    oof[3] = 0  # a fold that was never run
    np.save(tmp_path / "oof_hazard.npy", oof)
    with pytest.raises(ValueError):
        E.load_run(str(tmp_path), vocab, n_dev=10)
