"""Unit tests for fhd.rerank (run: python -I -m pytest tests -q)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fhd import rerank as rr  # noqa: E402


def _toy_dev(n=60, seed=0):
    """Small dev-like table: 4 hazards, 8 products, 5 folds, random OOF probabilities and embeddings."""
    rng = np.random.default_rng(seed)
    hv = ["listeria monocytogenes", "milk and products thereof", "plastic fragment", "salmonella"]
    pv = ["cheese", "chocolate", "ice cream", "plum bread &amp; butter pudding", "salami", "sausage",
          "smoked salmon", "yoghurt"]
    h = rng.integers(0, len(hv), n)
    p = rng.integers(0, len(pv), n)
    words = "recall due to undeclared contamination product lot store consumers notice company".split()
    dev = pd.DataFrame({
        "split": ["train"] * (n - 10) + ["valid"] * 10, "idx": list(range(n - 10)) + list(range(10)),
        "fold": np.arange(n) % 5,
        "title": [f"Company {i} recalls {pv[p[i]]}" for i in range(n)],
        "text": [" ".join(rng.choice(words, 60)) + f". It may contain {hv[h[i]]}." for i in range(n)],
        "hazard": [hv[i] for i in h], "product": [pv[i] for i in p]})
    oof_h = rng.dirichlet(np.ones(len(hv)), n).astype(np.float32)
    oof_p = rng.dirichlet(np.ones(len(pv)), n).astype(np.float32)
    emb = rng.normal(size=(n, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return dev, {"hazard": hv, "product": pv}, oof_h, oof_p, emb


def test_parse_answer_variants():
    assert rr.parse_answer("hazard: salmonella; product: smoked salmon") == ("salmonella", "smoked salmon")
    assert rr.parse_answer("Hazard: Listeria Monocytogenes\nProduct: cheese.") == ("Listeria Monocytogenes", "cheese.")
    assert rr.parse_answer('product: "salami"; hazard: "plastic fragment"') == ("plastic fragment", "salami")
    assert rr.parse_answer("hazard: bacillus spp.; product: rice") == ("bacillus spp.", "rice")
    assert rr.parse_answer("no answer") == (None, None)
    assert rr.parse_answer(None) == (None, None)
    assert rr.parse_answer("hazard: milk and products thereof") == ("milk and products thereof", None)


def test_label_mapper():
    m = rr.LabelMapper(["bacillus spp.", "plum bread &amp; butter pudding", "salmonella"])
    assert m.map("salmonella") == ("salmonella", True)
    assert m.map("Bacillus SPP") == ("bacillus spp.", True)
    assert m.map("plum bread & butter pudding") == ("plum bread &amp; butter pudding", True)
    assert m.map("frozen dumplings", allow_new=True) == ("frozen dumplings", False)
    assert m.map("frozen dumplings") == (None, False)
    assert m.map("salmonela", candidates=["salmonella", "bacillus spp."]) == ("salmonella", True)
    assert m.map("  ") == (None, False)


def test_vocabulary_is_safe_for_the_answer_format():
    vocab = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))
    for lab in ("hazard", "product"):
        for c in vocab[lab]:
            assert ";" not in rr._ENTITY.sub("", c) and "\n" not in c and " | " not in c, c
            assert rr.parse_answer(rr.format_answer(c, c)) == (c, c)
    assert rr.parse_answer("hazard: eggs and products thereof; product: plum bread &amp; butter pudding") == \
        ("eggs and products thereof", "plum bread &amp; butter pudding")
    hm, pm = rr.LabelMapper(vocab["hazard"]), rr.LabelMapper(vocab["product"])
    assert all(hm.map(c) == (c, True) for c in vocab["hazard"])
    assert all(pm.map(c) == (c, True) for c in vocab["product"])


def test_retrieval_respects_folds_and_prefers_candidates():
    dev, vocab, oof_h, oof_p, emb = _toy_dev()
    y_h = np.array([vocab["hazard"].index(x) for x in dev["hazard"]])
    y_p = np.array([vocab["product"].index(x) for x in dev["product"]])
    folds = dev["fold"].values
    h_sets = [np.array([y_h[i]]) for i in range(len(dev))]
    p_sets = [np.array([y_p[i]]) for i in range(len(dev))]
    demos = rr.retrieve_demos(emb, emb, folds, y_h, y_p, h_sets, p_sets, q_folds=folds, exclude_folds=(4,), k=3)
    for i, d in enumerate(demos):
        assert len(d) == 3 and i not in d
        assert all(folds[j] != folds[i] and folds[j] != 4 for j in d)
    # the tier rule: a neighbour sharing both candidate labels beats a more similar one sharing none
    q = emb[:1]
    pool = np.stack([emb[0] * 0.99 + 0.01, emb[0] * 0.5 + emb[1] * 0.5])
    pool /= np.linalg.norm(pool, axis=1, keepdims=True)
    got = rr.retrieve_demos(q, pool, np.array([1, 1]), np.array([0, 2]), np.array([0, 3]), [np.array([2])],
                            [np.array([3])], q_folds=np.array([0]), k=1)
    assert got == [[1]]
    test_demos = rr.retrieve_demos(emb[:5], emb, folds, y_h, y_p, h_sets[:5], p_sets[:5], q_folds=None, k=3)
    assert all(len(d) == 3 for d in test_demos)


def test_build_prompt_fits_budget_and_drops_demos_when_needed():
    long_text = " ".join(["The company recalls the product due to undeclared milk."] * 400)
    demos = [{"title": "Demo", "text": long_text, "hazard": "milk and products thereof", "product": "cheese"}] * 3
    msgs, n = rr.build_prompt("Recall of cheese", long_text, ["milk and products thereof", "salmonella"],
                              ["cheese", "yoghurt"], demos, tokenizer=None, max_prompt_tokens=600)
    assert n <= 600
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    user = msgs[1]["content"]
    assert "Candidate hazards, most likely first: milk and products thereof | salmonella" in user
    assert "### Report to classify" in user and user.endswith(rr.ANSWER_INSTRUCTION)
    msgs, n = rr.build_prompt("t", long_text, ["salmonella"], ["cheese"], demos, max_prompt_tokens=230)
    assert n <= 230 and "### Example" not in msgs[1]["content"]


def test_drop_true_products():
    p_sets = [np.array([0, 1, 2]) for _ in range(1000)] + [np.array([5])]
    y = np.zeros(1001, dtype=int)
    y[-1] = 5
    probs = np.tile(np.linspace(1, 0.1, 6, dtype=np.float32), (1001, 1))
    new, dropped = rr.drop_true_products(p_sets, y, probs, np.arange(1001), rate=0.15, seed=1)
    assert 0.11 < dropped.mean() < 0.19
    for i in np.flatnonzero(dropped):
        assert y[i] not in new[i] and len(new[i]) >= 1
    assert all(np.array_equal(new[i], p_sets[i]) for i in np.flatnonzero(~dropped))
    new, dropped = rr.drop_true_products(p_sets, y, probs, np.array([1000]), rate=1.0)
    assert new[1000].tolist() == [0]  # emptied set refilled with the most probable other product


def test_build_sft_data_folds_and_format():
    dev, vocab, oof_h, oof_p, emb = _toy_dev()
    out = rr.build_sft_data(dev, oof_h, oof_p, emb, vocab, tokenizer=None, alpha=0.1, drop_rate=0.5, seed=0,
                            max_prompt_tokens=700)
    meta = out["meta"]
    folds = dev["fold"].values
    assert len(out["train"]) == int(np.isin(folds, [0, 1, 2, 3]).sum())
    assert len(out["tune"]) == int((folds == 4).sum())
    assert set(meta.loc[meta.role == "train", "fold"]) <= {0, 1, 2, 3}
    assert set(meta.loc[meta.role == "tune", "fold"]) == {4}
    assert not meta.loc[meta.role == "tune", "dropped_true_product"].any()
    assert meta.loc[meta.role == "train", "dropped_true_product"].any()
    for _, r in meta.iterrows():
        assert all(folds[j] != r["fold"] for j in r["demos"])
        if r["role"] == "train":
            assert all(folds[j] != 4 for j in r["demos"])
        if r["dropped_true_product"]:
            assert not r["product_in_candidates"]
    assert (meta["n_tokens"] <= 700).all()
    rec = out["train"][0]
    assert rec["completion"][0]["content"].startswith("hazard: ") and "; product: " in rec["completion"][0]["content"]
    assert set(out["coverage"]) == {"hazard", "product"} and set(out["qhat"]["hazard"]) == {0, 1, 2, 3, 4}


def test_postprocess_columns_and_flags():
    vocab = {"hazard": ["milk and products thereof", "salmonella"], "product": ["cheese", "yoghurt"]}
    raw = ["hazard: salmonella; product: cheese", "hazard: Salmonella; product: goat curd", "garbage"]
    df = rr.postprocess(raw, ["train"] * 3, [1, 2, 3], [["salmonella"], ["milk and products thereof"], ["salmonella"]],
                        [["cheese"], ["cheese"], ["cheese"]], vocab, confidence=[0.1, 0.2, 0.3])
    assert list(df.columns[:5]) == rr.LLM_COLUMNS
    assert df.loc[0, ["hazard_llm", "product_llm", "in_candidates"]].tolist() == ["salmonella", "cheese", True]
    assert df.loc[1, "hazard_llm"] == "salmonella" and not df.loc[1, "hazard_in_candidates"]
    assert df.loc[1, "product_llm"] == "goat curd" and not df.loc[1, "product_known"]
    assert df.loc[2, "hazard_llm"] == "" and df.loc[2, "product_llm"] == "" and not df.loc[2, "in_candidates"]
    empty = rr.postprocess([], [], [], [], [], vocab)  # no report below delta: header only
    assert len(empty) == 0 and list(empty.columns) == rr.LLM_COLUMNS + rr.LLM_DIAGNOSTICS


def test_confidence_and_delta():
    ph = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]], dtype=np.float32)
    pp = np.array([[0.3, 0.7], [0.6, 0.4], [0.95, 0.05]], dtype=np.float32)
    assert np.allclose(rr.stage_a_confidence(ph, pp), [0.7, 0.5, 0.8])
    conf = np.linspace(0, 1, 101)
    assert np.mean(conf < rr.delta_for_fraction(conf, 0.4)) == pytest.approx(0.4, abs=0.01)
