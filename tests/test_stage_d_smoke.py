"""End-to-end smoke test of Stage D on the real development data (skipped if data/raw is missing).

Two cheap toy members (TF-IDF + Complement Naive Bayes on the title, and on title + text) are
trained with the shared folds, then tuned, frozen, applied to the test set and written as a
submission. Test labels are never read. Takes about one to two minutes on a laptop CPU.

  python -I -m pytest -p no:cacheprovider tests/test_stage_d_smoke.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fhd import ensemble as E  # noqa: E402
from fhd.data import LABELS, load_dev, load_label_vocab, load_test  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "raw", "incidents_train.csv")),
                                reason="official CSVs not downloaded (python -I scripts/download_data.py)")


def toy_run(out_dir, dev, test, vocab, text_fn):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import ComplementNB
    os.makedirs(out_dir, exist_ok=True)
    docs_dev, docs_test = text_fn(dev), text_fn(test)
    oof = {lab: np.zeros((len(dev), len(vocab[lab])), dtype=np.float32) for lab in LABELS}
    for k in range(5):
        tr, va = np.where(dev["fold"] != k)[0], np.where(dev["fold"] == k)[0]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)
        x_tr, x_va = vec.fit_transform(docs_dev[tr]), vec.transform(docs_dev[va])
        for lab in LABELS:
            clf = ComplementNB(alpha=0.3).fit(x_tr, dev[lab].to_numpy()[tr])
            cols = [vocab[lab].index(c) for c in clf.classes_]
            oof[lab][np.ix_(va, cols)] = clf.predict_proba(x_va)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)
    x_dev, x_test = vec.fit_transform(docs_dev), vec.transform(docs_test)
    for lab in LABELS:
        clf = ComplementNB(alpha=0.3).fit(x_dev, dev[lab].to_numpy())
        test_p = np.zeros((len(test), len(vocab[lab])), dtype=np.float32)
        test_p[:, [vocab[lab].index(c) for c in clf.classes_]] = clf.predict_proba(x_test)
        oof_p = oof[lab] + 1e-6  # classes absent from a training fold get a tiny floor
        np.save(os.path.join(out_dir, f"oof_{lab}.npy"), (oof_p / oof_p.sum(1, keepdims=True)).astype(np.float16))
        np.save(os.path.join(out_dir, f"test_{lab}.npy"), test_p.astype(np.float16))


def test_stage_d_end_to_end(tmp_path):
    dev, test, vocab = load_dev(), load_test(), load_label_vocab()
    assert "hazard" not in test.columns  # test labels stay sealed
    runs = {"nb-title": str(tmp_path / "nb-title"), "nb-text": str(tmp_path / "nb-text")}
    toy_run(runs["nb-title"], dev, test, vocab, lambda d: d["title"].astype(str).to_numpy())
    toy_run(runs["nb-text"], dev, test, vocab,
            lambda d: (d["title"].astype(str) + " . " + d["text"].astype(str).str.slice(0, 1000)).to_numpy())
    members = {name: E.load_run(d, vocab, len(dev), len(test)) for name, d in runs.items()}

    report = E.member_report(members, dev, vocab)
    assert all(0 < report[m]["ST1"] < 1 and 0 < report[m]["ST2"] < 1 for m in report)

    cfg = E.tune(members, dev, vocab)
    steps = [t for t in cfg["trace"] if "ST1" in t]
    assert steps[-1]["ST1"] >= steps[0]["ST1"] and steps[-1]["ST2"] >= steps[0]["ST2"]

    cfg_path = tmp_path / "results" / "final_config.json"
    frozen = E.freeze_config(cfg, runs, str(cfg_path), ROOT)
    E.check_digests(frozen["frozen"], runs)
    pred, _ = E.predict(members, frozen, E.Context(dev, vocab), "test")
    csv_path, zip_path = E.write_submission(pred, test["idx"].to_numpy(), str(tmp_path / "submission"))
    sub = pd.read_csv(csv_path, index_col=0)
    assert sub.shape == (len(test), 4) and list(sub.columns) == LABELS
    assert set(sub["hazard"]) <= set(vocab["hazard"]) and os.path.exists(zip_path)
    print("\nmembers:", report, "\ntrace:", cfg["trace"])
