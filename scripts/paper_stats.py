"""Dataset statistics quoted in the paper (dev only; the test labels are never read).

    python -I scripts/paper_stats.py results/data_stats.json

Labels come from the development set (train + valid, `fhd.load_dev()`). The test file is read only through
`fhd.load_test()`, which drops the labels, for its size and for exact duplicates of dev texts.
`scripts/eda_stats.py` is not used here because it reads and prints test labels (CLAUDE.md rule 1).
Test-side label facts (74 unseen product classes, 76 reports) are taken from CLAUDE.md's key numbers instead.

Groups by dev frequency follow `results/error_analysis/`: tail 1-9 reports, medium 10-49, head 50+.
Near-duplicates: word 1-2-gram TF-IDF (sublinear tf) cosine > 0.95 of "title . text" between dev reports in
different folds (the same vectoriser as Stage B's near-duplicate filter, `fhd.augment.NearDuplicateIndex`).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fhd  # noqa: E402

LABELS = fhd.LABELS
GROUPS = {"tail": (1, 9), "medium": (10, 49), "head": (50, None)}
DUP_THRESHOLD = 0.95


def label_stats(dev, lab):
    counts = dev[lab].value_counts()
    out = {"classes": int(counts.size), "largest_class": counts.index[0], "largest_count": int(counts.iloc[0]),
           "smallest_count": int(counts.iloc[-1]), "imbalance_ratio": round(float(counts.iloc[0] / counts.iloc[-1]), 1),
           "classes_le5": int((counts <= 5).sum()), "singletons": int((counts == 1).sum()),
           "classes_lt10": int((counts < 10).sum()), "median_count": float(counts.median())}
    for name, (lo, hi) in GROUPS.items():
        m = (counts >= lo) & ((counts <= hi) if hi is not None else True)
        out[f"{name}_classes"] = int(m.sum())
        out[f"{name}_reports"] = int(counts[m].sum())
    return out


def hierarchy(dev, fine, coarse):
    m = dev.groupby(fine)[coarse].nunique()
    amb = m[m > 1]
    return {"fine_labels": int(m.size), "fine_labels_with_several_parents": int(amb.size),
            "ambiguous": {k: sorted(dev.loc[dev[fine] == k, coarse].unique().tolist()) for k in amb.index},
            "reports_with_ambiguous_fine_label": int(dev[fine].isin(amb.index).sum())}


def verbatim(dev, lab, field):
    return round(float(np.mean([str(l).lower() in str(t).lower() for l, t in zip(dev[lab], dev[field])])), 4)


def cross_fold_near_duplicates(dev, threshold=DUP_THRESHOLD, chunk=512):
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = (dev["title"].astype(str) + " . " + dev["text"].astype(str)).tolist()
    X = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs)
    folds = dev["fold"].to_numpy()
    has_dup = np.zeros(len(docs), dtype=bool)
    for i in range(0, len(docs), chunk):
        sim = (X[i:i + chunk] @ X.T).toarray()
        other = folds[i:i + chunk, None] != folds[None, :]
        has_dup[i:i + chunk] = ((sim > threshold) & other).any(axis=1)
    return {"threshold": threshold, "reports": int(has_dup.sum()), "share": round(float(has_dup.mean()), 4)}


def main(out_path):
    dev, test = fhd.load_dev(), fhd.load_test()        # load_test() drops the labels
    assert not set(LABELS) & set(test.columns)
    vocab = fhd.load_label_vocab()
    words = dev["text"].astype(str).str.split().str.len()
    chars = dev["text"].astype(str).str.len()
    key = lambda d: d["title"].astype(str) + "||" + d["text"].astype(str)
    stats = {
        "source": "scripts/paper_stats.py (dev labels only; test file read without labels)",
        "splits": {"train": int((dev["split"] == "train").sum()), "valid": int((dev["split"] == "valid").sum()),
                   "dev": int(len(dev)), "test": int(len(test)), "total": int(len(dev) + len(test)),
                   "fold_sizes": {int(k): int(v) for k, v in dev["fold"].value_counts().sort_index().items()}},
        "labels": {lab: label_stats(dev, lab) for lab in LABELS},
        "labels_json_classes": {lab: len(vocab[lab]) for lab in LABELS},
        "group_bounds": {k: f"{lo}-{hi}" if hi else f"{lo}+" for k, (lo, hi) in GROUPS.items()},
        "hierarchy": {"hazard->hazard-category": hierarchy(dev, "hazard", "hazard-category"),
                      "product->product-category": hierarchy(dev, "product", "product-category")},
        "text_length_dev": {"title_chars_mean": round(float(dev["title"].astype(str).str.len().mean()), 1),
                            "text_chars_median": float(chars.median()), "text_chars_p90": float(chars.quantile(0.9)),
                            "text_chars_max": int(chars.max()), "text_words_median": float(words.median()),
                            "text_words_p90": float(words.quantile(0.9))},
        "verbatim_label_in_field_dev": {f"{lab}_in_{field}": verbatim(dev, lab, field)
                                        for lab in ("hazard", "product") for field in ("title", "text")},
        "years_dev": [int(dev["year"].min()), int(dev["year"].max())],
        "countries_dev_top": {k: int(v) for k, v in dev["country"].value_counts().head(6).items()},
        "cross_fold_near_duplicates_dev": cross_fold_near_duplicates(dev),
        "exact_duplicates": {"test_texts_also_in_dev": int(key(test).isin(set(key(dev))).sum()),
                             "valid_texts_also_in_train": int(key(dev[dev["split"] == "valid"]).isin(
                                 set(key(dev[dev["split"] == "train"]))).sum())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/data_stats.json")
