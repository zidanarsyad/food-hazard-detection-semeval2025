"""Canonical data loading.

Development set ("dev") = training rows followed by validation rows, each in file order.
Every OOF array has one row per dev report in exactly this order (5,647 rows).
Every test array has one row per test report in test-file order (997 rows).
Class columns follow the sorted vocabularies in data/labels.json (built from dev only).
"""
import json
import os

import numpy as np
import pandas as pd

LABELS = ["hazard-category", "product-category", "hazard", "product"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")


def load_splits(raw_dir=RAW):
    """Return (train, valid, test) DataFrames indexed by their original per-file id."""
    read = lambda name: pd.read_csv(os.path.join(raw_dir, f"incidents_{name}.csv"), index_col=0)
    return read("train"), read("valid"), read("test")


def load_dev(raw_dir=RAW, folds_path=os.path.join(ROOT, "data", "folds.csv")):
    """Train + valid in canonical order, with columns split, idx and fold."""
    tr, va, _ = load_splits(raw_dir)
    dev = pd.concat([tr.assign(split="train"), va.assign(split="valid")])
    dev = dev.rename_axis("idx").reset_index()
    if folds_path and os.path.exists(folds_path):
        folds = pd.read_csv(folds_path)
        assert (folds["split"].values == dev["split"].values).all() and (folds["idx"].values == dev["idx"].values).all(), \
            "data/folds.csv does not match the canonical dev order"
        dev["fold"] = folds["fold"].values
    return dev


def load_test(raw_dir=RAW, with_labels=False):
    """Test reports in file order. Labels are dropped unless with_labels=True
    (only the final evaluation step may ask for them)."""
    te = load_splits(raw_dir)[2].rename_axis("idx").reset_index()
    return te if with_labels else te.drop(columns=LABELS)


def load_label_vocab(path=os.path.join(ROOT, "data", "labels.json")):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def encode(values, classes):
    """Map label strings to column indices of `classes`; unseen strings become -1."""
    pos = {c: i for i, c in enumerate(classes)}
    return np.array([pos.get(v, -1) for v in values], dtype=np.int64)
