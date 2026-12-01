"""Tests for scripts/tfidf_oof.py: the fold rule of the Stage B synthetic reports (--augment)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import fhd  # noqa: E402
import tfidf_oof  # noqa: E402
from fhd.augment import AUG_COLUMNS  # noqa: E402

HAVE_DATA = os.path.exists(os.path.join(ROOT, "data", "raw", "incidents_train.csv"))


def test_train_rows_never_use_the_source_fold():
    folds = np.array([0, 0, 1, 1, 2])
    aug_folds = np.array([0, 1, 2, 2])
    dev_rows, aug_rows = tfidf_oof.train_rows(folds, aug_folds, 1)
    assert dev_rows.tolist() == [0, 1, 4]
    assert aug_rows.tolist() == [0, 2, 3]
    assert (aug_folds[aug_rows] != 1).all()


def test_train_rows_final_model_and_no_augmentation():
    folds = np.array([0, 1, 2])
    dev_rows, aug_rows = tfidf_oof.train_rows(folds, np.array([2, 0]), None)
    assert dev_rows.tolist() == [0, 1, 2] and aug_rows.tolist() == [0, 1]
    dev_rows, aug_rows = tfidf_oof.train_rows(folds, None, 2)
    assert dev_rows.tolist() == [0, 1] and aug_rows.size == 0


def _synthetic(dev, rows):
    """Stand-in synthetic reports built from dev rows, in the layout of data/augmented.csv."""
    src = dev.iloc[rows]
    aug = pd.DataFrame({"source_split": src["split"].values, "source_idx": src["idx"].values,
                        "fold": src["fold"].values, "title": "Recall: " + src["title"].astype(str).values,
                        "text": "Paraphrase. " + src["text"].astype(str).values})
    for lab in fhd.LABELS:
        aug[lab] = src[lab].values
    return aug[AUG_COLUMNS]


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/raw (python -I scripts/download_data.py)")
def test_load_augmented_checks_folds_and_labels(tmp_path):
    dev, vocab = fhd.load_dev(), fhd.load_label_vocab()
    rows = [0, 1, 2, 3000]
    aug = _synthetic(dev, rows)
    path = tmp_path / "augmented.csv"
    aug.to_csv(path, index=False)
    loaded = tfidf_oof.load_augmented(path, dev, vocab)
    assert len(loaded) == len(rows)
    assert (loaded["fold"].values == dev["fold"].values[rows]).all()

    bad = aug.copy()
    bad.loc[0, "fold"] = (bad.loc[0, "fold"] + 1) % 5  # claims a fold that is not its source report's
    bad.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        tfidf_oof.load_augmented(path, dev, vocab)
