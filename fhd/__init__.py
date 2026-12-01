"""Shared utilities for the SemEval-2025 Task 9 (Food Hazard Detection) project.

Everyone uses the same data order, label vocabularies, folds and scorer so that
out-of-fold (OOF) predictions from different team members can be ensembled.
"""
from .data import LABELS, load_splits, load_dev, load_test, load_label_vocab, encode  # noqa: F401
from .metrics import official_score, score_subtasks, bootstrap_ci, paired_randomization  # noqa: F401
