"""Scores of the D2-final ensemble (before Stage C) and of its four members on the official validation split only.

Exploratory runs that train on the official train split and report on the official valid split (565 reports), such as
Gita's RoBERTa-base notebooks (experiments/LOG.md, E1-robertab-ce-title), are not comparable with our 5-fold OOF
scores on all of dev. This script scores our out-of-fold predictions on the same 565 reports, so the two can be set
side by side. Note that the ensemble weights were tuned on the OOF predictions of all dev, these rows included.

Dev labels only: the valid rows are part of dev, and the test set is never loaded. The ensemble uses the frozen
weights of results/final_config.json without the Stage C re-ranker, which has dev output for fold 4 only. Each member
alone is decoded by plain argmax (fhd.ensemble.default_config). Prints a table and writes nothing.

    python -I scripts/score_valid_split.py
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fhd  # noqa: E402
from fhd import ensemble as E  # noqa: E402
from fhd.metrics import official_score  # noqa: E402


def main():
    dev, vocab = fhd.load_dev(), fhd.load_label_vocab()
    with open(os.path.join(ROOT, "results", "final_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    runs = {name: os.path.join(ROOT, info["dir"]) for name, info in cfg["frozen"]["runs"].items()}
    E.check_digests(cfg["frozen"], runs)
    members = {name: E.load_run(d, vocab, len(dev)) for name, d in runs.items()}
    ctx = E.Context(dev, vocab)
    truth = {lab: dev[lab].to_numpy() for lab in fhd.LABELS}
    subsets = {"valid": (dev["split"] == "valid").to_numpy(), "dev": np.ones(len(dev), dtype=bool)}

    systems = {"D2-final ensemble, before Stage C": E.predict(members, cfg, ctx, "oof")[0]}
    for name, run in members.items():
        systems[f"{name} alone (argmax)"] = E.predict({name: run}, E.default_config({name: run}), ctx, "oof")[0]

    print(f"rows: valid {subsets['valid'].sum()}, dev {subsets['dev'].sum()}")
    print(f"{'system':34s} {'valid ST1':>9s} {'valid ST2':>9s} {'valid hazard-cat F1':>19s} {'dev ST1':>8s} {'dev ST2':>8s}")
    for name, pred in systems.items():
        cells = []
        for subset in ("valid", "dev"):
            rows = subsets[subset]
            st1 = official_score(truth["hazard-category"][rows], truth["product-category"][rows],
                                 pred["hazard-category"][rows], pred["product-category"][rows])[0]
            st2 = official_score(truth["hazard"][rows], truth["product"][rows],
                                 pred["hazard"][rows], pred["product"][rows])[0]
            cells += [st1, st2]
            if subset == "valid":
                cells.append(f1_score(truth["hazard-category"][rows], pred["hazard-category"][rows], average="macro"))
        print(f"{name:34s} {cells[0]:9.4f} {cells[1]:9.4f} {cells[2]:19.4f} {cells[3]:8.4f} {cells[4]:8.4f}")


if __name__ == "__main__":
    main()
