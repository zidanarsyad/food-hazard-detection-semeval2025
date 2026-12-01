"""Effect of the Stage B synthetic reports on the TF-IDF member, on out-of-fold predictions (dev only; never reads test
labels). Writes results/<aug>/vs_<base>.json for experiments/LOG.md and the paper.

    python -I scripts/compare_augmented.py                       # E0-tfidf-svm vs E0-tfidf-svm-aug
    python -I scripts/compare_augmented.py --base E0-tfidf-svm --aug E0-tfidf-svm-aug --n-perm 1000

1. Official ST1 / ST2 of both runs and a paired approximate randomisation test (fhd.paired_randomization).
2. Macro-F1 of hazard and product by frequency group of the class in dev: tail (1-9 reports), medium (10-49), head
   (50+), the groups of the Stage B tail threshold.
3. Leakage check of Stage B's hazard-category filter, which was fitted on all dev (fhd.augment.HazardCategoryFilter):
   for each held-out fold k, the share of the synthetic rows used to train fold k that a filter fitted without fold k
   would have rejected. A small share means the filter's sight of the held-out fold barely shaped the training data.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

import fhd  # noqa: E402
import tfidf_oof  # noqa: E402
from fhd.augment import HazardCategoryFilter  # noqa: E402

GROUPS = {"tail": (1, 9), "medium": (10, 49), "head": (50, None)}


def argmax_labels(run_dir, vocab):
    return {lab: np.asarray(vocab[lab], dtype=object)[np.load(os.path.join(run_dir, f"oof_{lab}.npy"))
                                                       .astype(np.float32).argmax(1)] for lab in fhd.LABELS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="E0-tfidf-svm")
    ap.add_argument("--aug", default="E0-tfidf-svm-aug")
    ap.add_argument("--augmented", default=os.path.join(ROOT, "data", "augmented.csv"))
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    dev, vocab = fhd.load_dev(), fhd.load_label_vocab()
    runs = {args.base: os.path.join(ROOT, "outputs", args.base), args.aug: os.path.join(ROOT, "outputs", args.aug)}
    pred = {name: argmax_labels(d, vocab) for name, d in runs.items()}
    res = {"base": args.base, "aug": args.aug, "data": "dev, out-of-fold (data/folds.csv)", "scores": {},
           "randomisation": {}, "frequency_groups": {}, "filter_leakage": {}}

    for name in runs:
        res["scores"][name] = fhd.score_subtasks(dev, pred[name])
        res["scores"][name]["macro_f1"] = {lab: float(f1_score(dev[lab], pred[name][lab], average="macro"))
                                           for lab in fhd.LABELS}
    for st, (hl, pl) in (("ST1", ("hazard-category", "product-category")), ("ST2", ("hazard", "product"))):
        delta, p = fhd.paired_randomization(dev[hl], dev[pl], (pred[args.aug][hl], pred[args.aug][pl]),
                                            (pred[args.base][hl], pred[args.base][pl]), n_perm=args.n_perm,
                                            seed=args.seed)
        res["randomisation"][st] = {"delta_aug_minus_base": float(delta), "p_value": float(p), "n_perm": args.n_perm,
                                    "seed": args.seed}
        print(f"{st}: {args.aug} - {args.base} = {delta:+.4f}, p = {p:.4f} ({args.n_perm} permutations)")

    for lab in ("hazard", "product"):
        cnt = dev[lab].value_counts()
        for g, (lo, hi) in GROUPS.items():
            cls = cnt[(cnt >= lo) & ((cnt <= hi) if hi else True)].index.tolist()
            res["frequency_groups"][f"{lab}_{g}"] = {
                "n_classes": len(cls), "dev_reports": [lo, hi],
                **{name: float(f1_score(dev[lab], pred[name][lab], labels=cls, average="macro", zero_division=0))
                   for name in runs}}
            row = res["frequency_groups"][f"{lab}_{g}"]
            print(f"  {lab:8s} {g:6s} ({len(cls):4d} classes): {args.base} {row[args.base]:.4f} | "
                  f"{args.aug} {row[args.aug]:.4f}")

    aug = tfidf_oof.load_augmented(args.augmented, dev, vocab)
    folds, used_all, rejected_all = dev["fold"].to_numpy(), 0, 0
    for k in range(int(folds.max()) + 1):
        used = aug[aug["fold"] != k]
        flt = HazardCategoryFilter().fit(dev[folds != k])
        rejected = int((flt.predict(used["title"], used["text"]) != used["hazard-category"].values).sum())
        res["filter_leakage"][f"fold{k}"] = {"synthetic_training_rows": int(len(used)), "rejected_without_fold": rejected,
                                             "share": rejected / len(used)}
        used_all, rejected_all = used_all + len(used), rejected_all + rejected
        print(f"  fold {k}: {rejected} of {len(used)} synthetic training rows would fail a filter fitted without it")
    res["filter_leakage"]["overall"] = {"synthetic_training_rows": used_all, "rejected_without_fold": rejected_all,
                                        "share": rejected_all / used_all}
    print(f"  overall: {rejected_all} of {used_all} ({rejected_all / used_all:.2%})")

    out = os.path.join(ROOT, "results", args.aug, f"vs_{args.base}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(json.loads(json.dumps(res, default=float)), f, indent=1)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
