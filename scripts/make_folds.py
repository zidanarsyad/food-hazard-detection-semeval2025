"""Create the shared 5-fold split and label vocabularies (run once; outputs are committed).

  python -I scripts/make_folds.py

Writes data/folds.csv (split, idx, fold) in canonical dev order and data/labels.json
(sorted class lists per label, from train+valid only). Do not regenerate after
people have started training: every OOF file depends on these exact folds.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from fhd.data import LABELS, ROOT, load_dev  # noqa: E402

SEED = 2026
dev = load_dev(folds_path=None)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
dev["fold"] = -1
for k, (_, va_ix) in enumerate(skf.split(dev, dev["hazard"])):
    dev.loc[va_ix, "fold"] = k
assert (dev["fold"] >= 0).all()
dev[["split", "idx", "fold"]].to_csv(os.path.join(ROOT, "data", "folds.csv"), index=False)
vocab = {lab: sorted(dev[lab].unique().tolist()) for lab in LABELS}
with open(os.path.join(ROOT, "data", "labels.json"), "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=1)
print("folds:", dev["fold"].value_counts().sort_index().to_dict())
print("classes:", {k: len(v) for k, v in vocab.items()})
