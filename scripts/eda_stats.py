"""EDA for SemEval-2025 Task 9 (Food Hazard Detection): label long tail,
unseen labels, hierarchy consistency, text lengths, lexical overlap."""
import sys, json
import numpy as np, pandas as pd

D = sys.argv[1]
tr = pd.read_csv(f"{D}/incidents_train.csv", index_col=0)
va = pd.read_csv(f"{D}/incidents_valid.csv", index_col=0)
te = pd.read_csv(f"{D}/incidents_test.csv", index_col=0)
L = ["hazard-category", "product-category", "hazard", "product"]
print("shapes", tr.shape, va.shape, te.shape)
print("columns", list(tr.columns))
trv = pd.concat([tr, va])
out = {}
for lab in L:
    ctr = tr[lab].value_counts(); ctrv = trv[lab].value_counts(); cte = te[lab].value_counts()
    seen = set(ctrv.index)
    unseen_classes = [c for c in cte.index if c not in seen]
    n_unseen_samples = int(te[lab].isin(unseen_classes).sum())
    allc = pd.concat([tr, va, te])[lab].nunique()
    out[lab] = dict(n_train=int(ctr.size), n_trainval=int(ctrv.size), n_test=int(cte.size), n_all=int(allc),
                    head_class=ctr.index[0], head_count=int(ctr.iloc[0]),
                    singletons_train=int((ctr == 1).sum()), le5_train=int((ctr <= 5).sum()),
                    imbalance_ratio=float(ctr.iloc[0] / ctr.iloc[-1]),
                    test_classes_unseen=len(unseen_classes), test_samples_unseen=n_unseen_samples,
                    test_share_unseen=round(n_unseen_samples / len(te), 4),
                    test_classes_le5_in_trainval=int(sum(ctrv.get(c, 0) <= 5 for c in cte.index)))
    print(f"\n== {lab}: {out[lab]}")
    print("   top5 train:", ctr.head(5).to_dict())
    print("   bottom-tail train count distribution:", ctr.value_counts().sort_index().head(8).to_dict())

# closed-vocabulary ceiling: perfect prediction for seen classes, impossible for unseen
from sklearn.metrics import f1_score
def ceiling(lab):
    seen = set(trv[lab])
    y = te[lab].values
    yp = np.array([v if v in seen else "__OTHER__" for v in y])
    return f1_score(y, yp, average="macro", zero_division=0)
for lab in ["hazard", "product"]:
    print(f"closed-vocab macro-F1 ceiling on test for {lab}: {ceiling(lab):.4f}")

# hierarchy determinism
for fine, coarse in [("hazard", "hazard-category"), ("product", "product-category")]:
    allx = pd.concat([tr, va, te])
    m = allx.groupby(fine)[coarse].nunique()
    amb = m[m > 1]
    n_amb_samples = int(allx[fine].isin(amb.index).sum())
    print(f"\n{fine}->{coarse}: {len(amb)} of {len(m)} fine labels map to >1 coarse label; samples involved: {n_amb_samples}/{len(allx)}")
    if len(amb):
        print("   examples:", {k: sorted(allx[allx[fine]==k][coarse].unique().tolist()) for k in amb.index[:6]})

# text lengths
for name, df in [("train", tr), ("valid", va), ("test", te)]:
    tl = df.title.str.len(); xl = df.text.astype(str).str.len(); xw = df.text.astype(str).str.split().str.len()
    print(f"\n{name}: title chars mean={tl.mean():.1f} max={tl.max()} | text chars mean={xl.mean():.0f} median={xl.median():.0f} p90={xl.quantile(.9):.0f} max={xl.max()} | text words median={xw.median():.0f} p90={xw.quantile(.9):.0f}")

# lexical overlap: does the label string occur verbatim in title / text?
def occurs(df, lab, field):
    return float(np.mean([str(l).lower() in str(t).lower() for l, t in zip(df[lab], df[field])]))
for lab in ["hazard", "product"]:
    for field in ["title", "text"]:
        print(f"verbatim '{lab}' in {field}: train={occurs(tr, lab, field):.3f} test={occurs(te, lab, field):.3f}")
seen_p = set(trv["product"])
te_unseen = te[~te["product"].isin(seen_p)]
print(f"unseen-product test samples: {len(te_unseen)}; label verbatim in title={occurs(te_unseen,'product','title'):.3f}, in text={occurs(te_unseen,'product','text'):.3f}")
print("examples unseen products:", te_unseen[["title","product"]].head(12).values.tolist())

# metadata
print("\ncountry train:", tr.country.value_counts().head(8).to_dict())
print("year range:", int(trv.year.min()), int(trv.year.max()), "| test years:", te.year.value_counts().sort_index().to_dict())
# duplicates by title+text
key = lambda d: (d.title.astype(str) + "||" + d.text.astype(str))
print("exact dup train-test:", int(key(te).isin(set(key(tr))).sum()), "| train-valid:", int(key(va).isin(set(key(tr))).sum()))
json.dump(out, open(sys.argv[2], "w"), indent=1)
