"""Replicate the official TF-IDF + LogisticRegression baseline (title only) on the
SemEval-2025 Task 9 test set, and run a title+text variant. Train = train+valid."""
import sys, json, time
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
import gc

def compute_score(hazards_true, products_true, hazards_pred, products_pred):
    f1_h = f1_score(hazards_true, hazards_pred, average="macro")
    ok = hazards_pred == hazards_true
    f1_p = f1_score(products_true[ok], products_pred[ok], average="macro")
    return (f1_h + f1_p) / 2.0, f1_h, f1_p

D = sys.argv[1]
tr = pd.concat([pd.read_csv(f"{D}/incidents_train.csv", index_col=0), pd.read_csv(f"{D}/incidents_valid.csv", index_col=0)])
te = pd.read_csv(f"{D}/incidents_test.csv", index_col=0)
labels = ["hazard-category", "product-category", "hazard", "product"]
res = {}

def run(name, make_clf, Xtr, Xte):
    preds = {}
    t0 = time.time()
    for lab in labels:
        clf = make_clf(lab); clf.fit(Xtr, tr[lab]); preds[lab] = clf.predict(Xte)
        del clf; gc.collect()
    st1 = compute_score(te["hazard-category"].values, te["product-category"].values, preds["hazard-category"], preds["product-category"])
    st2 = compute_score(te["hazard"].values, te["product"].values, preds["hazard"], preds["product"])
    res[name] = dict(ST1=round(st1[0], 4), ST1_hazcat_F1=round(st1[1], 4), ST1_prodcat_F1_given_haz=round(st1[2], 4),
                     ST2=round(st2[0], 4), ST2_hazard_F1=round(st2[1], 4), ST2_product_F1_given_haz=round(st2[2], 4),
                     seconds=round(time.time() - t0, 1))
    print(name, res[name], flush=True)

# (1) official baseline: char 2-5 TF-IDF + LR on title
# multinomial LR for the coarse labels (as in the official notebook); one-vs-rest liblinear LR for the
# fine labels because the multinomial L-BFGS solver needs >3 GB RAM for 1,068 classes on this machine
official = lambda lab: Pipeline([("vect", TfidfVectorizer(strip_accents="unicode", analyzer="char", ngram_range=(2, 5), max_df=0.5, min_df=5)),
                             ("clf", LogisticRegression(max_iter=1000) if lab in ("hazard-category", "product-category")
                                     else OneVsRestClassifier(LogisticRegression(solver="liblinear")))])
run("tfidf_lr_title (official recipe)", official, tr.title, te.title)

# (2) title + first 1500 chars of text, word+char TF-IDF, class-balanced linear SVM
mk = lambda d: (d.title.astype(str) + " . " + d.title.astype(str) + " . " + d.text.astype(str).str.slice(0, 1500))
svm = lambda lab: Pipeline([("feats", FeatureUnion([
        ("w", TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)),
        ("c", TfidfVectorizer(strip_accents="unicode", analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000))])),
        ("clf", LinearSVC(C=0.5, class_weight="balanced"))])
run("tfidf_svm_title+text (ours, preliminary)", svm, mk(tr), mk(te))
json.dump(res, open(sys.argv[2], "w"), indent=1)
