"""E0 lexical ensemble member: TF-IDF (word 1-2 + char_wb 3-5 grams) + class-balanced linear SVM, with 5-fold
out-of-fold (OOF) probabilities on dev and test probabilities, in the shared format of HANDOVER section 5.

    python -I scripts/tfidf_oof.py                          # title twice + first 1,500 characters of the text
    python -I scripts/tfidf_oof.py --input reason --name E0-tfidf-svm-reason
    python -I scripts/tfidf_oof.py --labels hazard-category hazard --no-test --name dbg   # quick check
    python -I scripts/tfidf_oof.py --augment data/augmented.csv   # + Stage B synthetic reports (E0-tfidf-svm-aug)

Features: word 1-2-grams and char_wb 3-5-grams, 30,000 each, sublinear TF, fitted on the training folds only.
Classifier: LinearSVC(C=0.5, class_weight="balanced"), one-vs-rest, one per label (the binary problems are
trained in parallel threads; scores equal the native multi-class LinearSVC up to the solver tolerance).
Probabilities: softmax of the decision scores divided by one temperature per label, fitted on the OOF scores by
minimum negative log-likelihood. Classes missing from a training fold get probability ~0 for that fold.
Test: test_<label>.npy from a model fitted on all dev (the default), plus test_foldmean_<label>.npy, the mean of the
five fold models (the HANDOVER section 5 convention for neural runs), with the same temperatures.
Augmentation (--augment, Stage B's data/augmented.csv): the synthetic reports are extra training data and are never
scored. A synthetic report trains the model of held-out fold k only if its source report is not in fold k (HANDOVER
section 4, Stage B), so the OOF scores stay honest; the full-dev test model uses all of them. The run name then
defaults to E0-tfidf-svm-aug, so the E0 member is never overwritten.

Writes outputs/<name>/ (git-ignored): oof_<label>.npy (5647, n_classes) and test_<label>.npy (997, n_classes) as
float16 in data/labels.json column order, config.json and oof_scores.json; copies the two JSON files to
results/<name>/. Uses data/folds.csv; never reads test labels. About 1 GB of memory with 4 threads.
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fhd  # noqa: E402

MISSING = -1e4  # decision score of a class that was absent from the training fold (probability ~0 after softmax)
INPUTS = ("first1500", "clean1500", "reason")


def make_text(df, mode, budget):
    """Model input per report. first1500 is the recipe of the preliminary baseline (scripts/baseline_tfidf.py)."""
    if mode == "first1500":
        t = df.title.astype(str)
        return (t + " . " + t + " . " + df.text.astype(str).str.slice(0, 1500)).tolist()
    from fhd.preprocess import build_input, clean
    titles = [" ".join(clean(t).split()) for t in df.title]
    if mode == "clean1500":
        return [f"{t} . {t} . {clean(x).replace(chr(10), ' ')[:1500]}" for t, x in zip(titles, df.text)]
    # reason: title twice, then the reason-first context of fhd.preprocess within `budget` words
    return [f"{t} . " + build_input(t, x, tokenizer=None, max_tokens=budget, strategy="reason", sep=" . ")
            for t, x in zip(titles, df.text)]


def load_augmented(path, dev, vocab):
    """Stage B synthetic reports (data/augmented.csv), checked against dev with fhd.augment.check_augmented:
    the columns, the four labels copied unchanged from the source report, and `fold` = the source report's fold."""
    from fhd.augment import check_augmented
    aug = pd.read_csv(path, keep_default_na=False)
    check_augmented(aug, dev)
    for lab in fhd.LABELS:
        assert (fhd.encode(aug[lab], vocab[lab]) >= 0).all(), f"{lab}: synthetic label outside data/labels.json"
    return aug.reset_index(drop=True)


def train_rows(folds, aug_folds, k):
    """Training rows for held-out fold k: the dev rows of the other folds, and the synthetic rows whose source report
    is not in fold k (a synthetic report never trains the fold of its own source). k=None: all rows (final model)."""
    dev_rows = np.arange(len(folds)) if k is None else np.flatnonzero(folds != k)
    if aug_folds is None:
        return dev_rows, np.array([], dtype=int)
    aug_rows = np.arange(len(aug_folds)) if k is None else np.flatnonzero(aug_folds != k)
    return dev_rows, aug_rows


def make_vectorizer():
    return FeatureUnion([
        ("w", TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                              max_features=30000)),
        ("c", TfidfVectorizer(strip_accents="unicode", analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                              sublinear_tf=True, max_features=30000)),
    ])


def _binary_scores(X_tr, positive, weight, X_eval):
    """One one-vs-rest problem exactly as liblinear sets it up inside a multi-class LinearSVC with
    class_weight="balanced": the positive class gets C * weight, the rest C."""
    clf = LinearSVC(C=0.5, class_weight={1: weight, 0: 1.0})
    clf.fit(X_tr, positive)
    w, b = clf.coef_.ravel(), float(clf.intercept_[0])
    return [np.asarray(X @ w).ravel() + b for X in X_eval]


def svm_scores(X_tr, y_tr, X_eval, classes, n_jobs=4):
    """Decision scores of a one-vs-rest LinearSVC(C=0.5, class_weight="balanced") on each matrix in X_eval, as
    (n, len(classes)) float32 in vocabulary order; classes absent from y_tr get MISSING.

    The binary problems are trained in parallel threads (liblinear releases the GIL). They are the same problems
    as in LinearSVC's native multi-class mode, whose balanced weight for class c is n / (n_classes * n_c) on the
    positive side and 1 on the negative side, so the scores match it up to the solver tolerance."""
    from joblib import Parallel, delayed
    present, counts = np.unique(y_tr, return_counts=True)
    weights = len(y_tr) / (len(present) * counts)
    cols = fhd.encode(present, classes)
    assert (cols >= 0).all(), "training label missing from data/labels.json"
    res = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_binary_scores)(X_tr, (y_tr == c).astype(np.int8), w, X_eval) for c, w in zip(present, weights))
    outs = []
    for j, X in enumerate(X_eval):
        s = np.full((X.shape[0], len(classes)), MISSING, dtype=np.float32)
        s[:, cols] = np.stack([r[j] for r in res], axis=1)
        outs.append(s)
    del res
    gc.collect()
    return outs


def softmax_t(scores, temperature):
    return np.exp(log_softmax(scores.astype(np.float64) / temperature, axis=1))


def fit_temperature(scores, y_idx, seen):
    """Temperature minimising the mean NLL of the true class over OOF rows whose class was in the training fold."""
    s, y = scores[seen].astype(np.float64), y_idx[seen]

    def nll(log_t):
        return -log_softmax(s / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()

    r = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(10.0)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x)), float(r.fun), float(nll(0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", choices=INPUTS, default="first1500")
    ap.add_argument("--budget", type=int, default=512, help="word budget of the reason input")
    ap.add_argument("--name", default=None, help="run name (default E0-tfidf-svm, E0-tfidf-svm-aug with --augment)")
    ap.add_argument("--augment", default=None, help="Stage B synthetic reports (data/augmented.csv), training only")
    ap.add_argument("--labels", nargs="+", default=fhd.LABELS, choices=fhd.LABELS)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--no-test", action="store_true", help="skip the test predictions")
    ap.add_argument("--n-jobs", type=int, default=4, help="threads for the one-vs-rest SVMs")
    args = ap.parse_args()
    args.name = args.name or ("E0-tfidf-svm-aug" if args.augment else "E0-tfidf-svm")
    labels = [lab for lab in fhd.LABELS if lab in args.labels]
    out_dir = os.path.join(args.out_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    dev = fhd.load_dev()
    vocab = fhd.load_label_vocab()
    folds = dev["fold"].to_numpy()
    n_folds = int(folds.max()) + 1
    X_text = make_text(dev, args.input, args.budget)
    test = None if args.no_test else fhd.load_test()  # labels dropped
    T_text = None if test is None else make_text(test, args.input, args.budget)
    y = {lab: dev[lab].to_numpy() for lab in labels}
    y_idx = {lab: fhd.encode(y[lab], vocab[lab]) for lab in labels}
    aug = None if args.augment is None else load_augmented(args.augment, dev, vocab)
    A_text = [] if aug is None else make_text(aug, args.input, args.budget)
    aug_folds = None if aug is None else aug["fold"].to_numpy()
    y_aug = {lab: np.array([], dtype=object) if aug is None else aug[lab].to_numpy() for lab in labels}
    print(f"[{args.name}] input={args.input} dev={len(dev)} test={0 if test is None else len(test)} "
          f"labels={labels}" + ("" if aug is None else f" synthetic={len(aug)} from {args.augment}"), flush=True)

    oof = {lab: np.full((len(dev), len(vocab[lab])), MISSING, dtype=np.float32) for lab in labels}
    seen = {lab: np.zeros(len(dev), dtype=bool) for lab in labels}
    fold_test = {lab: [] for lab in labels}
    timings, n_feats, n_aug_used = {}, [], {}
    for k in range(n_folds):
        va = folds == k
        dev_tr, aug_tr = train_rows(folds, aug_folds, k)
        n_aug_used[str(k)] = int(len(aug_tr))
        t0 = time.time()
        vec = make_vectorizer()
        X_tr = vec.fit_transform([X_text[i] for i in dev_tr] + [A_text[i] for i in aug_tr])
        X_va = vec.transform([X_text[i] for i in np.flatnonzero(va)])
        X_te = None if T_text is None else vec.transform(T_text)
        n_feats.append(int(X_tr.shape[1]))
        for lab in labels:
            t1 = time.time()
            y_tr = np.concatenate([y[lab][dev_tr], y_aug[lab][aug_tr]])
            outs = svm_scores(X_tr, y_tr, [X_va] + ([] if X_te is None else [X_te]), vocab[lab], args.n_jobs)
            oof[lab][va] = outs[0]
            if X_te is not None:
                fold_test[lab].append(outs[1])
            seen[lab][va] = np.isin(y[lab][va], np.unique(y_tr))
            timings[f"fold{k}_{lab}"] = round(time.time() - t1, 1)
            print(f"  fold {k} {lab:16s} {time.time() - t1:6.1f}s", flush=True)
        del vec, X_tr, X_va, X_te
        gc.collect()
        print(f" fold {k} done in {time.time() - t0:.0f}s ({len(dev_tr)} dev + {len(aug_tr)} synthetic training "
              f"reports)", flush=True)

    full_test = {}
    if T_text is not None:  # final model on all dev (and all synthetic reports)
        t0 = time.time()
        vec = make_vectorizer()
        X_all = vec.fit_transform(X_text + A_text)
        X_te = vec.transform(T_text)
        for lab in labels:
            t1 = time.time()
            y_all = np.concatenate([y[lab], y_aug[lab]])
            full_test[lab] = svm_scores(X_all, y_all, [X_te], vocab[lab], args.n_jobs)[0]
            timings[f"full_{lab}"] = round(time.time() - t1, 1)
            print(f"  full {lab:16s} {time.time() - t1:6.1f}s", flush=True)
        del vec, X_all, X_te
        gc.collect()
        print(f" full fit done in {time.time() - t0:.0f}s", flush=True)

    temps, calib = {}, {}
    preds = {}
    for lab in labels:
        T, nll, nll_t1 = fit_temperature(oof[lab], y_idx[lab], seen[lab])
        temps[lab] = T
        calib[lab] = {"temperature": T, "oof_nll": nll, "oof_nll_at_T1": nll_t1,
                      "oof_rows_class_unseen_in_fold": int((~seen[lab]).sum())}
        p = softmax_t(oof[lab], T).astype(np.float16)
        np.save(os.path.join(out_dir, f"oof_{lab}.npy"), p)
        preds[lab] = np.asarray(vocab[lab], dtype=object)[p.astype(np.float32).argmax(1)]
        calib[lab]["argmax_changed_by_float16"] = int((p.astype(np.float32).argmax(1) != oof[lab].argmax(1)).sum())
        if T_text is not None:
            np.save(os.path.join(out_dir, f"test_{lab}.npy"), softmax_t(full_test[lab], T).astype(np.float16))
            fm = np.mean([softmax_t(s, T) for s in fold_test[lab]], axis=0)
            np.save(os.path.join(out_dir, f"test_foldmean_{lab}.npy"), fm.astype(np.float16))
        print(f"  {lab:16s} T={T:.4f} OOF NLL {nll:.4f} (T=1: {nll_t1:.4f})", flush=True)

    scores = {}
    if set(labels) == set(fhd.LABELS):
        pred_df = pd.DataFrame(preds)
        scores.update(fhd.score_subtasks(dev, pred_df))
        scores["per_fold"] = {str(k): fhd.score_subtasks(dev[folds == k].reset_index(drop=True),
                                                         pred_df[folds == k].reset_index(drop=True))
                              for k in range(n_folds)}
    scores["macro_f1"] = {lab: float(f1_score(y[lab], preds[lab], average="macro")) for lab in labels}
    scores["accuracy"] = {lab: float(accuracy_score(y[lab], preds[lab])) for lab in labels}
    scores["calibration"] = calib
    scores = json.loads(json.dumps(scores, default=float))

    aug_info = None
    if aug is not None:
        try:
            shown = os.path.relpath(os.path.abspath(args.augment), ROOT).replace(os.sep, "/")
        except ValueError:  # on another drive (Windows)
            shown = os.path.abspath(args.augment)
        with open(args.augment, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        aug_info = {"file": shown, "sha256": digest, "rows": int(len(aug)), "synthetic_rows_per_fold": n_aug_used,
                    "rule": "a synthetic report trains the model of held-out fold k only if its source report is "
                            "not in fold k; the full-dev test model uses all synthetic reports; never scored"}
    config = {
        "run": args.name, "stage": "E0" if aug is None else "E0 + Stage B synthetic reports",
        "model": "TF-IDF + LinearSVC", "augment": aug_info,
        "features": {"word": "1-2-grams, min_df 2, 30k, sublinear TF", "char_wb": "3-5-grams, min_df 3, 30k, sublinear TF",
                     "strip_accents": "unicode", "fitted_on": "training folds only"},
        "classifier": {"type": "LinearSVC", "C": 0.5, "class_weight": "balanced", "loss": "squared_hinge",
                       "multi_class": "one-vs-rest", "threads": args.n_jobs},
        "loss": "squared hinge (LinearSVC)", "lr": None, "epochs": None, "seed": None,
        "input": args.input, "max_len": {"first1500": "title x2 + first 1,500 characters of the text",
                                         "clean1500": "clean title x2 + first 1,500 characters of the cleaned text",
                                         "reason": f"clean title x2 + fhd.preprocess reason context, {args.budget} words"}
        [args.input],
        "folds": list(range(n_folds)), "folds_file": "data/folds.csv", "labels": labels,
        "probabilities": "softmax(decision_score / T), one T per label fitted on OOF NLL; classes absent from a "
                         "training fold get ~0",
        "temperatures": temps,
        "test_files": {"test_<label>.npy": f"model fitted on all dev ({len(dev):,} reports)"
                                           + ("" if aug is None else f" + {len(aug):,} synthetic reports"),
                       "test_foldmean_<label>.npy": "mean of the 5 fold models"} if T_text is not None else None,
        "n_features_per_fold": n_feats, "seconds": round(time.time() - t_start), "timings_s": timings,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
        "date": time.strftime("%Y-%m-%d"),
    }
    for name, obj in (("config.json", config), ("oof_scores.json", scores)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1)
    res_dir = os.path.join(args.results_dir, args.name)
    os.makedirs(res_dir, exist_ok=True)
    for name in ("config.json", "oof_scores.json"):
        shutil.copy(os.path.join(out_dir, name), os.path.join(res_dir, name))
    if "ST1" in scores:
        print(f"[{args.name}] OOF ST1 {scores['ST1']:.4f}  ST2 {scores['ST2']:.4f}  "
              f"(hazard-cat F1 {scores['ST1_hazard_f1']:.4f}, hazard F1 {scores['ST2_hazard_f1']:.4f})")
    print(f"[{args.name}] macro-F1 {scores['macro_f1']}  wrote {out_dir} in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
