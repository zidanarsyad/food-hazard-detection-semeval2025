"""Error analysis of the frozen Stage D system (D2-final) on dev: out-of-fold predictions of the frozen configuration,
plus the Stage C answers on fold 4 (the only dev rows with LLM answers). Never reads test labels: after the single
test evaluation (results/test_scores.json) the test labels stay sealed (CLAUDE.md rule 1).

    python -I scripts/error_analysis_final.py      # writes results/error_analysis/D2-final.json

Same layout as notebooks/error_analysis.ipynb (scores, per_label, frequency_groups, top_hazard_category_confusions,
examples), plus:
  members_frequency_groups   macro-F1 by class-frequency group of each member (argmax) and of D2-final;
  stage_c_fold4              what the LLM re-ranker changed on fold 4, by label and by frequency group of the class.
Groups: tail = 1-9 dev reports per class (the Stage B threshold), medium = 10-49, head = 50 or more.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fhd  # noqa: E402
from fhd import ensemble as E  # noqa: E402
from fhd.preprocess import clean  # noqa: E402

LABELS = fhd.LABELS
GROUPS = (("tail", 1, 9), ("medium", 10, 49), ("head", 50, None))
LLM_DEV = os.path.join(ROOT, "outputs", "C1-qwen7b-qlora", "llm_fold4.csv")
OUT = os.path.join(ROOT, "results", "error_analysis", "D2-final.json")


def group_of(counts):
    """{class: group name} from dev counts."""
    return {c: next(g for g, lo, hi in GROUPS if n >= lo and (hi is None or n <= hi)) for c, n in counts.items()}


def per_class_f1(y_true, y_pred, classes):
    return dict(zip(classes, f1_score(y_true, y_pred, labels=list(classes), average=None, zero_division=0)))


def frequency_groups(dev, pred, labels):
    """Macro-F1 per group and the group's share of the macro-F1 deficit (sum of 1 - F1 over its classes)."""
    rows = []
    for lab in labels:
        counts = dev[lab].value_counts()
        f1 = per_class_f1(dev[lab].to_numpy(), np.asarray(pred[lab], dtype=object), counts.index)
        deficit = sum(1 - v for v in f1.values())
        groups = group_of(counts)
        for g, _, _ in GROUPS:
            cls = [c for c in counts.index if groups[c] == g]
            if not cls:
                continue
            rows.append({"label": lab, "group": g, "classes": len(cls), "dev_reports": int(counts[cls].sum()),
                         "macro_f1": float(np.mean([f1[c] for c in cls])),
                         "share_of_deficit": float(sum(1 - f1[c] for c in cls) / deficit) if deficit else 0.0})
    return rows


def short(text, n=160):
    text = " ".join(clean(str(text)).split())
    return text if len(text) <= n else text[:n - 3].rstrip() + "..."


def main():
    dev, vocab, test = fhd.load_dev(), fhd.load_label_vocab(), fhd.load_test()  # test without labels (sizes only)
    with open(os.path.join(ROOT, "results", "final_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    runs = {name: os.path.join(ROOT, info["dir"]) for name, info in cfg["frozen"]["runs"].items()}
    E.check_digests(cfg["frozen"], runs)
    members = {name: E.load_run(d, vocab, len(dev), len(test)) for name, d in runs.items()}
    ctx = E.Context(dev, vocab)
    llm = E.align_llm(pd.read_csv(LLM_DEV), list(zip(dev["split"], dev["idx"])))
    pred0, _ = E.predict(members, cfg, ctx, "oof")             # frozen ensemble, every dev report
    pred1, _ = E.predict(members, cfg, ctx, "oof", llm=llm)    # + Stage C (fold 4 only)
    truth = {lab: dev[lab].to_numpy(dtype=object) for lab in LABELS}
    rows_all, f4 = list(range(len(dev))), np.flatnonzero(dev["fold"].to_numpy() == 4)

    res = {"run": "D2-final", "run_dir": "results/final_config.json (+ outputs/C1-qwen7b-qlora/llm_fold4.csv)",
           "n_reports": int(len(dev)), "group_bounds": {"tail": "1-9", "medium": "10-49", "head": "50+"},
           "note": "dev only (OOF of the frozen configuration; Stage C answers exist for fold 4 only); test labels "
                   "stay sealed after the single test evaluation"}
    res["scores"] = {"oof_without_stage_c": fhd.score_subtasks(dev, pd.DataFrame(pred0)),
                     "fold4_without_stage_c": {st: E._score(truth, st, pred0, list(f4)) for st in ("ST1", "ST2")},
                     "fold4_with_stage_c": {st: E._score(truth, st, pred1, list(f4)) for st in ("ST1", "ST2")}}
    res["per_label"] = {lab: {"classes": len(vocab[lab]),
                              "macro_f1": float(f1_score(truth[lab], pred0[lab], average="macro")),
                              "accuracy": float((pred0[lab] == truth[lab]).mean())} for lab in LABELS}
    res["frequency_groups"] = frequency_groups(dev, pred0, LABELS)

    member_pred = {name: {lab: np.asarray(vocab[lab], dtype=object)[m[lab]["oof"].argmax(1)] for lab in LABELS}
                   for name, m in members.items()}
    res["members_frequency_groups"] = {name: frequency_groups(dev, p, ("hazard", "product"))
                                       for name, p in {**member_pred, "D2-final": pred0}.items()}

    cm = pd.crosstab(pd.Series(truth["hazard-category"], name="true"),
                     pd.Series(pred0["hazard-category"], name="pred"))
    conf = [{"true": t, "predicted": p, "reports": int(cm.loc[t, p]), "share_of_true": float(cm.loc[t, p] / cm.loc[t].sum())}
            for t in cm.index for p in cm.columns if t != p and cm.loc[t, p] > 0]
    res["top_hazard_category_confusions"] = sorted(conf, key=lambda r: -r["reports"])[:10]
    res["hazard_category_confusion_matrix"] = {"classes": list(cm.index), "columns": list(cm.columns),
                                                "counts": cm.to_numpy().tolist()}

    # Stage C on fold 4: transitions of the fine labels on the reports whose label the LLM changed
    stage_c = {"fold4_reports": int(len(f4)), "llm_answers": int(len(llm))}
    for lab in ("hazard", "product"):
        groups = group_of(dev[lab].value_counts())
        changed = [i for i in f4 if pred1[lab][i] != pred0[lab][i]]
        t = {"changed": len(changed), "wrong_to_right": 0, "right_to_wrong": 0, "wrong_to_wrong": 0,
             "wrong_to_right_by_group": {g: 0 for g, _, _ in GROUPS}}
        for i in changed:
            before, after = pred0[lab][i] == truth[lab][i], pred1[lab][i] == truth[lab][i]
            key = "wrong_to_right" if after and not before else "right_to_wrong" if before and not after else \
                "wrong_to_wrong"
            t[key] += 1
            if key == "wrong_to_right":
                t["wrong_to_right_by_group"][groups[truth[lab][i]]] += 1
        t["accuracy_fold4_before"] = float((pred0[lab][f4] == truth[lab][f4]).mean())
        t["accuracy_fold4_after"] = float((pred1[lab][f4] == truth[lab][f4]).mean())
        stage_c[lab] = t
    res["stage_c_fold4"] = stage_c

    # worked examples (dev reports of fold 4, labels shown are dev labels)
    def example(case, i):
        return {"case": case, "split": str(dev["split"].iloc[i]), "idx": int(dev["idx"].iloc[i]), "fold": 4,
                "title": short(dev["title"].iloc[i]),
                "true": {lab: str(truth[lab][i]) for lab in LABELS},
                "ensemble": {lab: str(pred0[lab][i]) for lab in LABELS},
                "final": {lab: str(pred1[lab][i]) for lab in LABELS}}

    prod_groups = group_of(dev["product"].value_counts())
    picks, used = [], set()

    def first(case, cond):
        for i in f4:
            if i not in used and cond(i):
                used.add(i)
                picks.append(example(case, i))
                return

    ok = lambda lab, p, i: p[lab][i] == truth[lab][i]  # noqa: E731
    first("Stage C fixes a tail product", lambda i: not ok("product", pred0, i) and ok("product", pred1, i)
          and prod_groups[truth["product"][i]] == "tail")
    first("Stage C fixes the hazard", lambda i: not ok("hazard", pred0, i) and ok("hazard", pred1, i))
    first("Stage C fixes hazard and product", lambda i: not ok("hazard", pred0, i) and not ok("product", pred0, i)
          and ok("hazard", pred1, i) and ok("product", pred1, i))
    first("Stage C breaks a correct product", lambda i: ok("product", pred0, i) and not ok("product", pred1, i))
    first("hazard-category confusion fraud -> allergens", lambda i: truth["hazard-category"][i] == "fraud"
          and pred1["hazard-category"][i] == "allergens")
    res["examples"] = picks

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(json.loads(json.dumps(res, default=float)), f, indent=1, ensure_ascii=False)
    s = res["scores"]
    print(f"OOF (no Stage C): ST1 {s['oof_without_stage_c']['ST1']:.4f}  ST2 {s['oof_without_stage_c']['ST2']:.4f}")
    print(f"fold 4: ST2 {s['fold4_without_stage_c']['ST2']:.4f} -> {s['fold4_with_stage_c']['ST2']:.4f} with Stage C")
    for lab in ("hazard", "product"):
        t = stage_c[lab]
        print(f"Stage C {lab}: changed {t['changed']}, wrong->right {t['wrong_to_right']} "
              f"{t['wrong_to_right_by_group']}, right->wrong {t['right_to_wrong']}, wrong->wrong {t['wrong_to_wrong']}; "
              f"fold-4 accuracy {t['accuracy_fold4_before']:.3f} -> {t['accuracy_fold4_after']:.3f}")
    print("frequency groups (macro-F1, OOF):")
    for name, rows in res["members_frequency_groups"].items():
        print(f"  {name:8s} " + "  ".join(f"{r['label'][:4]}-{r['group']} {r['macro_f1']:.3f}" for r in rows))
    print("top hazard-category confusions:", [(r["true"], r["predicted"], r["reports"])
                                              for r in res["top_hazard_category_confusions"][:5]])
    print("examples:", [e["case"] for e in picks])
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
