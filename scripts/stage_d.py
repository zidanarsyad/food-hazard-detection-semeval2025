"""Stage D command line (WS4): member report, tuning + freezing, test prediction + submission.

  python -I scripts/stage_d.py report  --run A1=outputs/A1-debv3l-la --run E0=outputs/E0-tfidf-svm
  python -I scripts/stage_d.py tune    --run A1=outputs/A1-debv3l-la --run E0=outputs/E0-tfidf-svm \
                                       [--llm-dev llm_fold4.csv] [--nested] [--out results/final_config.json]
  python -I scripts/stage_d.py predict [--config results/final_config.json] [--llm-test llm_test.csv] \
                                       [--run NAME=DIR] [--out submission]

A run directory holds oof_<label>.npy / test_<label>.npy as in HANDOVER section 5.
`tune` uses OOF predictions only, writes the frozen config (it refuses to overwrite one) and
results/stage_d_report.json. Commit the config BEFORE `predict` and the final evaluation.
`predict` never reads test labels; score submission/submission.csv with WS1's
scripts/final_eval.py --final-run, once, and log it in experiments/LOG.md.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from fhd import ensemble as E  # noqa: E402
from fhd.data import load_dev, load_label_vocab, load_test  # noqa: E402


def parse_runs(items):
    runs = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--run expects NAME=DIR, got '{item}'")
        name, path = item.split("=", 1)
        if not os.path.isdir(path):
            raise SystemExit(f"run directory not found: {path}")
        runs[name.strip()] = path
    return runs


def load_members(run_dirs, vocab, n_dev, n_test):
    return {name: E.load_run(d, vocab, n_dev, n_test) for name, d in run_dirs.items()}


def print_report(report):
    cols = ["ST1", "ST2", "F1_hazard-category", "F1_product-category", "F1_hazard", "F1_product"]
    print(f"  {'member':<24s}" + "".join(f"{c:>21s}" for c in cols))
    for name, entry in report.items():
        print(f"  {name:<24s}" + "".join(f"{entry.get(c, float('nan')):>21.4f}" for c in cols))


def cmd_report(args):
    dev, vocab, test = load_dev(), load_label_vocab(), load_test()
    run_dirs = parse_runs(args.run)
    members = load_members(run_dirs, vocab, len(dev), len(test))
    print("OOF quality per member (argmax, no tuning):")
    print_report(E.member_report(members, dev, vocab))
    ctx = E.Context(dev, vocab)
    pred, _ = E.predict(members, E.default_config(members), ctx, "oof")
    truth = {lab: dev[lab].to_numpy(dtype=object) for lab in pred}
    rows = range(len(dev))
    print(f"Equal-weight ensemble: OOF ST1 {E._score(truth, 'ST1', pred, list(rows)):.4f}   "
          f"ST2 {E._score(truth, 'ST2', pred, list(rows)):.4f}")


def cmd_tune(args):
    dev, vocab, test = load_dev(), load_label_vocab(), load_test()
    run_dirs = parse_runs(args.run)
    if not run_dirs:
        raise SystemExit("give at least one --run NAME=DIR")
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} already exists: the config is frozen. Use --force only if you have NOT "
                         "evaluated on the test set yet, and log why in experiments/LOG.md.")
    members = load_members(run_dirs, vocab, len(dev), len(test))
    report = E.member_report(members, dev, vocab)
    print("OOF quality per member (argmax, no tuning):")
    print_report(report)
    llm = None
    if args.llm_dev:
        llm = E.align_llm(pd.read_csv(args.llm_dev), list(zip(dev["split"], dev["idx"])))
    extra, subtasks = {}, ("ST1", "ST2")
    if args.nested:
        print("Nested cross-validation (tune on 4 folds, score the 5th):")
        extra["nested_cv"] = E.nested_cv(members, dev, vocab)
        subtasks = E.choose_subtasks(extra["nested_cv"])
        skipped = [st for st in E.SUBTASKS if st not in subtasks]
        print(f"Tuning kept for: {', '.join(subtasks) or 'none'}"
              + (f"; equal weights for {', '.join(skipped)} (tuning did not generalise)" if skipped else ""))
    print("Tuning on OOF predictions:")
    cfg = E.tune(members, dev, vocab, llm=llm, subtasks=subtasks)
    E.freeze_config(cfg, run_dirs, args.out, ROOT, force=args.force, extra=extra)
    report_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "stage_d_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"members": report, "trace": cfg["trace"], "nested_cv": extra.get("nested_cv")}, f, indent=1)
    print(f"Frozen config: {args.out}\nReport:        {report_path}")
    print("Next: commit both files, then run `python -I scripts/stage_d.py predict`.")


def cmd_predict(args):
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    run_dirs = {name: info["dir"] for name, info in cfg["frozen"]["runs"].items()}
    run_dirs.update(parse_runs(args.run))
    E.check_digests(cfg["frozen"], run_dirs)
    dev, vocab, test = load_dev(), load_label_vocab(), load_test()
    members = load_members(run_dirs, vocab, len(dev), len(test))
    for lab, weights in cfg["weights"].items():
        for name, w in weights.items():
            if w > 0 and "test" not in members[name].get(lab, {}):
                raise SystemExit(f"run '{name}' has no test_{lab}.npy but the config gives it weight {w}")
    llm = None
    if cfg.get("llm"):
        if not args.llm_test:
            raise SystemExit("the frozen config uses the LLM re-ranker: pass --llm-test llm_test.csv")
        llm = E.align_llm(pd.read_csv(args.llm_test), [("test", int(i)) for i in test["idx"]])
    pred, _ = E.predict(members, cfg, E.Context(dev, vocab), "test", llm=llm)
    csv_path, zip_path = E.write_submission(pred, test["idx"].to_numpy(), args.out)
    new_products = sum(p not in set(vocab["product"]) for p in pred["product"])
    print(f"Wrote {csv_path} and {zip_path} ({len(test)} rows; {new_products} product labels outside the "
          "training vocabulary).")
    print("Next: python -I scripts/final_eval.py --final-run (WS1), once; log it in experiments/LOG.md.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="OOF quality of each run and of the equal-weight ensemble")
    r.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    t = sub.add_parser("tune", help="tune on OOF and freeze the config")
    t.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    t.add_argument("--llm-dev", help="Stage C predictions on dev rows (llm_fold4.csv)")
    t.add_argument("--nested", action="store_true",
                   help="estimate the tuning gain with nested CV and keep tuning only where it generalises "
                        "(recommended)")
    t.add_argument("--out", default=os.path.join(ROOT, "results", "final_config.json"))
    t.add_argument("--force", action="store_true")
    p = sub.add_parser("predict", help="apply the frozen config to the test set and write the submission")
    p.add_argument("--config", default=os.path.join(ROOT, "results", "final_config.json"))
    p.add_argument("--llm-test", help="Stage C predictions on test rows (llm_test.csv)")
    p.add_argument("--run", action="append", metavar="NAME=DIR", help="override a recorded run directory")
    p.add_argument("--out", default=os.path.join(ROOT, "submission"))
    args = ap.parse_args()
    {"report": cmd_report, "tune": cmd_tune, "predict": cmd_predict}[args.cmd](args)


if __name__ == "__main__":
    main()
