"""Final evaluation (Stage D): official ST1 / ST2, per-label macro-F1, 95% bootstrap confidence intervals and paired
approximate randomisation tests against baseline submissions, all with fhd.metrics.

The test labels are sealed (CLAUDE.md rule 1). This script reads them only with --final-run, once per frozen system,
after results/final_config.json is committed. A final run merges its scores into results/test_scores.json and
appends a row to the "Test-set evaluations" table of experiments/LOG.md.

Rehearse everything on dev first; --dev-mock scores OOF predictions against the dev labels (no test labels):

  python -I scripts/final_eval.py --dev-mock --submission outputs/E0-tfidf-svm --system E0-tfidf-svm \
      --baseline majority --n-perm 1000

The real evaluation, once per frozen system:

  python -I scripts/final_eval.py --final-run --submission submission/submission.csv --system E8-full \
      --baseline E0-tfidf-svm=outputs/E0-tfidf-svm --baseline majority --reason "final frozen system"

A submission is either a CSV with index = report idx (0-996 for test; 0-5646 in dev order for --dev-mock) and the
columns hazard-category, product-category, hazard, product, or a run directory with test_<label>.npy arrays
(oof_<label>.npy for --dev-mock), decoded by argmax in data/labels.json order. A baseline is NAME=PATH, a PATH
(named after it) or "majority" (most frequent dev class per label).
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fhd  # noqa: E402

LABELS = fhd.LABELS
SUBTASKS = {"ST1": ("hazard-category", "product-category"), "ST2": ("hazard", "product")}
FREEZE_FILE = os.path.join(ROOT, "results", "final_config.json")
LOG_FILE = os.path.join(ROOT, "experiments", "LOG.md")


# --------------------------------------------------------------------------------------------- inputs
def load_truth(final_run, dev_mock):
    """The only place that touches labels: dev labels for --dev-mock, sealed test labels only with --final-run."""
    if dev_mock:
        return fhd.load_dev()[LABELS].reset_index(drop=True)
    if not final_run:
        raise SystemExit("Refusing to read the sealed test labels without --final-run (CLAUDE.md rule 1). "
                         "Use --dev-mock to rehearse on dev.")
    return fhd.load_test(with_labels=True)[LABELS].reset_index(drop=True)


def read_predictions(path, n_rows, dev_mock):
    """Predictions as a DataFrame with the four label columns, one row per report in idx order."""
    if not os.path.exists(path):
        raise SystemExit(f"{path}: not found")
    if os.path.isdir(path):
        vocab = fhd.load_label_vocab()
        prefix = "oof" if dev_mock else "test"
        cols = {}
        for lab in LABELS:
            arr = np.load(os.path.join(path, f"{prefix}_{lab}.npy"))
            if arr.shape != (n_rows, len(vocab[lab])):
                raise SystemExit(f"{path}: {prefix}_{lab}.npy has shape {arr.shape}, expected {(n_rows, len(vocab[lab]))}")
            cols[lab] = np.asarray(vocab[lab], dtype=object)[arr.astype(np.float32).argmax(1)]
        return pd.DataFrame(cols)
    df = pd.read_csv(path, index_col=0, keep_default_na=False, dtype=str)
    missing = [lab for lab in LABELS if lab not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    idx = pd.to_numeric(pd.Series(df.index), errors="coerce")
    if len(df) != n_rows or not (idx.to_numpy() == np.arange(n_rows)).all():
        raise SystemExit(f"{path}: expected the index 0..{n_rows - 1} in order, got {len(df)} rows")
    empty = {lab: int((df[lab].str.strip() == "").sum()) for lab in LABELS}
    if any(empty.values()):
        raise SystemExit(f"{path}: empty predictions {empty}")
    return df[LABELS].reset_index(drop=True)


def majority_predictions(n_rows):
    dev = fhd.load_dev()
    return pd.DataFrame({lab: [dev[lab].value_counts().index[0]] * n_rows for lab in LABELS})


def parse_baseline(spec):
    if spec == "majority":
        return "majority", None
    name, sep, path = spec.partition("=")
    if not sep:
        name, path = os.path.basename(os.path.normpath(spec)), spec
    return name, path


def sha256(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# --------------------------------------------------------------------------------------------- scoring
def _arrays(df):
    return {lab: df[lab].astype(str).to_numpy(dtype=object) for lab in LABELS}


def score_system(truth, pred, n_boot, seed):
    t, p = _arrays(truth), _arrays(pred)
    res = {"n_reports": int(len(truth))}
    subtask = fhd.score_subtasks(truth, pred)
    for st, (h, pr) in SUBTASKS.items():
        score, lo, hi = fhd.bootstrap_ci(t[h], t[pr], p[h], p[pr], n_boot=n_boot, seed=seed)
        res[st] = {"score": float(subtask[st]), "ci95": [float(lo), float(hi)],
                   "hazard_f1": float(subtask[f"{st}_hazard_f1"]), "product_f1": float(subtask[f"{st}_product_f1"])}
    res["macro_f1"] = {lab: float(f1_score(t[lab], p[lab], average="macro")) for lab in LABELS}
    res["accuracy"] = {lab: float(accuracy_score(t[lab], p[lab])) for lab in LABELS}
    return res


def _randomisation(truth, pred_a, pred_b, st, n_perm, seed):
    h, p = SUBTASKS[st]
    t, a, b = _arrays(truth), _arrays(pred_a), _arrays(pred_b)
    delta, pval = fhd.paired_randomization(t[h], t[p], (a[h], a[p]), (b[h], b[p]), n_perm=n_perm, seed=seed)
    return {"delta": float(delta), "p_value": float(pval)}


def compare_all(truth, pred, baselines, n_perm, seed, n_jobs):
    """Paired randomisation test of pred against every baseline, ST1 and ST2 (in parallel processes if n_jobs > 1)."""
    from joblib import Parallel, delayed
    jobs = [(name, st) for name, _, _ in baselines for st in SUBTASKS]
    frames = {name: bpred for name, _, bpred in baselines}
    if n_jobs <= 1 or len(jobs) <= 1:
        return {(name, st): _randomisation(truth, pred, frames[name], st, n_perm, seed) for name, st in jobs}
    out = Parallel(n_jobs=max(1, min(n_jobs, len(jobs))))(
        delayed(_randomisation)(truth, pred, frames[name], st, n_perm, seed) for name, st in jobs)
    return dict(zip(jobs, out))


# --------------------------------------------------------------------------------------------- freeze and log
def _rel(path):
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:  # another drive (Windows)
        return path


def check_frozen(skip):
    """The configuration must be frozen and committed before the test set is used (HANDOVER section 4, Stage D)."""
    problems = []
    rel = _rel(FREEZE_FILE)
    if not os.path.exists(FREEZE_FILE):
        problems.append(f"{rel} does not exist")
    else:
        try:
            tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True)
            dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True,
                                   text=True).stdout.strip()
            if tracked.returncode != 0:
                problems.append(f"{rel} is not committed")
            elif dirty:
                problems.append(f"{rel} has uncommitted changes")
        except OSError:
            problems.append("git is not available to check that the configuration is committed")
    if problems and not skip:
        raise SystemExit("Not frozen: " + "; ".join(problems) + ". Commit results/final_config.json first "
                         "(or pass --skip-freeze-check and explain why in experiments/LOG.md).")
    return problems


def git_user():
    try:
        return subprocess.run(["git", "config", "user.name"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def append_log(row):
    """Insert row at the end of the "Test-set evaluations" table of experiments/LOG.md."""
    with open(LOG_FILE, encoding="utf-8") as f:
        lines = f.read().splitlines()
    header = ["| Date | Who | System | Reason |", "|---|---|---|---|"]
    start = next((i for i, line in enumerate(lines) if line.strip().lower().startswith("## test-set evaluations")), None)
    if start is None:
        lines += ["", "## Test-set evaluations", ""] + header + [row]
    else:
        end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
        table = [i for i in range(start + 1, end) if lines[i].startswith("|")]
        if table:
            lines.insert(table[-1] + 1, row)
        else:
            lines[start + 1:start + 1] = [""] + header + [row]
    with open(LOG_FILE, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--final-run", action="store_true", help="read the sealed test labels (once per frozen system)")
    mode.add_argument("--dev-mock", action="store_true", help="rehearsal: score OOF predictions against dev labels")
    ap.add_argument("--submission", required=True, help="submission CSV or run directory with probability arrays")
    ap.add_argument("--system", required=True, help="name of the evaluated system, e.g. E8-full")
    ap.add_argument("--baseline", action="append", default=[], help='NAME=PATH, PATH or "majority" (repeatable)')
    ap.add_argument("--reason", default="", help="why the test set is used (required with --final-run)")
    ap.add_argument("--who", default=None, help="name for experiments/LOG.md (default: git user.name)")
    ap.add_argument("--out", default=None, help="JSON output (default results/test_scores.json; "
                                                "outputs/final_eval_dev_mock.json with --dev-mock)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-jobs", type=int, default=4, help="processes for the randomisation tests (each one takes "
                                                          "about 15 min per subtask on 997 reports)")
    ap.add_argument("--skip-freeze-check", action="store_true")
    args = ap.parse_args(argv)
    if args.final_run and not args.reason.strip():
        ap.error("--final-run needs --reason (it goes into experiments/LOG.md)")
    out_path = args.out or os.path.join(ROOT, *(("outputs", "final_eval_dev_mock.json") if args.dev_mock
                                                else ("results", "test_scores.json")))
    freeze_problems = check_frozen(args.skip_freeze_check) if args.final_run else []

    # read and validate every prediction file before the labels are opened
    n_rows = len(fhd.load_dev()) if args.dev_mock else len(fhd.load_test())
    pred = read_predictions(args.submission, n_rows, args.dev_mock)
    baselines = []
    for spec in args.baseline:
        name, path = parse_baseline(spec)
        baselines.append((name, path, majority_predictions(n_rows) if path is None
                          else read_predictions(path, n_rows, args.dev_mock)))

    t0 = time.time()
    truth = load_truth(args.final_run, args.dev_mock)
    result = score_system(truth, pred, args.n_boot, args.seed)
    tests = compare_all(truth, pred, baselines, args.n_perm, args.seed, args.n_jobs)
    result["vs_baselines"] = {}
    for name, path, bpred in baselines:
        base = fhd.score_subtasks(truth, bpred)
        result["vs_baselines"][name] = {"path": path, **{st: {"baseline_score": float(base[st]), **tests[(name, st)]}
                                                         for st in SUBTASKS}}
    result.update({
        "split": "dev (OOF rehearsal)" if args.dev_mock else "test",
        "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "who": args.who or git_user(),
        "reason": args.reason, "submission": args.submission, "submission_sha256": sha256(args.submission),
        "freeze_check": "skipped: " + "; ".join(freeze_problems) if freeze_problems else
                        ("passed" if args.final_run else "not applicable"),
        "settings": {"n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed, "ci": 0.95,
                     "metric": "fhd.metrics.official_score"},
        "seconds": round(time.time() - t0, 1),
    })

    all_results = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            all_results = json.load(f)
    all_results[args.system] = result
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=1)

    ci = {st: result[st]["ci95"] for st in SUBTASKS}
    summary = (f"ST1 {result['ST1']['score']:.4f} [{ci['ST1'][0]:.4f}, {ci['ST1'][1]:.4f}], "
               f"ST2 {result['ST2']['score']:.4f} [{ci['ST2'][0]:.4f}, {ci['ST2'][1]:.4f}]")
    print(f"{args.system} on {result['split']} ({len(truth)} reports): {summary}")
    print("  macro-F1:", ", ".join(f"{lab} {v:.4f}" for lab, v in result["macro_f1"].items()))
    for name, entry in result["vs_baselines"].items():
        print(f"  vs {name}: " + "; ".join(
            f"{st} {entry[st]['baseline_score']:.4f} (delta {entry[st]['delta']:+.4f}, p {entry[st]['p_value']:.4f})"
            for st in SUBTASKS))
    print("wrote", out_path)
    if args.final_run:
        reason = re.sub(r"\s*\|\s*", " / ", args.reason.strip())
        append_log(f"| {datetime.date.today().isoformat()} | {result['who']} | {args.system} | {reason}; {summary} |")
        print(f"appended to {_rel(LOG_FILE)}; also fill the Test ST1 / ST2 columns of the Runs table")
    return result


if __name__ == "__main__":
    main()
