"""Assemble the private Kaggle Dataset "fhd-shared": the shared code, folds, label lists and official CSVs.

    python -I scripts/make_kaggle_dataset.py                          # placeholder owner in dataset-metadata.json
    python -I scripts/make_kaggle_dataset.py --owner <kaggle-username>

Output (git-ignored), laid out like the repository so that a notebook can run
    sys.path.insert(0, "/kaggle/input/fhd-shared"); import fhd; fhd.load_dev()

    kaggle_dataset/fhd-shared/
        fhd/*.py                                    shared package (no __pycache__)
        data/folds.csv, data/labels.json            fixed folds and class order
        data/raw/incidents_{train,valid,test}.csv   official data (CC BY-NC-SA 4.0, keep the dataset private)
        data/augmented.csv                          Stage B synthetic reports, only if the file exists
        MANIFEST.json                               git commit, date, size and SHA-256 of every file
        dataset-metadata.json                       Kaggle API metadata (title, id <owner>/fhd-shared, licence)
    kaggle_dataset/fhd-shared.zip                   the same files for the web upload

The team dataset already exists: zidanarsyad/fhd-shared (private, HANDOVER section 3). After a merge that changes
fhd/ or data/, its owner (or a collaborator with edit rights) uploads a new version:
  web  the dataset page > New Version > upload the fhd and data folders and MANIFEST.json of
       kaggle_dataset/fhd-shared/ (or fhd-shared.zip) so that the layout stays fhd/..., data/...
  CLI  python -I scripts/make_kaggle_dataset.py --owner zidanarsyad
       kaggle datasets version -p kaggle_dataset/fhd-shared --dir-mode zip -m "<what changed>"
A new private dataset is created with "kaggle datasets create -p <folder> --dir-mode zip" (or Datasets > New Dataset),
then shared under Settings > Sharing.

Kaggle rejects folder names of the form __name__ ("reserved naming pattern"), and importing fhd from the output
folder makes Python write fhd/__pycache__ there. So the script copies only *.py files from fhd/ (never __pycache__
or *.pyc), writes no bytecode itself, deletes any __pycache__ / *.pyc under the output folder at the end and checks
that none is left; the zip is built from the copied file list only. Never import from or run Python inside
kaggle_dataset/ (to test it, use a copy or python -B / PYTHONDONTWRITEBYTECODE=1), and rerun this script right before
uploading.

A run directory (HANDOVER section 5: private Kaggle Dataset fhd-run-<name>) is packaged the same way:
    python -I scripts/make_kaggle_dataset.py --run outputs/E0-tfidf-svm --owner <kaggle-username>
    -> kaggle_dataset/fhd-run-E0-tfidf-svm/ and kaggle_dataset/fhd-run-E0-tfidf-svm.zip
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

sys.dont_write_bytecode = True  # this script must never leave .pyc files behind
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "fhd-shared"
RAW_FILES = ["incidents_train.csv", "incidents_valid.csv", "incidents_test.csv"]
# modules the notebooks import (WS1 preprocess, WS2 stage_a, WS3 augment / conformal / rerank / llm)
WORKSTREAM_MODULES = ["preprocess.py", "stage_a.py", "augment.py", "conformal.py", "rerank.py", "llm.py"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def shared_files():
    """Dataset path -> source path for fhd-shared."""
    src_files = {}
    pkg = os.path.join(ROOT, "fhd")
    for name in sorted(os.listdir(pkg)):  # source files only: no __pycache__ folder, no *.pyc
        if name.endswith(".py") and os.path.isfile(os.path.join(pkg, name)):
            src_files[f"fhd/{name}"] = os.path.join(pkg, name)
    absent = [m for m in WORKSTREAM_MODULES if f"fhd/{m}" not in src_files]
    if absent:
        print(f"WARNING: fhd/ has no {', '.join(absent)}: build the dataset from main after the workstream pull "
              "requests are merged (the Stage A notebook looks for fhd/stage_a.py)")
    for name in ("folds.csv", "labels.json", "augmented.csv"):
        path = os.path.join(ROOT, "data", name)
        if os.path.exists(path):
            src_files[f"data/{name}"] = path
        elif name != "augmented.csv":
            sys.exit(f"missing {path}")
    missing = [n for n in RAW_FILES if not os.path.exists(os.path.join(ROOT, "data", "raw", n))]
    if missing:
        sys.exit(f"missing data/raw/{missing}: run python -I scripts/download_data.py first")
    for name in RAW_FILES:
        src_files[f"data/raw/{name}"] = os.path.join(ROOT, "data", "raw", name)
    return src_files


def run_files(run_dir):
    """Dataset path -> source path for a run directory (oof_/test_ arrays, config.json, oof_scores.json)."""
    if not os.path.isdir(run_dir):
        sys.exit(f"{run_dir}: not a directory")
    files = {name: os.path.join(run_dir, name) for name in sorted(os.listdir(run_dir))
             if os.path.isfile(os.path.join(run_dir, name)) and name.endswith((".npy", ".json", ".csv"))}
    if not any(name.startswith("oof_") for name in files):
        sys.exit(f"{run_dir}: no oof_<label>.npy files")
    return files


def remove_bytecode(folder):
    """Delete every __pycache__ folder and *.pyc file under folder, then fail if any __name__ folder is left
    (Kaggle rejects that naming pattern). Returns the removed paths."""
    removed = []
    for dirpath, dirnames, filenames in os.walk(folder, topdown=True):
        for d in [d for d in dirnames if d == "__pycache__"]:
            shutil.rmtree(os.path.join(dirpath, d))
            removed.append(os.path.join(dirpath, d))
            dirnames.remove(d)
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                os.remove(os.path.join(dirpath, f))
                removed.append(os.path.join(dirpath, f))
    left = [os.path.join(p, d) for p, ds, _ in os.walk(folder) for d in ds if d.startswith("__") and d.endswith("__")]
    if left:
        sys.exit(f"folders with a reserved __name__ pattern remain in {folder}: {left}")
    return removed


def write_dataset(out_dir, slug, owner, src_files, subtitle, description, zip_it=True):
    dest = os.path.join(out_dir, slug)
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    dunder = [rel for rel in src_files if any(p.startswith("__") and p.endswith("__") for p in rel.split("/")[:-1])]
    if dunder:  # Kaggle rejects folders named like __pycache__
        sys.exit(f"refusing to package {dunder}")
    for rel, src in src_files.items():
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(dest, rel))
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "fhd", "data/folds.csv", "data/labels.json"))
    manifest = {
        "dataset": slug, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit or None, "git_branch": git("rev-parse", "--abbrev-ref", "HEAD") or None,
        "uncommitted_changes_in_fhd_or_data": dirty,
        "files": {rel: {"bytes": os.path.getsize(os.path.join(dest, rel)), "sha256": sha256(os.path.join(dest, rel))}
                  for rel in sorted(src_files)},
    }
    with open(os.path.join(dest, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    metadata = {"title": slug, "id": f"{owner}/{slug.lower()}", "subtitle": subtitle, "description": description,
                "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}
    with open(os.path.join(dest, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=1)
    removed = remove_bytecode(dest)
    if removed:
        print(f"removed {len(removed)} bytecode paths: {removed}")
    if zip_it:
        zpath = os.path.join(out_dir, f"{slug}.zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in sorted(src_files) + ["MANIFEST.json"]:
                z.write(os.path.join(dest, rel), rel)
        print(f"wrote {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")
    total = sum(v["bytes"] for v in manifest["files"].values())
    print(f"wrote {dest}: {len(src_files)} files, {total / 1e6:.1f} MB, commit {commit[:10] or '?'}"
          f"{' (uncommitted changes in fhd/ or data/!)' if dirty else ''}")
    for rel in sorted(src_files):
        print("  ", rel)
    if owner == "YOUR_KAGGLE_USERNAME":
        print("dataset-metadata.json has a placeholder owner: rerun with --owner <kaggle-username> before the CLI upload")
    rel_dest = os.path.relpath(dest, ROOT) if dest.startswith(ROOT) else dest
    print(f"next: upload a New Version of the existing dataset (web: the dataset page > New Version; CLI: kaggle "
          f"datasets version -p {rel_dest} --dir-mode zip -m '<what changed>'), or create it once with kaggle datasets "
          f"create -p {rel_dest} --dir-mode zip; keep it private and shared with the team. Do not import from or run "
          f"Python inside {rel_dest} before uploading (it would add __pycache__, which Kaggle rejects)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", default="YOUR_KAGGLE_USERNAME", help="Kaggle username that will own the dataset")
    ap.add_argument("--run", default=None, help="package a run directory (e.g. outputs/E0-tfidf-svm) as "
                                                "fhd-run-<name> instead of fhd-shared")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "kaggle_dataset"))
    ap.add_argument("--no-zip", action="store_true", help="skip the zip file for the web upload")
    args = ap.parse_args()
    if args.run:
        name = os.path.basename(os.path.normpath(args.run))
        write_dataset(args.out_dir, f"fhd-run-{name}", args.owner, run_files(args.run),
                      subtitle=f"OOF and test probabilities of run {name}"[:80],
                      description=(f"Run {name} of the UGM team for SemEval-2025 Task 9: oof_<label>.npy (5647 x "
                                   "n_classes, dev order) and test_<label>.npy (997 x n_classes) float16 softmax "
                                   "probabilities in data/labels.json column order, config.json and oof_scores.json "
                                   "(HANDOVER section 5). Derived from the CC BY-NC-SA 4.0 task data; keep private."),
                      zip_it=not args.no_zip)
    else:
        write_dataset(args.out_dir, SLUG, args.owner, shared_files(),
                      subtitle="Shared code, folds and data for SemEval-2025 Task 9",
                      description=("Private team dataset for the UGM Advanced Deep Learning final project (SemEval-2025 "
                                   "Task 9, Food Hazard Detection): the fhd package, data/folds.csv, data/labels.json "
                                   "and the official incidents CSVs released by the task organisers under CC BY-NC-SA "
                                   "4.0. In a notebook: sys.path.insert(0, '/kaggle/input/fhd-shared'); import fhd. "
                                   "See MANIFEST.json for the commit."),
                      zip_it=not args.no_zip)


if __name__ == "__main__":
    main()
