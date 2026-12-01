"""Stage D (WS4): ensemble, hierarchy-consistent and metric-aware decoding, submission.

Everything is tuned on out-of-fold (OOF) predictions of the development set only
(HANDOVER section 4, Stage D; proposal Section 4.4.2). A run directory follows
HANDOVER section 5: ``oof_<label>.npy`` with shape (n_dev, n_classes) and
``test_<label>.npy`` with shape (n_test, n_classes), columns in the order of
``data/labels.json``. A run may provide only some of the four labels.

Decoding, per subtask
---------------------
ST2 (fine labels):    weighted soft voting -> post-hoc logit adjustment (tau, proposal Eq. 3.6)
ST1 (coarse labels):  weighted soft voting, mixed with the fine ensemble marginalised through
                      P(coarse | fine) (beta, proposal Eq. 3.8) -> logit adjustment (tau)
                      -> optional consistency override from a confident fine prediction (gamma)
LLM (optional):       the Stage C re-ranker replaces low-confidence fine predictions (delta)

Tuning is coordinate ascent on the official score: weights, then tau, beta, gamma, then the
LLM thresholds on the rows that have LLM output (fold 4). ``nested_cv`` re-runs the tuning
with one fold held out at a time to report an honest estimate of what the tuning gains.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import zipfile

import numpy as np
import pandas as pd

from .data import LABELS
from .metrics import official_score

SUBTASKS = {"ST1": ("hazard-category", "product-category"), "ST2": ("hazard", "product")}
FINE_OF = {"hazard-category": "hazard", "product-category": "product"}
WEIGHT_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
TAU_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
BETA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
GAMMA_GRID = (None, 0.5, 0.7, 0.9)
DELTA_GRID = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)
EPS = 1e-12


# ----------------------------------------------------------------------------- loading
def load_run(run_dir, vocab, n_dev=None, n_test=None):
    """Probabilities of one run: {label: {"oof": array, "test": array}} (parts that exist).
    Rows are renormalised to sum to 1. Unfinished folds (NaN or all-zero rows) are an error:
    merge partial runs first (WS2's ``merge_runs``)."""
    run = {}
    for lab in LABELS:
        entry = {}
        for part, n_rows in (("oof", n_dev), ("test", n_test)):
            path = os.path.join(run_dir, f"{part}_{lab}.npy")
            if not os.path.exists(path):
                continue
            arr = np.load(path).astype(np.float32)
            n_cls = len(vocab[lab])
            if arr.ndim != 2 or arr.shape[1] != n_cls or (n_rows is not None and arr.shape[0] != n_rows):
                raise ValueError(f"{path}: shape {arr.shape}, expected ({n_rows}, {n_cls})")
            sums = arr.sum(axis=1)
            if np.isnan(arr).any() or (sums <= 0).any():
                raise ValueError(f"{path}: NaN or all-zero rows (unfinished folds?); merge partial runs first")
            entry[part] = arr / sums[:, None]
        if entry:
            run[lab] = entry
    if not run:
        raise ValueError(f"{run_dir}: no oof_<label>.npy or test_<label>.npy files")
    return run


def file_digests(run_dir):
    """sha256 of every .npy file in a run directory (recorded when the config is frozen)."""
    out = {}
    for name in sorted(os.listdir(run_dir)):
        if name.endswith(".npy"):
            h = hashlib.sha256()
            with open(os.path.join(run_dir, name), "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[name] = h.hexdigest()
    return out


# ----------------------------------------------------------------------------- building blocks
def hierarchy_matrix(dev, vocab, coarse):
    """P(coarse | fine) estimated from dev labels, shape (n_fine, n_coarse). Deterministic links
    (product -> product-category) give one-hot rows; the hazard 'other' spreads over categories."""
    fine = FINE_OF[coarse]
    fi = {c: i for i, c in enumerate(vocab[fine])}
    ci = {c: i for i, c in enumerate(vocab[coarse])}
    m = np.zeros((len(fi), len(ci)), dtype=np.float32)
    for f, c in zip(dev[fine], dev[coarse]):
        if f in fi and c in ci:
            m[fi[f], ci[c]] += 1
    rows = m.sum(axis=1, keepdims=True)
    m = np.divide(m, rows, out=np.full_like(m, 1.0 / len(ci)), where=rows > 0)
    return m


def class_priors(dev, vocab, lab, alpha=1.0):
    """Smoothed class frequencies in vocabulary order (for logit adjustment)."""
    counts = dev[lab].value_counts()
    vec = np.array([counts.get(c, 0) for c in vocab[lab]], dtype=np.float64) + alpha
    return vec / vec.sum()


def decode(probs, priors, tau):
    """Post-hoc logit adjustment: argmax_c log p_c - tau * log prior_c (tau = 0 is plain argmax)."""
    if tau == 0:
        return probs.argmax(axis=1)
    return (np.log(probs + EPS) - tau * np.log(priors)[None, :]).argmax(axis=1)


class Context:
    """Label vocabularies, priors and hierarchy matrices estimated from (a subset of) dev."""

    def __init__(self, dev, vocab):
        self.vocab = vocab
        self.classes = {lab: np.array(vocab[lab], dtype=object) for lab in LABELS}
        self.priors = {lab: class_priors(dev, vocab, lab) for lab in LABELS}
        self.M = {c: hierarchy_matrix(dev, vocab, c) for c in FINE_OF}


def default_config(members):
    """Equal weights; tau 0; coarse labels from the coarse heads only (beta 1) when they exist."""
    weights = {lab: {name: 1.0 for name, run in members.items() if lab in run} for lab in LABELS}
    weights = {lab: w for lab, w in weights.items() if w}
    for fine in FINE_OF.values():
        if fine not in weights:
            raise ValueError(f"no member provides '{fine}' probabilities; fine labels are required")
    return {"weights": weights,
            "tau": {lab: 0.0 for lab in LABELS},
            "beta": {c: (1.0 if c in weights else 0.0) for c in FINE_OF},
            "gamma": {c: None for c in FINE_OF},
            "llm": None}


def combine(members, lab, weights, part):
    """Weighted soft voting of the members that provide `lab` (proposal Eq. 3.12)."""
    total, wsum = None, 0.0
    for name, w in weights.items():
        if w <= 0:
            continue
        arr = members[name][lab][part]
        total = arr * w if total is None else total + arr * w
        wsum += w
    if total is None:
        raise ValueError(f"all weights for '{lab}' are zero")
    return total / wsum


def decode_all(P, cfg, ctx):
    """Indices for the four labels from ensemble probabilities P = {label: probs}."""
    out = {fine: decode(P[fine], ctx.priors[fine], cfg["tau"][fine]) for fine in FINE_OF.values()}
    for coarse, fine in FINE_OF.items():
        from_fine = P[fine] @ ctx.M[coarse]
        if coarse in P:
            beta = cfg["beta"][coarse]
            pc = beta * P[coarse] + (1.0 - beta) * from_fine
        else:
            pc = from_fine
        idx = decode(pc, ctx.priors[coarse], cfg["tau"][coarse])
        gamma = cfg["gamma"][coarse]
        if gamma is not None:
            implied = ctx.M[coarse][out[fine]].argmax(axis=1)
            idx = np.where(P[fine].max(axis=1) >= gamma, implied, idx)
        out[coarse] = idx
    return out


def predict(members, cfg, ctx, part, llm=None):
    """Label strings {label: object array} and the ensemble probabilities for 'oof' or 'test'."""
    P = {lab: combine(members, lab, w, part) for lab, w in cfg["weights"].items()}
    idx = decode_all(P, cfg, ctx)
    pred = {lab: ctx.classes[lab][idx[lab]] for lab in LABELS}
    if llm is not None and cfg.get("llm"):
        pred = apply_llm(pred, P, llm, cfg["llm"], ctx)
    return pred, P


# ----------------------------------------------------------------------------- Stage C merge
def align_llm(llm_df, keys):
    """Map an LLM prediction file (columns split, idx, hazard_llm, product_llm and an
    in-candidates flag) onto row positions. `keys` lists (split, idx) per row position."""
    pos = {(str(s), int(i)): k for k, (s, i) in enumerate(keys)}
    df = llm_df.copy()
    df["pos"] = [pos.get((str(s), int(i)), -1) for s, i in zip(df["split"], df["idx"])]
    missing = int((df["pos"] < 0).sum())
    if missing:
        raise ValueError(f"{missing} LLM rows do not match any report (check split/idx)")
    for lab in ("hazard", "product"):
        flag = f"{lab}_in_candidates"
        if flag in df:
            df[f"{lab}_ok"] = df[flag].astype(bool)
        elif "in_candidates" in df:
            df[f"{lab}_ok"] = df["in_candidates"].astype(bool)
        else:
            df[f"{lab}_ok"] = True
    return df.set_index("pos")


def apply_llm(pred, P, llm, llm_cfg, ctx):
    """Replace fine predictions where the ensemble is unsure (max probability < delta).
    Hazards must be known labels; products may be new strings if allow_new_products."""
    pred = {lab: arr.copy() for lab, arr in pred.items()}
    known = {lab: set(ctx.vocab[lab]) for lab in ("hazard", "product")}
    for lab in ("hazard", "product"):
        delta = llm_cfg["delta"][lab]
        if delta <= 0:
            continue
        conf = P[lab].max(axis=1)
        for pos, row in llm.iterrows():
            value = row.get(f"{lab}_llm")
            if not isinstance(value, str) or not value.strip() or conf[pos] >= delta:
                continue
            is_known = value in known[lab]
            if is_known and llm_cfg["require_in_candidates"] and not row[f"{lab}_ok"]:
                continue
            if not is_known and (lab == "hazard" or not llm_cfg["allow_new_products"]):
                continue
            pred[lab][pos] = value
    return pred  # coarse labels stay as decoded: ST1 is scored separately from ST2


# ----------------------------------------------------------------------------- tuning
def _score(truth, st, pred, rows):
    h, p = SUBTASKS[st]
    return official_score(truth[h][rows], truth[p][rows], pred[h][rows], pred[p][rows])[0]


def _grid(cfg, setter, getter, values, objective):
    """Try each value; keep the current one unless another is strictly better."""
    current = getter()
    best_v, best_s = current, objective()
    for v in values:
        if v == current:
            continue
        setter(v)
        s = objective()
        if s > best_s + 1e-6:
            best_v, best_s = v, s
        setter(current)
    setter(best_v)
    return best_v, best_s


def tune(members, dev, vocab, rows=None, llm=None, log=print, subtasks=("ST1", "ST2")):
    """Tune weights, tau, beta, gamma (and LLM thresholds) on OOF rows `rows` of dev.
    Only the subtasks in `subtasks` are tuned; the others keep the equal-weight defaults
    (use ``choose_subtasks(nested_cv(...))`` to drop subtasks whose tuning does not generalise).
    Returns the config dict, including a trace of OOF scores after each step."""
    rows = np.arange(len(dev)) if rows is None else np.asarray(rows)
    subtasks = tuple(subtasks)
    ctx = Context(dev.iloc[rows], vocab)
    truth = {lab: dev[lab].to_numpy(dtype=object) for lab in LABELS}
    cfg = default_config(members)

    def scores():
        pred, _ = predict(members, cfg, ctx, "oof")
        return {st: _score(truth, st, pred, rows) for st in SUBTASKS}

    trace = []

    def record(step):
        s = scores()
        trace.append({"step": step, "ST1": round(s["ST1"], 4), "ST2": round(s["ST2"], 4)})
        log(f"  {step:<26s} OOF ST1 {s['ST1']:.4f}   ST2 {s['ST2']:.4f}")

    record("equal-weight ensemble")
    order = [st for st in ("ST2", "ST1") if st in subtasks]  # fine labels first
    for _ in range(2):  # coordinate ascent over member weights
        for st in order:
            for lab in SUBTASKS[st]:
                w = cfg["weights"].get(lab, {})
                if len(w) < 2:
                    continue
                for name in list(w):
                    def setter(v, lab=lab, name=name):
                        cfg["weights"][lab][name] = v
                    if sum(x for n, x in w.items() if n != name) <= 0:
                        values = [v for v in WEIGHT_GRID if v > 0]
                    else:
                        values = WEIGHT_GRID
                    _grid(cfg, setter, lambda lab=lab, name=name: cfg["weights"][lab][name], values,
                          lambda st=st: scores()[st])
    record("tuned weights")
    for st in order:
        for lab in SUBTASKS[st]:
            _grid(cfg, lambda v, lab=lab: cfg["tau"].__setitem__(lab, v), lambda lab=lab: cfg["tau"][lab],
                  TAU_GRID, lambda st=st: scores()[st])
    record("+ logit adjustment")
    if "ST1" in subtasks:
        for coarse in FINE_OF:
            if coarse in cfg["weights"]:
                _grid(cfg, lambda v, c=coarse: cfg["beta"].__setitem__(c, v), lambda c=coarse: cfg["beta"][c],
                      BETA_GRID, lambda: scores()["ST1"])
    record("+ coarse-fine mixing")
    if "ST1" in subtasks:
        for coarse in FINE_OF:
            _grid(cfg, lambda v, c=coarse: cfg["gamma"].__setitem__(c, v), lambda c=coarse: cfg["gamma"][c],
                  GAMMA_GRID, lambda: scores()["ST1"])
    record("+ consistency override")

    if llm is not None:
        llm_rows = np.intersect1d(np.asarray(llm.index, dtype=int), rows)
        if len(llm_rows) == 0:
            log("  (LLM file has no rows inside the tuning rows; skipped)")
        else:
            cfg["llm"] = {"delta": {"hazard": 0.0, "product": 0.0}, "require_in_candidates": True,
                          "allow_new_products": False}

            def st2_llm_rows():
                pred, _ = predict(members, cfg, ctx, "oof", llm=llm)
                return _score(truth, "ST2", pred, llm_rows)

            before = st2_llm_rows()
            for lab in ("hazard", "product"):
                _grid(cfg, lambda v, lab=lab: cfg["llm"]["delta"].__setitem__(lab, v),
                      lambda lab=lab: cfg["llm"]["delta"][lab], DELTA_GRID, st2_llm_rows)
            for key in ("require_in_candidates", "allow_new_products"):
                _grid(cfg, lambda v, k=key: cfg["llm"].__setitem__(k, v), lambda k=key: cfg["llm"][k],
                      (True, False), st2_llm_rows)
            after = st2_llm_rows()
            trace.append({"step": "+ LLM re-ranker (LLM rows only)", "rows": int(len(llm_rows)),
                          "ST2_before": round(before, 4), "ST2_after": round(after, 4)})
            log(f"  + LLM re-ranker on {len(llm_rows)} rows: ST2 {before:.4f} -> {after:.4f}")
            if after <= before + 1e-6:
                cfg["llm"] = None
                log("  (the LLM did not help on its rows; it stays off)")
    cfg["trace"] = trace
    cfg["tuned_subtasks"] = list(subtasks)
    return cfg


def choose_subtasks(nested, min_gain=0.0):
    """Subtasks whose tuning improved the held-out folds on average in `nested_cv`."""
    m = nested["mean"]
    return tuple(st for st in SUBTASKS if m[f"{st}_tuned"] - m[f"{st}_equal"] > min_gain)


def nested_cv(members, dev, vocab, log=print):
    """Honest estimate of the tuning gain: tune on four folds, score the fifth (LLM excluded)."""
    truth = {lab: dev[lab].to_numpy(dtype=object) for lab in LABELS}
    per_fold = []
    for k in sorted(dev["fold"].unique()):
        tune_rows = np.where(dev["fold"].to_numpy() != k)[0]
        held = np.where(dev["fold"].to_numpy() == k)[0]
        cfg = tune(members, dev, vocab, rows=tune_rows, log=lambda *a: None)
        ctx = Context(dev.iloc[tune_rows], vocab)
        tuned, _ = predict(members, cfg, ctx, "oof")
        plain, _ = predict(members, default_config(members), ctx, "oof")
        row = {"fold": int(k)}
        for st in SUBTASKS:
            row[f"{st}_equal"] = round(_score(truth, st, plain, held), 4)
            row[f"{st}_tuned"] = round(_score(truth, st, tuned, held), 4)
        per_fold.append(row)
        log(f"  fold {k}: ST1 {row['ST1_equal']:.4f} -> {row['ST1_tuned']:.4f}   "
            f"ST2 {row['ST2_equal']:.4f} -> {row['ST2_tuned']:.4f}")
    df = pd.DataFrame(per_fold)
    summary = {c: round(float(df[c].mean()), 4) for c in df.columns if c != "fold"}
    return {"per_fold": per_fold, "mean": summary}


def member_report(members, dev, vocab):
    """Per-member OOF quality: macro-F1 per label and the official score per subtask."""
    from sklearn.metrics import f1_score
    ctx = Context(dev, vocab)
    truth = {lab: dev[lab].to_numpy(dtype=object) for lab in LABELS}
    rows = np.arange(len(dev))
    report = {}
    for name, run in members.items():
        entry = {}
        pred = {}
        for lab in LABELS:
            if lab in run and "oof" in run[lab]:
                pred[lab] = ctx.classes[lab][run[lab]["oof"].argmax(axis=1)]
                entry[f"F1_{lab}"] = round(f1_score(truth[lab], pred[lab], average="macro"), 4)
        for st, (h, p) in SUBTASKS.items():
            if h in pred and p in pred:
                entry[st] = round(_score(truth, st, pred, rows), 4)
        report[name] = entry
    return report


# ----------------------------------------------------------------------------- freeze and submit
def git_head(repo_dir):
    try:
        return subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def freeze_config(cfg, run_dirs, out_path, repo_dir, force=False, extra=None):
    """Write the tuned config with provenance (time, git commit, sha256 of every run file).
    Refuses to overwrite an existing frozen config unless force=True."""
    if os.path.exists(out_path) and not force:
        raise FileExistsError(f"{out_path} exists: a frozen config must not be re-tuned (use force deliberately)")
    payload = dict(cfg)
    payload["frozen"] = {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_head(repo_dir),
        "runs": {name: {"dir": d, "sha256": file_digests(d)} for name, d in run_dirs.items()},
    }
    if extra:
        payload.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    return payload


def check_digests(frozen, run_dirs):
    """Fail if a run's test files changed after the config was frozen."""
    for name, d in run_dirs.items():
        expected = frozen["runs"][name]["sha256"]
        now = file_digests(d)
        changed = [f for f in expected if f.startswith("test_") and now.get(f) != expected[f]]
        if changed:
            raise ValueError(f"run '{name}': {changed} changed since the config was frozen")


def write_submission(pred, test_idx, out_dir):
    """CodaLab format: submission.csv (index = test idx, the four label columns) zipped as submission.zip."""
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame({lab: pred[lab] for lab in LABELS}, index=pd.Index(test_idx))
    csv_path = os.path.join(out_dir, "submission.csv")
    df.to_csv(csv_path)
    zip_path = os.path.join(out_dir, "submission.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "submission.csv")
    return csv_path, zip_path
