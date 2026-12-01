"""Tests for scripts/final_eval.py. They use dev labels only (--dev-mock) and check that the sealed test labels are
never read without --final-run.

    python -I -m pytest tests/test_final_eval.py -q
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import fhd  # noqa: E402
import final_eval  # noqa: E402

HAVE_DATA = os.path.exists(os.path.join(ROOT, "data", "raw", "incidents_train.csv"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="data/raw/ missing (python -I scripts/download_data.py)")


@pytest.fixture
def sealed(monkeypatch):
    """Fail the test if anything asks for the test labels."""
    calls = []
    original = fhd.load_test

    def guarded(*args, **kwargs):
        if kwargs.get("with_labels") or (len(args) > 1 and args[1]):
            calls.append((args, kwargs))
            raise AssertionError("test labels were requested")
        return original(*args, **kwargs)

    monkeypatch.setattr(fhd, "load_test", guarded)
    return calls


def test_truth_is_sealed_without_final_run(sealed):
    with pytest.raises(SystemExit, match="Refusing"):
        final_eval.load_truth(final_run=False, dev_mock=False)
    assert sealed == []


def test_a_mode_is_required(sealed):
    with pytest.raises(SystemExit):
        final_eval.main(["--submission", "x.csv", "--system", "s"])
    assert sealed == []


@needs_data
def test_final_run_refuses_an_unfrozen_configuration(sealed, monkeypatch, tmp_path):
    monkeypatch.setattr(final_eval, "FREEZE_FILE", str(tmp_path / "final_config.json"))
    with pytest.raises(SystemExit, match="Not frozen"):
        final_eval.main(["--final-run", "--submission", "x.csv", "--system", "s", "--reason", "test"])
    assert sealed == []


@needs_data
def test_dev_mock_perfect_csv_against_majority(sealed, tmp_path):
    dev = fhd.load_dev()
    sub = tmp_path / "perfect.csv"
    dev[fhd.LABELS].to_csv(sub)  # index 0..5646 = dev order
    out = tmp_path / "scores.json"
    res = final_eval.main(["--dev-mock", "--submission", str(sub), "--system", "perfect", "--baseline", "majority",
                           "--n-boot", "20", "--n-perm", "20", "--n-jobs", "1", "--out", str(out)])
    assert res["ST1"]["score"] == pytest.approx(1.0) and res["ST2"]["score"] == pytest.approx(1.0)
    assert res["ST1"]["ci95"] == pytest.approx([1.0, 1.0])
    assert all(v == pytest.approx(1.0) for v in res["macro_f1"].values())
    vs = res["vs_baselines"]["majority"]
    for st in ("ST1", "ST2"):
        assert vs[st]["baseline_score"] < 0.2 and vs[st]["delta"] > 0.8
        assert vs[st]["p_value"] == pytest.approx(1 / 21)  # smallest possible with 20 permutations
    assert json.loads(out.read_text())["perfect"]["split"] == "dev (OOF rehearsal)"
    assert sealed == []


@needs_data
def test_dev_mock_reads_oof_arrays_and_matches_the_official_score(sealed, tmp_path):
    dev = fhd.load_dev()
    vocab = fhd.load_label_vocab()
    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    run.mkdir()
    for lab in fhd.LABELS:  # noisy one-hot: the true class wins for ~70% of the reports
        idx = fhd.encode(dev[lab], vocab[lab])
        p = rng.random((len(dev), len(vocab[lab]))).astype(np.float32) * 0.5
        keep = rng.random(len(dev)) < 0.7
        p[np.flatnonzero(keep), idx[keep]] = 1.0
        np.save(run / f"oof_{lab}.npy", p.astype(np.float16))
    res = final_eval.main(["--dev-mock", "--submission", str(run), "--system", "noisy", "--n-boot", "30",
                           "--n-perm", "10", "--n-jobs", "1", "--out", str(tmp_path / "s.json")])
    pred = final_eval.read_predictions(str(run), len(dev), dev_mock=True)
    expected = fhd.score_subtasks(dev, pred)
    assert res["ST1"]["score"] == pytest.approx(expected["ST1"])
    assert res["ST2"]["score"] == pytest.approx(expected["ST2"])
    for st in ("ST1", "ST2"):
        lo, hi = res[st]["ci95"]
        # a valid, non-degenerate interval; the percentile bootstrap of a macro-F1 over many rare classes is biased
        # upwards (resamples drop rare classes), so it need not contain the point estimate
        assert 0.0 <= lo < hi <= 1.0
    assert sealed == []


def test_append_log_inserts_into_the_test_table(monkeypatch, tmp_path):
    log = tmp_path / "LOG.md"
    log.write_text("# Experiment log\n\n## Runs\n\n| a |\n|---|\n| r1 |\n\n## Test-set evaluations\n\n"
                   "| Date | Who | System | Reason |\n|---|---|---|---|\n| d | w | s | r |\n\n## Later\n\ntext\n",
                   encoding="utf-8")
    monkeypatch.setattr(final_eval, "LOG_FILE", str(log))
    final_eval.append_log("| new | row | x | y |")
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[lines.index("| d | w | s | r |") + 1] == "| new | row | x | y |"
    assert lines[-1] == "text"
