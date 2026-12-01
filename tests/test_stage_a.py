"""Tests for fhd/stage_a.py (Stage A multi-task encoders).

Run from the repository root:  python -I -m pytest tests/test_stage_a.py -q   (a few minutes on a laptop CPU)
Everything runs on CPU: the end-to-end tests use a tiny randomly initialised DeBERTa-v2 built from a config and a
word-level tokenizer built in memory. Tests that need the official CSVs skip when data/raw/ is missing; the test of
the parallel fold workers needs hf-internal-testing/tiny-random-DebertaV2Model (27 MB) in the Hugging Face cache
and skips otherwise.
"""
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from fhd import LABELS, load_label_vocab, score_subtasks  # noqa: E402
from fhd import stage_a as sa  # noqa: E402

HAS_RAW = os.path.isfile(os.path.join(ROOT, "data", "raw", "incidents_train.csv"))
needs_raw = pytest.mark.skipif(not HAS_RAW, reason="data/raw/ CSVs not downloaded (scripts/download_data.py)")
N_CLASSES = [10, 22, 128, 1068]


def _rand(n=64, c=7, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, c, generator=g) * scale, torch.randint(0, c, (n,), generator=g)


# ---------------------------------------------------------------------------------------------------- losses

def test_cross_entropy_matches_torch():
    logits, target = _rand()
    assert torch.allclose(sa.cross_entropy(logits, target), F.cross_entropy(logits, target))


def test_logit_adjusted_ce_matches_equation_3_5():
    logits, target = _rand()
    log_prior = torch.log_softmax(torch.randn(7), 0)
    tau = 0.7
    adj = logits + tau * log_prior
    manual = -(adj.gather(1, target[:, None]).squeeze(1) - torch.logsumexp(adj, 1)).mean()
    assert torch.allclose(sa.logit_adjusted_ce(logits, target, log_prior, tau), manual, atol=1e-6)


def test_logit_adjusted_ce_special_cases():
    logits, target = _rand()
    ce = F.cross_entropy(logits, target)
    uniform = torch.full((7,), 1 / 7).log()
    skewed = torch.log_softmax(torch.randn(7) * 2, 0)
    assert torch.allclose(sa.logit_adjusted_ce(logits, target, uniform, 1.0), ce, atol=1e-6)  # uniform prior = CE
    assert torch.allclose(sa.logit_adjusted_ce(logits, target, skewed, 0.0), ce, atol=1e-6)   # tau = 0 = CE
    # With zero logits and tau = 1 the loss of a report of class c is -log(pi_c): rare classes cost more.
    prior = torch.tensor([0.7, 0.2, 0.1])
    for c in range(3):
        loss = sa.logit_adjusted_ce(torch.zeros(1, 3), torch.tensor([c]), prior.log(), 1.0)
        assert torch.isclose(loss, -prior[c].log(), atol=1e-6)


def test_focal_loss_matches_equation_3_4():
    logits, target = _rand()
    weight = torch.rand(7) + 0.1
    p = torch.softmax(logits, 1).gather(1, target[:, None]).squeeze(1)
    for gamma in (0.0, 1.0, 2.0):
        manual = (-weight[target] * (1 - p) ** gamma * p.log()).mean()
        assert torch.allclose(sa.focal_loss(logits, target, gamma, weight), manual, atol=1e-6)
    assert torch.allclose(sa.focal_loss(logits, target, 0.0, None), F.cross_entropy(logits, target), atol=1e-6)
    assert sa.focal_loss(logits, target, 2.0) < F.cross_entropy(logits, target)   # easy reports are down-weighted


def test_losses_finite_for_fp16_and_extreme_logits():
    logits, target = _rand(scale=300.0)
    log_prior = torch.log_softmax(torch.randn(7), 0)
    for lg in (logits, logits.half()):
        lg = lg.clone().requires_grad_(True)
        losses = [sa.cross_entropy(lg, target), sa.logit_adjusted_ce(lg, target, log_prior, 1.0),
                  sa.focal_loss(lg, target, 2.0, torch.rand(7))]
        for loss in losses:
            assert loss.dtype == torch.float32 and torch.isfinite(loss)
            (grad,) = torch.autograd.grad(loss, lg)
            assert torch.isfinite(grad).all()


def test_class_priors_with_smoothing():
    counts = np.array([5, 0, 3])
    np.testing.assert_allclose(sa.class_priors(counts, 1.0), [6 / 11, 1 / 11, 4 / 11])
    np.testing.assert_allclose(sa.class_priors(counts, 0.0), [5 / 8, 0, 3 / 8])
    assert np.isclose(sa.class_priors(np.array([1, 2, 3, 0]), 0.5).sum(), 1.0)


def test_effective_number_weights():
    counts = np.array([1000, 10, 1, 0])
    beta = 0.999
    raw = sa.effective_number_weights(counts, beta, norm="none")
    np.testing.assert_allclose(raw[:3], (1 - beta) / (1 - beta ** counts[:3]))
    assert raw[3] == 0 and raw[0] < raw[1] < raw[2]
    by_samples = sa.effective_number_weights(counts, beta, "samples")
    by_classes = sa.effective_number_weights(counts, beta, "classes")
    assert np.isclose((by_samples * counts).sum(), counts.sum())        # mean weight over reports = 1
    assert np.isclose(by_classes.sum(), 3)                              # Cui et al.: sum over present classes
    np.testing.assert_allclose(by_samples[:3] / by_samples[0], raw[:3] / raw[0])
    np.testing.assert_allclose(sa.effective_number_weights(counts, 0.0, "none")[:3], 1.0)  # beta = 0: no reweighting


def test_multitask_loss_is_weighted_sum_of_head_losses():
    rng = np.random.default_rng(0)
    n_classes = [3, 4, 5, 6]
    train_y = [rng.integers(0, n, 40) for n in n_classes]
    logits = [torch.randn(8, n) for n in n_classes]
    targets = [torch.randint(0, n, (8,)) for n in n_classes]
    for kind in sa.LOSSES:
        crit = sa.MultiTaskLoss(kind, train_y, n_classes, "cpu", tau=0.5, gamma=1.0, cb_beta=0.99)
        total, parts = crit(logits, targets)
        assert torch.allclose(total, sum(parts))
        for t, n in enumerate(n_classes):
            counts = sa.class_counts(train_y[t], n)
            if kind == "la":
                lp = torch.tensor(np.log(sa.class_priors(counts, 1.0)), dtype=torch.float32)
                expected = sa.logit_adjusted_ce(logits[t], targets[t], lp, 0.5)
            elif kind == "focal":
                w = torch.tensor(sa.effective_number_weights(counts, 0.99, "samples"), dtype=torch.float32)
                expected = sa.focal_loss(logits[t], targets[t], 1.0, w)
            else:
                expected = F.cross_entropy(logits[t], targets[t])
            assert torch.allclose(parts[t], expected, atol=1e-6)
    only_first = sa.MultiTaskLoss("ce", train_y, n_classes, "cpu", task_weights=(1, 0, 0, 0))
    total, parts = only_first(logits, targets)
    assert torch.allclose(total, parts[0])


# ---------------------------------------------------------------------------------------------------- model, input

def _tiny_backbone(vocab_size=64, seed=0):
    from transformers import AutoModel, DebertaV2Config
    config = DebertaV2Config(vocab_size=vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=32, max_position_embeddings=64, relative_attention=True,
                             pos_att_type=["p2c", "c2p"], position_biased_input=False, type_vocab_size=0)
    torch.manual_seed(seed)
    return AutoModel.from_config(config)


def _word_tokenizer(texts, size=3000):
    """Word-level tokenizer with [CLS] A [SEP] B [SEP] pairs, built in memory (no download)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    counts = Counter(w for t in texts for w in str(t).lower().split())
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for word, _ in counts.most_common(size):
        vocab.setdefault(word, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]")


def test_collate_pads_right_to_a_multiple_of_8():
    ids, mask = sa.collate([np.array([5, 6, 7]), np.array([5] * 10)], pad_id=0)
    assert ids.shape == (2, 16) and mask.shape == (2, 16)
    assert mask.sum(1).tolist() == [3, 10] and ids[0, 3:].eq(0).all()
    ids, _ = sa.collate([np.array([5, 6, 7])], pad_id=9, multiple=0)
    assert ids.tolist() == [[5, 6, 7]]


def test_model_head_shapes_and_mean_pooling_ignores_padding():
    model = sa.MultiTaskEncoder(_tiny_backbone(), N_CLASSES, pooling="mean", dropout=0.1).eval()
    seqs = [np.array([2, 5, 6, 7, 8, 3]), np.array([2, 9, 3])]
    out = model(*sa.collate(seqs, pad_id=0))
    assert [tuple(o.shape) for o in out] == [(2, n) for n in N_CLASSES]
    alone = model(*sa.collate(seqs[1:], pad_id=0, multiple=0))
    for padded, unpadded in zip(out, alone):
        assert torch.allclose(padded[1], unpadded[0], atol=1e-5)
    cls_model = sa.MultiTaskEncoder(_tiny_backbone(), N_CLASSES, pooling="cls").eval()
    assert [tuple(o.shape) for o in cls_model(*sa.collate(seqs, 0))] == [(2, n) for n in N_CLASSES]


def test_fallback_input_is_title_separator_first_400_words():
    text = " ".join(f"w{i}" for i in range(1000))
    tok = _word_tokenizer(["recall of peanut butter", text])
    df = pd.DataFrame({"title": ["Recall of peanut butter"], "text": [text]})
    tokens = tok.convert_ids_to_tokens(sa.encode_reports(df, tok, max_len=10_000)[0].tolist())
    assert tokens[:6] == ["[CLS]", "recall", "of", "peanut", "butter", "[SEP]"]
    assert tokens[6:-1] == [f"w{i}" for i in range(400)] and tokens[-1] == "[SEP]"
    short = tok.convert_ids_to_tokens(sa.encode_reports(df, tok, max_len=16)[0].tolist())
    assert len(short) == 16 and short[:6] == tokens[:6] and short[-1] == "[SEP]"


def test_build_input_outputs_are_adapted():
    tok = _word_tokenizer(["title words context words"])
    expected_pair = tok("title words", "context words")["input_ids"]
    variants = {
        "string": lambda ti, te, tk, max_len=512: f"{ti} [SEP] {te}",
        "pair": lambda ti, te, tk, max_len=512: (ti, te),
        "encoding": lambda ti, te, tk, max_len=512: tk(ti, te, truncation=True, max_length=max_len),
        "ids": lambda ti, te, tk, max_len=512: tk(ti, te)["input_ids"],
        "batched": lambda ti, te, tk, max_len=512: {"input_ids": torch.tensor([tk(ti, te)["input_ids"]])},
    }
    df = pd.DataFrame({"title": ["title words"], "text": ["context words"]})
    for name, builder in variants.items():
        ids = sa.encode_reports(df, tok, max_len=64, builder=builder)[0].tolist()
        assert ids == expected_pair, name
    too_long = lambda ti, te, tk, max_len=512: list(range(2, 2 + 2 * max_len)) + [3]
    ids = sa.encode_reports(df, tok, max_len=8, builder=too_long)[0].tolist()
    assert len(ids) == 8 and ids[-1] == 3


def test_get_input_builder_fallback_mode():
    assert sa.get_input_builder("fallback") == ("fallback", None, None)


def test_run_config_validation():
    assert sa.RunConfig(batch=8, grad_acc=2).effective_batch == 16
    for bad in ({"loss": "bce"}, {"folds": (0, 5)}, {"folds": (1, 1)}, {"pooling": "max"}, {"input": "x"}):
        with pytest.raises(ValueError):
            sa.RunConfig(**bad)


# ---------------------------------------------------------------------------------------------------- merge_runs

def _fake_meta(fold, **overrides):
    cfg = sa.RunConfig(run_name="T1-fake-la", model="fake/model").to_dict()
    meta = {"fold": fold, "run_name": "T1-fake-la", "config": cfg, "input_builder": "fallback",
            "input_builder_hash": None, "max_len_effective": 512, "env": {}, "best_epoch": 1, "best_score": 0.4,
            "scores": {"ST1": 0.5, "ST2": 0.3, "score": 0.4}, "epochs_run": 1, "time_limited": False,
            "minutes": 1.0}
    for key, value in overrides.items():
        if key in cfg:
            meta["config"][key] = value
        else:
            meta[key] = value
    return meta


def _fake_run(base, folds, fold_of_row, rng, store, **overrides):
    """Write fake finished folds with the real on-disk format; store[k] keeps the float16 arrays written."""
    run_dir = os.path.join(str(base), "T1-fake-la")
    for k in folds:
        rows = np.flatnonzero(fold_of_row == k)
        oof = [rng.dirichlet(np.ones(n), size=len(rows)).astype(np.float16) for n in N_CLASSES]
        test = [rng.dirichlet(np.ones(n), size=997).astype(np.float16) for n in N_CLASSES]
        store[k] = (oof, test)
        sa.save_fold(sa.fold_dir_of(run_dir, k), rows, oof, test, _fake_meta(k, **overrides))
    return run_dir


@pytest.fixture(scope="module")
def fold_of_row():
    return pd.read_csv(os.path.join(ROOT, "data", "folds.csv"))["fold"].to_numpy()


@needs_raw
def test_merge_runs_combines_two_partial_runs(tmp_path, fold_of_row):
    rng, store = np.random.default_rng(0), {}
    _fake_run(tmp_path / "account1", [0, 1, 2], fold_of_row, rng, store)
    _fake_run(tmp_path / "account2", [3, 4], fold_of_row, rng, store)
    scores = sa.merge_runs([str(tmp_path / "account1"), str(tmp_path / "account2")], str(tmp_path / "merged"))
    run_dir = tmp_path / "merged" / "T1-fake-la"
    oof_full = []
    for t, label in enumerate(LABELS):
        oof = np.load(run_dir / f"oof_{label}.npy")
        test = np.load(run_dir / f"test_{label}.npy")
        assert oof.shape == (5647, N_CLASSES[t]) and oof.dtype == np.float16
        assert test.shape == (997, N_CLASSES[t]) and test.dtype == np.float16
        for k in range(5):
            np.testing.assert_array_equal(oof[fold_of_row == k], store[k][0][t])   # rows in dev order
        mean = np.mean([store[k][1][t].astype(np.float32) for k in range(5)], axis=0)
        np.testing.assert_allclose(test.astype(np.float32), mean, atol=1e-3)
        oof_full.append(oof)
    assert scores["complete"] and scores["n_rows"] == 5647 and scores["folds_done"] == [0, 1, 2, 3, 4]
    on_disk = json.loads((run_dir / "oof_scores.json").read_text(encoding="utf-8"))
    import fhd
    expected = score_subtasks(fhd.load_dev(), sa.decode(oof_full, load_label_vocab()))
    for key, value in expected.items():
        assert np.isclose(on_disk[key], value)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["folds"] == [0, 1, 2, 3, 4] and config["model"] == "fake/model" and config["complete"]
    assert sorted(os.listdir(run_dir / "folds")) == [f"fold{k}" for k in range(5)]


@needs_raw
def test_merge_runs_partial_duplicates_and_mismatches(tmp_path, fold_of_row):
    rng, store = np.random.default_rng(1), {}
    _fake_run(tmp_path / "a", [0, 1, 2], fold_of_row, rng, store, time_limited=True)
    scores = sa.merge_runs([str(tmp_path / "a")], str(tmp_path / "partial"))
    run_dir = tmp_path / "partial" / "T1-fake-la"
    assert not scores["complete"] and scores["n_rows"] == int(np.isin(fold_of_row, [0, 1, 2]).sum())
    assert "note" in scores
    # Partial run-level arrays: zero rows for the missing folds (Stage C skips them), test = mean of folds 0-2.
    oof = np.load(run_dir / "oof_hazard.npy")
    assert oof.shape == (5647, 128)
    assert (oof[np.isin(fold_of_row, [3, 4])] == 0).all() and (oof[fold_of_row == 0] == store[0][0][2]).all()
    test = np.load(run_dir / "test_hazard.npy").astype(np.float32)
    np.testing.assert_allclose(test, np.mean([store[k][1][2].astype(np.float32) for k in range(3)], 0), atol=1e-3)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["complete"] is False and config["test_mean_over_folds"] == [0, 1, 2] and "warning" in config
    # A complete copy of fold 2 beats the time-limited one, whatever the order of the inputs.
    store_b = {}
    _fake_run(tmp_path / "b", [2, 3, 4], fold_of_row, rng, store_b)
    sa.merge_runs([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "full"))
    oof = np.load(tmp_path / "full" / "T1-fake-la" / "oof_product.npy")
    np.testing.assert_array_equal(oof[fold_of_row == 2], store_b[2][0][3])
    # Folds trained with another backbone are refused unless allow_mismatch=True.
    _fake_run(tmp_path / "c", [3, 4], fold_of_row, rng, {}, model="other/model")
    with pytest.raises(ValueError, match="model"):
        sa.merge_runs([str(tmp_path / "a"), str(tmp_path / "c")], str(tmp_path / "bad"))
    assert sa.merge_runs([str(tmp_path / "a"), str(tmp_path / "c")], str(tmp_path / "forced"),
                         allow_mismatch=True)["folds_done"] == [0, 1, 2, 3, 4]


@needs_raw
def test_finalize_rejects_rows_of_the_wrong_fold(tmp_path, fold_of_row):
    run_dir = _fake_run(tmp_path, [0], fold_of_row, np.random.default_rng(2), {})
    np.save(os.path.join(sa.fold_dir_of(run_dir, 0), "oof_rows.npy"),
            np.flatnonzero(fold_of_row == 1).astype(np.int32))
    with pytest.raises(ValueError, match="oof_rows"):
        sa.merge_runs([str(tmp_path)], str(tmp_path / "out"))


# ---------------------------------------------------------------------------------------------------- end to end

@pytest.fixture(scope="module")
def tiny_setup():
    import fhd
    dev = fhd.load_dev()
    tok = _word_tokenizer(dev["title"].tolist(), size=2000)
    return tok, (lambda: _tiny_backbone(vocab_size=len(tok)))


def _cfg(**kw):
    base = dict(run_name="E2E-tiny-la", model="tiny/test", loss="la", max_len=24, epochs=2, batch=8, grad_acc=2,
                train_limit=32, eval_batch=128, log_every=0, time_budget_h=None, input="fallback", seed=7)
    base.update(kw)
    return sa.RunConfig(**base)


def _arrays(run_dir):
    return {f"{p}_{label}": np.load(os.path.join(run_dir, f"{p}_{label}.npy"))
            for p in ("oof", "test") for label in LABELS}


@needs_raw
def test_run_end_to_end_split_resume_and_merge_match_one_full_run(tmp_path, tiny_setup):
    tok, make = tiny_setup
    full = sa.run(_cfg(), out_dir=str(tmp_path / "full"), tokenizer=tok, make_backbone=make)
    assert full["complete"] and full["folds_done"] == [0, 1, 2, 3, 4]
    reference = _arrays(full["run_dir"])
    for t, label in enumerate(LABELS):
        assert reference[f"oof_{label}"].shape == (5647, N_CLASSES[t])
        assert reference[f"test_{label}"].shape == (997, N_CLASSES[t])
        assert reference[f"oof_{label}"].dtype == np.float16
        assert np.allclose(reference[f"oof_{label}"].astype(np.float32).sum(1), 1.0, atol=0.02)
    scores = json.loads(open(os.path.join(full["run_dir"], "oof_scores.json"), encoding="utf-8").read())
    assert {"ST1", "ST2", "ST1_hazard_f1", "ST1_product_f1", "ST2_hazard_f1", "ST2_product_f1"} <= set(scores)
    meta = json.loads(open(os.path.join(full["run_dir"], "folds", "fold0", "meta.json"), encoding="utf-8").read())
    assert meta["n_train"] == 32 and meta["epochs_run"] == 2 and len(meta["history"]) == 2

    # Two "accounts": folds 0-2 and 3-4, merged afterwards.
    part_a = sa.run(_cfg(folds=(0, 1, 2)), out_dir=str(tmp_path / "a"), tokenizer=tok, make_backbone=make)
    part_b = sa.run(_cfg(folds=(3, 4)), out_dir=str(tmp_path / "b"), tokenizer=tok, make_backbone=make)
    assert not part_a["complete"] and part_a["folds_done"] == [0, 1, 2]
    merged = sa.merge_runs([part_a["run_dir"], part_b["run_dir"]], str(tmp_path / "merged"))
    assert merged["complete"] and np.isclose(merged["ST2"], scores["ST2"])
    for key, value in _arrays(os.path.join(str(tmp_path / "merged"), "E2E-tiny-la")).items():
        np.testing.assert_array_equal(value, reference[key], err_msg=key)

    # Resume in the same folder: folds 0-2 are skipped, 3-4 trained, result identical.
    stamp = os.path.getmtime(os.path.join(part_a["run_dir"], "folds", "fold0", "meta.json"))
    resumed = sa.run(_cfg(), out_dir=str(tmp_path / "a"), tokenizer=tok, make_backbone=make)
    assert resumed["complete"]
    assert os.path.getmtime(os.path.join(part_a["run_dir"], "folds", "fold0", "meta.json")) == stamp
    for key, value in _arrays(resumed["run_dir"]).items():
        np.testing.assert_array_equal(value, reference[key], err_msg=key)

    # A new session that imports another account's folds through `previous`.
    imported = sa.run(_cfg(folds=(0, 1, 2)), out_dir=str(tmp_path / "c"), previous=[part_b["run_dir"]],
                      tokenizer=tok, make_backbone=make)
    assert imported["complete"]
    for key, value in _arrays(imported["run_dir"]).items():
        np.testing.assert_array_equal(value, reference[key], err_msg=key)

    # Training new folds with another loss next to finished "la" folds is refused.
    with pytest.raises(ValueError, match="loss"):
        sa.run(_cfg(folds=(0, 1, 2), loss="ce"), out_dir=str(tmp_path / "d"), previous=[part_b["run_dir"]],
               tokenizer=tok, make_backbone=make)


@needs_raw
@pytest.mark.parametrize("loss", ["focal", "ce"])
def test_run_other_losses_one_fold(tmp_path, tiny_setup, loss):
    tok, make = tiny_setup
    res = sa.run(_cfg(run_name=f"E2E-tiny-{loss}", loss=loss, folds=(1,), epochs=1, train_limit=16),
                 out_dir=str(tmp_path), tokenizer=tok, make_backbone=make)
    meta = json.loads(open(os.path.join(res["run_dir"], "folds", "fold1", "meta.json"), encoding="utf-8").read())
    assert meta["config"]["loss"] == loss and np.isfinite(meta["history"][0]["train_loss"])
    assert np.load(os.path.join(res["run_dir"], "folds", "fold1", "fold_test_product.npy")).shape == (997, 1068)


@needs_raw
def test_time_budget_stops_epochs_and_folds(tmp_path, tiny_setup):
    tok, make = tiny_setup
    res = sa.run(_cfg(folds=(0, 1), epochs=3, time_budget_h=1e-9), out_dir=str(tmp_path), tokenizer=tok,
                 make_backbone=make)
    assert res["folds_done"] == [0]                       # fold 1 is not started
    meta = json.loads(open(os.path.join(res["run_dir"], "folds", "fold0", "meta.json"), encoding="utf-8").read())
    assert meta["time_limited"] and meta["epochs_run"] == 1


def _hub_model_cached(repo_id):
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(repo_id, "config.json"), str)
    except Exception:
        return False


@needs_raw
@pytest.mark.skipif(not _hub_model_cached(sa.SMOKE_MODEL), reason=f"{sa.SMOKE_MODEL} not in the Hugging Face cache")
def test_parallel_fold_workers_match_one_process(tmp_path, monkeypatch):
    """Two worker subprocesses (CPU here, one GPU each on Kaggle) give the same folds as one process."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = dict(run_name="W-tiny-la", model=sa.SMOKE_MODEL, folds=(0, 3), epochs=1, max_len=16, batch=8, grad_acc=2,
               train_limit=16, eval_batch=256, log_every=0, time_budget_h=None, input="fallback", seed=3)
    par = sa.run(sa.RunConfig(workers=2, **cfg), out_dir=str(tmp_path / "par"))
    one = sa.run(sa.RunConfig(workers=1, **cfg), out_dir=str(tmp_path / "one"))
    assert par["failed_workers"] == [] and par["folds_done"] == one["folds_done"] == [0, 3]
    assert os.path.isfile(os.path.join(par["run_dir"], "logs", "worker1.log"))
    for k in (0, 3):
        for label in LABELS:
            for prefix in ("oof", "test"):
                name = os.path.join("folds", f"fold{k}", f"fold_{prefix}_{label}.npy")
                a = np.load(os.path.join(par["run_dir"], name)).astype(np.float32)
                b = np.load(os.path.join(one["run_dir"], name)).astype(np.float32)
                np.testing.assert_allclose(a, b, atol=2e-3, err_msg=name)


@needs_raw
def test_synthetic_rows_only_train_other_folds(tmp_path, tiny_setup):
    import fhd
    tok, make = tiny_setup
    dev = fhd.load_dev()
    aug = dev.sample(30, random_state=0)[["title", "text", "fold", *LABELS]]
    path = tmp_path / "augmented.csv"
    aug.to_csv(path, index=False)
    res = sa.run(_cfg(folds=(2,), epochs=1, augment_csv=str(path)), out_dir=str(tmp_path / "out"),
                 tokenizer=tok, make_backbone=make)
    meta = json.loads(open(os.path.join(res["run_dir"], "folds", "fold2", "meta.json"), encoding="utf-8").read())
    assert meta["n_train_synthetic"] == int((aug["fold"] != 2).sum())
