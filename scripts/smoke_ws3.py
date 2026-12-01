"""CPU smoke tests for WS3 (Stage B augmentation, Stage C conformal re-ranker). No GPU, no 7B weights.

    python -I scripts/smoke_ws3.py stageB <out_dir>
    python -I scripts/smoke_ws3.py stageC <out_dir>

stageB: tail statistics of dev; source selection and prompts; sampling with a tiny random causal LM through the
        transformers backend (its output is noise, so parsing is expected to fail); the three filters measured on
        real dev rows; the full filter pipeline on template paraphrases built from real dev rows.
stageC: stand-in OOF probabilities (TF-IDF kNN, cross-fitted on data/folds.csv, NOT a Stage A model); conformal
        sets with coverage per fold; bge-small-en-v1.5 retrieval; SFT prompts measured with the real
        Qwen2.5 tokenizer; test prompts (test texts only, labels never loaded); a 2-step LoRA SFT run and
        greedy inference with a tiny random Llama (no 4-bit); llm_<split>.csv schema.

Everything is written to <out_dir> (never to data/augmented.csv).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fhd  # noqa: E402
from fhd import augment as ag  # noqa: E402
from fhd import conformal as cf  # noqa: E402
from fhd import rerank as rr  # noqa: E402
from fhd.llm import QWEN_7B, load_causal_lm, load_tokenizer  # noqa: E402

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ----------------------------------------------------------------------------------------------- Stage B
def template_paraphrase(row, k, rng):
    """A deterministic stand-in for the LLM: a new notice that states product and hazard and reuses two
    sentences of the source (so that the filters see realistic content)."""
    import html
    brand = rng.choice(["Northfield", "Bluecrest", "Harbor Lane", "Maple & Co", "Sunvale"]) + f" {k}{rng.integers(99)}"
    sents = [s for s in fhd.llm.split_sentences(row["text"]) if len(s.split()) > 4][:6]
    pick = " ".join(rng.choice(sents, size=min(2, len(sents)), replace=False)) if sents else ""
    product, hazard = html.unescape(row["product"]), html.unescape(row["hazard"])
    text = (f"{brand} Foods of {rng.choice(['Ohio', 'Leeds', 'Perth', 'Toronto'])} is recalling {product} "
            f"(lot {rng.integers(10000, 99999)}, best before {rng.integers(1, 28)}/{rng.integers(1, 12)}/2026) "
            f"because of {hazard}. {pick} Consumers should not eat the {product} and should return it to the store.")
    return json.dumps({"title": f"{brand} recalls {product} due to {hazard}", "text": text})


def stage_b(out):
    dev = fhd.load_dev()
    rep = {}
    tail = ag.tail_classes(dev)
    explicit = ag.hazard_explicitness(dev)
    rep["tail_classes"] = {k: len(v) for k, v in tail.items()}
    rep["implicit_hazards"] = sorted(h for h, v in explicit.items() if v < ag.EXPLICIT_MIN)
    src_all = ag.select_sources(dev, tail)
    rep["full_run"] = {"source_picks": len(src_all), "unique_sources": int(src_all["pos"].nunique()),
                       "jobs": int(src_all["pos"].nunique() * ag.N_PARAPHRASES)}
    log(f"tail classes {rep['tail_classes']}; full run = {rep['full_run']}")
    log(f"{len(rep['implicit_hazards'])} implicit hazards (presence check skipped): {rep['implicit_hazards'][:8]} ...")

    # generation + parsing with a tiny random LM on 3 tail classes
    three = {"hazard": set(sorted(tail["hazard"])[:1]), "product": set(sorted(tail["product"])[:2])}
    src = ag.select_sources(dev, three, max_sources=2)
    jobs = ag.build_jobs(dev, src, n_paraphrases=2)
    tok = load_tokenizer(TINY)
    model = load_causal_lm(TINY)
    t0 = time.time()
    raw = ag.generate(jobs, tok, "hf", model, max_new_tokens=48, batch_size=4)
    parsed = [ag.parse_generation(r) for r in raw]
    rep["tiny_lm"] = {"classes": {k: sorted(v) for k, v in three.items()}, "jobs": len(jobs),
                      "seconds": round(time.time() - t0, 1), "parsed": sum(p is not None for p in parsed),
                      "example_raw": raw[0][:200]}
    log(f"tiny LM: {len(jobs)} jobs, {rep['tiny_lm']['parsed']} parsed (noise model: 0 expected)")
    with open(os.path.join(out, "stageB_prompt_example.txt"), "w", encoding="utf-8") as f:
        f.write(fhd.llm.render_chat(tok, jobs[0]["messages"]))

    # filters on real dev rows
    full = (dev["title"].astype(str) + " . " + dev["text"].astype(str)).tolist()
    ok_h = np.array([ag.label_present(h, t) for h, t in zip(dev["hazard"], full)])
    ok_p = np.array([ag.label_present(p, t, require_head=True) for p, t in zip(dev["product"], full)])
    pred = np.empty(len(dev), dtype=object)
    for k in range(5):  # hazard-category classifier cross-fitted on the folds (honest agreement rate)
        tr, va = dev["fold"].values != k, dev["fold"].values == k
        pred[va] = ag.HazardCategoryFilter().fit(dev[tr]).predict(dev.loc[va, "title"], dev.loc[va, "text"])
    agree = pred == dev["hazard-category"].values
    nd = ag.NearDuplicateIndex().fit(dev["title"].astype(str), dev["text"].astype(str))
    folds = dev["fold"].values
    dup_other_fold = np.zeros(len(dev), bool)
    for s in range(0, len(dev), 512):  # chunked: the full 5647 x 5647 product would need too much memory
        S = (nd.ref[s:s + 512] @ nd.ref.T).toarray()
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = 0.0
        dup_other_fold[s:s + 512] = ((S > ag.DUP_THRESHOLD) & (folds[None, :] != folds[s:s + 512, None])).any(1)
    rep["filters_on_real_dev"] = {
        "hazard_present": float(ok_h.mean()), "product_present_with_head": float(ok_p.mean()),
        "hazard_present_explicit_classes": float(ok_h[[explicit[h] >= ag.EXPLICIT_MIN for h in dev["hazard"]]].mean()),
        "hazard_category_cv_agreement": float(agree.mean()),
        "near_duplicate_in_other_fold": float(dup_other_fold.mean())}
    log(f"filters on real dev rows: {rep['filters_on_real_dev']}")

    # full pipeline on template paraphrases of real source rows (all filters, cap, output schema)
    rng = np.random.default_rng(0)
    sub_tail = {"hazard": set(sorted(tail["hazard"])[:5]), "product": set(sorted(tail["product"])[:20])}
    src = ag.select_sources(dev, sub_tail)
    jobs = ag.build_jobs(dev, src)
    outputs = []
    for j in jobs:
        row = dev.iloc[j["pos"]]
        if j["style"] == 0 and j["pos"] % 3 == 0:
            outputs.append("not a json answer")
        elif j["style"] == 1 and j["pos"] % 3 == 1:
            outputs.append(json.dumps({"title": row["title"], "text": row["text"]}))  # verbatim copy
        else:
            outputs.append(template_paraphrase(row, j["style"], rng))
    aug, glog, grep_ = ag.assemble(dev, jobs, outputs, tail, explicit)
    ag.check_augmented(aug, dev)
    aug.to_csv(os.path.join(out, "augmented_SMOKE_not_real.csv"), index=False)
    glog.drop(columns=["raw"]).to_csv(os.path.join(out, "stageB_log_smoke.csv"), index=False)
    rep["pipeline_on_template_paraphrases"] = grep_
    log(f"pipeline: {grep_}")
    save_json(rep, os.path.join(out, "smoke_stageB.json"))


# ----------------------------------------------------------------------------------------------- Stage C
def knn_probs(train_docs, train_y, query_docs, n_classes, vec, k=30, eps=1e-4):
    Xtr, Xq = vec.transform(train_docs), vec.transform(query_docs)
    P = np.full((Xq.shape[0], n_classes), eps, dtype=np.float32)
    for s in range(0, Xq.shape[0], 512):
        S = (Xq[s:s + 512] @ Xtr.T).toarray()
        top = np.argpartition(-S, k, axis=1)[:, :k]
        for r in range(S.shape[0]):
            np.add.at(P[s + r], train_y[top[r]], S[r, top[r]] ** 2)
    return (P / P.sum(axis=1, keepdims=True)).astype(np.float16)


def stage_c(out):
    from sklearn.feature_extraction.text import TfidfVectorizer
    dev, test = fhd.load_dev(), fhd.load_test()  # test labels are never loaded
    vocab = fhd.load_label_vocab()
    rep = {}
    docs = (dev["title"].astype(str) + " . " + dev["text"].astype(str).str.slice(0, 300)).tolist()
    tdocs = (test["title"].astype(str) + " . " + test["text"].astype(str).str.slice(0, 300)).tolist()
    folds = dev["fold"].values
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit(docs)
    t0 = time.time()
    oof, tst = {}, {}
    for lab in ("hazard", "product"):
        y = fhd.encode(dev[lab], vocab[lab])
        oof[lab] = np.zeros((len(dev), len(vocab[lab])), dtype=np.float16)
        for k in range(5):
            tr, va = folds != k, folds == k
            oof[lab][va] = knn_probs([docs[i] for i in np.flatnonzero(tr)], y[tr],
                                     [docs[i] for i in np.flatnonzero(va)], len(vocab[lab]), vec)
        tst[lab] = knn_probs(docs, y, tdocs, len(vocab[lab]), vec)
        assert oof[lab].shape == (5647, len(vocab[lab])) and tst[lab].shape == (997, len(vocab[lab]))
    log(f"stand-in OOF/test probabilities in {time.time() - t0:.0f}s")
    pred = pd.DataFrame({lab: np.array(vocab[lab])[oof[lab].argmax(1)] for lab in ("hazard", "product")})
    st2 = fhd.official_score(dev["hazard"], dev["product"], pred["hazard"], pred["product"])
    rep["standin_oof_ST2"] = round(st2[0], 4)

    rep["coverage"] = {}
    for alpha in cf.ALPHAS:
        for lab in ("hazard", "product"):
            y = fhd.encode(dev[lab], vocab[lab])
            _, table, _ = cf.build_dev_candidates(oof[lab], y, folds, alpha, lab)
            rep["coverage"][f"{lab}_alpha{alpha}"] = table.round(4).to_dict("records")
            log(f"alpha={alpha} {lab}:\n{table.round(3).to_string(index=False)}")

    t0 = time.time()
    keys = [rr.retrieval_text(a, b) for a, b in zip(dev["title"], dev["text"])]
    tkeys = [rr.retrieval_text(a, b) for a, b in zip(test["title"], test["text"])]
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(rr.EMBED_MODEL, device="cpu")
    emb, temb = rr.embed_texts(keys, model=st), rr.embed_texts(tkeys, model=st)
    del st
    log(f"bge-small embeddings {emb.shape} + {temb.shape} in {time.time() - t0:.0f}s")

    qtok = load_tokenizer(QWEN_7B)  # tokenizer files only (a few MB), no weights
    t0 = time.time()
    sft = rr.build_sft_data(dev, oof["hazard"], oof["product"], emb, vocab, tokenizer=qtok, alpha=0.10)
    meta = sft["meta"]
    log(f"SFT data: {len(sft['train'])} train + {len(sft['tune'])} tune prompts in {time.time() - t0:.0f}s")
    for _, r in meta.iterrows():  # leakage rules
        assert all(folds[j] != r["fold"] for j in r["demos"])
        if r["role"] == "train":
            assert all(folds[j] != 4 for j in r["demos"])
    rendered = [qtok.apply_chat_template(rec["prompt"] + rec["completion"], tokenize=False)
                for rec in sft["train"][:200] + sft["tune"][:50]]
    full_len = [len(qtok(t, add_special_tokens=False)["input_ids"]) for t in rendered]
    tr = meta[meta.role == "train"]
    rep["sft"] = {
        "train": len(sft["train"]), "tune": len(sft["tune"]),
        "prompt_tokens": meta["n_tokens"].describe().round(1).to_dict(),
        "prompt_plus_answer_tokens_max_of_250": int(max(full_len)),
        "share_with_3_demos": float(np.mean([r["prompt"][1]["content"].count("### Example") == 3
                                             for r in sft["train"] + sft["tune"]])),
        "train_true_product_missing": float((~tr["product_in_candidates"]).mean()),
        "train_dropped_true_product": float(tr["dropped_true_product"].mean()),
        "tune_true_hazard_in_candidates": float(meta.loc[meta.role == "tune", "hazard_in_candidates"].mean()),
        "tune_true_product_in_candidates": float(meta.loc[meta.role == "tune", "product_in_candidates"].mean())}
    log(f"SFT stats: {rep['sft']}")
    assert rep["sft"]["prompt_plus_answer_tokens_max_of_250"] <= rr.MAX_LENGTH
    with open(os.path.join(out, "stageC_prompt_example.txt"), "w", encoding="utf-8") as f:
        f.write(rendered[0])

    msgs, ntok, hc, pc, qhat = rr.build_test_prompts(test, dev, oof["hazard"], oof["product"], tst["hazard"],
                                                     tst["product"], temb, emb, vocab, tokenizer=qtok, alpha=0.10)
    rep["test_prompts"] = {"n": len(msgs), "max_tokens": int(max(ntok)), "qhat": qhat}
    conf = rr.stage_a_confidence(oof["hazard"][folds == 4], oof["product"][folds == 4])
    delta = rr.delta_for_fraction(conf, 0.40)
    rep["delta_for_40pct_of_fold4"] = delta
    log(f"test prompts: {rep['test_prompts']}; delta for 40% of fold 4 = {delta:.3f}")

    # 2-step LoRA SFT + greedy inference with a tiny random Llama (CPU, no 4-bit)
    tok = load_tokenizer(TINY)
    model = load_causal_lm(TINY)
    trainer = rr.make_trainer(model, tok, sft["train"][:8], sft["tune"][:4], os.path.join(out, "sft_tiny"),
                              epochs=1, max_steps=2, batch_size=2, grad_accum=1, max_length=2048,
                              logging_steps=1, save_steps=1000)
    n_trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    res = trainer.train()
    trainer.save_model(os.path.join(out, "adapter_tiny"))
    rep["tiny_sft"] = {"steps": res.global_step, "train_loss": round(res.training_loss, 4),
                       "trainable_params": int(n_trainable),
                       "adapter_files": sorted(os.listdir(os.path.join(out, "adapter_tiny")))}
    log(f"tiny SFT: {rep['tiny_sft']}")
    tune_meta = meta[meta.role == "tune"].reset_index(drop=True)
    raw = rr.predict(trainer.model, tok, [r["prompt"] for r in sft["tune"][:4]], batch_size=2, max_new_tokens=16)
    df = rr.postprocess(raw, tune_meta["split"][:4].tolist(), tune_meta["idx"][:4].tolist(),
                        tune_meta["hazard_candidates"][:4].tolist(), tune_meta["product_candidates"][:4].tolist(),
                        vocab, confidence=conf[:4])
    assert list(df.columns[:5]) == rr.LLM_COLUMNS
    df.to_csv(os.path.join(out, "llm_fold4_SMOKE.csv"), index=False)
    rep["llm_csv_columns"] = list(df.columns)
    save_json(rep, os.path.join(out, "smoke_stageC.json"))
    log("stage C smoke test done")


if __name__ == "__main__":
    which, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    {"stageB": stage_b, "stageC": stage_c}[which](out_dir)
