"""Stage C: conformal LLM re-ranker (proposal Sections 3.4-3.5 and 4.4.2, Table 4.2; HANDOVER Stage C).

For each report the LLM (Qwen2.5-7B-Instruct + QLoRA) reads the report, the conformal candidate sets of Stage A
(`fhd.conformal`) and three retrieved demonstrations, and writes "hazard: <label>; product: <label>".

- Retrieval: bge-small-en-v1.5 embeddings of title + first sentence, cosine similarity. A dev report in fold k
  retrieves only from other folds; training prompts (folds 0-3) also never retrieve from the tuning fold 4, so
  fold 4 stays unseen by the fine-tuned model. Neighbours whose labels lie in the candidate sets come first.
- Prompts: Qwen chat template; the whole prompt plus the answer fits in 1,024 tokens (the report text is
  shortened with recall-reason sentences first).
- SFT data: one prompt per dev report with its OOF candidate sets; folds 0-3 train, fold 4 tunes. In 15% of the
  training prompts the true product is removed from the candidates, which teaches the model to write a product
  outside the list. Tuning and test prompts keep their natural candidate sets.
- Answers are parsed and mapped to data/labels.json: exact (or case/spacing/entity-insensitive) match, otherwise
  a new product string is kept; hazards are closed-vocabulary (closest candidate, else empty).
"""
import dataclasses
import difflib
import html
import math
import re
import time

import numpy as np
import pandas as pd

from .conformal import MAX_SET, crossfold_sets, test_sets
from .data import encode
from .llm import clean_text, count_tokens, excerpt, has_module, render_chat, split_sentences

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
N_DEMOS = 3
DROP_TRUE_PRODUCT = 0.15
MAX_LENGTH = 1024
COMPLETION_TOKENS = 64  # reserved for "hazard: ...; product: ..." and the end-of-turn token
DEMO_WORDS = 45
TRAIN_FOLDS = (0, 1, 2, 3)
TUNE_FOLDS = (4,)
LLM_COLUMNS = ["split", "idx", "hazard_llm", "product_llm", "in_candidates"]
LLM_DIAGNOSTICS = ["hazard_in_candidates", "product_in_candidates", "product_known", "confidence", "raw"]

SYSTEM_PROMPT = ("You are a food-safety analyst. You read food recall reports and name the hazard (the reason for "
                 "the recall) and the recalled product, using the label vocabulary of the food hazard dataset.")

USER_HEAD = ("Classify the food recall report at the end.\n\n"
             "Candidate hazards, most likely first: {hazards}\n"
             "Candidate products, most likely first: {products}\n"
             "Choose from the candidates when one fits. If none fits, write the correct label; for the product, "
             "use the product name given in the report.")

ANSWER_INSTRUCTION = "Reply with one line: hazard: <hazard>; product: <product>"


# ----------------------------------------------------------------------------------------------- retrieval
def retrieval_text(title, text, max_words=64):
    """Title + first sentence of the text (the retrieval key of proposal Section 4.4.2)."""
    sents = split_sentences(text)
    s = f"{clean_text(title)}. {sents[0] if sents else ''}".strip()
    return " ".join(s.split()[:max_words])


def embed_texts(texts, model_name=EMBED_MODEL, batch_size=64, device=None, model=None):
    """L2-normalised float32 sentence embeddings (cosine similarity = dot product)."""
    from sentence_transformers import SentenceTransformer
    model = model or SentenceTransformer(model_name, device=device)
    emb = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True)
    return np.asarray(emb, dtype=np.float32)


def retrieve_demos(q_emb, pool_emb, pool_folds, pool_h, pool_p, h_sets, p_sets, q_folds=None, exclude_folds=(),
                   k=N_DEMOS, top_m=64, chunk=1024):
    """Pool indices of `k` demonstrations per query.

    A pool report is allowed if its fold differs from the query's fold (q_folds; None or -1 = test query, any
    fold) and is not in `exclude_folds`. Among the `top_m` most similar allowed reports, those whose hazard and
    product both lie in the query's candidate sets come first, then those with one of the two, then the rest,
    each tier by similarity; a (hazard, product) pair already chosen is skipped while other reports remain."""
    q_emb, pool_emb = np.asarray(q_emb, np.float32), np.asarray(pool_emb, np.float32)
    pool_folds, pool_h, pool_p = np.asarray(pool_folds), np.asarray(pool_h), np.asarray(pool_p)
    nq = len(q_emb)
    q_folds = np.full(nq, -1) if q_folds is None else np.asarray(q_folds)
    base = ~np.isin(pool_folds, list(exclude_folds))
    masks = {f: (base & (pool_folds != f)) if f >= 0 else base for f in np.unique(q_folds)}
    out = []
    for s in range(0, nq, chunk):
        sims = q_emb[s:s + chunk] @ pool_emb.T
        for r in range(sims.shape[0]):
            i = s + r
            allowed = masks[q_folds[i]]
            m = min(top_m, int(allowed.sum()))
            if m == 0:
                out.append([])
                continue
            sim = np.where(allowed, sims[r], -np.inf)
            top = np.argpartition(-sim, m - 1)[:m]
            H, P = set(np.asarray(h_sets[i]).tolist()), set(np.asarray(p_sets[i]).tolist())
            tier = np.array([(pool_h[j] in H) + (pool_p[j] in P) for j in top])
            order = top[np.lexsort((-sim[top], -tier))]
            chosen, pairs = [], set()
            for j in order:
                pair = (pool_h[j], pool_p[j])
                if pair not in pairs:
                    chosen.append(int(j))
                    pairs.add(pair)
                if len(chosen) == k:
                    break
            for j in order:
                if len(chosen) >= k:
                    break
                if int(j) not in chosen:
                    chosen.append(int(j))
            out.append(chosen)
    return out


# ----------------------------------------------------------------------------------------------- prompts
def format_answer(hazard, product):
    return f"hazard: {hazard}; product: {product}"


def _demo_block(n, demo, demo_words):
    return (f"### Example {n}\nTitle: {clean_text(demo['title'])}\nText: {excerpt(demo['text'], demo_words)}\n"
            f"Answer: {format_answer(demo['hazard'], demo['product'])}")


def build_user_message(title, report_text, hazard_cands, product_cands, demos=(), demo_words=DEMO_WORDS):
    parts = [USER_HEAD.format(hazards=" | ".join(hazard_cands), products=" | ".join(product_cands))]
    if demos:
        parts.append("Similar reports with their labels:\n\n" +
                     "\n\n".join(_demo_block(n + 1, d, demo_words) for n, d in enumerate(demos)))
    parts.append(f"### Report to classify\nTitle: {clean_text(title)}\nText: {report_text}")
    parts.append(ANSWER_INSTRUCTION)
    return "\n\n".join(parts)


def _messages(user):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def prompt_tokens(tokenizer, messages):
    """Tokens of the rendered prompt (chat template + generation prompt); estimated without a tokenizer."""
    if tokenizer is None:
        return count_tokens(None, " ".join(m["content"] for m in messages)) + 20
    return count_tokens(tokenizer, render_chat(tokenizer, messages))


def fit_text(tokenizer, text, budget_tokens):
    """The whole cleaned text if it fits in `budget_tokens`, else a recall-reason-first excerpt that fits."""
    if budget_tokens <= 0:
        return ""
    full = clean_text(text)
    n_tok = count_tokens(tokenizer, full)
    if n_tok <= budget_tokens:
        return full
    words = max(1, int(budget_tokens * max(1, len(full.split())) / n_tok * 0.95))
    ex = excerpt(text, words)
    while words > 1 and count_tokens(tokenizer, ex) > budget_tokens:
        words = int(words * 0.9)
        ex = excerpt(text, words)
    return ex


def build_prompt(title, text, hazard_cands, product_cands, demos=(), tokenizer=None,
                 max_prompt_tokens=MAX_LENGTH - COMPLETION_TOKENS, demo_words=DEMO_WORDS, min_report_tokens=128):
    """Chat messages (system + user) whose rendered prompt fits in `max_prompt_tokens`.

    The report text gets the tokens left after instructions, candidates and demonstrations; if fewer than
    `min_report_tokens` remain, the demonstrations are shortened, then dropped one by one.
    Returns (messages, n_prompt_tokens)."""
    demos = list(demos)
    plans = [(demo_words, len(demos)), (demo_words // 2, len(demos))]
    plans += [(demo_words // 2, n) for n in range(len(demos) - 1, -1, -1)]
    for dw, nd in plans:
        fixed = prompt_tokens(tokenizer, _messages(build_user_message(title, "", hazard_cands, product_cands,
                                                                      demos[:nd], dw)))
        budget = max_prompt_tokens - fixed - 2
        if budget >= min_report_tokens:
            break
    report = fit_text(tokenizer, text, budget)
    msgs = _messages(build_user_message(title, report, hazard_cands, product_cands, demos[:nd], dw))
    n_tok = prompt_tokens(tokenizer, msgs)
    while n_tok > max_prompt_tokens and report:  # joins can add a token or two
        report = fit_text(tokenizer, report, max(0, int(count_tokens(tokenizer, report) * 0.9) - 1))
        msgs = _messages(build_user_message(title, report, hazard_cands, product_cands, demos[:nd], dw))
        n_tok = prompt_tokens(tokenizer, msgs)
    return msgs, n_tok


def build_prompts(queries, h_sets, p_sets, demo_idx, pool, vocab, tokenizer=None,
                  max_prompt_tokens=MAX_LENGTH - COMPLETION_TOKENS):
    """Prompts for the rows of `queries` (DataFrame with title, text). Candidate sets are class indices into
    vocab['hazard'] / vocab['product']; `demo_idx` are row positions in `pool` (dev: title, text, hazard,
    product). Returns (list of messages, list of token counts, candidate label lists)."""
    hv, pv = vocab["hazard"], vocab["product"]
    pool_rec = pool[["title", "text", "hazard", "product"]].to_dict("records")
    msgs, ntok, hc_all, pc_all = [], [], [], []
    for i, (title, text) in enumerate(zip(queries["title"], queries["text"])):
        hc = [hv[c] for c in h_sets[i]]
        pc = [pv[c] for c in p_sets[i]]
        m, n = build_prompt(title, text, hc, pc, [pool_rec[j] for j in demo_idx[i]], tokenizer, max_prompt_tokens)
        msgs.append(m)
        ntok.append(n)
        hc_all.append(hc)
        pc_all.append(pc)
    return msgs, ntok, hc_all, pc_all


# ----------------------------------------------------------------------------------------------- SFT data
def drop_true_products(p_sets, y_p, p_probs, rows, rate=DROP_TRUE_PRODUCT, seed=2026):
    """Remove the true product from the candidates of a random `rate` share of `rows` (training prompts only).
    A set left empty gets the most probable other product. Returns (new_sets, dropped_mask)."""
    rng = np.random.default_rng(seed)
    rows = np.asarray(rows)
    new, dropped = list(p_sets), np.zeros(len(p_sets), dtype=bool)
    for i in rows[rng.random(len(rows)) < rate]:
        s = np.asarray(new[i])
        s = s[s != y_p[i]]
        if len(s) == 0:
            order = np.argsort(-np.asarray(p_probs[i], dtype=np.float32))
            s = order[order != y_p[i]][:1]
        new[i] = s
        dropped[i] = True
    return new, dropped


def sft_record(messages, hazard, product):
    """Conversational prompt-completion example: TRL's SFTTrainer computes the loss on the completion only."""
    return {"prompt": messages, "completion": [{"role": "assistant", "content": format_answer(hazard, product)}]}


def build_sft_data(dev, oof_h, oof_p, emb, vocab, tokenizer=None, alpha=0.10, train_folds=TRAIN_FOLDS,
                   tune_folds=TUNE_FOLDS, drop_rate=DROP_TRUE_PRODUCT, seed=2026,
                   max_prompt_tokens=MAX_LENGTH - COMPLETION_TOKENS, n_demos=N_DEMOS):
    """SFT prompts for every dev report from OOF candidate sets (fold k calibrated on the other folds).

    Returns a dict: train / tune (lists of prompt-completion records), meta (one row per dev report: split, idx,
    fold, role, n_tokens, true hazard/product in candidates, dropped, candidate label lists), coverage (per
    label, `fhd.conformal.coverage_table`-style) and qhat (per label and fold)."""
    from .conformal import coverage_table
    folds = dev["fold"].values
    y_h, y_p = encode(dev["hazard"], vocab["hazard"]), encode(dev["product"], vocab["product"])
    h_sets, h_sizes, qh = crossfold_sets(oof_h, y_h, folds, alpha, MAX_SET["hazard"])
    p_sets, p_sizes, qp = crossfold_sets(oof_p, y_p, folds, alpha, MAX_SET["product"])
    coverage = {"hazard": coverage_table(h_sets, y_h, folds, h_sizes, oof_h, qh),
                "product": coverage_table(p_sets, y_p, folds, p_sizes, oof_p, qp)}
    train_rows = np.flatnonzero(np.isin(folds, train_folds))
    tune_rows = np.flatnonzero(np.isin(folds, tune_folds))
    p_sets_sft, dropped = drop_true_products(p_sets, y_p, oof_p, train_rows, drop_rate, seed)

    demo_idx = [None] * len(dev)
    for rows, sets_p, excl in ((train_rows, p_sets_sft, tune_folds), (tune_rows, p_sets, ())):
        got = retrieve_demos(emb[rows], emb, folds, y_h, y_p, [h_sets[i] for i in rows], [sets_p[i] for i in rows],
                             q_folds=folds[rows], exclude_folds=excl, k=n_demos)
        for i, d in zip(rows, got):
            demo_idx[i] = d

    rows_all = np.concatenate([train_rows, tune_rows])
    sub = dev.iloc[rows_all]
    msgs, ntok, hc, pc = build_prompts(sub, [h_sets[i] for i in rows_all],
                                       [p_sets_sft[i] for i in rows_all], [demo_idx[i] for i in rows_all],
                                       dev, vocab, tokenizer, max_prompt_tokens)
    records = [sft_record(m, h, p) for m, h, p in zip(msgs, sub["hazard"], sub["product"])]
    n_train = len(train_rows)
    meta = pd.DataFrame({
        "split": sub["split"].values, "idx": sub["idx"].values, "fold": folds[rows_all],
        "role": ["train"] * n_train + ["tune"] * len(tune_rows), "n_tokens": ntok,
        "hazard_in_candidates": [h in c for h, c in zip(sub["hazard"], hc)],
        "product_in_candidates": [p in c for p, c in zip(sub["product"], pc)],
        "dropped_true_product": dropped[rows_all], "hazard_candidates": hc, "product_candidates": pc,
        "demos": [demo_idx[i] for i in rows_all]})
    return {"train": records[:n_train], "tune": records[n_train:], "meta": meta, "coverage": coverage,
            "qhat": {"hazard": qh, "product": qp}}


def build_test_prompts(test, dev, oof_h, oof_p, test_h, test_p, emb_test, emb_dev, vocab, tokenizer=None,
                       alpha=0.10, max_prompt_tokens=MAX_LENGTH - COMPLETION_TOKENS, n_demos=N_DEMOS):
    """Prompts for test reports: candidate sets calibrated on all dev OOF scores, demonstrations from all dev.
    Returns (messages, n_tokens, hazard candidate lists, product candidate lists, qhat)."""
    y_h, y_p = encode(dev["hazard"], vocab["hazard"]), encode(dev["product"], vocab["product"])
    h_sets, _, qh = test_sets(oof_h, y_h, test_h, alpha, MAX_SET["hazard"])
    p_sets, _, qp = test_sets(oof_p, y_p, test_p, alpha, MAX_SET["product"])
    demos = retrieve_demos(emb_test, emb_dev, dev["fold"].values, y_h, y_p, h_sets, p_sets, q_folds=None, k=n_demos)
    msgs, ntok, hc, pc = build_prompts(test, h_sets, p_sets, demos, dev, vocab, tokenizer, max_prompt_tokens)
    return msgs, ntok, hc, pc, {"hazard": qh, "product": qp}


# ----------------------------------------------------------------------------------------------- selection
def stage_a_confidence(probs_h, probs_p, mode="min"):
    """Stage A confidence of the fine labels: 'min' (default) = min(max p_hazard, max p_product)."""
    ch = np.asarray(probs_h, np.float32).max(axis=1)
    cp = np.asarray(probs_p, np.float32).max(axis=1)
    modes = {"min": np.minimum(ch, cp), "hazard": ch, "product": cp, "product_x_hazard": ch * cp}
    return modes[mode]


def delta_for_fraction(conf, fraction):
    """Threshold delta such that about `fraction` of the reports have confidence < delta."""
    return float(np.quantile(np.asarray(conf, np.float64), fraction))


# ----------------------------------------------------------------------------------------------- answers
_KEY = re.compile(r"\b(hazard|product)\s*[:=]\s*", re.I)
_ENTITY = re.compile(r"&(?:[a-zA-Z]+|#\d+);")
_SLOT = re.compile("\x00(\\d+)\x00")


def _first_field(segment):
    """The value up to the first newline or ';' separator. A ';' that ends an HTML entity is part of the label
    (data/labels.json keeps entities such as 'plum bread &amp; butter pudding')."""
    entities = []

    def protect(m):
        entities.append(m.group(0))
        return f"\x00{len(entities) - 1}\x00"

    val = _ENTITY.sub(protect, segment.split("\n", 1)[0]).split(";", 1)[0]
    val = _SLOT.sub(lambda m: entities[int(m.group(1))], val)
    return val.strip().strip("\"'`*").strip()


def parse_answer(text):
    """(hazard, product) strings from 'hazard: X; product: Y' (either order, ';' or newline separated, quotes
    stripped); None for a missing part."""
    s = str(text or "").replace("\r", "")
    out = {"hazard": None, "product": None}
    keys = list(_KEY.finditer(s))
    for n, m in enumerate(keys):
        key = m.group(1).lower()
        if out[key] is not None:
            continue
        end = keys[n + 1].start() if n + 1 < len(keys) else len(s)
        out[key] = _first_field(s[m.end():end]) or None
    return out["hazard"], out["product"]


def _label_key(s):
    return re.sub(r"\s+", " ", html.unescape(str(s)).lower()).strip().strip(" .,;:'\"`*")


class LabelMapper:
    """Maps generated strings to the class strings of data/labels.json (exact strings matter for the scorer)."""

    def __init__(self, classes):
        self.classes = list(classes)
        self.exact = set(self.classes)
        self.by_key = {}
        for c in self.classes:
            self.by_key.setdefault(_label_key(c), c)

    def map(self, s, allow_new=False, candidates=None, cutoff=0.8):
        """Returns (label or None, known). Exact match, then case/spacing/entity-insensitive match; then, if
        `candidates` are given, the closest candidate (difflib ratio >= cutoff); then the new string itself if
        `allow_new`, else None."""
        if s is None or not str(s).strip():
            return None, False
        s = str(s).strip()
        if s in self.exact:
            return s, True
        k = _label_key(s)
        if k in self.by_key:
            return self.by_key[k], True
        if candidates:
            keys = {_label_key(c): c for c in candidates}
            close = difflib.get_close_matches(k, list(keys), n=1, cutoff=cutoff)
            if close:
                return keys[close[0]], True
        return (s, False) if allow_new else (None, False)


def postprocess(raw_outputs, split, idx, hazard_cands, product_cands, vocab, confidence=None):
    """LLM answers -> the llm_<...>.csv table: split, idx, hazard_llm, product_llm, in_candidates (both labels
    inside their candidate sets), plus hazard_in_candidates, product_in_candidates, product_known (in
    data/labels.json), confidence (Stage A) and raw (the generated text). Unmappable hazards are left empty."""
    hm, pm = LabelMapper(vocab["hazard"]), LabelMapper(vocab["product"])
    rows = []
    for n, raw in enumerate(raw_outputs):
        h, p = parse_answer(raw)
        h_lab, _ = hm.map(h, allow_new=False, candidates=hazard_cands[n])
        p_lab, p_known = pm.map(p, allow_new=True)
        h_in, p_in = h_lab in hazard_cands[n], p_lab in product_cands[n]
        rows.append({"split": split[n], "idx": int(idx[n]), "hazard_llm": h_lab or "", "product_llm": p_lab or "",
                     "in_candidates": bool(h_in and p_in), "hazard_in_candidates": bool(h_in),
                     "product_in_candidates": bool(p_in), "product_known": bool(p_known),
                     "confidence": float(confidence[n]) if confidence is not None else np.nan, "raw": raw})
    return pd.DataFrame(rows, columns=LLM_COLUMNS + LLM_DIAGNOSTICS)


# ----------------------------------------------------------------------------------------------- QLoRA training
def lora_config(r=16, alpha=32, dropout=0.05):
    """LoRA rank 16, scaling 32, dropout 0.05 on all linear layers (proposal Table 4.2)."""
    from peft import LoraConfig
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules="all-linear", bias="none",
                      task_type="CAUSAL_LM")


def to_hf_dataset(records):
    from datasets import Dataset
    return Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in records])


def _time_budget_callback(steps_per_epoch, max_hours, epoch_hours_limit, check_step=10):
    from transformers import TrainerCallback

    class TimeBudget(TrainerCallback):
        """Prints the projected time per epoch after `check_step` optimiser steps (HANDOVER: switch to
        Qwen2.5-3B-Instruct if one epoch takes more than about 5 h) and stops cleanly after `max_hours`."""

        def on_train_begin(self, args, state, control, **kwargs):
            self.t0, self.s0 = time.time(), state.global_step

        def on_step_end(self, args, state, control, **kwargs):
            done, elapsed = state.global_step - self.s0, time.time() - self.t0
            if done == check_step:
                hours = elapsed / done * steps_per_epoch / 3600
                msg = f"[time] {elapsed / done:.1f} s per optimiser step, about {hours:.2f} h per epoch"
                if epoch_hours_limit and hours > epoch_hours_limit:
                    msg += (f" > {epoch_hours_limit} h: stop and set MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct' "
                            "(HANDOVER Stage C)")
                print(msg, flush=True)
            if max_hours and elapsed > max_hours * 3600:
                print(f"[time] {max_hours} h budget reached: stopping, the last state is saved", flush=True)
                control.should_training_stop = True
                control.should_save = True
            return control

    return TimeBudget()


def make_trainer(model, tokenizer, train_records, eval_records, output_dir, epochs=2, lr=2e-4,
                 max_length=MAX_LENGTH, batch_size=2, grad_accum=8, eval_size=256, logging_steps=10,
                 save_steps=100, max_steps=-1, max_hours=None, epoch_hours_limit=5.0, optim=None, fp16=None,
                 gradient_checkpointing=None, seed=2026, peft_config=None):
    """TRL SFTTrainer for QLoRA (completion-only loss on prompt-completion records). LR 2e-4 with cosine decay
    and 3% warm-up, 2 epochs, at most `max_length` tokens. On GPU: fp16 autocast, gradient checkpointing and the
    paged 8-bit AdamW optimiser of QLoRA. Call `.train()` on the result, then `.save_model(adapter_dir)`."""
    import torch
    from trl import SFTConfig, SFTTrainer
    cuda = torch.cuda.is_available()
    fp16 = cuda if fp16 is None else fp16
    gradient_checkpointing = cuda if gradient_checkpointing is None else gradient_checkpointing
    optim = optim or ("paged_adamw_8bit" if cuda and has_module("bitsandbytes") else "adamw_torch")
    steps_per_epoch = math.ceil(len(train_records) / (batch_size * grad_accum))
    total = max_steps if max_steps and max_steps > 0 else steps_per_epoch * epochs
    cfg = dict(output_dir=output_dir, num_train_epochs=epochs, max_steps=max_steps, learning_rate=lr,
               lr_scheduler_type="cosine", warmup_steps=max(1, round(0.03 * total)),
               per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
               gradient_accumulation_steps=grad_accum, max_length=max_length, completion_only_loss=True,
               packing=False, fp16=fp16, bf16=False, optim=optim, gradient_checkpointing=gradient_checkpointing,
               gradient_checkpointing_kwargs={"use_reentrant": False} if gradient_checkpointing else None,
               logging_steps=logging_steps, logging_first_step=True, save_strategy="steps", save_steps=save_steps,
               save_total_limit=2, eval_strategy="epoch" if eval_records else "no", report_to="none", seed=seed,
               dataloader_num_workers=0)
    fields = {f.name for f in dataclasses.fields(SFTConfig)}
    args = SFTConfig(**{k: v for k, v in cfg.items() if k in fields})
    eval_ds = None
    if eval_records:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(eval_records), size=min(eval_size, len(eval_records)), replace=False)
        eval_ds = to_hf_dataset([eval_records[i] for i in sorted(pick)])
    is_peft = hasattr(model, "peft_config")
    trainer = SFTTrainer(model=model, args=args, train_dataset=to_hf_dataset(train_records), eval_dataset=eval_ds,
                         processing_class=tokenizer, peft_config=None if is_peft else (peft_config or lora_config()),
                         callbacks=[_time_budget_callback(steps_per_epoch, max_hours, epoch_hours_limit)])
    # TRL casts the trainable LoRA weights of a quantised model to bfloat16. T4 and P100 GPUs have no bfloat16
    # arithmetic, so the adapters stay in float32 (the usual QLoRA set-up with fp16 autocast and loss scaling).
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return trainer


def predict(model, tokenizer, messages_list, batch_size=8, max_new_tokens=COMPLETION_TOKENS):
    """Greedy answers for chat prompts (same rendering as in training)."""
    from .llm import hf_generate
    prompts = [render_chat(tokenizer, m) for m in messages_list]
    return hf_generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                       do_sample=False)
