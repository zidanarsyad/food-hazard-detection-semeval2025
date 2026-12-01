"""Shared LLM helpers for Stage B (augmentation) and Stage C (re-ranker), owned by WS3.

- text helpers for prompts: light cleaning, sentence splitting, cue-first excerpts;
- chat formatting with the model's own chat template (ChatML fallback for test models without one);
- model loading in full precision or 4-bit NF4 (QLoRA settings of proposal Table 4.2);
- batched generation with transformers or vLLM.

torch, transformers, bitsandbytes and vLLM are imported lazily inside the functions, so importing this module
never fails on a machine without them (bitsandbytes and vLLM exist only on the Kaggle GPU images).
"""
import html
import importlib.util
import re

import numpy as np

QWEN_7B = "Qwen/Qwen2.5-7B-Instruct"
QWEN_3B = "Qwen/Qwen2.5-3B-Instruct"

# ChatML, the format of the Qwen2.5 chat template. Used only for tokenizers without a chat template
# (for example the tiny random test models of the CPU smoke tests).
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def has_module(name):
    """True if `name` can be imported (without importing it)."""
    return importlib.util.find_spec(name) is not None


# ----------------------------------------------------------------------------------------------- text helpers
_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_WS = re.compile(r"\s+")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")

# Recall-reason cues (HANDOVER Stage 0). Sentences with a cue are kept first when a text must be shortened.
REASON_CUES = ("due to", "undeclared", "may contain", "contamin", "foreign", "recall", "allerg", "fragment",
               "pieces", "listeria", "salmonella", "coli", "botulinum", "mould", "mold", "glass", "metal",
               "plastic", "sulphite", "sulfite", "gluten", "milk", "peanut", "egg", "soy", "label", "pathogen",
               "toxin", "bacteria", "illness", "presence of")


def clean_text(s):
    """HTML entities and tags, URLs and repeated whitespace removed. Kept independent of `fhd.preprocess`
    (WS1) so that WS3 does not depend on another workstream's API."""
    s = html.unescape(str(s if s is not None else ""))
    s = _TAG.sub(" ", s)
    s = _URL.sub(" ", s)
    return _WS.sub(" ", s).strip()


def split_sentences(text):
    text = clean_text(text)
    return [x.strip() for x in _SENT.split(text) if x.strip()] if text else []


def excerpt(text, max_words, cues=REASON_CUES):
    """At most `max_words` words of `text`: sentences with a recall-reason cue first, then the leading sentences,
    returned in their original order. Long single sentences are cut."""
    sents = split_sentences(text)
    if not sents:
        return ""
    words = [len(s.split()) for s in sents]
    if sum(words) <= max_words:
        return " ".join(sents)
    low = [s.lower() for s in sents]
    has_cue = [any(c in s for c in cues) for s in low] if cues else [False] * len(sents)
    order = [i for i in range(len(sents)) if has_cue[i]] + [i for i in range(len(sents)) if not has_cue[i]]
    chosen, used = [], 0
    for i in order:
        if used >= max_words:
            break
        if used + words[i] <= max_words:
            chosen.append(i)
            used += words[i]
        elif not chosen:  # a single very long sentence: keep its beginning
            chosen.append(i)
            used = max_words
    out = []
    for i in sorted(chosen):
        w = sents[i].split()
        out.append(" ".join(w[:max_words]) if len(w) > max_words else sents[i])
    return " ".join(out)


# ----------------------------------------------------------------------------------------------- chat format
def ensure_chat_template(tokenizer):
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = CHATML_TEMPLATE
    return tokenizer


def render_chat(tokenizer, messages, add_generation_prompt=True):
    """Prompt string from chat messages with the tokenizer's chat template (same text as used in training)."""
    ensure_chat_template(tokenizer)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def count_tokens(tokenizer, text):
    """Number of tokens of `text`; without a tokenizer, a conservative estimate from the word count."""
    if tokenizer is None:
        return int(len(str(text).split()) * 1.6) + 1
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


# ----------------------------------------------------------------------------------------------- models
def _dtype_kwarg():
    """transformers >= 4.56 calls the argument `dtype`, older versions `torch_dtype`."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def load_tokenizer(model_id, padding_side="left"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return ensure_chat_template(tok)


def bnb_4bit_config():
    """QLoRA quantisation (proposal Table 4.2): 4-bit NF4 with double quantisation; fp16 compute because the
    Kaggle T4 and P100 GPUs have no bfloat16 support."""
    if not has_module("bitsandbytes"):
        raise ImportError("4-bit loading needs bitsandbytes (pip install bitsandbytes; pre-installed or installable "
                          "on Kaggle GPU images). On a CPU-only machine use load_in_4bit=False.")
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.float16)


def load_causal_lm(model_id, load_in_4bit=False, dtype=None, device_map=None):
    """Causal LM in 4-bit NF4 (GPU) or in `dtype` (default float32 on CPU, float16 on GPU)."""
    import torch
    from transformers import AutoModelForCausalLM
    kwargs = {}
    if load_in_4bit:
        kwargs["quantization_config"] = bnb_4bit_config()
        dtype = dtype or torch.float16
        device_map = device_map or "auto"
    elif dtype is None:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    kwargs[_dtype_kwarg()] = dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device_map is None and torch.cuda.is_available():
        model = model.to("cuda")
    return model


def model_device(model):
    return model.get_input_embeddings().weight.device


def hf_generate(model, tokenizer, prompts, max_new_tokens=64, batch_size=8, do_sample=False, temperature=1.0,
                top_p=1.0, seed=None, progress=True):
    """Batched generation with left padding. `prompts` are already rendered chat strings; returns the decoded new
    text of each prompt, in input order. Prompts are processed longest first so that an out-of-memory error
    shows up in the first batch."""
    import torch
    from transformers import set_seed
    if seed is not None:
        set_seed(seed)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(model, "generation_config", None) is not None and model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    gen = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
    if do_sample:
        gen.update(temperature=temperature, top_p=top_p)
    else:  # silence the warnings about sampling parameters in greedy mode
        gen.update(temperature=None, top_p=None, top_k=None)
    order = np.argsort([-len(p) for p in prompts], kind="stable")
    out = [None] * len(prompts)
    device = model_device(model)
    was_training = model.training
    model.eval()
    n_batches = (len(prompts) + batch_size - 1) // batch_size
    with torch.inference_mode():
        for b in range(n_batches):
            ids = order[b * batch_size:(b + 1) * batch_size]
            enc = tokenizer([prompts[i] for i in ids], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
            seq = model.generate(**enc, **gen)
            new = seq[:, enc["input_ids"].shape[1]:]
            for i, row in zip(ids, new):
                out[i] = tokenizer.decode(row, skip_special_tokens=True)
            if progress and (b % 20 == 0 or b == n_batches - 1):
                print(f"  generated batch {b + 1}/{n_batches}", flush=True)
    if was_training:
        model.train()
    return out


def load_vllm(model_id=QWEN_7B, tensor_parallel_size=2, dtype="half", max_model_len=4096,
              gpu_memory_utilization=0.90, seed=2026, **kwargs):
    """vLLM engine (Kaggle GPU T4 x2: tensor_parallel_size=2, dtype="half")."""
    from vllm import LLM
    return LLM(model=model_id, tensor_parallel_size=tensor_parallel_size, dtype=dtype, max_model_len=max_model_len,
               gpu_memory_utilization=gpu_memory_utilization, seed=seed, **kwargs)


def vllm_generate(llm, prompts, temperature=0.8, top_p=0.95, max_tokens=384, n=1):
    """Rendered prompt strings in, list (per prompt) of `n` completions out, in input order."""
    from vllm import SamplingParams
    params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
    results = llm.generate(prompts, params)
    return [[o.text for o in r.outputs] for r in results]
