"""Stage A: hierarchy-aware multi-task transformer encoders (workstream WS2).

Implements HANDOVER.md section 4 (Stage A) and the proposal (Sections 3.2, 3.3, 4.4.2 and Table 4.2):
one shared encoder, pooling, dropout and four linear heads whose sizes come from data/labels.json
(hazard-category 10, product-category 22, hazard 128, product 1,068), trained with the sum of the four head
losses (Eq. 3.7 with lambda_t = 1). Head loss options (``RunConfig.loss``):

    "la"     logit-adjusted cross-entropy (Eq. 3.5); class priors from the training fold, additive smoothing
    "focal"  focal loss (Eq. 3.4) with effective-number class weights (Cui et al., 2019), beta = 0.999
    "ce"     plain cross-entropy (Eq. 3.3)

Per fold: AdamW, linear decay with 10% warm-up, fp16 autocast + GradScaler on GPU, gradient clipping 1.0,
gradient accumulation to an effective batch of 16, at most ``epochs`` epochs with early stopping on the fold's
official score (mean of ST1 and ST2 from ``fhd.metrics.score_subtasks``), best weights restored, then the held-out
fold (out-of-fold, OOF) and the test set are predicted. The test set comes from ``fhd.load_test()`` without labels.

Output layout (HANDOVER section 5), in ``<out_dir>/<run_name>/``:

    folds/fold<k>/fold_oof_<label>.npy    float16 (rows of fold k, n_classes), softmax, rows in dev order
    folds/fold<k>/oof_rows.npy            int32 positions of those rows in dev order
    folds/fold<k>/fold_test_<label>.npy   float16 (997, n_classes), softmax of the fold-k model
    folds/fold<k>/meta.json               config, per-epoch history, best epoch, scores; written last = fold done
    oof_<label>.npy                       float16 (5647, n_classes), softmax, dev order
    test_<label>.npy                      float16 (997, n_classes), mean of the 5 fold models
    config.json, oof_scores.json          run metadata; fhd.score_subtasks on the OOF argmax
    logs/worker<i>.log                    output of the fold workers (only with several GPUs)

A partial run (``"complete": false`` in both json files) writes the same run-level files, with all-zero OOF rows for
the folds it lacks and the test mean over its own folds only; merge the parts before using them in Stage D.

The probabilities are the softmax of the raw head logits. With loss "la" the prior enters only the training loss,
so the saved probabilities are already prior-corrected ("balanced", Menon et al., 2021).

Folds whose meta.json exists are skipped (resume after a Kaggle time-out). ``merge_runs`` combines partial runs,
for example folds 0-2 from one Kaggle account and folds 3-4 from another. With several GPUs (Kaggle T4 x2) the
folds are trained in parallel, one worker process per GPU, which doubles the throughput per quota hour without any
gradient traffic between the GPUs.
"""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
import platform
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import LABELS, ROOT, encode, load_dev, load_label_vocab, load_test
from .metrics import score_subtasks

N_FOLDS = 5
FALLBACK_WORDS = 400
SMOKE_MODEL = "hf-internal-testing/tiny-random-DebertaV2Model"
LOSSES = ("la", "focal", "ce")
# Settings that must agree between the folds of one run (checked on resume and merge); others only warn.
LOSS_KEYS = {"la": ("tau", "prior_smoothing"), "focal": ("gamma", "cb_beta", "cb_norm"), "ce": ()}
SOFT_KEYS = ("lr", "head_lr", "epochs", "batch", "grad_acc", "seed", "dropout", "augment_csv", "train_limit")


# --------------------------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class RunConfig:
    """All settings of one Stage A run (one backbone, one loss, up to five folds)."""

    run_name: str = "A1-debv3l-la"
    model: str = "microsoft/deberta-v3-large"
    folds: Sequence[int] = (0, 1, 2, 3, 4)
    loss: str = "la"                  # "la", "focal" or "ce"
    max_len: int = 512
    lr: float = 2e-5
    head_lr: Optional[float] = None   # learning rate of the four heads; None = same as lr
    epochs: int = 5
    batch: int = 2                    # reports per forward pass (one GPU)
    grad_acc: int = 8                 # batch * grad_acc = effective batch (16)
    seed: int = 42
    pooling: str = "mean"             # "mean" (attention-masked mean) or "cls" (first token)
    dropout: float = 0.1              # dropout on the pooled vector, before the heads
    tau: float = 1.0                  # logit-adjustment strength (Table 4.2: 0.5 or 1.0)
    prior_smoothing: float = 1.0      # additive smoothing of the class counts for the priors
    gamma: float = 2.0                # focal-loss focusing parameter (Table 4.2: 1 or 2)
    cb_beta: float = 0.999            # effective-number beta for the focal-loss class weights
    cb_norm: str = "samples"          # "samples": mean weight over training reports = 1; "classes": Cui et al.
    task_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0)   # lambda_t, in LABELS order
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    patience: int = 2                 # epochs without improvement of the fold score before stopping
    eval_batch: int = 16
    fp16: bool = True                 # autocast + GradScaler; only used on GPU
    workers: Optional[int] = None     # folds trained in parallel, one process per GPU; None = one per visible GPU
    grad_ckpt: bool = False           # gradient checkpointing: less memory, about 30% slower
    input: str = "auto"               # "auto", "preprocess" (fhd.preprocess.build_input) or "fallback"
    augment_csv: Optional[str] = None  # A5: data/augmented.csv (Stage B); rows used only when fold != k
    train_limit: Optional[int] = None  # SMOKE: at most this many training reports per fold
    time_budget_h: Optional[float] = 11.0  # stop starting new folds / epochs that would end after this
    save_weights: bool = False        # also save the best weights of each fold (fp16, ~0.9 GB for a large model)
    smoke: bool = False
    log_every: int = 50               # optimizer steps between progress lines

    def __post_init__(self):
        self.folds = tuple(int(k) for k in self.folds)
        self.task_weights = tuple(float(w) for w in self.task_weights)
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {self.loss!r}")
        if self.pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {self.pooling!r}")
        if self.cb_norm not in ("samples", "classes", "none"):
            raise ValueError(f"cb_norm must be 'samples', 'classes' or 'none', got {self.cb_norm!r}")
        if self.input not in ("auto", "preprocess", "fallback"):
            raise ValueError(f"input must be 'auto', 'preprocess' or 'fallback', got {self.input!r}")
        if not set(self.folds) <= set(range(N_FOLDS)) or len(set(self.folds)) != len(self.folds):
            raise ValueError(f"folds must be distinct values in 0..{N_FOLDS - 1}, got {self.folds}")
        if len(self.task_weights) != len(LABELS):
            raise ValueError("task_weights needs one weight per label")
        if self.batch < 1 or self.grad_acc < 1 or self.epochs < 1:
            raise ValueError("batch, grad_acc and epochs must be at least 1")

    @property
    def effective_batch(self) -> int:
        return self.batch * self.grad_acc

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["folds"], d["task_weights"] = list(self.folds), list(self.task_weights)
        d["effective_batch"] = self.effective_batch
        return d


def log(*args):
    print(*args, flush=True)


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min"


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------------------------

def _find_file(root: str, name: str, preferred: Sequence[str], max_depth: int = 4) -> str:
    """``root/preferred`` if it exists, otherwise the first file called ``name`` at most ``max_depth`` levels below."""
    first = os.path.join(root, *preferred)
    if os.path.isfile(first):
        return first
    root = os.path.abspath(root)
    base_depth = root.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in ("outputs", "__pycache__"))
        if dirpath.count(os.sep) - base_depth >= max_depth:
            dirnames[:] = []
        if name in filenames:
            return os.path.join(dirpath, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def resolve_paths(data_root: Optional[str] = None) -> dict:
    """Locate the official CSVs, data/folds.csv and data/labels.json.

    ``data_root`` is the repository root or the Kaggle dataset ``fhd-shared``; by default the parent folder of the
    ``fhd`` package. The CSVs are looked up in ``data/raw/`` first, then anywhere below ``data_root``."""
    root = data_root or ROOT
    train_csv = _find_file(root, "incidents_train.csv", ("data", "raw", "incidents_train.csv"))
    raw_dir = os.path.dirname(train_csv)
    for split in ("valid", "test"):
        if not os.path.isfile(os.path.join(raw_dir, f"incidents_{split}.csv")):
            raise FileNotFoundError(f"incidents_{split}.csv is not next to {train_csv}")
    return {"raw_dir": raw_dir,
            "folds_path": _find_file(root, "folds.csv", ("data", "folds.csv")),
            "labels_path": _find_file(root, "labels.json", ("data", "labels.json"))}


def load_data(paths: dict):
    """(dev, test, vocab): dev in canonical order with the fold column, test without labels, class lists."""
    dev = load_dev(raw_dir=paths["raw_dir"], folds_path=paths["folds_path"])
    if "fold" not in dev.columns:
        raise RuntimeError(f"no fold column: {paths['folds_path']} was not found")
    test = load_test(raw_dir=paths["raw_dir"])   # never with_labels=True here
    vocab = load_label_vocab(paths["labels_path"])
    return dev, test, vocab


def n_classes_of(vocab: dict) -> list:
    return [len(vocab[label]) for label in LABELS]


def get_input_builder(mode: str = "auto"):
    """Return (name, build_input, source_hash). ``build_input`` is None for the fallback input
    (title + separator + first 400 words of the text)."""
    if mode == "fallback":
        return "fallback", None, None
    try:
        from . import preprocess
        builder = preprocess.build_input
    except Exception as exc:  # module missing (WS1 not merged yet) or broken
        if mode == "preprocess":
            raise RuntimeError("input='preprocess' but fhd.preprocess.build_input cannot be imported") from exc
        log(f"fhd.preprocess.build_input not available ({type(exc).__name__}: {exc}); "
            f"using the fallback input: title + separator + first {FALLBACK_WORDS} words of the text")
        return "fallback", None, None
    digest = None
    src = getattr(preprocess, "__file__", None)
    if src and os.path.isfile(src):
        with open(src, "rb") as f:
            digest = hashlib.sha1(f.read()).hexdigest()[:12]
    return "fhd.preprocess.build_input", builder, digest


_builder_warnings = {"truncated": 0}


def _ids_from_builder(out, tokenizer, max_len: int) -> list:
    """Token ids from whatever build_input returns: a string, a (title, context) pair, a dict / BatchEncoding with
    input_ids, or a list of ids."""
    if isinstance(out, str):
        ids = tokenizer(out, truncation=True, max_length=max_len)["input_ids"]
    elif isinstance(out, (tuple, list)) and len(out) == 2 and all(isinstance(s, str) for s in out):
        ids = tokenizer(out[0], out[1], truncation="longest_first", max_length=max_len)["input_ids"]
    elif hasattr(out, "keys") and "input_ids" in out:
        ids = out["input_ids"]
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        if ids and isinstance(ids[0], (list, tuple)):
            if len(ids) != 1:
                raise ValueError("build_input returned a batch; expected one report")
            ids = list(ids[0])
    elif isinstance(out, (list, tuple, np.ndarray)) and len(out) and isinstance(out[0], (int, np.integer)):
        ids = [int(i) for i in out]
    else:
        raise TypeError(f"cannot interpret the output of build_input: {type(out).__name__}")
    ids = [int(i) for i in ids]
    if len(ids) > max_len:   # keep the closing special token
        _builder_warnings["truncated"] += 1
        ids = ids[: max_len - 1] + ids[-1:]
    return ids


def fallback_text(text: str, n_words: int = FALLBACK_WORDS) -> str:
    return " ".join(str(text).split()[:n_words])


def encode_reports(df: pd.DataFrame, tokenizer, max_len: int, builder: Optional[Callable] = None) -> list:
    """Token ids (one int32 array per report) for a DataFrame with title and text columns.

    Without ``builder``: the tokenizer's pair encoding of (title, first 400 words of text), i.e. title, the
    model's separator token, then the text, truncated to ``max_len`` tokens. (Every word gives at least one token,
    so with max_len < 400 the first max_len words give the same ids with less work.)"""
    titles = df["title"].fillna("").astype(str).tolist()
    texts = df["text"].fillna("").astype(str).tolist()
    if builder is None:
        n_words = min(FALLBACK_WORDS, max_len)
        enc = tokenizer(titles, [fallback_text(t, n_words) for t in texts], truncation="longest_first",
                        max_length=max_len)
        return [np.asarray(ids, dtype=np.int32) for ids in enc["input_ids"]]
    out = []
    for title, text in zip(titles, texts):
        try:
            res = builder(title, text, tokenizer, max_len=max_len)
        except TypeError:
            res = builder(title, text, tokenizer, max_len)
        out.append(np.asarray(_ids_from_builder(res, tokenizer, max_len), dtype=np.int32))
    return out


def collate(seqs: Sequence[np.ndarray], pad_id: int, multiple: int = 8):
    """Right-pad a list of id arrays to the longest one (rounded up to a multiple of 8)."""
    longest = max(len(s) for s in seqs)
    width = int(math.ceil(longest / multiple) * multiple) if multiple else longest
    ids = np.full((len(seqs), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
        mask[i, : len(s)] = 1
    return torch.from_numpy(ids), torch.from_numpy(mask)


def load_augmented(path: str, vocab: dict) -> pd.DataFrame:
    """Stage B synthetic reports (data/augmented.csv) whose four labels are all in the vocabulary."""
    aug = pd.read_csv(path)
    missing = {"fold", "title", "text", *LABELS} - set(aug.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    ok = np.ones(len(aug), dtype=bool)
    for label in LABELS:
        ok &= encode(aug[label], vocab[label]) >= 0
    if not ok.all():
        log(f"augmented data: dropping {(~ok).sum()} rows with labels outside data/labels.json")
    return aug[ok].reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------------

def pool(hidden: torch.Tensor, mask: torch.Tensor, how: str = "mean") -> torch.Tensor:
    hidden = hidden.float()
    if how == "cls":
        return hidden[:, 0]
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


class MultiTaskEncoder(nn.Module):
    """Shared transformer encoder -> pooling -> dropout -> one linear head per label (LABELS order).
    forward() returns a tuple of four logit tensors; fp16 autocast is applied inside when ``amp`` is set."""

    def __init__(self, backbone: nn.Module, n_classes: Sequence[int], pooling: str = "mean",
                 dropout: float = 0.1, amp: bool = False):
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.amp = amp
        self.dropout = nn.Dropout(dropout)
        hidden = backbone.config.hidden_size
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for n in n_classes])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
        with ctx:
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            pooled = self.dropout(pool(hidden, attention_mask, self.pooling))
            return tuple(head(pooled) for head in self.heads)


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


def backbone_factory(model_name: str) -> Callable[[], nn.Module]:
    """Function that returns a freshly loaded pretrained backbone (called once per fold)."""
    from transformers import AutoConfig, AutoModel
    config = AutoConfig.from_pretrained(model_name)
    if hasattr(config, "reference_compile"):   # ModernBERT in transformers 4.x: no torch.compile (fails on P100)
        config.reference_compile = False

    def make() -> nn.Module:
        return AutoModel.from_pretrained(model_name, config=config).float()
    return make


def effective_max_len(max_len: int, tokenizer) -> int:
    limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(limit, int) and 0 < limit < 100_000 and limit < max_len:
        log(f"max_len {max_len} > tokenizer limit {limit}: using {limit}")
        return limit
    return max_len


# --------------------------------------------------------------------------------------------------------------------
# Losses (proposal Section 3.2)
# --------------------------------------------------------------------------------------------------------------------

def class_counts(y: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(y)
    return np.bincount(y[y >= 0], minlength=n_classes).astype(np.float64)


def class_priors(counts: np.ndarray, smoothing: float = 1.0) -> np.ndarray:
    """pi_c = (n_c + s) / (N + s C): training-fold class frequencies with additive smoothing, so that classes absent
    from the training fold get a small non-zero prior."""
    p = np.asarray(counts, dtype=np.float64) + smoothing
    if p.sum() <= 0:
        raise ValueError("no training labels")
    return p / p.sum()


def effective_number_weights(counts: np.ndarray, beta: float = 0.999, norm: str = "samples") -> np.ndarray:
    """Class weights 1 / E_n with E_n = (1 - beta^n) / (1 - beta) (Cui et al., 2019); 0 for classes with n = 0
    (no training report carries them, so the weight is never used).

    norm="samples": rescaled so that the mean weight over the training reports is 1, which keeps every head's loss on
    the scale of plain cross-entropy (so lambda_t = 1 keeps its meaning in the multi-task sum);
    norm="classes": rescaled to sum to the number of classes present (Cui et al.); norm="none": raw 1 / E_n."""
    counts = np.asarray(counts, dtype=np.float64)
    seen = counts > 0
    w = np.zeros_like(counts)
    if beta >= 1.0:
        w[seen] = 1.0 / counts[seen]
    else:
        w[seen] = (1.0 - beta) / (1.0 - np.power(beta, counts[seen]))
    if norm == "samples":
        w *= counts.sum() / (w * counts).sum()
    elif norm == "classes":
        w *= seen.sum() / w.sum()
    elif norm != "none":
        raise ValueError(f"unknown norm {norm!r}")
    return w


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Eq. (3.3)."""
    return F.cross_entropy(logits.float(), target)


def logit_adjusted_ce(logits: torch.Tensor, target: torch.Tensor, log_prior: torch.Tensor,
                      tau: float = 1.0) -> torch.Tensor:
    """Eq. (3.5): cross-entropy on f(x) + tau * log(pi) (Menon et al., 2021)."""
    return F.cross_entropy(logits.float() + tau * log_prior, target)


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0,
               weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eq. (3.4): mean over the batch of -alpha_y (1 - p_y)^gamma log p_y (Lin et al., 2017)."""
    logp = F.log_softmax(logits.float(), dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
    loss = -torch.pow((1.0 - logp.exp()).clamp(min=0.0), gamma) * logp
    if weight is not None:
        loss = loss * weight[target]
    return loss.mean()


class MultiTaskLoss:
    """L = sum_t lambda_t L_t over the four heads (Eq. 3.7). Priors and class weights come from ``train_y``
    (the labels of the training fold, plus synthetic rows if any)."""

    def __init__(self, kind: str, train_y: Sequence[np.ndarray], n_classes: Sequence[int], device,
                 tau: float = 1.0, prior_smoothing: float = 1.0, gamma: float = 2.0, cb_beta: float = 0.999,
                 cb_norm: str = "samples", task_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0)):
        if kind not in LOSSES:
            raise ValueError(f"unknown loss {kind!r}")
        self.kind, self.tau, self.gamma = kind, tau, gamma
        self.task_weights = list(task_weights)
        self.log_priors, self.weights = [], []
        for y, n in zip(train_y, n_classes):
            counts = class_counts(y, n)
            prior = class_priors(counts, prior_smoothing)
            self.log_priors.append(torch.tensor(np.log(np.maximum(prior, 1e-12)), dtype=torch.float32, device=device))
            self.weights.append(torch.tensor(effective_number_weights(counts, cb_beta, cb_norm),
                                             dtype=torch.float32, device=device))

    def head_loss(self, t: int, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.kind == "la":
            return logit_adjusted_ce(logits, target, self.log_priors[t], self.tau)
        if self.kind == "focal":
            return focal_loss(logits, target, self.gamma, self.weights[t])
        return cross_entropy(logits, target)

    def __call__(self, logits: Sequence[torch.Tensor], targets: Sequence[torch.Tensor]):
        parts = [self.head_loss(t, lg, tg) for t, (lg, tg) in enumerate(zip(logits, targets))]
        total = sum(w * p for w, p in zip(self.task_weights, parts))
        return total, parts


# --------------------------------------------------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------------------------------------------------

def pick_device() -> torch.device:
    if not torch.cuda.is_available():
        log("No GPU visible: running on CPU (only sensible for SMOKE runs).")
        return torch.device("cpu")
    device = torch.device("cuda")
    try:
        (torch.ones(8, device=device) * 2).sum().item()
    except RuntimeError as exc:
        raise RuntimeError(
            f"This PyTorch build cannot run on {torch.cuda.get_device_name(0)} ({exc}). On Kaggle use the accelerator "
            "'GPU T4 x2': Kaggle's PyTorch needs compute capability 7.0 or higher and the P100 is 6.0.") from exc
    return device


def environment_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpus": []}
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = None
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def param_groups(model: MultiTaskEncoder, cfg: RunConfig) -> list:
    """AdamW groups: no weight decay on biases and norm weights (1-D tensors); optional separate head LR."""
    head_lr = cfg.head_lr if cfg.head_lr else cfg.lr
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = (name.startswith("heads."), p.ndim >= 2)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": head_lr if is_head else cfg.lr,
             "weight_decay": cfg.weight_decay if decay else 0.0}
            for (is_head, decay), ps in groups.items()]


def linear_warmup_schedule(optimizer, warmup_steps: int, total_steps: int):
    """Linear warm-up to the base LR, then linear decay to 0 (same formula as transformers'
    get_linear_schedule_with_warmup)."""
    def factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):   # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict_proba(net: nn.Module, seqs: Sequence[np.ndarray], n_classes: Sequence[int], device,
                  pad_id: int, batch_size: int = 16) -> list:
    """Softmax probabilities (float32) per head for a list of id arrays; batches are sorted by length."""
    net.eval()
    out = [np.zeros((len(seqs), n), dtype=np.float32) for n in n_classes]
    order = np.argsort([-len(s) for s in seqs], kind="stable")
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        ids, mask = collate([seqs[i] for i in idx], pad_id)
        logits = net(ids.to(device), mask.to(device))
        for o, lg in zip(out, logits):
            o[idx] = torch.softmax(lg.float(), dim=-1).cpu().numpy()
    return out


def decode(probs: Sequence[np.ndarray], vocab: dict) -> pd.DataFrame:
    """Argmax label strings per head (exactly as in data/labels.json)."""
    return pd.DataFrame({label: np.asarray(vocab[label], dtype=object)[np.asarray(p).argmax(1)]
                         for label, p in zip(LABELS, probs)})


def official_scores(true_df: pd.DataFrame, probs: Sequence[np.ndarray], vocab: dict) -> dict:
    """fhd.score_subtasks on the argmax predictions, plus score = (ST1 + ST2) / 2 (the early-stopping target)."""
    scores = score_subtasks(true_df.reset_index(drop=True), decode(probs, vocab))
    scores = {k: float(v) for k, v in scores.items()}
    scores["score"] = (scores["ST1"] + scores["ST2"]) / 2
    return scores


# --------------------------------------------------------------------------------------------------------------------
# One fold
# --------------------------------------------------------------------------------------------------------------------

def fold_dir_of(run_dir: str, fold: int) -> str:
    return os.path.join(run_dir, "folds", f"fold{fold}")


def save_fold(fold_dir: str, oof_rows: np.ndarray, oof_probs: Sequence[np.ndarray],
              test_probs: Sequence[np.ndarray], meta: dict, state_dict: Optional[dict] = None) -> None:
    """Write one fold's outputs; meta.json is written last and marks the fold as done."""
    os.makedirs(fold_dir, exist_ok=True)
    for label, p in zip(LABELS, oof_probs):
        np.save(os.path.join(fold_dir, f"fold_oof_{label}.npy"), np.asarray(p, dtype=np.float16))
    np.save(os.path.join(fold_dir, "oof_rows.npy"), np.asarray(oof_rows, dtype=np.int32))
    for label, p in zip(LABELS, test_probs):
        np.save(os.path.join(fold_dir, f"fold_test_{label}.npy"), np.asarray(p, dtype=np.float16))
    if state_dict is not None:
        half = {k: (v.half() if v.is_floating_point() else v).contiguous() for k, v in state_dict.items()}
        try:
            from safetensors.torch import save_file
            save_file(half, os.path.join(fold_dir, "model_fp16.safetensors"))
        except Exception as exc:   # shared tensors or safetensors missing
            log(f"safetensors failed ({exc}); saving with torch.save")
            torch.save(half, os.path.join(fold_dir, "model_fp16.pt"))
    write_json(os.path.join(fold_dir, "meta.json"), meta)


def train_fold(cfg: RunConfig, fold: int, data: dict, tokenizer, make_backbone: Callable[[], nn.Module],
               device: torch.device, run_dir: str, run_info: dict, deadline: Optional[float] = None) -> dict:
    """Train fold ``fold`` (validation = dev rows with fold == k), predict OOF and test, save; returns meta."""
    t_fold = time.time()
    dev, vocab = data["dev"], data["vocab"]
    n_classes = n_classes_of(vocab)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    set_seed(cfg.seed + fold)
    rng = np.random.default_rng(cfg.seed + fold)

    fold_arr = dev["fold"].to_numpy()
    tr_rows = np.flatnonzero(fold_arr != fold)
    va_rows = np.flatnonzero(fold_arr == fold)
    if cfg.train_limit:
        tr_rows = np.sort(rng.choice(tr_rows, size=min(cfg.train_limit, len(tr_rows)), replace=False))
    train_seqs = [data["ids_dev"][i] for i in tr_rows]
    train_y = [y[tr_rows] for y in data["y_dev"]]
    n_aug = 0
    if data.get("aug") is not None:
        aug = data["aug"]
        keep = np.flatnonzero(aug["fold"] != fold)   # a synthetic report never trains its source report's fold
        train_seqs += [aug["ids"][i] for i in keep]
        train_y = [np.concatenate([ty, ay[keep]]) for ty, ay in zip(train_y, aug["y"])]
        n_aug = len(keep)
    val_seqs = [data["ids_dev"][i] for i in va_rows]
    val_true = dev.iloc[va_rows]

    use_amp = bool(cfg.fp16 and device.type == "cuda")
    criterion = MultiTaskLoss(cfg.loss, train_y, n_classes, device, tau=cfg.tau,
                              prior_smoothing=cfg.prior_smoothing, gamma=cfg.gamma, cb_beta=cfg.cb_beta,
                              cb_norm=cfg.cb_norm, task_weights=cfg.task_weights)
    backbone = make_backbone()
    if cfg.grad_ckpt:
        try:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            backbone.gradient_checkpointing_enable()
    model = MultiTaskEncoder(backbone, n_classes, cfg.pooling, cfg.dropout, amp=use_amp).to(device)
    net = model
    optimizer = torch.optim.AdamW(param_groups(model, cfg), lr=cfg.lr, eps=1e-6)
    n_micro = math.ceil(len(train_seqs) / cfg.batch)
    steps_per_epoch = math.ceil(n_micro / cfg.grad_acc)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = linear_warmup_schedule(optimizer, int(round(cfg.warmup_ratio * total_steps)), total_steps)
    scaler = make_scaler(use_amp)
    log(f"\n=== fold {fold}: {len(tr_rows)} training reports (+{n_aug} synthetic), {len(va_rows)} held-out | "
        f"{steps_per_epoch} optimizer steps/epoch, effective batch {cfg.effective_batch}, "
        f"{'fp16' if use_amp else 'fp32'} on " + (torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"))

    history, epoch_secs = [], []
    best, best_state, best_val = None, None, None
    bad_epochs, time_limited, nonfinite_total = 0, False, 0
    est_test_secs = 0.0
    for epoch in range(1, cfg.epochs + 1):
        if deadline is not None and epoch_secs and time.time() + 1.1 * max(epoch_secs) + est_test_secs > deadline:
            time_limited = True
            log(f"fold {fold}: time budget reached, stopping after epoch {epoch - 1} (best epoch {best['epoch']})")
            break
        t_epoch = time.time()
        net.train()
        perm = rng.permutation(len(train_seqs))
        micro = [perm[i:i + cfg.batch] for i in range(0, len(perm), cfg.batch)]
        loss_sum, part_sums, n_seen, nonfinite = 0.0, np.zeros(len(LABELS)), 0, 0
        for step, start in enumerate(range(0, len(micro), cfg.grad_acc), start=1):
            group = micro[start:start + cfg.grad_acc]
            group_size = sum(len(mb) for mb in group)
            backward_done = False
            for mb in group:
                ids, mask = collate([train_seqs[i] for i in mb], pad_id)
                targets = [torch.as_tensor(y[mb], dtype=torch.long, device=device) for y in train_y]
                logits = net(ids.to(device, non_blocking=True), mask.to(device, non_blocking=True))
                loss, parts = criterion(logits, targets)
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                scaler.scale(loss * (len(mb) / group_size)).backward()   # mean over the accumulated reports
                backward_done = True
                loss_sum += loss.item() * len(mb)
                part_sums += np.array([p.item() for p in parts]) * len(mb)
                n_seen += len(mb)
            if backward_done:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)   # skipped by the scaler if fp16 gradients overflowed
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if cfg.log_every and (step % cfg.log_every == 0 or step == steps_per_epoch):
                done = time.time() - t_epoch
                log(f"  fold {fold} epoch {epoch} step {step}/{steps_per_epoch} | loss {loss_sum / max(n_seen, 1):.4f}"
                    f" | lr {scheduler.get_last_lr()[0]:.2e} | {_minutes(done)}, epoch ETA "
                    f"{_minutes(done / step * (steps_per_epoch - step))}")
        nonfinite_total += nonfinite
        if nonfinite > 0.1 * len(micro):
            raise RuntimeError(f"fold {fold} epoch {epoch}: {nonfinite} of {len(micro)} batches had a non-finite "
                               "loss. Lower LR (e.g. 1e-5), keep gradient clipping, or set FP16 = False.")
        t_val = time.time()
        val_probs = predict_proba(net, val_seqs, n_classes, device, pad_id, cfg.eval_batch)
        val_secs = time.time() - t_val
        est_test_secs = val_secs * len(data["ids_test"]) / max(len(val_seqs), 1)
        scores = official_scores(val_true, val_probs, vocab)
        epoch_secs.append(time.time() - t_epoch)
        improved = best is None or scores["score"] > best["score"]
        history.append({"epoch": epoch, "train_loss": loss_sum / max(n_seen, 1),
                        "train_loss_heads": dict(zip(LABELS, (part_sums / max(n_seen, 1)).tolist())),
                        "nonfinite_batches": nonfinite, "lr_end": scheduler.get_last_lr()[0],
                        "val": scores, "improved": improved, "minutes": epoch_secs[-1] / 60,
                        "val_minutes": val_secs / 60})
        log(f"fold {fold} epoch {epoch}/{cfg.epochs}: loss {history[-1]['train_loss']:.4f} | held-out ST1 "
            f"{scores['ST1']:.4f} ST2 {scores['ST2']:.4f} score {scores['score']:.4f}"
            f"{' (best)' if improved else ''} | {_minutes(epoch_secs[-1])}")
        if improved:
            best = {"epoch": epoch, "score": scores["score"], "scores": scores}
            best_state = None   # release the previous copy first (1.7 GB of CPU RAM for a large model)
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_val = val_probs
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                log(f"fold {fold}: early stopping after epoch {epoch} (best epoch {best['epoch']})")
                break

    model.load_state_dict(best_state)
    t_test = time.time()
    test_probs = predict_proba(net, data["ids_test"], n_classes, device, pad_id, cfg.eval_batch)
    meta = {"fold": fold, "run_name": cfg.run_name, "config": run_info["config"],
            "input_builder": run_info["input_builder"], "input_builder_hash": run_info["input_builder_hash"],
            "max_len_effective": run_info["max_len_effective"], "env": run_info["env"],
            "best_epoch": best["epoch"], "best_score": best["score"], "scores": best["scores"],
            "epochs_run": len(history), "time_limited": time_limited, "nonfinite_batches": nonfinite_total,
            "n_train": int(len(tr_rows)), "n_train_synthetic": int(n_aug), "n_valid": int(len(va_rows)),
            "n_test": len(data["ids_test"]), "minutes": (time.time() - t_fold) / 60,
            "test_minutes": (time.time() - t_test) / 60, "history": history,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_fold(fold_dir_of(run_dir, fold), va_rows, best_val, test_probs, meta,
              best_state if cfg.save_weights else None)
    log(f"fold {fold} done: best epoch {best['epoch']}, held-out ST1 {best['scores']['ST1']:.4f} "
        f"ST2 {best['scores']['ST2']:.4f} | {_minutes(time.time() - t_fold)}")
    del net, model, backbone, optimizer, scaler, best_state, criterion
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


# --------------------------------------------------------------------------------------------------------------------
# Collecting, merging and finalising folds
# --------------------------------------------------------------------------------------------------------------------

def _fold_files_ok(fold_dir: str) -> bool:
    names = ["meta.json", "oof_rows.npy"] + [f"fold_{p}_{label}.npy" for p in ("oof", "test") for label in LABELS]
    return all(os.path.isfile(os.path.join(fold_dir, n)) for n in names)


def find_folds(dirs: Sequence[str]) -> list:
    """All finished fold directories (``fold<k>/`` with meta.json and every array) below ``dirs``, in order."""
    found, seen = [], set()
    for d in dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"{d} does not exist")
        for dirpath, dirnames, filenames in os.walk(d):
            dirnames.sort()
            name = os.path.basename(os.path.normpath(dirpath))
            if re.fullmatch(r"fold\d+", name) and "meta.json" in filenames and _fold_files_ok(dirpath):
                real = os.path.realpath(dirpath)
                if real not in seen:
                    seen.add(real)
                    found.append((int(read_json(os.path.join(dirpath, "meta.json"))["fold"]), dirpath))
    return found


def _critical_settings(meta: dict) -> dict:
    """Settings that must be identical for all folds of one run (a meta.json, or the run_info of a new fold)."""
    cfg = meta.get("config", {})
    out = {"model": cfg.get("model"), "loss": cfg.get("loss"), "pooling": cfg.get("pooling"),
           "smoke": cfg.get("smoke"), "max_len_effective": meta.get("max_len_effective"),
           "input_builder": meta.get("input_builder")}
    out.update({k: cfg.get(k) for k in LOSS_KEYS.get(cfg.get("loss"), ())})
    return out


def check_compatible(metas: Sequence[tuple], strict: bool = True) -> None:
    """``metas``: list of (name, meta). All must share backbone, loss (and its parameters), pooling, input builder
    and effective max length; differences in learning rate, epochs, batch, seed, ... only print a warning."""
    if not metas:
        return
    ref_name, ref = metas[0]
    ref_crit, ref_cfg = _critical_settings(ref), ref.get("config", {})
    for name, meta in metas[1:]:
        crit, cfg = _critical_settings(meta), meta.get("config", {})
        diff = {k: (crit.get(k), ref_crit.get(k)) for k in sorted(set(crit) | set(ref_crit))
                if crit.get(k) != ref_crit.get(k)}
        if diff:
            msg = f"{name} is not compatible with {ref_name}: " + ", ".join(
                f"{k}={a!r} vs {b!r}" for k, (a, b) in diff.items())
            if strict:
                raise ValueError(msg + ". Use a new RUN_NAME (or merge_runs(..., allow_mismatch=True)).")
            log("WARNING: " + msg)
        for key in SOFT_KEYS:
            if cfg.get(key) != ref_cfg.get(key):
                log(f"WARNING: {name} has {key}={cfg.get(key)!r}, {ref_name} has {ref_cfg.get(key)!r}")
        if meta.get("input_builder_hash") != ref.get("input_builder_hash"):
            log(f"WARNING: {name} and {ref_name} used different versions of fhd/preprocess.py")


def _choose_folds(found: list) -> dict:
    """One directory per fold: a fold that was not cut by the time budget wins, otherwise the first one listed."""
    chosen = {}
    for fold, path in found:
        meta = read_json(os.path.join(path, "meta.json"))
        if fold not in chosen:
            chosen[fold] = (path, meta)
        elif chosen[fold][1].get("time_limited") and not meta.get("time_limited"):
            log(f"fold {fold}: using {path} (complete) instead of {chosen[fold][0]} (time-limited)")
            chosen[fold] = (path, meta)
        else:
            log(f"fold {fold}: ignoring duplicate {path}")
    return chosen


def _install_folds(chosen: dict, run_dir: str) -> None:
    for fold, (src, _) in sorted(chosen.items()):
        dst = fold_dir_of(run_dir, fold)
        if os.path.isdir(dst) and os.path.realpath(dst) == os.path.realpath(src):
            continue
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        log(f"fold {fold}: copied from {src}")


def completed_folds(run_dir: str) -> dict:
    """{fold: meta} for the finished folds stored in ``run_dir/folds``."""
    out = {}
    folds_root = os.path.join(run_dir, "folds")
    for k in range(N_FOLDS):
        d = fold_dir_of(run_dir, k)
        if os.path.isdir(folds_root) and _fold_files_ok(d):
            out[k] = read_json(os.path.join(d, "meta.json"))
    return out


def finalize_run(run_dir: str, dev: pd.DataFrame, vocab: dict, extra_config: Optional[dict] = None) -> dict:
    """Write the run-level arrays, config.json and oof_scores.json from the finished folds in run_dir/folds.

    oof_<label>.npy has the 5,647 dev rows; test_<label>.npy is the mean over the finished folds. In a partial run
    (complete = false in both json files) the OOF rows of the missing folds are all zero (Stage C skips such rows)
    and the test mean covers only the finished folds: merge the runs before Stage D."""
    metas = completed_folds(run_dir)
    n_classes = n_classes_of(vocab)
    fold_arr = dev["fold"].to_numpy()
    per_fold, rows_all, probs_all, tests = {}, [], [[] for _ in LABELS], [[] for _ in LABELS]
    for k, meta in sorted(metas.items()):
        d = fold_dir_of(run_dir, k)
        rows = np.load(os.path.join(d, "oof_rows.npy"))
        if not np.array_equal(rows, np.flatnonzero(fold_arr == k)):
            raise ValueError(f"{d}: oof_rows does not match fold {k} of data/folds.csv")
        for t, label in enumerate(LABELS):
            oof = np.load(os.path.join(d, f"fold_oof_{label}.npy"))
            test = np.load(os.path.join(d, f"fold_test_{label}.npy"))
            if oof.shape != (len(rows), n_classes[t]) or test.shape[1] != n_classes[t]:
                raise ValueError(f"{d}: {label} arrays have shapes {oof.shape} / {test.shape}")
            probs_all[t].append(oof)
            tests[t].append(test)
        rows_all.append(rows)
        per_fold[k] = {"best_epoch": meta["best_epoch"], "epochs_run": meta["epochs_run"],
                       "time_limited": meta.get("time_limited", False), "minutes": meta.get("minutes"),
                       **{key: meta["scores"][key] for key in ("ST1", "ST2", "score")}}

    first = metas[min(metas)] if metas else {}
    config = dict(first.get("config", {}))
    complete = len(metas) == N_FOLDS
    config.update({"folds": sorted(metas), "input_builder": first.get("input_builder"),
                   "input_builder_hash": first.get("input_builder_hash"),
                   "max_len_effective": first.get("max_len_effective"), "labels": LABELS,
                   "n_classes": dict(zip(LABELS, n_classes)), "complete": complete,
                   "status": "complete" if complete else "partial",
                   "probabilities": "softmax of the raw head logits (prior-corrected when loss='la')",
                   "test_mean_over_folds": sorted(metas), "env": first.get("env")})
    if not complete:
        config["warning"] = ("partial run: OOF rows of the missing folds are zero and the test arrays average only "
                             "the folds listed; merge all five folds (merge_runs) before Stage D")
    if extra_config:
        config.update(extra_config)

    scores = {"run_name": config.get("run_name"), "complete": complete, "folds_done": sorted(metas),
              "per_fold": per_fold, "smoke": bool(config.get("smoke", False))}
    if metas:
        for t, label in enumerate(LABELS):
            full = np.zeros((len(dev), n_classes[t]), dtype=np.float16)
            for rows, p in zip(rows_all, probs_all[t]):
                full[rows] = p
            mean = np.mean([x.astype(np.float32) for x in tests[t]], axis=0).astype(np.float16)
            np.save(os.path.join(run_dir, f"oof_{label}.npy"), full)
            np.save(os.path.join(run_dir, f"test_{label}.npy"), mean)
        rows = np.concatenate(rows_all)
        order = np.argsort(rows)   # score in dev order
        part = official_scores(dev.iloc[rows[order]], [np.concatenate(p)[order] for p in probs_all], vocab)
        part["mean"] = part.pop("score")
        scores.update(part)
        scores["n_rows"] = int(len(rows))
        if complete:
            log(f"\nOOF (all {len(rows)} dev reports): ST1 {part['ST1']:.4f}  ST2 {part['ST2']:.4f}")
        else:
            scores["note"] = (f"partial run: scores on the {len(rows)} held-out rows of folds {sorted(metas)} only; "
                              "merge with the other folds (merge_runs) for the full OOF arrays")
            log(f"\nPartial run, folds {sorted(metas)}: ST1 {part['ST1']:.4f}  ST2 {part['ST2']:.4f} "
                f"on {len(rows)} rows")
    write_json(os.path.join(run_dir, "config.json"), config)
    write_json(os.path.join(run_dir, "oof_scores.json"), scores)
    return scores


def merge_runs(dirs: Sequence[str], out_dir: str, data_root: Optional[str] = None, run_name: Optional[str] = None,
               allow_mismatch: bool = False) -> dict:
    """Combine the finished folds found below ``dirs`` (partial runs of one configuration, e.g. folds 0-2 from one
    Kaggle account and 3-4 from another) into ``out_dir/<run_name>/``: per-fold folders, full OOF arrays
    (5647 rows, dev order) and fold-averaged test arrays once all five folds are there. Returns oof_scores."""
    dev, _, vocab = load_data(resolve_paths(data_root))
    chosen = _choose_folds(find_folds(dirs))
    if not chosen:
        raise FileNotFoundError(f"no finished folds below {list(dirs)}")
    metas = {k: m for k, (_, m) in chosen.items()}
    check_compatible([(f"fold {k} ({p})", m) for k, (p, m) in sorted(chosen.items())], strict=not allow_mismatch)
    run_name = run_name or metas[min(metas)]["run_name"]
    run_dir = os.path.join(out_dir, run_name)
    os.makedirs(os.path.join(run_dir, "folds"), exist_ok=True)
    _install_folds(chosen, run_dir)
    missing = sorted(set(range(N_FOLDS)) - set(chosen))
    if missing:
        log(f"merge_runs: folds {missing} are still missing")
    return finalize_run(run_dir, dev, vocab, {"run_name": run_name,
                                              "merged_from": {k: p for k, (p, _) in sorted(chosen.items())}})


# --------------------------------------------------------------------------------------------------------------------
# Whole run
# --------------------------------------------------------------------------------------------------------------------

def n_workers_for(cfg: RunConfig, n_todo: int) -> int:
    """Number of fold workers: ``cfg.workers`` or one per visible GPU, never more than GPUs or folds to train."""
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n = cfg.workers if cfg.workers is not None else max(n_gpu, 1)
    if n_gpu:
        n = min(n, n_gpu)
    return max(1, min(n, n_todo))


_WORKER_CODE = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "from fhd.stage_a import worker_main; worker_main(sys.argv[2])")


def _interpreter_flags() -> list:
    """Unbuffered UTF-8 output, plus the isolation flags of the current interpreter (e.g. -I)."""
    flags, f = ["-u", "-X", "utf8"], sys.flags
    if f.isolated:
        return flags + ["-I"]
    if f.ignore_environment:
        flags.append("-E")
    if f.no_user_site:
        flags.append("-s")
    if getattr(f, "safe_path", False):
        flags.append("-P")
    return flags


def _pump(i: int, stream, lines: queue.Queue) -> None:
    for line in iter(stream.readline, ""):
        lines.put((i, line))
    stream.close()
    lines.put((i, None))


def _run_workers(cfg: RunConfig, todo: Sequence[int], n_workers: int, input_mode: str, data_root: Optional[str],
                 out_dir: str, start_time: float, run_dir: str) -> list:
    """Train ``todo`` in ``n_workers`` subprocesses, one GPU each (folds dealt round-robin); stream their output
    with a [w<i>] prefix and keep it in run_dir/logs/worker<i>.log. Returns the indices of failed workers."""
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    log_dir = os.path.join(run_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    fhd_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lines, procs, logs = queue.Queue(), [], []
    try:
        for i in range(n_workers):
            folds = list(todo[i::n_workers])
            spec_path = os.path.join(log_dir, f"worker{i}.json")
            write_json(spec_path, {"config": {**cfg.to_dict(), "folds": folds, "workers": 1, "input": input_mode},
                                   "data_root": data_root, "out_dir": out_dir, "start_time": start_time})
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            if n_gpu:
                env["CUDA_VISIBLE_DEVICES"] = visible[i] if i < len(visible) else str(i)
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 2) // n_workers))
            logs.append(open(os.path.join(log_dir, f"worker{i}.log"), "w", encoding="utf-8"))
            proc = subprocess.Popen([sys.executable, *_interpreter_flags(), "-c", _WORKER_CODE, fhd_parent, spec_path],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=env, text=True, encoding="utf-8", errors="replace", bufsize=1)
            procs.append(proc)
            threading.Thread(target=_pump, args=(i, proc.stdout, lines), daemon=True).start()
            log(f"worker {i}: folds {folds} on {'GPU ' + env['CUDA_VISIBLE_DEVICES'] if n_gpu else 'CPU'} "
                f"(pid {proc.pid}, log {logs[-1].name})")
        open_streams = len(procs)
        while open_streams:          # print in this thread so that Jupyter shows the lines in the running cell
            i, line = lines.get()
            if line is None:
                open_streams -= 1
                continue
            logs[i].write(line)
            logs[i].flush()
            print(f"[w{i}] {line}", end="", flush=True)
        for proc in procs:
            proc.wait()
    except BaseException:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        raise
    finally:
        for f in logs:
            f.close()
    failed = [i for i, proc in enumerate(procs) if proc.returncode != 0]
    for i in failed:
        log(f"WARNING: worker {i} failed (exit code {procs[i].returncode}); its log is {logs[i].name}")
    return failed


def worker_main(spec_path: str) -> None:
    """Entry point of a fold worker subprocess (see _run_workers)."""
    spec = read_json(spec_path)
    run(RunConfig.from_dict(spec["config"]), data_root=spec["data_root"], out_dir=spec["out_dir"],
        start_time=spec["start_time"], finalize=False)


def run(cfg: RunConfig, data_root: Optional[str] = None, out_dir: str = "outputs", previous: Sequence[str] = (),
        tokenizer=None, make_backbone: Optional[Callable[[], nn.Module]] = None,
        start_time: Optional[float] = None, finalize: bool = True) -> dict:
    """Train the folds in ``cfg.folds`` that are not finished yet and finalise the run directory.

    previous: output folders of earlier partial runs of the same configuration; their finished folds are copied in
    first (resume after a time-out, or merge the folds of another account). With ``cfg.folds = ()`` nothing is
    trained and the call only merges and finalises. With several GPUs the folds are trained in parallel, one
    worker process per GPU (``cfg.workers``). ``tokenizer`` / ``make_backbone`` override the Hugging Face loading
    (used by the tests; forces a single in-process worker). ``start_time`` is the start of the session, for the
    time budget. Returns {"run_dir", "folds_done", "complete", "scores", "failed_workers"}."""
    t0 = start_time or time.time()
    deadline = t0 + cfg.time_budget_h * 3600 if cfg.time_budget_h else None
    paths = resolve_paths(data_root)
    dev, test, vocab = load_data(paths)
    out_dir = os.path.abspath(out_dir)
    run_dir = os.path.join(out_dir, cfg.run_name)
    os.makedirs(os.path.join(run_dir, "folds"), exist_ok=True)
    log(f"run {cfg.run_name}: {cfg.model}, loss {cfg.loss}, folds {list(cfg.folds)} -> {run_dir}")
    log(f"data: {len(dev)} dev / {len(test)} test reports from {paths['raw_dir']}")

    if previous:
        chosen = _choose_folds(find_folds(previous))
        chosen = {k: v for k, v in chosen.items() if not _fold_files_ok(fold_dir_of(run_dir, k))}
        here = completed_folds(run_dir)
        check_compatible([(f"fold {k} (this run)", m) for k, m in sorted(here.items())]
                         + [(f"fold {k} ({p})", m) for k, (p, m) in sorted(chosen.items())], strict=True)
        _install_folds(chosen, run_dir)
    done = completed_folds(run_dir)
    todo = [k for k in cfg.folds if k not in done]
    if done:
        log(f"finished folds already present: {sorted(done)}")
    if not todo:
        log("nothing to train")
        scores = finalize_run(run_dir, dev, vocab) if finalize else None
        return {"run_dir": run_dir, "folds_done": sorted(done), "complete": len(done) == N_FOLDS,
                "scores": scores, "failed_workers": []}

    # Input builder: keep the one of the folds already present so that a run never mixes two inputs.
    builder_name, builder, builder_hash = get_input_builder(cfg.input)
    if done and cfg.input == "auto":
        previous_builder = done[min(done)].get("input_builder")
        if previous_builder != builder_name:
            log(f"earlier folds used {previous_builder}; using it again for consistency")
            builder_name, builder, builder_hash = get_input_builder(
                "fallback" if previous_builder == "fallback" else "preprocess")

    custom = tokenizer is not None or make_backbone is not None
    if tokenizer is None:
        tokenizer = load_tokenizer(cfg.model)
    if make_backbone is None:
        make_backbone = backbone_factory(cfg.model)
    max_len = effective_max_len(cfg.max_len, tokenizer)
    run_info = {"config": cfg.to_dict(), "input_builder": builder_name, "input_builder_hash": builder_hash,
                "max_len_effective": max_len}
    if done:   # the new folds must match the finished ones (checked before the slow tokenisation)
        check_compatible([(f"fold {min(done)} (finished)", done[min(done)]), ("the current settings", run_info)],
                         strict=True)
    if finalize:
        write_json(os.path.join(run_dir, "config.json"), {**run_info["config"], "input_builder": builder_name,
                                                          "input_builder_hash": builder_hash,
                                                          "max_len_effective": max_len, "status": "running"})

    n_workers = 1 if custom else n_workers_for(cfg, len(todo))
    failed = []
    if n_workers > 1:
        log(f"{len(todo)} folds on {n_workers} parallel workers; loading {cfg.model} once to fill the download cache")
        del_me = make_backbone()
        del del_me
        gc.collect()
        failed = _run_workers(cfg, todo, n_workers, "fallback" if builder is None else "preprocess", data_root,
                              out_dir, t0, run_dir)
    else:
        _train_in_process(cfg, todo, dev, test, vocab, tokenizer, make_backbone, builder, run_info, run_dir,
                          deadline)

    done = completed_folds(run_dir)
    if not finalize:
        return {"run_dir": run_dir, "folds_done": sorted(done), "complete": len(done) == N_FOLDS, "scores": None,
                "failed_workers": failed}
    scores = finalize_run(run_dir, dev, vocab)
    log(f"finished folds: {sorted(done)}; total time {_minutes(time.time() - t0)}")
    if failed:
        log(f"WARNING: workers {failed} failed; folds {sorted(set(cfg.folds) - set(done))} are missing")
    return {"run_dir": run_dir, "folds_done": sorted(done), "complete": len(done) == N_FOLDS, "scores": scores,
            "failed_workers": failed}


def _train_in_process(cfg: RunConfig, todo: Sequence[int], dev: pd.DataFrame, test: pd.DataFrame, vocab: dict,
                      tokenizer, make_backbone: Callable[[], nn.Module], builder: Optional[Callable], run_info: dict,
                      run_dir: str, deadline: Optional[float]) -> None:
    """Tokenise once, then train the folds one after the other on this process's device."""
    device = pick_device()
    run_info = {**run_info, "env": environment_info()}
    max_len, builder_name = run_info["max_len_effective"], run_info["input_builder"]
    t_tok = time.time()
    ids_dev = encode_reports(dev, tokenizer, max_len, builder)
    ids_test = encode_reports(test, tokenizer, max_len, builder)
    lengths = np.array([len(x) for x in ids_dev])
    log(f"input: {builder_name}; {len(ids_dev) + len(ids_test)} reports tokenised in {time.time() - t_tok:.0f} s; "
        f"dev tokens median {np.median(lengths):.0f}, {np.mean(lengths >= max_len):.0%} at max_len {max_len}")
    if _builder_warnings["truncated"]:
        log(f"WARNING: build_input returned more than max_len tokens for {_builder_warnings['truncated']} reports")
    y_dev = [encode(dev[label], vocab[label]) for label in LABELS]
    if any((y < 0).any() for y in y_dev):
        raise ValueError("dev labels outside data/labels.json: wrong labels.json for this data")
    aug = None
    if cfg.augment_csv:
        aug_df = load_augmented(cfg.augment_csv, vocab)
        aug = {"fold": aug_df["fold"].to_numpy(),
               "ids": encode_reports(aug_df, tokenizer, max_len, builder),
               "y": [encode(aug_df[label], vocab[label]) for label in LABELS]}
        log(f"synthetic reports: {len(aug_df)} from {cfg.augment_csv}")
    data = {"dev": dev, "vocab": vocab, "ids_dev": ids_dev, "ids_test": ids_test, "y_dev": y_dev, "aug": aug}
    fold_secs = []
    for k in todo:
        if deadline is not None and fold_secs and time.time() + 1.05 * max(fold_secs) > deadline:
            log(f"time budget ({cfg.time_budget_h} h) would be exceeded: not starting folds "
                f"{list(todo[list(todo).index(k):])}. Resume them later with PREVIOUS_OUTPUTS.")
            break
        t_fold = time.time()
        train_fold(cfg, k, data, tokenizer, make_backbone, device, run_dir, run_info, deadline)
        fold_secs.append(time.time() - t_fold)


def describe_outputs(run_dir: str) -> pd.DataFrame:
    """Table of the .npy files of a run directory with their shapes and dtypes (for a quick check)."""
    rows = []
    for dirpath, _, filenames in os.walk(run_dir):
        for name in sorted(filenames):
            if name.endswith(".npy"):
                arr = np.load(os.path.join(dirpath, name), mmap_mode="r")
                rows.append({"file": os.path.relpath(os.path.join(dirpath, name), run_dir),
                             "shape": tuple(arr.shape), "dtype": str(arr.dtype)})
    return pd.DataFrame(rows)
