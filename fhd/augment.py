"""Stage B: LLM tail augmentation (proposal Section 4.4.2 and Table 4.2, HANDOVER Stage B).

Pipeline:
1. `tail_classes`: hazard and product classes with fewer than 10 dev reports.
2. `select_sources`: up to 2 source reports per tail class (reports that state the label first).
3. `build_jobs`: up to 5 prompts per source report, one per notice style, each asking for one JSON object
   {"title", "text"} that keeps the hazard and product strings unchanged. Qwen2.5-7B-Instruct samples them with
   temperature 0.8 (vLLM on Kaggle T4 x2, or transformers 4-bit; see `generate`).
4. `assemble`: parse, then the three filters of the proposal:
   (i) hazard and product strings, or close synonyms, are present (`label_present`); the hazard check is skipped
       for "implicit" hazards whose words appear in fewer than 30% of their own dev reports (e.g. "other",
       "processing"), because no string test is meaningful for them;
   (ii) a TF-IDF + linear SVM hazard-category classifier trained on dev predicts the source's hazard-category;
   (iii) no near-duplicate: TF-IDF cosine <= 0.95 to every dev report and to every synthetic report kept before;
   and finally at most 10 synthetic reports per tail class (paraphrases are taken round-robin over sources).
5. Output `data/augmented.csv`: source_split, source_idx, fold, title, text and the four labels. `fold` is the
   fold of the source report: a synthetic row may only train a model whose validation fold differs from it.

Test data are never read here.
"""
import html
import json
import math
import re

import numpy as np
import pandas as pd

from .data import LABELS
from .llm import clean_text, excerpt, render_chat

TAIL_THRESHOLD = 10
MAX_SOURCES = 2
N_PARAPHRASES = 5
MAX_PER_CLASS = 10
TEMPERATURE = 0.8
TOP_P = 0.95
MAX_NEW_TOKENS = 384
DUP_THRESHOLD = 0.95
EXPLICIT_MIN = 0.30
SOURCE_WORDS = 220
AUG_COLUMNS = ["source_split", "source_idx", "fold", "title", "text"] + LABELS

STYLES = (
    "as a US FDA company recall announcement",
    "as a USDA FSIS recall press release",
    "as a Canadian Food Inspection Agency recall warning",
    "as a UK Food Standards Agency product recall or allergy alert",
    "as an Australian or New Zealand food recall notice",
)

SYSTEM_PROMPT = ("You write realistic food recall notices for training a food-safety text classifier. "
                 "Answer with one JSON object only.")

USER_TEMPLATE = """Here is a food recall notice and its labels.

Labels:
- hazard category: {hazard_category}
- hazard: "{hazard}"
- product category: {product_category}
- product: "{product}"

Notice:
Title: {title}
Text: {text}

Write a new, different but realistic recall notice {style}.
Rules:
1. The recalled product is "{product}". Write these exact words in the title or the text.
2. The reason for the recall is the hazard "{hazard}". State it explicitly, using these exact words where natural.
3. Invent a different company, brand name, place, date and lot numbers. Do not copy sentences from the notice above.
4. The title is one line. The text has 60 to 150 words.

Return only this JSON object: {{"title": "...", "text": "..."}}"""


# ----------------------------------------------------------------------------------------------- tail classes
def tail_classes(dev, threshold=TAIL_THRESHOLD, labels=("hazard", "product")):
    """{label: set of classes with fewer than `threshold` dev reports}."""
    out = {}
    for lab in labels:
        vc = dev[lab].value_counts()
        out[lab] = set(vc[vc < threshold].index)
    return out


# ----------------------------------------------------------------------------------------------- label matching
_STOP = {"and", "or", "of", "the", "a", "an", "in", "with", "for", "from", "to", "on", "by", "thereof", "product",
         "other", "not", "classified", "spp", "high", "content", "too", "various", "mixed", "food", "containing",
         "contain", "unauthorised", "undeclared", "issue", "type", "based", "made", "e", "non", "no", "its", "their",
         "hazard", "misc"}
_VARIANTS = {"sulfur": "sulphur", "sulfite": "sulphite", "sulfate": "sulphate", "sulfamethazine": "sulphamethazine",
             "mold": "mould", "labeling": "labelling", "labeled": "labelled", "mislabeled": "mislabelled",
             "color": "colour", "flavor": "flavour", "unauthorized": "unauthorised", "fiber": "fibre",
             "yogurt": "yoghurt", "odor": "odour", "aluminum": "aluminium", "soya": "soy", "soybean": "soy",
             "ecoli": "coli"}
_SYNONYMS = {
    "crustacean": {"crustacean", "shrimp", "prawn", "crab", "lobster", "crayfish", "shellfish", "langoustine"},
    "mollusc": {"mollusc", "mollusk", "mussel", "clam", "oyster", "scallop", "squid", "octopus", "shellfish",
                "cockle", "whelk"},
    "nut": {"nut", "almond", "cashew", "walnut", "pecan", "hazelnut", "pistachio", "macadamia", "brazil"},
    "gluten": {"gluten", "wheat", "barley", "rye", "oat", "spelt"},
    "cereal": {"cereal", "wheat", "barley", "rye", "oat", "spelt", "gluten"},
    "milk": {"milk", "dairy", "lactose", "whey", "casein"},
    "sulphite": {"sulphite", "sulphur", "so2"},
    "fish": {"fish", "anchovy", "cod", "salmon", "tuna", "sardine", "mackerel", "pollock", "haddock", "tilapia"},
    "egg": {"egg"},
    "escherichia": {"escherichia", "coli", "stec"},
    "mould": {"mould", "mycotoxin", "fungus", "fungal"},
    "fragment": {"fragment", "piece", "particle", "shard"},
    "body": {"body", "object", "material", "matter"},
}
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _norm(s):
    return _NON_ALNUM.sub(" ", html.unescape(str(s)).lower()).strip()


def _stem(t):
    t = _VARIANTS.get(t, t)
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 4 and t.endswith(("ches", "shes", "sses", "xes", "oes")):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    return _VARIANTS.get(t, t)


def _content_stems(label):
    core = re.sub(r"\([^)]*\)", " ", html.unescape(str(label)))
    return [s for s in (_stem(t) for t in _norm(core).split()) if s not in _STOP and len(s) > 1]


def _token_match(label_stem, text_stems):
    for cand in _SYNONYMS.get(label_stem, {label_stem}):
        if cand in text_stems:
            return True
        if len(cand) >= 6:
            prefix = cand[:max(5, len(cand) - 3)]
            if any(t.startswith(prefix) for t in text_stems):
                return True
    return False


def _head_stem(label):
    head_part = re.split(r"\s+-\s+|,|\(", html.unescape(str(label)))[0]
    stems = _content_stems(head_part)
    return stems[-1] if stems else None


def label_present(label, text, require_head=False, _text_stems=None):
    """True if the label string, or a close variant, occurs in `text`.

    Exact match after lower-casing and removing punctuation; otherwise at least half of the label's content words
    (plural, spelling variants and a few synonyms such as soy/soya, shrimp/crustacean, wheat/gluten allowed)
    and, with `require_head`, the head word (last content word, e.g. 'spread' in 'chocolate spread')."""
    norm_text = " " + _norm(text) + " "
    if " " + _norm(label) + " " in norm_text:
        return True
    stems = _content_stems(label)
    if not stems:  # nothing checkable (e.g. "other")
        return True
    text_stems = _text_stems if _text_stems is not None else {_stem(t) for t in norm_text.split()}
    matched = sum(_token_match(s, text_stems) for s in stems)
    if matched < math.ceil(len(stems) / 2):
        return False
    if require_head and len(stems) > 1:
        head = _head_stem(label)
        if head is not None and not _token_match(head, text_stems):
            return False
    return True


def labels_present(hazard, product, text, hazard_explicit=True):
    """Filter (i): product present (with head word) and, for explicit hazards, hazard present."""
    stems = {_stem(t) for t in _norm(text).split()}
    ok_p = label_present(product, text, require_head=True, _text_stems=stems)
    ok_h = (not hazard_explicit) or label_present(hazard, text, _text_stems=stems)
    return ok_h and ok_p


def hazard_explicitness(dev):
    """{hazard: share of its dev reports whose title + text contains it (label_present)}."""
    full = dev["title"].astype(str) + " . " + dev["text"].astype(str)
    hit = pd.Series([label_present(h, t) for h, t in zip(dev["hazard"], full)], index=dev.index)
    return hit.groupby(dev["hazard"]).mean().to_dict()


# ----------------------------------------------------------------------------------------------- sources, prompts
def select_sources(dev, tail, max_sources=MAX_SOURCES, seed=2026):
    """Up to `max_sources` source reports per tail class. Reports whose title + text contains the class label
    are preferred (they carry the clearest evidence), ties broken at random. Returns a DataFrame with columns
    label, cls, pos (row position in `dev`)."""
    rng = np.random.default_rng(seed)
    full = (dev["title"].astype(str) + " . " + dev["text"].astype(str)).values
    rows = []
    for lab in sorted(tail):
        values = dev[lab].values
        for cls in sorted(tail[lab]):
            pos = np.flatnonzero(values == cls)
            present = np.array([label_present(cls, full[p]) for p in pos], dtype=float)
            order = np.lexsort((rng.random(len(pos)), -present))
            rows += [{"label": lab, "cls": cls, "pos": int(pos[i])} for i in order[:max_sources]]
    return pd.DataFrame(rows, columns=["label", "cls", "pos"])


def build_messages(row, style, source_words=SOURCE_WORDS):
    """Chat messages asking for one paraphrased notice of a source report (a dev row)."""
    un = lambda s: html.unescape(str(s))
    user = USER_TEMPLATE.format(
        hazard_category=un(row["hazard-category"]), hazard=un(row["hazard"]),
        product_category=un(row["product-category"]), product=un(row["product"]),
        title=clean_text(row["title"]), text=excerpt(row["text"], source_words), style=style)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_jobs(dev, sources, n_paraphrases=N_PARAPHRASES, source_words=SOURCE_WORDS):
    """One generation job per (source report, style). A source chosen for several tail classes (e.g. for its
    hazard and its product) is generated once; its paraphrases count for all its tail classes."""
    jobs = []
    for pos in pd.unique(sources["pos"]):
        row = dev.iloc[int(pos)]
        for k in range(n_paraphrases):
            jobs.append({"job_id": f"{int(pos)}-{k}", "pos": int(pos), "style": k,
                         "messages": build_messages(row, STYLES[k % len(STYLES)], source_words)})
    return jobs


# ----------------------------------------------------------------------------------------------- generation
def generate(jobs, tokenizer, backend, engine, temperature=TEMPERATURE, top_p=TOP_P,
             max_new_tokens=MAX_NEW_TOKENS, batch_size=16, seed=2026):
    """Raw completions (one per job, in order). backend 'vllm': `engine` is a vllm.LLM; backend 'hf': `engine`
    is a transformers causal LM (4-bit on Kaggle, a tiny model in the CPU smoke test)."""
    prompts = [render_chat(tokenizer, j["messages"]) for j in jobs]
    if backend == "vllm":
        from .llm import vllm_generate
        return [o[0] for o in vllm_generate(engine, prompts, temperature, top_p, max_new_tokens, n=1)]
    if backend == "hf":
        from .llm import hf_generate
        return hf_generate(engine, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                           do_sample=True, temperature=temperature, top_p=top_p, seed=seed)
    raise ValueError(f"unknown backend {backend!r} (use 'vllm' or 'hf')")


_FENCE = re.compile(r"```(?:json)?", re.I)
_FALLBACK = re.compile(r'"title"\s*:\s*"(?P<title>.*?)"\s*,\s*"text"\s*:\s*"(?P<text>.*?)"\s*}', re.S)


def parse_generation(raw, min_text_chars=40, max_text_chars=4000):
    """{'title', 'text'} from a raw completion, or None. Accepts code fences, text around the JSON object, a
    one-element list, and raw newlines inside strings."""
    if not raw or not isinstance(raw, str):
        return None
    s = _FENCE.sub(" ", raw).strip()
    obj = None
    dec = json.JSONDecoder(strict=False)
    for m in re.finditer(r"[\[{]", s):
        try:
            obj, _ = dec.raw_decode(s, m.start())
        except ValueError:
            continue
        if isinstance(obj, list):
            obj = next((o for o in obj if isinstance(o, dict)), None)
        if isinstance(obj, dict) and "title" in obj and "text" in obj:
            break
        obj = None
    if obj is None:
        m = _FALLBACK.search(s)
        if not m:
            return None
        obj = {"title": m.group("title"), "text": m.group("text")}
    title, text = obj.get("title"), obj.get("text")
    if not isinstance(title, str) or not isinstance(text, str):
        return None
    title = re.sub(r"\s+", " ", title).strip()
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not 5 <= len(title) <= 300 or not min_text_chars <= len(text) <= max_text_chars:
        return None
    return {"title": title, "text": text}


# ----------------------------------------------------------------------------------------------- filters
def _clf_input(titles, texts, max_chars=1500):
    titles = pd.Series(list(titles), dtype=object).astype(str)
    texts = pd.Series(list(texts), dtype=object).astype(str)
    return (titles + " . " + titles + " . " + texts.str.slice(0, max_chars)).tolist()


class HazardCategoryFilter:
    """Filter (ii): TF-IDF (word 1-2-grams + char 3-5-grams) + class-balanced linear SVM for hazard-category,
    trained on dev (same features as the preliminary baseline). Used only to select synthetic rows."""

    def __init__(self, C=0.5):
        self.C = C
        self.model = None

    def fit(self, dev):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.svm import LinearSVC
        feats = FeatureUnion([
            ("w", TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  max_features=30000)),
            ("c", TfidfVectorizer(strip_accents="unicode", analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  sublinear_tf=True, max_features=30000))])
        self.model = Pipeline([("feats", feats), ("clf", LinearSVC(C=self.C, class_weight="balanced"))])
        self.model.fit(_clf_input(dev["title"], dev["text"]), dev["hazard-category"].values)
        return self

    def predict(self, titles, texts):
        return self.model.predict(_clf_input(titles, texts))


class NearDuplicateIndex:
    """Filter (iii): TF-IDF (word 1-2-grams, sublinear tf) cosine similarity of title + text against all dev
    reports, and against the synthetic reports accepted so far that share a group with the candidate (same source
    report, same tail hazard or same tail product: the only realistic source of synthetic near-duplicates; a global
    pairwise check would be quadratic in the number of synthetic reports)."""

    def __init__(self, threshold=DUP_THRESHOLD):
        self.threshold = threshold

    def fit(self, titles, texts, extra_titles=(), extra_texts=()):
        """Reference = dev reports. The vocabulary and IDF also cover `extra_*` (the synthetic candidates), so
        that words that occur only in synthetic reports (new company names, lot numbers) count."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        ref_docs = self._docs(titles, texts)
        self.vec = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)
        self.vec.fit(ref_docs + self._docs(extra_titles, extra_texts))
        self.ref = self.vec.transform(ref_docs)
        self.accepted = {}
        return self

    @staticmethod
    def _docs(titles, texts):
        return [f"{a} . {b}" for a, b in zip(titles, texts)]

    def max_sim_to_reference(self, titles, texts, chunk=512):
        X = self.vec.transform(self._docs(titles, texts))
        out = np.zeros(X.shape[0])
        for i in range(0, X.shape[0], chunk):
            out[i:i + chunk] = (X[i:i + chunk] @ self.ref.T).max(axis=1).toarray().ravel()
        return out

    def check_and_add(self, title, text, groups=("all",)):
        """True (and remember the row in its groups) if it is not a near-duplicate of an accepted synthetic row
        of any of its groups."""
        from scipy.sparse import vstack
        x = self.vec.transform(self._docs([title], [text]))
        for g in groups:
            rows = self.accepted.get(g)
            if rows and (x @ vstack(rows).T).max() > self.threshold:
                return False
        for g in groups:
            self.accepted.setdefault(g, []).append(x)
        return True


def assemble(dev, jobs, outputs, tail, explicit=None, hc_filter=None, dup_threshold=DUP_THRESHOLD,
             max_per_class=MAX_PER_CLASS, explicit_min=EXPLICIT_MIN):
    """Parse the raw completions, apply filters (i)-(iii) and the per-class cap.

    Returns (augmented, log, report): `augmented` has AUG_COLUMNS (the rows for data/augmented.csv), `log` one
    row per job with its status, `report` counts per stage."""
    if len(jobs) != len(outputs):
        raise ValueError("jobs and outputs differ in length")
    explicit = explicit if explicit is not None else hazard_explicitness(dev)
    recs = []
    for job, raw in zip(jobs, outputs):
        src = dev.iloc[job["pos"]]
        parsed = parse_generation(raw)
        rec = {"job_id": job["job_id"], "pos": job["pos"], "style": job["style"],
               "source_split": src["split"], "source_idx": int(src["idx"]), "fold": int(src["fold"]),
               **{lab: src[lab] for lab in LABELS}, "raw": raw,
               "title": parsed["title"] if parsed else None, "text": parsed["text"] if parsed else None,
               "status": "kept" if parsed else "unparsed"}
        recs.append(rec)
    log = pd.DataFrame(recs)
    report = {"jobs": len(log), "parsed": int(log["title"].notna().sum())}

    # (i) label strings or close synonyms
    ok = log["status"] == "kept"
    for i in np.flatnonzero(ok.values):
        r = log.iloc[i]
        full = f"{r['title']} . {r['text']}"
        if not labels_present(r["hazard"], r["product"], full, explicit.get(r["hazard"], 1.0) >= explicit_min):
            log.iat[i, log.columns.get_loc("status")] = "label_missing"
    report["label_ok"] = int((log["status"] == "kept").sum())

    # (ii) hazard-category classifier trained on dev agrees
    ok = (log["status"] == "kept").values
    if ok.any():
        hc_filter = hc_filter or HazardCategoryFilter().fit(dev)
        pred = hc_filter.predict(log.loc[ok, "title"], log.loc[ok, "text"])
        bad = np.flatnonzero(ok)[pred != log.loc[ok, "hazard-category"].values]
        log.iloc[bad, log.columns.get_loc("status")] = "hazard_category_mismatch"
    report["hazard_category_ok"] = int((log["status"] == "kept").sum())

    # (iii) near-duplicates and the per-class cap, greedy and round-robin over sources
    ok = (log["status"] == "kept").values
    log["max_sim_dev"] = np.nan
    if ok.any():
        index = NearDuplicateIndex(dup_threshold).fit(dev["title"].astype(str), dev["text"].astype(str),
                                                      log.loc[ok, "title"], log.loc[ok, "text"])
        log.loc[ok, "max_sim_dev"] = index.max_sim_to_reference(log.loc[ok, "title"], log.loc[ok, "text"])
        counts = {lab: {c: 0 for c in tail.get(lab, ())} for lab in ("hazard", "product")}
        cand = np.flatnonzero(ok)  # round-robin: first paraphrase of every source, then the second, ...
        order = cand[np.lexsort((log["pos"].values[cand], log["style"].values[cand]))]
        status_col = log.columns.get_loc("status")
        for i in order:
            r = log.iloc[i]
            classes = [(lab, r[lab]) for lab in ("hazard", "product") if r[lab] in counts[lab]]
            if any(counts[lab][c] >= max_per_class for lab, c in classes):
                log.iat[i, status_col] = "class_cap"
                continue
            groups = [("source", r["pos"])] + classes
            if r["max_sim_dev"] > dup_threshold or not index.check_and_add(r["title"], r["text"], groups):
                log.iat[i, status_col] = "near_duplicate"
                continue
            for lab, c in classes:
                counts[lab][c] += 1
        report["not_duplicate_and_under_cap"] = int((log["status"] == "kept").sum())
        for lab in ("hazard", "product"):
            got = np.array(list(counts[lab].values())) if counts[lab] else np.zeros(0)
            report[f"{lab}_tail_classes"] = len(counts[lab])
            report[f"{lab}_tail_classes_augmented"] = int((got > 0).sum())
            report[f"{lab}_synthetic_per_class_mean"] = float(got.mean()) if len(got) else 0.0
    report["kept"] = int((log["status"] == "kept").sum())
    report["status_counts"] = log["status"].value_counts().to_dict()
    augmented = log.loc[log["status"] == "kept", AUG_COLUMNS].reset_index(drop=True)
    return augmented, log, report


def check_augmented(aug, dev):
    """Sanity checks of an augmented table against dev (columns, label strings, folds of the sources)."""
    assert list(aug.columns) == AUG_COLUMNS, f"columns must be {AUG_COLUMNS}"
    key = dev.set_index(["split", "idx"])
    src = key.loc[list(zip(aug["source_split"], aug["source_idx"]))]
    assert (src["fold"].values == aug["fold"].values).all(), "fold must be the source report's fold"
    for lab in LABELS:
        assert (src[lab].values == aug[lab].values).all(), f"{lab} must be copied unchanged from the source"
    return True
