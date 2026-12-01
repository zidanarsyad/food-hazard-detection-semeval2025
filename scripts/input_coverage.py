"""How much hazard evidence survives in the model input? (Stage 0 check, dev labels only.)

For every dev report (train + valid) and every input strategy, build the 512-token input with fhd.preprocess and
check whether the gold hazard label occurs in it:
  exact  the label string (case-insensitive, entities decoded) occurs verbatim;
  stem   every word of the label occurs as a word prefix, in order, after dropping "and products thereof",
         "spp." and parentheses (so "peanuts and products thereof" matches "peanut", "listeria spp" matches
         "Listeria");
plus the same exact check for the product label. Ceilings use the title and the full text. Shares are given for all
reports and for the "long" ones, whose cleaned title + text does not fit the budget (only there do strategies differ).

  python -I scripts/input_coverage.py --out results/preprocess_coverage.json     # DeBERTa-v3-large, 512/256/128
  python -I scripts/input_coverage.py --tokenizer none --budgets 512             # whitespace words instead

Only the tokenizer files are downloaded (no model weights). Test labels are never read.
"""
import argparse
import html
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fhd  # noqa: E402
from fhd import preprocess as pp  # noqa: E402

NL = chr(10)
# name -> (strategy, clean the text first)
CONFIGS = {
    "head_raw": ("head", False),
    "head": ("head", True),
    "headtail": ("headtail", True),
    "reason": ("reason", True),
}


def load_tokenizer(name):
    """AutoTokenizer; for DeBERTa-v2/v3 without the sentencepiece package, convert spm.model with protobuf."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name)
    except (ImportError, ValueError, OSError) as err:
        if "deberta" not in name.lower():
            raise
        print(f"AutoTokenizer failed ({type(err).__name__}); converting spm.model without sentencepiece", flush=True)
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import DebertaV2Converter, import_protobuf

    spm = hf_hub_download(name, "spm.model")
    proto = import_protobuf().ModelProto()
    with open(spm, "rb") as f:
        proto.ParseFromString(f.read())
    ids = {p.piece: i for i, p in enumerate(proto.pieces)}

    class Original:  # the attributes DebertaV2Converter reads from a slow tokenizer
        vocab_file, split_by_punct, do_lower_case, legacy, add_prefix_space = spm, False, False, True, True

        @staticmethod
        def convert_tokens_to_ids(token):
            return ids[token]

    return PreTrainedTokenizerFast(tokenizer_object=DebertaV2Converter(Original()).converted(), cls_token="[CLS]",
                                   sep_token="[SEP]", unk_token="[UNK]", pad_token="[PAD]", mask_token="[MASK]")


def norm(text):
    return " ".join(str(text).lower().split())


def label_exact(label):
    return norm(pp._normalise(html.unescape(str(label))))


def label_stem(label):
    lab = re.sub(r"\b(?:and )?products thereof\b|\bspp\.?|\(.*?\)", " ", html.unescape(str(label)).lower())
    words = re.findall(r"[a-z0-9]+", lab)
    if not words:
        return None
    return re.compile(r"\b" + r"[\s-]+".join(re.escape(w[:-1] if len(w) > 3 and w.endswith("s") else w) + r"\w*"
                                             for w in words))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="microsoft/deberta-v3-large", help='HF tokenizer name, or "none" for words')
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 256, 128], help="max_tokens values")
    ap.add_argument("--out", default=None, help="write the results as JSON (e.g. results/preprocess_coverage.json)")
    ap.add_argument("--limit", type=int, default=None, help="first N dev reports only (quick check)")
    args = ap.parse_args()

    tok = None if args.tokenizer.lower() == "none" else load_tokenizer(args.tokenizer)
    dev = fhd.load_dev()
    if args.limit:
        dev = dev.head(args.limit)
    n = len(dev)
    t0 = time.time()
    titles_c = [pp.clean(t) for t in dev.title]
    texts_c = [pp.clean(x) for x in dev.text]
    print(f"cleaned {n} reports in {time.time() - t0:.0f}s", flush=True)

    h_exact = [label_exact(h) for h in dev["hazard"]]
    h_stem = {h: label_stem(h) for h in set(dev["hazard"])}
    p_exact = [label_exact(p) for p in dev["product"]]

    def hits(texts):
        """Per report: does the hazard (exact, stem) or the product (exact) occur in the text?"""
        low = [norm(t) for t in texts]
        return {"hazard_exact": [h in t for h, t in zip(h_exact, low)],
                "hazard_stem": [bool(h_stem[h] and h_stem[h].search(t)) for h, t in zip(dev["hazard"], low)],
                "product_exact": [p in t for p, t in zip(p_exact, low)]}

    def share(hit, mask=None):
        rows = range(n) if mask is None else [i for i in range(n) if mask[i]]
        return {k: (sum(v[i] for i in rows) / len(rows) if rows else None) for k, v in hit.items()}

    ceil_raw = hits([f"{t} {x}" for t, x in zip(dev.title.astype(str), dev.text.astype(str))])
    ceil_clean = hits([f"{t} {x}" for t, x in zip(titles_c, texts_c)])
    res = {"tokenizer": args.tokenizer, "n_reports": n, "ceiling_raw": share(ceil_raw),
           "ceiling_clean": share(ceil_clean), "budgets": {}}
    counter = pp._Counter(tok)
    full_len = counter.counts([f"{t} [SEP] {x}" for t, x in zip(titles_c, texts_c)])
    tables = []
    for budget in args.budgets:
        long = [c > budget - counter.n_special for c in full_len]  # reports that do not fit whole
        b = {"n_long": sum(long), "share_fitting_whole": 1 - sum(long) / n,
             "ceiling_clean_long": share(ceil_clean, long), "strategies": {}}
        for name, (strategy, cleaned) in CONFIGS.items():
            t0 = time.time()
            titles, texts = (titles_c, texts_c) if cleaned else (dev.title, dev.text)
            built = [pp.build_input(t, x, tokenizer=tok, max_tokens=budget, strategy=strategy, clean_text=False)
                     for t, x in zip(titles, texts)]
            lengths = counter.counts(built)
            hit = hits(built)
            b["strategies"][name] = {"all": share(hit), "long": share(hit, long),
                                     "mean_tokens": sum(lengths) / n + counter.n_special,
                                     "max_tokens_seen": max(lengths) + counter.n_special}
            r = b["strategies"][name]
            print(f"budget {budget} {name:9s} {time.time() - t0:5.0f}s  all " +
                  " ".join(f"{k} {v:.4f}" for k, v in r["all"].items()) + "  long " +
                  " ".join(f"{k} {v:.4f}" for k, v in r["long"].items() if v is not None), flush=True)
        res["budgets"][str(budget)] = b
        rows = [f"Budget {budget} ({args.tokenizer}): {b['n_long']} of {n} reports ({b['n_long'] / n:.1%}) do not fit "
                f"whole after cleaning.", "",
                "| Input | Hazard exact | Hazard stem | Product exact | Hazard exact, long | Hazard stem, long | "
                "Product exact, long |", "|---|---|---|---|---|---|---|"]
        cells = [("ceiling (title + full cleaned text)", res["ceiling_clean"], b["ceiling_clean_long"])]
        cells += [(name, r["all"], r["long"]) for name, r in b["strategies"].items()]
        for name, a, lg in cells:
            fmt = lambda d, k: "-" if d[k] is None else f"{d[k]:.3f}"  # noqa: E731
            rows.append(f"| {name} | " + " | ".join(fmt(a, k) for k in a) + " | " + " | ".join(fmt(lg, k) for k in lg)
                        + " |")
        tables.append(NL.join(rows))
    print((NL * 2).join(tables))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
