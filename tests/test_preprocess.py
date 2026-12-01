"""Tests for fhd.preprocess.

    python -I -m pytest tests/test_preprocess.py -q

The last tests use 20 dev reports and are skipped when data/raw/ is missing (python -I scripts/download_data.py).
"""
import html
import math
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fhd.preprocess import (STRATEGIES, build_input, build_inputs, clean, hazard_terms,  # noqa: E402
                            reason_score, split_sentences)

HAVE_DATA = os.path.exists(os.path.join(ROOT, "data", "raw", "incidents_train.csv"))


class PieceTokenizer:
    """Stand-in for a Hugging Face fast tokenizer: every word is cut into pieces of at most 4 characters, so token
    counts differ from word counts; [SEP] is one token; two special tokens are added around a sequence."""
    sep_token = "[SEP]"
    is_fast = True

    @staticmethod
    def _spans(text):
        return [(m.start(), m.end()) for m in re.finditer(r"\[SEP\]|[^\s\[]{1,4}|\[", text)]

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        extra = 2 if add_special_tokens else 0
        if isinstance(text, (list, tuple)):
            return {"input_ids": [list(range(len(self._spans(t)) + extra)) for t in text]}
        spans = self._spans(text)
        out = {"input_ids": list(range(len(spans) + extra))}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


def n_tokens(text, tokenizer=None):
    return len(text.split()) if tokenizer is None else len(tokenizer(text, add_special_tokens=True)["input_ids"])


FILLER = " ".join(f"The product was distributed to retail store number {i} in the northern region." for i in range(80))
REASON = "The recall was initiated because the product may contain undeclared peanuts."


# ------------------------------------------------------------------------------------------- clean
def test_clean_removes_markup_entities_urls_and_contacts():
    raw = ("<p>Acme Foods recalls <strong>Spicy Peanut&nbsp;Sauce</strong> &amp; noodles.</p><br>"
           "<table><tr><td>UPC</td><td>0 12345 67890 1</td></tr></table>"
           "Details at https://www.example.com/recall?id=7 or www.fda.gov/recalls. "
           "Consumers with questions can contact the company at 1-800-555-0199 or recalls@acme.com.")
    out = clean(raw)
    assert "<" not in out and "&nbsp;" not in out and "&amp;" not in out
    assert "Sauce & noodles" in out.replace("\n", " ")
    assert "http" not in out and "www." not in out and "@" not in out and "555-0199" not in out
    assert "Consumers with questions" not in out
    assert "UPC | 0 12345 67890 1" in out


def test_clean_removes_agency_boilerplate_but_keeps_reason():
    raw = ("WASHINGTON, Jan. 5, 2019 - Acme Foods, a Chicago, Ill. establishment, is recalling approximately 1,200 pounds "
           "of chicken salad products due to misbranding and an undeclared allergen, the U.S. Department of "
           "Agriculture's Food Safety and Inspection Service (FSIS) announced today. The product contains milk, a known "
           "allergen, which is not declared on the product label. FSIS routinely conducts recall effectiveness checks "
           "to verify recalling firms notify their customers of the recall. Consumers with food safety questions can "
           "\"Ask Karen,\" the FSIS virtual representative available 24 hours a day at AskKaren.gov. "
           "Consumers with questions about the recall can contact Jane Doe, Acme Foods, at (555) 123-4567.")
    out = clean(raw)
    assert "undeclared allergen" in out and "contains milk" in out
    assert "Ask Karen" not in out and "effectiveness checks" not in out
    assert "Jane Doe" not in out and "123-4567" not in out


def test_clean_keeps_text_after_contact_details_in_field_layouts():
    # FSANZ pages run fields together without punctuation; only the contact field may go
    raw = ("What are the defects? Detection of microbial contamination (coliforms). What should consumers do? "
           "Do not drink the product. For further information contact Lion on 1800 677 852 Supplier Lion Dairy "
           "Where the product was sold Victoria Product category Eggs and dairy")
    out = clean(raw)
    assert "coliforms" in out and "Supplier Lion Dairy" in out and "Eggs and dairy" in out
    assert "1800" not in out and "For further information" not in out


def test_clean_deduplicates_repeated_body():
    body = "Tesco is recalling cup soup because it may contain small pieces of metal. Do not eat it."
    out = clean(body + "\n" + body)
    assert out.count("small pieces of metal") == 1


def test_clean_handles_missing_values_and_is_idempotent():
    assert clean(None) == "" and clean(float("nan")) == "" and clean("   ") == ""
    raw = "<p>Recall of cheese due to Listeria monocytogenes.</p>  Visit www.example.org  for details.\n\nSold in NSW."
    once = clean(raw)
    assert clean(once) == once


def test_label_strings_are_untouched():
    from fhd import load_label_vocab
    vocab = load_label_vocab()
    assert "plum bread &amp; butter pudding" in vocab["product"]  # labels keep their entities
    assert clean("plum bread &amp; butter pudding") == "plum bread & butter pudding"  # clean is for text only


# ------------------------------------------------------------------------------------------- sentences
def test_split_sentences_respects_abbreviations_and_lines():
    text = ("Listeria monocytogenes was found by the U.S. FDA in St. Louis, Mo. on Jan. 5. E. coli O157 was not found. "
            "Recall No. 12 is open! What are the defects? Detection of coliforms.\nSecond line without a stop")
    assert split_sentences(text) == [
        "Listeria monocytogenes was found by the U.S. FDA in St. Louis, Mo. on Jan. 5.",
        "E. coli O157 was not found.", "Recall No. 12 is open!", "What are the defects?",
        "Detection of coliforms.", "Second line without a stop"]


def test_split_sentences_chunks_long_sentences():
    text = " ".join(f"w{i}" for i in range(130))
    parts = split_sentences(text, max_words=60)
    assert [len(p.split()) for p in parts] == [60, 60, 10]
    assert " ".join(parts) == text


# ------------------------------------------------------------------------------------------- cues
def test_reason_score():
    assert reason_score("The product may contain undeclared milk.") >= 3
    assert reason_score("Product tested positive for Salmonella.") >= 3
    assert reason_score("The products were sold in Ohio and Texas.") < 1
    assert reason_score("Acme is recalling sliced bread.") == 0.5
    terms = hazard_terms()
    for name in ("listeria", "salmonella", "peanut", "sesame", "glass"):
        assert any(re.search(p, name) for p in terms), name


# ------------------------------------------------------------------------------------------- build_input
@pytest.mark.parametrize("tokenizer", [None, PieceTokenizer()], ids=["words", "tokenizer"])
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("max_tokens", [32, 64, 512])
def test_build_input_fits_budget(strategy, tokenizer, max_tokens):
    title = "Acme recalls peanut sauce"
    out = build_input(title, FILLER + " " + REASON, tokenizer=tokenizer, max_tokens=max_tokens, strategy=strategy)
    assert n_tokens(out, tokenizer) <= max_tokens
    assert out.startswith(title + " [SEP]")
    assert n_tokens(out, tokenizer) >= max_tokens - (4 if tokenizer is None else 6)  # budget is used, not wasted


def test_reason_selects_cue_sentences_first():
    out = build_input("Acme recalls sauce", FILLER + " " + REASON, max_tokens=64, strategy="reason")
    assert out.split(" [SEP] ", 1)[1].startswith(REASON)
    head = build_input("Acme recalls sauce", FILLER + " " + REASON, max_tokens=64, strategy="head")
    assert "peanuts" not in head and "store number 0" in head


def test_head_is_a_prefix_and_headtail_keeps_the_end():
    text = FILLER + " " + REASON
    head = build_input("T", text, max_tokens=64, strategy="head").split(" [SEP] ", 1)[1]
    assert clean(text).replace("\n", " ").startswith(head)
    tail = build_input("T", text, max_tokens=64, strategy="headtail").split(" [SEP] ", 1)[1]
    assert tail.endswith("undeclared peanuts.") and tail.startswith("The product was distributed")


def test_short_text_is_kept_whole_by_every_strategy():
    text = "Acme recalls sauce. It may contain undeclared peanuts. Sold in Ohio."
    for strategy in STRATEGIES:
        body = build_input("Title", text, strategy=strategy).split(" [SEP] ", 1)[1]
        assert sorted(split_sentences(body)) == sorted(split_sentences(text))


def test_build_input_options():
    assert build_input("T", "Some text.", sep=" . ") == "T . Some text."
    assert build_input("T", "", strategy="reason") == "T [SEP]"
    raw = build_input("T", "<b>Undeclared</b> milk.", clean_text=False, strategy="head")
    assert "<b>" in raw
    with pytest.raises(ValueError):
        build_input("T", "x", strategy="tail")
    assert build_inputs(["A", "B"], ["x.", "y."]) == ["A [SEP] x.", "B [SEP] y."]
    long_text = FILLER + " " + REASON  # max_len (HANDOVER's name, used by Stage A) is an alias of max_tokens
    assert build_input("T", long_text, max_len=40) == build_input("T", long_text, max_tokens=40)
    assert build_input("T", long_text, PieceTokenizer(), 40) == build_input("T", long_text, PieceTokenizer(), max_len=40)


# ------------------------------------------------------------------------------------------- 20 dev reports
@pytest.fixture(scope="module")
def dev20():
    if not HAVE_DATA:
        pytest.skip("data/raw/ missing (python -I scripts/download_data.py)")
    import fhd
    dev = fhd.load_dev()
    # 20 reports spread over the agencies: the 2 longest of each country plus random ones (fixed seed)
    longest = dev.assign(n=dev.text.astype(str).str.len()).sort_values("n", ascending=False).groupby("country").head(2)
    rest = dev.drop(longest.index).sample(20 - min(len(longest), 18), random_state=2026)
    return dev.loc[list(longest.index[:18]) + list(rest.index)].head(20)


def _stem_found(label, text):
    lab = re.sub(r"\b(?:and )?products thereof\b|\bspp\.?|\(.*?\)", " ", html.unescape(label).lower())
    words = re.findall(r"[a-z0-9]+", lab)
    return bool(words) and re.search(r"[\s-]+".join(re.escape(w.rstrip("s")) + r"\w*" for w in words), text.lower())


@pytest.mark.parametrize("tokenizer", [None, PieceTokenizer()], ids=["words", "tokenizer"])
def test_dev_reports(dev20, tokenizer):
    import fhd
    before = dev20[fhd.LABELS].copy()
    found = {s: 0 for s in STRATEGIES}
    for _, r in dev20.iterrows():
        title = " ".join(clean(r.title).split())
        for strategy in STRATEGIES:
            out = build_input(r.title, r.text, tokenizer=tokenizer, max_tokens=128, strategy=strategy)
            assert n_tokens(out, tokenizer) <= 128
            assert out.startswith(title[:20])
            assert "<td" not in out and "http" not in out and "&nbsp;" not in out
            found[strategy] += bool(_stem_found(r["hazard"], out))
    assert dev20[fhd.LABELS].equals(before)
    print("hazard found in 20 dev reports at 128 tokens:", found)
    assert found["reason"] >= found["head"] and found["reason"] >= found["headtail"]


def test_dev_texts_clean_quickly_and_lose_no_hazard(dev20):
    for _, r in dev20.iterrows():
        raw, out = str(r.text), clean(r.text)
        assert len(out) <= len(raw) and not math.isnan(len(out))
        if _stem_found(r["hazard"], raw) and r["hazard"] != "other":
            assert _stem_found(r["hazard"], out), (r.idx, r["hazard"])
