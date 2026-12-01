"""Stage 0 pre-processing: text cleaning, sentence splitting and model-input construction.

    from fhd.preprocess import clean, split_sentences, build_input
    x = build_input(title, text, tokenizer=tok, max_tokens=512, strategy="reason")

clean() removes HTML tags and entities, URLs and e-mail addresses, repeated whitespace, duplicated paragraphs and
sentences, and agency boilerplate (contact paragraphs, subscription prompts, page furniture). It is meant for
titles and texts only. Label strings must never go through it: the official scorer compares them exactly
(for example the product "plum bread &amp; butter pudding").

build_input() returns "title <sep> context". Its length, counted with the tokenizer (or in words when no
tokenizer is given), fits max_tokens including the tokenizer's special tokens, so the model never truncates it.
Strategies (proposal Section 4.4.2):
  reason    sentences with recall-reason cues first (generic cues such as "due to", "undeclared", "may contain",
            "contaminat", "foreign", "recall", plus pathogen, allergen and other hazard names derived from the
            hazard list in data/labels.json), then the leading sentences, until the budget is full;
  head      the beginning of the text (plain truncation);
  headtail  the first quarter of the budget from the beginning of the text, the rest from its end
            (head + tail truncation, Sun et al., 2019; the ablation reference).
"""
import html
import re
import unicodedata
from functools import lru_cache

STRATEGIES = ("reason", "head", "headtail")
__all__ = ["STRATEGIES", "clean", "split_sentences", "reason_score", "hazard_terms", "build_input", "build_inputs"]

# --------------------------------------------------------------------------------------------- normalisation
_BLOCK_TAGS = ("br|p|div|tr|li|ul|ol|table|thead|tbody|tfoot|caption|h[1-6]|hr|blockquote|section|article|header|"
               "footer|dl|dt|dd")
_INLINE_TAGS = ("td|th|a|abbr|b|big|body|center|code|col|colgroup|em|font|form|head|html|i|iframe|img|input|label|"
                "link|meta|nav|pre|s|small|span|strike|strong|sub|sup|time|title|tt|u|figure|figcaption|noscript|o:p")
_RE_SCRIPT = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
_RE_BLOCK_TAG = re.compile(rf"<\s*/?\s*(?:{_BLOCK_TAGS})\b[^<>]*>", re.I)
_RE_CELL_END = re.compile(r"<\s*/\s*t[dh]\s*>", re.I)
_RE_TAG = re.compile(rf"<\s*/?\s*(?:{_INLINE_TAGS})\b[^<>]*>", re.I)
_RE_ENTITY = re.compile(r"&(?:[a-zA-Z]{2,8}|#\d{2,6}|#x[0-9a-fA-F]{2,5});?")
_PUNCT_MAP = str.maketrans({
    **{chr(c): "'" for c in (0x2018, 0x2019, 0x201A, 0x201B, 0x2032, 0x00B4)},  # typographic apostrophes
    **{chr(c): '"' for c in (0x201C, 0x201D, 0x201E, 0x201F, 0x2033)},  # typographic quotes
    **{chr(c): "-" for c in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212)},  # hyphens and dashes
    **{chr(c): "\n" for c in (0x2022, 0x25CF, 0x25AA, 0x25E6)},  # bullets start a new line
    **{chr(c): " " for c in (0x00B7, 0x00D7)},  # middle dot, multiplication sign
    **{chr(c): None for c in (0x00AD, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF)},  # soft hyphen, zero-width
})
_MASK = "\x00"  # placeholder for removed URLs, e-mail addresses and phone numbers (dropped at the end of clean)
_URL_END = r"(?=[.,;:!?)\]'\"]*(?:\s|$))"
_RE_URL = re.compile(rf"(?:\b(?:https?|ftp)://|\bwww\.)\S+?{_URL_END}", re.I)
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_RE_DOMAIN = re.compile(rf"\b(?:[a-z0-9-]+\.)+(?:gov|com|org|net|edu|ca|uk|au|ie|hk|sg|nz|eu)(?:\.[a-z]{{2}})?\b(?:/\S*?)?{_URL_END}",
                        re.I)
_RE_PHONE = re.compile(
    r"(?<![\w/-])(?:\+?1[ .-])?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w/-])"  # North America
    r"|(?<![\w/-])1[ .-]?8\d\d[ .-]?[A-Z0-9]{3}[ .-]?[A-Z0-9]{3,4}(?![\w/-])"  # 1-800 numbers, also with letters
    r"|(?<![\w/-])1[38]00 ?\d{3} ?\d{3}(?![\w/-])"  # Australian 1800 / 1300 numbers
    r"|(?<![\w/-])(?:\(0\d{1,4}\) ?|0\d{2,4} )\d{3,4}[ -]?\d{3,4}(?![\w/-])"  # numbers with an area code
    r"|(?<![\w/-])\+\d{2,3}[ .-]?\d{1,4}(?:[ .-]?\d{2,4}){2,4}(?![\w/-])")  # international
_RE_SPACES = re.compile(r"[^\S\n]+")
_RE_NEWLINES = re.compile(r"\s*\n\s*")

# Field headings of the agency pages (FSANZ, CFIA, FDA, FSA, FSAI, CFS). Recall pages are often scraped without
# punctuation between fields, so a line break is inserted before each heading to keep sentences short.
_HEADINGS = [
    "Product description", "Date published", "Identifying features", "What are the defects?", "What are the hazards?",
    "What should consumers do?", "For further information", "Supplier", "Traders who sold this product",
    "Where the product was sold", "Recall advertisements and supporting documentation", "Coordinating agency",
    "Product category", "Related links:", "Recall details", "Recalled products", "Affected products",
    "What you should do", "Background", "Illnesses", "Product photos", "More information", "Related recalls",
    "Public enquiries", "Media enquiries", "Recall / advisory date:", "Reason for recall / advisory:",
    "Hazard classification:", "Company / Firm:", "Distribution:", "Extent of the distribution:", "Reference number:",
    "Company Announcement Date:", "FDA Publish Date:", "Product Type:", "Reason for Announcement:",
    "Company Name:", "Brand Name:", "Product Description:", "Content current as of:", "Product details",
    "Risk statement", "Action taken by the company", "Our advice to consumers", "Summary", "Alert Notification:",
    "Batch Code:", "Country Of Origin:", "Message:", "Nature Of Danger:", "Action Required:", "Issue Date",
    "Source of Information", "Product Name and Description", "Reason For Issuing Alert",
    "Action Taken by the Centre for Food Safety", "Advice to the Trade", "Advice to Consumers", "Further Information",
]
_RE_HEADING = re.compile(r"(?<=\S)[^\S\n]+(?=(?:" + "|".join(re.escape(h) for h in _HEADINGS) + r")(?:\W|$))")

# Page furniture removed wherever it occurs.
_FURNITURE = [
    r"\bCoordinating agency Food Standards Australia New Zealand is the coordinating agency for this recall\.?",
    r"\bPublic enquiries and media\b", r"\bPublic enquiries\b(?=\s+(?:Toll-free|Telephone|Email))",
    r"\bMedia relations\b(?=\s+(?:Telephone|Email|\x00))", r"\b(?:Toll-free|Telephone|Email|E-mail|Fax|Tel)\s*:",
    r"\((?:Canada and U\.S\.|local or international)\)",
    r"\bReport a (?:problem|mistake)(?: or mistake)? on this page\b", r"\bReport a health or safety concern\b",
    r"\bDate modified:\s*\d{4}-\d{2}-\d{2}", r"\bShare this page\b", r"\bPrint this page\b", r"\bBack to top\b",
    r"\bEnds/\w+day,\s+\w+\s+\d{1,2},\s+\d{4}", r"\bMEDIA RELEASE\b", r"\bPage \d+ of \d+\b",
    r"\bIssued by the Singapore Food Agency\b", r"\bTweet\b(?=\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\w*day)",
    r"\bSubscribe to (?:news and alerts|get (?:food |allergy )?alerts by email or SMS text)\b",
    r"\bRSS feed: stay up to date with alerts and other news\b", r"\bGet food alerts\b",
    r"\bYou may need the free Acrobat Reader to view a pdf\b", r"\[View Labels \(PDF Only\)\]",
    r"\bPrinter ready version of photos\b", r"\bMedia enquiries(?: CFIA Media Relations)?\b", r"\bClose\s*$",
    r"\bPlease select all that apply:.*?You will not receive a reply\.(?: For enquiries, contact us\.)?",  # CFIA form
]
_RE_FURNITURE = re.compile("|".join(f"(?:{p})" for p in _FURNITURE), re.I | re.M)

# Whole sentences of agency boilerplate (US FSIS/FDA, UK FSA, Ireland FSAI, Canada CFIA, Australia FSANZ).
# A sentence is removed only if it matches one of these and is short enough to be the boilerplate itself.
_BOILERPLATE = [
    # FSIS / FDA (United States)
    r"\bask karen\b", r"meat and poultry hotline", r"recorded food safety messages are available",
    r"^\(?eastern time\)? monday through friday", r"electronic consumer complaint monitoring system",
    r"recall effectiveness checks", r"retail distribution list\(s\) will be posted",
    r"browse food safety messages at ask usda", r"report a problem with a meat, poultry,? or egg product",
    r"fsis (?:is|was) concerned that some product may be in consumers'? (?:refrigerators|freezers)",
    r"this recall is being (?:made|conducted) with the knowledge of the (?:u\.s\. )?food and drug administration",
    r"food thermometer", r"cooked to a (?:safe )?(?:minimum )?internal temperature of 1[46]5",
    r"check to see if you have recalled products in your home", r"^congressional and public affairs",
    r"if you think you became sick from consuming a recalled product",
    r"concerned about an? (?:injury|illness|reaction)(?: or (?:injury|illness|reaction))? should contact a health ?care provider",
    # FSA (United Kingdom)
    r"^about (?:product recalls and withdrawals|allergy alerts)",
    r"(?:if there is|there will be) a problem with a food product that means it should not be sold",
    r"^then it might be 'withdrawn'", r"sometimes foods have to be withdrawn or recalled if there is a risk",
    r"when there is a food allergy risk, the fsa will issue", r"the fsa issues product withdrawal information notices",
    r"in some cases, a 'food alert for action' is issued", r"provides local authorities with details of specific action",
    r"these notices explain to customers why the products? (?:is|are) being recalled", r"^please see the attached notice",
    r"^no receipt is required", r"point[- ]of[- ]sale (?:recall )?notices? (?:will be|have been|has been|are) displayed",
    r"has (?:also )?issued a point[- ]of[- ]sale notice", r"^ref: fsa-pr",
    # CFIA (Canada)
    r"if other high-risk products are recalled, the cfia will notify the public",
    r"the cfia is verifying that industry is removing", r"food safety investigation, which may lead to the recall of other",
    r"this additional information was identified during the (?:canadian food inspection agency's )?(?:\(cfia\) )?food safety",
    r"sign up for recall notifications", r"follow us on social media", r"detailed explanation of the food safety investigation",
    r"filling out the online feedback form", r"^learn more about", r"^report any concerns about this product",
    # Archive notices (FSIS, FSANZ, FSAI)
    r"this archive of previously issued food recalls", r"products listed in the archive have been subject to removal",
    r"food recalls or allergy alerts are not an indication of the food safety status",
]
_RE_BOILERPLATE = re.compile("|".join(f"(?:{p})" for p in _BOILERPLATE))  # lower-case patterns, lower-cased text
_MAX_BOILERPLATE_WORDS = 70
# Contact sentences: they start with a contact phrase and contained a phone number, e-mail address or URL.
_RE_CONTACT_LEAD = re.compile(
    r"^(?:for (?:further|more|additional) (?:information|details|enquiries|inquiries|questions)"
    r"|(?:media|consumers|customers|retailers|members of the public|anyone|people|reporters|those|individuals)\b"
    r"[^.]{0,60}?\b(?:questions|enquiries|inquiries|concerns|queries)\b"
    r"|(?:if you have|should you have|with) (?:any )?(?:further )?(?:questions|concerns|queries|enquiries)"
    r"|please (?:contact|call|phone|e-?mail|visit)|(?:media |consumer )?contacts?\b|enquiries\b|inquiries\b|questions\b"
    r"|telephone\b|phone\b|call\b)", re.I)
_MAX_CONTACT_WORDS = 45


def _normalise(text):
    """HTML tags and entities, Unicode and whitespace; keeps line breaks as paragraph boundaries."""
    if text is None or (isinstance(text, float) and text != text):  # None or NaN
        return ""
    text = str(text).replace(_MASK, " ")
    if "<" in text:
        text = _RE_SCRIPT.sub(" ", text)
        text = _RE_COMMENT.sub(" ", text)
        text = _RE_CELL_END.sub(" | ", text)
        text = _RE_BLOCK_TAG.sub("\n", text)
        text = _RE_TAG.sub(" ", text)
    for _ in range(3):  # entities can be double-escaped ("&amp;nbsp;")
        if "&" not in text or not _RE_ENTITY.search(text):
            break
        text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text).translate(_PUNCT_MAP)
    text = _RE_SPACES.sub(" ", text)
    text = re.sub(r"(?:\s*\|\s*){2,}", " | ", text)  # empty table cells
    return _RE_NEWLINES.sub("\n", text).strip()


def _key(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _is_boilerplate(sentence):
    """sentence still contains _MASK where a URL, e-mail address or phone number was."""
    n_words = len(sentence.split())
    if n_words <= _MAX_BOILERPLATE_WORDS and _RE_BOILERPLATE.search(sentence.lower()):
        return True
    return bool(n_words <= _MAX_CONTACT_WORDS and _MASK in sentence and _RE_CONTACT_LEAD.search(sentence)
                and reason_score(sentence) < 1)


def clean(text):
    """Normalised text without markup, URLs, e-mail addresses, phone numbers, duplicated sentences or agency
    boilerplate; paragraphs are separated by newlines. Never apply it to label strings."""
    text = _normalise(text)
    if not text:
        return ""
    text = _RE_HEADING.sub("\n", text)
    for rx in (_RE_URL, _RE_EMAIL, _RE_DOMAIN, _RE_PHONE):
        text = rx.sub(f" {_MASK} ", text)
    text = _RE_FURNITURE.sub(" ", text)
    text = _RE_NEWLINES.sub("\n", _RE_SPACES.sub(" ", text)).strip()
    seen, paragraphs = set(), []
    for para in text.split("\n"):
        kept = []
        for sent in split_sentences(para):
            if _is_boilerplate(sent):
                continue
            sent = " ".join(sent.replace(_MASK, " ").split())
            sent = re.sub(r"\s+([.,;:!?)])", r"\1", sent)
            k = _key(sent)
            if not k or (len(k) >= 30 and k in seen):
                continue
            seen.add(k)
            kept.append(sent)
        if kept:
            paragraphs.append(" ".join(kept))
    return "\n".join(paragraphs)


# ------------------------------------------------------------------------------------------- sentences
_ABBREV = frozenset("""
    inc co corp ltd llc plc pty bros intl no nos st dr mr mrs ms jr sr vs approx oz fl lb lbs pkg pkgs pk ea
    jan feb mar apr jun jul aug sep sept oct nov dec est ave blvd rd mt ft dept ref fig spp sp ssp subsp var cv
    max min wt vol dist div assn cat tel ext
    """.split())
_RE_BOUNDARY = re.compile(r"[.!?]+[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_RE_INITIALS = re.compile(r"(?:[a-z]\.)+[a-z]")


def split_sentences(text, max_words=None):
    """Split text into sentences at line breaks and at ., ! or ? followed by an upper-case letter or a digit,
    without splitting after common abbreviations ("Inc.", "U.S.", "No.", "p.m.") or initials ("E. coli").
    Sentences longer than max_words words are cut into chunks of max_words words."""
    out = []
    for line in str(text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        start = 0
        for m in _RE_BOUNDARY.finditer(line):
            if line[m.start()] == ".":
                before = line[start:m.start()].split()
                prev = before[-1].lstrip("\"'([").lower() if before else ""
                if prev in _ABBREV or (len(prev) == 1 and prev.isalpha()) or _RE_INITIALS.fullmatch(prev):
                    continue
            sent = line[start:m.end()].strip()
            if sent:
                out.append(sent)
            start = m.end()
        tail = line[start:].strip()
        if tail:
            out.append(tail)
    if max_words:
        chunked = []
        for s in out:
            words = s.split()
            if len(words) <= max_words:
                chunked.append(s)
            else:
                chunked.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words))
        out = chunked
    return out


# ------------------------------------------------------------------------------------------- reason cues
# Generic recall-reason cues (weight 1). "recall" is a weak cue (weight 0.5) that only breaks ties.
REASON_CUES = (
    r"\bdue to\b(?! (?:the )?consumption)", r"\bbecause\b", r"\bundeclared\b", r"\bnot (?:been )?declared\b", r"\bnot (?:listed|mentioned)\b",
    r"\bmay (?:contain|have been|be contaminated)", r"\bmight contain\b", r"\bcontaminat", r"\bforeign\b",
    r"\bextraneous\b", r"\ballerg", r"\bpresence of\b", r"\bdetect", r"\bpositive\b", r"\bexceed", r"\bexcessive\b",
    r"\babove (?:the )?(?:maximum|permitted|legal)", r"\bunauthori[sz]ed\b", r"\bunapproved\b",
    r"\bnot (?:approved|permitted|authori[sz]ed)\b", r"\bwithout (?:the )?benefit of\b",
    r"\bwithout (?:federal )?inspection\b", r"\bmislabel", r"\bmisbrand", r"\bincorrect(?:ly)? (?:label|declared|packed)",
    r"\bwrong (?:label|pack)", r"\bpieces? of\b", r"\bfragment", r"\bunder-?process", r"\bspoil", r"\bmou?ld",
    r"\bodou?r", r"\bsmell", r"\btaste", r"\bswollen\b", r"\bbloat", r"\bleak", r"\bdefect", r"\bfault",
    r"\billness", r"\boutbreak", r"\bbacteri", r"\bpathogen", r"\btoxin", r"\bresidue", r"\bpesticide",
    r"\breason\b", r"\bhazard", r"\brisk\b",
)
_RE_RECALL = re.compile(r"\brecall")

# Hazard names in recall texts that cannot be derived from the label strings themselves
# (spelling variants, abbreviations, members of allergen groups).
EXTRA_HAZARD_TERMS = (
    "e. coli", "e.coli", "stec", "o157", "botulism", "soy", "wheat", "gluten", "shellfish", "shrimp", "prawn", "crab",
    "lobster", "crayfish", "clam", "mussel", "oyster", "scallop", "squid", "anchovy", "tree nut", "lupin", "sulfite",
    "arsenic", "mercury", "cadmium", "histamine", "scombrotoxin", "hepatitis", "rodent", "larvae", "parasite",
    "mycotoxin", "melamine", "insect", "glass", "metal", "plastic",
)
_TERM_STOPWORDS = frozenset("""
    and of the for in on with to or by other not non classified hazard hazards product products thereof content high
    too issues issue compound spp fragment fragments pieces unauthorised substance conditions improper insufficient
    poor incorrect use dates placing market operator import category characteristics compositional deviation
    marketing claims false processing controls state unfit human consumption abnormal altered bad off organic risk
    material specified containing colour documentation compliance constituent additive bodies drugs vet brazil
    disturbance damaged food seeds packaging inspection heavy
    """.split())


def _term_pattern(word):
    base = word.lower()
    if len(base) > 5 and base.endswith("es") and base[:-2].endswith(("s", "x", "ch", "sh")):
        base = base[:-2]
    elif len(base) > 3 and base.endswith("s") and not base.endswith("ss"):
        base = base[:-1]
    pat = re.escape(base).replace("sulph", "sul(?:ph|f)").replace("mould", "mou?ld").replace("odour", "odou?r")
    return rf"\b{pat}\w*" if len(base) >= 5 else rf"\b{pat}(?:s|es)?\b"


@lru_cache(maxsize=1)
def hazard_terms():
    """Regex patterns of hazard names, derived from the hazard labels in data/labels.json plus EXTRA_HAZARD_TERMS."""
    words = set()
    try:
        from .data import load_label_vocab
        hazards = load_label_vocab()["hazard"]
    except (OSError, KeyError, ValueError):  # labels.json not available: generic cues and extra terms only
        hazards = []
    for label in hazards:
        for w in re.findall(r"[a-z][a-z0-9]+", html.unescape(label).lower()):
            if w not in _TERM_STOPWORDS and len(w) >= 3:
                words.add(w)
    pats = {_term_pattern(w) for w in words}
    pats |= {(rf"\b{re.escape(t)}" + (r"\w*" if len(t) >= 5 else r"(?:s|es)?\b")) for t in EXTRA_HAZARD_TERMS}
    return tuple(sorted(pats))


@lru_cache(maxsize=1)
def _hazard_regex():
    return _alternation(hazard_terms())


def _alternation(patterns):
    """One regex with a capturing group per pattern. Every pattern starts with a word boundary, which is factored
    out (much faster than repeating it in each branch); matching is done on lower-cased text."""
    assert all(p.startswith(r"\b") for p in patterns)
    return re.compile(r"\b(?:" + "|".join(f"({p[2:]})" for p in patterns) + ")")


_RE_REASON = _alternation(REASON_CUES)


def _n_distinct(regex, lowered):
    return len({m.lastindex for m in regex.finditer(lowered)})


def reason_score(sentence):
    """2 per distinct hazard name + 1 per distinct generic reason cue + 0.5 for "recall".
    Sentences scoring at least 1 count as reason sentences."""
    low = sentence.lower()
    s = 2.0 * _n_distinct(_hazard_regex(), low) + _n_distinct(_RE_REASON, low)
    return s + (0.5 if _RE_RECALL.search(low) else 0.0)


# ------------------------------------------------------------------------------------------- token budget
class _Counter:
    """Token counts and truncation with a Hugging Face tokenizer, or whitespace words when tokenizer is None."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.n_special = 0 if tokenizer is None else int(tokenizer.num_special_tokens_to_add(pair=False))
        self.offsets = tokenizer is not None and bool(getattr(tokenizer, "is_fast", False))

    def counts(self, texts):
        if not texts:
            return []
        if self.tok is None:
            return [len(t.split()) for t in texts]
        return [len(ids) for ids in self.tok(list(texts), add_special_tokens=False)["input_ids"]]

    def count(self, text):
        return self.counts([text])[0]

    def head(self, text, n):
        """Longest prefix of text with at most n tokens."""
        if n <= 0:
            return ""
        if self.tok is None:
            return " ".join(text.split()[:n])
        if self.offsets:
            enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            if len(enc["input_ids"]) <= n:
                return text
            return text[:enc["offset_mapping"][n - 1][1]].rstrip()
        return self._search(text.split(), n, from_end=False)

    def tail(self, text, n):
        """Longest suffix of text with at most n tokens."""
        if n <= 0:
            return ""
        if self.tok is None:
            words = text.split()
            return " ".join(words[-n:]) if len(words) > n else " ".join(words)
        if self.offsets:
            enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            if len(ids) <= n:
                return text
            return text[enc["offset_mapping"][len(ids) - n][0]:].lstrip()
        return self._search(text.split(), n, from_end=True)

    def _search(self, words, n, from_end):
        """Binary search on whole words (slow tokenizers without offsets)."""
        def piece(k):
            return " ".join(words[len(words) - k:] if from_end else words[:k])
        lo, hi = 0, len(words)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.count(piece(mid)) <= n:
                lo = mid
            else:
                hi = mid - 1
        return piece(lo)


def _flat(text):
    return " ".join(str(text or "").split())


def _lines(text):
    """Whitespace-normalised text that keeps its line breaks (no other cleaning)."""
    if text is None or (isinstance(text, float) and text != text):  # None or NaN
        return ""
    return _RE_NEWLINES.sub("\n", _RE_SPACES.sub(" ", str(text))).strip()


def _select_reason(text, counter, budget, chunk_words, min_piece=8):
    sents, seen = [], set()
    for s in split_sentences(text, max_words=chunk_words):
        k = _key(s)
        if k and k not in seen:
            seen.add(k)
            sents.append(s)
    if not sents:
        return ""
    lens = counter.counts(sents)
    scores = [reason_score(s) for s in sents]
    cue = sorted((i for i, sc in enumerate(scores) if sc >= 1), key=lambda i: (-scores[i], i))
    rest = [i for i, sc in enumerate(scores) if sc < 1]
    chosen, used = set(), 0
    for i in cue + rest:  # reason sentences by strength, then the leading sentences in text order
        if used + lens[i] <= budget:
            chosen.add(i)
            used += lens[i]
    body = [sents[i] for i in sorted(i for i in cue if i in chosen)]  # reason sentences, in text order
    body += [sents[i] for i in rest if i in chosen]
    left = budget - used
    if left >= min_piece:  # fill the remainder with the start of the best sentence that did not fit
        nxt = next((i for i in cue + rest if i not in chosen), None)
        if nxt is not None:
            piece = counter.head(sents[nxt], left)
            if piece:
                body.append(piece)
    return " ".join(body)


def build_input(title, text, tokenizer=None, max_tokens=512, strategy="reason", sep=None, clean_text=True,
                head_frac=0.25, max_title_frac=0.25, chunk_words=60, max_len=None):
    """Model input "title <sep> context" that fits max_tokens.

    tokenizer   Hugging Face tokenizer: budget = max_tokens - its special tokens, separator = its sep_token.
                None: tokens are approximated by whitespace words and the separator is "[SEP]".
    max_tokens  length budget including the special tokens ([CLS] ... [SEP]); max_len is an alias (HANDOVER).
    strategy    "reason", "head" or "headtail" (see the module docstring).
    sep         separator override (e.g. " . " for TF-IDF models).
    clean_text  apply clean() to title and text first (False keeps the raw text, whitespace-normalised).
    head_frac   share of the context budget taken from the beginning of the text in "headtail".
    """
    if max_len is not None:
        max_tokens = max_len
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, not {strategy!r}")
    counter = _Counter(tokenizer)
    if sep is None:
        sep = getattr(tokenizer, "sep_token", None) or "[SEP]"
    prep = clean if clean_text else _lines
    title, text = _flat(prep(title)), prep(text)
    budget = max_tokens - counter.n_special
    title = counter.head(title, max(1, int(budget * max_title_frac)))
    head = f"{title} {sep.strip()}".strip()
    joiner = " "
    room = budget - counter.count(head)
    if strategy == "reason":
        body = _select_reason(text, counter, room, chunk_words)
    else:
        flat = _flat(text)
        if strategy == "head" or counter.count(flat) <= room:
            body = counter.head(flat, room)
        else:
            n_head = int(round(room * head_frac))
            body = f"{counter.head(flat, n_head)} {counter.tail(flat, room - n_head)}".strip()
    out = f"{head}{joiner}{body}".strip() if body else head
    for _ in range(8):  # exact check of the assembled string (joins can change the count by a token or two)
        excess = counter.count(out) - budget
        if excess <= 0 or not body:
            break
        body = counter.head(body, max(0, counter.count(body) - excess))
        out = f"{head}{joiner}{body}".strip() if body else head
    return out


def build_inputs(titles, texts, **kwargs):
    """build_input for parallel sequences of titles and texts (e.g. df.title, df.text)."""
    return [build_input(t, x, **kwargs) for t, x in zip(titles, texts)]
