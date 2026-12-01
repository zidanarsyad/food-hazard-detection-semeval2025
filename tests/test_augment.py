"""Unit tests for fhd.augment (run: python -I -m pytest tests -q)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fhd import augment as ag  # noqa: E402

HAVE_RAW = (ROOT / "data" / "raw" / "incidents_train.csv").exists()


def _toy_dev():
    rows = []
    for i in range(30):  # head class: 30 reports of salmonella / chicken
        rows.append(("Recall of chicken", f"Chicken lot {i} may contain salmonella bacteria.", "biological",
                     "meat, egg and dairy products", "salmonella", "chicken"))
    for i in range(3):  # tail product, explicit hazard
        rows.append((f"Brand {i} recalls chocolate spread", "The chocolate spread contains undeclared milk.",
                     "allergens", "cocoa and cocoa preparations, coffee and tea", "milk and products thereof",
                     "chocolate spread"))
    dev = pd.DataFrame(rows, columns=["title", "text", "hazard-category", "product-category", "hazard", "product"])
    dev["split"] = "train"
    dev["idx"] = np.arange(len(dev))
    dev["fold"] = np.arange(len(dev)) % 5
    return dev


class _AgreeingFilter:
    """Stand-in for HazardCategoryFilter: predicts 'allergens' when the text mentions milk."""

    def predict(self, titles, texts):
        return np.array(["allergens" if "milk" in str(t).lower() else "biological" for t in texts])


def test_label_present():
    assert ag.label_present("milk and products thereof", "The bar contains undeclared milk.")
    assert ag.label_present("listeria monocytogenes", "possible Listeria contamination")
    assert not ag.label_present("salmonella", "a recall of smoked salmon fillets")
    assert ag.label_present("crustaceans and products thereof", "undeclared shrimp")
    assert ag.label_present("sulphur dioxide and sulphites", "contains sulfites")
    assert ag.label_present("plum bread &amp; butter pudding", "Plum Bread & Butter Pudding 400 g")
    assert ag.label_present("frozen pork meat", "frozen pork shoulder")
    assert not ag.label_present("chocolate spread", "chocolate bars", require_head=True)
    assert ag.label_present("chocolate spread", "hazelnut chocolate spread", require_head=True)
    assert ag.label_present("other", "anything at all")


def test_parse_generation():
    good = {"title": "Acme recalls cheese", "text": "Acme Foods is recalling cheese because it may contain milk."}
    assert ag.parse_generation(json.dumps(good)) == good
    assert ag.parse_generation("Sure!\n```json\n" + json.dumps(good) + "\n```\nDone.") == good
    assert ag.parse_generation(json.dumps([good])) == good
    raw = '{"title": "Acme recalls cheese", "text": "Line one of the notice.\nLine two says it may contain milk."}'
    assert ag.parse_generation(raw)["text"].startswith("Line one")
    assert ag.parse_generation('{"title": "x"}') is None
    assert ag.parse_generation('{"title": "Acme", "text": "too short"}') is None
    assert ag.parse_generation("random words without json") is None
    assert ag.parse_generation(None) is None


def test_tail_classes_and_sources():
    dev = _toy_dev()
    tail = ag.tail_classes(dev, threshold=10)
    assert tail == {"hazard": {"milk and products thereof"}, "product": {"chocolate spread"}}
    src = ag.select_sources(dev, tail, max_sources=2, seed=0)
    assert len(src) == 4 and src.groupby(["label", "cls"]).size().max() == 2
    jobs = ag.build_jobs(dev, src, n_paraphrases=5)
    assert len(jobs) == 5 * src["pos"].nunique()
    user = jobs[0]["messages"][1]["content"]
    assert '"chocolate spread"' in user and '"milk and products thereof"' in user and '"title"' in user


def test_messages_unescape_labels():
    row = pd.Series({"title": "t", "text": "x", "hazard-category": "allergens", "product-category": "c",
                     "hazard": "eggs and products thereof", "product": "plum bread &amp; butter pudding"})
    user = ag.build_messages(row, ag.STYLES[0])[1]["content"]
    assert '"plum bread & butter pudding"' in user and "&amp;" not in user


def test_assemble_filters_and_cap():
    dev = _toy_dev()
    tail = ag.tail_classes(dev, threshold=10)
    jobs = [{"job_id": f"{p}-{k}", "pos": p, "style": k, "messages": []} for p in (30, 31) for k in range(8)]
    outputs = []
    for p, k in [(j["pos"], j["style"]) for j in jobs]:
        if k == 0:
            outputs.append("not json")  # unparsed
        elif k == 1:
            outputs.append(json.dumps({"title": "Recall of cookies", "text": "Cookies recalled because of glass "
                                       "pieces found by a customer in the store."}))  # labels missing
        elif k == 2:
            outputs.append(json.dumps({"title": dev.loc[p, "title"], "text": dev.loc[p, "text"]}))  # duplicate
        else:
            outputs.append(json.dumps({"title": f"Firm {p}{k} recalls chocolate spread",
                                       "text": f"Batch {k}{p} of the chocolate spread from store {k * 7 + p} may "
                                               f"contain milk not declared on the label number {k}{p}{k}."}))
    aug, log, rep = ag.assemble(dev, jobs, outputs, tail, explicit={"milk and products thereof": 1.0},
                                hc_filter=_AgreeingFilter(), max_per_class=4)
    st = log.set_index("job_id")["status"]
    assert st["30-0"] == "unparsed" and st["30-1"] == "label_missing" and st["30-2"] == "near_duplicate"
    assert rep["kept"] == 4 == len(aug) and (st == "class_cap").sum() == 6
    assert list(aug.columns) == ag.AUG_COLUMNS
    assert sorted(aug["source_idx"].tolist()) == [30, 30, 31, 31]  # round-robin over the two sources
    assert ag.check_augmented(aug, dev)


def test_assemble_drops_synthetic_duplicates():
    dev = _toy_dev()
    tail = ag.tail_classes(dev, threshold=10)
    same = json.dumps({"title": "Firm X recalls chocolate spread",
                       "text": "Batch 77 of the chocolate spread from store 9 may contain milk not declared."})
    other = json.dumps({"title": "Kettle Ltd recalls chocolate spread",
                        "text": "Jars of chocolate spread sold in Leeds contain milk that the label does not list."})
    jobs = [{"job_id": f"{p}-{k}", "pos": p, "style": k, "messages": []} for p, k in [(30, 0), (31, 0), (30, 1)]]
    aug, log, _ = ag.assemble(dev, jobs, [same, same, other], tail, explicit={"milk and products thereof": 1.0},
                              hc_filter=_AgreeingFilter())
    # (30, 0) and (31, 0) share the tail product: the second copy is a near-duplicate
    assert log.set_index("job_id")["status"].to_dict() == {"30-0": "kept", "31-0": "near_duplicate", "30-1": "kept"}
    assert len(aug) == 2


@pytest.mark.skipif(not HAVE_RAW, reason="data/raw not downloaded")
def test_real_dev_tail_counts():
    import fhd
    dev = fhd.load_dev()
    tail = ag.tail_classes(dev)
    assert len(tail["hazard"]) == 64 and len(tail["product"]) == 941
    assert all((dev["hazard"] == c).sum() < 10 for c in tail["hazard"])
