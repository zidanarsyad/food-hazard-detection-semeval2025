"""Test submissions for two ablations of the frozen Stage D system. They are fixed by the frozen files (no tuning on
test), written before the test labels are read, and scored as baselines of the final system by
scripts/final_eval.py in the same single pass:

  D2-without-StageC   results/final_config.json applied without the LLM re-ranker (Stage C);
  D2-equal-weights    the same members with equal weights and no decoding tuning (fhd.ensemble.default_config).

    python -I scripts/stage_d_ablations.py      # writes outputs/test_ablations/<name>/submission.csv and .zip

Never reads test labels.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fhd import ensemble as E  # noqa: E402
from fhd.data import load_dev, load_label_vocab, load_test  # noqa: E402


def main():
    dev, vocab, test = load_dev(), load_label_vocab(), load_test()  # test without labels
    with open(os.path.join(ROOT, "results", "final_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    runs = {name: os.path.join(ROOT, info["dir"]) for name, info in cfg["frozen"]["runs"].items()}
    E.check_digests(cfg["frozen"], runs)
    members = {name: E.load_run(d, vocab, len(dev), len(test)) for name, d in runs.items()}
    ctx = E.Context(dev, vocab)
    for name, config in (("D2-without-StageC", cfg), ("D2-equal-weights", E.default_config(members))):
        pred, _ = E.predict(members, config, ctx, "test", llm=None)
        csv_path, _ = E.write_submission(pred, test["idx"].to_numpy(),
                                         os.path.join(ROOT, "outputs", "test_ablations", name))
        print(name, "->", os.path.relpath(csv_path, ROOT))


if __name__ == "__main__":
    main()
