# Food Hazard Detection (SemEval-2025 Task 9)

Final project of the Advanced Deep Learning course, Master's Programme in Artificial Intelligence,
Universitas Gadjah Mada (2026).

**Task.** Classify English food-recall reports by hazard and product at two levels: categories (ST1; 10 hazard and
22 product classes) and exact labels (ST2; 128 hazards and 1,142 products), scored with the official
hazard-weighted macro-F1 ([task page](https://food-hazard-detection-semeval-2025.github.io/),
[overview paper](https://aclanthology.org/2025.semeval-1.325/)).

**Plan.** Hierarchy-aware multi-task transformer ensembles with LLM tail augmentation and conformal LLM re-ranking,
aiming to beat the best submitted scores (ST1 0.8223, ST2 0.5473). The final system and its results are described in
the paper in `paper/`.

**Status (1 December 2026): complete.** The final system, D2-final, was built after the official evaluation but under
its rules. It ensembles two TF-IDF linear models (one of them trained with LLM paraphrases of rare classes) and two
multi-task DeBERTa-v3-large encoders, tunes the ensemble and a coarse–fine decoding on out-of-fold predictions, and
lets a QLoRA-tuned Qwen2.5-7B re-rank conformal candidate sets for uncertain reports. Evaluated once on the test set,
it scores 0.7823 on ST1 (95% CI 0.727–0.852) and 0.5047 on ST2 (0.482–0.535). That is far above the official
baselines (0.667 and 0.183) but below the best submissions (0.8223 and 0.5473); it would rank 11th on ST1 and 5th on
ST2 among the systems with a paper (`results/test_scores.json`, `results/reference_numbers.json`).

## Quick start

```bash
pip install -r requirements.txt
python -I scripts/download_data.py
python -c "import fhd; print(fhd.load_dev().shape)"   # (5647, 13)
```

## Layout

| Path | Content |
|---|---|
| `fhd/` | shared data loading, label vocabularies, folds and the official scorer |
| `data/folds.csv`, `data/labels.json` | fixed 5-fold split and class order (do not regenerate) |
| `scripts/` | data download, folds, EDA, baselines, figures |
| `experiments/LOG.md` | log of every run and every test evaluation |
| `paper/` | paper material (author block with emails) |
| `poster_html/` | A1 poster: `poster.html`, its preview PDF and PNG, and its figures (`scripts/poster_figures.py`) |

## Licences and data

**Code.** The code is released under the MIT licence ([LICENSE](LICENSE)). The MIT licence does not cover the files
derived from the task data listed below.

**Task data.** The SemEval-2025 Task 9 data (Randl et al., 2025) is released by the task organisers under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). It is not redistributed in this repository:
`scripts/download_data.py` downloads it from the [task page](https://food-hazard-detection-semeval-2025.github.io/)
into `data/raw/`.

**Files derived from the task data** are shared under the same licence, CC BY-NC-SA 4.0, with attribution to
Randl et al. (2025): `data/labels.json` (label vocabularies and class order), `data/folds.csv` (our 5-fold split of
the train and valid reports), `results/error_analysis/*.json` and the outputs of `notebooks/error_analysis.ipynb`
(both quote report titles), the figure data (`*.csv`) in `paper/figures/` and `poster_html/assets/paper_figures/`,
and our test-set predictions in `submission/`.

**Synthetic data is not included.** `data/augmented.csv` held the 6,053 synthetic recall notices that
Qwen2.5-7B-Instruct wrote for the tail classes (Stage B, run `B1-qwen7b-aug` in `experiments/LOG.md`). It is left
out because a generated notice can pair a real company or brand with an invented hazard. The code that made it is
included: `notebooks/stageB_augment.ipynb` (Kaggle, GPU T4 x2) with `fhd/augment.py` and `fhd/llm.py` regenerates
it. Generation is seeded (seed 2026), but sampling on a GPU is not guaranteed to give the same file, so the runs
that used it (`A5-debv3l-la-aug`, `E0-tfidf-svm-aug`) and the final system D2-final, whose `E0aug` member is
`E0-tfidf-svm-aug` (`results/final_config.json`), may not reproduce the logged scores exactly.

Randl, K., Pavlopoulos, J., Henriksson, A., Lindgren, T., and Bakagianni, J. (2025). SemEval-2025 Task 9: The Food
Hazard Detection Challenge. In *Proceedings of the 19th International Workshop on Semantic Evaluation
(SemEval-2025)*, pages 2523–2534, Vienna, Austria. Association for Computational Linguistics.
<https://aclanthology.org/2025.semeval-1.325/>
