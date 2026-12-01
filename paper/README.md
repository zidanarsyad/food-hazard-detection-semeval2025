# Paper: SemEval-2025 Task 9 system description (ACL format)

Complete paper on the frozen system D2-final, evaluated once on the test set on 1 December 2026, by team Confucius
(`\teamname` in `main.tex`). Section 1 links this repository as the paper's code.

| File | Content |
|---|---|
| `main.tex` | the paper |
| `references.bib` | references, each checked with scite `verify_papers` (header of the file says which were dropped) |
| `author_block.tex` | authors with emails (never NIMs) |
| `acl.sty`, `acl_natbib.bst` | official ACL style files (github.com/acl-org/acl-style-files, commit d5adc82) |
| `figures/fig_test_results.*` | main results figure (Figure 2), from `scripts/result_figures.py` (PR #28) |
| `figures/fig_stage_c.*`, `figures/fig_hazard_confusion.*` | appendix figures (PR #28) |
| `figures/fig_frequency_groups.*` | same numbers as Table 3; not used in the paper (kept for the poster) |
| `figures/fig_longtail.png` | copy of `proposal/figures/fig_longtail.png` (dev labels only) |

## Build

```bash
cd paper
latexmk -pdf main.tex        # or: pdflatex main; bibtex main; pdflatex main; pdflatex main
```

On Overleaf, upload the whole `paper/` folder. The build gives 9 pages with no overfull boxes and no undefined
references; the content (Introduction to Conclusion) ends on page 5, within the SemEval limit of 5 pages
(references, appendices, Limitations, Ethics Statement and Acknowledgments are extra).

## Where the numbers come from

Every number has a `% src:` comment (CLAUDE.md rule 7):

- `results/test_scores.json`: the single test evaluation (scores, CIs, paired tests of D2-final against its members
  and two ablations).
- `results/final_config.json`, `results/stage_d_report.json`: the frozen Stage D (weights, decoding, nested CV).
- `results/error_analysis/D2-final.json`: dev error analysis (frequency groups, confusions, Stage C on fold 4).
- `results/E0-tfidf-svm-aug/`: the Stage B effect on the TF-IDF member and the filter-leakage check.
- `results/C1-qwen7b-qlora/stage_c_summary.json`: Stage C settings, conformal coverage, and the test predictions
  Stage C changed (counted from two prediction files, no labels).
- `results/data_stats.json` (dev only, `scripts/paper_stats.py`) and `results/reference_numbers.json` (published
  scores, the leaderboard of the overview paper, CLAUDE.md's test-side counts).
- `experiments/LOG.md`: run settings, run times and OOF scores.

Cite only references that pass scite `verify_papers`. The SemEval-2025 system papers other than the overview,
BrightCookies and Ustnlp16 are not in scite, so the paper describes them through the overview paper.
