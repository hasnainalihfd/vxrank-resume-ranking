# VXRank: A Hybrid Resume Ranking System with Evaluated Explainability

Companion code repository for *"Beyond Claimed Explainability: Validating
Faithfulness, Stability, and Identity Sensitivity in a Hybrid Resume Ranking
System"* (accepted at ICACS'27).

This repository contains both the production system (an XAI-based resume
screening and ranking application) and the full evaluation pipeline used
to produce every statistic reported in the paper.

## Setup

```bash
conda create -n resume_ai python=3.11
conda activate resume_ai
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env   # then fill in real values
```

For exact reproducibility of the results below, also see the note at the
bottom of `requirements.txt` about generating a fully version-pinned
`requirements-frozen.txt` from the working environment used for the paper.

## System pipeline

1. **Resume parsing** (`resume_parser.py`, `resume_extractor.py`) — extracts
   contact info, named entities, and section content from resume text.
2. **Semantic scoring** (`model.py`, `ranking.py`) — SBERT embedding +
   cosine similarity, calibrated to a readable 0-1 range.
3. **Keyword scoring** (`keyword_matching.py`) — fuzzy keyword overlap
   between job description and resume.
4. **Fusion** (`ranking.py`) — weighted blend (currently 0.7 semantic +
   0.3 keyword, selected via the evaluation below).
5. **Explanation** (`lime_explainer.py`) — LIME-based word-importance
   explanation of the semantic scoring component.
6. **Application layer** (`api.py`, `auth.py`, `database.py`,
   `resume_uploader.py`, `batch_ingest.py`, `cache.py`, `email_service.py`,
   `industry_classifier.py`) — FastAPI backend serving the above.

## Reproducing the paper's results

Every number reported in the paper traces to one of these scripts. Each
one reads its input data from this repository and writes its output to a
CSV alongside it.

| Paper result | Script | Output |
|---|---|---|
| Ground-truth agreement, single annotator vs. proxy (κ=0.533) | `kappa_bootstrap.py` | console output |
| Ground-truth agreement, two independent human annotators (κ=0.275) | `build_annotator_b_sheet.py` then `second_annotator_reliability.py` | `second_annotator_reliability_results.csv` |
| Ranking configuration comparison (5 configs) | `evaluate_ranking.py` | `ranking_evaluation_results.csv` |
| Ranking significance (cluster-bootstrap, Holm-corrected) | `cluster_bootstrap_5_1_corrected.py` | `section5_1_cluster_bootstrap_HOLM_CORRECTED.csv` |
| Ranking re-evaluated against human-verified subset | `validate_against_gold.py` | `gold_per_pair_scores.csv` |
| Identity-sensitivity audit, 7-category | `name_swap_audit_v2.py` then `friedman_test_section6.py` | `section6_friedman_posthoc_results.csv` |
| Identity-sensitivity audit, 9-category robustness | `friedman_9cat_robustness.py` | `section6_friedman_9cat_omnibus.csv`, `section6_friedman_9cat_robustness_results.csv` |
| LIME faithfulness (comprehensiveness/sufficiency) | `lime_validity_check.py` | `lime_faithfulness_results.csv` |
| LIME stability (repeated-explanation Jaccard/Spearman) | `lime_validity_check.py` | `lime_stability_results.csv` |
| LIME vs. random-word baseline | `lime_random_baseline.py` then `lime_vs_random_significance.py` | `lime_vs_random_significance_results.csv` |
| Full-score decomposition at k = 20 (0.0619 = 0.0443 semantic + 0.0176 keyword) | `lime_scale_decomposition.py` (reads `lime_faithfulness_results.csv`) | `lime_scale_decomposition_results.csv` |
| Chance-level Jaccard baseline | `chance_jaccard_baseline.py` | console output |
| LIME explanation latency | `timing_test.py` | `timing_test_results.csv` |

## Notes on reproducibility

The LIME scripts do not fix a random seed, so exact values can differ
slightly between runs. The numbers in the paper come from the saved CSV
outputs in this repository.

## Data

The resume corpus is drawn from the public **"Resume Dataset"** (Bhawal,
2021), released under CC0-1.0
(https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset). Names
used in the identity-sensitivity audit (`name_swap_audit_v2.py`) were
synthetically appended for that purpose and are not drawn from the
dataset itself. Job descriptions used for evaluation are included under
`job_descriptions.csv`.

## Repository scope

This repository includes the production pipeline, the full evaluation
suite behind the paper, and tests. It excludes one-off debugging scripts,
superseded analysis versions, and database migration scripts that were
part of development but aren't relevant to reproducing the paper's
results.

## Disclosure

Portions of this codebase and the accompanying manuscript were drafted
with AI assistance (Claude, Anthropic). All technical content, results,
statistical analysis, and verification were conducted and confirmed by
the authors. See the manuscript's Acknowledgments section for the full
disclosure statement.

## License

MIT License -- see `LICENSE` for full text. The resume dataset used for
evaluation is separately CC0-1.0 licensed by its original author (see
Data section above).

## Citation

If you use this code, please cite:

```
[Add full citation once the paper is accepted/published]
```
