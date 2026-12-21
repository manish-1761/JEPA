# Phase 2 — Downstream model comparison

## Protocol and coverage

Phase 2 compares supervised DistilBERT, JEPA-pretrained, and MLM-pretrained encoders on CHOICE (candidate selection), NOUL (binary proposition decision), and SCORE (ordinal rating) tasks at 10%, 25%, 50%, and 100% label fractions. Existing per-run metrics cover three seeds (42, 123, 2026): 3 × 4 × 3 = 36 run records. Each saved test-metric file reports 44,162 decisions. Grouped state sampling and task parsing are implemented in `src/downstream_dataset.py` and `src/run_label_efficiency_suite.py`; outputs are in `outputs/phase2/` and `experiments/phase2_seed123_2026/`.

No experiment was rerun for this report. Means and sample standard deviations below consolidate the existing per-run metrics; the complete task-wise and domain analysis is in [three-seed analysis](three_seed_analysis.md), with CSVs in `artifacts/`.

## Three-seed descriptive results

Percentages are mean ± sample SD across three seeds.

| Labels | Model | Overall accuracy | Overall Macro-F1 | CHOICE Macro-F1 |
|---:|---|---:|---:|---:|
| 10% | Supervised | 53.50 ± 1.05 | 39.30 ± 1.14 | 12.07 ± 1.75 |
| 10% | JEPA | 54.18 ± 0.97 | 40.93 ± 1.68 | 20.69 ± 0.30 |
| 10% | MLM | 54.30 ± 0.36 | 40.13 ± 0.11 | 15.12 ± 4.40 |
| 25% | Supervised | 58.96 ± 0.14 | 49.11 ± 0.77 | 24.07 ± 4.00 |
| 25% | JEPA | 58.80 ± 0.42 | 48.85 ± 2.89 | 27.82 ± 6.45 |
| 25% | MLM | 62.43 ± 2.01 | 51.28 ± 2.33 | 31.91 ± 6.14 |
| 50% | Supervised | 64.08 ± 0.69 | 54.34 ± 0.90 | 34.45 ± 3.29 |
| 50% | JEPA | 61.86 ± 0.80 | 53.70 ± 0.97 | 36.22 ± 2.72 |
| 50% | MLM | 65.24 ± 2.56 | 56.13 ± 5.50 | 40.97 ± 16.19 |
| 100% | Supervised | 69.17 ± 0.22 | 61.10 ± 1.59 | 50.49 ± 5.40 |
| 100% | JEPA | 68.00 ± 0.49 | 62.97 ± 0.25 | 58.48 ± 1.53 |
| 100% | MLM | 70.16 ± 0.11 | 62.73 ± 2.76 | 54.81 ± 6.94 |

The overall accuracy leader is MLM at every fraction. JEPA has the highest mean CHOICE Macro-F1 at 10%, 50%, and 100%, while MLM leads at 25%. JEPA does not lead overall accuracy at any fraction. These are descriptive estimates, not significance tests; with only three seeds and no per-example predictions, no inferential or paired-bootstrap claim is made.

## Task, domain, and evaluation cautions

The task and domain CSVs report per-task/per-domain means, SDs, and paired JEPA contrasts. Small domain groups are exploratory. Each model/fraction/seed was evaluated on the same official test set; this repeated use increases the risk of overinterpretation or test-driven selection. State that the test split was held out from training, but do not describe the repeated evaluations as a one-time untouched confirmatory test.

The earlier seed-42-only tables in `outputs/phase2/` remain preserved as original outputs. They are not substitutes for the three-seed summaries in this report.
