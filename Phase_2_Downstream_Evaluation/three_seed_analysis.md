# Three-seed downstream metric consolidation

Descriptive aggregation of the 36 existing held-out test metric files; no training or evaluation was run. Each model/fraction uses seeds 42, 123, and 2026 (n=3). Values are mean +/- sample SD across run seeds. Accuracy/F1 values are percentage points in the tables below; full-precision values and paired seed deltas are in the CSVs. All runs report 44,162 test decisions.

## Overall and task-wise results

| Labels | Model | Overall acc | Overall macro-F1 | CHOICE macro-F1 | NOUL macro-F1 | SCORE macro-F1 | SCORE MAE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10% | supervised | 53.50 +/- 1.05 | 39.30 +/- 1.14 | 12.07 +/- 1.75 | 72.93 +/- 3.79 | 32.91 +/- 2.28 | 1.10 +/- 0.04 |
| 10% | jepa | 54.18 +/- 0.97 | 40.93 +/- 1.68 | 20.69 +/- 0.30 | 70.28 +/- 3.60 | 31.81 +/- 2.04 | 1.12 +/- 0.03 |
| 10% | mlm | 54.30 +/- 0.36 | 40.13 +/- 0.11 | 15.12 +/- 4.40 | 72.64 +/- 4.15 | 32.63 +/- 1.31 | 1.06 +/- 0.07 |
| 25% | supervised | 58.96 +/- 0.14 | 49.11 +/- 0.77 | 24.07 +/- 4.00 | 80.02 +/- 0.34 | 43.24 +/- 1.94 | 0.88 +/- 0.02 |
| 25% | jepa | 58.80 +/- 0.42 | 48.85 +/- 2.89 | 27.82 +/- 6.45 | 77.81 +/- 0.70 | 40.92 +/- 1.84 | 0.91 +/- 0.02 |
| 25% | mlm | 62.43 +/- 2.01 | 51.28 +/- 2.33 | 31.91 +/- 6.14 | 79.47 +/- 0.03 | 42.46 +/- 1.47 | 0.88 +/- 0.03 |
| 50% | supervised | 64.08 +/- 0.69 | 54.34 +/- 0.90 | 34.45 +/- 3.29 | 81.71 +/- 0.92 | 46.86 +/- 0.39 | 0.79 +/- 0.02 |
| 50% | jepa | 61.86 +/- 0.80 | 53.70 +/- 0.97 | 36.22 +/- 2.72 | 80.48 +/- 0.25 | 44.39 +/- 2.53 | 0.83 +/- 0.04 |
| 50% | mlm | 65.24 +/- 2.56 | 56.13 +/- 5.50 | 40.97 +/- 16.19 | 81.79 +/- 0.67 | 45.63 +/- 3.34 | 0.80 +/- 0.04 |
| 100% | supervised | 69.17 +/- 0.22 | 61.10 +/- 1.59 | 50.49 +/- 5.40 | 83.42 +/- 0.52 | 49.40 +/- 0.93 | 0.76 +/- 0.02 |
| 100% | jepa | 68.00 +/- 0.49 | 62.97 +/- 0.25 | 58.48 +/- 1.53 | 82.50 +/- 0.16 | 47.92 +/- 0.75 | 0.77 +/- 0.01 |
| 100% | mlm | 70.16 +/- 0.11 | 62.73 +/- 2.76 | 54.81 +/- 6.94 | 84.25 +/- 0.16 | 49.12 +/- 1.45 | 0.76 +/- 0.00 |

## Paired JEPA contrasts (JEPA minus baseline)

| Labels | Metric | vs supervised | vs MLM |
|---:|---|---:|---:|
| 10% | overall_accuracy | +0.68 +/- 1.96 | -0.12 +/- 1.30 |
| 10% | overall_macro_f1 | +1.62 +/- 2.71 | +0.80 +/- 1.73 |
| 10% | choice_macro_f1 | +8.62 +/- 1.98 | +5.57 +/- 4.54 |
| 10% | noul_macro_f1 | -2.65 +/- 6.23 | -2.36 +/- 6.75 |
| 10% | score_macro_f1 | -1.10 +/- 3.91 | -0.82 +/- 2.93 |
| 25% | overall_accuracy | -0.16 +/- 0.51 | -3.63 +/- 2.09 |
| 25% | overall_macro_f1 | -0.25 +/- 3.28 | -2.43 +/- 3.19 |
| 25% | choice_macro_f1 | +3.76 +/- 9.42 | -4.08 +/- 7.77 |
| 25% | noul_macro_f1 | -2.21 +/- 0.55 | -1.66 +/- 0.70 |
| 25% | score_macro_f1 | -2.31 +/- 0.10 | -1.54 +/- 1.59 |
| 50% | overall_accuracy | -2.22 +/- 1.28 | -3.38 +/- 2.41 |
| 50% | overall_macro_f1 | -0.64 +/- 0.38 | -2.43 +/- 4.65 |
| 50% | choice_macro_f1 | +1.78 +/- 1.68 | -4.74 +/- 13.61 |
| 50% | noul_macro_f1 | -1.23 +/- 1.15 | -1.31 +/- 0.68 |
| 50% | score_macro_f1 | -2.47 +/- 2.24 | -1.24 +/- 0.95 |
| 100% | overall_accuracy | -1.17 +/- 0.70 | -2.16 +/- 0.56 |
| 100% | overall_macro_f1 | +1.87 +/- 1.47 | +0.24 +/- 2.75 |
| 100% | choice_macro_f1 | +7.99 +/- 4.70 | +3.67 +/- 6.61 |
| 100% | noul_macro_f1 | -0.91 +/- 0.60 | -1.75 +/- 0.18 |
| 100% | score_macro_f1 | -1.48 +/- 1.38 | -1.20 +/- 2.08 |

## Interpretation and caveats

- Overall accuracy leaders by fraction (10/25/50/100%): mlm, mlm, mlm, mlm; overall macro-F1 leaders: jepa, mlm, mlm, jepa.
- JEPA has the highest mean CHOICE macro-F1 in 6/8 comparisons against the two baselines across the four fractions; see paired contrasts, not the earlier single-seed table, for magnitude.
- Treat these as descriptive three-seed estimates, not evidence of statistical significance: n=3 is small, and only aggregate per-run metrics are saved (no per-example predictions for paired bootstrap/inference). No p-values are reported.
- The official test set is the same across runs and was evaluated repeatedly; this limits confirmatory interpretation. Existing final-report claims derived from seed 42 should be labeled single-seed unless supported by these aggregates.
- Domain-level results are aggregated separately in `three_seed_domain_summary.csv`; treat domain comparisons as exploratory, especially for small domains.
- Dataset integrity audits are present, and the checked train/test parquet hashes match the manifest. However, `dataset_inspection.json` records 49 exact label-string matches in state text while marking the audit leakage-free; inspection of `verify_no_data_leakage` shows that its boolean only checks instruction-string matches. Those 49 matches are not by themselves proof of target leakage, but the boolean must not be presented as a complete label-leakage check.
- Representation diagnostics are mixed: training-time validation telemetry ends at per-dimension std 0.03045 and pairwise cosine 0.210 (suggestive of dispersed embeddings), while `outputs/phase1/metrics/evaluation_summary.json` flags a collapse warning from only 4 sampled states (mean dim std 0.01815, pairwise cosine 0.588, 16.4% dimensions flagged). The existing categorical “no collapse” conclusion is stronger than these saved diagnostics jointly justify; preserve the warning and qualify the conclusion.
- Pilot findings are preserved: the 2026 isolated readiness pilot completed only 7/15 intended steps because its subset produced 7 batches. It passed finite-loss/gradient/checkpoint checks but failed its readiness criterion; it is not evidence that the full-pipeline readiness gate passed.

## Inputs and outputs

- Inputs: 12 `outputs/phase2/metrics/*_seed42_test_metrics.json` files and 24 `experiments/phase2_seed123_2026/test_metrics/*.json` files.
- Outputs: `three_seed_performance.csv` (model/fraction/metric means and SDs), `three_seed_paired_deltas.csv` (within-seed JEPA contrasts), and `three_seed_domain_summary.csv` (domain means and SDs).
- Matrix validation: exactly one record per 3 models x 4 fractions x 3 seeds; all 36 files cover 44,162 test examples.
