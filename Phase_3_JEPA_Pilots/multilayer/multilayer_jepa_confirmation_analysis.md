# Multi-Layer JEPA Confirmation Pilot Analysis

**Final recommendation: B. RETAIN ORIGINAL JEPA**

## 1. Experimental objective

This analysis determines whether a data2vec-inspired target, constructed from the normalized average of the target encoder's top four hidden-layer representations, improves the original JEPA target representation consistently enough to justify adoption.

The initial seed-42 pilot showed a +1.11 percentage-point (pp) CHOICE Macro-F1 improvement. The two paired confirmation seeds were run to test whether that result reproduced.

## 2. Methodological comparison

| Condition | Target representation |
|---|---|
| Original JEPA control | Normalized masked-mean pooled final hidden state from the EMA target encoder |
| Multi-layer variant | Individually layer-normalized top-four target hidden states, averaged, masked-mean pooled, and L2-normalized |

The variant therefore adds hidden-state extraction and layer normalization, but uses the same source encoder, context encoder, predictor, EMA update, optimizer, and downstream architecture.

## 3. Experimental controls

The shared runner re-seeds Python, NumPy, and PyTorch before both conditions and rebuilds both paired models. The confirmation configurations use:

- 800 pretraining state groups and 128 pretraining-validation state groups.
- 3 downstream epochs and batch size 16.
- 128-token maximum sequence length.
- Learning rates of 3e-6 for the encoder and 1e-5 for the predictor.
- 3e-5 downstream learning rate.
- EMA momentum 0.996.
- The same source encoder: `experiments/phase2_seed123_2026/backups/pretrained_encoders/jepa`.
- No official test-set evaluation.

The paired control and variant in each seed use the same pretraining and downstream grouped split hashes. Seed 123 uses 851 downstream train and 402 validation examples; seed 2026 uses 850 train and 405 validation examples. The exact seed-specific split hashes are recorded in `confirmation_seed123/pilot_results.json` and `confirmation_seed2026/pilot_results.json`.

Artifacts were re-read from the project submission bundle. The original `/tmp/atdl_remaining_work/*` run directories are no longer present, but all JSON metrics, configurations, and seed comparisons needed for this analysis are complete and valid JSON.

## 4. Confirmation configuration

| Item | Seed 42 | Seed 123 | Seed 2026 |
|---|---:|---:|---:|
| Role | Preliminary | Confirmation | Confirmation |
| Pretraining train groups | 800 | 800 | 800 |
| Pretraining validation groups | 128 | 128 | 128 |
| Downstream train examples | 852 | 851 | 850 |
| Downstream validation examples | 400 | 402 | 405 |
| Pretraining epochs | 1 | 1 | 1 |
| Downstream epochs | 3 | 3 | 3 |
| Max sequence length | 128 | 128 | 128 |
| Official test used | No | No | No |

## 5. Overall and task-specific results

### Confirmation seeds 123 and 2026

| Metric | Original mean (SD) | Variant mean (SD) | Mean paired difference |
|---|---:|---:|---:|
| Validation accuracy | 50.32% (2.37 pp) | 49.33% (3.41 pp) | -0.99 pp |
| Overall Macro-F1 | 26.31% (3.28 pp) | 25.15% (1.75 pp) | -1.16 pp |
| Validation loss | 1.46895 (0.10384) | 1.46994 (0.10339) | +0.00099 |
| CHOICE accuracy | 38.96% (calculated from seeds) | 37.95% (calculated from seeds) | -1.02 pp |
| CHOICE Macro-F1 | 14.02% (3.15 pp) | 12.66% (5.08 pp) | -1.37 pp |
| NOUL accuracy | 72.40% | 72.40% | +0.00 pp |
| NOUL Macro-F1 | 48.89% (8.46 pp) | 48.89% (8.46 pp) | +0.00 pp |
| SCORE accuracy | 29.17% | 26.24% | -2.92 pp |
| SCORE Macro-F1 | 16.02% (4.52 pp) | 13.91% (1.88 pp) | -2.12 pp |

SCORE MAE is not recorded in the pilot artifacts. It is not computed or inferred.

### All available seeds

This broader three-seed summary includes the preliminary seed 42 but does not change the confirmation conclusion.

| Metric | Original mean (SD) | Variant mean (SD) | Mean paired difference (SD) |
|---|---:|---:|---:|
| Validation accuracy | 49.71% (1.98 pp) | 49.13% (2.44 pp) | -0.58 pp (1.03 pp) |
| Overall Macro-F1 | 24.65% (3.70 pp) | 23.99% (2.35 pp) | -0.65 pp (1.39 pp) |
| CHOICE accuracy | 38.22% (1.56 pp) | 37.77% (1.93 pp) | -0.45 pp (1.41 pp) |
| CHOICE Macro-F1 | 13.37% (2.49 pp) | 12.83% (3.61 pp) | -0.54 pp (1.98 pp) |
| NOUL accuracy | 71.31% (3.33 pp) | 71.31% (3.33 pp) | +0.00 pp |
| NOUL Macro-F1 | 46.22% (7.56 pp) | 46.22% (7.56 pp) | +0.00 pp |
| SCORE accuracy | 27.56% (5.01 pp) | 25.61% (2.57 pp) | -1.95 pp (2.50 pp) |
| SCORE Macro-F1 | 14.35% (4.31 pp) | 12.94% (2.14 pp) | -1.41 pp (2.23 pp) |
| Validation loss | 1.45098 (0.07975) | 1.45165 (0.07968) | +0.00067 (0.00063) |

## 6. Seed-wise paired differences

| Seed | Overall accuracy | Overall Macro-F1 | CHOICE accuracy | CHOICE Macro-F1 | NOUL accuracy | NOUL Macro-F1 | SCORE accuracy | SCORE Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 preliminary | +0.25 pp | +0.37 pp | +0.68 pp | +1.11 pp | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp |
| 123 confirmation | -0.25 pp | -0.08 pp | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp | -1.09 pp | -0.25 pp |
| 2026 confirmation | -1.73 pp | -2.24 pp | -2.03 pp | -2.74 pp | +0.00 pp | +0.00 pp | -4.76 pp | -3.98 pp |

### Initial CHOICE Macro-F1 result

The initial +1.11 pp CHOICE Macro-F1 improvement did not reproduce:

- Seed 123: 0.00 pp.
- Seed 2026: -2.74 pp.
- Two-seed confirmation mean: -1.37 pp.

The preliminary result is not stable enough to support a positive CHOICE claim.

## 7. Pretraining and representation diagnostics

### Confirmation seeds

| Metric | Original mean (SD) | Variant mean (SD) | Mean paired difference |
|---|---:|---:|---:|
| Pretraining train loss | 0.0023698 (0.0000269) | 0.0023551 (0.0000002) | -0.0000147 |
| Pretraining validation loss | 0.0021879 (0.0000463) | 0.0020948 (0.0000054) | -0.0000931 |
| Effective rank / 768 | 72.08 (1.00) | 72.02 (0.95) | -0.06 |
| Mean dimension std | 0.0325925 (0.0001483) | 0.0325018 (0.0001049) | -0.0000907 |
| Mean pairwise cosine, after training | 0.1669 (calculated) | 0.1719 (calculated) | +0.0050 |

The variant has slightly lower pretraining validation loss, but that pretraining advantage does not transfer to downstream accuracy or Macro-F1. Effective rank is essentially unchanged and mean pairwise cosine is slightly higher, not evidence of a more diverse representation.

Both conditions report unit-normalized representations, no dimensions below the pilot's 0.001 standard-deviation collapse threshold, and no collapse warning. Training runs remain finite and stable. The representation difference is therefore neutral or slightly less favorable; it does not establish a stable representation benefit.

## 8. Computational metrics

| Metric | Original mean | Variant mean | Difference |
|---|---:|---:|---:|
| Pretraining runtime | 7.16 s | 6.49 s | -0.67 s |
| Downstream runtime | 16.82 s | 16.65 s | -0.16 s |
| Total runtime | 25.66 s | 24.26 s | -1.40 s |
| Pretraining peak GPU memory | 1586.57 MB | 2154.57 MB | +568.00 MB |
| Downstream peak GPU memory | 1317.24 MB | 1836.56 MB | +519.32 MB |
| Overall reported peak | 1586.57 MB | 2154.57 MB | +568.00 MB |

The variant completed slightly faster, but its memory cost is substantial: approximately 36% above the control pretraining peak (568 MB) and 39% above the control downstream peak (519 MB).

The runner uses batch size 16 and 800 pretraining groups, giving 50 pretraining batches per epoch. Downstream confirmation runs are three epochs; seed 123 has 851 examples and seed 2026 has 850, so each condition performs 162 derived downstream steps per seed. The JSON artifacts do not expose an explicit optimizer-step counter.

## 9. Hypothesis evaluation

1. **Consistent overall improvement:** No. Both confirmation seeds are negative for overall accuracy and overall Macro-F1.
2. **Consistent CHOICE improvement:** No. Seed 123 is neutral and seed 2026 is -2.74 pp CHOICE Macro-F1.
3. **Broad task improvement:** No. NOUL is unchanged; SCORE regressions are negative.
4. **NOUL or SCORE regression:** NOUL is unchanged. SCORE accuracy and Macro-F1 regress, especially in seed 2026.
5. **Lower pretraining loss with no downstream gain:** Yes. The variant lowers pretraining validation loss but degrades downstream results.
6. **More stable representations:** No. Effective rank is essentially unchanged/slightly lower and pairwise cosine is slightly higher.
7. **Additional cost justified:** No. Added memory is not offset by downstream benefit.

## 10. Limitations

- Only two confirmation seeds and one preliminary seed are available.
- Pilot validation subsets contain roughly 400 examples and vary by seed.
- The experiments use one pretraining epoch and three downstream epochs.
- The preliminary and confirmation split sizes vary slightly.
- Three seeds are not sufficient for strong statistical significance claims.
- The sample SDs and paired differences are descriptive.
- The pilot is an internal validation study and must not be interpreted as official-test performance.
- No official test set was used for pilot-model selection.
- SCORE MAE was not recorded.
- No additional experiment is recommended under the evidence.

## 11. Final decision

**B. RETAIN ORIGINAL JEPA**

The finalization is negative: the +1.11 pp preliminary CHOICE Macro-F1 result did not reproduce. It was 0.00 pp in seed 123 and -2.74 pp in seed 2026, producing a confirmation mean of -1.37 pp. Overall accuracy and Macro-F1 are also negative in the confirmation mean, with a -2.12 pp SCORE Macro-F1 mean and no NOUL gain. Lower pretraining validation loss, faster measured runtime, and stable representation metrics do not outweigh the downstream regressions and approximately 568 MB additional peak memory.

The original pooled target remains the project baseline. The multi-layer implementation should not be expanded into full pretraining or the 36-run downstream matrix.

## 12. Implications for the main research project

- Preserve the original JEPA implementation and reported phase results.
- Report the initial +1.11 pp CHOICE result only as a preliminary one-seed result.
- Present the two-seed confirmation as negative or inconclusive for reproducibility, not as evidence that the multi-layer target succeeds.
- Record the lower variant pretraining loss as a diagnostic observation only.
- Do not evaluate this pilot variant on the official test set.
- Do not launch further objective pilots without an explicit research decision.

## Artifact provenance

- Preliminary: `pilot_seed42/pilot_results.json`
- Confirmation seed 123: `confirmation_seed123/pilot_results.json`
- Confirmation seed 2026: `confirmation_seed2026/pilot_results.json`
- Existing summary: `confirmation_summary.json`
- Existing concise report: `confirmation_report.md`
- Runner: `../scripts/jepa_multilayer_pilot.py`
