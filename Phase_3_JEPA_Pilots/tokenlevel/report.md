# JEPA masked-token prediction pilot

**Decision: neutral/inconclusive; no evidence of downstream benefit in this pilot.**

| Metric | Pooled sentence control | Masked-token variant | Variant − control |
|---|---:|---:|---:|
| Pretraining train loss | 0.002370 | 0.002401 | +0.000031 |
| Pretraining validation loss | 0.002172 | 0.002204 | +0.000032 |
| Downstream validation loss (epoch 3) | 1.537265 | 1.537066 | −0.000199 |
| Overall accuracy | 45.52% | 45.52% | 0.00 pp |
| Mean of CHOICE/NOUL/SCORE Macro-F1 | 20.88% | 20.88% | 0.00 pp |
| CHOICE Macro-F1 (n=174) | 6.41% | 6.41% | 0.00 pp |
| NOUL Macro-F1 (n=144) | 40.25% | 40.25% | 0.00 pp |
| SCORE Macro-F1 (n=84) | 15.98% | 15.98% | 0.00 pp |
| Post-training effective rank (128 states) | 76.57 | 76.72 | +0.15 |
| Post-training mean dimension std | 0.03248 | 0.03255 | +0.00007 |
| Post-training mean pairwise cosine | 0.1737 | 0.1705 | −0.0032 |
| Pretraining runtime | 4.78 s | 4.23 s | −0.55 s |
| Peak GPU memory | 1,586 MB | 2,157 MB | +570 MB |
| Total measured runtime | 20.43 s | 19.40 s | −1.03 s |

Task accuracy also matched exactly at the reported precision: CHOICE 34.48%, NOUL 67.36%, SCORE 30.95%. Here “overall Macro-F1” is the unweighted mean of the three task-specific Macro-F1 values, since the tasks have distinct label spaces; it is not a single pooled-label F1.

## Design and execution

The existing JEPA uses a masked-input context encoder, an unmasked EMA target encoder, masked-mean sentence pooling, a two-layer predictor, and normalized MSE. The pilot retained that pooled target in the control. The variant instead took the final contextual token states from the unmasked EMA teacher and predicted only positions corrupted in the student input; padding and special tokens were excluded. It reused the existing predictor, encoder layer normalization, L2 normalization, and EMA momentum (0.996).

Both conditions started from the same reusable JEPA encoder checkpoint and shared seed 42, data, grouped splits, masks, optimizer, batch sizes, and training schedule. The pilot used 800 pretraining train state groups, 128 disjoint pretraining validation groups, one pretraining epoch (50 batches), 854 downstream train examples across 377 groups, and 402 internal validation examples across 193 groups; downstream training ran for three epochs. No official test data was used. Exact split fingerprints, per-epoch metrics, gradients, and configs are in `pilot_results.json` and `pilot_config.json`.

The token objective had finite, nonzero gradients in all 50 batches. Neither representation diagnostic triggered the pilot's collapse warnings, and the diagnostics changed only marginally. Token-level pretraining used about 36% more peak GPU memory. The small runtime difference is not meaningful in a single short run.

## Interpretation and recommendation

The masked-token objective trained stably, but did not improve downstream validation: accuracy, task Macro-F1, and task accuracies were unchanged, with only a negligible validation-loss difference. The representation diagnostics offer no convincing advantage, and the token objective's pretraining losses were slightly higher; lower or higher pretraining loss alone does not establish representation quality. With one seed, a short epoch, and a small internal validation set, these results cannot distinguish a subtle effect from sampling or optimization noise. In addition, both conditions used fixed contiguous **subword** masks to ensure position alignment, rather than the original text-level span corruption.

This is a narrow data2vec-inspired adaptation, not a reproduction of data2vec: it uses a single final teacher layer, existing JEPA components and EMA, and a small masked-subword objective; it does not introduce data2vec's layer-averaged targets or its broader training recipe.

**Recommendation:** retain pooled sentence-level JEPA for now. The token-level variant is neutral/inconclusive, not promising on these data, and incurs a clear memory cost. Do not scale it based on this pilot; any further test should be a separately approved paired multi-seed validation.
