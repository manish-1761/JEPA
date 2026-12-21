# Multi-layer JEPA target: two-seed confirmation

Both confirmation seeds reuse the pilot configuration, encoder initialization, grouped data preparation, paired model initialization, and internal-validation evaluation. The only model-condition difference is teacher target construction (original final-layer pooled target vs. normalized top-four-layer target). Each seed uses identical splits across conditions; split hashes are recorded in `confirmation_summary_detailed.json`. The official test set was not used. These are descriptive two-seed results, not a significance test.

## Confirmation results (two-seed means; n=2)

Values are mean (sample SD) across seeds 123 and 2026. Task sample sizes differ by seed because grouped states have different question counts.

| Metric | Original JEPA | Top-four target | Paired difference (variant - control) |
|---|---:|---:|---:|
| Overall accuracy | 50.32% (2.37 pp SD) | 49.33% (3.41 pp SD) | -0.99 pp (1.05 pp SD) |
| Overall Macro-F1 | 26.31% (3.28 pp SD) | 25.15% (1.75 pp SD) | -1.16 pp (1.52 pp SD) |
| CHOICE Macro-F1 | 14.02% (3.15 pp SD) | 12.66% (5.08 pp SD) | -1.37 pp (1.93 pp SD) |
| NOUL Macro-F1 | 48.89% (8.46 pp SD) | 48.89% (8.46 pp SD) | +0.00 pp (0.00 pp SD) |
| SCORE Macro-F1 | 16.02% (4.52 pp SD) | 13.91% (1.88 pp SD) | -2.12 pp (2.63 pp SD) |
| Pretraining train loss | 0.00237 (0.00003 SD) | 0.00236 (0.00000 SD) | -0.00001 (0.00003 SD) |
| Pretraining validation loss | 0.00219 (0.00005 SD) | 0.00209 (0.00001 SD) | -0.00009 (0.00004 SD) |
| Downstream validation loss | 1.46895 (0.10384 SD) | 1.46994 (0.10339 SD) | +0.00099 (0.00045 SD) |
| Effective rank / 768 | 72.08144 (0.99767 SD) | 72.02450 (0.94540 SD) | -0.05695 (0.05228 SD) |
| Representation mean dimension std | 0.03259 (0.00015 SD) | 0.03250 (0.00010 SD) | -0.00009 (0.00004 SD) |
| Peak GPU memory (MB) | 1586.56592 (0.00000 SD) | 2154.56543 (1.99081 SD) | +567.99951 (1.99081 SD) |
| Total runtime (s) | 25.66035 (0.21606 SD) | 24.26235 (0.17471 SD) | -1.39799 (0.04136 SD) |

## Per-seed paired downstream metrics

| Seed | Validation examples (CHOICE/NOUL/SCORE) | Overall acc Δ | Overall Macro-F1 Δ | CHOICE Macro-F1 Δ | NOUL Macro-F1 Δ | SCORE Macro-F1 Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 123 | 133/177/92 | -0.25 pp | -0.08 pp | +0.00 pp | +0.00 pp | -0.25 pp |
| 2026 | 197/145/63 | -1.73 pp | -2.24 pp | -2.74 pp | +0.00 pp | -3.98 pp |

## Per-seed pretraining, representation, resources

| Seed | Control train / val loss | Variant train / val loss | Control / variant eff. rank | Control / variant dim std | Control / variant peak MB | Control / variant runtime s |
|---:|---:|---:|---:|---:|---:|---:|
| 123 | 0.002351 / 0.002155 | 0.002355 / 0.002091 | 72.79 / 72.69 | 0.03249 / 0.03243 | 1587 / 2156 | 25.51 / 24.14 |
| 2026 | 0.002389 / 0.002221 | 0.002355 / 0.002099 | 71.38 / 71.36 | 0.03270 / 0.03258 | 1587 / 2153 | 25.81 / 24.39 |

## Original seed-42 pilot (preliminary, kept separate)

| Metric | Original JEPA | Top-four target | Difference |
|---|---:|---:|---:|
| Overall accuracy | 48.50% | 48.75% | +0.25 pp |
| Overall Macro-F1 | 21.32% | 21.69% | +0.37 pp |
| CHOICE Macro-F1 | 12.07% | 13.18% | +1.11 pp |
| NOUL Macro-F1 | 40.88% | 40.88% | +0.00 pp |
| SCORE Macro-F1 | 11.01% | 11.01% | +0.00 pp |
| Pretraining train loss | 0.00237 | 0.00231 | -0.00006 |
| Pretraining validation loss | 0.00218 | 0.00205 | -0.00012 |
| Downstream validation loss | 1.41503 | 1.41507 | +0.00004 |
| Effective rank after training | 70.42772 | 70.68160 | +0.25388 |
| Representation mean dimension std | 0.03272 | 0.03251 | -0.00020 |

The original seed-42 preliminary result is not included in the confirmation aggregate. Its downstream validation used 400 examples (147 CHOICE, 175 NOUL, 78 SCORE). The new seeds use the same group-sampling procedure and target counts, but exact example counts vary with grouped question counts (seed 123: 851 train / 402 validation; seed 2026: 850 / 405). For the preliminary pilot, recorded JEPA adaptation / downstream / total runtime was 8.26 / 17.43 / 25.70 s. Its 1,587 MB peak was measured during the adaptation stage only; downstream-stage peak was not recorded, so this is not combined with confirmation resource estimates.

## Decision

**Inconsistent / inconclusive; the top-four target is not reproducibly beneficial.** The preliminary seed-42 CHOICE Macro-F1 difference was +1.11 pp. In the two new seeds it was +0.00 pp and -2.74 pp; the confirmation mean is -1.37 pp (sample SD 1.93 pp). Both seeds had lower JEPA validation loss for the variant, but downstream outcomes did not improve consistently. Effective rank was essentially unchanged/slightly lower, and the variant used more peak memory.

With only two confirmation seeds and small, differently composed validation subsets, observed differences could be sampling or optimization noise; no statistical significance can be claimed. The evidence does not justify expanding this variant into full pretraining or a full downstream matrix. **Recommendation: retain original JEPA for now; do not proceed with the multi-layer target on current evidence.** No additional experiment was launched.

For the final consolidated methodology, seed-wise tables, all-seed summary, and publication framing, see [the detailed confirmation analysis](multilayer_jepa_confirmation_analysis.md).

## Files

- Seed 123: `../confirmation_seed123_retry1/`; seed 2026: `../confirmation_seed2026/`.
- Preliminary seed 42: `pilot_results.json`.
- Aggregated metrics and split fingerprints: `confirmation_summary_detailed.json`.
- Confirmation peak GPU memory is measured separately for pretraining and downstream stages; reported total peak is their maximum.
- All artifacts are under `/tmp/atdl_remaining_work/`; project baselines and source files were not edited.
