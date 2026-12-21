# Design and Development of a Lightweight JEPA-Inspired Model for Structured Decision-Making

**Final consolidated research report**  
**Status:** Research complete; original JEPA retained  
**Date:** November 19, 2026

## 1. Abstract

This project investigated whether Joint-Embedding Predictive Architecture (JEPA)-inspired self-supervised pretraining on unlabeled BEV state text improves structured decision prediction relative to supervised DistilBERT fine-tuning and domain-adapted masked language model (MLM) pretraining. The implementation used a DistilBERT context encoder, an EMA target encoder, masked-mean pooling, a latent predictor, and normalized latent prediction. The downstream model was evaluated on CHOICE, NOUL, and SCORE tasks across 10%, 25%, 50%, and 100% labeled-data fractions.

The audited dataset contains 125,614 training and 24,386 official-test rows. For the main comparison, 36 runs cover three models, four label fractions, and three seeds. The official test set contained 44,162 decision questions and was held out from model training. Results are descriptive: only three random seeds were available, and the test set was used repeatedly rather than as a one-time confirmatory evaluation.

MLM achieved the highest mean overall accuracy at all four label fractions. JEPA did not establish a universal or consistent overall advantage over supervised learning or MLM, but it showed task-specific CHOICE Macro-F1 benefits, especially at 10%, 50%, and 100% labels. JEPA obtained the highest mean CHOICE Macro-F1 at 10% (20.69%), 50% (36.22%), and 100% (58.48%). Its mean overall Macro-F1 was highest at 100% (62.97%), while MLM led overall accuracy at every fraction.

Two isolated JEPA objective pilots did not establish a replacement objective. The masked-token pilot was neutral. A top-four-layer target pilot produced a one-seed CHOICE improvement that did not reproduce across two confirmation seeds: overall accuracy changed by -0.99 pp, overall Macro-F1 by -1.16 pp, and CHOICE Macro-F1 by -1.37 pp. It also required approximately 568 MB additional peak GPU memory. The original final-layer pooled JEPA target is therefore retained.

## 2. Introduction

Structured decision datasets combine environment descriptions with heterogeneous decision formats. This project focused on whether state-only representation learning can produce a useful encoder before limited decision labels are introduced. The central engineering objective was to compare the latent-prediction JEPA formulation with:

1. A supervised DistilBERT decision baseline.
2. An MLM-pretrained encoder adapted to the same state corpus.
3. The original final-layer JEPA target, plus narrowly evaluated JEPA objective variants.

The research was designed to avoid assuming that the JEPA name or latent objective automatically improves downstream performance. The official test set, downstream task heads, label fractions, state grouping, and model initialization were part of a matched experimental protocol.

## 3. Research Problem

Can JEPA-inspired self-supervised pretraining on unlabeled BEV state text learn representations that improve structured decision prediction under limited labeled data, particularly relative to direct supervised DistilBERT fine-tuning and domain-adapted MLM?

A complete answer requires considering overall accuracy, class-balanced Macro-F1, CHOICE candidate selection, NOUL binary decisions, SCORE ratings, label efficiency, representation diversity, and computational cost.

## 4. Research Objectives and Questions

The objectives were to:

- Preserve dataset provenance and verify train/test integrity.
- Implement a label-free JEPA pretraining pipeline without decision-target leakage.
- Implement an MLM baseline on the same state corpus.
- Fine-tune matched encoders over nested state-grouped label fractions.
- Evaluate CHOICE, NOUL, and SCORE performance on the official test set.
- Measure representation and pretraining diagnostics.
- Test isolated JEPA target variants before changing the main architecture.

The principal questions were:

1. Does JEPA improve overall or task-wise performance compared with supervised fine-tuning?
2. Does JEPA improve performance under 10% or 25% labeled data?
3. Does JEPA outperform domain-adapted MLM?
4. Which downstream decision task benefits, if any?
5. Do JEPA ablations improve performance reliably?

## 5. Background and Related Work

Non-generative latent-prediction approaches predict a target representation rather than reconstructing input tokens. Data2vec generalizes latent self-supervision across speech, vision, and language. I-JEPA applies predictive latent learning to self-supervised image representations. The JEPA formulation here is inspired by these approaches but is not a reproduction of a complete published recipe.

MLM remains a strong domain-adaptation baseline because token-level masking provides a direct lexical and contextual reconstruction objective. DistilBERT provides a lightweight shared language-model backbone for all compared models.

Key implementation influences are:

- EMA teacher encoders.
- Asymmetric context/target networks.
- Latent normalized-MSE prediction.
- Masked-mean sequence pooling.
- Unit-normalized representation spaces.
- Masked-language-model domain adaptation.

## 6. Dataset and Data Integrity

The project used the BEV Decision Mix dataset, default 150K configuration, with the pinned release recorded as `v1.0-150k`.

| Split | Rows | Unique normalized states | Decision questions |
|---|---:|---:|---:|
| Training | 125,614 | 116,655 | 239,747 |
| Official test | 24,386 | 23,352 | 44,162 |

The local and official train files have the same SHA-256 hash:
`1b163182db155ba986c8ab8d3d582ac09ec1b1dcbc13c65d048e61379be9fe5b`.
The local and official test files have SHA-256:
`eba9f9df6ad54ccdc3aa6516ab97e4f9dea4030422e0dc90510b85e462206a61`.

The audit verified schema and column parity for the replaced train file. It found zero overlap between normalized train and test states. This is evidence of state-level split separation, not a guarantee against every conceivable semantic or source leakage mechanism.

The audit also identified exact label-string matches in pretraining state text and an incomplete instruction-string leakage checker. Those findings are retained as methodological limitations; the downstream labels were not explicitly constructed into the pretraining objective.

The pretraining readiness audit further established that JEPA and MLM pretraining used unlabeled state text from the full eligible training split, including states later assigned to downstream validation. No downstream validation labels or official-test states were used in pretraining. This is a transductive unlabeled-covariate protocol: validation inputs were visible during representation learning and should not be described as fully unseen.

## 7. Methodology

Pretraining and downstream evaluation shared the DistilBERT backbone. For pretraining, state text was deduplicated and grouped before an internal 90%/10% split. The pretraining context was produced by span masking contiguous words at a target rate of 25%. The target view was the complete unmasked state.

Downstream training used state-grouped subsets at 10%, 25%, 50%, and 100% labels. Multiple questions from the same state remained in the same subset. The four fractions were nested within the state-sampling process. Each of seeds 42, 123, and 2026 was run across all three model types.

The official test split was held out from training and subgroup construction. It was evaluated for every main run and therefore repeated test use may favor optimistic model selection or overinterpretation. It is not presented as a one-time confirmatory validation set.

## 8. Model Architectures

### 8.1 Shared encoder

The shared DistilBERT encoder has 768 latent dimensions and uses masked-mean pooling followed by L2 normalization.

### 8.2 JEPA

The JEPA system contains:

- A context encoder updated by gradient descent.
- A target encoder initialized identically to the context encoder.
- A 2-layer, 768-dimension predictor with residual and normalization components.
- An EMA target encoder with momentum 0.996.
- Normalized-MSE prediction loss.
- No gradient through the target encoder.

### 8.3 MLM

The MLM baseline performs domain-adaptive masked-language-modeling on the same state corpus and masking objective family, then uses the resulting encoder for downstream fine-tuning.

### 8.4 Supervised baseline

The supervised baseline initializes DistilBERT and trains only the downstream decision architecture on labeled data.

## 9. JEPA Pretraining

The main JEPA run trained for three complete epochs on 89,759 training states and used 9,973 validation states. The recorded best validation loss was 0.000114 and the final recorded validation loss was 0.000209. Final epoch telemetry reported mean per-dimension standard deviation of 0.03045 and mean pairwise cosine similarity of 0.21025.

The model used 256-token maximum sequence length and span-masked context views. Unit-norm target latents and target gradient isolation were verified by implementation tests.

Collapse monitoring is informative but not conclusive. The epoch telemetry showed diverse unit-normalized representations, while a separate four-state reusable-encoder evaluation produced a lower mean dimension standard deviation and a larger pairwise cosine similarity and was therefore too small to rule out sampling effects. Pretraining diagnostics do not by themselves establish downstream usefulness.

## 10. MLM Pretraining

The MLM baseline used the same state corpus and was trained for one recorded epoch with a final validation loss of 1.2834. It was then used as the initialization for downstream fine-tuning under the matched label-fraction and seed schedule.

## 11. Experimental Design

The main matrix contained:

- 3 encoders: supervised, JEPA, MLM.
- 4 label fractions: 10%, 25%, 50%, 100%.
- 3 seeds: 42, 123, 2026.
- 36 downstream records.
- 44,162 official test decisions per record.

The primary metrics were accuracy, overall Macro-F1, task accuracy, task Macro-F1, and SCORE MAE. Means and sample standard deviations across seeds are reported. With only three seeds, these values are descriptive and no significance claim is made.

The figures below are regenerated from the authoritative consolidated three-seed summary; error bars show sample standard deviation across seeds. Figure 4 shows paired, seed-wise JEPA-minus-baseline differences in percentage points.

![Figure 1. Overall accuracy by labeled-data fraction; mean and sample SD across three seeds.](../Final_Report/figures/figure_1_overall_accuracy.png)

![Figure 2. Overall Macro-F1 by labeled-data fraction; mean and sample SD across three seeds.](../Final_Report/figures/figure_2_overall_macro_f1.png)

![Figure 3. Task-wise Macro-F1 by labeled-data fraction; mean and sample SD across three seeds.](../Final_Report/figures/figure_3_taskwise_macro_f1.png)

![Figure 4. Paired JEPA-minus-baseline differences in overall accuracy and Macro-F1; mean and sample SD across three seeds.](../Final_Report/figures/figure_4_jepa_paired_comparisons.png)

## 12. Downstream Tasks

- **CHOICE:** selection among candidate decisions or actions.
- **NOUL:** binary proposition or verification.
- **SCORE:** ordinal 7-class-style severity or quality rating.

The evaluation used the official test split and task-wise decomposition.

## 13. Evaluation Metrics

- **Accuracy:** fraction of correctly predicted decisions.
- **Macro-F1:** class-balanced F1 averaging across classes.
- **SCORE MAE:** mean absolute error for ordered score targets.
- **Mean ± sample SD:** descriptive three-seed aggregation.

Percentage-point differences are used for accuracy and Macro-F1. No inferential test is reported because the seed count is small and the test set was repeatedly evaluated.

## 14. Main Results

### 14.1 Overall and CHOICE results

| Labels | Model | Overall accuracy mean ± SD | Overall Macro-F1 mean ± SD | CHOICE Macro-F1 mean ± SD |
|---:|---|---:|---:|---:|
| 10% | Supervised | 53.50 ± 1.05 | 39.31 ± 1.14 | 12.07 ± 1.75 |
| 10% | JEPA | 54.18 ± 0.97 | 40.93 ± 1.68 | 20.69 ± 0.30 |
| 10% | MLM | 54.30 ± 0.36 | 40.13 ± 0.11 | 15.12 ± 4.40 |
| 25% | Supervised | 58.96 ± 0.14 | 49.11 ± 0.77 | 24.07 ± 4.00 |
| 25% | JEPA | 58.80 ± 0.42 | 48.85 ± 2.89 | 27.82 ± 6.45 |
| 25% | MLM | 62.43 ± 2.01 | 51.28 ± 2.33 | 31.91 ± 6.14 |
| 50% | Supervised | 64.08 ± 0.69 | 54.34 ± 0.90 | 34.45 ± 3.29 |
| 50% | JEPA | 61.87 ± 0.80 | 53.70 ± 0.97 | 36.22 ± 2.72 |
| 50% | MLM | 65.24 ± 2.56 | 56.13 ± 5.50 | 40.97 ± 16.19 |
| 100% | Supervised | 69.17 ± 0.22 | 61.10 ± 1.59 | 50.49 ± 5.40 |
| 100% | JEPA | 68.00 ± 0.49 | 62.97 ± 0.25 | 58.48 ± 1.53 |
| 100% | MLM | 70.16 ± 0.11 | 62.73 ± 2.76 | 54.81 ± 6.94 |

MLM has the highest mean overall accuracy at every label fraction. JEPA does not lead overall accuracy at any fraction, although it leads mean overall Macro-F1 at 100% by a small margin over MLM and a 1.87 pp margin over supervised learning.

### 14.2 Task-wise comparison

| Labels | Model | CHOICE acc / Macro-F1 | NOUL acc / Macro-F1 | SCORE acc / Macro-F1 / MAE |
|---:|---|---:|---:|---:|
| 10% | Supervised | 39.16 / 12.07 | 77.05 / 72.93 | 41.33 / 32.91 / 1.097 |
| 10% | JEPA | 42.61 / 20.69 | 75.30 / 70.28 | 40.72 / 31.81 / 1.117 |
| 10% | MLM | 40.69 / 15.12 | 77.19 / 72.64 | 41.80 / 32.63 / 1.061 |
| 25% | Supervised | 43.44 / 24.07 | 82.34 / 80.02 | 49.39 / 43.24 / 0.876 |
| 25% | JEPA | 45.54 / 27.82 | 80.84 / 77.81 | 47.10 / 40.92 / 0.911 |
| 25% | MLM | 51.94 / 31.91 | 82.22 / 79.47 | 49.14 / 42.46 / 0.876 |
| 50% | Supervised | 52.30 / 34.45 | 83.78 / 81.71 | 53.49 / 46.86 / 0.791 |
| 50% | JEPA | 48.66 / 36.22 | 82.93 / 80.48 | 51.71 / 44.39 / 0.827 |
| 50% | MLM | 54.96 / 40.97 | 84.11 / 81.79 | 53.14 / 45.63 / 0.800 |
| 100% | Supervised | 61.74 / 50.49 | 85.22 / 83.42 | 56.28 / 49.40 / 0.764 |
| 100% | JEPA | 60.05 / 58.48 | 84.51 / 82.50 | 55.34 / 47.92 / 0.774 |
| 100% | MLM | 63.42 / 54.81 | 85.90 / 84.25 | 56.44 / 49.12 / 0.756 |

## 15. Three-Seed Analysis

Across the main matrix, JEPA mean overall accuracy is lower than the supervised baseline at 25%, 50%, and 100% labels and approximately 0.68 pp lower than MLM at 10%. Its largest mean overall advantage is not accuracy but Macro-F1 at 100%: 62.97% versus 61.10% supervised and 62.73% MLM.

Three-seed variability is substantial for some task and MLM results, most notably CHOICE Macro-F1 at 50% and 100%. The reported standard deviations are not confidence intervals and do not establish significance. Paired seed comparisons should therefore be interpreted only as descriptive patterns.

## 16. Task-Wise Analysis

### 16.1 CHOICE

JEPA's clearest repeated descriptive pattern is CHOICE Macro-F1:

- At 10%, JEPA leads supervised by approximately 8.62 pp and MLM by 5.57 pp.
- At 25%, JEPA leads supervised by approximately 3.75 pp but trails MLM by 4.09 pp.
- At 50%, JEPA leads supervised by approximately 1.78 pp but trails MLM by 4.74 pp.
- At 100%, JEPA leads supervised by approximately 7.99 pp and MLM by 3.67 pp.

JEPA's CHOICE accuracy is not uniformly the highest: MLM leads CHOICE accuracy at 25%, 50%, and 100%, and JEPA leads only a mixed 10% comparison.

### 16.2 NOUL

JEPA underperforms the supervised baseline and MLM in mean NOUL accuracy and Macro-F1 for every fraction. The differences are small in some cases, but the aggregate pattern does not support a JEPA advantage for binary decisions.

### 16.3 SCORE

JEPA trails supervised and MLM on mean SCORE performance at most fractions. At 10%, 25%, 50%, and 100%, its SCORE MAE is 1.117, 0.911, 0.827, and 0.774. These values are higher (worse) than the lowest or generally competitive supervised and MLM counterparts. The result is exploratory rather than a demonstrated universal regression.

## 17. JEPA Ablation Studies

### 17.1 Masked token-level target pilot

A one-seed pilot compared pooled final-layer targets with prediction of final contextual teacher vectors at corrupted subword positions. It used 800 pretraining train groups and 854 downstream train examples.

The control and variant both reached 45.52% validation accuracy and 20.88% mean task Macro-F1 at the final downstream epoch. Task Macro-F1 values were identical for CHOICE, NOUL, and SCORE. The variant used approximately 570 MB additional peak GPU memory. This pilot was neutral and inconclusive, not evidence for a new target objective.

### 17.2 Multi-layer target confirmation pilot

A preliminary seed-42 pilot compared the original pooled final-layer target with an average of individually normalized top-four teacher layers. The preliminary CHOICE Macro-F1 change was +1.11 pp.

Two confirmation seeds were run with the same source encoder, grouped splits, downstream settings, initialization, and pilot schedule. The only intended target-construction difference was the control versus top-four-layer representation.

| Confirmation metric | Original mean | Variant mean | Paired difference |
|---|---:|---:|---:|
| Overall accuracy | 50.32% | 49.33% | -0.99 pp |
| Overall Macro-F1 | 26.31% | 25.15% | -1.16 pp |
| CHOICE Macro-F1 | 14.02% | 12.66% | -1.37 pp |
| NOUL Macro-F1 | 48.89% | 48.89% | 0.00 pp |
| SCORE Macro-F1 | 16.02% | 13.91% | -2.12 pp |

The CHOICE Macro-F1 change was 0.00 pp in seed 123 and -2.74 pp in seed 2026. The preliminary +1.11 pp result was not reproduced. The variant had lower pretraining validation loss in both confirmation seeds, but lower downstream validation loss did not follow: downstream loss was 0.00099 higher on average.

Representation diagnostics were similar. Effective rank differed by only -0.06, and both conditions remained finite and free of collapse warnings. Peak GPU memory increased from approximately 1,587 MB to 2,155 MB, a 568 MB overhead.

**Final objective-pilot decision: retain the original pooled final-layer JEPA target.** The multi-layer target is not retained. This negative result demonstrates that better pretraining loss or a one-seed CHOICE result did not establish reliable downstream utility.

### 17.3 Exploratory token-level hybrid screen (separate from main results)

A separate, one-seed token-level hybrid screen compared a pooled-target control with a hybrid objective at four label fractions. It evaluated the official test set, was not part of the controlled 36-run three-model comparison, and was not designed as an independent confirmation experiment. Its reported paired mean-task Macro-F1 changes were small (+0.0000, +0.0002, +0.0001, and +0.0006 in the report's recorded units across 10%, 25%, 50%, and 100% labels). Because it used the official test set and a single screen, these results are exploratory only: they are excluded from the main tables, do not support the primary hypothesis, and must not be used for model selection or claims of improvement.

## 18. Discussion

The experiments do not support a universal claim that JEPA is superior to supervised fine-tuning or MLM. MLM is the strongest overall descriptive model, especially for accuracy. JEPA's most defensible benefit is class-balanced CHOICE performance. The benefit may reflect useful state representation for candidate-discrimination tasks, but it is not consistent enough to explain overall performance or establish label-efficient superiority.

The 10% result is not simple evidence of a JEPA label-efficiency breakthrough. JEPA's overall accuracy exceeds supervised at 10%, but trails MLM slightly, with task behavior varying substantially. The 25%, 50%, and 100% results show higher CHOICE Macro-F1 in several comparisons but lower overall accuracy and weaker NOUL and SCORE performance.

Representation diagnostics establish pretraining stability more clearly than downstream utility. Similar effective rank and non-collapsed latent geometry do not predict task success. Lower JEPA pretraining loss in the multi-layer pilot likewise did not transfer to downstream improvement.

The pilot and main experimental results should remain separate: the main 36 runs use a longer official downstream protocol, while the objective pilots use small internal-validation subsets and short training schedules.

## 19. Limitations

- There are only three random seeds in the main matrix.
- The official test set was evaluated repeatedly across 36 records.
- Pretraining used unlabeled training-split state text that included downstream validation-state covariates; this transductive exposure must be accounted for when interpreting validation performance.
- No formal statistical significance testing or per-example paired bootstrap was performed.
- Domains and tasks have unequal sample sizes.
- The dataset audit establishes normalized state-level split separation, but not every possible semantic leakage mode.
- Exact label strings and instruction-related text require further audit.
- Pretraining diagnostics use limited and potentially sampling-sensitive representation evaluations.
- MLM and JEPA pretrained representations are not compared with all possible downstream architectures or hyperparameters.
- The objective pilots use short schedules and internal validation subsets.
- SCORE MAE was unavailable for the multi-layer pilot.
- The pretraining and downstream runtime measurements do not constitute a complete compute-cost benchmark.
- The separate token-level hybrid screen also evaluated the official test set, so its tiny one-seed differences are not confirmatory evidence.

## 20. Conclusion

The project successfully implemented and audited a JEPA-inspired representation-learning pipeline, a matched MLM baseline, and a 36-run downstream comparison. The evidence does not establish that the original JEPA representation universally improves structured decision-making.

MLM is the strongest overall model in the three-seed mean accuracy comparison at 10%, 25%, 50%, and 100% labels. JEPA provides the clearest relative benefit on CHOICE Macro-F1, although it does not lead overall accuracy or every CHOICE accuracy comparison. JEPA underperforms on NOUL and generally SCORE in the three-seed means.

The multi-layer target objective did not reproduce the preliminary CHOICE gain and showed downstream regressions and a substantial memory cost. It is not included in the final architecture. The negative ablation finding is scientific progress: it prevents unsupported expansion of an objective that was not stable across confirmation seeds.

## 21. Future Work

Future work could include:

- More random seeds and formal paired statistical analysis.
- Stronger leakage and duplicate-content audits.
- A single held-out confirmation test set reserved for final model selection.
- Larger or full-budget JEPA and MLM ablations.
- Alternative pooling, task-specific heads, and calibrated SCORE objectives.
- Domain-stratified evaluation with uncertainty intervals.
- Checkpoint and downstream runtime benchmarks.
- Independent verification of data and model licenses before publication.

No additional objective experiment or official-test evaluation should be conducted without a preregistered hypothesis and selection protocol.

## 22. References

1. Baevski, A., Hsu, W.-N., Xu, Q., Babu, A., Gu, J., & Auli, M. (2022). *data2vec: A General Framework for Self-Supervised Learning in Speech, Vision and Language*. Proceedings of the 39th International Conference on Machine Learning, PMLR 162, 1298-1312.
2. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 16200-16209.
3. LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence*. OpenReview.
4. BEV Decision dataset: `avbiswas/bev-decision`, default 150K mixture, pinned release `v1.0-150k`.

The final bibliography must be checked by the author against authoritative publications or repository metadata before external submission. DistilBERT and dataset license details are not presented as verified bibliographic claims in this report.
