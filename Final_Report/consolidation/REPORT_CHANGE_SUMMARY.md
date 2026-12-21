# Final ATDL Report Change Summary

## Primary report

- Updated: `Final_Report/final_report.md`
- Preserved historical draft: `Final_Report/consolidation/previous_outputs_final_report.md`

## Sections updated

The primary report was replaced by an audited 22-section consolidation covering:

- Abstract and research questions.
- Dataset provenance and integrity limitations.
- Matched experimental methodology.
- JEPA, MLM, and supervised architectures.
- Official-test evaluation protocol.
- Three-seed overall and task-wise results.
- JEPA masked-token and multi-layer objective pilots.
- Final research decision to retain original JEPA.
- Limitations, conclusion, future work, and references.

## Authoritative results incorporated

- `Final_Report/consolidation/results/three_seed_summary.csv`
- `Final_Report/consolidation/results/task_wise_summary.csv`
- `Final_Report/consolidation/results/consolidated_36_runs.csv`
- `Final_Report/consolidation/results/three_seed_summary.json`
- `Phase_2_Downstream_Evaluation/REPORT.md`
- `Phase_2_Downstream_Evaluation/artifacts/three_seed_performance.csv`
- `Phase_2_Downstream_Evaluation/artifacts/three_seed_paired_deltas.csv`
- `Phase_3_JEPA_Pilots/REPORT.md`
- `Phase_3_JEPA_Pilots/multilayer/confirmation_report.md`
- `Phase_3_JEPA_Pilots/multilayer/multilayer_jepa_confirmation_analysis.md`
- `outputs/research_audit/dataset_integrity_report.md`
- `outputs/research_audit/pretraining_method_audit.md`

## Outdated claims removed

The superseded report contained seed-42-only tables, an unresolved "active" experimental section, and stronger claims of JEPA superiority or definitive collapse ruling. These were removed from the primary report.

The primary report now explicitly states:

- MLM leads overall accuracy at all four label fractions.
- JEPA has task-specific CHOICE benefits but not a universal overall advantage.
- NOUL and SCORE patterns do not establish JEPA superiority.
- Three-seed means and sample standard deviations are descriptive.
- The official test set was repeatedly evaluated.
- Cross-split state separation is supported, but broader leakage is not definitively ruled out.
- The multi-layer target pilot is a negative finding and was not retained.

## Figures generated

Four figures were generated in PNG and PDF formats from `Final_Report/consolidation/results/three_seed_summary.csv` by `scripts/generate_three_seed_figures.py`:

- Overall accuracy by label fraction.
- Overall Macro-F1 by label fraction.
- CHOICE, NOUL, and SCORE Macro-F1 by label fraction.
- Seed-paired JEPA differences versus supervised and MLM for overall accuracy and Macro-F1.

Error bars show sample standard deviation across three seeds; paired-difference plots calculate within-seed deltas before aggregation. Legacy seed-42 plots under `outputs/phase2/plots/` are not used as final three-seed figures.

## Additional disclosures

- The separate token-level hybrid screen is identified as exploratory and excluded from the main results because it evaluated the official test set.
- The transductive exposure of downstream validation-state text to JEPA/MLM pretraining is explicitly documented.

## Validation and packaging

- The complete test suite passed: 40 tests; captured output is in `Final_Report/validation/pytest_full.txt`.
- Config paths, training/evaluation imports, training-data parsing, and offline loading/forward checks for both packaged reusable encoders passed; no training or official-test evaluation was run.
- A separate `reusable_encoders.tar.gz` contains the JEPA and MLM reusable encoder weights, tokenizer files, encoder metadata, Phase 1 configuration, and SHA-256 manifests. It does not contain every downstream fine-tuned checkpoint or base Hugging Face model files.
- The final validation details and packaging hash are recorded in `Final_Report/validation/FINAL_VALIDATION_REPORT.md`.

## References requiring verification

- Data2vec page ranges and author list should be confirmed from the authoritative publication.
- I-JEPA proceedings details should be confirmed from the authoritative publication.
- LeCun OpenReview publication metadata should be verified.
- DistilBERT should have a verified formal citation before external submission.
- BEV Decision dataset license and pinned release metadata should be verified against the repository.

## Numerical transcription audit

- Dataset train/test SHA-256 values were copied exactly from `outputs/research_audit/dataset_integrity_report.md`.
- The three-seed performance values in the primary report are based on the consolidated phase-2 JSON/CSV artifacts.
- The task-wise values are derived from the three-seed task summary.
- Pilot values are based on the complete and valid Phase 3 JSON artifacts.
