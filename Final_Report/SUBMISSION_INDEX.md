# ATDL JEPA Project Index

The phase folders are at the JEPA repository root. This index is retained as a supplementary navigation and scope note.

## Research question

Does JEPA-inspired self-supervised pretraining on unlabeled BEV decision-state text improve structured downstream decision prediction, particularly with limited labeled data, compared with supervised DistilBERT and domain-adapted MLM?

## Phase map

| Phase | Purpose | Canonical report | Main code and results |
|---|---|---|---|
| 1 - Pretraining and audit | Dataset provenance, JEPA/MLM objectives, training stability, representation diagnostics | [Phase 1 report](../Phase_1_Pretraining_Audit/REPORT.md) | [Phase 1 index](../Phase_1_Pretraining_Audit/README.md), `../outputs/phase1/`, `../outputs/mlm/`, `../outputs/research_audit/` |
| 2 - Downstream evaluation | Three-model comparison across four label fractions and three seeds; task/domain analysis | [Phase 2 report](../Phase_2_Downstream_Evaluation/REPORT.md) | [Phase 2 index](../Phase_2_Downstream_Evaluation/README.md), `../outputs/phase2/`, `../experiments/phase2_seed123_2026/`, [consolidated tables](../Phase_2_Downstream_Evaluation/artifacts/) |
| 3 - JEPA objective pilots | Isolated multi-layer target pilot/confirmation and masked-token objective pilot | [Phase 3 report](../Phase_3_JEPA_Pilots/REPORT.md) | [Phase 3 index](../Phase_3_JEPA_Pilots/README.md), [pilot runners](../Phase_3_JEPA_Pilots/scripts/) |
| Final report | Consolidated 36-run and pilot evidence | [Primary report](final_report.md) | [Consolidation artifacts](consolidation/), [change summary](consolidation/REPORT_CHANGE_SUMMARY.md) |
| Additional experiments | Token-level hybrid experiments outside the core phase chain | [Additional experiment index](../Additional_Experiments/README.md) | [Token-level hybrid isolation](../Additional_Experiments/token_level_hybrid_isolated/) |

Shared architecture and utilities remain under `../src/`; they are deliberately not split into duplicate phase-specific copies. `../tests/` contains code tests. The phase reports identify the exact source files and existing result locations.

Key research references and dataset citation notes are collected in [REFERENCES.md](REFERENCES.md).

## Main conclusion

The three-seed downstream results are descriptive rather than statistically conclusive. MLM has the highest mean overall accuracy at all four label fractions; JEPA's most consistent relative strength is CHOICE Macro-F1, but not uniformly against MLM. Neither Phase 3 pilot established a reproducible improvement: the top-four-layer target confirmation was unfavorable on average, while masked-token prediction matched downstream scores in one short seed and used more GPU memory.

## Submission and reproducibility notes

- Dataset files are `../data/bev-decision/{train,test}.parquet`; provenance hashes and split checks are documented in `../outputs/research_audit/dataset_integrity_report.md`.
- The final report embeds four new three-seed figures under `figures/`; they are regenerated from the authoritative consolidated summary, not the legacy seed-42 plots.
- Full test output is saved in `validation/pytest_full.txt`; the accompanying validation report records the full-suite and checkpoint/data/config smoke checks.
- Reusable JEPA and MLM encoders, tokenizer files, encoder metadata, phase 1 configuration, and checksums are packaged separately under `reproduction_package/`. The package does not include every downstream fine-tuned checkpoint or base Hugging Face files.
- Audit-only CSV exports remain under `../Additional_Experiments/audit_only_data_csv/` and are not experimental result tables.
- Phase 3 runner defaults write to a new directory under `experiments/phase3_*` and refuse to overwrite existing output. Running them starts training; no runner was executed while organizing this submission.
- The official test set was evaluated repeatedly across the 36 downstream runs. Keep that limitation explicit; do not describe the test set as an untouched one-time confirmatory evaluation.
- The separate token-level hybrid screen evaluated the official test set and is reported only as an exploratory, non-confirmatory experiment outside the main result tables.
- The legacy output-report path `../outputs/final_report.md` is a compatibility link. Use `final_report.md` and the phase reports for current findings.
- Before external submission, include a complete bibliography and ensure the target venue's ethics, data-use, and artifact policies are met.
