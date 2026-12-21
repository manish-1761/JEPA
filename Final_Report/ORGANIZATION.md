# Project Organization

## Core research chain

1. `Phase_1_Pretraining_Audit/` - dataset audit and self-supervised pretraining.
2. `Phase_2_Downstream_Evaluation/` - three-model, three-seed downstream comparison.
3. `Phase_3_JEPA_Pilots/` - isolated JEPA objective pilots.
4. `Additional_Experiments/` - separate exploratory token-level hybrid experiment.
5. `Final_Report/` - final report, inventories, and consolidated metrics.

The primary submission report is `Final_Report/final_report.md`. A compatibility link remains at `outputs/final_report.md`.

## Canonical raw artifacts

- `data/bev-decision/` - official dataset splits.
- `outputs/phase1/` - Phase 1 metrics, plots, and legacy checkpoints.
- `outputs/phase2/` - original seed-42 Phase 2 metrics and plots.
- `outputs/research_audit/` - dataset and methodology audits.
- `experiments/phase2_seed123_2026/` - additional Phase 2 seeds and checkpoints.
- `src/` - shared implementation.

The phase folders in the project root preserve reports, portable runner copies, curated metrics, and provenance manifests. Raw metric and checkpoint locations remain under `outputs/` and `experiments/` and are linked rather than duplicated.
