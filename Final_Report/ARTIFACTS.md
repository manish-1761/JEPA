# Artifact Inventory

## Curated submission folders

- Phase reports and this navigation index.
- Phase 2 three-seed aggregate tables and CSVs; final plots are in `Final_Report/figures/`.
- Phase 3 per-pilot JSON configs/results and portable runner copies.
- Final consolidation report, inventories, audits, and source manifest.
- Additional token-level hybrid pilot artifacts outside the core phase chain.
- Phase 1 readiness audit records under `Phase_1_Pretraining_Audit/audits/`.
- Unused CSV exports and their audit records under `Additional_Experiments/audit_only_data_csv/` and `Additional_Experiments/token_level_hybrid_isolated/audit/`.
- Full test output and validation notes under `validation/`.
- A separate reusable-encoder archive and SHA-256 manifests under `reproduction_package/`.

## Canonical raw artifacts in the project tree

- Data: `data/bev-decision/train.parquet`, `data/bev-decision/test.parquet`
- Dataset/method audits: `outputs/research_audit/`
- Phase 1 metrics and plots: `outputs/phase1/`
- Original seed-42 Phase 2 results: `outputs/phase2/`
- Additional Phase 2 seeds: `experiments/phase2_seed123_2026/`
- Trained reusable encoders and run checkpoints: local `outputs/` and `experiments/` checkpoint folders
- Reusable JEPA and MLM encoders: `reproduction_package/reusable_encoders.tar.gz`, with tokenizer files, encoder metadata, phase 1 config, and SHA-256 checksums
- Pilot checkpoints and detailed logs from the original temporary run directory are not included; their required metrics and configurations are preserved in `Phase_3_JEPA_Pilots/`.

## Not included in Git

PyTorch checkpoint files (`*.pt`) are ignored by `.gitignore`. The separate archive contains the reusable JEPA and MLM pretrained encoders needed for downstream reproduction; it does not contain all 36 downstream best-model checkpoints or the base Hugging Face model files. The latter can be resolved by `transformers` when available locally or online. Per-run checkpoints remain in the canonical local `outputs/` and `experiments/` folders. Do not infer model-weight availability from the presence of metric JSON.

The audit-only CSV exports are retained under `Additional_Experiments/audit_only_data_csv/` for provenance review only. They are not listed as experimental results and are not included in the reusable-encoder archive.
