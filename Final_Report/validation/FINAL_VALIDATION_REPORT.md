# Final Validation and Packaging Report

## Test suite

- Command: `.venv/bin/pytest -q`
- Result: **40 passed** in 63.75 seconds.
- Full captured output: [`pytest_full.txt`](pytest_full.txt)

## Additional smoke checks

- Parsed both `configs/phase1.yaml` and the packaged copy and confirmed their configured train/test Parquet paths exist.
- Imported `src.train_downstream` and `src.evaluate_downstream` without starting training or evaluation.
- Loaded the train Parquet through `load_and_clean_states`; 105,994 eligible states were returned.
- Loaded the packaged JEPA and MLM reusable encoders and tokenizers with `TRANSFORMERS_OFFLINE=1`. Each produced a `(1, 768)` latent on a one-text forward smoke check.
- Strict-loaded the actual `jepa_frac10_seed123` downstream checkpoint against the packaged JEPA encoder and completed a synthetic one-example forward pass.
- The existing suite's metric tests passed. No end-to-end official-test evaluation, training, pretraining, or data download was performed; the evaluation entrypoint was import-checked only to avoid another test-set evaluation.

Transformers logged the expected unused masked-language-model-head weights when initializing the generic DistilBERT backbone. The exported JEPA/MLM encoder state dictionaries loaded strictly and both forward checks succeeded.

## Reusable model package

- Archive: [`reproduction_package/reusable_encoders.tar.gz`](../reproduction_package/reusable_encoders.tar.gz)
- Archive SHA-256: recorded in and verified against [`reusable_encoders.tar.gz.sha256`](../reproduction_package/reusable_encoders.tar.gz.sha256)
- Per-file checksums: [`reproduction_package/SHA256SUMS`](../reproduction_package/SHA256SUMS)
- Archive checksum file: [`reproduction_package/reusable_encoders.tar.gz.sha256`](../reproduction_package/reusable_encoders.tar.gz.sha256)
- Contents: JEPA and MLM reusable context-encoder weights, tokenizer files, encoder metadata, and the Phase 1 configuration.
- The archive does not contain the 36 downstream fine-tuned checkpoints or base Hugging Face model files.

## Figures and submission audit

Four figures were generated in PNG and PDF formats from the authoritative three-seed summary. Figure 4 uses seed-paired differences; all error bars are sample SDs. The legacy seed-42 plots were not embedded or relabeled as multi-seed findings.

Audit-only CSV exports remain under `Additional_Experiments/audit_only_data_csv/`, outside the consolidated experimental results and the model archive. The token-level hybrid screen is identified separately in the report and discloses its official-test-set evaluation.
