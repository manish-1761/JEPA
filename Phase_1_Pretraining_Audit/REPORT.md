# Phase 1 — Pretraining and dataset audit

## Purpose and implementation

Phase 1 builds JEPA-inspired and MLM encoder representations from BEV state text, without using decision labels as pretraining targets. The JEPA uses a DistilBERT context encoder, a frozen EMA target encoder (momentum 0.996), a two-layer predictor, masked-mean pooling, and normalized-MSE latent prediction. The MLM is the domain-adapted reference baseline. Implementation is in `src/jepa_model.py`, `src/encoder.py`, `src/predictor.py`, `src/losses.py`, `src/view_generator.py`, `src/train_phase1.py`, and `src/mlm_pretrain.py`; Phase 1 settings are in `configs/phase1.yaml`.

Dataset provenance, file hashes, schema, and train/test state overlap checks are recorded in `outputs/research_audit/dataset_integrity_report.md`. The local parquet files match the recorded official hashes: train SHA-256 `1b163182db155ba986c8ab8d3d582ac09ec1b1dcbc13c65d048e61379be9fe5b` (125,614 rows), test SHA-256 `eba9f9df6ad54ccdc3aa6516ab97e4f9dea4030422e0dc90510b85e462206a61` (24,386 rows). The pretraining pipeline extracts state text and groups duplicate states before splitting.

## Recorded results

The current manifest records JEPA training on 89,759 states and validation on 9,973 states over three epochs. Best recorded validation loss was 0.000114; final recorded validation loss was 0.000209. At the final epoch the saved training telemetry reports mean per-dimension standard deviation 0.03045 and pairwise cosine similarity 0.21025. The MLM baseline is recorded as one epoch on the same state corpus, with final validation loss 1.2834. See `outputs/experiment_manifest.json` and `outputs/phase1/metrics/phase1_metrics.json` for source values and details.

## Interpretation and caveats

These are pretraining diagnostics, not evidence of downstream superiority. The saved reusable-encoder evaluation sampled only four states and flagged a collapse warning (mean dimension std 0.01815, pairwise cosine 0.588, and 16.4% of dimensions below its threshold). Together with more dispersed epoch-level telemetry, this does not justify a definitive categorical claim that collapse was ruled out; report the diagnostics and sample-size limitation instead.

The dataset audit verifies source integrity and split separation, but the leakage checker is incomplete: its boolean checks instruction-string matches while `dataset_inspection.json` records 49 exact label-string matches in state text. Those matches alone do not prove target leakage, but the checker should not be described as a complete label audit. A separate readiness pilot completed 7 of 15 intended steps and did not pass its readiness criterion.

## Artifacts

- Main metrics and plots: `outputs/phase1/metrics/`, `outputs/phase1/plots/`
- MLM artifacts: `outputs/mlm/` and `outputs/mlm_20261030_080451/`
- Dataset/methodology audits: `outputs/research_audit/`
- Additional readiness reports: `reports/`

The full-size model checkpoints are local, ignored by Git, and must be distributed separately if required.
