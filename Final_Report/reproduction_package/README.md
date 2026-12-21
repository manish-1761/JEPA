# Reusable Encoder Package

This package contains the reusable JEPA and MLM context encoders used as
pretrained initializations in the downstream project. It is separate from the
Git source submission because each encoder checkpoint is approximately 265 MB.
Before loading, extract the archive in this directory:

```bash
tar -xzf Final_Report/reproduction_package/reusable_encoders.tar.gz \
  -C Final_Report/reproduction_package
```

## Contents

- `reusable_encoders/jepa/`: JEPA context-encoder state dict, encoder metadata,
  tokenizer configuration, and tokenizer files.
- `reusable_encoders/mlm/`: MLM context-encoder state dict, encoder metadata,
  tokenizer configuration, and tokenizer files.
- `configuration/phase1.yaml`: project JEPA pretraining configuration.
- `SHA256SUMS`: hashes for packaged configurations and encoder files.

The source files were copied from
`experiments/phase2_seed123_2026/backups/pretrained_encoders/`. The `full_config`
field in the JEPA metadata preserves historical run metadata; its original
output path is not a required destination for using these weights.

## Loading

From the project repository root, after extracting the archive, install the
dependencies in `requirements.txt` and load either exported encoder with the
repository's strict reusable-encoder loader:

```python
from pathlib import Path
from src.checkpointing import load_reusable_encoder

encoder, tokenizer, metadata = load_reusable_encoder(
    Path("Final_Report/reproduction_package/reusable_encoders/jepa")
)
```

Replace `jepa` with `mlm` to load the MLM encoder. The DistilBERT architecture
configuration is resolved by `transformers` using `distilbert-base-uncased`;
an initial load may require that base model to be available in the Hugging Face
cache. The exported `context_encoder.pt` contains the trained encoder weights.

## Reproducibility

The project-level configuration is `configs/phase1.yaml`. For downstream
training and evaluation entry points and their options, consult the Phase 2
report and source command help (`python src/train_downstream.py --help` and
`python src/evaluate_downstream.py --help`). The final report and consolidated
three-seed results are stored under `Final_Report/` and
`Phase_2_Downstream_Evaluation/artifacts/`.

This package contains reusable pretraining encoders, not the 36 downstream
best-model checkpoints. It does not include datasets or the base
`distilbert-base-uncased` model files. SHA-256 values are supplied for integrity
verification.
