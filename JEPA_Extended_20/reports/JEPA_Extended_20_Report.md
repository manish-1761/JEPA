# JEPA Extended 20 — Experiment Report

## Status and objective

This isolated experiment tests whether extending JEPA pretraining improves
structured decision representations while excluding downstream-validation
state text from the new pretraining corpus. The experiment is complete at 20
epochs. Seed-42 downstream validation screening is in progress; results will
be added after all scheduled screening runs finish. The official test split
was not read or evaluated.

## Initialization and methodological comparison

The original full JEPA training checkpoint was unavailable. The available
`outputs/phase1/checkpoints/checkpoint_pilot.pt` is a strict-compatible model
checkpoint from epoch 0 / optimizer step 7, not the completed training run,
and does not contain a complete scheduler/RNG resume state. It was not used.
The experiment therefore initialized from cached `distilbert-base-uncased`;
the target encoder began as the context encoder copy, and the predictor was
newly initialized with seed 42.

The original Phase 1 metrics document three completed epochs on 89,759
training and 9,973 validation states. The new run retained the original
seed-42 split assignments for eligible states but excluded downstream
validation state groups from both partitions, leaving 80,772 training and
8,956 pretraining-validation states. Therefore any difference from the
historical JEPA reflects both training duration and corpus-protocol changes;
it cannot be attributed to longer pretraining alone.

The historical downstream encoder artifact used for the baseline screen is
read-only and has SHA-256
`1c3db2331cb4f1ead2acb01ebca41a032379166c86a800232d4a73d7c02a4c49`.
Its exported metadata says five pretraining epochs, while the project
manifest reports three completed epochs. Exact epoch provenance is
unresolved; this artifact is not represented as a verified epoch-3
checkpoint.

## Controls and configuration

| Component | Configuration |
|---|---|
| Encoder | DistilBERT, 768 dimensions |
| Context representation | Masked-mean pooling, LayerNorm, L2 normalization |
| Target encoder | EMA copy, momentum 0.996 |
| Predictor | Two-layer residual predictor, hidden size 768 |
| Views | 25% contiguous span masking; spans up to 4 whitespace words; complete state as target |
| Loss | Normalized MSE |
| Optimizer | AdamW; encoder LR `3e-5`, predictor LR `1e-4`; weight decay `0.01` |
| Schedule | Cosine annealing to `1e-6`; no warmup (the original implementation does not apply its YAML warmup entry) |
| Batch / length / precision | 32 / 256 / BF16 autocast on CUDA |
| Gradient clipping | 1.0 |
| Seed | 42 for Python, NumPy, Torch, CUDA, and the data loader |
| Stopping | Maximum 20 epochs; configured patience 4 |

The executable implementation specifies encoder LR `3e-5`; the historical
experiment manifest has a conflicting `5e-5` entry. This experiment followed
the executable implementation, the source YAML, and the saved encoder
configuration.

## Dataset and filtering

Only `data/bev-decision/train.parquet` was read (SHA-256
`1b163182db155ba986c8ab8d3d582ac09ec1b1dcbc13c65d048e61379be9fe5b`). The
official test parquet was not accessed. Pretraining eligibility required at
least 8 whitespace-delimited words. Identical stripped states were
deduplicated using the project's state hash, and the original seed-42
90:10 state-group split was retained before downstream-validation filtering.

The downstream validation partition contains 10,896 unique state groups.
Among pretraining-eligible groups, 8,987 were removed from the original
pretraining-train partition and 1,017 from the original pretraining-validation
partition. The resulting 80,772 / 8,956 clean split has zero train-validation
overlap and zero overlap with the downstream validation groups.

| Partition | State groups | Mean words | Median words | 25th–75th percentile |
|---|---:|---:|---:|---:|
| Clean pretraining train | 80,772 | 113.75 | 44 | 19–118 |
| Clean pretraining validation | 8,956 | 117.74 | 45 | 19–118 |

The full per-domain distribution and state-group hashes are in
`dataset_info/clean_dataset_summary.json`,
`dataset_info/clean_pretraining_state_groups.csv`, and
`dataset_info/dataset_manifest.json`.

| Domain | Train groups | Validation groups |
|---|---:|---:|
| Browser interaction | 1,132 | 131 |
| Civic and safety operations | 248 | 18 |
| Contract evidence | 1,352 | 158 |
| Engagement and ranking | 755 | 98 |
| Financial reporting and banking | 4,076 | 446 |
| Game-state decisions | 1,376 | 141 |
| Reading comprehension | 1,733 | 193 |
| Response preference and quality | 5,478 | 606 |
| Retail, product, and shopping | 8,775 | 972 |
| Scientific and paper understanding | 6,971 | 790 |
| Sensory quality rating | 845 | 93 |
| Sentiment, emotion, and moderation | 15,119 | 1,631 |
| Software engineering and code | 4,934 | 584 |
| Software security | 4,771 | 559 |
| Spam detection | 757 | 83 |
| Spatial and logical reasoning | 11,095 | 1,221 |
| Support and intent routing | 4,639 | 479 |
| Tool and workflow decisions | 6,716 | 753 |

No eligible states were rejected during view generation. The average context
view contained 97.24 whitespace words. Because the model input is capped at
256 tokenizer tokens, longer state texts are truncated consistently by the
original tokenizer path.

## Hardware and training execution

Training used an NVIDIA RTX 4000 Ada Generation GPU (20,475 MiB VRAM) with
BF16 autocast. The complete run performed 50,500 optimizer steps. Average
epoch duration was approximately 5.6 minutes; total recorded training time
across the initial and resumed segments was 6,753 seconds (1 hour, 52 minutes,
33 seconds). Peak allocated GPU memory across epochs was 3,370 MiB.

The run initially stopped at epoch 10 after the configured four-epoch
non-improvement patience had been reached (best at epoch 6 at that point).
At the user's explicit direction it was resumed from the epoch-10 full-state
checkpoint with early stopping disabled. Validation loss improved on each
subsequent epoch, and training completed epoch 20. The continuation override
and resume provenance are recorded in `metrics/training_summary.json`.

## Epoch-wise pretraining results

| Epoch | Train loss | Validation loss | Mean latent SD | Mean pairwise cosine | Effective rank | Seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000230 | 0.000205 | 0.0329 | 0.1453 | 64.3 | 328.8 |
| 2 | 0.000275 | 0.000215 | 0.0333 | 0.1304 | 88.9 | 326.6 |
| 3 | 0.000260 | 0.000202 | 0.0332 | 0.1384 | 97.2 | 326.8 |
| 4 | 0.000238 | 0.000193 | 0.0332 | 0.1412 | 98.0 | 326.1 |
| 5 | 0.000223 | 0.000190 | 0.0332 | 0.1372 | 103.8 | 324.9 |
| 6 | 0.000214 | 0.000188 | 0.0333 | 0.1350 | 112.4 | 323.9 |
| 7 | 0.000207 | 0.000189 | 0.0333 | 0.1353 | 114.5 | 326.2 |
| 8 | 0.000201 | 0.000189 | 0.0333 | 0.1341 | 114.5 | 325.2 |
| 9 | 0.000196 | 0.000191 | 0.0334 | 0.1321 | 115.8 | 325.0 |
| 10 | 0.000191 | 0.000190 | 0.0334 | 0.1295 | 115.9 | 322.8 |
| 11 | 0.000187 | 0.000188 | 0.0334 | 0.1275 | 115.5 | 344.8 |
| 12 | 0.000182 | 0.000187 | 0.0334 | 0.1278 | 114.6 | 343.8 |
| 13 | 0.000179 | 0.000186 | 0.0334 | 0.1286 | 116.2 | 343.2 |
| 14 | 0.000176 | 0.000182 | 0.0334 | 0.1310 | 114.6 | 342.2 |
| 15 | 0.000172 | 0.000180 | 0.0333 | 0.1344 | 110.5 | 342.8 |
| 16 | 0.000169 | 0.000178 | 0.0332 | 0.1374 | 108.3 | 343.6 |
| 17 | 0.000167 | 0.000176 | 0.0331 | 0.1427 | 105.0 | 342.5 |
| 18 | 0.000164 | 0.000173 | 0.0330 | 0.1503 | 100.5 | 341.9 |
| 19 | 0.000163 | 0.000172 | 0.0328 | 0.1578 | 95.7 | 342.9 |
| 20 | 0.000162 | 0.000169 | 0.0326 | 0.1686 | 89.7 | 342.7 |

Epoch 20 is the best checkpoint by validation loss (`0.000168615`). Relative
to epoch 1, validation loss decreased by about 17.8%, while the training loss
decreased by about 29.7%. The epoch-20 validation diagnostic sample had
mean latent norm 1.0, mean dimension standard deviation 0.0326, mean
pairwise cosine 0.1686, and entropy effective rank 89.7 / 768. No configured
collapse warning was raised; the collapsed-dimension fraction was 0%.
Effective rank peaked near epochs 9–10 and then decreased, so the final
checkpoint did not maximize that diagnostic.

Historical original-run reference: validation loss was 0.0001139 at epoch 1,
0.0001642 at epoch 2, and 0.0002090 at epoch 3; its final mean latent SD was
0.0305 and mean pairwise similarity 0.2102. These values are descriptive only:
the historical run used the larger, non-filtered corpus and was not a
controlled data-matched baseline. The new run's lower final loss versus the
historical epoch-3 loss does not establish a duration-only effect.

Diagnostic curves are stored in `plots/`. Machine-readable epoch records and
the checkpoint comparison are in `metrics/training_metrics.csv`,
`metrics/training_metrics.json`, and `metrics/checkpoint_comparison.csv`.
All 20 checkpoint model states passed strict loading; `jepa_best.pt` matches
the minimum validation loss and `jepa_last.pt` is epoch 20.

## Downstream validation screening

The seed-42 screening matrix compares the read-only historical JEPA encoder
with pretraining checkpoints at epochs 5, 8, 10, 15, and 20, at label
fractions 10%, 25%, 50%, and 100%. Each uses the existing downstream model
and training protocol (3 epochs maximum, patience 2, learning rate `3e-5`,
batch 64) and the fixed internal validation split. Metrics are computed on
validation only; the official test parquet is never loaded. Screening
results are pending and will be added to this section once complete.

## Limitations and implications

The experiment is a single pretraining seed and downstream selection uses
seed 42; it does not support strong statistical claims. The historical
baseline encoder's epoch provenance is ambiguous, and its pretraining corpus
included downstream-validation state text, unlike the new clean corpus.
Changes therefore combine duration and data protocol. A positive validation
screen would be exploratory and should not be described as proof that longer
training alone caused the difference. No checkpoint was selected using the
official test set.

The run shows sustained reduction in JEPA validation loss through epoch 20
without configured collapse indicators. Whether that improves structured
decision performance is not established until the downstream validation
screen is complete. Any later confirmation seeds should be limited to a
checkpoint chosen using validation results and reported as separate runs.

## Reproducibility

From the repository root, use the commands in `README.md`. The exact
configuration is `configs/training_config.yaml`; the run log is
`logs/training.log`. The resume was performed from
`checkpoints/jepa_epoch_10.pt` / `checkpoints/jepa_last.pt`; RNG restoration
handles CPU RNG tensors even when the checkpoint is mapped to CUDA.
`dataset_info/dataset_manifest.json` records data hashes, clean split hashes,
and exclusion counts. All new experiment artifacts are confined to
`JEPA_Extended_20/`.
