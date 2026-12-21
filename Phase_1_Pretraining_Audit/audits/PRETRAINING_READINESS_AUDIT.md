# JEPA Pre-Training Readiness Audit

**Audit date:** 2026-10-29  
**Repository:** `main` at `ae78539ac3c37291cd4a1e0754c9fec8013baaaa`  
**Decision:** **NO-GO for full training with the current scripts and output paths.** Bounded one-step objective/gradient smoke checks passed, but the JEPA and MLM exports required for downstream training are absent, output collisions are possible, and the historical results are not backed by the checkpoints currently present.

This audit did not launch a full run, evaluate a model on the official test labels, modify training code, or overwrite/delete any artifact. `plan.md` does not exist in this checkout, so no plan file was created or changed.

## 1. Repository and experiment overview

The research question is whether in-domain self-supervised pretraining improves structured decision prediction when only a fraction of training labels is used. The implemented comparison has:

- **Supervised:** standard, generally pretrained `distilbert-base-uncased` fine-tuned on decision labels. This is not a randomly initialized or from-scratch model.
- **JEPA-style:** DistilBERT context encoder, an EMA copy as target encoder, and an MLP predictor; the exported context encoder is later fine-tuned on decision labels.
- **MLM:** DistilBERT masked-language-model pretraining on the same state corpus; its transformer is exported and later fine-tuned on decision labels.

The implemented JEPA objective is latent prediction, not future-state prediction. `ViewGenerator(strategy="span_mask")` replaces randomly selected contiguous **words** (about 25%, spans up to four words) with the literal `[MASK]` string in the context. The target is the **complete same state**, not a suffix or a later state. `TextEncoder` produces a mean-pooled, LayerNorm-ed, L2-normalized 768-dimensional vector. The context encoder and residual MLP predictor receive gradients; the frozen target encoder receives no gradients and is updated after each optimizer step by parameter EMA with momentum 0.996. `JEPALoss("normalized_mse")` L2-normalizes both vectors and applies componentwise `torch.nn.functional.mse_loss` (mean over batch and dimensions). For unit vectors this is proportional to `2 - 2*cosine_similarity`; it is not token-level cross-entropy.

MLM instead corrupts token IDs at a 15% probability using `DataCollatorForLanguageModeling` and trains `DistilBertForMaskedLM` with its masked-token cross-entropy loss. It has no predictor or EMA target encoder. These are separate branches initialized from the same base checkpoint and trained on the state corpus; **MLM does not depend on JEPA**, and neither pretraining stage follows the other.

## 2. Dataset integrity and leakage findings

Both Parquet files were read in full with PyArrow. Their SHA-256 values match the values recorded in the existing `outputs/experiment_manifest.json`; this audit did not independently fetch the remote source.

| Split | Rows | Columns / schema | File size | SHA-256 |
|---|---:|---|---:|---|
| Train | 125,614 | `state: large_string`, `questions_json: large_string`, `domain: string`, `question_types: list<string>`, `question_count: int16` | 31,742,843 bytes | `1b163182db155ba986c8ab8d3d582ac09ec1b1dcbc13c65d048e61379be9fe5b` |
| Test | 24,386 | Same five columns and types | 5,745,752 bytes | `eba9f9df6ad54ccdc3aa6516ab97e4f9dea4030422e0dc90510b85e462206a61` |

All five columns have zero null values. Train has six empty/whitespace-only `state` values; test has none. There are 116,671 unique raw train states and 23,355 unique raw test states. Exact duplicate state-row counts are 8,943 train and 1,031 test; two complete train rows are identical, and no complete test rows are duplicated.

The full-split `state` intersections were checked raw, after `.strip()`, and after whitespace collapsing plus case folding: **zero overlap** in all three checks. Hashes of all complete rows also show zero train/test overlap. This is stronger than the test that samples only the first 1,000 states. No stable row/question identifier exists in the Parquet schema, so identifier-based provenance, semantically near-duplicate states, and cross-split duplicate decisions that use different state wording cannot be ruled out by these checks.

**Pretraining data path:** `load_and_clean_states` reads `state` and `domain` only, strips state text, filters fewer than eight words, and emits no question/label fields. `split_states` groups by state hash and makes a deterministic 90/10 train/validation split (seed 42), retaining only the first record per identical state when deduplicating. On the current train file this produces 105,994 eligible records / 99,732 unique state groups, split into 89,759 train and 9,973 validation states. The configured span-mask generator produced one pair per retained state in the measured data preparation. Neither Phase 1 nor MLM training reads `test.parquet`; no learned vocabulary or normalization is fitted from test data (the pretrained DistilBERT tokenizer is loaded).

**Downstream data path:** `parse_downstream_dataset` reads `questions_json` to extract `choice`, `noul`, and `score` labels. Its prompt builder includes state, instructions, and candidate/scale descriptions but not the label field. Full parsing yielded 239,747 train questions (100,870 choice; 93,918 noul; 44,959 score) and 44,162 test questions (18,554; 16,175; 9,433). All parsed targets fit their model-head ranges in the observed files. The audit verified zero exact train/test state overlap, but did not prove that no answer information is semantically present in state text. The existing string-search helper only checks a sample and only exact instruction/long-label substrings; it is not a general leakage proof.

**Validation nuance:** downstream validation is a fixed 10% state-group holdout from the train split. JEPA/MLM pretraining independently uses the entire eligible train split, including those downstream validation states' unlabeled text. No downstream validation labels are used by pretraining, and official test states are excluded; nevertheless, validation covariates are visible during pretraining. Treat this as a transductive unlabeled-data protocol, or create a pretraining partition that excludes downstream validation states if strict held-out validation inputs are required.

**Current test protocol:** the downstream checkpoint is selected by minimum validation cross-entropy, not by test metrics. However, the suite immediately evaluates each of its 12 model/fraction runs on the official test set, saves per-run test metrics, and plots test performance. That is repeated test feedback, even if the script does not use a test score to select a checkpoint. Freeze all choices before one final test evaluation, or clearly label the current multi-run test comparison as exploratory and do not use it to tune.

## 3. Pipeline and stage dependencies

```text
train.parquet
  ├─ state-only extraction, >=8 words, deduplicate/group exact states
  │    └─ seeded internal 90/10 pretraining split
  │         ├─ JEPA-style latent prediction ─> reusable context encoder (required for JEPA branch)
  │         └─ MLM token cross-entropy ─────> reusable context encoder (required for MLM branch)
  │
  └─ questions_json parser (labels remain targets, not prompt input)
       └─ seeded state-group 90/10 train/validation split
            └─ nested 10/25/50/100% train-label subsets
                 ├─ supervised DistilBERT fine-tuning
                 ├─ JEPA encoder + same decision heads/fine-tuning
                 └─ MLM encoder + same decision heads/fine-tuning
                      └─ validation-loss best checkpoint
                           └─ official test evaluation / aggregation
```

Phase 1 and MLM are **independent pretraining baselines**, not sequential phases. The supervised branch has no in-domain pretraining dependency. The JEPA/MLM downstream branches cannot run without their corresponding exported `context_encoder.pt`.

## 4. Training settings, commands, and checkpoint behavior

### Phase 1 — JEPA-style pretraining

**Command in README:** `python src/train_phase1.py --config configs/phase1.yaml`  
**Implementation:** reads train split only; state text is split/deduplicated; one masked/full-text pair per state. Initializes both encoders from `distilbert-base-uncased`; target is cloned from context. Model: DistilBERT + masked mean pooling + LayerNorm/L2 normalization, 2-layer residual latent predictor, fixed EMA 0.996.

| Setting | Actual configured / implemented value |
|---|---|
| Objective | Componentwise normalized latent MSE |
| Batch / accumulation | 32 / no gradient accumulation |
| Max sequence length | 256, dynamic padding, truncation |
| Optimizer | AdamW, encoder LR `3e-5`, predictor LR `1e-4`, weight decay `0.01` |
| Scheduler | `CosineAnnealingLR`, `T_max = all configured train steps`, `eta_min=1e-6`; **no warmup** |
| Epochs / steps | 5 configured; 2,805 train batches/epoch = 14,025 planned updates |
| Precision / clipping | BF16 autocast on CUDA; gradient norm 1.0 |
| Seed | Used for data split/view RNG; Python/Torch/DataLoader/model initialization are not globally seeded |
| Validation / selection | Full internal state-validation set each epoch; minimum validation latent loss selects `checkpoint_best.pt` and reusable encoder |
| Outputs | `outputs/phase1/checkpoints/{checkpoint_latest.pt,checkpoint_best.pt,checkpoint_epoch_N.pt,reusable_encoder/}`; `outputs/phase1/metrics/` and `plots/` |

The main runner has no resume CLI or invocation of `load_checkpoint`. It saves latest and milestone checkpoints at epoch boundaries, but does not save RNG/sampler state or support safe continuation. Saves write directly to fixed names, so a rerun can overwrite them and interruption can leave a partial file. `warmup_ratio` and `save_every_epoch` are in YAML but unused; `logging_steps` and `checkpoint_epochs` are used. The config's `test_parquet` key is not used by Phase 1.

### MLM — token reconstruction baseline

**README command is invalid:** `python src/mlm_pretrain.py --epochs 1 --batch-size 32` fails because `--batch-size` is not accepted. The parser accepts `--config`, `--epochs`, and `--max-steps`; batch size comes from YAML.

**Actual entrypoint command:** `python src/mlm_pretrain.py --config configs/phase1.yaml --epochs 1` (or omit `--epochs` for its CLI default of 5). It uses the same eligible train states and seeded 90/10 deduplicated state split; DistilBERT masked-LM initialization; 15% dynamic masking; masked-token cross entropy; batch 32; max length 256; AdamW LR `5e-5`, weight decay `0.01`; cosine schedule to `1e-6`; gradient clip 1.0; BF16 autocast on CUDA. It validates after each epoch with newly randomized MLM masks and exports only the best encoder weights based on validation MLM loss.

It hardcodes `outputs/mlm/checkpoints/reusable_encoder`, does not write a full resumable checkpoint or metrics history, does not expose a batch-size/output-dir flag, and has no resume behavior. `--max-steps` caps updates but still performs the epoch's full validation.

### Downstream training and evaluation

**Single run:** `python src/train_downstream.py --model-type {supervised,jepa,mlm} --fraction 0.10 --epochs 3 --batch-size 64 --seed 42 --patience 2 --lr 3e-5`  
**Suite command in README:**  
```bash
python src/run_label_efficiency_suite.py \
  --epochs 3 --patience 2 --batch-size 64 --lr 3e-5 \
  --fractions 0.10 0.25 0.50 1.00 \
  --models supervised jepa mlm --seeds 42
```

The actual validation split is 10% of unique train states with hard-coded split seed 42. The remaining 90% gives 98,070 candidate states / 213,140 labeled questions. The selected nested subsets are 9,807 / 24,518 / 49,035 / 98,070 states, corresponding to 21,215 / 53,504 / 106,685 / 213,140 examples. The suite runs 12 combinations: 3 models × 4 fractions × **one seed** by default. Different CLI seeds alter subset selection but do not seed model initialization, dropout, or DataLoader shuffling. One seed does not support a variability/significance claim.

All branches use the same fine-tuned encoder architecture and task heads (choice 10, noul 2, score 7); the pretrained branches load the exported encoder and fine-tune all parameters. The suite passes batch 64 and 3 epochs; single-run CLI defaults are batch 64 and 5 epochs. The optimizer is AdamW (`3e-5`, weight decay `0.01`), cosine schedule with no warmup, BF16 on CUDA, gradient clipping 1.0, max length 256. Validation is run each epoch; minimum validation loss saves the best checkpoint, with patience 2 in the suite. Checkpoints and run summaries use fixed `outputs/phase2` names and cannot resume.

`evaluate_downstream.py` computes accuracy, task macro-F1, an equally weighted mean of the three task macro-F1 values as `overall_macro_f1`, domain breakdowns, and SCORE MAE. The suite evaluates the official test split **after each run** and rewrites shared summary/plot paths. It does not choose the epoch on test data, but repeated evaluation and result inspection can influence later experiment choices.

## 5. Configuration/documentation/test inconsistencies

- README describes Phase 1 as 3 epochs; `configs/phase1.yaml` configures 5, and the present `phase1_metrics.json` records 3 historical epochs.
- README's MLM command passes unsupported `--batch-size`; actual batch size is config-controlled.
- README says 27 tests; the current suite run is **35 passed**.
- Historical docs/manifest describe old machine/software versions (e.g. PyTorch 2.14/CUDA 13.2, Transformers 5.17); the active environment is PyTorch 2.6.0+cu124, Transformers 5.21.0, Python 3.12.3, CUDA build 12.4. Requirements are lower bounds, not a lockfile.
- Existing methodology/final reports make claims about full runs and held-out test results. They are reports, not proof that the current checkout contains the corresponding model weights.
- In the current implementation `warmup_ratio` is not applied; there is no gradient accumulation; no global seed is applied; and no stage supports safe resume.
- `train_downstream.py` validates by states but pretraining uses all train states, including downstream validation text. Explicitly document this transductive feature-exposure or change the split protocol before final claims.

## 6. Machine, data-loading, memory, runtime, and storage

Snapshot during audit: NVIDIA RTX 4000 Ada Generation, 20,475 MiB VRAM, 15 MiB used, 20,005 MiB free, 0% utilization, no compute processes listed. BF16 is supported. RAM: 31 GiB total, 24 GiB available, no swap in use. Workspace filesystem: 226 GiB total, 56 GiB free (74% used). Existing `outputs/` is 1.3 GiB; `data/` is 67 MiB; `.venv/` is 5.8 GiB.

Measured I/O on this machine: PyArrow read train in 0.491 s and test in 0.024 s; downstream parse took 5.385 s for train and 0.900 s for test. These are measurements from this audit, not sustained training throughput.

Tokenizer profiling over all 125,614 nonempty train states found 19.7% longer than the configured 256 tokens (p50 92, p90 332, p95 504, maximum 6,956). Thus truncation is material and should be included in the methods/results. Full-run planned work is 14,025 JEPA updates; MLM is 2,805 updates for one epoch or 14,025 for five; the suite is at most about 55,494 downstream updates for its 12 runs at three epochs, before early stopping. These counts do **not** imply a runtime.

Audit-only forward/backward smoke checks used actual train text and no saved files:

| Stage | Result | Measured single-step time | Peak allocated VRAM |
|---|---|---:|---:|
| JEPA latent objective, one optimizer + EMA step | Finite loss 0.002580 | 0.87 s | 1,553 MiB |
| MLM objective, one optimizer step | Finite loss 2.032589 | 0.10 s | 1,810 MiB |
| Supervised downstream, one optimizer step | Finite loss 1.653646 | 0.18 s | 1,802 MiB |
| JEPA/MLM downstream loader path | Finite losses 1.636719 / 1.638021 | 0.05 s each | 1,801 MiB each |

The downstream JEPA/MLM loader smoke used temporary **unadapted base-encoder** artifacts because the actual exported weights are absent. It verifies the load/forward/backward plumbing only, not a trained JEPA/MLM dependency. These batch-2/short-run timings are not representative throughput or peak memory for configured batches 32/64 and 256-token inputs. The existing historical Phase 1 metrics (~33 s/epoch, ~2 GiB peak) are not a trustworthy current-machine benchmark: the corresponding checkpoint is missing and its evaluation summary references a different absolute workspace. **No precise runtime estimate is justified.** Before full runs, use 20–50 timed steps after warmup per stage at configured batch sizes, actual length distribution, BF16, and production DataLoader settings; record examples/sec, GPU peak, and end-to-end loader time.

Storage appears sufficient for a staged run, but preserve headroom. The existing Phase 1 pilot file is 1.08 GB; the historical full checkpoint size cannot be verified because those files are absent. Five milestone checkpoints plus best/latest may consume several GB. Twelve downstream checkpoints at the existing supervised checkpoint's 266 MB scale would be about 3.2 GB. Ensure the new run layout leaves ample space and is isolated from the current `outputs/`.

## 7. Existing artifacts and preservation

Current Git state is `main` at the commit above, with pre-existing modified files `src/checkpointing.py`, `src/downstream_model.py`, `src/evaluate_downstream.py`, `src/mlm_pretrain.py`, `src/run_label_efficiency_suite.py`, and `src/train_downstream.py`, plus untracked `tests/test_checkpoint_loading_and_fallback.py`. These changes were not altered. `pytest -q` was run and **35 passed in 32.93 s**.

Artifact inventory and status:

- `outputs/phase1/checkpoints/checkpoint_pilot.pt`: present, 1,076,230,824 bytes; exploratory pilot.
- `outputs/phase1/checkpoints/checkpoint_best.pt`, `checkpoint_latest.pt`: **missing**.
- `outputs/phase1/checkpoints/reusable_encoder/`: tokenizer/config present, but `context_encoder.pt` **missing**.
- `outputs/mlm/checkpoints/reusable_encoder/`: tokenizer/config present, but `context_encoder.pt` **missing**.
- `outputs/phase2/checkpoints/`: only `supervised_frac10_seed42_best.pt` is present; its matching train JSON was modified during earlier setup. Historical JEPA/MLM test/train metrics, full result summaries, plots, and reports are present, but the corresponding complete set of model checkpoints is not.
- `outputs/phase1/metrics/phase1_metrics.json` records three epochs; `evaluation_summary.json` claims a reusable encoder was verified but points at `/home/mml_07/...`, not this checkout. This checkout lacks the referenced full checkpoint and encoder weights. Treat these historical metrics/reports as exploratory and not reproducible from current artifacts.
- `outputs/experiment_manifest.json`, `outputs/final_report.md`, research-audit docs, and phase reports are existing historical reports. Preserve them; do not treat them as current model artifacts.

**Overwrite risk:** Phase 1 writes to fixed `outputs/phase1` names (though its YAML output path can be changed). MLM hardcodes `outputs/mlm`; downstream training and suite hardcode `outputs/phase2`. Re-running overwrites same-named checkpoints/metrics; the suite rewrites summary JSON/CSV/plots. MLM validation export overwrites tokenizer/config and would create the currently missing weights in the existing directory. There is no unique run ID, resume protection, atomic checkpoint save, or skip-existing guard. Do not launch those commands against the current output paths. Add output-dir/run-id support (and safe resume or explicit fail-if-exists behavior) before full execution.

## 8. Risks and required fixes before full training

1. **Missing mandatory pretrained weights:** downstream JEPA/MLM training will fail by design. Rebuild both exports in an isolated run directory; do not use the historical metric JSON as a substitute.
2. **Artifact collisions:** give Phase 1, MLM, downstream checkpoints, metrics, and plots one unique run root each; make existing paths fail closed rather than silently overwrite. A Phase 1 config override alone does not isolate MLM/downstream.
3. **No reliable resume:** implement/verify end-of-epoch resume with epoch, optimizer, scheduler, and RNG/sampler state (or explicitly restart only in a new run directory). MLM currently only exports weights.
4. **Test feedback:** freeze run settings/checkpoint rules before touching test labels; evaluate the official test set once after all runs are fixed. Separate test results from tuning plots.
5. **Validation covariates:** document pretraining exposure to downstream validation state text as transductive, or exclude those state groups from pretraining if validation inputs must remain unseen.
6. **Reproducibility:** seed Python, NumPy, Torch/CUDA, and DataLoader generators for each run; record exact config, dependency freeze, dataset hashes, start/end time, and checkpoint hashes.
7. **Stale claims/config drift:** reconcile README/docs with five configured epochs and actual CLI options; mark historical results as historical until artifacts are re-created and linked.
8. **No statistically stable label-efficiency estimate:** one seed is configured. Add independent seeds before making variance/significance claims; keep validation split fixed and test access sealed.
9. **Length/truncation:** report the measured 19.7% >256-token rate; predeclare max length and any truncation policy rather than tuning on test outcomes.

## 9. Recommended order and gates

1. **A — Data/tests:** retain the verified file hashes, full overlap check, current `pytest -q` result, and exact environment manifest.
2. **B — Isolated smoke tests:** run actual-text JEPA, MLM, and downstream forward/backward; assert finite loss, expected trainable gradients, no target gradients, EMA changes, and valid class bounds. Keep outputs temporary or in a new run root.
3. **C — Representative throughput:** run 20–50 warmup/timed updates per objective at configured batch/sequence settings, record GPU peak and samples/sec, and confirm no OOM with storage headroom.
4. **D/E — Independent pretraining:** run JEPA and MLM from the same pinned config/data in separate run roots. JEPA is the representation-prediction method; MLM is the comparison baseline. Use validation loss only for pretraining checkpoint selection. Export and hash each encoder.
5. **F — Downstream matrix:** train supervised, JEPA, and MLM at 10/25/50/100% nested state-level subsets. Use multiple seeds for inferential claims. Select checkpoints using only validation cross-entropy.
6. **G/H — Final evaluation/analysis:** after model choices and analysis plan are frozen, run one official-test evaluation per final checkpoint; aggregate task/domain metrics and confidence intervals, then conduct error analysis. Do not tune from test plots.

### Smoke commands and pass criteria

Safe checks already run in this audit:

```bash
source .venv/bin/activate
pytest -q
```

Result: 35 passed. One-step actual-text smoke checks for JEPA, MLM, and downstream paths also passed with finite losses; no repository model/checkpoint artifacts were written. JEPA/MLM downstream smoke used temporary base-weight stubs, so the real dependency gate remains **failed** until trained exports exist.

Before any full run, require a controlled smoke at production batch/sequence settings. Pass only if: loss is finite; context/predictor or MLM parameters receive nonzero gradients; JEPA target parameters receive no gradients and change only after EMA; downstream loaded encoder source is the intended run's exported checkpoint; labels are in head range; no OOM; measured peak leaves an agreed VRAM reserve; and output artifacts land only under a new unique run root. Stop on any failed assertion or output path collision.

The existing Phase 1 pilot command writes a checkpoint, so redirect it before use:

```bash
set -e
source .venv/bin/activate
python - <<'PY'
from pathlib import Path
import yaml

config = yaml.safe_load(Path("configs/phase1.yaml").read_text())
config["experiment"]["output_dir"] = "outputs/readiness_smoke_20261029/phase1"
Path("/tmp/jepa_phase1_readiness_smoke.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False)
)
PY
python src/train_phase1.py --config /tmp/jepa_phase1_readiness_smoke.yaml --pilot
```

This is a 15-step pilot, not full training. It is isolated from existing Phase 1 artifacts, but the pilot path is FP32 rather than the configured BF16 full-run path, so its throughput is not a production estimate. **There is currently no safe equivalent MLM/downstream CLI smoke command** because their output paths are hardcoded to existing artifact directories; add output isolation first. The exact full-run commands documented above are not approved to run against current paths.

## 10. Final readiness decision

**NO-GO for full training as currently wired.** Dataset integrity checks, automated tests, cached backbone, current GPU availability, and bounded objective smoke checks pass. The blockers are missing JEPA/MLM exports, unsafe shared output paths, lack of reliable resume/reproducibility controls, and repeated test evaluation in the suite. The report's historical full-run claims cannot be reproduced from the current checkpoints. Revisit GO after these gates are addressed and a representative, isolated throughput/memory smoke passes.
