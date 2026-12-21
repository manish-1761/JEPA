# JEPA-Inspired Representation Learning for Structured Decision-Making

Final-year ATDL research project evaluating JEPA-style self-supervised pretraining on unlabeled BEV decision-state text against supervised DistilBERT and domain-adapted masked language modeling.

## Submission structure

| Folder | Contents |
|---|---|
| [Phase_1_Pretraining_Audit/](Phase_1_Pretraining_Audit/README.md) | Dataset provenance and integrity, JEPA/MLM pretraining, and representation diagnostics |
| [Phase_2_Downstream_Evaluation/](Phase_2_Downstream_Evaluation/README.md) | Three-model comparison across four label fractions and three seeds; 36 run records |
| [Phase_3_JEPA_Pilots/](Phase_3_JEPA_Pilots/README.md) | Masked-token and multi-layer target objective pilots |
| [Additional_Experiments/](Additional_Experiments/README.md) | Separate exploratory token-level hybrid experiment |
| [Final_Report/](Final_Report/final_report.md) | Submission-ready consolidated report and supporting provenance |

Shared implementation and research infrastructure stay at the project root:

```text
configs/                  Experiment configuration
data/bev-decision/        Verified train/test Parquet files
src/                      Shared data, model, training, and evaluation code
scripts/                  Dataset and experiment utilities
tests/                    Unit tests
outputs/                  Canonical raw Phase 1/2 metrics, plots, and audits
experiments/               Additional Phase 2 seeds, logs, manifests, checkpoints
```

The phase folders contain reports, curated results, and navigation to raw artifacts. Raw outputs and checkpoints remain in their original canonical paths to preserve provenance and runnable scripts. Model weights (`*.pt`) are excluded from Git; the reusable JEPA/MLM encoders and their tokenizer/configuration files are packaged separately in `Final_Report/reproduction_package/`.

## Main findings

Across three seeds, MLM has the highest mean overall accuracy at all four label fractions. JEPA's most consistent relative strength is CHOICE Macro-F1, but it does not lead every fraction or task. The multi-layer target pilot did not reproduce its initial CHOICE improvement; the final architecture retains the original JEPA target.

Results are descriptive. The main 36-run matrix repeatedly evaluates the official test set, and three seeds do not establish statistical significance. See [the final report](Final_Report/final_report.md) for limitations and the full analysis.

## Reproducibility

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Do not rerun training scripts merely to inspect the artifacts; they may write new checkpoints and metrics. For external submission, verify bibliography, dataset/model license compatibility, and artifact policies.
