import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    np.__dict__["__version__"] = version("numpy")
except Exception:
    pass

ROOT = Path.cwd()
OUT = ROOT / "Final_Report" / "consolidation"
RESULTS = OUT / "results"
REPORT = OUT / "report"
INVENTORY = OUT / "inventory"
AUDIT = OUT / "audit"
FIGURES = OUT / "figures"
for p in (OUT, RESULTS, REPORT, INVENTORY, AUDIT, FIGURES,
          RESULTS / "confusion_matrices", FIGURES / "architecture",
          FIGURES / "overall_comparison", FIGURES / "task_wise_comparison",
          FIGURES / "confusion_matrices"):
    p.mkdir(parents=True, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# Baseline preservation evidence
subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
               check=True, stdout=(AUDIT / "git_head_before.txt").open("w"))
subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain=v1"],
               check=True, stdout=(AUDIT / "git_status_before.txt").open("w"))
disk_gpu = subprocess.run(
    "df -h . && (nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true)",
    shell=True, check=True, text=True, stdout=subprocess.PIPE
).stdout
(AUDIT / "disk_gpu_before.txt").write_text(disk_gpu)


# Source inventory
manifest = {}
for path in sorted(ROOT.rglob("*")):
    if path.is_file() and "Final_Report/consolidation" not in path.as_posix():
        try:
            manifest[str(path.relative_to(ROOT))] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        except OSError:
            pass
(AUDIT / "source_file_manifest_before.json").write_text(json.dumps(manifest, indent=2))
source_rows = [{
    "path": p,
    "size_bytes": v["size_bytes"],
    "sha256": v["sha256"],
} for p, v in manifest.items()]
pd.DataFrame(source_rows).to_csv(INVENTORY / "source_artifact_inventory.csv", index=False)


def load_metric(path):
    obj = json.loads(path.read_text())
    return obj


# Collect seed 42 from the label-efficiency summary
seed42 = pd.read_csv(ROOT / "outputs/phase2/metrics/label_efficiency_summary.csv")

# Collect seeds 123/2026 from official test metric JSON
records = seed42.to_dict("records")
for path in sorted((ROOT / "experiments/phase2_seed123_2026/test_metrics").glob("*.json")):
    obj = load_metric(path)
    frac = float(obj["label_fraction"])
    records.append({
        "model_type": obj["model_type"],
        "label_fraction": frac,
        "label_fraction_pct": int(round(frac * 100)),
        "seed": int(obj["seed"]),
        "train_duration_sec": obj.get("eval_duration_sec"),
        "peak_vram_gb": None,
        "best_epoch": None,
        "best_val_loss": None,
        "best_val_acc": None,
        "test_overall_acc": obj["overall_accuracy"],
        "test_overall_macro_f1": obj["overall_macro_f1"],
        "test_choice_acc": obj["task_accuracies"]["choice"],
        "test_choice_macro_f1": obj["task_macro_f1s"]["choice"],
        "test_noul_acc": obj["task_accuracies"]["noul"],
        "test_noul_macro_f1": obj["task_macro_f1s"]["noul"],
        "test_score_acc": obj["task_accuracies"]["score"],
        "test_score_macro_f1": obj["task_macro_f1s"]["score"],
        "test_score_mae": obj.get("score_mae"),
        "eval_duration_sec": obj.get("eval_duration_sec"),
        "checkpoint_name": obj["checkpoint"],
    })

df = pd.DataFrame(records)
# Attach available training/validation fields for seeds 123 and 2026.
for tp in sorted((ROOT / "experiments/phase2_seed123_2026/training_metrics").glob("*.json")):
    tobj = json.loads(tp.read_text())
    mask = ((df["model_type"] == tobj["model_type"]) &
            (df["label_fraction"] == float(tobj["label_fraction"])) &
            (df["seed"] == int(tobj["seed"])))
    if mask.any():
        df.loc[mask, "train_duration_sec"] = float(tobj.get("duration_sec", np.nan))
        df.loc[mask, "best_epoch"] = int(tobj.get("best_epoch", np.nan))
        df.loc[mask, "best_val_loss"] = float(tobj.get("best_val_loss", np.nan))
        df.loc[mask, "best_val_acc"] = float(tobj.get("best_val_acc", np.nan))
df = df.rename(columns={
    "model_type": "method",
    "test_overall_acc": "overall_accuracy",
    "test_overall_macro_f1": "overall_macro_f1",
    "test_choice_acc": "choice_accuracy",
    "test_choice_macro_f1": "choice_macro_f1",
    "test_noul_acc": "noul_accuracy",
    "test_noul_macro_f1": "noul_macro_f1",
    "test_score_acc": "score_accuracy",
    "test_score_macro_f1": "score_macro_f1",
    "test_score_mae": "score_mae",
})
df = df.sort_values(["method", "label_fraction", "seed"])
df.to_csv(RESULTS / "consolidated_36_runs.csv", index=False)


# Run inventory for every expected combination
run_rows = []
methods = ["supervised", "jepa", "mlm"]
fractions = [0.10, 0.25, 0.50, 1.00]
seeds = [42, 123, 2026]
for method in methods:
    for frac in fractions:
        for seed in seeds:
            matches = df[(df.method == method) & (df.label_fraction == frac) & (df.seed == seed)]
            if len(matches) == 1:
                row = matches.iloc[0]
                metrics_path = (
                    ROOT / "outputs/phase2/metrics" / f"{method}_frac{int(frac*100)}_seed42_test_metrics.json"
                    if seed == 42 else
                    ROOT / "experiments/phase2_seed123_2026/test_metrics" /
                    f"{method}_frac{int(frac*100)}_seed{seed}.json"
                )
                checkpoint = row["checkpoint_name"]
                checkpoint_candidates = list((ROOT / "outputs/phase2/checkpoints").glob(checkpoint))
                checkpoint_candidates += list((ROOT / "experiments/phase2_seed123_2026/checkpoints").glob("**/" + checkpoint))
                cpath = checkpoint_candidates[0].as_posix() if checkpoint_candidates else ""
                status = "completed_verified" if metrics_path.exists() else "missing"
            else:
                status = "missing"
                cpath = ""
                metrics_path = ""
            run_rows.append({
                "method": method,
                "label_fraction": frac,
                "seed": seed,
                "run_directory": "outputs/phase2" if seed == 42 else "experiments/phase2_seed123_2026",
                "configuration_path": "configs/phase1.yaml",
                "checkpoint_path": cpath,
                "metrics_path": str(metrics_path.relative_to(ROOT)) if isinstance(metrics_path, Path) and metrics_path.exists() else "",
                "predictions_path": "",
                "completion_status": status,
                "evaluation_status": "evaluated" if status != "missing" else "missing",
                "notes": "Official test metrics available; no row-level predictions found for these runs.",
            })
pd.DataFrame(run_rows).to_csv(INVENTORY / "run_inventory.csv", index=False)


# Three-seed statistics
metric_cols = [
    "overall_accuracy", "overall_macro_f1", "choice_accuracy", "choice_macro_f1",
    "noul_accuracy", "noul_macro_f1", "score_accuracy", "score_macro_f1", "score_mae",
]
summary_rows = []
for method in methods:
    for frac in fractions:
        sub = df[(df.method == method) & (df.label_fraction == frac)]
        for metric in metric_cols:
            vals = sub[metric].dropna().astype(float)
            if len(vals):
                summary_rows.append({
                    "method": method,
                    "label_fraction": frac,
                    "metric": metric,
                    "n_valid_seeds": len(vals),
                    "mean": vals.mean(),
                    "sample_sd": vals.std(ddof=1) if len(vals) > 1 else 0.0,
                    "minimum": vals.min(),
                    "maximum": vals.max(),
                    "seed_42": sub.loc[sub.seed == 42, metric].iloc[0] if len(sub.loc[sub.seed == 42, metric]) else None,
                    "seed_123": sub.loc[sub.seed == 123, metric].iloc[0] if len(sub.loc[sub.seed == 123, metric]) else None,
                    "seed_2026": sub.loc[sub.seed == 2026, metric].iloc[0] if len(sub.loc[sub.seed == 2026, metric]) else None,
                })
summary = pd.DataFrame(summary_rows)
summary.to_csv(RESULTS / "three_seed_summary.csv", index=False)
(RESULTS / "three_seed_summary.json").write_text(json.dumps(summary.to_dict("records"), indent=2))


# Majority baselines from the training and test CSV split
train = pd.read_csv(ROOT / "data_csv/train.csv")
test = pd.read_csv(ROOT / "data_csv/test.csv")
baseline_rows = []
for task in ["choice", "noul", "score"]:
    tr = train[train.task_type == task]
    te = test[test.task_type == task]
    majority = tr.target_idx.mode().iloc[0]
    train_prop = (tr.target_idx == majority).mean()
    pred = np.full(len(te), majority)
    y = te.target_idx.to_numpy()
    labels = sorted(tr.target_idx.unique().tolist())
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    label_index = {v: i for i, v in enumerate(labels)}
    for actual, guessed in zip(y, pred):
        cm[label_index[actual], label_index[majority]] += 1
    recalls = []
    for i in range(len(labels)):
        recalls.append(cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0)
    acc = (pred == y).mean()
    f1s = []
    for i, label in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    baseline_rows.append({
        "scope": task,
        "majority_class": int(majority),
        "training_proportion": train_prop,
        "test_accuracy": acc,
        "test_macro_f1": np.mean(f1s),
        "test_weighted_f1": "not_calculated_no_predictions",
        "test_support": len(te),
    })
    np.savetxt(RESULTS / "confusion_matrices" / f"majority_{task}.csv", cm, fmt="%d", delimiter=",")

overall = test
majority = train.target_idx.mode().iloc[0]
baseline_rows.append({
    "scope": "overall_mixture",
    "majority_class": int(majority),
    "training_proportion": float((train.target_idx == majority).mean()),
    "test_accuracy": float((overall.target_idx.to_numpy() == majority).mean()),
    "test_macro_f1": "task-aware_mixture_not_valid",
    "test_weighted_f1": "",
    "test_support": len(overall),
})
pd.DataFrame(baseline_rows).to_csv(RESULTS / "majority_baselines.csv", index=False)


# Task-wise summaries from trusted saved metrics
task_rows = []
for _, r in summary.iterrows():
    if r["metric"] in ("choice_accuracy", "choice_macro_f1", "noul_accuracy", "noul_macro_f1",
                       "score_accuracy", "score_macro_f1", "score_mae"):
        task = r["metric"].split("_")[0].upper()
        metric = r["metric"]
        task_rows.append({
            "method": r["method"],
            "label_fraction": r["label_fraction"],
            "task": task,
            "metric": metric,
            "n_valid_seeds": r["n_valid_seeds"],
            "mean": r["mean"],
            "sample_sd": r["sample_sd"],
            "independent_recalculation": "not_available_no_row_predictions",
        })
pd.DataFrame(task_rows).to_csv(RESULTS / "task_wise_summary.csv", index=False)
pd.DataFrame([{
    "method": "all",
    "label_fraction": "all",
    "task": "all",
    "metric": "per_class_metrics",
    "status": "NOT AVAILABLE",
    "reason": "No official downstream prediction files were found in the repository; saved aggregate metrics cannot support independent per-class precision/recall/F1.",
}]).to_csv(RESULTS / "per_class_metrics.csv", index=False)


# Environment inventory
env = {
    "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                               check=True, stdout=subprocess.PIPE).stdout.strip(),
    "python": platform.python_version(),
    "platform": platform.platform(),
    "torch": torch.__version__,
    "numpy": version("numpy"),
    "pandas": version("pandas"),
    "cuda_version": torch.version.cuda,
    "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          text=True, stdout=subprocess.PIPE).stdout.strip(),
}
try:
    import transformers
    env["transformers"] = transformers.__version__
except Exception:
    env["transformers"] = "not_available"
(INVENTORY / "environment_inventory.json").write_text(json.dumps(env, indent=2))


# Checkpoint inventory and checksums for major artifacts
ck_rows = []
checksum_lines = []
checkpoint_paths = []
for p in sorted((ROOT / "outputs/phase2/checkpoints").glob("*.pt")):
    checkpoint_paths.append(p)
for p in sorted((ROOT / "experiments/phase2_seed123_2026/checkpoints").glob("**/*.pt")):
    checkpoint_paths.append(p)
for p in sorted((ROOT / "outputs/phase1/checkpoints").glob("**/*.pt")):
    checkpoint_paths.append(p)
for p in sorted((ROOT / "outputs/mlm/checkpoints").glob("**/*.pt")):
    checkpoint_paths.append(p)

for p in checkpoint_paths:
    digest = sha256(p)
    checksum_lines.append(f"{digest}  {p.relative_to(ROOT)}")
    strict_load = "not_tested"
    state_keys = []
    try:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            state_keys = sorted([str(k) for k in obj.keys()])
            strict_load = "checkpoint_loaded; strict_model_load_not_applicable_without_instantiation"
    except Exception as exc:
        strict_load = f"load_failed: {type(exc).__name__}"
    ck_rows.append({
        "checkpoint_path": str(p.relative_to(ROOT)),
        "sha256": digest,
        "file_size_bytes": p.stat().st_size,
        "architecture": "downstream_or_pretraining_artifact",
        "top_level_keys": ";".join(state_keys[:20]),
        "training_seed": "",
        "label_fraction": "",
        "completion_status": "checkpoint_file_present",
        "strict_loading_status": strict_load,
    })
pd.DataFrame(ck_rows).to_csv(RESULTS / "checkpoint_inventory.csv", index=False)
(RESULTS / "checkpoint_checksums.sha256").write_text("\n".join(checksum_lines) + "\n")


# Computational cost
cost_rows = []
for _, r in df.iterrows():
    cost_rows.append({
        "method": r["method"],
        "phase": "downstream",
        "label_fraction": r["label_fraction"],
        "seed": int(r["seed"]),
        "epochs": 3,
        "duration_sec": r["train_duration_sec"] if not pd.isna(r["train_duration_sec"]) else "",
        "peak_gpu_memory_gb": r["peak_vram_gb"] if not pd.isna(r["peak_vram_gb"]) else "",
        "checkpoint_path": r["checkpoint_name"],
        "inference_cost": "not_measured",
    })
pd.DataFrame(cost_rows).to_csv(RESULTS / "computational_cost.csv", index=False)


print(json.dumps({
    "discovered_runs": len(run_rows),
    "verified_runs": sum(r["completion_status"] == "completed_verified" for r in run_rows),
    "missing_runs": sum(r["completion_status"] == "missing" for r in run_rows),
}, indent=2))
