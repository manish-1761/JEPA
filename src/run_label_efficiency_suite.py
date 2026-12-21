"""
Automated Orchestration Suite for Downstream Label-Efficiency Experiments.
Executes matched fine-tuning for Model A (Supervised), Model B (JEPA), and Model C (MLM)
across label fractions (10%, 25%, 50%, 100%) and evaluates each on the official test split.
"""

import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
import time
import json
import csv
import os
import tempfile
from datetime import datetime, timezone
import torch
import matplotlib.pyplot as plt
import numpy as np

import sys
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.train_downstream import train_downstream_model
from src.evaluate_downstream import evaluate_test_split
from src.checkpointing import make_output_dir


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _experiment_id(model_type: str, fraction: float, seed: int) -> str:
    return f"{model_type}_frac{int(fraction * 100)}_seed{seed}"


def run_experiment_suite(
    models: List[str] = ["supervised", "jepa", "mlm"],
    fractions: List[float] = [0.10, 0.25, 0.50, 1.00],
    seeds: List[int] = [42],
    epochs: int = 3,
    patience: int = 2,
    batch_size: int = 64,
    lr: float = 3e-5,
    max_train_rows: Optional[int] = None,
    output_root: Optional[Path] = None,
    jepa_encoder_dir: Optional[Path] = None,
    mlm_encoder_dir: Optional[Path] = None,
    permanent_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    print("=" * 70)
    print("STARTING COMPREHENSIVE LABEL-EFFICIENCY EXPERIMENT SUITE")
    print(f"Models: {models}")
    print(f"Fractions: {[f'{int(f*100)}%' for f in fractions]}")
    print(f"Seeds: {seeds}")
    print(f"Epochs per run: {epochs} (Early Stopping Patience: {patience})")
    print("=" * 70)

    test_parquet = project_root / "data" / "bev-decision" / "test.parquet"
    assert test_parquet.exists(), f"Missing official test split at {test_parquet}"

    if permanent_root is not None:
        output_dir = Path(permanent_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        test_metrics_dir = output_dir / "test_metrics"
        suite_metrics_dir = output_dir / "manifests"
        plots_dir = output_dir / "backups" / "plots"
    else:
        base_output_root = Path(output_root) if output_root is not None else (project_root / "outputs" / "phase2")
        output_dir = make_output_dir(base_output_root)
        test_metrics_dir = output_dir / "metrics"
        suite_metrics_dir = output_dir / "metrics"
        plots_dir = output_dir / "plots"
    test_metrics_dir.mkdir(parents=True, exist_ok=True)
    suite_metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifests" / "experiment_status.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if permanent_root is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        manifest_records = {item["experiment_id"]: item for item in manifest.get("experiments", [])}
    else:
        manifest = {
            "schema_version": 1,
            "suite_id": output_dir.name,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "experiments": [],
        }
        manifest_records = {}
    for seed in seeds:
        for fraction in fractions:
            for model_type in models:
                exp_id = _experiment_id(model_type, fraction, seed)
                config = {
                    "epochs": epochs, "patience": patience, "batch_size": batch_size, "learning_rate": lr,
                    "max_train_rows": max_train_rows, "weight_decay": 0.01,
                    "validation_split_seed": 42, "train_subset_seed": seed,
                }
                if exp_id in manifest_records:
                    record = manifest_records[exp_id]
                    stored_config = record.get("config", {})
                    if {key: stored_config.get(key) for key in config} != config:
                        raise ValueError(f"Existing manifest config differs for {exp_id}; refusing to overwrite or resume.")
                    continue
                record = {
                    "experiment_id": exp_id,
                    "model_type": model_type,
                    "label_fraction": fraction,
                    "seed": seed,
                    "training_status": "NOT_STARTED",
                    "last_completed_epoch": 0,
                    "best_epoch": None,
                    "best_validation_loss": None,
                    "checkpoint": str(output_dir / "checkpoints" / exp_id / "best_model.pt") if permanent_root else None,
                    "resume_checkpoint": str(output_dir / "resume_states" / exp_id / "latest_resume.pt") if permanent_root else None,
                    "training_metrics": str(output_dir / "training_metrics" / f"{exp_id}.json") if permanent_root else None,
                    "test_evaluation_status": "NOT_STARTED",
                    "test_metrics": str(
                        test_metrics_dir / (f"{exp_id}.json" if permanent_root else f"{exp_id}_test_metrics.json")
                    ),
                    "completion_timestamp": None,
                    "config": config,
                }
                manifest["experiments"].append(record)
                manifest_records[exp_id] = record
    expected_ids = {
        _experiment_id(model_type, fraction, seed)
        for seed in seeds for fraction in fractions for model_type in models
    }
    if set(manifest_records) != expected_ids:
        raise ValueError(
            f"Permanent manifest experiment set mismatch; missing={expected_ids-set(manifest_records)}, "
            f"extra={set(manifest_records)-expected_ids}"
        )
    _write_json_atomic(manifest_path, manifest)
    summary_json = suite_metrics_dir / "label_efficiency_summary.json"
    legacy_summary = output_dir / "manifests" / "source_suite_summary.json"
    if summary_json.is_file():
        all_results: List[Dict[str, Any]] = json.loads(summary_json.read_text())
    elif permanent_root is not None and legacy_summary.is_file():
        all_results = json.loads(legacy_summary.read_text())
    else:
        all_results = []

    suite_start = time.time()
    total_runs = len(models) * len(fractions) * len(seeds)
    run_idx = 0

    for seed in seeds:
        for frac in fractions:
            for model_type in models:
                run_idx += 1
                frac_pct = int(frac * 100)
                print("\n" + "#" * 60)
                print(f"RUN [{run_idx}/{total_runs}]: Model={model_type.upper()} | Fraction={frac_pct}% | Seed={seed}")
                print("#" * 60)

                # Reset peak memory stats
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                run_start = time.time()
                exp_id = _experiment_id(model_type, frac, seed)
                manifest_record = manifest_records[exp_id]
                train_metric_path = (
                    output_dir / "training_metrics" / f"{exp_id}.json"
                    if permanent_root else output_dir / "runs" / exp_id / "metrics" / f"{exp_id}_train_metrics.json"
                )
                test_json_path = test_metrics_dir / (
                    f"{exp_id}.json" if permanent_root else f"{exp_id}_test_metrics.json"
                )
                best_artifact_path = (
                    output_dir / "checkpoints" / exp_id / "best_model.pt"
                    if permanent_root else None
                )
                if (
                    manifest_record["test_evaluation_status"] == "EVALUATION_COMPLETED"
                    and test_json_path.is_file()
                    and (best_artifact_path is None or best_artifact_path.is_file())
                ):
                    print(f"Skipping completed experiment {exp_id}")
                    continue

                training_done = (
                    permanent_root is not None
                    and manifest_record["training_status"] in ("TRAINING_COMPLETED", "EVALUATION_COMPLETED")
                    and train_metric_path.is_file()
                    and best_artifact_path is not None
                    and best_artifact_path.is_file()
                )
                if training_done:
                    train_res = json.loads(train_metric_path.read_text())
                else:
                    try:
                        manifest_record["training_status"] = "RUNNING"
                        manifest_record["test_evaluation_status"] = "NOT_STARTED"
                        manifest_record["updated_at"] = datetime.now(timezone.utc).isoformat()
                        _write_json_atomic(manifest_path, manifest)
                        train_res = train_downstream_model(
                            model_type=model_type,
                            label_fraction=frac,
                            seed=seed,
                            project_root=project_root,
                            epochs=epochs,
                            patience=patience,
                            batch_size=batch_size,
                            lr=lr,
                            max_train_rows=max_train_rows,
                            output_root=output_dir,
                            jepa_encoder_dir=jepa_encoder_dir,
                            mlm_encoder_dir=mlm_encoder_dir,
                            permanent_root=output_dir if permanent_root else None,
                            resume=bool(permanent_root and (output_dir / "resume_states" / exp_id / "latest_resume.pt").is_file()),
                        )
                    except Exception as exc:
                        manifest_record["training_status"] = "FAILED"
                        manifest_record["last_error"] = f"{type(exc).__name__}: {exc}"
                        manifest_record["updated_at"] = datetime.now(timezone.utc).isoformat()
                        _write_json_atomic(manifest_path, manifest)
                        raise

                manifest_record["training_status"] = "TRAINING_COMPLETED"
                manifest_record["last_completed_epoch"] = train_res["epochs_trained"]
                manifest_record["best_epoch"] = train_res["best_epoch"]
                manifest_record["best_validation_loss"] = train_res["best_val_loss"]
                manifest_record["checkpoint"] = train_res["checkpoint_path"]
                manifest_record["resume_checkpoint"] = train_res.get("resume_checkpoint_path")
                manifest_record["training_metrics"] = str(train_metric_path) if permanent_root else train_res.get("output_dir")
                manifest_record["updated_at"] = datetime.now(timezone.utc).isoformat()
                _write_json_atomic(manifest_path, manifest)

                if permanent_root and not train_metric_path.is_file():
                    _write_json_atomic(train_metric_path, train_res)

                peak_vram_gb = 0.0
                if torch.cuda.is_available():
                    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

                best_ckpt = Path(train_res["checkpoint_path"])
                assert best_ckpt.exists(), f"Checkpoint not found at {best_ckpt}"

                # 2. Evaluate on untouched official test split
                manifest_record["test_evaluation_status"] = "RUNNING"
                manifest_record["updated_at"] = datetime.now(timezone.utc).isoformat()
                _write_json_atomic(manifest_path, manifest)
                test_res = evaluate_test_split(
                    checkpoint_path=best_ckpt,
                    test_parquet=test_parquet,
                    batch_size=batch_size,
                )

                # Save individual test json
                _write_json_atomic(test_json_path, test_res)
                manifest_record["test_evaluation_status"] = "EVALUATION_COMPLETED"
                manifest_record["training_status"] = "EVALUATION_COMPLETED"
                manifest_record["test_metrics"] = str(test_json_path)
                manifest_record["completion_timestamp"] = datetime.now(timezone.utc).isoformat()
                _write_json_atomic(manifest_path, manifest)

                combined_record = {
                    "model_type": model_type,
                    "encoder_source": train_res.get("encoder_source", "unknown"),
                    "label_fraction": frac,
                    "label_fraction_pct": frac_pct,
                    "seed": seed,
                    "train_duration_sec": train_res["duration_sec"],
                    "peak_vram_gb": round(peak_vram_gb, 2),
                    "best_epoch": train_res["best_epoch"],
                    "best_val_loss": round(train_res["best_val_loss"], 4),
                    "best_val_acc": round(train_res["best_val_acc"], 4),
                    "test_overall_acc": round(test_res["overall_accuracy"], 4),
                    "test_overall_macro_f1": round(test_res["overall_macro_f1"], 4),
                    "test_choice_acc": round(test_res["task_accuracies"].get("choice", 0.0), 4),
                    "test_choice_macro_f1": round(test_res["task_macro_f1s"].get("choice", 0.0), 4),
                    "test_noul_acc": round(test_res["task_accuracies"].get("noul", 0.0), 4),
                    "test_noul_macro_f1": round(test_res["task_macro_f1s"].get("noul", 0.0), 4),
                    "test_score_acc": round(test_res["task_accuracies"].get("score", 0.0), 4),
                    "test_score_macro_f1": round(test_res["task_macro_f1s"].get("score", 0.0), 4),
                    "test_score_mae": round(test_res["score_mae"], 4),
                    "eval_duration_sec": round(test_res["eval_duration_sec"], 2),
                    "checkpoint_name": best_ckpt.name,
                    "checkpoint_path": str(best_ckpt),
                    "output_dir": train_res["output_dir"],
                }
                all_results = [
                    record for record in all_results
                    if _experiment_id(
                        record["model_type"], float(record["label_fraction"]), int(record["seed"])
                    ) != exp_id
                ]
                all_results.append(combined_record)

                # Incremental summary save
                summary_json = suite_metrics_dir / "label_efficiency_summary.json"
                _write_json_atomic(summary_json, all_results)

    total_suite_time = time.time() - suite_start
    print("\n" + "=" * 70)
    print(f"EXPERIMENT SUITE FINISHED IN {total_suite_time/60:.1f} MINUTES")
    print("=" * 70)

    # Write CSV summary
    summary_csv = suite_metrics_dir / "label_efficiency_summary.csv"
    if all_results:
        keys = list(all_results[0].keys())
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Saved CSV summary to {summary_csv}")

    # Generate Plots
    generate_summary_plots(all_results, plots_dir)

    return all_results


def generate_summary_plots(results: List[Dict[str, Any]], plots_dir: Path):
    """Generates comparison curves for test accuracy and macro-F1 across label fractions."""
    if not results:
        return

    fractions = sorted(list(set(r["label_fraction_pct"] for r in results)))
    models = sorted(list(set(r["model_type"] for r in results)))

    colors = {"supervised": "#3b82f6", "jepa": "#10b981", "mlm": "#f59e0b"}
    labels = {
        "supervised": "Model A: Supervised Baseline",
        "jepa": "Model B: JEPA-Pretrained",
        "mlm": "Model C: MLM-Pretrained",
    }

    # Plot 1: Test Accuracy vs Label Fraction
    plt.figure(figsize=(9, 5.5), dpi=300)
    for m in ["supervised", "jepa", "mlm"]:
        m_runs = [r for r in results if r["model_type"] == m]
        if not m_runs:
            continue
        xs = []
        ys = []
        for frac in fractions:
            vals = [r["test_overall_acc"] * 100 for r in m_runs if r["label_fraction_pct"] == frac]
            if vals:
                xs.append(frac)
                ys.append(float(np.mean(vals)))
        plt.plot(xs, ys, marker="o", linewidth=2.5, markersize=8, label=labels.get(m, m), color=colors.get(m, "gray"))

    plt.title("Label-Efficiency Comparison on Official Held-Out Test Split", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Label Fraction (%)", fontsize=11, fontweight="medium")
    plt.ylabel("Overall Test Accuracy (%)", fontsize=11, fontweight="medium")
    plt.xticks(fractions, [f"{f}%" for f in fractions])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(plots_dir / "label_efficiency_accuracy.png")
    plt.close()

    # Plot 2: Test Macro-F1 vs Label Fraction
    plt.figure(figsize=(9, 5.5), dpi=300)
    for m in ["supervised", "jepa", "mlm"]:
        m_runs = [r for r in results if r["model_type"] == m]
        if not m_runs:
            continue
        xs = []
        ys = []
        for frac in fractions:
            vals = [r["test_overall_macro_f1"] * 100 for r in m_runs if r["label_fraction_pct"] == frac]
            if vals:
                xs.append(frac)
                ys.append(float(np.mean(vals)))
        plt.plot(xs, ys, marker="s", linewidth=2.5, markersize=8, label=labels.get(m, m), color=colors.get(m, "gray"))

    plt.title("Label-Efficiency Macro-F1 on Official Held-Out Test Split", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Label Fraction (%)", fontsize=11, fontweight="medium")
    plt.ylabel("Overall Test Macro-F1 (%)", fontsize=11, fontweight="medium")
    plt.xticks(fractions, [f"{f}%" for f in fractions])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(plots_dir / "label_efficiency_macro_f1.png")
    plt.close()

    # Plot 3: Task Breakdown at 10% and 100%
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300, sharey=True)
    for idx, target_frac in enumerate([10, 100]):
        ax = axes[idx]
        sub = [r for r in results if r["label_fraction_pct"] == target_frac]
        if not sub:
            continue
        tasks = ["choice", "noul", "score"]
        x = np.arange(len(tasks))
        width = 0.25

        for i, m in enumerate(["supervised", "jepa", "mlm"]):
            m_data = [r for r in sub if r["model_type"] == m]
            if not m_data:
                continue
            rec = m_data[0]
            accs = [rec["test_choice_acc"] * 100, rec["test_noul_acc"] * 100, rec["test_score_acc"] * 100]
            ax.bar(x + (i - 1) * width, accs, width, label=labels.get(m, m), color=colors.get(m, "gray"), alpha=0.85)

        ax.set_title(f"Per-Task Test Accuracy @ {target_frac}% Labels", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["CHOICE", "NOUL", "SCORE"], fontweight="medium")
        ax.set_ylabel("Accuracy (%)" if idx == 0 else "")
        ax.grid(True, linestyle="--", alpha=0.5, axis="y")
        if idx == 0:
            ax.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(plots_dir / "task_performance_breakdown.png")
    plt.close()
    print(f"Generated comparison plots in {plots_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.10, 0.25, 0.50, 1.00])
    parser.add_argument("--models", nargs="+", type=str, default=["supervised", "jepa", "mlm"])
    parser.add_argument("--output-root", type=str, default=None, help="Optional output root for the suite; a unique timestamped dir is created when the default outputs/phase2 directory already contains prior artifacts.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--jepa-encoder-dir", type=Path, default=None)
    parser.add_argument("--mlm-encoder-dir", type=Path, default=None)
    parser.add_argument("--permanent-root", type=Path, default=None,
                        help="Store best and resumable checkpoints, metrics, and manifest in a permanent experiment directory.")
    args = parser.parse_args()

    run_experiment_suite(
        models=args.models,
        fractions=args.fractions,
        seeds=args.seeds,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        max_train_rows=args.max_rows,
        output_root=Path(args.output_root) if args.output_root else None,
        jepa_encoder_dir=args.jepa_encoder_dir,
        mlm_encoder_dir=args.mlm_encoder_dir,
        permanent_root=args.permanent_root,
    )
