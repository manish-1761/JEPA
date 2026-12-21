#!/usr/bin/env python3
"""Non-destructively copy completed Phase 2 outputs to permanent storage."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = Path("/tmp/atdl_phase2_remaining/robustness/seed123_2026")
DEFAULT_LOG = Path("/tmp/atdl_phase2_remaining/logs/seed123_2026_suite.log")
DEFAULT_DEST = PROJECT / "experiments" / "phase2_seed123_2026"
MODELS = ("supervised", "jepa", "mlm")
FRACTIONS = (10, 25, 50, 100)
SEEDS = (123, 2026)
DIRS = ("checkpoints", "resume_states", "training_metrics", "test_metrics", "logs", "manifests", "backups")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_verified(src: Path, dest: Path) -> dict:
    src_hash = sha256(src)
    src_size = src.stat().st_size
    if dest.exists():
        if dest.is_file() and dest.stat().st_size == src_size and sha256(dest) == src_hash:
            return {"path": str(dest), "size_bytes": src_size, "sha256": src_hash, "result": "already_identical"}
        raise FileExistsError(f"Refusing to overwrite existing non-identical permanent artifact: {dest}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".copying", dir=dest.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        shutil.copyfile(src, temp)
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        if temp.stat().st_size != src_size or sha256(temp) != src_hash:
            raise IOError(f"Copy verification failed for {src}")
        os.replace(temp, dest)
        return {"path": str(dest), "size_bytes": src_size, "sha256": src_hash, "result": "copied_verified"}
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    for directory in DIRS:
        (args.destination / directory).mkdir(parents=True, exist_ok=True)

    summary_path = args.source / "metrics" / "label_efficiency_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Suite summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text())
    expected = {(m, f, s) for m in MODELS for f in FRACTIONS for s in SEEDS}
    actual = {(r["model_type"], int(r["label_fraction_pct"]), int(r["seed"])) for r in summary}
    if not args.allow_incomplete and actual != expected:
        raise ValueError(f"Refusing backup: summary matrix incomplete; missing={expected-actual}, extra={actual-expected}")

    file_records = []
    status_records = []
    for row in summary:
        model = row["model_type"]
        fraction = int(row["label_fraction_pct"])
        seed = int(row["seed"])
        experiment_id = f"{model}_frac{fraction}_seed{seed}"
        run_dir = args.source / "runs" / experiment_id
        checkpoint = run_dir / "checkpoints" / f"{experiment_id}_best.pt"
        train_metrics = run_dir / "metrics" / f"{experiment_id}_train_metrics.json"
        test_metrics = args.source / "metrics" / f"{experiment_id}_test_metrics.json"
        missing = [str(p) for p in (checkpoint, train_metrics, test_metrics) if not p.is_file()]
        if missing:
            if args.allow_incomplete:
                status_records.append({
                    "experiment_id": experiment_id, "model_type": model, "label_fraction": fraction / 100,
                    "seed": seed, "training_status": "INTERRUPTED", "last_completed_epoch": None,
                    "best_epoch": None, "best_validation_loss": None, "checkpoint": None,
                    "training_metrics": None, "test_evaluation_status": "NOT_STARTED",
                    "test_metrics": None, "completion_timestamp": None, "missing_files": missing,
                })
                continue
            raise FileNotFoundError(f"Refusing backup of incomplete experiment {experiment_id}: {missing}")

        dest_map = (
            (checkpoint, args.destination / "checkpoints" / experiment_id / "best_model.pt"),
            (train_metrics, args.destination / "training_metrics" / f"{experiment_id}.json"),
            (test_metrics, args.destination / "test_metrics" / f"{experiment_id}.json"),
        )
        copied = [copy_verified(src, dest) for src, dest in dest_map]
        file_records.extend(copied)
        train_record = json.loads(train_metrics.read_text())
        status_records.append({
            "experiment_id": experiment_id,
            "model_type": model,
            "label_fraction": fraction / 100,
            "seed": seed,
            "training_status": "EVALUATION_COMPLETED",
            "last_completed_epoch": train_record.get("epochs_trained"),
            "best_epoch": train_record.get("best_epoch"),
            "best_validation_loss": train_record.get("best_val_loss"),
            "checkpoint": str(args.destination / "checkpoints" / experiment_id / "best_model.pt"),
            "checkpoint_kind": "best_model_inference_only_not_resumable",
            "resume_checkpoint": None,
            "training_metrics": str(args.destination / "training_metrics" / f"{experiment_id}.json"),
            "test_evaluation_status": "EVALUATION_COMPLETED",
            "test_metrics": str(args.destination / "test_metrics" / f"{experiment_id}.json"),
            "completion_timestamp": datetime.now(timezone.utc).isoformat(),
            "config": {
                "epochs": 3,
                "patience": 2,
                "batch_size": 64,
                "learning_rate": 3e-5,
                "weight_decay": 0.01,
                "validation_split_seed": 42,
                "train_subset_seed": seed,
                "encoder_source": row["encoder_source"],
            },
            "source_run_dir": str(run_dir),
        })

    for src, dest in (
        (args.log, args.destination / "logs" / "seed123_2026_suite.log"),
        (summary_path, args.destination / "manifests" / "source_suite_summary.json"),
        (args.source / "metrics" / "label_efficiency_summary.csv",
         args.destination / "manifests" / "source_suite_summary.csv"),
    ):
        if src.is_file():
            file_records.append(copy_verified(src, dest))

    for plot in (args.source / "plots").glob("*"):
        if plot.is_file():
            file_records.append(copy_verified(plot, args.destination / "backups" / "plots" / plot.name))

    manifest_path = args.destination / "manifests" / "experiment_status.json"
    manifest = {
        "schema_version": 1,
        "suite_id": "phase2_seed123_2026",
        "source": str(args.source),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "experiments": status_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    backup_manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source),
        "destination": str(args.destination),
        "files": file_records,
    }
    (args.destination / "backups" / "backup_manifest.json").write_text(json.dumps(backup_manifest, indent=2) + "\n")
    print(json.dumps({
        "experiments_in_manifest": len(status_records),
        "evaluation_completed": sum(x["test_evaluation_status"] == "EVALUATION_COMPLETED" for x in status_records),
        "files_verified": len(file_records),
        "destination": str(args.destination),
    }, indent=2))


if __name__ == "__main__":
    main()
