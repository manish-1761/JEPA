#!/usr/bin/env python3
"""Resume or evaluate incomplete Phase 2 runs from the permanent manifest."""

import argparse
import json
import os
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
DEFAULT_ROOT = PROJECT / "experiments" / "phase2_seed123_2026"


def encoder_paths(root: Path) -> tuple[Path, Path]:
    base = root / "backups" / "pretrained_encoders"
    return base / "jepa", base / "mlm"


def atomic_json(path: Path, payload) -> None:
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


def log_message(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root
    manifest_path = root / "manifests" / "experiment_status.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Experiment manifest not found: {manifest_path}. Run scripts/backup_phase2.py first.")
    manifest = json.loads(manifest_path.read_text())
    experiments = manifest.get("experiments", [])

    from src.evaluate_downstream import evaluate_test_split
    from src.train_downstream import train_downstream_model

    log_path = root / "logs" / "recovery.log"
    jepa_encoder, mlm_encoder = encoder_paths(root)
    for experiment in experiments:
        exp_id = experiment["experiment_id"]
        status = experiment.get("training_status", "NOT_STARTED")
        test_path = root / "test_metrics" / f"{exp_id}.json"
        best_path = root / "checkpoints" / exp_id / "best_model.pt"
        resume_path = root / "resume_states" / exp_id / "latest_resume.pt"

        if (
            experiment.get("test_evaluation_status") == "EVALUATION_COMPLETED"
            and test_path.is_file()
            and best_path.is_file()
        ):
            log_message(log_path, f"SKIP {exp_id}: training and evaluation already complete")
            continue

        try:
            if not best_path.is_file() or status not in ("TRAINING_COMPLETED", "EVALUATION_COMPLETED"):
                resume = resume_path.is_file()
                config = experiment.get("config", {})
                log_message(log_path, f"START {exp_id}: resume={resume}")
                experiment["training_status"] = "RUNNING"
                experiment["test_evaluation_status"] = "NOT_STARTED"
                experiment["updated_at"] = datetime.now(timezone.utc).isoformat()
                atomic_json(manifest_path, manifest)
                seed = int(experiment["seed"])
                model_type = experiment["model_type"]
                if model_type == "jepa" and not jepa_encoder.is_dir():
                    raise FileNotFoundError(
                        f"Durable JEPA encoder backup is missing: {jepa_encoder}. "
                        "Run scripts/backup_phase2_encoders.py before recovering this experiment."
                    )
                if model_type == "mlm" and not mlm_encoder.is_dir():
                    raise FileNotFoundError(
                        f"Durable MLM encoder backup is missing: {mlm_encoder}. "
                        "Run scripts/backup_phase2_encoders.py before recovering this experiment."
                    )
                result = train_downstream_model(
                    model_type=model_type,
                    label_fraction=float(experiment["label_fraction"]),
                    seed=seed,
                    project_root=PROJECT,
                    epochs=int(config.get("epochs", 3)),
                    patience=int(config.get("patience", 2)),
                    lr=float(config.get("learning_rate", 3e-5)),
                    batch_size=int(config.get("batch_size", 64)),
                    max_train_rows=config.get("max_train_rows"),
                    jepa_encoder_dir=jepa_encoder,
                    mlm_encoder_dir=mlm_encoder,
                    permanent_root=root,
                    resume=resume,
                )
                best_path = Path(result["checkpoint_path"])
                experiment["training_status"] = "TRAINING_COMPLETED"
                experiment["last_completed_epoch"] = result["epochs_trained"]
                experiment["best_epoch"] = result["best_epoch"]
                experiment["best_validation_loss"] = result["best_val_loss"]
                experiment["checkpoint"] = str(best_path)
                experiment["training_metrics"] = str(root / "training_metrics" / f"{exp_id}.json")
                experiment["updated_at"] = datetime.now(timezone.utc).isoformat()
                atomic_json(manifest_path, manifest)

            if not test_path.is_file():
                if not best_path.is_file():
                    raise FileNotFoundError(f"Training checkpoint unavailable for evaluation: {best_path}")
                test_path.parent.mkdir(parents=True, exist_ok=True)
                log_message(log_path, f"EVALUATE {exp_id}: checkpoint={best_path}")
                test_metrics = evaluate_test_split(
                    checkpoint_path=best_path,
                    test_parquet=PROJECT / "data" / "bev-decision" / "test.parquet",
                    batch_size=int(experiment.get("config", {}).get("batch_size", 64)),
                )
                if test_path.exists():
                    raise FileExistsError(f"Refusing to overwrite existing test metrics: {test_path}")
                atomic_json(test_path, test_metrics)
            experiment["test_evaluation_status"] = "EVALUATION_COMPLETED"
            experiment["test_metrics"] = str(test_path)
            experiment["training_status"] = "EVALUATION_COMPLETED"
            experiment["completion_timestamp"] = datetime.now(timezone.utc).isoformat()
            atomic_json(manifest_path, manifest)
            log_message(log_path, f"COMPLETE {exp_id}")
        except Exception as exc:
            experiment["training_status"] = "FAILED"
            experiment["last_error"] = f"{type(exc).__name__}: {exc}"
            experiment["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(manifest_path, manifest)
            log_message(log_path, f"FAILED {exp_id}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            raise

    print(f"Recovery pass complete. Manifest: {manifest_path}; log: {log_path}")


if __name__ == "__main__":
    main()
