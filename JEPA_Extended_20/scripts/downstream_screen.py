"""Screen pretraining checkpoints on the fixed downstream validation split only."""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpointing import save_reusable_encoder
from src.downstream_dataset import parse_downstream_dataset
from src.downstream_model import DecisionPredictionModel
from src.jepa_model import TextJEPA
from src.train_downstream import DecisionCollator, DecisionDataset, train_downstream_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
        Path(temp_name).replace(path)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise


def validation_examples(seed: int, fraction: float):
    examples = parse_downstream_dataset(PROJECT_ROOT / "data" / "bev-decision" / "train.parquet")
    hashes = sorted({example.state_hash for example in examples})
    random.Random(seed).shuffle(hashes)
    validation_hashes = set(hashes[: int(len(hashes) * fraction)])
    selected = [example for example in examples if example.state_hash in validation_hashes]
    return selected, hashlib.sha256("\n".join(sorted(validation_hashes)).encode()).hexdigest()


def extract_context_encoder(
    checkpoint_path: Path,
    output_dir: Path,
    config: dict[str, Any],
) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite encoder export: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint["model_state_dict"]
    model = TextJEPA(
        backbone_name_or_path=config["model"]["backbone_name"],
        latent_dim=config["model"]["latent_dim"],
        predictor_hidden_dim=config["model"]["predictor_hidden_dim"],
        predictor_num_layers=config["model"]["predictor_num_layers"],
        pooling_type=config["model"]["pooling_type"],
        normalize_latents=config["model"]["normalize_latents"],
        ema_momentum=config["model"]["ema_momentum"],
        dropout_prob=config["model"]["dropout"],
    )
    model.load_state_dict(state, strict=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temp_dir:
        staged_dir = Path(temp_dir) / "encoder"
        save_reusable_encoder(staged_dir, model, config=config)
        os.replace(staged_dir, output_dir)
    del checkpoint, state, model
    return output_dir


def compute_validation_metrics(
    checkpoint_path: Path,
    examples: list,
    config: dict[str, Any],
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["backbone_name"], local_files_only=True)
    collator = DecisionCollator(tokenizer, config["downstream_screen"]["max_sequence_length"])
    loader = DataLoader(
        DecisionDataset(examples),
        batch_size=config["downstream_screen"]["batch_size"] * 2,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=collator,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    model = DecisionPredictionModel(model_type="supervised").to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    all_targets: dict[str, list[int]] = {"choice": [], "noul": [], "score": []}
    all_predictions: dict[str, list[int]] = {"choice": [], "noul": [], "score": []}
    total_loss = 0.0
    total_count = 0
    score_errors: list[float] = []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(input_ids, attention_mask, batch["task_types"], targets=targets)
            size = len(batch["task_types"])
            total_loss += float(output["loss"].item()) * size
            total_count += size
            target_values = targets.cpu().tolist()
            for task, prediction, target in zip(batch["task_types"], output["predictions"], target_values):
                all_targets[task].append(target)
                all_predictions[task].append(prediction)
                if task == "score":
                    score_errors.append(abs(prediction - target))

    task_accuracy = {}
    task_macro_f1 = {}
    for task in ("choice", "noul", "score"):
        targets = all_targets[task]
        predictions = all_predictions[task]
        task_accuracy[task] = (
            float(np.mean(np.asarray(targets) == np.asarray(predictions))) if targets else None
        )
        task_macro_f1[task] = (
            float(f1_score(targets, predictions, average="macro", zero_division=0))
            if targets else None
        )
    valid_f1 = [value for value in task_macro_f1.values() if value is not None]
    correct = sum(
        int(np.sum(np.asarray(all_targets[task]) == np.asarray(all_predictions[task])))
        for task in ("choice", "noul", "score")
    )
    result = {
        "validation_loss": total_loss / max(total_count, 1),
        "overall_accuracy": correct / max(total_count, 1),
        "overall_macro_f1": float(np.mean(valid_f1)) if valid_f1 else None,
        "task_accuracy": task_accuracy,
        "task_macro_f1": task_macro_f1,
        "score_mae": float(np.mean(score_errors)) if score_errors else None,
        "validation_examples": total_count,
        "official_test_read_or_evaluated": False,
    }
    del checkpoint, model
    return result


def run_one(
    model_name: str,
    fraction: float,
    encoder_dir: Path,
    output_root: Path,
    pretraining_epoch: int | None,
    validation: list,
    validation_split_sha256: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    screen_cfg = config["downstream_screen"]
    summary = train_downstream_model(
        model_type="jepa",
        label_fraction=fraction,
        seed=screen_cfg["seed"],
        project_root=PROJECT_ROOT,
        epochs=screen_cfg["epochs"],
        patience=screen_cfg["early_stopping_patience"],
        lr=screen_cfg["learning_rate"],
        batch_size=screen_cfg["batch_size"],
        output_root=output_root,
        jepa_encoder_dir=encoder_dir,
        permanent_root=None,
        resume=False,
    )
    best_path = Path(summary["checkpoint_path"])
    val_metrics = compute_validation_metrics(best_path, validation, config)
    resume_path = Path(summary["resume_checkpoint_path"])
    if not resume_path.resolve().is_relative_to(EXPERIMENT_DIR.resolve()):
        raise ValueError(f"Refusing to remove resume state outside experiment directory: {resume_path}")
    resume_path.unlink(missing_ok=True)
    return {
        "model": model_name,
        "label_fraction": fraction,
        "seed": screen_cfg["seed"],
        "pretraining_encoder": str(encoder_dir),
        "pretraining_encoder_sha256": sha256_file(encoder_dir / "context_encoder.pt"),
        "pretraining_epoch": pretraining_epoch,
        "downstream_epochs_trained": summary["epochs_trained"],
        "downstream_best_epoch": summary["best_epoch"],
        "downstream_best_validation_loss": summary["best_val_loss"],
        "downstream_best_validation_accuracy": summary["best_val_acc"],
        "downstream_training_duration_sec": summary["duration_sec"],
        "best_checkpoint": str(best_path),
        "validation_split_sha256": validation_split_sha256,
        **val_metrics,
    }


def historical_baseline_provenance(config: dict[str, Any]) -> dict[str, Any]:
    encoder_dir = PROJECT_ROOT / config["downstream_screen"]["original_encoder_dir"]
    encoder_config = json.loads((encoder_dir / "encoder_config.json").read_text(encoding="utf-8"))
    backup_manifest_path = PROJECT_ROOT / "experiments" / "phase2_seed123_2026" / "backups" / "pretrained_encoders_manifest.json"
    backup_manifest = json.loads(backup_manifest_path.read_text(encoding="utf-8"))
    jepa_record = backup_manifest["encoders"]["jepa"]
    return {
        "encoder_directory": str(encoder_dir),
        "source_directory": jepa_record["source"],
        "context_encoder_sha256": jepa_record["files"]["context_encoder.pt"]["sha256"],
        "encoder_config_epochs": encoder_config.get("full_config", {}).get("training", {}).get("num_epochs"),
        "project_manifest_recorded_epochs": 3,
        "epoch_provenance_resolved": False,
        "data_protocol": "historical pretraining corpus included downstream-validation state text",
    }


def persist_results(rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    metrics_dir = EXPERIMENT_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    seed = config["downstream_screen"]["seed"]
    payload = {
        "protocol": f"fine-tuning seed {seed}; fixed seed-42 downstream validation only; official test data not read",
        "screening_config": {
            "seed": seed,
            "epochs": 3,
            "patience": 2,
            "learning_rate": 3e-5,
            "batch_size": 64,
            "fractions": [0.10, 0.25, 0.50, 1.00],
            "validation_split_seed": 42,
        },
        "historical_baseline_provenance": historical_baseline_provenance(config),
        "completed_runs": rows,
    }
    output_path = metrics_dir / f"downstream_validation_screen_seed_{seed}.json"
    atomic_json(output_path, payload)
    if rows:
        columns = list(rows[0])
        temp_path = metrics_dir / f".downstream_validation_screen_seed_{seed}.csv.tmp"
        with temp_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(metrics_dir / f"downstream_validation_screen_seed_{seed}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT_DIR / "configs" / "training_config.yaml")
    parser.add_argument("--skip-original-baseline", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="Override the downstream fine-tuning seed.")
    parser.add_argument(
        "--checkpoint-epochs", type=int, nargs="+", default=None,
        help="Override the configured downstream checkpoint epochs.",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    screen_cfg = config["downstream_screen"]
    if args.seed is not None:
        screen_cfg["seed"] = args.seed
    selected_epochs = args.checkpoint_epochs or screen_cfg["downstream_checkpoints"]
    validation, split_hash = validation_examples(
        screen_cfg["validation_split_seed"],
        config["data"]["downstream_validation_fraction"],
    )
    rows = []
    metrics_path = EXPERIMENT_DIR / "metrics" / f"downstream_validation_screen_seed_{screen_cfg['seed']}.json"
    if metrics_path.exists():
        rows = json.loads(metrics_path.read_text(encoding="utf-8"))["completed_runs"]
    seed_output_root = EXPERIMENT_DIR / "downstream_screen" / f"seed_{screen_cfg['seed']}"

    tasks: list[tuple[str, float, Path, Path, int | None]] = []
    if screen_cfg["run_original_three_epoch_baseline"] and not args.skip_original_baseline:
        baseline = PROJECT_ROOT / screen_cfg["original_encoder_dir"]
        if not (baseline / "context_encoder.pt").is_file():
            raise FileNotFoundError(f"Historical JEPA encoder is unavailable: {baseline}")
        digest = hashlib.sha256()
        with (baseline / "context_encoder.pt").open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        baseline_hash = digest.hexdigest()
        for fraction in screen_cfg["fractions"]:
            tasks.append((
                "historical_original_jepa_encoder", fraction, baseline,
                seed_output_root / "historical_original", None,
            ))
        print(
            "Baseline provenance caveat: supplied historical encoder artifact is used read-only; "
            "its metadata config says 5 epochs while the project manifest records 3 completed epochs. "
            f"Encoder SHA-256={baseline_hash}; exact epoch provenance is not independently resolved."
        )

    unknown_epochs = sorted(set(selected_epochs) - set(screen_cfg["comparison_checkpoints"]))
    if unknown_epochs:
        raise ValueError(f"Unconfigured downstream checkpoint epochs requested: {unknown_epochs}")
    for epoch in selected_epochs:
        checkpoint = EXPERIMENT_DIR / "checkpoints" / f"jepa_epoch_{epoch:02d}.pt"
        if not checkpoint.is_file():
            print(f"Skipping unavailable pretraining checkpoint epoch {epoch}.")
            continue
        encoder_dir = EXPERIMENT_DIR / "downstream_screen" / "encoders" / f"jepa_epoch_{epoch:02d}"
        if not encoder_dir.exists():
            extract_context_encoder(checkpoint, encoder_dir, config)
        for fraction in screen_cfg["fractions"]:
            tasks.append((
                f"extended_jepa_epoch_{epoch}", fraction, encoder_dir,
                seed_output_root / f"epoch_{epoch:02d}", epoch,
            ))

    completed_keys = {
        (row["model"], float(row["label_fraction"]), row.get("pretraining_epoch"))
        for row in rows
    }
    for model_name, fraction, encoder_dir, output_root, epoch in tasks:
        key = (model_name, float(fraction), epoch)
        if key in completed_keys:
            continue
        row = run_one(
            model_name, fraction, encoder_dir, output_root, epoch,
            validation, split_hash, config,
        )
        rows.append(row)
        persist_results(rows, config)
        print(json.dumps(row, indent=2), flush=True)

    print(f"Completed downstream validation screening runs: {len(rows)}")


if __name__ == "__main__":
    main()
