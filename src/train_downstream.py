"""
Label-Efficiency Fine-Tuning Pipeline for Downstream Decision-Making.
Compares Model A (Supervised), Model B (JEPA), and Model C (MLM)
across label fractions (10%, 25%, 50%, 100%) and seeds.
"""

import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
import time
import json
import random
import os
import tempfile
from datetime import datetime, timezone
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

import sys
project_root_dir = Path(__file__).resolve().parent.parent
if str(project_root_dir) not in sys.path:
    sys.path.insert(0, str(project_root_dir))

from src.downstream_dataset import (
    DownstreamExample,
    parse_downstream_dataset,
    create_label_efficiency_subsets,
)
from src.downstream_model import DecisionPredictionModel
from src.checkpointing import make_output_dir


def seed_training(seed: int) -> torch.Generator:
    """Seed Python, NumPy, Torch, CUDA, and the training loader's shuffle order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def atomic_torch_save(state: Dict[str, Any], path: Path) -> None:
    """Write a checkpoint beside its destination and atomically replace it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_json_save(state: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(state, stream, indent=2)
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


def update_experiment_manifest(permanent_root: Path, experiment_id: str, updates: Dict[str, Any]) -> None:
    manifest_path = Path(permanent_root) / "manifests" / "experiment_status.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Permanent experiment manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    record = next(
        (item for item in manifest.get("experiments", []) if item.get("experiment_id") == experiment_id),
        None,
    )
    if record is None:
        raise ValueError(f"Experiment {experiment_id} is missing from {manifest_path}")
    record.update(updates)
    record["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json_save(manifest, manifest_path)


def capture_rng_state(train_generator: torch.Generator) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "train_generator": train_generator.get_state(),
    }


def restore_rng_state(state: Dict[str, Any], train_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    train_generator.set_state(state["train_generator"])


def restore_training_state(
    state: Dict[str, Any],
    expected_config: Dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    train_generator: torch.Generator,
) -> Dict[str, Any]:
    """Strictly restore a completed-epoch checkpoint and its random state."""
    if state.get("run_config") != expected_config:
        raise ValueError("Resume configuration mismatch; refusing to restore training state.")
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "rng_state"):
        if key not in state:
            raise ValueError(f"Resume checkpoint is missing required field: {key}")
    model.load_state_dict(state["model_state_dict"], strict=True)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    restore_rng_state(state["rng_state"], train_generator)
    return {
        "current_epoch": int(state["current_epoch"]),
        "global_step": int(state["global_step"]),
        "best_val_loss": float(state["best_val_loss"]),
        "best_val_acc": float(state["best_val_acc"]),
        "best_epoch": int(state["best_epoch"]),
        "early_stopping_counter": int(state["early_stopping_counter"]),
        "epoch_history": state["epoch_history"],
    }


class DecisionDataset(Dataset):
    def __init__(self, examples: List[DownstreamExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> DownstreamExample:
        return self.examples[idx]


class DecisionCollator:
    def __init__(self, tokenizer: AutoTokenizer, max_seq_length: int = 256):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, batch: List[DownstreamExample]) -> Dict[str, Any]:
        texts = [ex.input_text for ex in batch]
        task_types = [ex.task_type for ex in batch]
        targets = torch.tensor([ex.target_idx for ex in batch], dtype=torch.long)

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "task_types": task_types,
            "targets": targets,
            "domains": [ex.domain for ex in batch],
        }


def evaluate_downstream(
    model: DecisionPredictionModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Computes overall and per-task evaluation metrics on a validation set."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct_overall = 0

    per_task_correct = {"choice": 0, "noul": 0, "score": 0}
    per_task_total = {"choice": 0, "noul": 0, "score": 0}
    score_abs_errors = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            task_types = batch["task_types"]

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(input_ids, attention_mask, task_types, targets=targets)

            bs = input_ids.size(0)
            total_loss += out["loss"].item() * bs
            total_samples += bs

            preds = out["predictions"]
            tgt_list = targets.cpu().tolist()

            for p, t, tt in zip(preds, tgt_list, task_types):
                is_corr = (p == t)
                if is_corr:
                    correct_overall += 1
                if tt in per_task_total:
                    per_task_total[tt] += 1
                    if is_corr:
                        per_task_correct[tt] += 1
                if tt == "score":
                    score_abs_errors.append(abs(p - t))

    avg_loss = total_loss / max(total_samples, 1)
    acc = correct_overall / max(total_samples, 1)

    choice_acc = per_task_correct["choice"] / max(per_task_total["choice"], 1)
    noul_acc = per_task_correct["noul"] / max(per_task_total["noul"], 1)
    score_acc = per_task_correct["score"] / max(per_task_total["score"], 1)
    score_mae = sum(score_abs_errors) / max(len(score_abs_errors), 1)

    return {
        "val_loss": avg_loss,
        "val_accuracy": acc,
        "val_choice_acc": choice_acc,
        "val_noul_acc": noul_acc,
        "val_score_acc": score_acc,
        "val_score_mae": score_mae,
    }


def train_downstream_model(
    model_type: str,
    label_fraction: float,
    seed: int,
    project_root: Path,
    epochs: int = 5,
    patience: int = 2,
    lr: float = 3e-5,
    batch_size: int = 32,
    max_train_rows: Optional[int] = None,
    output_root: Optional[Path] = None,
    jepa_encoder_dir: Optional[Path] = None,
    mlm_encoder_dir: Optional[Path] = None,
    permanent_root: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    print("=" * 60)
    print(f"DOWNSTREAM TRAINING: Model={model_type.upper()} | Frac={label_fraction*100:.0f}% | Seed={seed}")
    print("=" * 60)

    train_generator = seed_training(seed)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    train_parquet = project_root / "data" / "bev-decision" / "train.parquet"
    all_examples = parse_downstream_dataset(train_parquet)

    # Segregate unique states into 90% train candidate, 10% validation
    state_hashes = sorted(list(set(e.state_hash for e in all_examples)))
    rng = random.Random(42)  # fixed validation split
    rng.shuffle(state_hashes)

    val_hash_count = int(len(state_hashes) * 0.10)
    val_hashes = set(state_hashes[:val_hash_count])
    train_candidate_hashes = set(state_hashes[val_hash_count:])

    val_examples = [e for e in all_examples if e.state_hash in val_hashes]
    train_candidate_examples = [e for e in all_examples if e.state_hash in train_candidate_hashes]

    # Optional speedup cap for fast experimentation
    if max_train_rows and max_train_rows < len(train_candidate_examples):
        train_candidate_examples = train_candidate_examples[:max_train_rows]
        val_examples = val_examples[: int(max_train_rows * 0.10)]

    # Generate nested label efficiency subsets
    subsets = create_label_efficiency_subsets(
        train_candidate_examples,
        fractions=[0.10, 0.25, 0.50, 1.00],
        seed=seed,
    )
    active_train_examples = subsets[label_fraction]
    print(f"Active training instances: {len(active_train_examples):,} (Validation: {len(val_examples):,})")

    # Locate pretrained encoder
    encoder_dir = None
    if model_type == "jepa":
        encoder_dir = (
            Path(jepa_encoder_dir)
            if jepa_encoder_dir is not None
            else project_root / "outputs" / "phase1" / "checkpoints" / "reusable_encoder"
        )
    elif model_type == "mlm":
        encoder_dir = (
            Path(mlm_encoder_dir)
            if mlm_encoder_dir is not None
            else project_root / "outputs" / "mlm" / "checkpoints" / "reusable_encoder"
        )

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    collator = DecisionCollator(tokenizer, max_seq_length=256)

    train_loader = DataLoader(
        DecisionDataset(active_train_examples),
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        collate_fn=collator,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    base_output_root = Path(output_root) if output_root is not None else (project_root / "outputs" / "phase2")
    run_name = f"{model_type}_frac{int(label_fraction * 100)}_seed{seed}"
    experiment_id = run_name
    if permanent_root is not None:
        permanent_root = Path(permanent_root)
        output_dir = permanent_root
        checkpoints_dir = permanent_root / "checkpoints" / experiment_id
        resume_dir = permanent_root / "resume_states" / experiment_id
        metrics_dir = permanent_root / "training_metrics"
        best_ckpt_path = checkpoints_dir / "best_model.pt"
        resume_ckpt_path = resume_dir / "latest_resume.pt"
        metrics_log_path = metrics_dir / f"{experiment_id}.json"
        if not resume and any(path.exists() for path in (best_ckpt_path, resume_ckpt_path, metrics_log_path)):
            raise FileExistsError(
                f"Artifacts already exist for {experiment_id} under {permanent_root}; "
                "use resume=True with a valid latest_resume.pt or choose a new experiment identifier."
            )
    else:
        output_dir = make_output_dir(base_output_root / "runs" / run_name)
        checkpoints_dir = output_dir / "checkpoints"
        metrics_dir = output_dir / "metrics"
        best_ckpt_path = checkpoints_dir / f"{model_type}_frac{int(label_fraction*100)}_seed{seed}_best.pt"
        resume_dir = output_dir / "resume_states"
        resume_ckpt_path = resume_dir / "latest_resume.pt"
        metrics_log_path = metrics_dir / f"{model_type}_frac{int(label_fraction*100)}_seed{seed}_train_metrics.json"
        if resume and not resume_ckpt_path.is_file():
            raise FileNotFoundError(f"Cannot resume {experiment_id}: latest resume checkpoint missing at {resume_ckpt_path}")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    resume_dir.mkdir(parents=True, exist_ok=True)

    val_loader = DataLoader(
        DecisionDataset(val_examples),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = DecisionPredictionModel(
        model_type=model_type,
        pretrained_encoder_dir=encoder_dir,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(train_loader) * epochs, eta_min=1e-6)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = -1
    patience_counter = 0
    global_step = 0
    start_epoch = 1
    epoch_history = []

    run_config = {
        "experiment_id": experiment_id,
        "model_type": model_type,
        "label_fraction": label_fraction,
        "seed": seed,
        "epochs": epochs,
        "patience": patience,
        "learning_rate": lr,
        "batch_size": batch_size,
        "max_train_rows": max_train_rows,
        "weight_decay": 0.01,
        "scheduler": "CosineAnnealingLR",
        "encoder_source": getattr(model, "encoder_source", "unknown"),
        "train_parquet": str(train_parquet.resolve()),
        "validation_split_seed": 42,
        "validation_ratio_unique_states": 0.10,
        "train_examples": len(active_train_examples),
        "validation_examples": len(val_examples),
        "train_subset_sha256": __import__("hashlib").sha256(
            "\n".join(sorted(ex.example_id for ex in active_train_examples)).encode("utf-8")
        ).hexdigest(),
    }

    if resume:
        state = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        if state.get("scaler_state_dict") is not None:
            raise ValueError("This trainer uses BF16 autocast without GradScaler; unexpected scaler state.")
        restored = restore_training_state(
            state, run_config, model, optimizer, scheduler, train_generator
        )
        best_val_loss = restored["best_val_loss"]
        best_val_acc = restored["best_val_acc"]
        best_epoch = restored["best_epoch"]
        patience_counter = restored["early_stopping_counter"]
        global_step = restored["global_step"]
        start_epoch = restored["current_epoch"] + 1
        epoch_history = restored["epoch_history"]
        if not best_ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint exists but best-model file is missing: {best_ckpt_path}")

    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss_acc = 0.0
        train_samples = 0

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            task_types = batch["task_types"]

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(input_ids, attention_mask, task_types, targets=targets)
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            bs = input_ids.size(0)
            train_loss_acc += loss.item() * bs
            train_samples += bs

        train_loss = train_loss_acc / max(train_samples, 1)

        val_metrics = evaluate_downstream(model, val_loader, device)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f} | Val Acc: {val_metrics['val_accuracy']*100:.2f}% | Score MAE: {val_metrics['val_score_mae']:.3f}")

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["val_loss"],
            "val_accuracy": val_metrics["val_accuracy"],
            "val_choice_acc": val_metrics["val_choice_acc"],
            "val_noul_acc": val_metrics["val_noul_acc"],
            "val_score_acc": val_metrics["val_score_acc"],
            "val_score_mae": val_metrics["val_score_mae"],
        }
        epoch_history.append(epoch_record)

        # Check for improvement in val loss (or accuracy)
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            best_val_acc = val_metrics["val_accuracy"]
            best_epoch = epoch
            patience_counter = 0
            atomic_torch_save({
                "model_type": model_type,
                "encoder_source": getattr(model, "encoder_source", "unknown"),
                "label_fraction": label_fraction,
                "seed": seed,
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "state_dict": model.state_dict(),
            }, best_ckpt_path)
        else:
            patience_counter += 1

        resume_state = {
            "format_version": 1,
            "experiment_id": experiment_id,
            "run_config": run_config,
            "model_config": {
                "model_type": model_type,
                "latent_dim": model.latent_dim,
                "encoder_source": getattr(model, "encoder_source", "unknown"),
            },
            "dataset_split": {
                "train_examples": len(active_train_examples),
                "validation_examples": len(val_examples),
                "test_parquet": str((project_root / "data" / "bev-decision" / "test.parquet").resolve()),
                "train_subset_sha256": run_config["train_subset_sha256"],
                "validation_split_seed": 42,
            },
            "random_seed": seed,
            "current_epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "early_stopping_counter": patience_counter,
            "early_stopping_state": {
                "patience": patience,
                "stopped": patience_counter >= patience,
            },
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": None,
            "rng_state": capture_rng_state(train_generator),
            "epoch_history": epoch_history,
        }
        atomic_torch_save(resume_state, resume_ckpt_path)
        if permanent_root is not None:
            update_experiment_manifest(permanent_root, experiment_id, {
                "training_status": "RUNNING",
                "last_completed_epoch": epoch,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "checkpoint": str(best_ckpt_path),
                "resume_checkpoint": str(resume_ckpt_path),
            })
        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience})")
            break

    duration = time.time() - start_time
    print(f"Finished {model_type.upper()} frac={label_fraction*100:.0f}% in {duration:.1f}s | Best Val Acc: {best_val_acc*100:.2f}%")

    run_summary = {
        "model_type": model_type,
        "encoder_source": getattr(model, "encoder_source", "unknown"),
        "label_fraction": label_fraction,
        "seed": seed,
        "epochs_trained": len(epoch_history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "duration_sec": duration,
        "checkpoint_path": str(best_ckpt_path),
        "resume_checkpoint_path": str(resume_ckpt_path),
        "output_dir": str(output_dir),
        "epoch_history": epoch_history,
        "run_config": run_config,
    }

    atomic_json_save(run_summary, metrics_log_path)
    if permanent_root is not None:
        update_experiment_manifest(permanent_root, experiment_id, {
            "training_status": "TRAINING_COMPLETED",
            "last_completed_epoch": run_summary["epochs_trained"],
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "checkpoint": str(best_ckpt_path),
            "resume_checkpoint": str(resume_ckpt_path),
            "training_metrics": str(metrics_log_path),
        })
    print(f"Saved run metrics to {metrics_log_path}")

    return run_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, choices=["supervised", "jepa", "mlm"], required=True)
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None, help="Override the output root for this downstream run. Existing directories are given a unique timestamped sibling to avoid overwrite collisions.")
    args = parser.parse_args()

    output_root = Path(args.output_dir) if args.output_dir else None

    project_root = Path(__file__).resolve().parent.parent
    train_downstream_model(
        model_type=args.model_type,
        label_fraction=args.fraction,
        seed=args.seed,
        project_root=project_root,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        max_train_rows=args.max_rows,
        output_root=Path(args.output_dir) if args.output_dir else None,
    )
