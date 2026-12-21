"""Compare saved pretraining checkpoints and verify their model state dictionaries."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import yaml

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPERIMENT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR / "scripts"))

from train import make_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT_DIR / "configs" / "training_config.yaml")
    parser.add_argument("--load-checkpoints", action="store_true", help="Strictly load every available epoch model state.")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    metrics_path = EXPERIMENT_DIR / "metrics" / "training_metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    history = metrics["epoch_history"]
    by_epoch = {int(row["epoch"]): row for row in history}
    checkpoints_dir = EXPERIMENT_DIR / "checkpoints"
    device = torch.device("cpu")
    model = make_model(cfg, device) if args.load_checkpoints else None
    available_paths = sorted(checkpoints_dir.glob("jepa_epoch_*.pt"))
    available_epochs = {
        int(path.stem.removeprefix("jepa_epoch_")) for path in available_paths
    }
    if available_epochs != set(by_epoch):
        raise ValueError(
            "Epoch checkpoint files and training metrics disagree: "
            f"checkpoints={sorted(available_epochs)}, metrics={sorted(by_epoch)}"
        )
    strictly_loaded_epochs = set()
    if args.load_checkpoints:
        for path in available_paths:
            epoch = int(path.stem.removeprefix("jepa_epoch_"))
            checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise ValueError(f"Epoch {epoch} strict model load reported incompatible keys.")
            if int(checkpoint["epoch"]) != epoch:
                raise ValueError(f"Epoch file {path.name} contains epoch {checkpoint['epoch']}.")
            strictly_loaded_epochs.add(epoch)
            del checkpoint
    rows = []
    for epoch in cfg["downstream_screen"]["comparison_checkpoints"]:
        checkpoint_path = checkpoints_dir / f"jepa_epoch_{epoch:02d}.pt"
        row = {"epoch": epoch, "available": checkpoint_path.is_file()}
        if checkpoint_path.is_file():
            record = by_epoch.get(epoch)
            if record is None:
                raise ValueError(f"Checkpoint exists without metrics record for epoch {epoch}.")
            row.update({
                "train_loss": record["train_loss"],
                "validation_loss": record["val_loss"],
                "mean_standard_deviation": record["mean_standard_deviation_across_dimensions"],
                "representation_variance": record["mean_representation_variance"],
                "mean_pairwise_cosine_similarity": record["mean_pairwise_cosine_similarity"],
                "effective_rank": record["effective_rank"],
                "epoch_duration_sec": record["epoch_duration_sec"],
                "peak_gpu_memory_mb": record["peak_gpu_memory_mb"],
            })
            if args.load_checkpoints:
                row["strict_model_load"] = "passed"
                row["global_step"] = int(by_epoch[epoch]["global_optimizer_steps"])
        else:
            row["unavailable_reason"] = "Not produced before early stopping or not completed."
        rows.append(row)

    best = torch.load(checkpoints_dir / "jepa_best.pt", map_location="cpu", weights_only=False, mmap=True)
    last = torch.load(checkpoints_dir / "jepa_last.pt", map_location="cpu", weights_only=False, mmap=True)
    actual_best = min(history, key=lambda row: row["val_loss"])
    if int(best["epoch"]) != int(actual_best["epoch"]):
        raise ValueError("jepa_best.pt does not correspond to the minimum validation loss.")
    if int(last["epoch"]) != int(history[-1]["epoch"]):
        raise ValueError("jepa_last.pt does not correspond to the last completed epoch.")
    summary = {
        "comparison_epochs": rows,
        "best_epoch": int(best["epoch"]),
        "best_validation_loss": float(best["best_val_loss"]),
        "last_epoch": int(last["epoch"]),
        "actual_epochs_completed": len(history),
        "early_stopped": len(history) < cfg["experiment"]["max_epochs"],
        "best_checkpoint_matches_min_validation_loss": True,
        "last_checkpoint_matches_last_completed_epoch": True,
        "strictly_loaded_epoch_checkpoints": sorted(strictly_loaded_epochs),
    }
    metrics_dir = EXPERIMENT_DIR / "metrics"
    json_path = metrics_dir / "checkpoint_comparison.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    csv_path = metrics_dir / "checkpoint_comparison.csv"
    columns = [
        "epoch", "available", "train_loss", "validation_loss",
        "mean_standard_deviation", "representation_variance",
        "mean_pairwise_cosine_similarity", "effective_rank",
        "epoch_duration_sec", "peak_gpu_memory_mb", "global_step",
        "strict_model_load", "unavailable_reason",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
