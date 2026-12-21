"""Re-evaluate a JEPA checkpoint on the clean pretraining validation split."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPERIMENT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR / "scripts"))

from train import JEPACollator, JEPADataset, JEPALoss, make_model, prepare_data, run_validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=EXPERIMENT_DIR / "checkpoints" / "jepa_best.pt")
    parser.add_argument("--config", type=Path, default=EXPERIMENT_DIR / "configs" / "training_config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    _, val_pairs, dataset_info = prepare_data(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_autocast = device.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["backbone_name"], local_files_only=True)
    loader = DataLoader(
        JEPADataset(val_pairs),
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=JEPACollator(tokenizer, cfg["data"]["sequence_length"]),
        pin_memory=device.type == "cuda",
    )
    model = make_model(cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    loss_fn = JEPALoss(
        loss_type=cfg["loss"]["type"],
        variance_threshold=cfg["loss"]["variance_threshold"],
        similarity_threshold=cfg["loss"]["similarity_threshold"],
        min_mean_std_threshold=cfg["loss"]["minimum_mean_dimension_std"],
    )
    metrics = run_validation(
        model, loader, loss_fn, device, use_autocast, torch.bfloat16,
        cfg["diagnostics"]["validation_sample_size"], cfg,
    )
    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_global_step": checkpoint.get("global_step"),
        "validation_metrics": metrics,
        "dataset_manifest": dataset_info,
        "official_test_read_or_evaluated": False,
    }
    out = EXPERIMENT_DIR / "metrics" / f"validation_{checkpoint_path.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
