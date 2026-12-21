"""Isolated JEPA pretraining with clean downstream-validation covariates."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = EXPERIMENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import load_and_clean_states, split_states
from src.downstream_dataset import parse_downstream_dataset
from src.jepa_model import TextJEPA
from src.losses import JEPALoss
from src.view_generator import ContextTargetPair, ViewGenerator


class JEPADataset(Dataset):
    def __init__(self, pairs: list[ContextTargetPair]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, str]:
        pair = self.pairs[index]
        return {"context_text": pair.context_text, "target_text": pair.target_text}


class JEPACollator:
    def __init__(self, tokenizer: Any, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, rows: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        contexts = [row["context_text"] for row in rows]
        targets = [row["target_text"] for row in rows]
        context = self.tokenizer(
            contexts, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt",
        )
        target = self.tokenizer(
            targets, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "context_input_ids": context["input_ids"],
            "context_attention_mask": context["attention_mask"],
            "target_input_ids": target["input_ids"],
            "target_attention_mask": target["attention_mask"],
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_strings(values: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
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


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def downstream_validation_hashes(train_path: Path, seed: int, ratio: float) -> set[str]:
    # Parse only to reproduce the downstream state-group split. Labels never enter
    # the pretraining records, views, loss, or model.
    examples = parse_downstream_dataset(train_path)
    hashes = sorted({example.state_hash for example in examples})
    random.Random(seed).shuffle(hashes)
    return set(hashes[: int(len(hashes) * ratio)])


def prepare_data(cfg: dict[str, Any]) -> tuple[list[ContextTargetPair], list[ContextTargetPair], dict[str, Any]]:
    data_cfg = cfg["data"]
    view_cfg = cfg["views"]
    train_path = PROJECT_ROOT / data_cfg["train_parquet"]
    if not train_path.is_file():
        raise FileNotFoundError(f"Training parquet not found: {train_path}")
    data_hash = sha256_file(train_path)
    expected_hash = data_cfg.get("expected_train_sha256")
    if expected_hash and data_hash != expected_hash:
        raise ValueError(f"Training parquet hash mismatch: {data_hash} != {expected_hash}")

    records = load_and_clean_states(
        train_path, min_word_count=data_cfg["minimum_state_words"]
    )
    pretrain_train, pretrain_val, original_split = split_states(
        records,
        val_ratio=data_cfg["validation_fraction"],
        seed=data_cfg["split_seed"],
        deduplicate_identical_states=data_cfg["deduplicate_identical_states"],
    )
    downstream_val = downstream_validation_hashes(
        train_path,
        data_cfg["downstream_validation_seed"],
        data_cfg["downstream_validation_fraction"],
    )
    original_train_hashes = {record["state_hash"] for record in pretrain_train}
    original_val_hashes = {record["state_hash"] for record in pretrain_val}
    removed_train = original_train_hashes & downstream_val
    removed_val = original_val_hashes & downstream_val
    clean_train = [r for r in pretrain_train if r["state_hash"] not in downstream_val]
    clean_val = [r for r in pretrain_val if r["state_hash"] not in downstream_val]
    clean_train_hashes = {record["state_hash"] for record in clean_train}
    clean_val_hashes = {record["state_hash"] for record in clean_val}

    if clean_train_hashes & clean_val_hashes:
        raise RuntimeError("Pretraining train/validation state groups overlap.")
    if (clean_train_hashes | clean_val_hashes) & downstream_val:
        raise RuntimeError("Downstream-validation state text leaked into pretraining.")
    if len(clean_train) != data_cfg["expected_clean_training_states"]:
        raise ValueError(f"Unexpected clean train-state count: {len(clean_train)}")
    if len(clean_val) != data_cfg["expected_clean_validation_states"]:
        raise ValueError(f"Unexpected clean validation-state count: {len(clean_val)}")

    view_generator = ViewGenerator(
        strategy=view_cfg["strategy"],
        mask_ratio=view_cfg["mask_ratio"],
        min_words_total=data_cfg["minimum_state_words"],
        min_context_words=view_cfg["minimum_context_words"],
        min_target_words=view_cfg["minimum_target_words"],
        max_span_length=view_cfg["max_span_length_words"],
        seed=cfg["experiment"]["seed"],
    )
    train_pairs, train_view_stats = view_generator.generate_pairs_batch(clean_train)
    val_pairs, val_view_stats = view_generator.generate_pairs_batch(clean_val)
    if not train_pairs or not val_pairs:
        raise ValueError("View generation produced an empty train or validation set.")

    dataset_info = {
        "protocol": "clean downstream-validation-covariate exclusion",
        "train_parquet": str(train_path.relative_to(PROJECT_ROOT)),
        "train_parquet_sha256": data_hash,
        "official_test_parquet_read": False,
        "filtering": {
            "minimum_whitespace_words": data_cfg["minimum_state_words"],
            "deduplicated_by_stripped_state_md5": True,
            "raw_eligible_records_before_deduplication": len(records),
            "original_unique_groups": original_split["total_unique_groups"],
        },
        "original_pretraining_split": {
            "seed": data_cfg["split_seed"],
            "ratio": data_cfg["validation_fraction"],
            "train_groups": len(pretrain_train),
            "validation_groups": len(pretrain_val),
            "train_group_sha256": sha256_strings(original_train_hashes),
            "validation_group_sha256": sha256_strings(original_val_hashes),
        },
        "downstream_validation_exclusion": {
            "seed": data_cfg["downstream_validation_seed"],
            "ratio": data_cfg["downstream_validation_fraction"],
            "unique_groups": len(downstream_val),
            "group_sha256": sha256_strings(downstream_val),
            "removed_from_pretraining_train": len(removed_train),
            "removed_from_pretraining_validation": len(removed_val),
            "removed_total": len(removed_train | removed_val),
        },
        "clean_pretraining_split": {
            "train_groups": len(clean_train),
            "validation_groups": len(clean_val),
            "train_group_sha256": sha256_strings(clean_train_hashes),
            "validation_group_sha256": sha256_strings(clean_val_hashes),
            "train_validation_overlap": 0,
            "downstream_validation_overlap": 0,
        },
        "generated_views": {
            "train_pairs": len(train_pairs),
            "train_rejected": train_view_stats.rejected_states_count,
            "validation_pairs": len(val_pairs),
            "validation_rejected": val_view_stats.rejected_states_count,
            "train_average_context_words": train_view_stats.avg_context_word_count,
            "train_average_target_words": train_view_stats.avg_target_word_count,
            "strategy": view_cfg["strategy"],
            "mask_ratio": view_cfg["mask_ratio"],
            "maximum_contiguous_span_words": view_cfg["max_span_length_words"],
            "target": "complete uncorrupted state",
        },
    }

    info_dir = EXPERIMENT_DIR / "dataset_info"
    info_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(info_dir / "dataset_manifest.json", dataset_info)
    atomic_json(info_dir / "original_split_metadata.json", original_split)
    with (info_dir / "downstream_validation_state_hashes.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(sorted(downstream_val)) + "\n")
    with (info_dir / "clean_pretraining_state_groups.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["state_hash", "state_id", "domain", "word_count", "partition"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for partition, partition_records in (("train", clean_train), ("validation", clean_val)):
            for record in partition_records:
                writer.writerow({
                    "state_hash": record["state_hash"],
                    "state_id": record["state_id"],
                    "domain": record.get("domain", "unknown"),
                    "word_count": record["word_count"],
                    "partition": partition,
                })
    return train_pairs, val_pairs, dataset_info


def representation_diagnostics(latents: torch.Tensor, cfg: dict[str, Any]) -> dict[str, Any]:
    values = latents.float()
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("At least two two-dimensional latent vectors are required.")
    n, dimension = values.shape
    dim_std = values.std(dim=0, unbiased=False)
    dim_variance = dim_std.square()
    normalized = torch.nn.functional.normalize(values, p=2, dim=-1)
    cosine = normalized @ normalized.T
    mean_pairwise = float(
        ((cosine.sum() - cosine.diagonal().sum()) / (n * (n - 1))).item()
    )
    centered = values - values.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / max(n - 1, 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    positive = eigenvalues[eigenvalues > eigenvalues.max().clamp_min(1e-12) * 1e-12]
    if positive.numel():
        probabilities = positive / positive.sum()
        effective_rank = float(torch.exp(-(probabilities * probabilities.log()).sum()).item())
    else:
        effective_rank = 0.0
    diagnostics_cfg = cfg["diagnostics"]
    collapsed_fraction = float(
        (dim_std < diagnostics_cfg["collapse_dimension_std_threshold"]).float().mean().item()
    )
    mean_std = float(dim_std.mean().item())
    warnings = []
    if mean_std < cfg["loss"]["minimum_mean_dimension_std"]:
        warnings.append("mean dimension standard deviation below threshold")
    if collapsed_fraction > diagnostics_cfg["collapse_dimension_fraction_threshold"]:
        warnings.append("too many low-variance dimensions")
    if mean_pairwise > cfg["loss"]["similarity_threshold"]:
        warnings.append("mean pairwise cosine similarity above threshold")
    return {
        "representation_dimensions": int(dimension),
        "mean_latent_norm": float(values.norm(dim=-1).mean().item()),
        "mean_standard_deviation_across_dimensions": mean_std,
        "mean_representation_variance": float(dim_variance.mean().item()),
        "minimum_dimension_standard_deviation": float(dim_std.min().item()),
        "maximum_dimension_standard_deviation": float(dim_std.max().item()),
        "collapsed_dimension_fraction": collapsed_fraction,
        "mean_pairwise_cosine_similarity": mean_pairwise,
        "effective_rank": effective_rank,
        "effective_rank_fraction": effective_rank / dimension,
        "diagnostic_sample_count": n,
        "collapse_warning": bool(warnings),
        "collapse_warning_reasons": warnings,
    }


def make_model(cfg: dict[str, Any], device: torch.device) -> TextJEPA:
    model_cfg = cfg["model"]
    model = TextJEPA(
        backbone_name_or_path=model_cfg["backbone_name"],
        latent_dim=model_cfg["latent_dim"],
        predictor_hidden_dim=model_cfg["predictor_hidden_dim"],
        predictor_num_layers=model_cfg["predictor_num_layers"],
        pooling_type=model_cfg["pooling_type"],
        normalize_latents=model_cfg["normalize_latents"],
        ema_momentum=model_cfg["ema_momentum"],
        dropout_prob=model_cfg["dropout"],
    )
    return model.to(device)


def make_optimizer_scheduler(model: TextJEPA, cfg: dict[str, Any], total_steps: int):
    train_cfg = cfg["training"]
    groups = model.get_trainable_parameters()
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["encoder"], "lr": train_cfg["encoder_learning_rate"]},
            {"params": groups["predictor"], "lr": train_cfg["predictor_learning_rate"]},
        ],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=train_cfg["scheduler_min_learning_rate"],
    )
    return optimizer, scheduler, groups


def autocast_options(device: torch.device, cfg: dict[str, Any]) -> tuple[bool, torch.dtype]:
    precision = cfg["training"]["mixed_precision"]
    if precision != "bf16":
        raise ValueError(f"Unsupported precision in this experiment: {precision}")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The configured BF16 training precision is unsupported by this GPU.")
    return device.type == "cuda", torch.bfloat16


def run_validation(
    model: TextJEPA,
    loader: DataLoader,
    loss_fn: JEPALoss,
    device: torch.device,
    use_autocast: bool,
    amp_dtype: torch.dtype,
    diagnostic_limit: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    latent_parts: list[torch.Tensor] = []
    captured = 0
    with torch.no_grad():
        for batch in loader:
            context_ids = batch["context_input_ids"].to(device, non_blocking=True)
            context_mask = batch["context_attention_mask"].to(device, non_blocking=True)
            target_ids = batch["target_input_ids"].to(device, non_blocking=True)
            target_mask = batch["target_attention_mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                prediction, target, context = model(context_ids, context_mask, target_ids, target_mask)
                loss = loss_fn(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss.")
            batch_size = context_ids.size(0)
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size
            if captured < diagnostic_limit:
                take = min(diagnostic_limit - captured, context.size(0))
                latent_parts.append(context[:take].detach().float())
                captured += take
    if sample_count == 0 or not latent_parts:
        raise RuntimeError("Validation loader or representation diagnostic sample is empty.")
    return {
        "val_loss": loss_sum / sample_count,
        **representation_diagnostics(torch.cat(latent_parts), cfg),
    }


def capture_rng_state(loader_generator: torch.Generator) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": loader_generator.get_state(),
    }


def restore_rng_state(state: dict[str, Any], loader_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["torch_cuda"]])
    loader_generator.set_state(state["loader_generator"].cpu())


def atomic_torch_save(value: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, destination)
        dir_fd = os.open(destination.parent, os.O_RDONLY)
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


def update_hardlink_alias(source: Path, alias: Path) -> None:
    temp = alias.with_name(f".{alias.name}.{os.getpid()}.tmp")
    try:
        if temp.exists():
            temp.unlink()
        os.link(source, temp)
        os.replace(temp, alias)
    finally:
        if temp.exists():
            temp.unlink()


def payload(
    model: TextJEPA,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    cfg: dict[str, Any],
    dataset_info: dict[str, Any],
    epoch: int,
    global_step: int,
    best_val_loss: float,
    best_epoch: int,
    no_improvement_epochs: int,
    history: list[dict[str, Any]],
    loader_generator: torch.Generator,
    record: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format_version": 2,
        "experiment_name": cfg["experiment"]["name"],
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "no_improvement_epochs": no_improvement_epochs,
        "epoch_record": record,
        "epoch_history": history,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "rng_state": capture_rng_state(loader_generator),
        "config": cfg,
        "dataset_manifest": dataset_info,
        "data_train_parquet_sha256": dataset_info["train_parquet_sha256"],
    }


def persist_history(history: list[dict[str, Any]]) -> None:
    atomic_json(EXPERIMENT_DIR / "metrics" / "training_metrics.json", {
        "total_epochs_completed": len(history),
        "epoch_history": history,
    })
    atomic_csv(EXPERIMENT_DIR / "metrics" / "training_metrics.csv", history)


def memory_usage_mb() -> float:
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except (ImportError, AttributeError):
        return float("nan")


def gpu_utilization_percent() -> float | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        return float(result.stdout.splitlines()[0].strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def run_sanity(cfg: dict[str, Any]) -> None:
    (EXPERIMENT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["experiment"]["seed"])
    train_pairs, val_pairs, dataset_info = prepare_data(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_autocast, amp_dtype = autocast_options(device, cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["backbone_name"], local_files_only=True)
    collator = JEPACollator(tokenizer, cfg["data"]["sequence_length"])
    generator = torch.Generator().manual_seed(cfg["experiment"]["seed"])
    loader = DataLoader(
        JEPADataset(train_pairs), batch_size=cfg["training"]["batch_size"], shuffle=True,
        generator=generator, num_workers=0, collate_fn=collator,
    )
    val_loader = DataLoader(
        JEPADataset(val_pairs), batch_size=cfg["training"]["batch_size"], shuffle=False,
        num_workers=0, collate_fn=collator,
    )
    model = make_model(cfg, device)
    optimizer, scheduler, param_groups = make_optimizer_scheduler(
        model, cfg, max(2, len(loader) * cfg["experiment"]["max_epochs"])
    )
    loss_fn = JEPALoss(
        loss_type=cfg["loss"]["type"],
        variance_threshold=cfg["loss"]["variance_threshold"],
        similarity_threshold=cfg["loss"]["similarity_threshold"],
        min_mean_std_threshold=cfg["loss"]["minimum_mean_dimension_std"],
    )
    initial_target = next(model.target_encoder.parameters()).detach().clone()
    batch = next(iter(loader))
    context_ids = batch["context_input_ids"].to(device)
    context_mask = batch["context_attention_mask"].to(device)
    target_ids = batch["target_input_ids"].to(device)
    target_mask = batch["target_attention_mask"].to(device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
        prediction, target, _ = model(context_ids, context_mask, target_ids, target_mask)
        loss = loss_fn(prediction, target)
    if not torch.isfinite(loss):
        raise FloatingPointError("Sanity pass produced non-finite loss.")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(param_groups["encoder"]) + list(param_groups["predictor"]),
        cfg["training"]["max_gradient_norm"],
    )
    optimizer.step()
    model.update_target_encoder()
    scheduler.step()
    ema_changed = not torch.equal(initial_target, next(model.target_encoder.parameters()).detach())
    if not ema_changed:
        raise AssertionError("EMA sanity check failed: target encoder did not update.")
    validation = run_validation(
        model, val_loader, loss_fn, device, use_autocast, amp_dtype,
        cfg["diagnostics"]["validation_sample_size"], cfg,
    )

    with tempfile.TemporaryDirectory(prefix="jepa_sanity_", dir=EXPERIMENT_DIR / "logs") as tmp:
        checkpoint_path = Path(tmp) / "sanity.pt"
        test_payload = payload(
            model, optimizer, scheduler, cfg, dataset_info, 1, 1,
            validation["val_loss"], 1, 0, [], generator,
            {"epoch": 1, "val_loss": validation["val_loss"]},
        )
        atomic_torch_save(test_payload, checkpoint_path)
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
        clone = make_model(cfg, torch.device("cpu"))
        missing, unexpected = clone.load_state_dict(loaded["model_state_dict"], strict=False)
        if missing or unexpected:
            raise AssertionError(f"Sanity state load mismatch: missing={missing}, unexpected={unexpected}")
        if "optimizer_state_dict" not in loaded or "scheduler_state_dict" not in loaded or "rng_state" not in loaded:
            raise AssertionError("Sanity checkpoint is missing training state.")
        del loaded, clone

    sanity_record = {
        "status": "passed",
        "training_pairs": len(train_pairs),
        "validation_pairs": len(val_pairs),
        "one_step_loss": float(loss.detach().item()),
        "ema_target_updated": ema_changed,
        "checkpoint_save_load": "passed; strict model keys, optimizer, scheduler, and RNG payload present",
        "validation_diagnostics": validation,
        "device": str(device),
        "official_test_read": False,
    }
    atomic_json(EXPERIMENT_DIR / "logs" / "sanity_check.json", sanity_record)
    print(json.dumps(sanity_record, indent=2))


def print_run_summary(cfg: dict[str, Any], dataset_info: dict[str, Any], train_pairs: list[Any], val_pairs: list[Any]) -> None:
    print("JEPA Extended 20 — preflight summary")
    print(f"Initialization: fresh {cfg['model']['backbone_name']}; no historical full JEPA checkpoint is resumable.")
    print("Dataset: train.parquet only; downstream-validation state hashes excluded from both pretraining splits.")
    print(
        f"Clean states: train={dataset_info['clean_pretraining_split']['train_groups']:,}, "
        f"validation={dataset_info['clean_pretraining_split']['validation_groups']:,}; "
        f"generated pairs={len(train_pairs):,}/{len(val_pairs):,}."
    )
    print("Architecture: DistilBERT 768; masked-mean + LayerNorm + L2; EMA target m=0.996; two-layer residual predictor.")
    print(
        f"Optimizer: AdamW; encoder LR={cfg['training']['encoder_learning_rate']:.1e}; "
        f"predictor LR={cfg['training']['predictor_learning_rate']:.1e}; "
        f"weight decay={cfg['training']['weight_decay']}; cosine to "
        f"{cfg['training']['scheduler_min_learning_rate']:.1e}; no warmup."
    )
    print(
        f"Batch={cfg['training']['batch_size']}; max length={cfg['data']['sequence_length']}; "
        f"max epochs={cfg['experiment']['max_epochs']}; patience={cfg['experiment']['early_stopping_patience']}."
    )
    print(f"Output: {EXPERIMENT_DIR}")
    print("Runtime budget: 2h15–2h30 per request; historical telemetry conflicts and actual epoch time will be measured.")


def train(
    cfg: dict[str, Any],
    resume_path: Path | None,
    disable_early_stopping: bool = False,
) -> None:
    output_dirs = [
        EXPERIMENT_DIR / name for name in
        ("checkpoints", "logs", "metrics", "plots", "reports", "dataset_info")
    ]
    for path in output_dirs:
        path.mkdir(parents=True, exist_ok=True)
    run_start = time.monotonic()
    checkpoints_dir = EXPERIMENT_DIR / "checkpoints"
    if resume_path is None and any(checkpoints_dir.glob("jepa_epoch_*.pt")):
        raise FileExistsError("Epoch checkpoints already exist; refusing to overwrite this experiment.")

    seed_everything(cfg["experiment"]["seed"])
    train_pairs, val_pairs, dataset_info = prepare_data(cfg)
    print_run_summary(cfg, dataset_info, train_pairs, val_pairs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_autocast, amp_dtype = autocast_options(device, cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["backbone_name"], local_files_only=True)
    collator = JEPACollator(tokenizer, cfg["data"]["sequence_length"])
    loader_generator = torch.Generator().manual_seed(cfg["experiment"]["seed"])
    train_loader = DataLoader(
        JEPADataset(train_pairs),
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        generator=loader_generator,
        num_workers=cfg["data"]["num_workers"],
        worker_init_fn=seed_worker,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg["data"]["num_workers"] > 0,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        JEPADataset(val_pairs),
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        worker_init_fn=seed_worker,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg["data"]["num_workers"] > 0,
        collate_fn=collator,
    )
    model = make_model(cfg, device)
    total_steps = len(train_loader) * cfg["experiment"]["max_epochs"]
    optimizer, scheduler, param_groups = make_optimizer_scheduler(model, cfg, total_steps)
    loss_fn = JEPALoss(
        loss_type=cfg["loss"]["type"],
        variance_threshold=cfg["loss"]["variance_threshold"],
        similarity_threshold=cfg["loss"]["similarity_threshold"],
        min_mean_std_threshold=cfg["loss"]["minimum_mean_dimension_std"],
    )

    history: list[dict[str, Any]] = []
    best_val_loss = math.inf
    best_epoch = 0
    no_improvement_epochs = 0
    global_step = 0
    start_epoch = 1
    prior_training_duration = 0.0
    if resume_path is not None:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if state.get("experiment_name") != cfg["experiment"]["name"]:
            raise ValueError("Resume checkpoint belongs to a different experiment.")
        if state.get("data_train_parquet_sha256") != dataset_info["train_parquet_sha256"]:
            raise ValueError("Resume checkpoint dataset hash differs.")
        if state.get("dataset_manifest", {}).get("clean_pretraining_split") != dataset_info["clean_pretraining_split"]:
            raise ValueError("Resume checkpoint clean pretraining split differs.")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        restore_rng_state(state["rng_state"], loader_generator)
        history = state["epoch_history"]
        best_val_loss = float(state["best_val_loss"])
        best_epoch = int(state["best_epoch"])
        no_improvement_epochs = int(state["no_improvement_epochs"])
        global_step = int(state["global_step"])
        start_epoch = int(state["epoch"]) + 1
        prior_training_duration = float(history[-1]["cumulative_training_duration_sec"]) if history else 0.0
        if start_epoch > cfg["experiment"]["max_epochs"]:
            raise ValueError("Resume checkpoint already reached max_epochs.")

    training_start = time.monotonic()
    print(
        f"Device={device}, batches/epoch={len(train_loader):,}, "
        f"steps={total_steps:,}, trainable parameters={model.count_parameters()['trainable_parameters']:,}"
    )
    if disable_early_stopping:
        print(
            f"Early stopping disabled for this explicitly requested continuation; "
            f"training will continue through epoch {cfg['experiment']['max_epochs']}."
        )
    for epoch in range(start_epoch, cfg["experiment"]["max_epochs"] + 1):
        epoch_start = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        lr_at_start = [float(group["lr"]) for group in optimizer.param_groups]
        for step, batch in enumerate(train_loader, 1):
            context_ids = batch["context_input_ids"].to(device, non_blocking=True)
            context_mask = batch["context_attention_mask"].to(device, non_blocking=True)
            target_ids = batch["target_input_ids"].to(device, non_blocking=True)
            target_mask = batch["target_attention_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                prediction, target, context = model(context_ids, context_mask, target_ids, target_mask)
                loss = loss_fn(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, step {step}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(param_groups["encoder"]) + list(param_groups["predictor"]),
                cfg["training"]["max_gradient_norm"],
            )
            optimizer.step()
            model.update_target_encoder()
            scheduler.step()
            global_step += 1
            size = context_ids.size(0)
            train_loss_sum += float(loss.detach().item()) * size
            train_samples += size
            log_every = cfg["training"]["log_every_steps"]
            if step % log_every == 0 or step == len(train_loader):
                with torch.no_grad():
                    diag = loss_fn.compute_diagnostics(context.detach().float())
                print(
                    f"Epoch {epoch}/{cfg['experiment']['max_epochs']} "
                    f"step {step}/{len(train_loader)} loss={loss.item():.6f} "
                    f"latent_std={diag.mean_dimension_std:.4f} "
                    f"pairwise_cosine={diag.mean_pairwise_similarity:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
                if diag.has_collapse_warning:
                    print(f"COLLAPSE WARNING: {diag.warning_reason}", flush=True)

        validation = run_validation(
            model, val_loader, loss_fn, device, use_autocast, amp_dtype,
            cfg["diagnostics"]["validation_sample_size"], cfg,
        )
        epoch_duration = time.monotonic() - epoch_start
        cumulative = prior_training_duration + time.monotonic() - training_start
        train_loss = train_loss_sum / max(train_samples, 1)
        improved = validation["val_loss"] < best_val_loss - cfg["experiment"]["min_delta"]
        if improved:
            best_val_loss = validation["val_loss"]
            best_epoch = epoch
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1
        peak_memory = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda" else 0.0
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": validation["val_loss"],
            "learning_rate_encoder_start": lr_at_start[0],
            "learning_rate_encoder_end": float(optimizer.param_groups[0]["lr"]),
            "learning_rate_predictor_start": lr_at_start[1],
            "learning_rate_predictor_end": float(optimizer.param_groups[1]["lr"]),
            "epoch_duration_sec": epoch_duration,
            "cumulative_training_duration_sec": cumulative,
            "global_optimizer_steps": global_step,
            "peak_gpu_memory_mb": peak_memory,
            "process_max_rss_mb": memory_usage_mb(),
            "gpu_utilization_at_epoch_end_percent": gpu_utilization_percent(),
            **validation,
        }
        history.append(record)
        persist_history(history)
        print(
            f"=== Epoch {epoch} complete: train={train_loss:.6f}, "
            f"validation={validation['val_loss']:.6f}, "
            f"best_epoch={best_epoch}, std={validation['mean_standard_deviation_across_dimensions']:.4f}, "
            f"cosine={validation['mean_pairwise_cosine_similarity']:.4f}, "
            f"effective_rank={validation['effective_rank']:.1f}, "
            f"duration={epoch_duration:.1f}s, cumulative={cumulative:.1f}s, "
            f"peak_vram={peak_memory:.1f}MB ===",
            flush=True,
        )
        if validation["collapse_warning"]:
            print("COLLAPSE WARNING: " + "; ".join(validation["collapse_warning_reasons"]), flush=True)

        state = payload(
            model, optimizer, scheduler, cfg, dataset_info, epoch, global_step,
            best_val_loss, best_epoch, no_improvement_epochs, history,
            loader_generator, record,
        )
        state["early_stopping_disabled_for_continuation"] = disable_early_stopping
        epoch_path = checkpoints_dir / f"jepa_epoch_{epoch:02d}.pt"
        if epoch_path.exists():
            raise FileExistsError(f"Refusing to overwrite epoch checkpoint {epoch_path}")
        atomic_torch_save(state, epoch_path)
        update_hardlink_alias(epoch_path, checkpoints_dir / "jepa_last.pt")
        if improved:
            update_hardlink_alias(epoch_path, checkpoints_dir / "jepa_best.pt")
        print(f"Saved {epoch_path.name}; best checkpoint is epoch {best_epoch}.", flush=True)

        if (
            not disable_early_stopping
            and no_improvement_epochs >= cfg["experiment"]["early_stopping_patience"]
        ):
            print(
                f"Early stopping after {no_improvement_epochs} epochs without validation-loss improvement.",
                flush=True,
            )
            break

    total_duration = time.monotonic() - run_start
    summary = {
        "status": "completed",
        "actual_epochs_completed": len(history),
        "last_epoch": history[-1]["epoch"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "total_training_duration_sec": prior_training_duration + time.monotonic() - training_start,
        "continuation_wall_duration_sec": time.monotonic() - run_start,
        "resumed_from_checkpoint": str(resume_path) if resume_path else None,
        "early_stopping_disabled_for_continuation": disable_early_stopping,
        "total_wall_duration_sec": total_duration,
        "global_optimizer_steps": global_step,
        "checkpoint_best": str(checkpoints_dir / "jepa_best.pt"),
        "checkpoint_last": str(checkpoints_dir / "jepa_last.pt"),
        "early_stopped": history[-1]["epoch"] < cfg["experiment"]["max_epochs"],
        "official_test_read_or_evaluated": False,
        "dataset_manifest": str(EXPERIMENT_DIR / "dataset_info" / "dataset_manifest.json"),
    }
    atomic_json(EXPERIMENT_DIR / "metrics" / "training_summary.json", summary)
    print("Training finished:")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=EXPERIMENT_DIR / "configs" / "training_config.yaml",
    )
    parser.add_argument("--sanity", action="store_true", help="Run one isolated optimizer step and checkpoint round-trip only.")
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--disable-early-stopping",
        action="store_true",
        help="Continue a resumed run to max_epochs even after validation-loss patience is reached.",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.sanity:
        run_sanity(cfg)
    else:
        train(cfg, args.resume_checkpoint, args.disable_early_stopping)


if __name__ == "__main__":
    main()
