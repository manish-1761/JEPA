#!/usr/bin/env python3
"""Isolated paired pilot: last-layer JEPA targets vs data2vec-style multi-layer targets."""

from __future__ import annotations

import copy
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
BASE_OUT = ROOT / "experiments/phase3_multilayer_pilot"
ENCODER_DIR = ROOT / "experiments/phase2_seed123_2026/backups/pretrained_encoders/jepa"
TRAIN_PARQUET = ROOT / "data/bev-decision/train.parquet"
SEED = 42
TRAIN_EXAMPLE_TARGET = 850
PRETRAIN_VALIDATION_STATES = 128
PRETRAIN_TRAIN_STATES = 800
DOWNSTREAM_VALIDATION_EXAMPLE_TARGET = 400
MAX_LENGTH = 128
PRETRAIN_BATCH = 16
DOWNSTREAM_BATCH = 16
PRETRAIN_EPOCHS = 1
DOWNSTREAM_EPOCHS = 3
TOP_K_LAYERS = 4

sys.path.insert(0, str(ROOT))
from src.data_processing import load_and_clean_states
from src.downstream_dataset import parse_downstream_dataset
from src.downstream_model import DecisionPredictionModel
from src.encoder import TextEncoder
from src.losses import JEPALoss
from src.predictor import LatentPredictor
from src.view_generator import ViewGenerator


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        return pair.context_text, pair.target_text


class PairCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        context, target = zip(*batch)
        c = self.tokenizer(list(context), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        t = self.tokenizer(list(target), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        return c["input_ids"], c["attention_mask"], t["input_ids"], t["attention_mask"]


class PairedJEPA(torch.nn.Module):
    def __init__(self, pretrained_state, variant: str):
        super().__init__()
        self.variant = variant
        self.context_encoder = TextEncoder(
            backbone_name_or_path="distilbert-base-uncased",
            latent_dim=768,
            pooling_type="masked_mean",
            normalize_latents=True,
            dropout_prob=0.1,
        )
        self.context_encoder.load_state_dict(pretrained_state, strict=True)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        self.target_encoder.requires_grad_(False)
        self.predictor = LatentPredictor(
            latent_dim=768,
            hidden_dim=768,
            num_layers=2,
            dropout_prob=0.1,
            normalize_output=True,
        )
        self.ema_momentum = 0.996

    @torch.no_grad()
    def update_target(self):
        for student, teacher in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            teacher.mul_(self.ema_momentum).add_(student, alpha=1.0 - self.ema_momentum)

    def forward(self, c_ids, c_mask, t_ids, t_mask):
        z_context = self.context_encoder(c_ids, c_mask)
        z_pred = self.predictor(z_context)
        with torch.no_grad():
            if self.variant == "last_layer_control":
                z_target = self.target_encoder(t_ids, t_mask)
            else:
                # data2vec-inspired contextual targets: parameter-free layer norm
                # per token/layer, average the top four teacher layers, pool, L2 norm.
                output = self.target_encoder.backbone(
                    input_ids=t_ids,
                    attention_mask=t_mask,
                    output_hidden_states=True,
                    return_dict=True,
                )
                top_layers = output.hidden_states[-TOP_K_LAYERS:]
                normalized = [
                    F.layer_norm(layer.float(), (layer.shape[-1],))
                    for layer in top_layers
                ]
                token_targets = torch.stack(normalized, dim=0).mean(dim=0)
                weights = t_mask.unsqueeze(-1).to(token_targets.dtype)
                pooled = (token_targets * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
                z_target = F.normalize(pooled, p=2, dim=-1)
        return z_pred, z_target, z_context


def effective_rank(latents: torch.Tensor) -> float:
    x = latents.double() - latents.double().mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(x)
    eigenvalues = singular.square()
    probs = eigenvalues / eigenvalues.sum().clamp_min(1e-20)
    entropy = -(probs * probs.clamp_min(1e-20).log()).sum()
    return float(entropy.exp().item())


@torch.no_grad()
def embedding_diagnostics(encoder, texts, tokenizer, device):
    encoder.eval()
    latents = []
    for start in range(0, len(texts), 32):
        batch = tokenizer(
            texts[start : start + 32],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        z = encoder(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        latents.append(z.float().cpu())
    z = torch.cat(latents)
    centered = z - z.mean(dim=0, keepdim=True)
    std = z.std(dim=0, unbiased=False)
    normalized = F.normalize(z, dim=-1)
    similarity = normalized @ normalized.T
    mask = ~torch.eye(len(z), dtype=torch.bool)
    pairwise = float(similarity[mask].mean()) if len(z) > 1 else float("nan")
    singular = torch.linalg.svdvals(centered.double())
    eigenvalues = singular.square()
    probs = eigenvalues / eigenvalues.sum().clamp_min(1e-20)
    rank = float((-(probs * probs.clamp_min(1e-20).log()).sum()).exp())
    return {
        "n": len(z),
        "mean_norm": float(z.norm(dim=-1).mean()),
        "mean_dimension_std": float(std.mean()),
        "collapsed_dimension_fraction_std_lt_0.001": float((std < 0.001).float().mean()),
        "mean_pairwise_cosine": pairwise,
        "effective_rank": rank,
        "effective_rank_fraction_of_dimension": rank / z.shape[-1],
    }


def downstream_groups(examples):
    groups = defaultdict(list)
    for ex in examples:
        groups[ex.state_hash].append(ex)
    return groups


def choose_state_groups(groups, available_hashes, target_count, seed, minimum=500, maximum=1000):
    hashes = list(available_hashes)
    random.Random(seed).shuffle(hashes)
    selected, count = [], 0
    for state_hash in hashes:
        size = len(groups.get(state_hash, ()))
        if not size:
            continue
        # Stop near the target while ensuring the chosen subset remains below 1,000.
        if count >= target_count and count + size > maximum:
            break
        selected.append(state_hash)
        count += size
        if count >= target_count and count <= maximum:
            break
    if not minimum <= count <= maximum:
        raise RuntimeError(f"Grouped subset has {count} examples; expected {minimum}-{maximum}.")
    return selected, count


class DecisionDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class DecisionCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        encoded = self.tokenizer(
            [ex.input_text for ex in batch],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "task_types": [ex.task_type for ex in batch],
            "targets": torch.tensor([ex.target_idx for ex in batch], dtype=torch.long),
        }


def evaluate_decisions(model, loader, device):
    model.eval()
    loss_sum = 0.0
    n = 0
    predictions, targets, tasks = [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["targets"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(ids, mask, batch["task_types"], targets=y)
            loss_sum += float(out["loss"]) * len(y)
            n += len(y)
            predictions.extend(out["predictions"])
            targets.extend(y.cpu().tolist())
            tasks.extend(batch["task_types"])
    per_task = {}
    for task in ("choice", "noul", "score"):
        indices = [i for i, t in enumerate(tasks) if t == task]
        if not indices:
            per_task[task] = {"n": 0, "accuracy": None, "macro_f1": None}
            continue
        true = [targets[i] for i in indices]
        pred = [predictions[i] for i in indices]
        per_task[task] = {
            "n": len(indices),
            "accuracy": float(accuracy_score(true, pred)),
            "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        }
    task_f1 = [v["macro_f1"] for v in per_task.values() if v["macro_f1"] is not None]
    return {
        "n": n,
        "loss": loss_sum / max(n, 1),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1_mean_of_tasks": float(np.mean(task_f1)) if task_f1 else None,
        "task_metrics": per_task,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, default=BASE_OUT)
    args = parser.parse_args()
    seed = args.seed
    out = args.out_dir
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite pilot outputs: {out}")
    out.mkdir(parents=True)
    if not (ENCODER_DIR / "context_encoder.pt").is_file():
        raise FileNotFoundError(f"Required reusable encoder missing: {ENCODER_DIR}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    pretrained_state = torch.load(ENCODER_DIR / "context_encoder.pt", map_location="cpu", weights_only=True)

    # Match the established downstream split exactly: hash-grouped, fixed seed 42.
    examples = parse_downstream_dataset(TRAIN_PARQUET)
    groups = downstream_groups(examples)
    records = load_and_clean_states(TRAIN_PARQUET, min_word_count=8)
    records_by_hash = {r["state_hash"]: r for r in records}
    state_hashes = sorted(groups)
    random.Random(42).shuffle(state_hashes)
    val_group_count = int(len(state_hashes) * 0.10)
    downstream_val_hashes = set(state_hashes[:val_group_count])
    train_candidate_hashes = set(state_hashes[val_group_count:])
    pretrainable_train_hashes = train_candidate_hashes & set(records_by_hash)
    train_hashes, n_train = choose_state_groups(
        groups, pretrainable_train_hashes, TRAIN_EXAMPLE_TARGET, seed
    )
    train_hash_set = set(train_hashes)
    train_examples = [ex for h in train_hashes for ex in groups[h]]
    val_available = downstream_val_hashes
    val_hashes, n_val = choose_state_groups(
        groups, val_available, DOWNSTREAM_VALIDATION_EXAMPLE_TARGET, seed + 100, minimum=300
    )
    val_examples = [ex for h in val_hashes for ex in groups[h]]
    if train_hash_set & set(val_hashes):
        raise AssertionError("Downstream state leakage between train and validation.")

    pretrain_hashes = list(train_hashes)
    pretrain_extra = list(pretrainable_train_hashes - train_hash_set)
    random.Random(seed + 10).shuffle(pretrain_extra)
    pretrain_hashes.extend(pretrain_extra[: PRETRAIN_TRAIN_STATES - len(pretrain_hashes)])
    pretrain_hash_set = set(pretrain_hashes)
    pretrain_train_records = [records_by_hash[h] for h in pretrain_hashes]
    remaining = train_candidate_hashes - pretrain_hash_set
    pretrain_val_hashes = sorted(h for h in remaining if h in records_by_hash)
    random.Random(seed + 11).shuffle(pretrain_val_hashes)
    pretrain_val_records = [records_by_hash[h] for h in pretrain_val_hashes[:PRETRAIN_VALIDATION_STATES]]
    if len(pretrain_train_records) < 500 or len(pretrain_val_records) < 32:
        raise RuntimeError("Insufficient independent grouped states for pretraining pilot.")

    # One common masking realization for both paired conditions.
    train_pairs, _ = ViewGenerator(strategy="span_mask", mask_ratio=0.25, seed=seed).generate_pairs_batch(
        pretrain_train_records
    )
    val_pairs, _ = ViewGenerator(strategy="span_mask", mask_ratio=0.25, seed=seed + 1).generate_pairs_batch(
        pretrain_val_records
    )
    if len(train_pairs) != len(pretrain_train_records):
        raise RuntimeError("Some selected pretraining groups did not produce view pairs.")

    collator = PairCollator(tokenizer)
    pair_loaders = {
        "train": DataLoader(PairDataset(train_pairs), batch_size=PRETRAIN_BATCH, shuffle=False, collate_fn=collator),
        "val": DataLoader(PairDataset(val_pairs), batch_size=PRETRAIN_BATCH, shuffle=False, collate_fn=collator),
    }
    decision_collator = DecisionCollator(tokenizer)
    decision_loaders = {
        "train": DataLoader(DecisionDataset(train_examples), batch_size=DOWNSTREAM_BATCH, shuffle=False, collate_fn=decision_collator),
        "val": DataLoader(DecisionDataset(val_examples), batch_size=DOWNSTREAM_BATCH, shuffle=False, collate_fn=decision_collator),
    }
    validation_texts = [records_by_hash[h]["state_text"] for h in pretrain_val_hashes[:min(128, len(pretrain_val_hashes))]]
    loss_fn = JEPALoss(loss_type="normalized_mse", min_mean_std_threshold=0.012)
    results = {
        "pilot": {
            "seed": seed,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "encoder_initialization": str(ENCODER_DIR),
            "pretraining_train_states": len(pretrain_train_records),
            "pretraining_state_groups": len(pretrain_hash_set),
            "pretraining_validation_states": len(pretrain_val_records),
            "downstream_train_examples": len(train_examples),
            "downstream_train_state_groups": len(train_hash_set),
            "downstream_validation_examples": len(val_examples),
            "downstream_validation_state_groups": len(val_hashes),
            "task_counts_train": dict(__import__("collections").Counter(ex.task_type for ex in train_examples)),
            "task_counts_validation": dict(__import__("collections").Counter(ex.task_type for ex in val_examples)),
            "official_test_used": False,
            "pretraining_epochs": PRETRAIN_EPOCHS,
            "downstream_epochs": DOWNSTREAM_EPOCHS,
            "top_k_teacher_layers": TOP_K_LAYERS,
            "max_sequence_length": MAX_LENGTH,
            "downstream_train_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(train_hash_set)).encode()
            ).hexdigest(),
            "downstream_validation_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(val_hashes)).encode()
            ).hexdigest(),
            "pretraining_train_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(pretrain_hash_set)).encode()
            ).hexdigest(),
            "pretraining_validation_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(h for h in pretrain_val_hashes[:PRETRAIN_VALIDATION_STATES])).encode()
            ).hexdigest(),
        },
        "conditions": {},
    }

    for condition in ("last_layer_control", "top4_layer_target"):
        seed_all(seed)
        model = PairedJEPA(pretrained_state, condition).to(device)
        optimizer = torch.optim.AdamW(
            [
                {"params": model.context_encoder.parameters(), "lr": 3e-6},
                {"params": model.predictor.parameters(), "lr": 1e-5},
            ],
            weight_decay=0.01,
        )
        cond = {"pretraining_epochs": [], "downstream_epochs": []}
        start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # Fixed-state representation diagnostics before small-subset adaptation.
        cond["representation_before"] = embedding_diagnostics(
            model.context_encoder, validation_texts, tokenizer, device
        )
        pretraining_start = time.perf_counter()
        for epoch in range(1, PRETRAIN_EPOCHS + 1):
            model.train()
            train_sum, seen = 0.0, 0
            for c_ids, c_mask, t_ids, t_mask in pair_loaders["train"]:
                c_ids, c_mask, t_ids, t_mask = (
                    c_ids.to(device), c_mask.to(device), t_ids.to(device), t_mask.to(device)
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    z_pred, z_target, z_context = model(c_ids, c_mask, t_ids, t_mask)
                    loss = loss_fn(z_pred, z_target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{condition}: non-finite train loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.context_encoder.parameters()) + list(model.predictor.parameters()), 1.0
                )
                optimizer.step()
                model.update_target()
                train_sum += float(loss.detach()) * len(c_ids)
                seen += len(c_ids)
            model.eval()
            val_sum, val_seen = 0.0, 0
            contexts = []
            with torch.no_grad():
                for c_ids, c_mask, t_ids, t_mask in pair_loaders["val"]:
                    c_ids, c_mask, t_ids, t_mask = (
                        c_ids.to(device), c_mask.to(device), t_ids.to(device), t_mask.to(device)
                    )
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        z_pred, z_target, z_context = model(c_ids, c_mask, t_ids, t_mask)
                        val_loss = loss_fn(z_pred, z_target)
                    val_sum += float(val_loss) * len(c_ids)
                    val_seen += len(c_ids)
                    contexts.append(z_context.float().cpu())
            z_val = torch.cat(contexts)
            val_diag = loss_fn.compute_diagnostics(z_val.to(device))
            cond["pretraining_epochs"].append({
                "epoch": epoch,
                "train_loss": train_sum / seen,
                "validation_loss": val_sum / val_seen,
                "validation_context_mean_norm": val_diag.mean_latent_norm,
                "validation_context_mean_dimension_std": val_diag.mean_dimension_std,
                "validation_context_mean_pairwise_cosine": val_diag.mean_pairwise_similarity,
                "collapse_warning": val_diag.has_collapse_warning,
                "collapse_warning_reason": val_diag.warning_reason,
            })
        cond["representation_after"] = embedding_diagnostics(
            model.context_encoder, validation_texts, tokenizer, device
        )
        cond["pretraining_duration_sec"] = time.perf_counter() - pretraining_start
        cond["pretraining_peak_vram_mb"] = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else None
        )
        # Save context encoder only in this isolated /tmp run directory.
        torch.save(model.context_encoder.state_dict(), out / f"{condition}_encoder.pt")
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Matched downstream initialization and head initialization, fixed seed/order.
        seed_all(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        downstream_start = time.perf_counter()
        downstream = DecisionPredictionModel(model_type="supervised").to(device)
        encoder_state = torch.load(out / f"{condition}_encoder.pt", map_location="cpu", weights_only=True)
        downstream.encoder.load_state_dict(encoder_state, strict=True)
        optimizer = torch.optim.AdamW(downstream.parameters(), lr=3e-5, weight_decay=0.01)
        total_steps = len(decision_loaders["train"]) * DOWNSTREAM_EPOCHS
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
        for epoch in range(1, DOWNSTREAM_EPOCHS + 1):
            downstream.train()
            loss_sum, seen = 0.0, 0
            for batch in decision_loaders["train"]:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                targets = batch["targets"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    model_output = downstream(ids, mask, batch["task_types"], targets=targets)
                    loss = model_output["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(downstream.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                loss_sum += float(loss.detach()) * len(ids)
                seen += len(ids)
            val_metrics = evaluate_decisions(downstream, decision_loaders["val"], device)
            cond["downstream_epochs"].append({
                "epoch": epoch,
                "train_loss": loss_sum / seen,
                "validation": val_metrics,
            })
        cond["downstream_duration_sec"] = time.perf_counter() - downstream_start
        cond["total_duration_sec"] = time.perf_counter() - start
        cond["downstream_peak_vram_mb"] = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else None
        )
        cond["total_peak_vram_mb"] = max(
            v for v in (cond["pretraining_peak_vram_mb"], cond["downstream_peak_vram_mb"]) if v is not None
        ) if device.type == "cuda" else None
        torch.save(downstream.state_dict(), out / f"{condition}_downstream.pt")
        results["conditions"][condition] = cond
        del downstream, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    control = results["conditions"]["last_layer_control"]["downstream_epochs"][-1]["validation"]
    improved = results["conditions"]["top4_layer_target"]["downstream_epochs"][-1]["validation"]
    results["comparison"] = {
        "delta_total_accuracy": improved["accuracy"] - control["accuracy"],
        "delta_macro_f1_mean_of_tasks": improved["macro_f1_mean_of_tasks"] - control["macro_f1_mean_of_tasks"],
        "per_task_deltas": {
            task: {
                metric: improved["task_metrics"][task][metric] - control["task_metrics"][task][metric]
                for metric in ("accuracy", "macro_f1")
                if improved["task_metrics"][task][metric] is not None and control["task_metrics"][task][metric] is not None
            }
            for task in ("choice", "noul", "score")
        },
    }
    results["pilot"]["overall_peak_vram_mb"] = max(
        condition["total_peak_vram_mb"] for condition in results["conditions"].values()
    ) if device.type == "cuda" else None
    (out / "pilot_results.json").write_text(json.dumps(results, indent=2) + "\n")
    config = {
        "improvement": "data2vec-inspired average of individually layer-normalized top-four target hidden states",
        "control": "original normalized pooled final-layer EMA target",
        "seed": seed,
        "pretraining_train_state_groups": len(pretrain_hash_set),
        "pretraining_validation_state_groups": len(pretrain_val_records),
        "downstream_train_examples": len(train_examples),
        "downstream_validation_examples": len(val_examples),
        "max_sequence_length": MAX_LENGTH,
        "pretraining_epochs": PRETRAIN_EPOCHS,
        "downstream_epochs": DOWNSTREAM_EPOCHS,
        "pretraining_encoder_lr": 3e-6,
        "predictor_lr": 1e-5,
        "downstream_lr": 3e-5,
        "ema_momentum": 0.996,
        "official_test_used": False,
        "source_encoder": str(ENCODER_DIR),
    }
    (out / "pilot_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"\nWrote isolated pilot artifacts to {out}")


if __name__ == "__main__":
    main()
