#!/usr/bin/env python3
"""Isolated paired pilot: pooled sentence targets vs masked-token targets."""

from __future__ import annotations

import copy
import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/phase3_tokenlevel_pilot"
ENCODER_DIR = ROOT / "experiments/phase2_seed123_2026/backups/pretrained_encoders/jepa"
TRAIN_PARQUET = ROOT / "data/bev-decision/train.parquet"
SEED = 42
TRAIN_EXAMPLE_TARGET = 850
PRETRAIN_TRAIN_STATES = 800
PRETRAIN_VALIDATION_STATES = 128
DOWNSTREAM_VALIDATION_EXAMPLE_TARGET = 400
MAX_LENGTH = 128
PRETRAIN_BATCH = 16
DOWNSTREAM_BATCH = 16
PRETRAIN_EPOCHS = 1
DOWNSTREAM_EPOCHS = 3
MASK_RATIO = 0.25
MAX_MASK_SPAN = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sys.path.insert(0, str(ROOT))
from src.data_processing import load_and_clean_states
from src.downstream_dataset import parse_downstream_dataset
from src.downstream_model import DecisionPredictionModel
from src.encoder import TextEncoder
from src.predictor import LatentPredictor


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_state_groups(groups, available_hashes, target_count, seed, minimum=500, maximum=1000):
    hashes = list(available_hashes)
    random.Random(seed).shuffle(hashes)
    selected, count = [], 0
    for state_hash in hashes:
        size = len(groups.get(state_hash, ()))
        if not size:
            continue
        if count >= target_count and count + size > maximum:
            break
        selected.append(state_hash)
        count += size
        if count >= target_count and count <= maximum:
            break
    if not minimum <= count <= maximum:
        raise RuntimeError(f"Grouped subset has {count} examples; expected {minimum}-{maximum}.")
    return selected, count


def make_masked_tokens(input_ids, attention_mask, special_token_ids, mask_token_id, seed):
    """Mask contiguous subword spans while retaining exact teacher/student positions."""
    rng = random.Random(seed)
    corrupted = input_ids.clone()
    masked = torch.zeros_like(input_ids, dtype=torch.bool)
    eligible = [
        i for i, token_id in enumerate(input_ids.tolist())
        if attention_mask[i].item() == 1 and token_id not in special_token_ids
    ]
    if len(eligible) < 2:
        raise ValueError("Too few non-special tokens to create a predictive context.")
    desired = max(1, round(len(eligible) * MASK_RATIO))
    eligible_set = set(eligible)
    chosen = set()
    attempts = 0
    while len(chosen) < desired and attempts < len(eligible) * 10:
        attempts += 1
        start = rng.choice(eligible)
        span_len = rng.randint(1, MAX_MASK_SPAN)
        for index in range(start, min(start + span_len, len(input_ids))):
            if index in eligible_set:
                chosen.add(index)
            if len(chosen) >= desired:
                break
    if not chosen:
        raise RuntimeError("Mask generator selected no valid subword positions.")
    positions = sorted(chosen)
    masked[positions] = True
    corrupted[positions] = mask_token_id
    assert not (masked & ~attention_mask.bool()).any()
    assert not any(input_ids[i].item() in special_token_ids for i in positions)
    return corrupted, masked


class PretrainingDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def pretraining_collate(batch):
    input_ids = torch.stack([x["input_ids"] for x in batch])
    attention = torch.stack([x["attention_mask"] for x in batch])
    context_ids = torch.stack([x["context_input_ids"] for x in batch])
    masked_positions = torch.stack([x["masked_positions"] for x in batch])
    assert input_ids.shape == context_ids.shape
    assert not (masked_positions & ~attention.bool()).any()
    assert torch.equal(context_ids[masked_positions], torch.full_like(
        context_ids[masked_positions], MASK_TOKEN_ID
    ))
    return context_ids, input_ids, attention, masked_positions


class PairedJEPA(torch.nn.Module):
    def __init__(self, pretrained_state, variant):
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

    def forward(self, context_ids, full_ids, attention, masked_positions):
        if self.variant == "pooled_sentence_control":
            z_context = self.context_encoder(context_ids, attention)
            z_pred = self.predictor(z_context)
            with torch.no_grad():
                z_target = self.target_encoder(full_ids, attention)
            loss = F.mse_loss(F.normalize(z_pred, dim=-1), F.normalize(z_target, dim=-1))
            return loss, z_context, None

        # Token mode uses the same final transformer block, layer norm and L2
        # normalization as TextEncoder, applied independently at each position.
        context_output = self.context_encoder.backbone(
            input_ids=context_ids,
            attention_mask=attention,
            return_dict=True,
        )
        context_tokens = F.normalize(
            self.context_encoder.layer_norm(context_output.last_hidden_state), p=2, dim=-1
        )
        predicted_tokens = self.predictor(context_tokens)
        with torch.no_grad():
            target_output = self.target_encoder.backbone(
                input_ids=full_ids,
                attention_mask=attention,
                return_dict=True,
            )
            target_tokens = F.normalize(
                self.target_encoder.layer_norm(target_output.last_hidden_state), p=2, dim=-1
            )
        valid_mask = masked_positions.bool() & attention.bool()
        if not valid_mask.any():
            raise RuntimeError("Token-level objective received no valid masked positions.")
        per_token_loss = (predicted_tokens - target_tokens).square().mean(dim=-1)
        loss = per_token_loss[valid_mask].mean()
        return loss, context_tokens, valid_mask


def effective_rank(latents):
    x = latents.double() - latents.double().mean(dim=0, keepdim=True)
    eigenvalues = torch.linalg.svdvals(x).square()
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-20)
    return float((-(probabilities * probabilities.clamp_min(1e-20).log()).sum()).exp())


@torch.no_grad()
def representation_diagnostics(encoder, texts, tokenizer, device):
    encoder.eval()
    outputs = []
    for start in range(0, len(texts), 32):
        tokenized = tokenizer(
            texts[start:start + 32],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        outputs.append(encoder(
            tokenized["input_ids"].to(device),
            tokenized["attention_mask"].to(device),
        ).float().cpu())
    latents = torch.cat(outputs)
    std = latents.std(dim=0, unbiased=False)
    centered = latents - latents.mean(dim=0, keepdim=True)
    normalized = F.normalize(latents, dim=-1)
    cosine = normalized @ normalized.T
    off_diagonal = ~torch.eye(len(latents), dtype=torch.bool)
    pairwise = cosine[off_diagonal]
    collapsed_fraction = float((std < 0.001).float().mean())
    mean_std = float(std.mean())
    mean_pairwise = float(pairwise.mean())
    warnings = []
    if mean_std < 0.012:
        warnings.append("mean dimension std below 0.012")
    if collapsed_fraction > 0.30:
        warnings.append("more than 30% dimensions have std below 0.001")
    if mean_pairwise > 0.90:
        warnings.append("mean pairwise cosine above 0.90")
    return {
        "n_states": len(latents),
        "mean_norm": float(latents.norm(dim=-1).mean()),
        "mean_dimension_std": mean_std,
        "fraction_dimensions_std_lt_0.001": collapsed_fraction,
        "mean_pairwise_cosine": mean_pairwise,
        "effective_rank": effective_rank(centered),
        "effective_rank_fraction_of_768": effective_rank(centered) / 768,
        "collapse_warning": bool(warnings),
        "collapse_reasons": warnings,
    }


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


@torch.no_grad()
def evaluate_downstream(model, loader, device):
    model.eval()
    predictions, targets, tasks = [], [], []
    loss_sum = 0.0
    count = 0
    for batch in loader:
        ids = batch["input_ids"].to(device)
        attention = batch["attention_mask"].to(device)
        y = batch["targets"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(ids, attention, batch["task_types"], targets=y)
        loss_sum += float(output["loss"]) * len(y)
        count += len(y)
        predictions.extend(output["predictions"])
        targets.extend(y.cpu().tolist())
        tasks.extend(batch["task_types"])
    task_metrics = {}
    for task in ("choice", "noul", "score"):
        indices = [i for i, value in enumerate(tasks) if value == task]
        if indices:
            true = [targets[i] for i in indices]
            pred = [predictions[i] for i in indices]
            task_metrics[task] = {
                "n": len(indices),
                "accuracy": float(accuracy_score(true, pred)),
                "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
            }
        else:
            task_metrics[task] = {"n": 0, "accuracy": None, "macro_f1": None}
    task_f1 = [x["macro_f1"] for x in task_metrics.values() if x["macro_f1"] is not None]
    return {
        "n": count,
        "loss": loss_sum / max(count, 1),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1_mean_of_tasks": float(np.mean(task_f1)),
        "task_metrics": task_metrics,
    }


def main():
    global MASK_TOKEN_ID, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out_dir
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite pilot outputs: {OUT}")
    if not (ENCODER_DIR / "context_encoder.pt").is_file():
        raise FileNotFoundError(f"Reusable JEPA encoder missing: {ENCODER_DIR}")
    if not TRAIN_PARQUET.is_file():
        raise FileNotFoundError(f"Training parquet missing: {TRAIN_PARQUET}")
    OUT.mkdir(parents=True)
    seed_all(SEED)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    if tokenizer.mask_token_id is None:
        raise ValueError("Tokenizer does not define a mask token.")
    MASK_TOKEN_ID = tokenizer.mask_token_id
    special_ids = set(tokenizer.all_special_ids)
    pretrained_state = torch.load(
        ENCODER_DIR / "context_encoder.pt", map_location="cpu", weights_only=True
    )

    # Match the prior paired pilot's grouped split/subset policy.
    examples = parse_downstream_dataset(TRAIN_PARQUET)
    groups = defaultdict(list)
    for example in examples:
        groups[example.state_hash].append(example)
    records = load_and_clean_states(TRAIN_PARQUET, min_word_count=8)
    records_by_hash = {record["state_hash"]: record for record in records}
    state_hashes = sorted(groups)
    random.Random(42).shuffle(state_hashes)
    validation_group_count = int(len(state_hashes) * 0.10)
    downstream_val_hashes = set(state_hashes[:validation_group_count])
    train_candidate_hashes = set(state_hashes[validation_group_count:])
    eligible_train_hashes = train_candidate_hashes & set(records_by_hash)
    downstream_train_hashes, _ = choose_state_groups(
        groups, eligible_train_hashes, TRAIN_EXAMPLE_TARGET, SEED
    )
    downstream_train_hash_set = set(downstream_train_hashes)
    downstream_train = [
        ex for h in downstream_train_hashes for ex in groups[h]
    ]
    downstream_val_hashes, _ = choose_state_groups(
        groups, downstream_val_hashes, DOWNSTREAM_VALIDATION_EXAMPLE_TARGET,
        SEED + 100, minimum=300,
    )
    downstream_val = [ex for h in downstream_val_hashes for ex in groups[h]]
    if downstream_train_hash_set & set(downstream_val_hashes):
        raise AssertionError("Downstream train/validation state overlap.")

    # Pretraining includes downstream train states and fills to 800 distinct
    # eligible train groups; its small validation groups are disjoint.
    pretraining_hashes = list(downstream_train_hashes)
    additional_hashes = list(eligible_train_hashes - downstream_train_hash_set)
    random.Random(SEED + 10).shuffle(additional_hashes)
    pretraining_hashes.extend(additional_hashes[:PRETRAIN_TRAIN_STATES - len(pretraining_hashes)])
    pretraining_hash_set = set(pretraining_hashes)
    pretraining_records = [records_by_hash[h] for h in pretraining_hashes]
    remaining_hashes = train_candidate_hashes - pretraining_hash_set
    pretraining_val_hashes = sorted(h for h in remaining_hashes if h in records_by_hash)
    random.Random(SEED + 11).shuffle(pretraining_val_hashes)
    pretraining_val_records = [
        records_by_hash[h] for h in pretraining_val_hashes[:PRETRAIN_VALIDATION_STATES]
    ]
    if len(pretraining_records) != PRETRAIN_TRAIN_STATES or len(pretraining_val_records) != PRETRAIN_VALIDATION_STATES:
        raise RuntimeError("Could not assemble the configured independent pretraining groups.")

    # Create one fixed input/mask realization shared by control and variant.
    def encode_records(selected_records, mask_seed):
        encoded_examples = []
        for index, record in enumerate(selected_records):
            tokenized = tokenizer(
                record["state_text"],
                truncation=True,
                max_length=MAX_LENGTH,
                padding="max_length",
                return_tensors="pt",
            )
            full_ids = tokenized["input_ids"][0]
            attention = tokenized["attention_mask"][0]
            context_ids, masked_positions = make_masked_tokens(
                full_ids, attention, special_ids, MASK_TOKEN_ID, mask_seed + index
            )
            encoded_examples.append({
                "input_ids": full_ids,
                "attention_mask": attention,
                "context_input_ids": context_ids,
                "masked_positions": masked_positions,
                "state_text": record["state_text"],
            })
        return encoded_examples

    pretraining_train_data = encode_records(pretraining_records, SEED * 1000)
    pretraining_val_data = encode_records(pretraining_val_records, SEED * 2000)
    assert all(
        int(item["masked_positions"].sum()) > 0
        and not (item["masked_positions"] & ~item["attention_mask"].bool()).any()
        for item in pretraining_train_data + pretraining_val_data
    )
    pretrain_train_loader = DataLoader(
        PretrainingDataset(pretraining_train_data),
        batch_size=PRETRAIN_BATCH,
        shuffle=False,
        collate_fn=pretraining_collate,
    )
    pretrain_val_loader = DataLoader(
        PretrainingDataset(pretraining_val_data),
        batch_size=PRETRAIN_BATCH,
        shuffle=False,
        collate_fn=pretraining_collate,
    )
    decision_collator = DecisionCollator(tokenizer)
    downstream_train_loader = DataLoader(
        DecisionDataset(downstream_train),
        batch_size=DOWNSTREAM_BATCH,
        shuffle=False,
        collate_fn=decision_collator,
    )
    downstream_val_loader = DataLoader(
        DecisionDataset(downstream_val),
        batch_size=DOWNSTREAM_BATCH,
        shuffle=False,
        collate_fn=decision_collator,
    )
    diagnostics_texts = [x["state_text"] for x in pretraining_val_data]

    results = {
        "pilot": {
            "seed": SEED,
            "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
            "initial_encoder": str(ENCODER_DIR),
            "control": "original pooled sentence-level normalized-MSE target",
            "variant": "final-layer contextual token targets at masked subword positions",
            "masking": "fixed 25% contiguous spans over subword tokens; max span 4; same masks in both conditions",
            "mask_positions_per_example": {
                "mean": float(np.mean([int(x["masked_positions"].sum()) for x in pretraining_train_data])),
                "min": min(int(x["masked_positions"].sum()) for x in pretraining_train_data),
                "max": max(int(x["masked_positions"].sum()) for x in pretraining_train_data),
            },
            "padding_and_special_positions_excluded": True,
            "pretraining_train_state_groups": len(pretraining_records),
            "pretraining_validation_state_groups": len(pretraining_val_records),
            "downstream_train_examples": len(downstream_train),
            "downstream_train_state_groups": len(downstream_train_hash_set),
            "downstream_validation_examples": len(downstream_val),
            "downstream_validation_state_groups": len(downstream_val_hashes),
            "downstream_train_task_counts": dict(Counter(ex.task_type for ex in downstream_train)),
            "downstream_validation_task_counts": dict(Counter(ex.task_type for ex in downstream_val)),
            "training_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(downstream_train_hash_set)).encode()
            ).hexdigest(),
            "validation_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(downstream_val_hashes)).encode()
            ).hexdigest(),
            "pretraining_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(pretraining_hash_set)).encode()
            ).hexdigest(),
            "pretraining_validation_state_group_sha256": hashlib.sha256(
                "\n".join(sorted(h for h in pretraining_val_hashes[:PRETRAIN_VALIDATION_STATES])).encode()
            ).hexdigest(),
            "max_sequence_length": MAX_LENGTH,
            "pretraining_batch_size": PRETRAIN_BATCH,
            "pretraining_epochs": PRETRAIN_EPOCHS,
            "downstream_batch_size": DOWNSTREAM_BATCH,
            "downstream_epochs": DOWNSTREAM_EPOCHS,
            "optimizer": "AdamW, encoder lr 3e-6, predictor lr 1e-5, wd 0.01; downstream lr 3e-5, wd 0.01",
            "ema_momentum": 0.996,
            "official_test_used": False,
        },
        "conditions": {},
    }

    for condition in ("pooled_sentence_control", "masked_token_variant"):
        seed_all(SEED)
        model = PairedJEPA(pretrained_state, condition).to(DEVICE)
        optimizer = torch.optim.AdamW(
            [
                {"params": model.context_encoder.parameters(), "lr": 3e-6},
                {"params": model.predictor.parameters(), "lr": 1e-5},
            ],
            weight_decay=0.01,
        )
        condition_result = {
            "pretraining_epochs": [],
            "downstream_epochs": [],
            "gradient_checks": {"all_finite": True, "nonzero_batches": 0, "batches": 0},
        }
        condition_result["representation_before"] = representation_diagnostics(
            model.context_encoder, diagnostics_texts, tokenizer, DEVICE
        )
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        pretraining_start = time.perf_counter()
        for epoch in range(1, PRETRAIN_EPOCHS + 1):
            model.train()
            train_loss_sum = 0.0
            train_examples_seen = 0
            grad_norms = []
            for context_ids, full_ids, attention, masked_positions in pretrain_train_loader:
                context_ids = context_ids.to(DEVICE)
                full_ids = full_ids.to(DEVICE)
                attention = attention.to(DEVICE)
                masked_positions = masked_positions.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                    loss, _, valid_positions = model(context_ids, full_ids, attention, masked_positions)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{condition}: non-finite train loss")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    list(model.context_encoder.parameters()) + list(model.predictor.parameters()), 1.0
                )
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"{condition}: non-finite gradient norm")
                optimizer.step()
                model.update_target()
                train_loss_sum += float(loss.detach()) * len(context_ids)
                train_examples_seen += len(context_ids)
                grad_norms.append(float(grad_norm))
            condition_result["gradient_checks"]["batches"] += len(grad_norms)
            condition_result["gradient_checks"]["nonzero_batches"] += sum(g > 0 for g in grad_norms)
            condition_result["gradient_checks"]["all_finite"] &= all(np.isfinite(grad_norms))
            if DEVICE.type == "cuda":
                torch.cuda.synchronize(DEVICE)
                pretrain_peak = torch.cuda.max_memory_allocated(DEVICE) / (1024**2)
            else:
                pretrain_peak = None

            model.eval()
            validation_loss_sum = 0.0
            validation_examples_seen = 0
            valid_token_count = 0
            with torch.no_grad():
                for context_ids, full_ids, attention, masked_positions in pretrain_val_loader:
                    context_ids = context_ids.to(DEVICE)
                    full_ids = full_ids.to(DEVICE)
                    attention = attention.to(DEVICE)
                    masked_positions = masked_positions.to(DEVICE)
                    with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                        loss, _, valid_positions = model(context_ids, full_ids, attention, masked_positions)
                    validation_loss_sum += float(loss) * len(context_ids)
                    validation_examples_seen += len(context_ids)
                    if valid_positions is not None:
                        valid_token_count += int(valid_positions.sum())
            condition_result["pretraining_epochs"].append({
                "epoch": epoch,
                "train_loss": train_loss_sum / train_examples_seen,
                "validation_loss": validation_loss_sum / validation_examples_seen,
                "validation_masked_token_count": valid_token_count if condition == "masked_token_variant" else None,
                "mean_gradient_norm_before_clipping": float(np.mean(grad_norms)),
                "max_gradient_norm_before_clipping": float(np.max(grad_norms)),
                "gradient_norms_all_finite": all(np.isfinite(grad_norms)),
                "nonzero_gradient_batches": sum(g > 0 for g in grad_norms),
                "training_batches": len(grad_norms),
                "peak_gpu_memory_mb": pretrain_peak,
            })
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        condition_result["pretraining_runtime_sec"] = time.perf_counter() - pretraining_start
        condition_result["pretraining_peak_gpu_memory_mb"] = (
            torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if DEVICE.type == "cuda" else None
        )
        condition_result["representation_after"] = representation_diagnostics(
            model.context_encoder, diagnostics_texts, tokenizer, DEVICE
        )
        torch.save(model.context_encoder.state_dict(), OUT / f"{condition}_encoder.pt")
        del model, optimizer
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        # Match initialization, heads, batch ordering, epochs, and scheduler.
        seed_all(SEED)
        downstream = DecisionPredictionModel(model_type="supervised").to(DEVICE)
        encoder_state = torch.load(
            OUT / f"{condition}_encoder.pt", map_location="cpu", weights_only=True
        )
        downstream.encoder.load_state_dict(encoder_state, strict=True)
        optimizer = torch.optim.AdamW(downstream.parameters(), lr=3e-5, weight_decay=0.01)
        total_steps = len(downstream_train_loader) * DOWNSTREAM_EPOCHS
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=1e-6
        )
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        downstream_start = time.perf_counter()
        for epoch in range(1, DOWNSTREAM_EPOCHS + 1):
            downstream.train()
            train_loss_sum = 0.0
            examples_seen = 0
            for batch in downstream_train_loader:
                ids = batch["input_ids"].to(DEVICE)
                attention = batch["attention_mask"].to(DEVICE)
                targets = batch["targets"].to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                    output = downstream(ids, attention, batch["task_types"], targets=targets)
                    loss = output["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(downstream.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                train_loss_sum += float(loss.detach()) * len(ids)
                examples_seen += len(ids)
            validation = evaluate_downstream(downstream, downstream_val_loader, DEVICE)
            condition_result["downstream_epochs"].append({
                "epoch": epoch,
                "train_loss": train_loss_sum / examples_seen,
                "validation": validation,
            })
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        condition_result["downstream_runtime_sec"] = time.perf_counter() - downstream_start
        condition_result["downstream_peak_gpu_memory_mb"] = (
            torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if DEVICE.type == "cuda" else None
        )
        condition_result["total_peak_gpu_memory_mb"] = max(
            condition_result["pretraining_peak_gpu_memory_mb"] or 0.0,
            condition_result["downstream_peak_gpu_memory_mb"] or 0.0,
        ) if DEVICE.type == "cuda" else None
        condition_result["total_runtime_sec"] = (
            condition_result["pretraining_runtime_sec"] + condition_result["downstream_runtime_sec"]
        )
        torch.save(downstream.state_dict(), OUT / f"{condition}_downstream.pt")
        results["conditions"][condition] = condition_result
        del downstream, optimizer, scheduler
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    control = results["conditions"]["pooled_sentence_control"]["downstream_epochs"][-1]["validation"]
    variant = results["conditions"]["masked_token_variant"]["downstream_epochs"][-1]["validation"]
    results["paired_deltas"] = {
        "overall_accuracy": variant["accuracy"] - control["accuracy"],
        "overall_macro_f1": variant["macro_f1_mean_of_tasks"] - control["macro_f1_mean_of_tasks"],
        "per_task": {
            task: {
                metric: variant["task_metrics"][task][metric] - control["task_metrics"][task][metric]
                for metric in ("accuracy", "macro_f1")
                if variant["task_metrics"][task][metric] is not None
                and control["task_metrics"][task][metric] is not None
            }
            for task in ("choice", "noul", "score")
        },
    }
    results["pilot"]["paired_conditions_share_exact_masks_and_data"] = True
    results["pilot"]["pretraining_train_masked_token_count"] = sum(
        int(item["masked_positions"].sum()) for item in pretraining_train_data
    )
    results["pilot"]["pretraining_validation_masked_token_count"] = sum(
        int(item["masked_positions"].sum()) for item in pretraining_val_data
    )
    (OUT / "pilot_results.json").write_text(json.dumps(results, indent=2) + "\n")
    config = {
        "seed": SEED,
        "same_initial_jepa_encoder": str(ENCODER_DIR),
        "control": "pooled sentence final-layer target, existing normalized-MSE",
        "variant": "per-token final-layer teacher targets at masked subword positions; per-token normalized-MSE averaged over masked positions",
        "masking": "fixed contiguous subword spans, mask ratio 0.25, maximum span length 4, excludes special and padding positions",
        "pretraining_train_groups": len(pretraining_records),
        "pretraining_validation_groups": len(pretraining_val_records),
        "downstream_train_examples": len(downstream_train),
        "downstream_validation_examples": len(downstream_val),
        "max_sequence_length": MAX_LENGTH,
        "pretraining_batch_size": PRETRAIN_BATCH,
        "pretraining_epochs": PRETRAIN_EPOCHS,
        "downstream_batch_size": DOWNSTREAM_BATCH,
        "downstream_epochs": DOWNSTREAM_EPOCHS,
        "pretraining_encoder_lr": 3e-6,
        "predictor_lr": 1e-5,
        "downstream_lr": 3e-5,
        "weight_decay": 0.01,
        "ema_momentum": 0.996,
        "official_test_used": False,
        "note": "The original word-level span text masker collapses masked spans and cannot provide aligned token positions. For a fair objective-only comparison, both conditions receive the same aligned subword-masked context and unmasked full input; only the prediction target/loss differs.",
    }
    (OUT / "pilot_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"\nWrote isolated token-level pilot to {OUT}")


if __name__ == "__main__":
    main()
