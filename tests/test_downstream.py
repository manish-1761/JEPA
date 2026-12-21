"""
Unit tests for downstream dataset parser, decision model, and evaluation metrics.
"""

import pytest
import torch
from pathlib import Path

from src.downstream_dataset import (
    parse_downstream_dataset,
    format_downstream_prompt,
    create_label_efficiency_subsets,
    DownstreamExample,
)
from src.downstream_model import DecisionPredictionModel
from src.train_downstream import (
    atomic_torch_save,
    capture_rng_state,
    restore_training_state,
    seed_training,
)
import random
import numpy as np


def test_format_downstream_prompt_no_leakage():
    # 1. CHOICE
    prompt, opt_names, opt_to_idx = format_downstream_prompt(
        state_text="Customer reported a billing error.",
        instructions="What is the intent?",
        task_type="choice",
        criteria={"refund": "Request refund", "inquiry": "Billing inquiry"},
    )
    assert "Customer reported a billing error." in prompt
    assert "refund: Request refund" in prompt
    assert "Correct Answer" not in prompt
    assert opt_to_idx["refund"] == 0
    assert opt_to_idx["inquiry"] == 1

    # 2. NOUL
    prompt_noul, _, _ = format_downstream_prompt(
        state_text="Patient displays elevated heart rate.",
        instructions="Is medication recommended?",
        task_type="noul",
        criteria=None,
    )
    assert "Proposition:" in prompt_noul
    assert "Correct Answer" not in prompt_noul

    # 3. SCORE
    prompt_score, score_names, _ = format_downstream_prompt(
        state_text="Product review text.",
        instructions="Rate the sentiment.",
        task_type="score",
        criteria=["Bad", "Poor", "Neutral", "Good", "Great"],
    )
    assert "Score Scale:" in prompt_score
    assert len(score_names) == 5


def test_create_label_efficiency_subsets_nesting():
    examples = [
        DownstreamExample(
            example_id=f"ex_{i}",
            state_id=f"st_{i // 2}",
            state_hash=f"hash_{i // 2}",
            domain="test",
            task_type="choice",
            input_text="State: test Question: test",
            target_idx=0,
            num_classes=4,
            option_labels=["A", "B", "C", "D"],
        )
        for i in range(40)
    ]

    subsets = create_label_efficiency_subsets(examples, fractions=[0.10, 0.50, 1.00], seed=42)
    s10 = set(e.example_id for e in subsets[0.10])
    s50 = set(e.example_id for e in subsets[0.50])
    s100 = set(e.example_id for e in subsets[1.00])

    # Verify strict nesting: S10 is subset of S50, S50 is subset of S100
    assert s10.issubset(s50)
    assert s50.issubset(s100)
    assert len(s10) < len(s50) < len(s100)


def test_downstream_model_forward():
    model = DecisionPredictionModel(model_type="supervised")
    model.eval()

    input_ids = torch.randint(0, 1000, (3, 16))
    attention_mask = torch.ones(3, 16)
    task_types = ["choice", "noul", "score"]
    targets = torch.tensor([1, 0, 3], dtype=torch.long)

    out = model(input_ids, attention_mask, task_types, targets=targets)
    assert len(out["predictions"]) == 3
    assert out["loss"] is not None
    assert torch.isfinite(out["loss"])


def test_seed_training_controls_random_generators():
    def sample():
        loader_generator = seed_training(123)
        return (
            random.random(),
            np.random.random(),
            torch.rand(3),
            torch.rand(3, generator=loader_generator),
        )

    first = sample()
    second = sample()
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])
    assert torch.equal(first[3], second[3])


def test_atomic_resumable_checkpoint_restores_training_state(tmp_path):
    seed = 987
    generator = seed_training(seed)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    loss = model(torch.ones(2, 3)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    expected = {"run_id": "jepa_frac10_seed987", "seed": seed}
    state = {
        "run_config": expected,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "rng_state": capture_rng_state(generator),
        "current_epoch": 2,
        "global_step": 40,
        "best_val_loss": 0.75,
        "best_val_acc": 0.8,
        "best_epoch": 2,
        "early_stopping_counter": 0,
        "epoch_history": [{"epoch": 1}, {"epoch": 2}],
    }
    path = tmp_path / "latest_resume.pt"
    atomic_torch_save(state, path)
    assert path.is_file()
    assert not list(tmp_path.glob("*.tmp"))

    restored_model = torch.nn.Linear(3, 2)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(restored_optimizer, T_max=4)
    restored_generator = torch.Generator()
    result = restore_training_state(
        torch.load(path, map_location="cpu", weights_only=False),
        expected,
        restored_model,
        restored_optimizer,
        restored_scheduler,
        restored_generator,
    )
    assert result["current_epoch"] == 2
    assert result["global_step"] == 40
    assert result["best_epoch"] == 2
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored_model.state_dict()[key])

    with pytest.raises(ValueError, match="configuration mismatch"):
        restore_training_state(
            state,
            {"run_id": "different", "seed": seed},
            restored_model,
            restored_optimizer,
            restored_scheduler,
            restored_generator,
        )
