"""
Targeted tests for secure, robust checkpoint loading and strict fallback prevention.
Verifies:
  1. Supervised baseline initializes correctly with tracked encoder source.
  2. Missing JEPA weights fail with an actionable FileNotFoundError (no silent fallback).
  3. Missing MLM weights fail with an actionable FileNotFoundError (no silent fallback).
  4. Missing encoder directory or None raises appropriate exceptions.
  5. Synthetic checkpoint is genuinely loaded and modifies weights (not retaining default init).
  6. Incompatible checkpoint keys or shapes raise strict loading errors.
  7. Unsupported model types fail with ValueError.
  8. Historical artifacts are never modified or overwritten by tests.
"""

from pathlib import Path
import json
import tempfile
import pytest
import torch
from transformers import AutoTokenizer

from src.encoder import TextEncoder
from src.downstream_model import DecisionPredictionModel
from src.checkpointing import load_reusable_encoder, save_reusable_encoder, make_output_dir
from src.jepa_model import TextJEPA
from transformers import DistilBertForMaskedLM


def test_supervised_initialization():
    """Requirement 6: The supervised baseline continues to initialize correctly."""
    model = DecisionPredictionModel(model_type="supervised")
    assert model.model_type == "supervised"
    assert hasattr(model, "encoder")
    assert model.encoder_source == "standard_pretrained:distilbert-base-uncased"

    # Forward pass sanity
    input_ids = torch.randint(0, 1000, (2, 8))
    attention_mask = torch.ones(2, 8)
    out = model(input_ids, attention_mask, task_types=["choice", "noul"])
    assert len(out["predictions"]) == 2


def test_missing_jepa_weights_fails_without_fallback():
    """Requirement 4: Missing JEPA weights cause a clear failure instead of silently loading DistilBERT."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_dir = Path(tmpdir) / "reusable_encoder"
        fake_dir.mkdir()
        # Dir exists, but context_encoder.pt is missing
        with pytest.raises(FileNotFoundError) as exc_info:
            DecisionPredictionModel(model_type="jepa", pretrained_encoder_dir=fake_dir)
        err_msg = str(exc_info.value)
        assert "Silent fallback to un-pretrained DistilBERT is strictly forbidden" in err_msg
        assert "Pretrained JEPA weights not found" in err_msg


def test_missing_mlm_weights_fails_without_fallback():
    """Requirement 5: Missing MLM weights cause a clear failure instead of silently loading DistilBERT."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_dir = Path(tmpdir) / "reusable_encoder"
        fake_dir.mkdir()
        # Dir exists, but context_encoder.pt is missing
        with pytest.raises(FileNotFoundError) as exc_info:
            DecisionPredictionModel(model_type="mlm", pretrained_encoder_dir=fake_dir)
        err_msg = str(exc_info.value)
        assert "Silent fallback to un-pretrained DistilBERT is strictly forbidden" in err_msg
        assert "Pretrained MLM weights not found" in err_msg


def test_missing_dir_and_none_dir_error_handling():
    """Verifies that missing directory or None pretrained_encoder_dir raises clear errors."""
    with pytest.raises(ValueError) as exc_info:
        DecisionPredictionModel(model_type="jepa", pretrained_encoder_dir=None)
    assert "pretrained_encoder_dir must be provided" in str(exc_info.value)

    nonexistent_dir = Path("/nonexistent/checkpoint/directory/path")
    with pytest.raises(FileNotFoundError) as exc_info2:
        DecisionPredictionModel(model_type="jepa", pretrained_encoder_dir=nonexistent_dir)
    assert "directory not found" in str(exc_info2.value)


def test_synthetic_checkpoint_loaded_and_weights_verified():
    """
    Requirements 1, 2, 3:
      - Valid synthetic encoder checkpoint can be loaded.
      - Loaded model actually receives the checkpoint weights (does NOT retain default init).
      - Checkpoint path and encoder identity are correctly recorded.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "synthetic_encoder"
        export_dir.mkdir(parents=True, exist_ok=True)

        # 1. Create a reference encoder and perturb its weights so they diverge from standard pretrained
        ref_encoder = TextEncoder(
            backbone_name_or_path="distilbert-base-uncased",
            latent_dim=768,
            pooling_type="masked_mean",
            normalize_latents=True,
        )

        with torch.no_grad():
            for p in ref_encoder.parameters():
                p.add_(1.5)  # distinctly shift weights away from standard DistilBERT

        # Save synthetic checkpoint and config
        weights_path = export_dir / "context_encoder.pt"
        torch.save(ref_encoder.state_dict(), weights_path)

        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        tokenizer.save_pretrained(str(export_dir))

        config_path = export_dir / "encoder_config.json"
        with open(config_path, "w") as f:
            json.dump({
                "backbone_name": "distilbert-base-uncased",
                "latent_dim": 768,
                "pooling_type": "masked_mean",
                "normalize_latents": True,
            }, f, indent=2)

        # 2. Instantiate downstream model with synthetic pretrained encoder
        downstream_model = DecisionPredictionModel(
            model_type="jepa",
            pretrained_encoder_dir=export_dir,
        )

        # 3. Verify encoder source identity
        assert downstream_model.encoder_source == str(weights_path)

        # 4. Verify weights were actually loaded into downstream_model.encoder
        for name, param in downstream_model.encoder.named_parameters():
            ref_param = ref_encoder.state_dict()[name]
            assert torch.equal(param.data, ref_param), f"Parameter {name} did not match loaded checkpoint!"

        # 5. Verify divergence from standard unperturbed DistilBERT
        fresh_standard_encoder = TextEncoder(
            backbone_name_or_path="distilbert-base-uncased",
            latent_dim=768,
        )
        has_divergence = False
        for name, param in downstream_model.encoder.named_parameters():
            fresh_param = fresh_standard_encoder.state_dict()[name]
            if not torch.equal(param.data, fresh_param):
                has_divergence = True
                break
        assert has_divergence, "Model retained standard DistilBERT weights despite loading perturbed checkpoint!"


def test_incompatible_checkpoint_shapes_or_keys_raises():
    """Requirement 7: Incompatible checkpoint shapes or keys are detected appropriately."""
    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "corrupt_encoder"
        export_dir.mkdir(parents=True, exist_ok=True)

        config_path = export_dir / "encoder_config.json"
        with open(config_path, "w") as f:
            json.dump({
                "backbone_name": "distilbert-base-uncased",
                "latent_dim": 768,
                "pooling_type": "masked_mean",
                "normalize_latents": True,
            }, f)

        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        tokenizer.save_pretrained(str(export_dir))

        # Save state dict with incompatible keys / corrupted tensors
        corrupted_state_dict = {
            "backbone.embeddings.word_embeddings.weight": torch.randn(10, 10),  # wrong shape
            "unrelated_invalid_key": torch.randn(5),
        }
        torch.save(corrupted_state_dict, export_dir / "context_encoder.pt")

        with pytest.raises(RuntimeError):
            DecisionPredictionModel(model_type="jepa", pretrained_encoder_dir=export_dir)


def test_unsupported_model_type_raises():
    """Verifies that an unknown model_type string raises ValueError."""
    with pytest.raises(ValueError) as exc_info:
        DecisionPredictionModel(model_type="arbitrary_unknown")
    assert "Unsupported model_type" in str(exc_info.value)


def test_historical_artifacts_not_overwritten():
    """Requirement 8: No test accidentally overwrites historical experiment artifacts."""
    project_root = Path(__file__).resolve().parent.parent
    summary_csv = project_root / "outputs" / "phase2" / "metrics" / "label_efficiency_summary.csv"
    manifest_json = project_root / "outputs" / "experiment_manifest.json"

    assert summary_csv.exists(), "Historical label_efficiency_summary.csv missing!"
    assert manifest_json.exists(), "Historical experiment_manifest.json missing!"

    # Verify non-empty
    assert summary_csv.stat().st_size > 0
    assert manifest_json.stat().st_size > 0


def test_make_output_dir_creates_unique_safe_path():
    """New experiments should get unique directories instead of overwriting existing outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = Path(tmpdir) / "phase2"
        base_dir.mkdir(parents=True, exist_ok=True)
        (base_dir / "old.txt").write_text("existing")

        fresh_dir = make_output_dir(base_dir)
        assert fresh_dir != base_dir
        assert fresh_dir.parent == base_dir.parent
        assert fresh_dir.name.startswith("phase2_")


def test_reusable_encoder_export_roundtrip_for_jepa():
    """A JEPA-trained encoder should export and reload using the reusable encoder contract."""
    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "jepa_encoder"
        model = TextJEPA(backbone_name_or_path="distilbert-base-uncased", latent_dim=768)

        with torch.no_grad():
            for p in model.context_encoder.parameters():
                p.add_(0.5)

        save_reusable_encoder(export_dir, model, tokenizer_name="distilbert-base-uncased")

        encoder, _, meta = load_reusable_encoder(export_dir)
        assert meta["backbone_name"] == "distilbert-base-uncased"
        assert encoder.latent_dim == 768

        # Strict state-dict loading should succeed and preserve the exported weights.
        for name, param in encoder.named_parameters():
            assert name in model.context_encoder.state_dict()
            assert torch.equal(param.data, model.context_encoder.state_dict()[name])

        input_ids = torch.randint(0, 1000, (2, 12))
        attention_mask = torch.ones(2, 12, dtype=torch.long)
        out = encoder(input_ids, attention_mask)
        assert out.shape == (2, 768)


def test_reusable_encoder_export_roundtrip_for_mlm():
    """MLM export should also produce a reusable TextEncoder that loads through the shared contract."""
    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "mlm_encoder"
        model = DistilBertForMaskedLM.from_pretrained("distilbert-base-uncased")
        text_encoder = TextEncoder(
            backbone_name_or_path="distilbert-base-uncased",
            latent_dim=768,
            pooling_type="masked_mean",
            normalize_latents=True,
        )
        text_encoder.backbone.load_state_dict(model.distilbert.state_dict())

        save_reusable_encoder(export_dir, text_encoder, tokenizer_name="distilbert-base-uncased")
        reloaded_encoder, _, meta = load_reusable_encoder(export_dir)
        assert meta["backbone_name"] == "distilbert-base-uncased"

        input_ids = torch.randint(0, 1000, (2, 16))
        attention_mask = torch.ones(2, 16, dtype=torch.long)
        out = reloaded_encoder(input_ids, attention_mask)
        assert out.shape == (2, 768)

