"""
Test: Model Loading & Integrity
TDD: Validates model files exist, can be loaded, and have expected properties.
"""

import os
from pathlib import Path

import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — File existence & integrity
# ═══════════════════════════════════════════════════════════════════════════════

class TestModelFiles:
    """Validate model files exist and have reasonable sizes."""

    @pytest.mark.unit
    def test_checkpoint_exists(self, model_paths):
        path = model_paths["checkpoint"]
        assert path.exists(), f"Checkpoint not found at {path}. Run: .\\download_models.ps1"

    @pytest.mark.unit
    def test_checkpoint_size(self, model_paths):
        path = model_paths["checkpoint"]
        if not path.exists():
            pytest.skip("Checkpoint not downloaded")
        size_gb = path.stat().st_size / 1e9
        assert size_gb > 10, f"Checkpoint too small ({size_gb:.1f}GB), may be corrupted"

    @pytest.mark.unit
    def test_upsampler_exists(self, model_paths):
        path = model_paths["upsampler"]
        assert path.exists(), f"Upsampler not found at {path}. Run: .\\download_models.ps1"

    @pytest.mark.unit
    def test_distilled_lora_exists(self, model_paths):
        path = model_paths["distilled_lora"]
        assert path.exists(), f"Distilled LoRA not found at {path}. Run: .\\download_models.ps1"

    @pytest.mark.unit
    def test_gemma_directory_exists(self, model_paths):
        path = model_paths["gemma_root"]
        assert path.exists(), f"Gemma not found at {path}. Run: .\\download_models.ps1"

    @pytest.mark.unit
    def test_gemma_has_model_files(self, model_paths):
        path = model_paths["gemma_root"]
        if not path.exists():
            pytest.skip("Gemma not downloaded")
        safetensor_files = list(path.glob("*.safetensors"))
        assert len(safetensor_files) > 0, f"No .safetensors files in {path}"

    @pytest.mark.unit
    def test_gemma_has_tokenizer(self, model_paths):
        path = model_paths["gemma_root"]
        if not path.exists():
            pytest.skip("Gemma not downloaded")
        assert (path / "tokenizer.json").exists() or (path / "tokenizer.model").exists(), (
            "Gemma tokenizer not found"
        )


class TestLoRAFiles:
    """Validate LoRA files."""

    @pytest.mark.unit
    def test_camera_control_loras_exist(self, loras_dir):
        """Camera control LoRAs should be available."""
        camera_loras = [
            "ltx-2-19b-lora-camera-control-dolly-in.safetensors",
            "ltx-2-19b-lora-camera-control-dolly-out.safetensors",
            "ltx-2-19b-lora-camera-control-dolly-left.safetensors",
            "ltx-2-19b-lora-camera-control-dolly-right.safetensors",
            "ltx-2-19b-lora-camera-control-jib-up.safetensors",
            "ltx-2-19b-lora-camera-control-jib-down.safetensors",
            "ltx-2-19b-lora-camera-control-static.safetensors",
        ]
        missing = [l for l in camera_loras if not (loras_dir / l).exists()]
        assert len(missing) == 0, f"Missing camera LoRAs: {missing}"

    @pytest.mark.unit
    def test_ic_loras_exist(self, loras_dir):
        """Image conditioning LoRAs should be available."""
        ic_loras = [
            "ltx-2-19b-ic-lora-canny-control.safetensors",
            "ltx-2-19b-ic-lora-depth-control.safetensors",
            "ltx-2-19b-ic-lora-pose-control.safetensors",
            "ltx-2-19b-ic-lora-detailer.safetensors",
        ]
        missing = [l for l in ic_loras if not (loras_dir / l).exists()]
        assert len(missing) == 0, f"Missing IC LoRAs: {missing}"

    @pytest.mark.unit
    def test_lora_file_sizes(self, loras_dir):
        """LoRA files should have non-zero size."""
        for lora_file in loras_dir.glob("*.safetensors"):
            size_mb = lora_file.stat().st_size / 1e6
            assert size_mb > 1, f"LoRA {lora_file.name} is too small ({size_mb:.1f}MB)"


# ═══════════════════════════════════════════════════════════════════════════════
# GPU TESTS — Model loading
# ═══════════════════════════════════════════════════════════════════════════════

class TestModelLoading:
    """Test that models can be loaded onto GPU."""

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_safetensors_loadable(self, model_paths):
        """Checkpoint .safetensors should be loadable."""
        from safetensors.torch import load_file
        path = model_paths["checkpoint"]
        if not path.exists():
            pytest.skip("Checkpoint not downloaded")
        # Just verify the file is valid safetensors (load metadata only)
        import safetensors
        metadata = safetensors.safe_open(str(path), framework="pt")
        keys = metadata.keys()
        assert len(list(keys)) > 0, "Checkpoint has no tensors"

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_lora_safetensors_valid(self, model_paths):
        """Distilled LoRA should be valid safetensors."""
        import safetensors
        path = model_paths["distilled_lora"]
        if not path.exists():
            pytest.skip("Distilled LoRA not downloaded")
        metadata = safetensors.safe_open(str(path), framework="pt")
        keys = list(metadata.keys())
        assert len(keys) > 0, "LoRA has no tensors"
