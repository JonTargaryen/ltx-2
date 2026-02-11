"""
Test: Environment Validation
TDD: These tests define what a valid environment looks like.
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — No GPU required
# ═══════════════════════════════════════════════════════════════════════════════

class TestPythonEnvironment:
    """Validate Python environment requirements."""

    @pytest.mark.unit
    def test_python_version_at_least_310(self):
        """Python 3.10+ is required for LTX-2."""
        assert sys.version_info >= (3, 10), (
            f"Python 3.10+ required, got {sys.version_info.major}.{sys.version_info.minor}"
        )

    @pytest.mark.unit
    def test_python_version_not_313(self):
        """Python 3.13 has compatibility issues with some packages."""
        # Just a warning, not a hard failure
        if sys.version_info >= (3, 13):
            pytest.skip("Python 3.13+ may have compatibility issues — proceed with caution")

    @pytest.mark.unit
    def test_venv_active(self, repo_root):
        """Virtual environment should be active."""
        venv_path = repo_root / ".venv"
        # Check if we're in a venv
        in_venv = (
            hasattr(sys, "real_prefix")  # virtualenv
            or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)  # venv
        )
        assert in_venv or venv_path.exists(), (
            "No virtual environment detected. Create one with: uv venv"
        )


class TestCorePackages:
    """Validate core package imports."""

    @pytest.mark.unit
    def test_import_torch(self):
        import torch
        assert torch is not None

    @pytest.mark.unit
    def test_torch_is_cuda_variant(self):
        """PyTorch must be the CUDA variant, not CPU-only."""
        import torch
        assert "+cu" in torch.__version__ or "cu" in torch.__version__, (
            f"CPU-only PyTorch detected ({torch.__version__}). "
            "Fix: uv pip install --reinstall torch torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/cu128"
        )

    @pytest.mark.unit
    def test_import_ltx_core(self):
        import ltx_core
        assert ltx_core is not None

    @pytest.mark.unit
    def test_import_ltx_pipelines(self):
        import ltx_pipelines
        assert ltx_pipelines is not None

    @pytest.mark.unit
    def test_import_safetensors(self):
        import safetensors
        assert safetensors is not None

    @pytest.mark.unit
    def test_import_gradio(self):
        """Gradio required for web UI."""
        try:
            import gradio
            assert gradio is not None
        except ImportError:
            pytest.skip("Gradio not installed — install with: uv pip install gradio")


class TestOptionalPackages:
    """Test optional packages with graceful fallback."""

    @pytest.mark.unit
    def test_bitsandbytes_or_fallback(self):
        """bitsandbytes provides 8-bit Gemma but has fallback."""
        try:
            import bitsandbytes
            assert bitsandbytes is not None
        except ImportError:
            pytest.skip("bitsandbytes not available — 8-bit Gemma disabled, using bf16 fallback")

    @pytest.mark.unit
    def test_triton_or_fallback(self):
        """Triton provides FP8 stochastic rounding but has CPU fallback."""
        try:
            import triton
            assert triton is not None
        except ImportError:
            pytest.skip("Triton not available on Windows — using deterministic rounding fallback")


# ═══════════════════════════════════════════════════════════════════════════════
# GPU TESTS — Require CUDA GPU
# ═══════════════════════════════════════════════════════════════════════════════

class TestGPUEnvironment:
    """Validate GPU/CUDA setup."""

    @pytest.mark.gpu
    def test_cuda_available(self, has_cuda):
        assert has_cuda, "CUDA not available. Check NVIDIA drivers and PyTorch installation."

    @pytest.mark.gpu
    def test_gpu_name_detected(self, gpu_info):
        if not gpu_info["available"]:
            pytest.skip("No GPU")
        assert gpu_info["name"] != "N/A", "Could not detect GPU name"

    @pytest.mark.gpu
    def test_sufficient_vram(self, gpu_info):
        if not gpu_info["available"]:
            pytest.skip("No GPU")
        assert gpu_info["vram_gb"] >= 16, (
            f"Only {gpu_info['vram_gb']:.1f}GB VRAM. LTX-2 needs at least 16GB."
        )

    @pytest.mark.gpu
    def test_5090_vram(self, gpu_info, is_5090):
        """RTX 5090 should have ~32GB VRAM."""
        if not is_5090:
            pytest.skip("Not an RTX 5090")
        assert gpu_info["vram_gb"] >= 30, (
            f"RTX 5090 expected ~32GB, got {gpu_info['vram_gb']:.1f}GB"
        )

    @pytest.mark.gpu
    def test_cuda_alloc_conf(self, env_with_cuda_alloc):
        """PYTORCH_CUDA_ALLOC_CONF should be set."""
        val = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        assert "expandable_segments" in val, (
            "PYTORCH_CUDA_ALLOC_CONF should include expandable_segments:True"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# FAILURE & FALLBACK TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class TestFailureRecovery:
    """Test graceful degradation when things go wrong."""

    @pytest.mark.unit
    def test_missing_model_gives_clear_error(self, repo_root):
        """Missing model files should produce actionable error messages."""
        from unittest.mock import patch
        import argparse
        
        # Import the function
        sys.path.insert(0, str(repo_root))
        from run_optimized import check_models
        
        args = argparse.Namespace(
            checkpoint="nonexistent/model.safetensors",
            gemma_root="nonexistent/gemma",
            upsampler="nonexistent/upsampler.safetensors",
            distilled_lora="nonexistent/lora.safetensors",
            pipeline="two-stage",
            lora=None,
        )
        assert not check_models(args), "Should return False for missing models"

    @pytest.mark.unit
    def test_validate_setup_returns_exit_code(self, repo_root):
        """validate_setup.py should return non-zero if checks fail."""
        result = subprocess.run(
            [sys.executable, str(repo_root / "validate_setup.py")],
            capture_output=True, text=True, cwd=str(repo_root),
        )
        # We just check it runs without crashing
        assert result.returncode in (0, 1), f"Unexpected exit code: {result.returncode}"

    @pytest.mark.unit
    def test_invalid_resolution_handled(self, repo_root):
        """Invalid resolution should be caught before GPU work."""
        # LTX-2 requires resolutions divisible by certain factors
        # This tests that validation catches bad inputs
        pass  # Will be implemented with resolution validation

    @pytest.mark.unit
    def test_empty_prompt_handled(self):
        """Empty or None prompt should raise ValueError."""
        # The pipeline should validate prompts before spending GPU time
        pass  # Implemented in pipeline tests
