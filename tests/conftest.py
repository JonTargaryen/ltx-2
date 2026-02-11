"""
Shared test fixtures for LTX-2 test suite.
Provides GPU detection, model path resolution, and cleanup utilities.
"""

import gc
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Add repo root to path
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))


# ── Markers ──────────────────────────────────────────────────────────────────

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "unit: Fast tests, no GPU required")
    config.addinivalue_line("markers", "gpu: Requires CUDA GPU")
    config.addinivalue_line("markers", "slow: Full inference tests (>30s)")
    config.addinivalue_line("markers", "e2e: End-to-end pipeline tests")
    config.addinivalue_line("markers", "web: Web UI tests")
    config.addinivalue_line("markers", "starwars: Star Wars pipeline tests")


# ── GPU Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def has_cuda():
    """Check if CUDA is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.fixture(scope="session")
def gpu_info(has_cuda):
    """Get GPU information."""
    if not has_cuda:
        return {"available": False, "name": "N/A", "vram_gb": 0}
    import torch
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
        "cuda_version": torch.version.cuda,
    }


@pytest.fixture(scope="session") 
def is_5090(gpu_info):
    """Check if running on RTX 5090."""
    return "5090" in gpu_info.get("name", "")


@pytest.fixture(autouse=True)
def cleanup_gpu():
    """Clean up GPU memory after each test."""
    yield
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
    except ImportError:
        pass


# ── Path Fixtures ────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def repo_root():
    """Path to repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def models_dir(repo_root):
    """Path to models directory."""
    return repo_root / "models"


@pytest.fixture(scope="session")
def outputs_dir(repo_root):
    """Path to outputs directory."""
    d = repo_root / "outputs" / "tests"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session")
def loras_dir(models_dir):
    """Path to LoRA models directory."""
    return models_dir / "loras"


@pytest.fixture(scope="session")
def model_paths(models_dir):
    """Dictionary of expected model paths."""
    return {
        "checkpoint": models_dir / "ltx-2" / "ltx-2-19b-dev-fp8.safetensors",
        "upsampler": models_dir / "upscalers" / "ltx-2-spatial-upscaler-x2-1.0.safetensors",
        "distilled_lora": models_dir / "loras" / "ltx-2-19b-distilled-lora-384.safetensors",
        "gemma_root": models_dir / "text_encoders" / "gemma-3-12b-it",
    }


# ── Environment Fixtures ────────────────────────────────────────────────────

@pytest.fixture
def env_with_cuda_alloc():
    """Set PYTORCH_CUDA_ALLOC_CONF for tests."""
    old = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    yield
    if old is None:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    else:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = old


# ── Mock Fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def mock_torch():
    """Mock torch for unit tests that don't need GPU."""
    mock = MagicMock()
    mock.cuda.is_available.return_value = True
    mock.cuda.get_device_name.return_value = "NVIDIA GeForce RTX 5090"
    mock.cuda.get_device_properties.return_value = MagicMock(total_memory=32 * 1e9)
    return mock


@pytest.fixture
def temp_output(tmp_path):
    """Temporary output directory for tests."""
    out = tmp_path / "test_outputs"
    out.mkdir(exist_ok=True)
    return out
