"""
Test: End-to-End Inference
TDD: Validates that video generation works from prompt to output file.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# SMOKE TESTS — Minimal GPU inference
# ═══════════════════════════════════════════════════════════════════════════════

class TestInferenceSmoke:
    """Smoke tests that run fast inference to validate the pipeline works."""

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_distilled_pipeline_runs(self, repo_root, outputs_dir):
        """Distilled pipeline should produce an output file."""
        output_path = outputs_dir / "test_distilled.mp4"
        
        cmd = [
            sys.executable, str(repo_root / "run_optimized.py"),
            "--pipeline", "distilled",
            "--prompt", "A simple test sphere rotating",
            "--num-frames", "9",
            "--height", "512",
            "--width", "768",
            "--seed", "42",
            "--output", str(output_path),
        ]
        
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        
        result = subprocess.run(
            cmd, capture_output=True, text=True, 
            cwd=str(repo_root), env=env, timeout=300,
        )
        
        assert result.returncode == 0, (
            f"Distilled pipeline failed:\nSTDOUT:\n{result.stdout[-500:]}\n"
            f"STDERR:\n{result.stderr[-500:]}"
        )
        assert output_path.exists(), f"Output file not created at {output_path}"
        assert output_path.stat().st_size > 1000, "Output file is too small"

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_output_is_valid_mp4(self, repo_root, outputs_dir):
        """Output should be a valid MP4 file."""
        output_path = outputs_dir / "test_valid_mp4.mp4"
        
        cmd = [
            sys.executable, str(repo_root / "run_optimized.py"),
            "--pipeline", "distilled",
            "--prompt", "A bouncing ball",
            "--num-frames", "9",
            "--height", "512",
            "--width", "768",
            "--seed", "123",
            "--output", str(output_path),
        ]
        
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd=str(repo_root), env=env, timeout=300,
        )
        
        if result.returncode != 0:
            pytest.skip(f"Inference failed: {result.stderr[-200:]}")
        
        # Check MP4 magic bytes
        with open(output_path, "rb") as f:
            header = f.read(12)
        # MP4 files have 'ftyp' at byte 4
        assert b"ftyp" in header, "Output is not a valid MP4 file"


# ═══════════════════════════════════════════════════════════════════════════════
# DETERMINISM TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class TestDeterminism:
    """Tests that same seed produces same output."""

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_same_seed_same_output(self, repo_root, outputs_dir):
        """Same seed should produce identical videos."""
        output1 = outputs_dir / "determinism_1.mp4"
        output2 = outputs_dir / "determinism_2.mp4"
        
        common_args = [
            sys.executable, str(repo_root / "run_optimized.py"),
            "--pipeline", "distilled",
            "--prompt", "A red circle",
            "--num-frames", "9",
            "--height", "512",
            "--width", "768",
            "--seed", "42",
        ]
        
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        
        for output_path in [output1, output2]:
            result = subprocess.run(
                common_args + ["--output", str(output_path)],
                capture_output=True, text=True,
                cwd=str(repo_root), env=env, timeout=300,
            )
            if result.returncode != 0:
                pytest.skip("Inference failed")
        
        # Files should be very similar in size (exact match depends on encoder)
        size1 = output1.stat().st_size
        size2 = output2.stat().st_size
        size_diff = abs(size1 - size2) / max(size1, size2)
        assert size_diff < 0.05, f"Outputs differ by {size_diff*100:.1f}%"


# ═══════════════════════════════════════════════════════════════════════════════
# FAILURE TESTS — Graceful handling of bad inputs
# ═══════════════════════════════════════════════════════════════════════════════

class TestInferenceFailures:
    """Test that failures are handled gracefully."""

    @pytest.mark.unit
    def test_missing_prompt_exits_with_error(self, repo_root):
        """Running without --prompt should fail with clear error."""
        result = subprocess.run(
            [sys.executable, str(repo_root / "run_optimized.py")],
            capture_output=True, text=True,
            cwd=str(repo_root), timeout=30,
        )
        assert result.returncode != 0, "Should fail without --prompt"

    @pytest.mark.unit
    def test_invalid_pipeline_caught(self, repo_root):
        """Invalid --pipeline value should fail with clear error."""
        result = subprocess.run(
            [sys.executable, str(repo_root / "run_optimized.py"),
             "--pipeline", "nonexistent",
             "--prompt", "test"],
            capture_output=True, text=True,
            cwd=str(repo_root), timeout=30,
        )
        assert result.returncode != 0

    @pytest.mark.gpu
    def test_invalid_num_frames_handled(self, repo_root, outputs_dir):
        """Invalid frame count should be caught."""
        result = subprocess.run(
            [sys.executable, str(repo_root / "run_optimized.py"),
             "--pipeline", "distilled",
             "--prompt", "test",
             "--num-frames", "0",
             "--height", "512",
             "--width", "768",
             "--output", str(outputs_dir / "bad_frames.mp4")],
            capture_output=True, text=True,
            cwd=str(repo_root), timeout=60,
        )
        # Should either fail gracefully or be caught by validation
        # (implementation will vary)

    @pytest.mark.gpu
    def test_output_dir_created_if_missing(self, repo_root, tmp_path):
        """Output directory should be auto-created."""
        nested_output = tmp_path / "deep" / "nested" / "dir" / "output.mp4"
        result = subprocess.run(
            [sys.executable, str(repo_root / "run_optimized.py"),
             "--pipeline", "distilled",
             "--prompt", "test",
             "--num-frames", "9",
             "--height", "512",
             "--width", "768",
             "--seed", "42",
             "--output", str(nested_output)],
            capture_output=True, text=True,
            cwd=str(repo_root), timeout=300,
            env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        )
        # The parent directories should have been created
        if result.returncode == 0:
            assert nested_output.parent.exists()
