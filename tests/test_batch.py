"""
Test: Batch Processing System
TDD: Validates batch job queue, processing, and error handling.
"""

import json
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — Batch system logic
# ═══════════════════════════════════════════════════════════════════════════════

class TestBatchJobCreation:
    """Test batch job definition and validation."""

    @pytest.mark.unit
    def test_import_batch_module(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob, BatchProcessor
        assert BatchJob is not None
        assert BatchProcessor is not None

    @pytest.mark.unit
    def test_create_batch_job(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob
        
        job = BatchJob(
            prompt="A cat sitting on a windowsill",
            pipeline="distilled",
            num_frames=9,
            height=512,
            width=768,
            seed=42,
        )
        assert job.prompt == "A cat sitting on a windowsill"
        assert job.pipeline == "distilled"
        assert job.status == "pending"

    @pytest.mark.unit
    def test_batch_job_validates_pipeline(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob
        
        with pytest.raises(ValueError, match="pipeline"):
            BatchJob(
                prompt="test",
                pipeline="invalid_pipeline",
                num_frames=9,
            )

    @pytest.mark.unit
    def test_batch_job_validates_frames(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob
        
        with pytest.raises(ValueError, match="frames"):
            BatchJob(
                prompt="test",
                pipeline="distilled",
                num_frames=-1,
            )

    @pytest.mark.unit
    def test_batch_job_serializable(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob
        
        job = BatchJob(
            prompt="test prompt",
            pipeline="distilled",
            num_frames=9,
            height=512,
            width=768,
            seed=42,
        )
        d = job.to_dict()
        assert isinstance(d, dict)
        assert d["prompt"] == "test prompt"
        
        # Round-trip
        job2 = BatchJob.from_dict(d)
        assert job2.prompt == job.prompt
        assert job2.seed == job.seed


class TestBatchQueue:
    """Test batch queue management."""

    @pytest.mark.unit
    def test_add_job_to_queue(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob, BatchProcessor
        
        processor = BatchProcessor(output_dir="outputs/batch")
        job = BatchJob(prompt="test", pipeline="distilled", num_frames=9)
        processor.add_job(job)
        
        assert len(processor.queue) == 1
        assert processor.queue[0].status == "pending"

    @pytest.mark.unit
    def test_queue_ordering(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob, BatchProcessor
        
        processor = BatchProcessor(output_dir="outputs/batch")
        for i in range(5):
            processor.add_job(BatchJob(
                prompt=f"prompt {i}", pipeline="distilled", num_frames=9,
            ))
        
        assert len(processor.queue) == 5
        assert processor.queue[0].prompt == "prompt 0"

    @pytest.mark.unit
    def test_cancel_job(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob, BatchProcessor
        
        processor = BatchProcessor(output_dir="outputs/batch")
        job = BatchJob(prompt="test", pipeline="distilled", num_frames=9)
        processor.add_job(job)
        processor.cancel_job(job.id)
        
        assert processor.queue[0].status == "cancelled"

    @pytest.mark.unit
    def test_queue_status_report(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch import BatchJob, BatchProcessor
        
        processor = BatchProcessor(output_dir="outputs/batch")
        for i in range(3):
            processor.add_job(BatchJob(
                prompt=f"prompt {i}", pipeline="distilled", num_frames=9,
            ))
        
        status = processor.get_status()
        assert status["total"] == 3
        assert status["pending"] == 3
        assert status["completed"] == 0


class TestBatchPresets:
    """Test preset configurations for batch processing."""

    @pytest.mark.unit
    def test_load_presets(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch.presets import PRESETS
        assert "quick_test" in PRESETS
        assert "high_quality" in PRESETS
        assert "star_wars" in PRESETS

    @pytest.mark.unit
    def test_preset_has_required_fields(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from batch.presets import PRESETS
        
        required = {"pipeline", "num_frames", "height", "width"}
        for name, preset in PRESETS.items():
            missing = required - set(preset.keys())
            assert len(missing) == 0, f"Preset '{name}' missing: {missing}"
