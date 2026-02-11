"""
Batch Job Processor for LTX-2.
Manages a queue of video generation jobs with status tracking.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_PIPELINES = {"distilled", "two-stage", "one-stage", "ic-lora", "keyframe"}
REPO_ROOT = Path(__file__).parent.parent


@dataclass
class BatchJob:
    """A single video generation job."""

    prompt: str
    pipeline: str = "distilled"
    num_frames: int = 9
    height: int = 512
    width: int = 768
    seed: int = 42
    negative_prompt: str = "worst quality, blurry, distorted"
    loras: list[str] = field(default_factory=list)
    lora_strengths: list[float] = field(default_factory=list)
    output_path: str | None = None
    status: str = "pending"  # pending, running, completed, failed, cancelled
    error: str | None = None
    started_at: float | None = None
    completed_at: float | None = None
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def __post_init__(self) -> None:
        if self.pipeline not in VALID_PIPELINES:
            raise ValueError(
                f"Invalid pipeline '{self.pipeline}'. Must be one of: {VALID_PIPELINES}"
            )
        if self.num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {self.num_frames}")
        if self.height < 1 or self.width < 1:
            raise ValueError(f"height and width must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "prompt": self.prompt,
            "pipeline": self.pipeline,
            "num_frames": self.num_frames,
            "height": self.height,
            "width": self.width,
            "seed": self.seed,
            "negative_prompt": self.negative_prompt,
            "loras": self.loras,
            "lora_strengths": self.lora_strengths,
            "output_path": self.output_path,
            "status": self.status,
            "error": self.error,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BatchJob:
        """Deserialize from dictionary."""
        return cls(
            prompt=d["prompt"],
            pipeline=d.get("pipeline", "distilled"),
            num_frames=d.get("num_frames", 9),
            height=d.get("height", 512),
            width=d.get("width", 768),
            seed=d.get("seed", 42),
            negative_prompt=d.get("negative_prompt", "worst quality, blurry, distorted"),
            loras=d.get("loras", []),
            lora_strengths=d.get("lora_strengths", []),
            output_path=d.get("output_path"),
            status=d.get("status", "pending"),
            error=d.get("error"),
            started_at=d.get("started_at"),
            completed_at=d.get("completed_at"),
            id=d.get("id", str(uuid.uuid4())[:8]),
        )

    @property
    def duration(self) -> float | None:
        """Get job duration in seconds."""
        if self.started_at and self.completed_at:
            return self.completed_at - self.started_at
        return None


class BatchProcessor:
    """Manages a queue of video generation jobs."""

    def __init__(self, output_dir: str = "outputs/batch", repo_root: str | None = None) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        self.queue: list[BatchJob] = []
        self._running = False

    def add_job(self, job: BatchJob) -> str:
        """Add a job to the queue. Returns job ID."""
        if job.output_path is None:
            safe_prompt = "".join(c if c.isalnum() or c in " _-" else "" for c in job.prompt)[:50].strip()
            safe_prompt = safe_prompt.replace(" ", "_")
            job.output_path = str(self.output_dir / f"{job.id}_{safe_prompt}.mp4")
        self.queue.append(job)
        return job.id

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a pending job."""
        for job in self.queue:
            if job.id == job_id and job.status == "pending":
                job.status = "cancelled"
                return True
        return False

    def get_job(self, job_id: str) -> BatchJob | None:
        """Get a job by ID."""
        for job in self.queue:
            if job.id == job_id:
                return job
        return None

    def get_status(self) -> dict[str, int]:
        """Get queue status summary."""
        status_counts = {"pending": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
        for job in self.queue:
            status_counts[job.status] = status_counts.get(job.status, 0) + 1
        status_counts["total"] = len(self.queue)
        return status_counts

    def run_job(self, job: BatchJob) -> BatchJob:
        """Execute a single job via subprocess."""
        job.status = "running"
        job.started_at = time.time()

        cmd = [
            sys.executable, str(self.repo_root / "run_optimized.py"),
            "--pipeline", job.pipeline,
            "--prompt", job.prompt,
            "--negative-prompt", job.negative_prompt,
            "--num-frames", str(job.num_frames),
            "--height", str(job.height),
            "--width", str(job.width),
            "--seed", str(job.seed),
            "--output", job.output_path,
        ]

        # Add LoRAs
        for lora_path, strength in zip(job.loras, job.lora_strengths or [1.0] * len(job.loras)):
            cmd.extend(["--lora", lora_path, "--lora-strength", str(strength)])

        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                cwd=str(self.repo_root), env=env, timeout=600,
            )

            job.completed_at = time.time()

            if result.returncode == 0:
                job.status = "completed"
            else:
                job.status = "failed"
                job.error = result.stderr[-500:] if result.stderr else "Unknown error"

        except subprocess.TimeoutExpired:
            job.completed_at = time.time()
            job.status = "failed"
            job.error = "Job timed out after 600 seconds"
        except Exception as e:
            job.completed_at = time.time()
            job.status = "failed"
            job.error = str(e)

        return job

    def run_all(self, callback=None) -> list[BatchJob]:
        """Run all pending jobs sequentially."""
        self._running = True
        results = []

        for i, job in enumerate(self.queue):
            if not self._running:
                break
            if job.status != "pending":
                continue

            if callback:
                callback(i, len(self.queue), job, "starting")

            self.run_job(job)
            results.append(job)

            if callback:
                callback(i, len(self.queue), job, job.status)

        self._running = False
        return results

    def stop(self) -> None:
        """Stop processing after current job completes."""
        self._running = False

    def save_results(self, path: str | None = None) -> str:
        """Save queue state to JSON."""
        path = path or str(self.output_dir / "batch_results.json")
        data = {
            "jobs": [j.to_dict() for j in self.queue],
            "status": self.get_status(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    def load_results(self, path: str) -> None:
        """Load queue state from JSON."""
        with open(path) as f:
            data = json.load(f)
        self.queue = [BatchJob.from_dict(j) for j in data["jobs"]]
