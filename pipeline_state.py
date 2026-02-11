"""
LTX-2 Pipeline State & Checkpointing
=====================================
Tracks completed steps, model downloads, and generation history
for incremental, repeatable execution.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


class PipelineState:
    """Persistent state manager for LTX-2 pipeline."""

    def __init__(self, state_file: str = "pipeline_state.json") -> None:
        self.state_file = Path(state_file)
        self.state = self._load()

    def _load(self) -> dict:
        """Load state from disk or create new."""
        if self.state_file.exists():
            try:
                with open(self.state_file) as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return self._default_state()
        return self._default_state()

    def _default_state(self) -> dict:
        return {
            "version": 1,
            "created_at": time.time(),
            "updated_at": time.time(),
            "models_downloaded": [],
            "loras_downloaded": [],
            "completed_generations": [],
            "batch_history": [],
            "environment_validated": False,
            "config": {},
        }

    def save(self) -> None:
        """Persist state to disk."""
        self.state["updated_at"] = time.time()
        with open(self.state_file, "w") as f:
            json.dump(self.state, f, indent=2)

    def mark_model_downloaded(self, name: str, path: str) -> None:
        """Record a model download."""
        entry = {"name": name, "path": path, "timestamp": time.time()}
        self.state["models_downloaded"].append(entry)
        self.save()

    def mark_generation_complete(self, prompt: str, output: str, params: dict) -> None:
        """Record a completed generation."""
        entry = {
            "prompt": prompt,
            "output": output,
            "params": params,
            "timestamp": time.time(),
        }
        self.state["completed_generations"].append(entry)
        self.save()

    def is_model_downloaded(self, name: str) -> bool:
        """Check if a model has been recorded as downloaded."""
        return any(m["name"] == name for m in self.state["models_downloaded"])

    def get_generation_count(self) -> int:
        """Get total number of completed generations."""
        return len(self.state["completed_generations"])

    def reset(self) -> None:
        """Reset all state."""
        self.state = self._default_state()
        self.save()

    def export(self) -> dict:
        """Export state as dictionary."""
        return dict(self.state)

    def import_from(self, data: dict) -> None:
        """Import state from dictionary."""
        self.state = data
        self.save()
