"""
Test: Web UI (Gradio)
TDD: Validates web UI components and API endpoints.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — Web UI
# ═══════════════════════════════════════════════════════════════════════════════

class TestWebUIImports:
    """Test that web UI can be imported."""

    @pytest.mark.unit
    @pytest.mark.web
    def test_import_app(self, repo_root):
        sys.path.insert(0, str(repo_root))
        try:
            from web_ui.app import create_app, HAS_GRADIO
            assert create_app is not None
            if not HAS_GRADIO:
                pytest.skip("Gradio not installed")
        except ImportError:
            pytest.skip("Gradio not installed")

    @pytest.mark.unit
    @pytest.mark.web
    def test_create_app_returns_blocks(self, repo_root):
        sys.path.insert(0, str(repo_root))
        try:
            import gradio as gr
            from web_ui.app import create_app
            app = create_app()
            assert isinstance(app, gr.Blocks)
        except ImportError:
            pytest.skip("Gradio not installed")


class TestWebUIComponents:
    """Test individual UI components."""

    @pytest.mark.unit
    @pytest.mark.web
    def test_pipeline_choices(self, repo_root):
        sys.path.insert(0, str(repo_root))
        try:
            from web_ui.app import PIPELINE_CHOICES
            expected = ["distilled", "two-stage", "one-stage", "ic-lora", "keyframe"]
            assert set(expected).issubset(set(PIPELINE_CHOICES))
        except ImportError:
            pytest.skip("Gradio not installed")

    @pytest.mark.unit
    @pytest.mark.web
    def test_preset_loading(self, repo_root):
        sys.path.insert(0, str(repo_root))
        try:
            from web_ui.app import load_presets
            presets = load_presets()
            assert len(presets) > 0
            assert any("Star Wars" in p["name"] for p in presets)
        except ImportError:
            pytest.skip("Gradio not installed")
