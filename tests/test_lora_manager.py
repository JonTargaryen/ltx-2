"""
Test: LoRA Management System
TDD: Validates LoRA discovery, download, and application.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — LoRA Registry
# ═══════════════════════════════════════════════════════════════════════════════

class TestLoRARegistry:
    """Test local LoRA registry and discovery."""

    @pytest.mark.unit
    def test_import_lora_manager(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from lora_manager import LoRAManager
        assert LoRAManager is not None

    @pytest.mark.unit
    def test_discover_local_loras(self, repo_root, loras_dir):
        sys.path.insert(0, str(repo_root))
        from lora_manager import LoRAManager
        
        manager = LoRAManager(loras_dir=str(loras_dir))
        loras = manager.list_local()
        
        assert len(loras) > 0, "Should discover existing LoRA files"
        assert all(l["path"].endswith(".safetensors") for l in loras)

    @pytest.mark.unit
    def test_lora_metadata(self, repo_root, loras_dir):
        sys.path.insert(0, str(repo_root))
        from lora_manager import LoRAManager
        
        manager = LoRAManager(loras_dir=str(loras_dir))
        loras = manager.list_local()
        
        for lora in loras:
            assert "name" in lora
            assert "path" in lora
            assert "size_mb" in lora
            assert "category" in lora  # camera, ic, distilled, custom

    @pytest.mark.unit
    def test_lora_categories(self, repo_root, loras_dir):
        sys.path.insert(0, str(repo_root))
        from lora_manager import LoRAManager
        
        manager = LoRAManager(loras_dir=str(loras_dir))
        categories = manager.get_categories()
        
        assert "camera_control" in categories
        assert "image_conditioning" in categories

    @pytest.mark.unit
    def test_search_loras_by_name(self, repo_root, loras_dir):
        sys.path.insert(0, str(repo_root))
        from lora_manager import LoRAManager
        
        manager = LoRAManager(loras_dir=str(loras_dir))
        results = manager.search("dolly")
        
        assert len(results) > 0, "Should find dolly camera LoRAs"
        assert all("dolly" in r["name"].lower() for r in results)


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — CivitAI Client
# ═══════════════════════════════════════════════════════════════════════════════

class TestCivitAIClient:
    """Test CivitAI API client (mocked)."""

    @pytest.mark.unit
    def test_import_civitai_client(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from lora_manager.civitai import CivitAIClient
        assert CivitAIClient is not None

    @pytest.mark.unit
    def test_search_loras_mocked(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from lora_manager.civitai import CivitAIClient
        
        mock_response = {
            "items": [
                {
                    "id": 123,
                    "name": "Test LTX LoRA",
                    "type": "LORA",
                    "stats": {"downloadCount": 1000, "rating": 4.5},
                    "modelVersions": [{
                        "id": 456,
                        "name": "v1.0",
                        "baseModel": "LTX",
                        "downloadUrl": "https://civitai.com/api/download/models/456",
                        "files": [{"name": "test.safetensors", "sizeKB": 100000}],
                    }],
                }
            ],
            "metadata": {"totalItems": 1, "currentPage": 1, "pageSize": 20},
        }
        
        with patch("requests.get") as mock_get:
            mock_get.return_value = MagicMock(
                status_code=200,
                json=lambda: mock_response,
                raise_for_status=lambda: None,
            )
            
            client = CivitAIClient()
            results = client.search_loras(query="LTX")
            
            assert len(results) == 1
            assert results[0]["name"] == "Test LTX LoRA"

    @pytest.mark.unit
    def test_download_url_construction(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from lora_manager.civitai import CivitAIClient
        
        client = CivitAIClient(api_key="test_key")
        url = client.get_download_url(model_version_id=456)
        
        assert "456" in url
        assert "token=test_key" in url


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — HuggingFace Integration
# ═══════════════════════════════════════════════════════════════════════════════

class TestHuggingFaceIntegration:
    """Test HuggingFace LoRA management."""

    @pytest.mark.unit
    def test_list_official_loras(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from lora_manager.huggingface import HuggingFaceClient
        
        client = HuggingFaceClient()
        loras = client.list_official_loras()
        
        assert len(loras) > 0
        assert any("camera" in l["name"].lower() for l in loras)

    @pytest.mark.unit
    def test_check_lora_downloaded(self, repo_root, loras_dir):
        sys.path.insert(0, str(repo_root))
        from lora_manager.huggingface import HuggingFaceClient
        
        client = HuggingFaceClient(loras_dir=str(loras_dir))
        assert client.is_downloaded("ltx-2-19b-distilled-lora-384.safetensors")
        assert not client.is_downloaded("nonexistent-lora.safetensors")
