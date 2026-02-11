"""
CivitAI API Client for LoRA search and download.
Searches CivitAI (civitai.com/api/v1) for LTX-2 compatible LoRAs.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests


class CivitAIClient:
    """Client for CivitAI REST API."""

    BASE_URL = "https://civitai.com/api/v1"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("CIVITAI_API_KEY", "")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def search_loras(
        self,
        query: str = "LTX",
        base_model: str | None = None,
        limit: int = 20,
        page: int = 1,
        sort: str = "Most Downloaded",
        nsfw: bool = False,
    ) -> list[dict]:
        """Search CivitAI for LoRA models."""
        params = {
            "types": "LORA",
            "query": query,
            "limit": limit,
            "page": page,
            "sort": sort,
            "nsfw": str(nsfw).lower(),
        }
        if base_model:
            params["baseModels"] = base_model

        resp = requests.get(
            f"{self.BASE_URL}/models",
            params=params,
            headers=self._headers(),
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        results = []
        for item in data.get("items", []):
            versions = item.get("modelVersions", [])
            version = versions[0] if versions else {}
            files = version.get("files", [])
            primary_file = next((f for f in files if f.get("primary")), files[0] if files else {})

            results.append({
                "id": item["id"],
                "name": item["name"],
                "type": item.get("type", "LORA"),
                "downloads": item.get("stats", {}).get("downloadCount", 0),
                "rating": item.get("stats", {}).get("rating", 0),
                "version_id": version.get("id"),
                "version_name": version.get("name", ""),
                "base_model": version.get("baseModel", "Unknown"),
                "download_url": version.get("downloadUrl", ""),
                "file_name": primary_file.get("name", ""),
                "file_size_mb": round(primary_file.get("sizeKB", 0) / 1024, 1),
                "trigger_words": version.get("trainedWords", []),
            })

        return results

    def get_model_details(self, model_id: int) -> dict:
        """Get detailed info about a specific model."""
        resp = requests.get(
            f"{self.BASE_URL}/models/{model_id}",
            headers=self._headers(),
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    def get_download_url(self, model_version_id: int) -> str:
        """Construct download URL for a model version."""
        url = f"https://civitai.com/api/download/models/{model_version_id}"
        if self.api_key:
            url += f"?token={self.api_key}"
        return url

    def download_lora(
        self,
        model_version_id: int,
        output_dir: str = "models/loras",
        filename: str | None = None,
        progress_callback=None,
    ) -> str:
        """Download a LoRA file from CivitAI."""
        url = self.get_download_url(model_version_id)

        resp = requests.get(url, stream=True, allow_redirects=True, timeout=300)
        resp.raise_for_status()

        # Get filename from Content-Disposition or use provided
        if not filename:
            cd = resp.headers.get("Content-Disposition", "")
            if "filename=" in cd:
                filename = cd.split("filename=")[-1].strip('"').strip("'")
            else:
                filename = f"civitai_{model_version_id}.safetensors"

        out_path = Path(output_dir) / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)

        total = int(resp.headers.get("content-length", 0))
        downloaded = 0

        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if progress_callback and total:
                    progress_callback(downloaded / total)

        return str(out_path)
