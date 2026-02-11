"""
Unified LoRA Manager.
Discovers local LoRAs, searches CivitAI and HuggingFace.
"""

from __future__ import annotations

from pathlib import Path


class LoRAManager:
    """Unified manager for LoRA models."""

    def __init__(self, loras_dir: str = "models/loras") -> None:
        self.loras_dir = Path(loras_dir)

    def list_local(self) -> list[dict]:
        """Discover all local .safetensors LoRA files."""
        if not self.loras_dir.exists():
            return []

        loras = []
        for f in sorted(self.loras_dir.glob("*.safetensors")):
            loras.append({
                "name": f.stem,
                "path": str(f),
                "size_mb": round(f.stat().st_size / 1e6, 1),
                "category": self._categorize(f.stem),
                "filename": f.name,
            })
        return loras

    def _categorize(self, name: str) -> str:
        """Categorize a LoRA by its filename."""
        name_lower = name.lower()
        if "camera-control" in name_lower or "camera_control" in name_lower:
            return "camera_control"
        if "ic-lora" in name_lower or "ic_lora" in name_lower:
            return "image_conditioning"
        if "distilled" in name_lower:
            return "distilled"
        return "custom"

    def get_categories(self) -> dict[str, list[dict]]:
        """Get LoRAs grouped by category."""
        loras = self.list_local()
        categories: dict[str, list[dict]] = {}
        for lora in loras:
            cat = lora["category"]
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(lora)
        return categories

    def search(self, query: str) -> list[dict]:
        """Search local LoRAs by name."""
        query_lower = query.lower()
        return [l for l in self.list_local() if query_lower in l["name"].lower()]

    def get_by_category(self, category: str) -> list[dict]:
        """Get LoRAs by category."""
        return [l for l in self.list_local() if l["category"] == category]

    def get_camera_loras(self) -> list[dict]:
        """Get all camera control LoRAs."""
        return self.get_by_category("camera_control")

    def get_ic_loras(self) -> list[dict]:
        """Get all image conditioning LoRAs."""
        return self.get_by_category("image_conditioning")
