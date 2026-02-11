"""
HuggingFace LoRA Client.
Manages official LTX-2 LoRAs from the Lightricks/LTX-2 repository.
"""

from __future__ import annotations

from pathlib import Path


# Official LTX-2 LoRAs from Lightricks/LTX-2 HuggingFace repo
OFFICIAL_LORAS = [
    {
        "name": "Distilled LoRA",
        "filename": "ltx-2-19b-distilled-lora-384.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "distilled",
        "description": "Distilled LoRA for two-stage pipeline stage 2",
    },
    {
        "name": "Camera Control - Dolly In",
        "filename": "ltx-2-19b-lora-camera-control-dolly-in.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "camera_control",
        "description": "Camera dolly-in movement",
    },
    {
        "name": "Camera Control - Dolly Out",
        "filename": "ltx-2-19b-lora-camera-control-dolly-out.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "camera_control",
        "description": "Camera dolly-out movement",
    },
    {
        "name": "Camera Control - Dolly Left",
        "filename": "ltx-2-19b-lora-camera-control-dolly-left.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "camera_control",
        "description": "Camera dolly-left movement",
    },
    {
        "name": "Camera Control - Dolly Right",
        "filename": "ltx-2-19b-lora-camera-control-dolly-right.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "camera_control",
        "description": "Camera dolly-right movement",
    },
    {
        "name": "Camera Control - Jib Up",
        "filename": "ltx-2-19b-lora-camera-control-jib-up.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "camera_control",
        "description": "Camera jib-up (crane up) movement",
    },
    {
        "name": "Camera Control - Jib Down",
        "filename": "ltx-2-19b-lora-camera-control-jib-down.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "camera_control",
        "description": "Camera jib-down (crane down) movement",
    },
    {
        "name": "Camera Control - Static",
        "filename": "ltx-2-19b-lora-camera-control-static.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "camera_control",
        "description": "Static camera (no movement)",
    },
    {
        "name": "IC LoRA - Canny Control",
        "filename": "ltx-2-19b-ic-lora-canny-control.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "image_conditioning",
        "description": "Edge-based image conditioning",
    },
    {
        "name": "IC LoRA - Depth Control",
        "filename": "ltx-2-19b-ic-lora-depth-control.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "image_conditioning",
        "description": "Depth-map-based image conditioning",
    },
    {
        "name": "IC LoRA - Pose Control",
        "filename": "ltx-2-19b-ic-lora-pose-control.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "image_conditioning",
        "description": "Pose-based image conditioning",
    },
    {
        "name": "IC LoRA - Detailer",
        "filename": "ltx-2-19b-ic-lora-detailer.safetensors",
        "repo": "Lightricks/LTX-2",
        "category": "image_conditioning",
        "description": "Video detail enhancement",
    },
]


class HuggingFaceClient:
    """Client for managing HuggingFace LoRAs."""

    def __init__(self, loras_dir: str = "models/loras") -> None:
        self.loras_dir = Path(loras_dir)

    def list_official_loras(self) -> list[dict]:
        """List all official LTX-2 LoRAs with download status."""
        result = []
        for lora in OFFICIAL_LORAS:
            entry = {**lora}
            entry["downloaded"] = self.is_downloaded(lora["filename"])
            entry["local_path"] = str(self.loras_dir / lora["filename"])
            result.append(entry)
        return result

    def is_downloaded(self, filename: str) -> bool:
        """Check if a LoRA file is already downloaded."""
        return (self.loras_dir / filename).exists()

    def get_download_command(self, filename: str) -> str:
        """Get the hf download command for a specific LoRA."""
        lora = next((l for l in OFFICIAL_LORAS if l["filename"] == filename), None)
        if not lora:
            return f"# Unknown LoRA: {filename}"
        return f'hf download {lora["repo"]} {filename} --local-dir {self.loras_dir}'

    def get_missing_loras(self) -> list[dict]:
        """Get list of official LoRAs not yet downloaded."""
        return [l for l in self.list_official_loras() if not l["downloaded"]]

    def get_downloaded_loras(self) -> list[dict]:
        """Get list of downloaded official LoRAs."""
        return [l for l in self.list_official_loras() if l["downloaded"]]
