"""
Preset configurations for batch video generation.
Each preset defines default parameters for common use cases.
"""

PRESETS: dict[str, dict] = {
    # ── Quick test (fastest) ─────────────────────────────────────────────
    "quick_test": {
        "pipeline": "distilled",
        "num_frames": 9,
        "height": 512,
        "width": 768,
        "num_inference_steps": 8,
        "description": "Fastest possible generation for testing (9 frames, 512x768)",
    },

    # ── Standard quality ─────────────────────────────────────────────────
    "standard": {
        "pipeline": "distilled",
        "num_frames": 25,
        "height": 512,
        "width": 768,
        "description": "Good balance of speed and quality (1 sec at 24fps)",
    },

    # ── High quality ─────────────────────────────────────────────────────
    "high_quality": {
        "pipeline": "two-stage",
        "num_frames": 49,
        "height": 1024,
        "width": 1536,
        "num_inference_steps": 25,
        "description": "Best quality, two-stage with upsampling (2 sec at 24fps, 1080p)",
    },

    # ── Long video ───────────────────────────────────────────────────────
    "long_video": {
        "pipeline": "two-stage",
        "num_frames": 121,
        "height": 1024,
        "width": 1536,
        "description": "5-second video at full quality (121 frames at 24fps)",
    },

    # ── Camera control ───────────────────────────────────────────────────
    "camera_dolly": {
        "pipeline": "one-stage",
        "num_frames": 49,
        "height": 768,
        "width": 1280,
        "lora_presets": ["dolly-in"],
        "description": "Dolly-in camera movement (uses camera control LoRA)",
    },

    # ── Star Wars ────────────────────────────────────────────────────────
    "star_wars": {
        "pipeline": "distilled",
        "num_frames": 49,
        "height": 768,
        "width": 1280,
        "description": "Optimized for Star Wars scenes (cinematic aspect ratio)",
    },

    "star_wars_hq": {
        "pipeline": "two-stage",
        "num_frames": 49,
        "height": 1024,
        "width": 1536,
        "description": "High-quality Star Wars scenes with two-stage pipeline",
    },

    # ── Cinematic ────────────────────────────────────────────────────────
    "cinematic_wide": {
        "pipeline": "two-stage",
        "num_frames": 49,
        "height": 768,
        "width": 1280,
        "description": "Cinematic widescreen (16:9 aspect ratio)",
    },

    # ── Portrait ─────────────────────────────────────────────────────────
    "portrait": {
        "pipeline": "distilled",
        "num_frames": 25,
        "height": 1024,
        "width": 576,
        "description": "Vertical/portrait video (9:16 for social media)",
    },
}


# ── Camera LoRA presets ──────────────────────────────────────────────────────
CAMERA_LORA_MAP: dict[str, str] = {
    "dolly-in": "models/loras/ltx-2-19b-lora-camera-control-dolly-in.safetensors",
    "dolly-out": "models/loras/ltx-2-19b-lora-camera-control-dolly-out.safetensors",
    "dolly-left": "models/loras/ltx-2-19b-lora-camera-control-dolly-left.safetensors",
    "dolly-right": "models/loras/ltx-2-19b-lora-camera-control-dolly-right.safetensors",
    "jib-up": "models/loras/ltx-2-19b-lora-camera-control-jib-up.safetensors",
    "jib-down": "models/loras/ltx-2-19b-lora-camera-control-jib-down.safetensors",
    "static": "models/loras/ltx-2-19b-lora-camera-control-static.safetensors",
}


def get_preset(name: str) -> dict | None:
    """Get a preset by name."""
    return PRESETS.get(name)


def list_presets() -> list[dict]:
    """List all presets with their descriptions."""
    return [
        {"name": name, **preset}
        for name, preset in PRESETS.items()
    ]
