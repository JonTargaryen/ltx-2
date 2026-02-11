"""
Star Wars Content Pipeline for LTX-2.
Curated prompt library, camera presets, and batch generation
for Star Wars themed video content.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent

# ═══════════════════════════════════════════════════════════════════════════════
# STAR WARS PROMPT LIBRARY
# ═══════════════════════════════════════════════════════════════════════════════

SCENE_LIBRARY: dict[str, list[dict]] = {
    "space_battles": [
        {
            "prompt": "Epic space battle between massive star destroyers and rebel cruisers, laser fire exchanges, dramatic explosions, cinematic wide shot, volumetric nebula lighting, space opera",
            "camera": "static",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "A squadron of fighter spacecraft in tight formation diving through an asteroid field, dramatic chase sequence, engine glow trails, cinematic action shot, detailed sci-fi",
            "camera": "dolly-in",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Massive capital ship emerging from hyperspace jump, dramatic blue-white tunnel effect dissolving into starfield, cinematic reveal shot, volumetric lighting, epic scale",
            "camera": "dolly-out",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Space station exploding in a massive fireball, debris flying outward, shockwave expanding through space, dramatic wide angle shot, cinematic destruction, volumetric particle effects",
            "camera": "static",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Two fighter spacecraft in a dramatic dogfight, barrel rolls and evasive maneuvers, laser fire crossing paths, cinematic tracking shot, detailed engine glow, space combat",
            "camera": "dolly-right",
            "negative": "blurry, low quality, text, watermark",
        },
    ],

    "lightsaber_duels": [
        {
            "prompt": "Two warriors dueling with glowing energy swords in a dark temple, red and blue light casting dramatic shadows, cinematic close-up, volumetric light beams, epic confrontation",
            "camera": "static",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "A lone warrior practicing energy sword forms at sunset on a cliff edge, flowing robes, dramatic silhouette, cinematic wide shot, golden hour volumetric lighting",
            "camera": "dolly-left",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Intense duel between a hooded figure with a red energy blade and a young hero with blue, sparks flying on contact, rain pouring, dramatic close-up, cinematic lighting",
            "camera": "dolly-in",
            "negative": "blurry, low quality, text, watermark",
        },
    ],

    "planets": [
        {
            "prompt": "Twin sunset over a vast desert landscape with distant moisture farm silhouettes, golden and orange sky, cinematic wide establishing shot, volumetric dust particles, epic sci-fi scene",
            "camera": "jib-up",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Vast frozen tundra planet, ice formations and blowing snow, AT-AT-like walking machines approaching in the distance, cinematic wide shot, cold blue volumetric lighting",
            "camera": "static",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Dense alien forest with massive trees, ancient temple ruins overgrown with vines, mysterious fog, cinematic tracking shot, volumetric god rays through canopy",
            "camera": "dolly-in",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Lava planet surface with rivers of molten rock, industrial facility floating above, dramatic volcanic eruptions, cinematic wide shot, orange and red volumetric lighting",
            "camera": "jib-down",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Cloud city floating above a gas giant planet, elegant art-deco architecture, golden sunset light, landing platforms with spacecraft, cinematic establishing shot, volumetric clouds",
            "camera": "dolly-out",
            "negative": "blurry, low quality, text, watermark",
        },
    ],

    "ships": [
        {
            "prompt": "Massive wedge-shaped warship flying overhead blocking out the sun, immense scale with detailed hull surface, dramatic low angle shot, cinematic lighting, space opera",
            "camera": "jib-up",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Battered smuggler's freighter landing on a dusty desert port, landing gear extending, steam venting, dramatic sunset lighting, cinematic tracking shot, detailed sci-fi",
            "camera": "dolly-right",
            "negative": "blurry, low quality, text, watermark",
        },
        {
            "prompt": "Sleek fighter spacecraft flying low over alien ocean waves, water spray from engine thrust, dramatic close tracking shot, cinematic speed, volumetric mist",
            "camera": "dolly-left",
            "negative": "blurry, low quality, text, watermark",
        },
    ],

    "characters": [
        {
            "prompt": "Hooded mystical warrior meditating in an ancient stone temple, floating rocks around them, ethereal glowing aura, cinematic close-up, volumetric light beams, dramatic atmosphere",
            "camera": "dolly-in",
            "negative": "blurry, low quality, text, watermark, face deformation",
        },
        {
            "prompt": "Armored bounty hunter walking through a smoky cantina, dramatic silhouette, neon lighting reflecting off armor, cinematic noir shot, detailed sci-fi environment",
            "camera": "dolly-out",
            "negative": "blurry, low quality, text, watermark, face deformation",
        },
        {
            "prompt": "Small green wise alien creature sitting in a swamp hut, mystical atmosphere, glowing eyes, dramatic close-up portrait, warm candlelight, cinematic detail",
            "camera": "static",
            "negative": "blurry, low quality, text, watermark",
        },
    ],
}

# Camera LoRA file mapping
CAMERA_LORA_MAP = {
    "static": "models/loras/ltx-2-19b-lora-camera-control-static.safetensors",
    "dolly-in": "models/loras/ltx-2-19b-lora-camera-control-dolly-in.safetensors",
    "dolly-out": "models/loras/ltx-2-19b-lora-camera-control-dolly-out.safetensors",
    "dolly-left": "models/loras/ltx-2-19b-lora-camera-control-dolly-left.safetensors",
    "dolly-right": "models/loras/ltx-2-19b-lora-camera-control-dolly-right.safetensors",
    "jib-up": "models/loras/ltx-2-19b-lora-camera-control-jib-up.safetensors",
    "jib-down": "models/loras/ltx-2-19b-lora-camera-control-jib-down.safetensors",
}


class StarWarsPipeline:
    """Star Wars themed video generation pipeline."""

    def __init__(self, output_dir: str = "outputs/starwars") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.repo_root = REPO_ROOT

    def get_scene_categories(self) -> list[str]:
        """Get available scene categories."""
        return list(SCENE_LIBRARY.keys())

    def get_prompts(self, category: str) -> list[dict]:
        """Get prompts for a specific category."""
        return SCENE_LIBRARY.get(category, [])

    def get_all_prompts(self) -> list[dict]:
        """Get all prompts across all categories."""
        all_prompts = []
        for prompts in SCENE_LIBRARY.values():
            all_prompts.extend(prompts)
        return all_prompts

    def generate_batch_config(
        self,
        categories: list[str] | None = None,
        num_variations: int = 3,
        seed_start: int = 42,
    ) -> list[dict]:
        """Generate batch configuration for Star Wars scenes."""
        if categories is None:
            categories = list(SCENE_LIBRARY.keys())

        configs = []
        seed = seed_start

        for category in categories:
            prompts = self.get_prompts(category)
            for prompt_data in prompts:
                for variation in range(num_variations):
                    configs.append({
                        "prompt": prompt_data["prompt"],
                        "negative_prompt": prompt_data.get("negative", "worst quality, blurry"),
                        "camera": prompt_data.get("camera", "static"),
                        "category": category,
                        "seed": seed + variation,
                        "variation": variation,
                    })
                seed += num_variations

        return configs

    def generate_scene(
        self,
        category: str,
        scene_index: int = 0,
        pipeline_type: str = "distilled",
        num_frames: int = 49,
        height: int = 768,
        width: int = 1280,
        seed: int = 42,
        use_camera_lora: bool = True,
    ) -> dict:
        """Generate a single Star Wars scene."""
        prompts = self.get_prompts(category)
        if not prompts or scene_index >= len(prompts):
            return {"status": "failed", "error": f"Invalid category or scene_index"}

        scene = prompts[scene_index]
        safe_name = f"{category}_{scene_index:02d}_seed{seed}"
        output_path = str(self.output_dir / f"{safe_name}.mp4")

        cmd = [
            sys.executable, str(self.repo_root / "run_optimized.py"),
            "--pipeline", pipeline_type,
            "--prompt", scene["prompt"],
            "--negative-prompt", scene.get("negative", "worst quality, blurry"),
            "--num-frames", str(num_frames),
            "--height", str(height),
            "--width", str(width),
            "--seed", str(seed),
            "--output", output_path,
        ]

        # Add camera LoRA if available
        camera = scene.get("camera", "static")
        if use_camera_lora and camera in CAMERA_LORA_MAP:
            lora_path = str(self.repo_root / CAMERA_LORA_MAP[camera])
            if Path(lora_path).exists() and pipeline_type in ("one-stage",):
                cmd.extend(["--lora", lora_path, "--lora-strength", "0.8"])

        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        t0 = time.time()
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                cwd=str(self.repo_root), env=env, timeout=600,
            )
            duration = time.time() - t0

            if result.returncode == 0:
                return {
                    "status": "success",
                    "output_path": output_path,
                    "duration": duration,
                    "category": category,
                    "seed": seed,
                    "prompt": scene["prompt"],
                }
            else:
                return {
                    "status": "failed",
                    "error": result.stderr[-500:] if result.stderr else "Unknown error",
                    "category": category,
                    "seed": seed,
                }
        except subprocess.TimeoutExpired:
            return {"status": "failed", "error": "Timed out after 600s"}
        except Exception as e:
            return {"status": "failed", "error": str(e)}

    def batch_generate(
        self,
        categories: list[str] | None = None,
        num_per_category: int = 2,
        pipeline_type: str = "distilled",
        num_frames: int = 9,
        height: int = 512,
        width: int = 768,
        seed_start: int = 42,
    ) -> list[dict]:
        """Batch generate Star Wars scenes."""
        if categories is None:
            categories = list(SCENE_LIBRARY.keys())

        results = []
        for category in categories:
            prompts = self.get_prompts(category)
            for i in range(min(num_per_category, len(prompts))):
                result = self.generate_scene(
                    category=category,
                    scene_index=i,
                    pipeline_type=pipeline_type,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    seed=seed_start + i,
                )
                results.append(result)

        return results
