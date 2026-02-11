"""
LTX-2 Video Generation Web UI — Gradio Application
====================================================
Full-featured web interface for LTX-2 video generation with:
- Pipeline selection (distilled/two-stage/one-stage/ic-lora/keyframe)
- LoRA browser & management
- CivitAI search & download
- Batch processing queue
- Star Wars content pipeline
- Real-time VRAM monitoring
- Preset configurations
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# Ensure repo root is importable
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

try:
    import gradio as gr
    HAS_GRADIO = True
except ImportError:
    gr = None  # type: ignore
    HAS_GRADIO = False

from batch import BatchJob, BatchProcessor
from batch.presets import PRESETS, list_presets
from lora_manager import LoRAManager
from lora_manager.civitai import CivitAIClient
from lora_manager.huggingface import HuggingFaceClient
from pipelines.starwars import StarWarsPipeline, SCENE_LIBRARY

# ── Constants ────────────────────────────────────────────────────────────────
PIPELINE_CHOICES = ["distilled", "two-stage", "one-stage", "ic-lora", "keyframe"]
OUTPUTS_DIR = REPO_ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# ── Shared State ─────────────────────────────────────────────────────────────
lora_manager = LoRAManager(loras_dir=str(REPO_ROOT / "models" / "loras"))
hf_client = HuggingFaceClient(loras_dir=str(REPO_ROOT / "models" / "loras"))
civitai_client = CivitAIClient()
batch_processor = BatchProcessor(output_dir=str(OUTPUTS_DIR / "batch"), repo_root=str(REPO_ROOT))
starwars_pipeline = StarWarsPipeline(output_dir=str(OUTPUTS_DIR / "starwars"))


def load_presets() -> list[dict]:
    """Load preset configurations for the UI."""
    presets = []
    for name, config in PRESETS.items():
        presets.append({"name": name, **config})
    # Add Star Wars themed presets
    presets.append({
        "name": "Star Wars - Space Battle",
        "pipeline": "distilled",
        "num_frames": 49,
        "height": 768,
        "width": 1280,
        "description": "Epic Star Wars space battles",
        "prompt_template": "Epic space battle, laser fire, explosions, cinematic, volumetric lighting",
    })
    return presets


# ═══════════════════════════════════════════════════════════════════════════════
# GENERATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_video(
    prompt: str,
    negative_prompt: str,
    pipeline: str,
    num_frames: int,
    height: int,
    width: int,
    seed: int,
    selected_loras: list[str] | None,
    lora_strength: float,
    progress=None,
) -> tuple[str | None, str]:
    """Generate a single video."""
    if progress is None and HAS_GRADIO:
        progress = gr.Progress()
    if not prompt.strip():
        return None, "Error: Please enter a prompt."

    if progress:
        progress(0, desc="Starting generation...")

    timestamp = int(time.time())
    safe_prompt = "".join(c if c.isalnum() or c in " _-" else "" for c in prompt)[:40].strip().replace(" ", "_")
    output_path = str(OUTPUTS_DIR / f"{timestamp}_{safe_prompt}.mp4")

    cmd = [
        sys.executable, str(REPO_ROOT / "run_optimized.py"),
        "--pipeline", pipeline,
        "--prompt", prompt,
        "--negative-prompt", negative_prompt,
        "--num-frames", str(int(num_frames)),
        "--height", str(int(height)),
        "--width", str(int(width)),
        "--seed", str(int(seed)),
        "--output", output_path,
    ]

    # Add LoRAs
    if selected_loras:
        for lora_path in selected_loras:
            if Path(lora_path).exists():
                cmd.extend(["--lora", lora_path, "--lora-strength", str(lora_strength)])

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if progress:
        progress(0.1, desc="Loading models...")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd=str(REPO_ROOT), env=env, timeout=600,
        )

        if result.returncode == 0 and Path(output_path).exists():
            if progress:
                progress(1.0, desc="Done!")
            return output_path, f"✅ Video saved to {output_path}"
        else:
            error = result.stderr[-300:] if result.stderr else "Unknown error"
            return None, f"❌ Generation failed:\n{error}"

    except subprocess.TimeoutExpired:
        return None, "❌ Generation timed out (>600s)"
    except Exception as e:
        return None, f"❌ Error: {str(e)}"


def get_gpu_info() -> str:
    """Get current GPU information."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            used = torch.cuda.memory_allocated(0) / 1e9
            free = total - used
            return f"🖥️ {name} | {free:.1f}GB free / {total:.1f}GB total"
        return "⚠️ No CUDA GPU detected"
    except Exception:
        return "⚠️ Could not query GPU"


def get_lora_choices() -> list[tuple[str, str]]:
    """Get available LoRAs as (display_name, path) tuples."""
    loras = lora_manager.list_local()
    return [(f"{l['name']} ({l['size_mb']}MB) [{l['category']}]", l['path']) for l in loras]


def apply_preset(preset_name: str) -> tuple:
    """Apply a preset configuration."""
    preset = PRESETS.get(preset_name)
    if not preset:
        return gr.update(), gr.update(), gr.update(), gr.update()
    return (
        preset.get("pipeline", "distilled"),
        preset.get("num_frames", 25),
        preset.get("height", 512),
        preset.get("width", 768),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# CIVITAI FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def search_civitai(query: str) -> str:
    """Search CivitAI for LoRAs."""
    if not query.strip():
        return "Enter a search query."
    try:
        results = civitai_client.search_loras(query=query, limit=10)
        if not results:
            return "No results found."

        lines = [f"Found {len(results)} LoRAs:\n"]
        for r in results:
            lines.append(
                f"📦 **{r['name']}** (ID: {r['id']})\n"
                f"   Base: {r['base_model']} | Downloads: {r['downloads']} | "
                f"Size: {r['file_size_mb']}MB\n"
                f"   Version: {r['version_name']} (vid={r['version_id']})\n"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"Error searching CivitAI: {str(e)}"


def download_civitai_lora(version_id: str, progress=None) -> str:
    """Download a LoRA from CivitAI."""
    if progress is None and HAS_GRADIO:
        progress = gr.Progress()
    try:
        vid = int(version_id.strip())
    except (ValueError, AttributeError):
        return "Enter a valid version ID (number)."

    if progress:
        progress(0, desc="Downloading from CivitAI...")

    def progress_cb(pct):
        progress(pct, desc=f"Downloading: {pct*100:.0f}%")

    try:
        path = civitai_client.download_lora(
            model_version_id=vid,
            output_dir=str(REPO_ROOT / "models" / "loras"),
            progress_callback=progress_cb,
        )
        return f"✅ Downloaded to: {path}"
    except Exception as e:
        return f"❌ Download failed: {str(e)}"


# ═══════════════════════════════════════════════════════════════════════════════
# BATCH FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def add_batch_job(prompt, pipeline, num_frames, height, width, seed) -> str:
    """Add a job to the batch queue."""
    try:
        job = BatchJob(
            prompt=prompt,
            pipeline=pipeline,
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
            seed=int(seed),
        )
        batch_processor.add_job(job)
        status = batch_processor.get_status()
        return f"✅ Job added (ID: {job.id}). Queue: {status['pending']} pending, {status['completed']} completed."
    except Exception as e:
        return f"❌ Error: {str(e)}"


def run_batch(progress=None) -> str:
    """Run all pending batch jobs."""
    if progress is None and HAS_GRADIO:
        progress = gr.Progress()
    status = batch_processor.get_status()
    if status["pending"] == 0:
        return "No pending jobs in queue."

    def callback(i, total, job, state):
        progress((i + 1) / total, desc=f"Job {i+1}/{total}: {state}")

    results = batch_processor.run_all(callback=callback)
    succeeded = sum(1 for r in results if r.status == "completed")
    failed = sum(1 for r in results if r.status == "failed")

    batch_processor.save_results()

    return f"Batch complete: {succeeded} succeeded, {failed} failed out of {len(results)} jobs."


def get_batch_status() -> str:
    """Get current batch queue status."""
    status = batch_processor.get_status()
    lines = [
        f"📊 **Batch Queue Status**",
        f"Total: {status['total']} | Pending: {status['pending']} | "
        f"Running: {status['running']} | Completed: {status['completed']} | "
        f"Failed: {status['failed']}",
    ]
    if batch_processor.queue:
        lines.append("\n**Jobs:**")
        for job in batch_processor.queue[-10:]:  # Last 10
            emoji = {"pending": "⏳", "running": "🔄", "completed": "✅", "failed": "❌", "cancelled": "🚫"}.get(job.status, "❓")
            duration = f" ({job.duration:.0f}s)" if job.duration else ""
            lines.append(f"{emoji} [{job.id}] {job.prompt[:50]}... — {job.status}{duration}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# STAR WARS FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def get_starwars_categories() -> list[str]:
    return starwars_pipeline.get_scene_categories()


def get_starwars_prompts(category: str) -> str:
    prompts = starwars_pipeline.get_prompts(category)
    if not prompts:
        return "No prompts found."
    lines = []
    for i, p in enumerate(prompts):
        lines.append(f"**Scene {i+1}** (Camera: {p['camera']})\n{p['prompt']}\n")
    return "\n".join(lines)


def generate_starwars_scene(
    category: str, scene_index: int, pipeline_type: str,
    num_frames: int, height: int, width: int, seed: int,
    progress=None,
) -> tuple[str | None, str]:
    """Generate a Star Wars scene."""
    if progress is None and HAS_GRADIO:
        progress = gr.Progress()
    if progress:
        progress(0, desc=f"Generating {category} scene {scene_index}...")
    result = starwars_pipeline.generate_scene(
        category=category,
        scene_index=int(scene_index),
        pipeline_type=pipeline_type,
        num_frames=int(num_frames),
        height=int(height),
        width=int(width),
        seed=int(seed),
    )
    if result["status"] == "success":
        return result["output_path"], f"✅ Generated in {result['duration']:.0f}s: {result['output_path']}"
    else:
        return None, f"❌ Failed: {result.get('error', 'Unknown error')}"


# ═══════════════════════════════════════════════════════════════════════════════
# GALLERY
# ═══════════════════════════════════════════════════════════════════════════════

def get_gallery_videos() -> list[str]:
    """Get all generated videos for the gallery."""
    videos = []
    for pattern in ["*.mp4", "**/*.mp4"]:
        for f in sorted(OUTPUTS_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True):
            videos.append(str(f))
    return videos[:50]  # Last 50


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD UI
# ═══════════════════════════════════════════════════════════════════════════════

def create_app():
    """Create the Gradio application."""
    if not HAS_GRADIO:
        raise ImportError("Gradio not installed. Install with: uv pip install gradio")

    with gr.Blocks(
        title="LTX-2 Video Studio",
    ) as app:

        gr.Markdown("# 🎬 LTX-2 Video Studio\nPowered by RTX 5090 | FP8 Transformer | Gradient Estimation")

        with gr.Row():
            gpu_display = gr.Textbox(
                label="GPU Status", value=get_gpu_info(), interactive=False, scale=3,
            )
            refresh_gpu = gr.Button("🔄 Refresh", scale=1)
            refresh_gpu.click(fn=get_gpu_info, outputs=gpu_display)

        # ── Tab: Generate ────────────────────────────────────────────────
        with gr.Tab("🎥 Generate"):
            with gr.Row():
                with gr.Column(scale=2):
                    prompt = gr.Textbox(
                        label="Prompt",
                        placeholder="A majestic cat sitting on a windowsill, golden hour sunlight, cinematic",
                        lines=3,
                    )
                    negative_prompt = gr.Textbox(
                        label="Negative Prompt",
                        value="worst quality, blurry, distorted",
                        lines=1,
                    )

                with gr.Column(scale=1):
                    preset_dropdown = gr.Dropdown(
                        label="Preset",
                        choices=list(PRESETS.keys()),
                        value="quick_test",
                    )
                    apply_preset_btn = gr.Button("Apply Preset")

            with gr.Row():
                pipeline = gr.Dropdown(label="Pipeline", choices=PIPELINE_CHOICES, value="distilled")
                num_frames = gr.Slider(label="Frames", minimum=1, maximum=241, step=8, value=9)
                height = gr.Slider(label="Height", minimum=256, maximum=2048, step=64, value=512)
                width = gr.Slider(label="Width", minimum=256, maximum=2048, step=64, value=768)
                seed = gr.Number(label="Seed", value=42, precision=0)

            with gr.Row():
                lora_choices = gr.CheckboxGroup(
                    label="LoRAs",
                    choices=get_lora_choices(),
                    value=[],
                )
                lora_strength = gr.Slider(label="LoRA Strength", minimum=0, maximum=2, step=0.1, value=0.8)

            generate_btn = gr.Button("🚀 Generate Video", variant="primary", size="lg")
            output_video = gr.Video(label="Generated Video")
            output_status = gr.Textbox(label="Status", interactive=False)

            generate_btn.click(
                fn=generate_video,
                inputs=[prompt, negative_prompt, pipeline, num_frames, height, width, seed, lora_choices, lora_strength],
                outputs=[output_video, output_status],
            )

            apply_preset_btn.click(
                fn=apply_preset,
                inputs=[preset_dropdown],
                outputs=[pipeline, num_frames, height, width],
            )

        # ── Tab: Star Wars ───────────────────────────────────────────────
        with gr.Tab("⚔️ Star Wars"):
            gr.Markdown("## Star Wars Scene Generator\nCurated prompts with camera control")
            
            with gr.Row():
                sw_category = gr.Dropdown(
                    label="Scene Category",
                    choices=get_starwars_categories(),
                    value="space_battles",
                )
                sw_scene_idx = gr.Number(label="Scene Index", value=0, precision=0)
                sw_pipeline = gr.Dropdown(label="Pipeline", choices=PIPELINE_CHOICES, value="distilled")

            with gr.Row():
                sw_frames = gr.Slider(label="Frames", minimum=9, maximum=121, step=8, value=49)
                sw_height = gr.Slider(label="Height", minimum=256, maximum=2048, step=64, value=768)
                sw_width = gr.Slider(label="Width", minimum=256, maximum=2048, step=64, value=1280)
                sw_seed = gr.Number(label="Seed", value=42, precision=0)

            sw_prompts_display = gr.Markdown(label="Available Scenes")
            sw_category.change(fn=get_starwars_prompts, inputs=[sw_category], outputs=[sw_prompts_display])

            sw_generate_btn = gr.Button("🚀 Generate Star Wars Scene", variant="primary")
            sw_video = gr.Video(label="Generated Scene")
            sw_status = gr.Textbox(label="Status", interactive=False)

            sw_generate_btn.click(
                fn=generate_starwars_scene,
                inputs=[sw_category, sw_scene_idx, sw_pipeline, sw_frames, sw_height, sw_width, sw_seed],
                outputs=[sw_video, sw_status],
            )

        # ── Tab: Batch ───────────────────────────────────────────────────
        with gr.Tab("📦 Batch Processing"):
            gr.Markdown("## Batch Video Generation\nQueue multiple prompts and process sequentially")
            
            with gr.Row():
                with gr.Column():
                    batch_prompt = gr.Textbox(label="Prompt", lines=2)
                    with gr.Row():
                        batch_pipeline = gr.Dropdown(label="Pipeline", choices=PIPELINE_CHOICES, value="distilled")
                        batch_frames = gr.Slider(label="Frames", minimum=1, maximum=121, step=8, value=9)
                    with gr.Row():
                        batch_height = gr.Slider(label="H", minimum=256, maximum=2048, step=64, value=512)
                        batch_width = gr.Slider(label="W", minimum=256, maximum=2048, step=64, value=768)
                        batch_seed = gr.Number(label="Seed", value=42, precision=0)
                    add_job_btn = gr.Button("➕ Add to Queue")
                    add_status = gr.Textbox(label="", interactive=False)
                    
                with gr.Column():
                    batch_status_display = gr.Markdown(value=get_batch_status())
                    refresh_queue_btn = gr.Button("🔄 Refresh Queue")
                    run_batch_btn = gr.Button("▶️ Run All Pending", variant="primary")
                    batch_result = gr.Textbox(label="Batch Result", interactive=False)

            add_job_btn.click(
                fn=add_batch_job,
                inputs=[batch_prompt, batch_pipeline, batch_frames, batch_height, batch_width, batch_seed],
                outputs=[add_status],
            )
            refresh_queue_btn.click(fn=get_batch_status, outputs=[batch_status_display])
            run_batch_btn.click(fn=run_batch, outputs=[batch_result])

        # ── Tab: LoRA Manager ────────────────────────────────────────────
        with gr.Tab("🔧 LoRA Manager"):
            gr.Markdown("## LoRA Management\nBrowse, search, and download LoRAs")
            
            with gr.Tab("Local LoRAs"):
                local_loras_display = gr.Dataframe(
                    headers=["Name", "Category", "Size (MB)", "Path"],
                    value=[[l["name"], l["category"], l["size_mb"], l["path"]] for l in lora_manager.list_local()],
                    label="Installed LoRAs",
                )

            with gr.Tab("HuggingFace"):
                hf_loras_display = gr.Dataframe(
                    headers=["Name", "Category", "Downloaded", "Filename"],
                    value=[[l["name"], l["category"], "✅" if l["downloaded"] else "❌", l["filename"]] 
                           for l in hf_client.list_official_loras()],
                    label="Official LTX-2 LoRAs",
                )

            with gr.Tab("CivitAI"):
                gr.Markdown("Search and download community LoRAs from CivitAI")
                with gr.Row():
                    civitai_query = gr.Textbox(label="Search Query", placeholder="LTX video")
                    civitai_search_btn = gr.Button("🔍 Search")
                civitai_results = gr.Markdown(label="Results")
                
                with gr.Row():
                    civitai_version_id = gr.Textbox(label="Version ID to download")
                    civitai_download_btn = gr.Button("⬇️ Download")
                civitai_download_status = gr.Textbox(label="Download Status", interactive=False)
                
                civitai_search_btn.click(fn=search_civitai, inputs=[civitai_query], outputs=[civitai_results])
                civitai_download_btn.click(fn=download_civitai_lora, inputs=[civitai_version_id], outputs=[civitai_download_status])

        # ── Tab: Gallery ─────────────────────────────────────────────────
        with gr.Tab("🖼️ Gallery"):
            gr.Markdown("## Generated Videos")
            gallery_refresh = gr.Button("🔄 Refresh Gallery")
            gallery = gr.Gallery(
                label="Generated Videos",
                columns=3,
                height="auto",
            )
            # Gallery will show video thumbnails

    return app


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if not HAS_GRADIO:
        print("Gradio not installed. Install with: uv pip install gradio")
        sys.exit(1)
    app = create_app()
    app.queue()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="blue"),
    )


if __name__ == "__main__":
    main()
