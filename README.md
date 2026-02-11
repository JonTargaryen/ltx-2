# LTX-2

[![Website](https://img.shields.io/badge/Website-LTX-181717?logo=google-chrome)](https://ltx.io)
[![Model](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/Lightricks/LTX-2)
[![Demo](https://img.shields.io/badge/Demo-Try%20Now-brightgreen?logo=vercel)](https://app.ltx.studio/ltx-2-playground/i2v)
[![Paper](https://img.shields.io/badge/Paper-PDF-EC1C24?logo=adobeacrobatreader&logoColor=white)](https://arxiv.org/abs/2601.03233)
[![Discord](https://img.shields.io/badge/Join-Discord-5865F2?logo=discord)](https://discord.gg/ltxplatform)

**LTX-2** is the first DiT-based audio-video foundation model that contains all core capabilities of modern video generation in one model: synchronized audio and video, high fidelity, multiple performance modes, production-ready outputs, API access, and open access.

<div align="center">
  <video src="https://github.com/user-attachments/assets/4414adc0-086c-43de-b367-9362eeb20228" width="70%" poster=""> </video>
</div>

## Table of Contents

- [🚀 Quick Start](#-quick-start)
- [📦 Project Structure](#-project-structure)
- [🎬 Available Pipelines](#-available-pipelines)
- [✍️ Prompting](#️-prompting)
- [🔌 ComfyUI Integration](#-comfyui-integration)
- [📚 Documentation](#-documentation)
- [⚡️ Management Script](#️-management-script)

## 🚀 Quick Start

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Lightricks/LTX-2.git
    cd LTX-2
    ```

2.  **Set up the environment and download models:**
    ```powershell
    # This will set up the environment, install dependencies, and download all necessary models.
    .\manage.ps1 setup
    .\manage.ps1 download_models
    ```

3.  **Generate your first video:**
    ```powershell
    python run_optimized.py `
      --pipeline distilled `
      --prompt "A majestic cat sitting on a windowsill, golden hour sunlight, cinematic" `
      --num-frames 9 `
      --height 512 `
      --width 768 `
      --seed 42
    ```

## 📦 Project Structure

This repository is organized as a monorepo with three main packages:

-   **[ltx-core](packages/ltx-core/)**: Core model implementation, inference stack, and utilities.
-   **[ltx-pipelines](packages/ltx-pipelines/)**: High-level pipeline implementations for text-to-video, image-to-video, and other generation modes.
-   **[ltx-trainer](packages/ltx-trainer/)**: Training and fine-tuning tools for LoRA, full fine-tuning, and IC-LoRA.

Each package has its own README and documentation.

## 🎬 Available Pipelines

-   **[TI2VidTwoStagesPipeline](packages/ltx-pipelines/src/ltx_pipelines/ti2vid_two_stages.py)** - Production-quality text/image-to-video with 2x upsampling (recommended).
-   **[TI2VidOneStagePipeline](packages/ltx-pipelines/src/ltx_pipelines/ti2vid_one_stage.py)** - Single-stage generation for quick prototyping.
-   **[DistilledPipeline](packages/ltx-pipelines/src/ltx_pipelines/distilled.py)** - Fastest inference with 8 predefined sigmas.
-   **[ICLoraPipeline](packages/ltx-pipelines/src/ltx_pipelines/ic_lora.py)** - Video-to-video and image-to-video transformations.
-   **[KeyframeInterpolationPipeline](packages/ltx-pipelines/src/ltx_pipelines/keyframe_interpolation.py)** - Interpolate between keyframe images.

## ✍️ Prompting

When writing prompts, focus on detailed, chronological descriptions of actions and scenes. Include specific movements, appearances, camera angles, and environmental details - all in a single flowing paragraph. For more guidance, please refer to the [prompting guide](https://ltx.video/blog/how-to-prompt-for-ltx-2).

## 🔌 ComfyUI Integration

To use our model with ComfyUI, please follow the instructions at [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo/).

## 📚 Documentation

Each package includes comprehensive documentation:

-   **[LTX-Core README](packages/ltx-core/README.md)** - Core model implementation, inference stack, and utilities.
-   **[LTX-Pipelines README](packages/ltx-pipelines/README.md)** - High-level pipeline implementations and usage guides.
-   **[LTX-Trainer README](packages/ltx-trainer/README.md)** - Training and fine-tuning documentation with detailed guides.

## ⚡️ Management Script

This project includes a PowerShell script `manage.ps1` to simplify environment setup and management.

**Available Commands:**

-   `.\manage.ps1 setup`: Sets up the Python environment and installs all required packages.
-   `.\manage.ps1 fix_cuda`: Reinstalls PyTorch with CUDA support.
-   `.\manage.ps1 download_models`: Downloads the main LTX-2 models.
-   `.\manage.ps1 download_loras`: Downloads optional LoRAs for camera control and image conditioning.
-   `.\manage.ps1 test`: Runs the test suite.
-   `.\manage.ps1 launch_ui`: Launches the Gradio web UI.
