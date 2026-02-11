# LTX-2 Master Plan: End-to-End Automation, Testing & Web UI

**Status: IN PROGRESS | GPU: RTX 5090 (32GB) | OS: Windows 11**

---

## Architecture Overview

```
ltx-2/
├── tests/                    # TDD Test Suite
│   ├── conftest.py           # Shared fixtures & GPU detection
│   ├── test_environment.py   # Environment validation tests
│   ├── test_models.py        # Model loading & integrity tests
│   ├── test_inference.py     # End-to-end inference tests
│   ├── test_batch.py         # Batch processing tests
│   ├── test_lora_manager.py  # LoRA download & management tests
│   ├── test_web_ui.py        # Web UI integration tests
│   └── test_starwars.py      # Star Wars pipeline tests
├── web_ui/                   # Gradio Web Interface
│   ├── app.py                # Main Gradio application
│   ├── components/           # UI components
│   └── static/               # Static assets
├── lora_manager/             # LoRA Management System
│   ├── __init__.py
│   ├── civitai.py            # CivitAI API client
│   ├── huggingface.py        # HuggingFace downloader
│   ├── registry.py           # Local LoRA registry
│   └── manager.py            # Unified LoRA manager
├── batch/                    # Batch Processing
│   ├── __init__.py
│   ├── queue.py              # Job queue manager
│   ├── processor.py          # Batch video processor
│   └── presets.py            # Preset configurations
├── pipelines/                # Content Pipelines
│   ├── __init__.py
│   ├── starwars.py           # Star Wars content pipeline
│   └── base.py               # Base pipeline abstraction
├── notebooks/                # Jupyter Notebooks
│   ├── 01_quickstart.ipynb   # Interactive quickstart
│   ├── 02_prompt_lab.ipynb   # Prompt experimentation
│   ├── 03_batch_gen.ipynb    # Batch generation
│   └── 04_starwars.ipynb     # Star Wars pipeline
├── run_optimized.py          # Core inference (existing)
├── validate_setup.py         # Environment validator (existing)
└── pytest.ini                # Test configuration
```

---

## Phase 1: Test Framework & TDD (This Sprint)

### Tests Written FIRST, Then Implementation

1. **Environment Tests** — Validate GPU, CUDA, packages, models
2. **Model Tests** — Load/unload models, VRAM tracking
3. **Inference Tests** — Smoke test with tiny resolution
4. **Failure & Fallback Tests** — Simulate missing models, OOM, bad prompts
5. **Integration Tests** — Full pipeline end-to-end

### Test Categories
- `@pytest.mark.unit` — Fast, no GPU needed
- `@pytest.mark.gpu` — Requires CUDA GPU
- `@pytest.mark.slow` — Full inference (>30s)
- `@pytest.mark.e2e` — End-to-end pipeline

---

## Phase 2: Web UI (Gradio)

### Why Gradio?
- In-process CUDA access (no IPC overhead)
- Built-in queue, progress bars, file upload/download
- Zero web dev — Python only
- Shares over LAN or public URL

### Features
- Pipeline selector (distilled/two-stage/one-stage/ic-lora/keyframe)
- LoRA browser with drag-and-drop
- Batch queue with progress tracking
- Gallery view of generated videos
- Real-time VRAM monitoring
- Prompt templates & presets
- CivitAI LoRA search & download

---

## Phase 3: LoRA Management

### Sources
1. **HuggingFace** (Lightricks/LTX-2) — Official LoRAs
2. **CivitAI** — Community LoRAs (API at civitai.com/api/v1)
3. **Local** — User's own trained LoRAs

### Features
- Search & download from CivitAI API
- Auto-detect compatibility (LTX-2 base model)
- Preview images & metadata
- Apply multiple LoRAs with strength control
- Favorites & tags

---

## Phase 4: Star Wars Content Pipeline

### End-to-End Pipeline
1. Curated prompt library (scenes, characters, ships)
2. Camera control LoRAs (dolly, jib, static)
3. Batch generation with seed variation
4. Multi-scene video assembly
5. Automated quality checks

### Prompt Categories
- Space battles (Star Destroyers, X-Wings)
- Lightsaber duels (volumetric lighting)
- Planet surfaces (Tatooine, Hoth, Endor)
- Character close-ups (cinematic)
- Ship interiors (cockpits, bridges)

---

## Phase 5: Jupyter Notebooks

### Local VSCode (RECOMMENDED)
- Full RTX 5090 access
- Interactive cells with immediate feedback
- Inline video preview

### Google Colab (ALTERNATIVE)
- Colab local runtime connects to local GPU
- Requires Docker (Linux) — limited on Windows
- Better: Use Colab with T4/A100 for sharing

---

## Phase 6: Automation & CI

- `pytest` runs on every code change
- Pre-commit hooks for code quality
- Incremental test runs (only test what changed)
- VRAM leak detection
- Performance regression tracking

---

## Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Testing | pytest + pytest-xdist | Parallel tests, fixtures |
| Web UI | Gradio 5.x | In-process GPU, built-in queue |
| LoRA API | CivitAI REST API | Largest LoRA repository |
| Notebooks | Jupyter in VSCode | Local GPU, inline output |
| Batch | asyncio + queue | Non-blocking, cancelable |
| Video | ffmpeg | Assembly, format conversion |

---

## RTX 5090 Optimization Notes

- FP8 transformer: 19GB vs 38GB VRAM
- 8-bit Gemma: saves 8GB
- Gradient estimation: 25 steps vs 40
- `expandable_segments:True` — reduces fragmentation
- `torch.compile` for Blackwell tensor cores
- Aggressive memory cleanup between stages
- CUDA 12.8 nightly for Blackwell support
