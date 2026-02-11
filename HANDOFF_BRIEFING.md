# HANDOFF BRIEFING: Claude Sonnet 4.5

**Date**: 2026-02-11
**Project**: LTX-2 Local Video Generation Pipeline
**Hardware**: RTX 5090 (32.6 GB VRAM, Blackwell SM120), 64 GB DDR5, Windows 11
**Status**: Core inference WORKING. Next phase: web UI / batch / automation layer.

---

## EXECUTIVE SUMMARY

The user has a working LTX-2 19B-parameter video generation pipeline running locally on an RTX 5090. Two successful video generations have been completed (`outputs/output.mp4`, `outputs/cat.mp4`). All models are downloaded. All 5 pipeline modes work. The user's long-term vision is an **autonomous cinematic pipeline**: LLM → FLUX image → LTX-2 video → frame extract → context loop → self-healing quality gates. They shared an architectural HTML document (Gemini-generated) describing this vision in detail.

The user now asked for a **comprehensive comparison of web UI and interface options** for this pipeline. This briefing covers that research plus the full project state so you can take action.

---

## WHAT THE USER WANTS RIGHT NOW

A decision and implementation plan for:
1. **Gradio** as a web UI for local GPU inference
2. **Jupyter notebooks** with local CUDA GPU in VS Code
3. **Google Colab** with local GPU connection
4. **Alternative web UIs** (Streamlit, NiceGUI, Panel, Mesop)
5. **Batch processing patterns** for queue-managed video generation

Below is the research. After the research section, you'll find the full project state.

---

## 1. GRADIO FOR LOCAL GPU INFERENCE

### Verdict: BEST OPTION for this project

**Yes, Gradio works perfectly for local GPU inference on Windows with RTX 5090.** It runs in-process — your Python code calls PyTorch/CUDA directly, and Gradio just wraps it in a web UI.

### How It Works
- Gradio creates a FastAPI server with a web frontend
- Your inference function runs in the same Python process with full CUDA access
- No serialization overhead — tensors stay on GPU
- Built-in queuing system handles concurrent requests automatically
- Server-Sent Events (SSE) for real-time progress updates (no timeouts)

### Key Features for Video Gen
- **Built-in queue**: `app.queue()` — handles multiple requests, shows ETA
- **Concurrency control**: `default_concurrency_limit=1` prevents OOM from parallel GPU calls
- **Progress bars**: `gr.Progress()` integrates with your denoising loop
- **Video output**: Native `gr.Video()` component for playback
- **Batch support**: Can accept `batch=True` with `max_batch_size` for throughput
- **File handling**: Image/video upload for conditioning inputs

### Architecture for LTX-2
```python
import gradio as gr
# Model loads ONCE at startup, stays in VRAM
pipeline = load_pipeline(...)  # Your existing run_optimized.py logic

def generate(prompt, num_frames, height, width, seed, pipeline_type, progress=gr.Progress()):
    progress(0, desc="Generating...")
    video_path = run_inference(pipeline, prompt, ...)
    return video_path

demo = gr.Interface(
    fn=generate,
    inputs=[gr.Textbox(label="Prompt"), gr.Slider(9, 121, step=8, value=25), ...],
    outputs=gr.Video(),
)
demo.queue(default_concurrency_limit=1)  # One GPU job at a time
demo.launch(server_name="0.0.0.0", server_port=7860)
```

### Pros
- Zero web dev knowledge needed
- Model stays loaded in VRAM between requests (fast iteration)
- Built-in queue prevents OOM
- Real-time progress streaming
- Can share over network (LAN or public via `share=True`)
- HuggingFace ecosystem integration
- Extremely well-documented for ML workloads

### Cons
- UI customization is limited vs raw HTML/JS
- Can't easily build complex multi-page dashboards
- State management is session-based (no persistent user accounts)

### RTX 5090 Specific
- Set `default_concurrency_limit=1` — video gen uses 20-26GB VRAM, can't parallelize
- Model loading at startup takes ~30-60s, then subsequent generations are fast
- Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

---

## 2. JUPYTER NOTEBOOKS WITH LOCAL CUDA GPU IN VS CODE

### Verdict: GREAT for development/prototyping, NOT for production UI

**Yes, Jupyter notebooks in VS Code fully access the local RTX 5090 CUDA GPU.** The notebook kernel runs as a normal Python process with full CUDA access. No special configuration needed beyond having the right PyTorch installed in the kernel's environment.

### Setup Steps for This Project
1. Install VS Code Jupyter extension (likely already installed)
2. Select kernel: `.venv` interpreter (the one with CUDA PyTorch nightly)
3. Run cells — `torch.cuda.is_available()` returns True
4. Import `ltx_core`, `ltx_pipelines` directly
5. Call the same inference functions from `run_optimized.py`

### What Works Well
- Interactive exploration of parameters (slider widgets via `ipywidgets`)
- Visualize intermediate results (frames, latents)
- Cell-by-cell execution for debugging
- Keep model loaded in kernel memory between cells
- Rich output: inline video, plots, images

### What Doesn't Work
- Not a sharable "app" — just a dev tool
- No queue management
- No concurrent access
- Cells can interfere with each other's GPU state
- Long-running cells block the notebook

### Recommendation
Use Jupyter for:
- Experimenting with prompts and parameters
- Debugging pipeline issues
- Benchmarking VRAM usage
- One-off generations during development

Don't use for:
- Production video generation
- Batch processing
- Sharing with others

---

## 3. GOOGLE COLAB WITH LOCAL GPU

### Verdict: POSSIBLE but NOT RECOMMENDED

**Google Colab has a "local runtime" feature** that connects to a Jupyter server running on your machine. However, there are significant caveats:

### How It Works
- You run a Jupyter server locally (or use Google's Docker image)
- Colab connects to `localhost:9000` via browser
- Code executes on YOUR machine using YOUR GPU
- Colab provides only the UI/notebook interface

### Limitations
1. **Not designed for Windows**: The Docker image (`us-docker.pkg.dev/colab-images/public/runtime`) is `linux/amd64` only. On Windows, you'd need WSL2 + Docker + NVIDIA Container Toolkit — adds complexity
2. **GPU support tested only on T4, L4, A100**: RTX 5090 (Blackwell) is untested/unvalidated
3. **No GPU acceleration guarantee**: Google's own documentation previously allowed local GPU, then changed policy. Current status is ambiguous — the local runtime uses your hardware, but some GPU features may not work through the Docker layer
4. **Security risk**: Colab frontend can execute arbitrary code on your local machine
5. **Session fragility**: If you close the browser, you may lose the session
6. **No terminal access**: Without Colab Pro, can't open a terminal from Colab UI
7. **No advantage over VS Code Jupyter**: Same kernel, worse integration, more setup

### When It Makes Sense
- If you need Colab's collaboration features (sharing notebooks)
- If you want Colab's pre-built UI but want local GPU power
- Never, honestly — VS Code Jupyter gives you everything Colab does plus better integration

### Recommendation: Skip this entirely. VS Code Jupyter is strictly superior for local GPU work.

---

## 4. ALTERNATIVE WEB UIs

### Streamlit
**Good for dashboards, mediocre for GPU inference apps.**

- Reruns entire script on every widget interaction (problematic for keeping models in VRAM)
- No built-in queue — need external solutions (Celery, Redis)
- Better for data visualization than inference control
- Can work with `st.cache_resource` to keep models loaded, but it's hacky
- UI is prettier out-of-the-box than Gradio for simple cases

**Verdict**: Worse than Gradio for this use case. The rerun model is fundamentally incompatible with stateful GPU inference.

### NiceGUI
**Most flexible UI, steeper learning curve.**

- Full HTML/JS/CSS control
- Proper state management
- Can build complex multi-page apps
- Runs as an async FastAPI app
- Good for building a "control panel" for your pipeline

**Verdict**: Good if you want a polished, custom UI. Overkill for "type prompt, get video." Consider later for the full automated pipeline dashboard.

### Panel (HoloViz)
**Data science focused, similar to Streamlit.**

- Better state management than Streamlit
- Good Jupyter integration
- Less ML community adoption
- Can serve as a web app

**Verdict**: Niche. No advantage over Gradio for this use case.

### Mesop (Google)
**Designed for high-concurrency apps.**

- Still relatively new
- Less community support
- Good for multi-user apps but overkill for single-user local inference

**Verdict**: Skip.

### ComfyUI
**The elephant in the room — purpose-built for exactly this.**

The user's Gemini architecture doc extensively references ComfyUI. It's a node-based visual workflow editor specifically for diffusion pipelines. LTX-2 has official ComfyUI nodes.

**Pros**: Visual workflow, node reuse, massive community, self-healing loops, API JSON export for headless batch runs.
**Cons**: Separate ecosystem, spaghetti workflows, its own dependency hell, Python 3.12 compatibility issues.

**Verdict**: This is the long-term answer for the full autonomous pipeline, but it's a separate project. For immediate LTX-2 inference with a nice UI, Gradio is faster to set up.

---

## 5. BATCH PROCESSING PATTERNS

### For Windows + Single RTX 5090

**Key constraint**: Only ONE video can generate at a time (fills 20-26GB of 32GB VRAM). Batch = sequential queue, not parallel.

### Pattern 1: Simple Queue (Best for Starting)
```python
import json
from pathlib import Path
from collections import deque

class VideoQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}
        self.processing = False
    
    def add_job(self, job_id, prompt, **kwargs):
        self.queue.append({"id": job_id, "prompt": prompt, **kwargs})
    
    def process_all(self, pipeline):
        while self.queue:
            job = self.queue.popleft()
            result = run_inference(pipeline, **job)
            self.results[job["id"]] = result
```

### Pattern 2: Gradio with Queue (Recommended)
Gradio's built-in `.queue()` handles this automatically:
- Requests queue up
- One processes at a time (`default_concurrency_limit=1`)
- SSE provides progress updates to waiting users
- No additional code needed

### Pattern 3: File-Based Queue (for Headless/Scheduled)
```python
# Drop JSON files in a watched directory
# watcher.py picks them up and processes sequentially
import watchdog  # or just poll the directory
```

### Pattern 4: Async with threading (for API server)
```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor(max_workers=1)  # Single GPU worker

async def generate_video(prompt, **kwargs):
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(executor, run_inference, prompt, **kwargs)
    return result
```

### Anti-Patterns to Avoid
- **Don't use Celery/Redis** — overkill for single-machine, adds infrastructure complexity
- **Don't try parallel GPU jobs** — will OOM on 32GB with LTX-2
- **Don't use multiprocessing** — CUDA contexts don't fork cleanly on Windows
- **Don't batch at the tensor level** — video gen can't batch prompts like image gen can (each video fills VRAM)

---

## FINAL COMPARISON MATRIX

| Option | Setup Time | GPU Access | Queue | Progress | Sharing | Best For |
|---|---|---|---|---|---|---|
| **Gradio** | 30 min | Full CUDA | Built-in | Built-in | LAN/Public | **Production UI** |
| **VS Code Jupyter** | 5 min | Full CUDA | None | Manual | No | **Development** |
| **Google Colab Local** | 2+ hrs | Uncertain | None | Colab UI | Google Drive | **Skip** |
| **Streamlit** | 1 hr | Via cache hack | External | Manual | LAN | Data dashboards |
| **NiceGUI** | 2 hrs | Full | Custom | Custom | LAN | Complex custom UI |
| **ComfyUI** | 3+ hrs | Full CUDA | Built-in | Built-in | LAN | **Full pipeline (later)** |
| **CLI (current)** | Done | Full CUDA | Script | Log | No | **Working now** |

---

## RECOMMENDATION

### Immediate (this session):
**Build a Gradio UI** wrapping the existing `run_optimized.py` logic. One file, ~200 lines, immediately usable. Model loads once at startup, stays in VRAM.

### Short-term (next week):
**Add Jupyter notebook** for parameter exploration and prompt testing. Use alongside the Gradio UI.

### Medium-term (2-4 weeks):
**Evaluate ComfyUI** for the full autonomous pipeline (LLM → FLUX → LTX-2 → context loop). ComfyUI has official LTX-2 nodes and the self-healing architecture the user envisions.

### Skip entirely:
Google Colab local runtime, Streamlit, Mesop, Panel.

---

## FULL PROJECT STATE (for context)

### Environment
```
OS: Windows 11
GPU: NVIDIA GeForce RTX 5090 (32.6 GB VRAM, SM120 Blackwell)
Python: 3.12.10 (in .venv)
PyTorch: 2.10.0+cu126 (CUDA available, working)
Package Manager: uv
```

### Models (ALL PRESENT)
```
models/ltx-2/ltx-2-19b-dev-fp8.safetensors       # 19B param transformer (FP8)
models/upscalers/ltx-2-spatial-upscaler-x2-1.0.safetensors
models/text_encoders/gemma-3-12b-it/               # 12B text encoder (5 shards)
models/loras/ltx-2-19b-distilled-lora-384.safetensors
models/loras/ltx-2-19b-lora-camera-control-*.safetensors  # 7 camera LoRAs
models/loras/ltx-2-19b-ic-lora-*.safetensors               # 4 IC-LoRAs
```

### Successful Runs
- `outputs/output.mp4` — generated successfully
- `outputs/cat.mp4` — generated successfully
- Last working command:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  $env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
  python run_optimized.py --pipeline distilled --prompt "Epic cinematic shot" --num-frames 49
  ```

### Key Files
| File | Purpose |
|---|---|
| `run_optimized.py` | 766-line optimized inference script, 5 pipeline modes |
| `validate_setup.py` | Environment checker |
| `download_models.ps1` | Model downloader (all models now present) |
| `download_loras.ps1` | LoRA downloader (all LoRAs now present) |
| `setup_environment.ps1` | One-command env setup (uv sync + CUDA torch fix) |
| `fix_cuda_torch.ps1` | Standalone CUDA torch reinstaller |
| `lookhere.md` | Master documentation (~1948 lines) |

### Optimizations Active
1. **FP8 transformer** — 19GB instead of 38GB VRAM
2. **8-bit Gemma** (via bitsandbytes) — 6GB instead of 12GB
3. **Gradient estimation** — 25 steps ≈ 40-step quality
4. **Sequential model loading** — text encoder freed before transformer loads
5. **Expandable CUDA segments** — reduces fragmentation
6. **Windows Triton fallback** — deterministic FP8 rounding (vs stochastic)

### Known Issues
1. **`uv sync` breaks CUDA torch** — always run `.\fix_cuda_torch.ps1` or `.\setup_environment.ps1` after
2. **bitsandbytes on Windows is experimental** — if 8-bit Gemma fails, use `--no-8bit-gemma`
3. **Triton unavailable on Windows** — FP8 LoRA fusion uses deterministic rounding fallback (slightly less accurate but functional)

### Repo Structure (monorepo)
```
ltx-2/                          # Root workspace
├── packages/
│   ├── ltx-core/               # Model definitions, loaders, text encoders
│   ├── ltx-pipelines/          # 5 pipeline classes
│   └── ltx-trainer/            # Training/fine-tuning (has gemma_8bit.py)
├── models/                     # All model weights (local, not in git)
├── outputs/                    # Generated videos
├── run_optimized.py            # Main inference entry point
└── .venv/                      # Virtual environment
```

### User Profile
Creative/enthusiast building a "Local AI Movie Studio." Understands hardware and high-level concepts but needs concrete commands over theory. Responds well to scripts with good error messages. Not a deep ML engineer. Has a clear architectural vision (from the HTML doc) but needs step-by-step execution help.

---

## SUGGESTED FIRST ACTION

Build a Gradio UI. Create `app_gradio.py` that:
1. Loads the pipeline at startup (model stays in VRAM)
2. Exposes all 5 pipeline modes as tabs
3. Shows real-time progress
4. Displays output video inline
5. Saves to `outputs/` with timestamped filenames
6. Uses `queue(default_concurrency_limit=1)`

This gives the user an immediate, tangible upgrade from CLI-only usage.
