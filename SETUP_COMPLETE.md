# ✅ LTX-2 Setup Complete - All Options Enabled

## 🎉 What's Been Set Up

### ✅ Core Enhancements
1. **All 5 Pipelines Implemented** in `run_optimized.py`:
   - Two-Stage (default, best quality)
   - Distilled (fastest)
   - One-Stage (medium speed)
   - IC-LoRA (video-to-video conditioning)
   - Keyframe Interpolation (image interpolation)

2. **LoRA Support Added**:
   - Command-line options: `--lora` and `--lora-strength`
   - Support for multiple LoRAs simultaneously
   - Camera control LoRAs
   - Image conditioning LoRAs

3. **Video Conditioning for IC-LoRA**:
   - `--video-conditioning` parameter
   - `--video-conditioning-strength` parameter

### ✅ Downloaded Models
- ✅ LTX-2 FP8 Checkpoint (27.1 GB)
- ✅ Spatial Upscaler (1.0 GB)
- ✅ Distilled LoRA (7.7 GB)
- ✅ Gemma Text Encoder (12 GB)

### ✅ New Scripts Created
1. **download_loras.ps1** - Interactive LoRA downloader
   - Camera Control LoRAs (~2 GB)
   - Image Conditioning LoRAs (~1.5 GB)
   - All LoRAs option (~3.5 GB)

2. **setup_environment.ps1** - One-command setup
   - Installs workspace packages
   - Fixes CUDA PyTorch automatically

3. **USAGE_GUIDE.md** - Comprehensive documentation
   - All pipeline usage examples
   - LoRA usage examples
   - Troubleshooting guide
   - Performance expectations

---

## 🚀 How to Use All Options

### Before First Use

**Important**: Always activate the virtual environment first!

```powershell
.\.venv\Scripts\Activate.ps1
```

You should see `(ltx-2)` prefix on your prompt.

### 1. Quick Test (Distilled Pipeline)
```powershell
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
python run_optimized.py --pipeline distilled `
  --prompt "A cat on a windowsill" `
  --num-frames 9 --height 512 --width 768
```

### 2. Production Quality (Two-Stage Pipeline)
```powershell
python run_optimized.py `
  --prompt "Cinematic shot of a spacecraft in hyperspace" `
  --num-frames 49 --height 1024 --width 1536
```

### 3. One-Stage Pipeline (Fast)
```powershell
python run_optimized.py --pipeline one-stage `
  --prompt "Beautiful landscape" `
  --negative-prompt "low quality" `
  --num-frames 25 --height 1024 --width 1536
```

### 4. Camera Control (Download LoRAs First)
```powershell
# Download camera LoRAs (one-time)
.\download_loras.ps1
# Select option 1 for Camera Control LoRAs

# Use with dolly-in effect
python run_optimized.py `
  --prompt "Approaching a majestic castle" `
  --lora models/loras/ltx-2-19b-lora-camera-control-dolly-in.safetensors `
  --lora-strength 1.0
```

### 5. IC-LoRA Pipeline (Video-to-Video)
```powershell
# Download IC-LoRAs (one-time)
.\download_loras.ps1
# Select option 2 for Image Conditioning LoRAs

# Transform video with depth control
python run_optimized.py --pipeline ic-lora `
  --prompt "Animated scene maintaining depth" `
  --lora models/loras/ltx-2-19b-ic-lora-depth-control.safetensors `
  --video-conditioning path/to/depth_map.mp4
```

### 6. Keyframe Interpolation
```powershell
python run_optimized.py --pipeline keyframe `
  --prompt "Smooth transition between images" `
  --image keyframe.jpg --image-frame 0 `
  --num-frames 25
```

### 7. Image-to-Video (Any Pipeline)
```powershell
python run_optimized.py `
  --prompt "The scene comes to life" `
  --image your_image.jpg `
  --num-frames 25
```

---

## 📚 Available Options

### Pipeline Selection
- `--pipeline two-stage` (default)
- `--pipeline distilled` (fastest)
- `--pipeline one-stage` (medium)
- `--pipeline ic-lora` (requires LoRA + video)
- `--pipeline keyframe` (requires image)

### Basic Parameters
- `--prompt "your text"` (required)
- `--negative-prompt "unwanted"` (optional)
- `--num-frames 25` frames (must be 8K+1: 9, 25, 49, 121, etc.)
- `--height 1024` pixels (divisible by 32)
- `--width 1536` pixels (divisible by 32)
- `--seed 42` (for reproducibility)
- `--output path/to/output.mp4`

### LoRA Options
- `--lora path/to/lora.safetensors` (can use multiple times)
- `--lora-strength 1.0` (0.0-1.0, one per LoRA)

### Image/Video Conditioning
- `--image path/to/image.jpg`
- `--image-frame 0` (which frame to place it at)
- `--image-strength 1.0`
- `--video-conditioning path/to/video.mp4` (for IC-LoRA)
- `--video-conditioning-strength 1.0`

### Optimization Flags
- `--no-fp8` (disable FP8, uses more VRAM)
- `--no-8bit-gemma` (disable 8-bit text encoder)
- `--skip-memory-cleanup` (faster if you have VRAM)
- `--enhance-prompt` (auto-enhance with Gemma)

### Inference Control
- `--num-inference-steps 25` (more = better quality but slower)
- `--cfg-guidance-scale 4.0` (2-7, prompt adherence)
- `--ge-gamma 2.0` (gradient estimation, 0 = disabled)
- `--frame-rate 24.0` fps

---

## 🎮 Available LoRAs

### Camera Control LoRAs
All ~300MB each:
- `ltx-2-19b-lora-camera-control-dolly-in.safetensors`
- `ltx-2-19b-lora-camera-control-dolly-out.safetensors`
- `ltx-2-19b-lora-camera-control-dolly-left.safetensors`
- `ltx-2-19b-lora-camera-control-dolly-right.safetensors`
- `ltx-2-19b-lora-camera-control-jib-up.safetensors`
- `ltx-2-19b-lora-camera-control-jib-down.safetensors`
- `ltx-2-19b-lora-camera-control-static.safetensors`

### Image Conditioning LoRAs
All ~380MB each:
- `ltx-2-19b-ic-lora-canny-control.safetensors` (edge detection)
- `ltx-2-19b-ic-lora-depth-control.safetensors` (depth maps)
- `ltx-2-19b-ic-lora-pose-control.safetensors` (human pose)
- `ltx-2-19b-ic-lora-detailer.safetensors` (detail enhancement)

Download with:
```powershell
.\download_loras.ps1
```

---

## 🔧 Troubleshooting

### "No module named 'ltx_core'"

**Fix**: Activate the virtual environment first!
```powershell
.\.venv\Scripts\Activate.ps1
```

You should see `(ltx-2)` in your prompt.

### CUDA Out of Memory

**Option 1**: Use distilled pipeline with smaller resolution
```powershell
python run_optimized.py --pipeline distilled `
  --prompt "test" --num-frames 9 --height 512 --width 768
```

**Option 2**: Reduce parameters
- Fewer frames: `--num-frames 9` or `--num-frames 25`
- Lower resolution: `--height 768 --width 1024`
- Disable CFG (use distilled pipeline)

### bitsandbytes Error on Windows

**Fix**: Disable 8-bit Gemma
```powershell
python run_optimized.py --no-8bit-gemma --prompt "test"
```

### After Running `uv sync` (CUDA Breaks)

**Fix**: Reinstall CUDA PyTorch
```powershell
uv pip install --reinstall --index-strategy unsafe-best-match torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Or use:
```powershell
.\setup_environment.ps1
```

---

## 📖 Documentation Files

- **QUICKSTART.md** - 5-minute quick start guide
- **USAGE_GUIDE.md** - Complete usage reference with all examples
- **lookhere.md** - Full technical documentation
- **README.md** - Official project README

---

## ⚡ Quick Reference Card

| Goal | Command |
|------|---------|
| Quick test | `python run_optimized.py --pipeline distilled --prompt "test" --num-frames 9 --height 512 --width 768` |
| Best quality | `python run_optimized.py --prompt "your prompt" --num-frames 49` |
| Camera control | `python run_optimized.py --prompt "..." --lora models/loras/ltx-2-19b-lora-camera-control-dolly-in.safetensors` |
| Image-to-video | `python run_optimized.py --prompt "..." --image your_image.jpg` |
| Video transform | `python run_optimized.py --pipeline ic-lora --prompt "..." --lora models/loras/ltx-2-19b-ic-lora-depth-control.safetensors --video-conditioning depth.mp4` |
| Help | `python run_optimized.py --help` |

---

## 🎯 What Works Now

✅ All 5 pipeline types
✅ Text-to-video generation
✅ Image-to-video generation
✅ Video-to-video transformations (IC-LoRA)
✅ Keyframe interpolation
✅ Camera control LoRAs
✅ Image conditioning LoRAs
✅ Multiple LoRA support
✅ FP8 optimization
✅ 8-bit text encoder
✅ Gradient estimation
✅ CUDA 12.8 on RTX 5090
✅ Prompt enhancement

---

**All options are now viable and ready to use! 🎬✨**

Remember: Always activate the virtual environment first with `.\.venv\Scripts\Activate.ps1`
