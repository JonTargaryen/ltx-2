# 🚀 LTX-2 Quick Start Guide (RTX 5090)

**5-Minute Setup | Windows 11 | Claude Sonnet 4.5**

---

## ✅ Step 1: Download Models (~10 minutes, one-time)

```powershell
# Login first (one-time setup)
huggingface-cli login

# Accept Gemma license (one-time)
# Visit: https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized
# Click "Agree and access repository"

# Download all models (~25 GB)
.\download_models.ps1
```

---

## ✅ Step 2: Validate Setup (~30 seconds)

```powershell
python validate_setup.py
```

**You should see**:
```
✓ PASS - Python
✓ PASS - PyTorch/CUDA  
✓ PASS - Packages
✓ PASS - Models
✓ PASS - Scripts

5/5 checks passed
✓ All checks passed! Ready for inference.
```

**If any fail**: See the error message and fix, then re-run validation.

---

## ✅ Step 3: Generate Your First Video (~1 minute)

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

python run_optimized.py `
  --pipeline distilled `
  --prompt "A majestic cat sitting on a windowsill, golden hour sunlight, cinematic" `
  --num-frames 9 `
  --height 512 `
  --width 768 `
  --seed 42
```

**Output**: `outputs/output.mp4` (9 frames at 512x768)

---

## 🎬 Step 4: Generate High-Quality Video (~3-5 minutes)

```powershell
python run_optimized.py `
  --prompt "A massive spacecraft emerging from hyperspace into an asteroid field, blue engine glow, cinematic wide shot, volumetric lighting, space opera" `
  --num-frames 49 `
  --height 1024 `
  --width 1536 `
  --seed 42 `
  --output outputs/spaceship.mp4
```

**Output**: `outputs/spaceship.mp4` (49 frames = 2 sec at 24fps, 1024x1536)

---

## 📝 Common Commands

### Quick Test
```powershell
python run_optimized.py --pipeline distilled --prompt "test" --num-frames 9 --height 512 --width 768
```

### Production Quality
```powershell
python run_optimized.py --prompt "your amazing prompt" --num-frames 121 --height 1024 --width 1536
```

### With Image (Image-to-Video)
```powershell
python run_optimized.py --prompt "your prompt" --image path/to/image.jpg --num-frames 25
```

### Help
```powershell
python run_optimized.py --help
```

---

## 🆘 Troubleshooting

### "No CUDA GPU detected"
```powershell
python validate_setup.py  # Will show what's wrong
```

### "Missing model files"
```powershell
.\download_models.ps1  # Re-run download
```

### CUDA Out of Memory
```powershell
# Use smaller settings
python run_optimized.py --prompt "test" --num-frames 9 --height 512 --width 768
```

### bitsandbytes Error
```powershell
# Disable 8-bit quantization
python run_optimized.py --no-8bit-gemma --prompt "test" --num-frames 9
```

---

## 📖 Full Documentation

- **Complete guide**: See `lookhere.md`
- **All options**: `python run_optimized.py --help`
- **Validation**: `python validate_setup.py`

---

## 🎯 What You Get

### Optimizations for RTX 5090
- ✅ **FP8 Transformer** - 19GB VRAM instead of 38GB
- ✅ **8-bit Gemma** - 6GB VRAM instead of 12GB  
- ✅ **Gradient Estimation** - 25 steps instead of 40 (same quality)
- ✅ **Two-Stage Pipeline** - Higher quality via upsampling + refinement
- ✅ **Windows Compatible** - All Triton issues fixed

### Performance
- **Smoke test** (9 frames, 512x768): ~30-60 seconds
- **Production** (49 frames, 1024x1536): ~3-5 minutes
- **Full 5-sec video** (121 frames, 1024x1536): ~8-10 minutes

### VRAM Usage
- **Peak**: ~24-26 GB (fits comfortably in 32GB)
- **Typical**: ~19-22 GB during generation
- **Text encoding**: ~6-12 GB (freed before diffusion)

---

**That's it! You're ready to generate cinematic AI videos locally. 🎬**

## 🎯 What's Next?

### **Start Generating Videos:**
See **[WORKFLOW.md](WORKFLOW.md)** for complete step-by-step video generation guide:
- Quick test workflow (30 seconds)
- Production quality workflow (3-5 minutes)
- Advanced techniques (image-to-video, prompting tips)
- Troubleshooting and optimization

### **Full Cinematic Pipeline:**
See `lookhere.md` for the complete pipeline roadmap (LLM → FLUX → LTX-2 → Context Loop)
