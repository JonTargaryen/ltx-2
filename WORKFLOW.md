# 🎬 LTX-2 Video Generation Workflow

**Step-by-step guide for creating AI videos on your RTX 5090**

---

## 🚀 Quick Reference Command

```powershell
# Set this in every new terminal session
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Basic generation template
python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "YOUR PROMPT HERE" `
  --num-frames 49 --height 1024 --width 1536 `
  --output-path outputs/video.mp4 --seed 42
```

---

## 📋 Step-by-Step Workflow

### **Step 1: Start with Quick Tests (30-60 seconds)**

Test your prompts quickly before committing to long renders:

```powershell
# Activate environment (if new terminal)
.\.venv\Scripts\Activate.ps1
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Quick test: 9 frames at low resolution
python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "A golden retriever playing in a field of flowers, sunny day" `
  --num-frames 9 --height 512 --width 768 `
  --output-path outputs/test_dog.mp4 --seed 42
```

**Why this step?**
- Validates your prompt works
- Takes only ~30-60 seconds
- Uses minimal VRAM (~18-20 GB)

---

### **Step 2: Medium Quality Preview (1-2 minutes)**

Once satisfied with the concept, increase quality:

```powershell
python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "A golden retriever playing in a field of flowers, sunny day" `
  --num-frames 25 --height 768 --width 1024 `
  --output-path outputs/preview_dog.mp4 --seed 42
```

**Settings:**
- 25 frames = ~1 second at 24fps
- 768x1024 resolution
- Time: ~1-2 minutes
- VRAM: ~20-22 GB

---

### **Step 3: Production Quality (3-5 minutes)**

Final high-quality render:

```powershell
python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "A golden retriever playing in a field of flowers, sunny day, cinematic lighting, shallow depth of field" `
  --num-frames 49 --height 1024 --width 1536 `
  --output-path outputs/final_dog.mp4 --seed 42
```

**Settings:**
- 49 frames = ~2 seconds at 24fps
- 1024x1536 resolution (cinema quality)
- Time: ~3-5 minutes
- VRAM: ~24-26 GB

---

### **Step 4: Extended Sequences (8-15 minutes)**

For longer videos:

```powershell
python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "A cinematic drone shot flying through a neon-lit cyberpunk city at night" `
  --num-frames 121 --height 1024 --width 1536 `
  --output-path outputs/cyberpunk_long.mp4 --seed 42
```

**Settings:**
- 121 frames = ~5 seconds at 24fps
- 1024x1536 resolution
- Time: ~8-15 minutes
- VRAM: ~26-28 GB

---

## 🎨 Advanced Techniques

### **Image-to-Video (Animate Existing Images)**

```powershell
python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "Camera slowly panning across the scene" `
  --image path/to/your/image.jpg 0 1.0 `
  --num-frames 49 --height 1024 --width 1536 `
  --output-path outputs/animated_image.mp4 --seed 42
```

**Image parameters:** `path frame_index strength`
- `frame_index`: Usually `0` (first frame)
- `strength`: `1.0` (strong conditioning) to `0.5` (loose interpretation)

---

### **Using Negative Prompts**

Improve quality by specifying what to avoid:

```powershell
python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "A professional chef cooking in a modern kitchen" `
  --negative-prompt "blurry, distorted, low quality, watermark, text" `
  --num-frames 49 --height 1024 --width 1536 `
  --output-path outputs/chef.mp4 --seed 42
```

---

### **Adjusting Guidance Scale**

Control how closely the AI follows your prompt:

```powershell
# Higher guidance (more literal interpretation)
--cfg-guidance-scale 7.0

# Lower guidance (more creative freedom)
--cfg-guidance-scale 3.0

# Default (balanced)
--cfg-guidance-scale 4.0
```

---

### **Using Different Seeds**

Generate variations of the same prompt:

```powershell
# Try different seeds for variety
--seed 42
--seed 123
--seed 999
--seed 2024
```

---

## 📐 Resolution & Frame Count Reference

### **Valid Frame Counts** (must be 8N+1)
- **Quick tests:** 9, 17, 25
- **Medium clips:** 33, 41, 49
- **Long sequences:** 57, 65, 73, 81, 89, 97, 105, 113, 121

### **Recommended Resolutions**
- **Low-res test:** 512x768 (portrait) or 768x512 (landscape)
- **Medium quality:** 768x1024 or 1024x768
- **Production:** 1024x1536 (portrait) or 1536x1024 (landscape)

**Note:** Width and height must be divisible by 32

---

## ⚡ Performance Tips

### **1. Memory Management**

If you encounter CUDA OOM (Out of Memory):

```powershell
# Reduce resolution
--height 768 --width 1024

# Reduce frames
--num-frames 25

# Reduce inference steps (trades quality for speed)
--num-inference-steps 20
```

### **2. Speed Optimization**

```powershell
# Use fewer inference steps (default is 40)
--num-inference-steps 25  # Good balance
--num-inference-steps 20  # Faster, slightly lower quality
```

### **3. Quality Maximization**

```powershell
# More inference steps
--num-inference-steps 50

# Higher guidance scale
--cfg-guidance-scale 6.0

# Add detailed descriptors
--prompt "Ultra detailed, 4K, cinematic lighting, professional cinematography"
```

---

## 🎯 Prompt Engineering Tips

### **Good Prompts Include:**
1. **Subject:** What is in the scene
2. **Action:** What is happening
3. **Environment:** Where it takes place
4. **Lighting:** Type of lighting
5. **Style:** Cinematic, artistic style
6. **Camera:** Camera movement/angle

### **Example Breakdown:**

```
"A vintage car driving down a desert highway at sunset,
 cinematic wide shot, volumetric lighting, dust particles,
 warm orange and purple sky, professional color grading"
```

**Subject:** vintage car  
**Action:** driving  
**Environment:** desert highway  
**Lighting:** sunset, volumetric, warm colors  
**Style:** cinematic, professional  
**Camera:** wide shot

### **Avoid:**
- ❌ Vague prompts: "a car"
- ❌ Too many subjects: "a car, a dog, a mountain, and a house"
- ❌ Contradictory terms: "dark shadows, bright sunlight"

---

## 🔄 Batch Generation Workflow

Generate multiple variations efficiently:

```powershell
# Create batch script: generate_batch.ps1
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

$prompts = @(
    "A cat playing piano, cinematic",
    "Ocean waves at sunset, slow motion",
    "City traffic time-lapse, night",
    "Forest with morning mist, atmospheric"
)

$seeds = @(42, 123, 456, 789)

for ($i = 0; $i -lt $prompts.Length; $i++) {
    $prompt = $prompts[$i]
    $seed = $seeds[$i]
    $output = "outputs/batch_$i.mp4"
    
    Write-Host "`nGenerating: $prompt"
    
    python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
      --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
      --gemma-root models/text_encoders/gemma-3-12b-it `
      --prompt $prompt `
      --num-frames 49 --height 1024 --width 1536 `
      --output-path $output --seed $seed
}
```

---

## 🎨 Example Prompt Library

### **Cinematic Shots**
```
"Aerial drone shot circling a lighthouse on a rocky coast, golden hour, cinematic"
"Low angle shot of a skateboarder doing tricks in an urban plaza, dynamic motion"
"Slow motion close-up of coffee being poured into a cup, steam rising, warm lighting"
```

### **Nature Scenes**
```
"Time-lapse of clouds moving over a mountain peak, atmospheric perspective"
"Underwater shot of tropical fish swimming through coral reef, dappled sunlight"
"Forest path with sunbeams breaking through the canopy, morning mist"
```

### **Sci-Fi / Fantasy**
```
"Massive spaceship emerging from hyperspace, blue engine glow, star field background"
"Medieval dragon flying over ancient castle, volumetric fog, dramatic lighting"
"Futuristic city with flying cars, neon lights reflecting on wet streets, cyberpunk"
```

### **Abstract / Artistic**
```
"Colorful paint mixing in water, macro shot, high speed, vibrant colors"
"Northern lights dancing over snowy mountains, long exposure, ethereal"
"Geometric fractals morphing and rotating, psychedelic colors, smooth animation"
```

---

## 🛠️ Troubleshooting

### **CUDA Out of Memory**
```powershell
# Solution 1: Reduce resolution
--height 768 --width 1024

# Solution 2: Reduce frames
--num-frames 25

# Solution 3: Restart Python to clear memory
# Then try again
```

### **Video Output is Blank/Black**
```powershell
# Try without negative prompt
# Remove --negative-prompt flag

# Increase guidance scale
--cfg-guidance-scale 6.0

# Try different seed
--seed 123
```

### **Generation is Too Slow**
```powershell
# Reduce inference steps
--num-inference-steps 20

# Use lower resolution for tests
--height 512 --width 768
```

### **Quality is Poor**
```powershell
# Increase inference steps
--num-inference-steps 50

# Use better prompt with more details
# Add: "cinematic, professional, high quality, detailed"

# Increase guidance scale
--cfg-guidance-scale 6.0
```

---

## 📊 Typical Generation Times (RTX 5090)

| Resolution | Frames | Time | VRAM |
|------------|--------|------|------|
| 512×768 | 9 | ~30-60s | 18-20 GB |
| 768×1024 | 25 | ~1-2 min | 20-22 GB |
| 1024×1536 | 49 | ~3-5 min | 24-26 GB |
| 1024×1536 | 121 | ~8-15 min | 26-28 GB |

---

## 🎓 Next Level: Advanced Features

### **Coming Soon:**
- **Two-stage pipeline** (upsampling for even higher quality)
- **LoRA training** (custom styles)
- **Video-to-video** (transform existing videos)
- **Audio generation** (add sounds to videos)

---

## 📝 Quick Command Builder

**Template:**
```powershell
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

python -m ltx_pipelines.ti2vid_one_stage --enable-fp8 `
  --checkpoint-path models/ltx-2/ltx-2-19b-dev-fp8.safetensors `
  --gemma-root models/text_encoders/gemma-3-12b-it `
  --prompt "YOUR_PROMPT" `
  --num-frames [9|17|25|33|41|49|57|65|73|81|89|97|105|113|121] `
  --height [512|768|1024] --width [768|1024|1536] `
  --output-path outputs/YOUR_NAME.mp4 `
  --seed 42
```

**Optional flags:**
```powershell
--negative-prompt "blurry, distorted, low quality"
--cfg-guidance-scale 4.0
--num-inference-steps 25
--image path/to/image.jpg 0 1.0
```

---

**Happy video generating!** 🎬✨

For help: `python -m ltx_pipelines.ti2vid_one_stage --help`
