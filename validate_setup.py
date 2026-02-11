"""
LTX-2 Environment Validation Script
====================================
Checks that all dependencies are correctly installed and configured for RTX 5090.
Run this before attempting inference to catch common setup issues.
"""

import sys
from pathlib import Path


def print_header(text: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {text}")
    print('='*60)


def print_ok(text: str) -> None:
    print(f"✓ {text}")


def print_warn(text: str) -> None:
    print(f"⚠ {text}")


def print_error(text: str) -> None:
    print(f"✗ {text}")


def check_python_version() -> bool:
    print_header("Python Version")
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 10:
        print_ok("Python version is compatible")
        return True
    else:
        print_error("Python 3.10+ required")
        return False


def check_pytorch() -> bool:
    print_header("PyTorch & CUDA")
    
    try:
        import torch
    except ImportError:
        print_error("PyTorch not installed")
        print("   Fix: uv pip install --index-strategy unsafe-best-match torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
        return False
    
    print(f"PyTorch version: {torch.__version__}")
    
    # Check for CUDA variant
    if '+cu' not in torch.__version__:
        print_error("CPU-only PyTorch detected (CUDA variant required)")
        print("   This happens after 'uv sync'. Fix with:")
        print("   uv pip install --reinstall --index-strategy unsafe-best-match torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
        return False
    
    print_ok(f"CUDA variant detected: {torch.__version__}")
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print_error("CUDA not available")
        print("   Check:")
        print("   1. NVIDIA drivers installed (nvidia-smi)")
        print("   2. CUDA toolkit matches PyTorch")
        return False
    
    print_ok("CUDA is available")
    
    # GPU details
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    cuda_version = torch.version.cuda
    
    print(f"   GPU: {gpu_name}")
    print(f"   VRAM: {gpu_mem:.1f} GB")
    print(f"   CUDA version: {cuda_version}")
    
    # Check for RTX 5090
    if "5090" in gpu_name:
        print_ok("RTX 5090 detected — all optimizations will be available")
    elif "NVIDIA" in gpu_name:
        print_warn(f"GPU is {gpu_name}, not RTX 5090")
        print("   The script is optimized for RTX 5090 with 32GB VRAM")
        print("   You may need to reduce resolution/frames or disable optimizations")
    
    # VRAM check
    if gpu_mem < 20:
        print_warn(f"Only {gpu_mem:.1f} GB VRAM available")
        print("   LTX-2 requires ~20GB minimum. Consider:")
        print("   - Using --pipeline distilled")
        print("   - Reducing --num-frames and resolution")
    elif gpu_mem >= 32:
        print_ok(f"Sufficient VRAM ({gpu_mem:.1f} GB) for full-quality inference")
    else:
        print_ok(f"VRAM ({gpu_mem:.1f} GB) should work with optimizations enabled")
    
    return True


def check_packages() -> bool:
    print_header("Required Packages")
    
    packages_ok = True
    
    # Core packages
    required = ['ltx_core', 'ltx_pipelines', 'ltx_trainer', 'safetensors']
    
    for pkg in required:
        try:
            __import__(pkg)
            print_ok(f"{pkg} installed")
        except ImportError:
            print_error(f"{pkg} not found")
            packages_ok = False
    
    # Optional but recommended
    try:
        import bitsandbytes
        print_ok("bitsandbytes installed (for 8-bit Gemma)")
    except ImportError:
        print_warn("bitsandbytes not installed")
        print("   8-bit Gemma won't be available. Install with: uv pip install bitsandbytes")
        print("   Or use --no-8bit-gemma flag")
    
    # Check triton (expected to fail on Windows)
    try:
        import triton
        print_ok("Triton installed (for FP8 stochastic rounding)")
    except ImportError:
        print_warn("Triton not installed (expected on Windows)")
        print("   FP8 LoRA fusion will use deterministic rounding fallback")
    
    if not packages_ok:
        print_error("Missing core packages")
        print("   Fix: uv sync --frozen")
        print("   Then reinstall CUDA torch (see PyTorch section above)")
    
    return packages_ok


def check_models() -> bool:
    print_header("Model Files")
    
    models_ok = True
    
    # Define expected model paths
    models = {
        "LTX-2 FP8 Checkpoint": "models/ltx-2/ltx-2-19b-dev-fp8.safetensors",
        "Spatial Upscaler": "models/upscalers/ltx-2-spatial-upscaler-x2-1.0.safetensors",
        "Distilled LoRA": "models/loras/ltx-2-19b-distilled-lora-384.safetensors",
        "Gemma Text Encoder": "models/text_encoders/gemma-3-12b-it",
    }
    
    for name, path in models.items():
        full_path = Path(path)
        
        if full_path.exists():
            if full_path.is_file():
                size_gb = full_path.stat().st_size / 1e9
                print_ok(f"{name}: {size_gb:.1f} GB")
            else:
                # Directory - check if it has files
                files = list(full_path.rglob('*'))
                if len(files) > 0:
                    print_ok(f"{name}: {len(files)} files")
                else:
                    print_error(f"{name}: Directory exists but is empty")
                    models_ok = False
        else:
            print_error(f"{name}: Not found")
            models_ok = False
    
    if not models_ok:
        print("\n   Missing models! Download with:")
        print("   .\\download_models.ps1")
        print("\n   Or manually:")
        print("   huggingface-cli login")
        print("   huggingface-cli download Lightricks/LTX-2 ltx-2-19b-dev-fp8.safetensors --local-dir models/ltx-2")
        print("   huggingface-cli download Lightricks/LTX-2 ltx-2-spatial-upscaler-x2-1.0.safetensors --local-dir models/upscalers")
        print("   huggingface-cli download Lightricks/LTX-2 ltx-2-19b-distilled-lora-384.safetensors --local-dir models/loras")
        print("   huggingface-cli download google/gemma-3-12b-it-qat-q4_0-unquantized --local-dir models/text_encoders/gemma-3-12b-it")
    
    return models_ok


def check_scripts() -> bool:
    print_header("Inference Scripts")
    
    scripts = {
        "run_optimized.py": "Custom 5090-optimized inference",
        "download_models.ps1": "Model download helper",
    }
    
    all_exist = True
    for script, desc in scripts.items():
        if Path(script).exists():
            print_ok(f"{script}: {desc}")
        else:
            print_warn(f"{script}: Not found")
            all_exist = False
    
    return all_exist


def main() -> None:
    print("\n" + "="*60)
    print("  LTX-2 Environment Validation for RTX 5090")
    print("="*60)
    
    results = []
    
    results.append(('Python', check_python_version()))
    results.append(('PyTorch/CUDA', check_pytorch()))
    results.append(('Packages', check_packages()))
    results.append(('Models', check_models()))
    results.append(('Scripts', check_scripts()))
    
    # Summary
    print_header("Validation Summary")
    
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    
    for category, ok in results:
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"{status:8} - {category}")
    
    print(f"\n{passed}/{total} checks passed")
    
    if passed == total:
        print("\n" + "="*60)
        print("  ✓ All checks passed! Ready for inference.")
        print("="*60)
        print("\nNext step:")
        print("  python run_optimized.py --pipeline distilled --prompt \"A cat\" --num-frames 9 --height 512 --width 768")
        return 0
    else:
        print("\n" + "="*60)
        print("  ✗ Some checks failed. Fix issues above before running inference.")
        print("="*60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
