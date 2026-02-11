# Fix CUDA PyTorch Installation
# Run this if validate_setup.py shows "CPU-only PyTorch detected"

Write-Host "`n=== CUDA PyTorch Reinstaller ===" -ForegroundColor Cyan
Write-Host "This will reinstall PyTorch with CUDA 12.6 support`n" -ForegroundColor Yellow

# Check current PyTorch
Write-Host "Checking current PyTorch installation..." -ForegroundColor Cyan
$currentTorch = python -c 'import torch; print(torch.__version__)' 2>&1

if ($LASTEXITCODE -eq 0) {
    Write-Host "Current version: $currentTorch" -ForegroundColor Gray
    
    if ($currentTorch -like "*+cu*") {
        Write-Host "✓ CUDA variant already installed!" -ForegroundColor Green
        Write-Host "`nChecking if CUDA is available..." -ForegroundColor Cyan
        $cudaAvailable = python -c 'import torch; print(torch.cuda.is_available())' 2>&1
        
        if ($cudaAvailable -eq "True") {
            Write-Host "✓ CUDA is working!" -ForegroundColor Green
            $gpuName = python -c 'import torch; print(torch.cuda.get_device_name(0))' 2>&1
            Write-Host "  GPU: $gpuName" -ForegroundColor Gray
            Write-Host "`nNo fix needed. Your setup is correct!`n" -ForegroundColor Green
            exit 0
        }
        else {
            Write-Host "⚠ CUDA variant installed but not working" -ForegroundColor Yellow
            Write-Host "  This might be a driver issue. Check 'nvidia-smi'`n" -ForegroundColor Gray
        }
    }
    else {
        Write-Host "✗ CPU-only PyTorch detected" -ForegroundColor Red
        Write-Host "  This likely happened after running 'uv sync'`n" -ForegroundColor Gray
    }
}
else {
    Write-Host "✗ PyTorch not installed" -ForegroundColor Red
}

# Reinstall CUDA PyTorch
Write-Host "`nReinstalling PyTorch with CUDA 12.6...`n" -ForegroundColor Cyan
Write-Host "Command: uv pip install --reinstall --index-strategy unsafe-best-match torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126" -ForegroundColor Gray
Write-Host ""

uv pip install --reinstall --index-strategy unsafe-best-match torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n✓ Reinstallation complete!`n" -ForegroundColor Green
    
    # Verify
    Write-Host "Verifying installation..." -ForegroundColor Cyan
    $newTorch = python -c 'import torch; print(torch.__version__)' 2>&1
    $cudaAvailable = python -c 'import torch; print(torch.cuda.is_available())' 2>&1
    
    Write-Host "PyTorch version: $newTorch" -ForegroundColor Gray
    Write-Host "CUDA available: $cudaAvailable" -ForegroundColor Gray
    
    if ($cudaAvailable -eq "True") {
        $gpuName = python -c 'import torch; print(torch.cuda.get_device_name(0))' 2>&1
        $vram = python -c 'import torch; print(f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")' 2>&1
        Write-Host "GPU: $gpuName" -ForegroundColor Gray
        Write-Host "VRAM: $vram`n" -ForegroundColor Gray
        Write-Host "✓ CUDA is working!`n" -ForegroundColor Green
        Write-Host "Next step: python validate_setup.py`n" -ForegroundColor White
    }
    else {
        Write-Host "`n⚠ CUDA still not available" -ForegroundColor Yellow
        Write-Host "Check:" -ForegroundColor White
        Write-Host "1. NVIDIA drivers: nvidia-smi" -ForegroundColor Gray
        Write-Host "2. CUDA toolkit installed" -ForegroundColor Gray
        Write-Host "3. GPU is enabled in BIOS`n" -ForegroundColor Gray
    }
}
else {
    Write-Host "`n✗ Reinstallation failed!" -ForegroundColor Red
    Write-Host "Check errors above and try manual installation`n" -ForegroundColor White
}
