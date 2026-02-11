# LTX-2 Management Script
# Consolidated script for managing the LTX-2 environment and running tasks.

[CmdletBinding()]
param(
    [Parameter(Mandatory=$true, Position=0)]
    [ValidateSet("setup", "fix_cuda", "download_models", "download_loras", "test", "launch_ui")]
    [string]$Action,

    # Parameters for 'test' action
    [ValidateSet("all", "unit", "gpu", "slow", "e2e", "web", "starwars")]
    [string]$Marker = "unit",
    [switch]$Verbose,
    [switch]$Coverage,
    [switch]$StopOnFirst
)

# Activate venv if it exists
if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    & ".\.venv\Scripts\Activate.ps1"
}

# Set environment variables
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

switch ($Action) {
    "setup" {
        Write-Host "`n=== LTX-2 Environment Setup ===" -ForegroundColor Cyan
        Write-Host "Installing packages and fixing CUDA PyTorch...`n" -ForegroundColor Yellow

        # Step 1: Sync workspace packages
        Write-Host "Step 1/2: Installing workspace packages..." -ForegroundColor Cyan
        uv sync --frozen

        if ($LASTEXITCODE -ne 0) {
            Write-Host "✗ Failed to sync packages" -ForegroundColor Red
            exit 1
        }

        Write-Host "✓ Packages installed`n" -ForegroundColor Green

        # Step 2: Reinstall CUDA PyTorch
        Write-Host "Step 2/2: Reinstalling CUDA PyTorch..." -ForegroundColor Cyan
        uv pip install --reinstall --index-strategy unsafe-best-match torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

        if ($LASTEXITCODE -ne 0) {
            Write-Host "✗ Failed to reinstall CUDA PyTorch" -ForegroundColor Red
            exit 1
        }

        Write-Host "✓ CUDA PyTorch installed`n" -ForegroundColor Green

        # Verify
        Write-Host "=== Verification ===" -ForegroundColor Cyan
        $torchVersion = python -c 'import torch; print(torch.__version__)' 2>&1
        $cudaAvailable = python -c 'import torch; print(torch.cuda.is_available())' 2>&1

        Write-Host "PyTorch version: $torchVersion" -ForegroundColor Gray

        if ($cudaAvailable -eq "True") {
            $gpuName = python -c 'import torch; print(torch.cuda.get_device_name(0))' 2>&1
            Write-Host "CUDA available: Yes" -ForegroundColor Green
            Write-Host "GPU: $gpuName`n" -ForegroundColor Gray
            
            Write-Host "✓ Setup complete!`n" -ForegroundColor Green
        }
        else {
            Write-Host "CUDA available: No" -ForegroundColor Red
            Write-Host "`n⚠ CUDA not available. Check drivers with: nvidia-smi`n" -ForegroundColor Yellow
        }
    }
    "fix_cuda" {
        Write-Host "`n=== CUDA PyTorch Reinstaller ===" -ForegroundColor Cyan
        Write-Host "This will reinstall PyTorch with CUDA 12.6 support`n" -ForegroundColor Yellow

        # Reinstall CUDA PyTorch
        Write-Host "`nReinstalling PyTorch with CUDA 12.6...`n" -ForegroundColor Cyan
        uv pip install --reinstall --index-strategy unsafe-best-match torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

        if ($LASTEXITCODE -eq 0) {
            Write-Host "`n✓ Reinstallation complete!`n" -ForegroundColor Green
        }
        else {
            Write-Host "`n✗ Reinstallation failed!" -ForegroundColor Red
        }
    }
    "download_models" {
        Write-Host "`n=== LTX-2 Model Download Script ===" -ForegroundColor Cyan
        
        # Check if hf command is available
        if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
            Write-Host "Installing huggingface_hub[cli]..." -ForegroundColor Yellow
            python -m pip install -U "huggingface_hub[cli]"
        }

        # Check if user is logged in
        Write-Host "Checking HuggingFace authentication..." -ForegroundColor Cyan
        hf auth whoami 2>&1
        if ($LASTEXITCODE -ne 0) {
            Write-Host "`n[WARNING] Not logged in to HuggingFace!" -ForegroundColor Yellow
            Write-Host "Run 'hf auth login' and then re-run this script." -ForegroundColor White
            exit 1
        }

        function Download-HFFile {
            param([string]$repo, [string]$filename, [string]$localDir)
            $fullPath = Join-Path $localDir $filename
            if (Test-Path $fullPath) {
                Write-Host "[OK] Already exists: $filename" -ForegroundColor Green
                return $true
            }
            Write-Host "`nDownloading: $filename" -ForegroundColor Cyan
            hf download $repo $filename --local-dir $localDir
            return $LASTEXITCODE -eq 0
        }

        function Download-HFRepo {
            param([string]$repo, [string]$localDir)
            if (Test-Path $localDir -and (Get-ChildItem -Path $localDir -Recurse -File).Count -gt 0) {
                Write-Host "[OK] Already exists: $repo" -ForegroundColor Green
                return $true
            }
            Write-Host "`nDownloading repository: $repo" -ForegroundColor Cyan
            hf download $repo --local-dir $localDir
            return $LASTEXITCODE -eq 0
        }

        Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-19b-dev-fp8.safetensors" -localDir "models\ltx-2"
        Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-spatial-upscaler-x2-1.0.safetensors" -localDir "models\upscalers"
        Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-19b-distilled-lora-384.safetensors" -localDir "models\loras"
        Download-HFRepo -repo "google/gemma-3-12b-it-qat-q4_0-unquantized" -localDir "models	ext_encoders\gemma-3-12b-it"
    }
    "download_loras" {
        Write-Host "`n=== LTX-2 LoRA Download Script ===" -ForegroundColor Cyan

        if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
            Write-Host "Installing huggingface_hub[cli]..." -ForegroundColor Yellow
            python -m pip install -U "huggingface_hub[cli]"
        }

        function Download-LoRA {
            param([string]$repo, [string]$filename)
            $fullPath = Join-Path "models\loras" $filename
            if (Test-Path $fullPath) {
                Write-Host "[OK] Already exists: $filename" -ForegroundColor Green
                return $true
            }
            Write-Host "Downloading: $filename" -ForegroundColor Cyan
            hf download $repo $filename --local-dir models\loras
            return $LASTEXITCODE -eq 0
        }

        # Camera Control LoRAs
        Download-LoRA -repo "Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-In" -filename "ltx-2-19b-lora-camera-control-dolly-in.safetensors"
        Download-LoRA -repo "Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Out" -filename "ltx-2-19b-lora-camera-control-dolly-out.safetensors"
        
        # IC-LoRAs
        Download-LoRA -repo "Lightricks/LTX-2-19b-IC-LoRA-Canny-Control" -filename "ltx-2-19b-ic-lora-canny-control.safetensors"
    }
    "test" {
        Write-Host "`n=== LTX-2 Test Suite ===" -ForegroundColor Cyan
        $pytestArgs = @("tests/")
        if ($Marker -ne "all") { $pytestArgs += "-m", $Marker }
        if ($Verbose) { $pytestArgs += "-v" } else { $pytestArgs += "-v", "--tb=short" }
        if ($StopOnFirst) { $pytestArgs += "-x" }
        if ($Coverage) { $pytestArgs += "--cov=.", "--cov-report=html" }
        
        python -m pytest @pytestArgs
    }
    "launch_ui" {
        Write-Host "`n=== LTX-2 Video Studio ===" -ForegroundColor Cyan
        python -c "from web_ui.app import main; main()"
    }
}
