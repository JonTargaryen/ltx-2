# LTX-2 Model Download Script for Windows PowerShell
# This script downloads the required models for LTX-2

Write-Host "`n=== LTX-2 Model Download Script ===" -ForegroundColor Cyan
Write-Host "This will download the essential models to get started.`n" -ForegroundColor Yellow

# Activate virtual environment
& ".\\.venv\Scripts\Activate.ps1"

# Check if huggingface-cli is available
$hfcliPath = Get-Command huggingface-cli -ErrorAction SilentlyContinue

if (-not $hfcliPath) {
    Write-Host "Installing huggingface_hub[cli]..." -ForegroundColor Yellow
    python -m pip install -U "huggingface_hub[cli]"
}

# Function to download a file with progress
function Download-HFFile {
    param(
        [string]$repo,
        [string]$filename,
        [string]$localDir
    )
    
    Write-Host "`nDownloading: $filename" -ForegroundColor Cyan
    Write-Host "From: $repo" -ForegroundColor Gray
    Write-Host "To: $localDir`n" -ForegroundColor Gray
    
    huggingface-cli download $repo $filename --local-dir $localDir --local-dir-use-symlinks False
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Downloaded successfully: $filename`n" -ForegroundColor Green
        return $true
    } else {
        Write-Host "✗ Failed to download: $filename`n" -ForegroundColor Red
        return $false
    }
}

# Track download status
$downloadResults = @{}

Write-Host "`n--- Step 1: Download LTX-2 Model Checkpoint (FP8) ---" -ForegroundColor Cyan
$downloadResults["ltx-2-fp8"] = Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-19b-dev-fp8.safetensors" -localDir "models\ltx-2"

Write-Host "`n--- Step 2: Download Spatial Upscaler ---" -ForegroundColor Cyan
$downloadResults["upscaler"] = Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-spatial-upscaler-x2-1.0.safetensors" -localDir "models\upscalers"

Write-Host "`n--- Step 3: Download Distilled LoRA ---" -ForegroundColor Cyan
$downloadResults["distilled-lora"] = Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-19b-distilled-lora-384.safetensors" -localDir "models\loras"

Write-Host "`n--- Step 4: Download Gemma Text Encoder ---" -ForegroundColor Cyan
Write-Host "Downloading Gemma 3 12B model files..." -ForegroundColor Yellow
huggingface-cli download google/gemma-3-12b-it-qat-q4_0-unquantized --local-dir "models\text_encoders\gemma-3-12b-it" --local-dir-use-symlinks False
$downloadResults["gemma"] = ($LASTEXITCODE -eq 0)

# Summary
Write-Host "`n`n=== Download Summary ===" -ForegroundColor Cyan
foreach ($key in $downloadResults.Keys) {
    $status = if ($downloadResults[$key]) { "✓ SUCCESS" } else { "✗ FAILED" }
    $color = if ($downloadResults[$key]) { "Green" } else { "Red" }
    Write-Host "$status - $key" -ForegroundColor $color
}

Write-Host "`n--- Model Locations ---" -ForegroundColor Cyan
Write-Host "LTX-2 Model: models\ltx-2\" -ForegroundColor Gray
Write-Host "Upscalers: models\upscalers\" -ForegroundColor Gray
Write-Host "Text Encoders: models\text_encoders\" -ForegroundColor Gray
Write-Host "LoRAs: models\loras\" -ForegroundColor Gray

Write-Host "`n✓ Setup complete! You can now run inference." -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "  1. Check the example scripts in packages\ltx-pipelines\" -ForegroundColor Gray
Write-Host "  2. Run inference with your preferred pipeline" -ForegroundColor Gray
Write-Host "  3. See README.md for pipeline documentation`n" -ForegroundColor Gray
