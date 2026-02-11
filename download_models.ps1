# LTX-2 Model Download Script for Windows PowerShell
# This script downloads the required models for LTX-2

Write-Host "`n=== LTX-2 Model Download Script ===" -ForegroundColor Cyan
Write-Host "This will download ~25 GB of models to get started.`n" -ForegroundColor Yellow

# Activate virtual environment
if (Test-Path ".\\.venv\\Scripts\\Activate.ps1") {
    & ".\\.venv\\Scripts\\Activate.ps1"
    Write-Host "✓ Virtual environment activated`n" -ForegroundColor Green
} else {
    Write-Host "⚠ No virtual environment found at .\\.venv" -ForegroundColor Yellow
    Write-Host "  Continuing with system Python...`n" -ForegroundColor Gray
}

# Check if huggingface-cli is available
$hfcliPath = Get-Command huggingface-cli -ErrorAction SilentlyContinue

if (-not $hfcliPath) {
    Write-Host "Installing huggingface_hub[cli]..." -ForegroundColor Yellow
    python -m pip install -U "huggingface_hub[cli]"
}

# Check if user is logged in
Write-Host "Checking HuggingFace authentication..." -ForegroundColor Cyan
$whoami = huggingface-cli whoami 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n⚠ Not logged in to HuggingFace!" -ForegroundColor Yellow
    Write-Host "`nYou need to:" -ForegroundColor White
    Write-Host "1. Visit: https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized" -ForegroundColor Gray
    Write-Host "2. Click 'Agree and access repository'" -ForegroundColor Gray
    Write-Host "3. Run: huggingface-cli login" -ForegroundColor Gray
    Write-Host "`nThen run this script again.`n" -ForegroundColor White
    exit 1
}

Write-Host "✓ Logged in as: $whoami`n" -ForegroundColor Green

# Function to download a file with progress
function Download-HFFile {
    param(
        [string]$repo,
        [string]$filename,
        [string]$localDir
    )
    
    # Check if already exists
    $fullPath = Join-Path $localDir $filename
    if (Test-Path $fullPath) {
        $size = (Get-Item $fullPath).Length / 1GB
        Write-Host "✓ Already exists: $filename ($([math]::Round($size, 1)) GB)" -ForegroundColor Green
        Write-Host "  Skipping download.`n" -ForegroundColor Gray
        return $true
    }
    
    Write-Host "`nDownloading: $filename" -ForegroundColor Cyan
    Write-Host "From: $repo" -ForegroundColor Gray
    Write-Host "To: $localDir`n" -ForegroundColor Gray
    
    huggingface-cli download $repo $filename --local-dir $localDir --local-dir-use-symlinks False
    
    if ($LASTEXITCODE -eq 0) {
        $size = (Get-Item $fullPath).Length / 1GB
        Write-Host "✓ Downloaded successfully: $filename ($([math]::Round($size, 1)) GB)`n" -ForegroundColor Green
        return $true
    } else {
        Write-Host "✗ Failed to download: $filename`n" -ForegroundColor Red
        return $false
    }
}

# Function to download entire repo directory
function Download-HFRepo {
    param(
        [string]$repo,
        [string]$localDir
    )
    
    # Check if already exists and has files
    if (Test-Path $localDir) {
        $fileCount = (Get-ChildItem -Path $localDir -Recurse -File).Count
        if ($fileCount -gt 0) {
            Write-Host "✓ Already exists: $repo ($fileCount files)" -ForegroundColor Green
            Write-Host "  Skipping download.`n" -ForegroundColor Gray
            return $true
        }
    }
    
    Write-Host "`nDownloading repository: $repo" -ForegroundColor Cyan
    Write-Host "To: $localDir`n" -ForegroundColor Gray
    
    huggingface-cli download $repo --local-dir $localDir --local-dir-use-symlinks False
    
    if ($LASTEXITCODE -eq 0) {
        $fileCount = (Get-ChildItem -Path $localDir -Recurse -File).Count
        Write-Host "✓ Downloaded successfully: $repo ($fileCount files)`n" -ForegroundColor Green
        return $true
    } else {
        Write-Host "✗ Failed to download: $repo`n" -ForegroundColor Red
        return $false
    }
}

# Track download status
$downloadResults = @{}

Write-Host "`n=== Downloading Models ===" -ForegroundColor Cyan
Write-Host "Total expected: ~25 GB`n" -ForegroundColor Yellow

Write-Host "`n--- Step 1/4: LTX-2 Model Checkpoint (FP8) ~19 GB ---" -ForegroundColor Cyan
$downloadResults["ltx-2-fp8"] = Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-19b-dev-fp8.safetensors" -localDir "models\ltx-2"

Write-Host "`n--- Step 2/4: Spatial Upscaler ~200 MB ---" -ForegroundColor Cyan
$downloadResults["upscaler"] = Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-spatial-upscaler-x2-1.0.safetensors" -localDir "models\upscalers"

Write-Host "`n--- Step 3/4: Distilled LoRA ~750 MB ---" -ForegroundColor Cyan
$downloadResults["distilled-lora"] = Download-HFFile -repo "Lightricks/LTX-2" -filename "ltx-2-19b-distilled-lora-384.safetensors" -localDir "models\loras"

Write-Host "`n--- Step 4/4: Gemma Text Encoder ~12 GB ---" -ForegroundColor Cyan
Write-Host "⚠ This requires accepting the Gemma license!" -ForegroundColor Yellow
Write-Host "If this fails, visit: https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized`n" -ForegroundColor Gray
$downloadResults["gemma"] = Download-HFRepo -repo "google/gemma-3-12b-it-qat-q4_0-unquantized" -localDir "models\text_encoders\gemma-3-12b-it"

# Summary
Write-Host "`n`n=== Download Summary ===" -ForegroundColor Cyan
$successCount = 0
foreach ($key in $downloadResults.Keys) {
    $status = if ($downloadResults[$key]) { 
        $successCount++
        "✓ SUCCESS" 
    } else { 
        "✗ FAILED" 
    }
    $color = if ($downloadResults[$key]) { "Green" } else { "Red" }
    Write-Host "$status - $key" -ForegroundColor $color
}

Write-Host "`n--- Model Locations ---" -ForegroundColor Cyan
Write-Host "LTX-2 Model: models\ltx-2\" -ForegroundColor Gray
Write-Host "Upscalers: models\upscalers\" -ForegroundColor Gray
Write-Host "Text Encoders: models\text_encoders\" -ForegroundColor Gray
Write-Host "LoRAs: models\loras\" -ForegroundColor Gray

if ($successCount -eq $downloadResults.Count) {
    Write-Host "`n✓ All downloads complete! ($successCount/$($downloadResults.Count))" -ForegroundColor Green
    Write-Host "`n=== Next Steps ===" -ForegroundColor Cyan
    Write-Host "1. Validate setup: python validate_setup.py" -ForegroundColor White
    Write-Host "2. Run smoke test: python run_optimized.py --pipeline distilled --prompt `"test`" --num-frames 9 --height 512 --width 768" -ForegroundColor White
    Write-Host "3. See lookhere.md for full guide`n" -ForegroundColor White
} else {
    Write-Host "`n⚠ Some downloads failed! ($successCount/$($downloadResults.Count) succeeded)" -ForegroundColor Yellow
    Write-Host "`nCheck errors above and:" -ForegroundColor White
    Write-Host "1. Verify HuggingFace authentication: huggingface-cli whoami" -ForegroundColor Gray
    Write-Host "2. Accept Gemma license: https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized" -ForegroundColor Gray
    Write-Host "3. Re-run this script`n" -ForegroundColor Gray
}
