<#
.SYNOPSIS
    One-command Windows onboarding for stream-shield:
    1. Creates Python 3.12 virtualenv with CUDA + TensorRT runtime
    2. Downloads & SHA-256 verifies stock PaddleOCR v5 + stream-shield-32m weights
    3. Downloads, SHA-256 verifies, and installs the pre-built OBS plugin (stream-shield-obs.dll)
    4. Runs the RTX GPU self-check & TensorRT engine warmup
.EXAMPLE
    .\scripts\windows\setup.ps1
    .\scripts\windows\setup.ps1 -NoTrt
#>
param(
    [string]$ReleaseTag = "v1.0.0",
    [string]$ObsInstallDir = "C:\Program Files\obs-studio",
    [switch]$NoTrt,
    [switch]$SkipObsPlugin,
    [switch]$SkipCheck
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

Write-Host "==> 1/4 Checking prerequisites (uv, ffmpeg, NVIDIA GPU)" -ForegroundColor Cyan
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv not found. Install it once with: winget install astral-sh.uv"
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg not found on PATH. Install it before live capture with: winget install Gyan.FFmpeg"
}

Write-Host "==> 2/4 Creating Python 3.12 runtime environment" -ForegroundColor Cyan
if ($NoTrt) {
    & uv sync --python 3.12 --extra runtime
} else {
    & uv sync --python 3.12 --extra runtime-trt
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "TensorRT extra install failed; falling back to CUDA runtime (--extra runtime)."
        & uv sync --python 3.12 --extra runtime
    }
}
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }

Write-Host "==> 3/4 Downloading & SHA-256 verifying ONNX models ($ReleaseTag)" -ForegroundColor Cyan
$releaseBase = "https://github.com/yungalgo/stream-shield/releases/download/$ReleaseTag"
& uv run --no-sync python scripts\download_models.py --out models --release-base $releaseBase
if ($LASTEXITCODE -ne 0) { throw "Model download failed" }

if (-not $SkipObsPlugin) {
    Write-Host "==> 4/4 Installing pre-built OBS Studio plugin (stream-shield-obs.dll)" -ForegroundColor Cyan
    $tmpDir = Join-Path $env:TEMP "stream-shield-obs-install"
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

    $zipPath = Join-Path $tmpDir "stream-shield-obs-win64.zip"
    $shaPath = Join-Path $tmpDir "stream-shield-obs-win64.zip.sha256"
    Invoke-WebRequest -Uri "$releaseBase/stream-shield-obs-win64.zip" -OutFile $zipPath -UseBasicParsing
    Invoke-WebRequest -Uri "$releaseBase/stream-shield-obs-win64.zip.sha256" -OutFile $shaPath -UseBasicParsing

    $wantHash = ((Get-Content $shaPath -Raw).Trim().Split()[0]).ToLower()
    $gotHash = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLower()
    if ($gotHash -ne $wantHash) {
        throw "SHA-256 mismatch on stream-shield-obs-win64.zip: expected $wantHash, got $gotHash"
    }
    Write-Host "Verified stream-shield-obs-win64.zip (sha256=$($gotHash.Substring(0,12))...)" -ForegroundColor Green

    Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force
    $dllSrc = Join-Path $tmpDir "stream-shield-obs.dll"
    $pluginDir = Join-Path $ObsInstallDir "obs-plugins\64bit"

    if (Test-Path $pluginDir) {
        try {
            Copy-Item -Force $dllSrc (Join-Path $pluginDir "stream-shield-obs.dll")
            foreach ($oldName in @("privacy-buffer.dll", "screen-redact-obs.dll")) {
                $oldDll = Join-Path $pluginDir $oldName
                if (Test-Path $oldDll) { Remove-Item -Force $oldDll }
            }
            Write-Host "Installed stream-shield-obs.dll into $pluginDir" -ForegroundColor Green
        } catch {
            $localCopy = Join-Path $Root "obs\stream-shield-obs.dll"
            Copy-Item -Force $dllSrc $localCopy
            Write-Warning "Admin rights required to write into $pluginDir."
            Write-Host "Run once in an Administrator PowerShell:" -ForegroundColor Yellow
            Write-Host "  Copy-Item -Force `"$localCopy`" `"$pluginDir\stream-shield-obs.dll`"" -ForegroundColor Yellow
        }
    } else {
        $localCopy = Join-Path $Root "obs\stream-shield-obs.dll"
        Copy-Item -Force $dllSrc $localCopy
        Write-Warning "OBS Studio not found at $ObsInstallDir. Verified DLL saved to $localCopy."
    }
}

if (-not $SkipCheck) {
    Write-Host "`n==> Running GPU self-check & TensorRT engine warmup" -ForegroundColor Cyan
    & .\scripts\windows\run-stream-shield.ps1 -Check
    if ($LASTEXITCODE -ne 0) { throw "Self-check failed" }
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Next:" -ForegroundColor Cyan
Write-Host "  1. (Recommended) Run once as Admin for zero-UAC GPU boost: .\scripts\windows\install-gpu-boost.ps1"
Write-Host "  2. In OBS Studio, add the 'Stream Shield' source (leave Channel ID blank for auto-connect)."
Write-Host "  3. Start live capture: .\scripts\windows\run-stream-shield.ps1 -Capture"
