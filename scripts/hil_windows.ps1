param(
    [int]$DelayMs = 2500,
    [string]$OutDir = "C:\stream\hil_out",
    [double]$MaxSeconds = 65,
    [string]$Device = "AVerMedia HD Capture GC573 1",
    [int]$CaptureFps = 60
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPy = "C:\stream\filtered-desktop\.venv-filter\Scripts\python.exe"
$nvBins = Get-ChildItem -Path "C:\stream\filtered-desktop\.venv-filter\Lib\site-packages\nvidia" -Directory -ErrorAction SilentlyContinue |
    ForEach-Object { Join-Path $_.FullName "bin" } | Where-Object { Test-Path $_ }
if ($nvBins) { $env:PATH = (($nvBins -join ";") + ";" + $env:PATH) }

$ffmpeg = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
if (-not $ffmpeg) {
    $cand = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cand) { $ffmpeg = $cand.FullName }
}
if (-not $ffmpeg) { throw "ffmpeg.exe not found" }

Remove-Item -Recurse -Force $OutDir -ErrorAction SilentlyContinue
$env:SCREEN_REDACT_MODEL_DIR = (Resolve-Path (Join-Path $Root "models")).Path
$env:SCREEN_REDACT_CLASSIFIER_DIR = (Resolve-Path (Join-Path $Root "models\ettin_2d")).Path
$env:SCREEN_REDACT_FFMPEG = $ffmpeg
$env:SCREEN_REDACT_CAPTURE_NAME = $Device
$env:SCREEN_REDACT_CAPTURE_FPS = "$CaptureFps"
$env:PYTHONUNBUFFERED = "1"

& $VenvPy (Join-Path $Root "scripts\hil_capture_audit.py") `
    --out-dir $OutDir `
    --delay-ms $DelayMs `
    --max-seconds $MaxSeconds
exit $LASTEXITCODE
