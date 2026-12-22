<#
.SYNOPSIS
    Launch screen-redact live DirectShow capture -> fail-closed Gate -> OBS Screen Redact source.
.EXAMPLE
    .\scripts\windows\run-screen-redact.ps1 -Check
    .\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1"
#>
param(
    [switch]$Slate,
    [switch]$Capture,
    [switch]$Check,
    [switch]$DebugOverlay,
    [string]$Device = "AVerMedia HD Capture GC573 1",
    [int]$CaptureFps = 60,
    [ValidateSet("slate","red","black")]
    [string]$MaskColor = "slate",
    [string]$VenvPython = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

if (-not $VenvPython) {
    $VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
}
if (-not (Test-Path $VenvPython)) {
    throw "Python virtualenv not found at $VenvPython. Run: uv sync --python 3.12 --extra runtime"
}

$SitePkgs = Join-Path (Split-Path (Split-Path $VenvPython -Parent) -Parent) "Lib\site-packages"
$nvBins = Get-ChildItem -Path (Join-Path $SitePkgs "nvidia") -Directory -ErrorAction SilentlyContinue |
    ForEach-Object { Join-Path $_.FullName "bin" } | Where-Object { Test-Path $_ }
$trtLib = Join-Path $SitePkgs "tensorrt_libs"
if (Test-Path $trtLib) { $nvBins = @($trtLib) + @($nvBins) }
if ($nvBins) { $env:PATH = (($nvBins -join ";") + ";" + $env:PATH) }

$env:SCREEN_REDACT_MODEL_DIR = (Resolve-Path (Join-Path $Root "models")).Path
$env:SCREEN_REDACT_CLASSIFIER_DIR = (Resolve-Path (Join-Path $Root "models\ettin_2d")).Path
$blocklist = Join-Path $Root "blocklist.txt"
if (Test-Path $blocklist) { $env:SCREEN_REDACT_BLOCKLIST = $blocklist }
$allowlist = Join-Path $Root "allowlist.txt"
if (Test-Path $allowlist) { $env:SCREEN_REDACT_ALLOWLIST = $allowlist }

if ($Check) {
    & $VenvPython -m screen_redact.live --check
    exit $LASTEXITCODE
}

# PowerShell 5.1 & 7+ compatible CSPRNG channel ID synced to %LOCALAPPDATA%\screen-redact\channel.txt
# so the OBS "Screen Redact" source auto-connects with zero copy-pasting when Channel ID is blank.
$autoDir = Join-Path $env:LOCALAPPDATA "screen-redact"
$autoChannelFile = Join-Path $autoDir "channel.txt"
$localChannelFile = Join-Path $Root "channel.txt"

if (Test-Path $localChannelFile) {
    $ch = (Get-Content $localChannelFile -Raw).Trim()
} elseif (Test-Path $autoChannelFile) {
    $ch = (Get-Content $autoChannelFile -Raw).Trim()
} else {
    $bytes = New-Object byte[] 16
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $ch = -join ($bytes | ForEach-Object { $_.ToString("x2") })
}
if (-not (Test-Path $autoDir)) { New-Item -ItemType Directory -Force -Path $autoDir | Out-Null }
Set-Content -Path $autoChannelFile -Value $ch -Encoding ASCII -NoNewline
$env:SCREEN_REDACT_CHANNEL = $ch

switch ($MaskColor) {
    "slate" { $env:SCREEN_REDACT_MASK_RGB = "26,30,34"; $env:SCREEN_REDACT_MASK_BORDER_RGB = "64,72,80" }
    "red"   { $env:SCREEN_REDACT_MASK_RGB = "180,24,24"; $env:SCREEN_REDACT_MASK_BORDER_RGB = "255,90,90" }
    "black" { $env:SCREEN_REDACT_MASK_RGB = "0,0,0"; $env:SCREEN_REDACT_MASK_BORDER_RGB = "0,0,0" }
}

if ($Slate) {
    & $VenvPython -m screen_redact.live --slate
    exit $LASTEXITCODE
}

if (-not $Capture) {
    Write-Host "Specify -Check, -Slate, or -Capture."
    exit 1
}

$ffmpeg = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
if (-not $ffmpeg) { throw "ffmpeg.exe not found on PATH. Install with: winget install Gyan.FFmpeg" }

$env:SCREEN_REDACT_FFMPEG = $ffmpeg
$env:SCREEN_REDACT_CAPTURE_NAME = $Device
$env:SCREEN_REDACT_CAPTURE_FPS = "$CaptureFps"

$pyArgs = @("-m", "screen_redact.live", "--capture")
if ($DebugOverlay) { $pyArgs += "--debug-overlay" }
& $VenvPython @pyArgs
exit $LASTEXITCODE
