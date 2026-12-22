<#
.SYNOPSIS
    Build (and optionally install) the native Windows OBS plugin stream-shield-obs.dll.
.DESCRIPTION
    Downloads official OBS Studio libobs headers (cached in obs\.build-cache\), generates a matching
    obs.lib import library from your installed obs.dll (or downloaded OBS x64 zip with -DownloadObsDll),
    compiles stream-shield-obs.dll with MSVC + CMake, and installs it into OBS Studio.
.EXAMPLE
    .\obs\build-obs-dll.ps1
    .\obs\build-obs-dll.ps1 -NoInstall -DownloadObsDll
#>
param(
    [string]$ObsVersion = "33.0.3",
    [string]$ObsInstallDir = "C:\Program Files\obs-studio",
    [switch]$NoInstall,
    [switch]$DownloadObsDll
)

$ErrorActionPreference = "Stop"
$ObsDir = $PSScriptRoot
$CacheDir = Join-Path $ObsDir ".build-cache"
$BuildDir = Join-Path $ObsDir "build"
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

# Locate MSVC toolchain (vcvars64.bat) via vswhere
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "Visual Studio Build Tools not found. Install C++ build tools or download the pre-built stream-shield-obs-win64.zip from GitHub Releases."
}
$vsPath = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1).Trim()
if (-not $vsPath) {
    throw "MSVC C++ x64 toolset not found. Install 'Desktop development with C++' workload."
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "Missing $vcvars" }

# Import MSVC environment into current PowerShell session
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
    }
}

# 1. Obtain official libobs headers from OBS Studio release sources
$SrcDir = Join-Path $CacheDir "obs-studio-$ObsVersion"
$LibObsInc = Join-Path $SrcDir "libobs"
if (-not (Test-Path (Join-Path $LibObsInc "obs-module.h"))) {
    $tarPath = Join-Path $CacheDir "OBS-Studio-$ObsVersion-Sources.tar.gz"
    $srcUrl = "https://github.com/obsproject/obs-studio/releases/download/$ObsVersion/OBS-Studio-$ObsVersion-Sources.tar.gz"
    Write-Host "Downloading OBS Studio $ObsVersion headers <- $srcUrl"
    Invoke-WebRequest -Uri $srcUrl -OutFile $tarPath -UseBasicParsing
    New-Item -ItemType Directory -Force -Path $SrcDir | Out-Null
    tar -xzf $tarPath -C $SrcDir --strip-components=1 "*/libobs"
    if (-not (Test-Path (Join-Path $LibObsInc "obs-module.h"))) {
        tar -xzf $tarPath -C $SrcDir "libobs"
    }
}
if (-not (Test-Path (Join-Path $LibObsInc "obs-module.h"))) {
    throw "Failed to extract libobs headers into $LibObsInc"
}

# Generate minimal obsconfig.h for the target OBS version
$CfgDir = Join-Path $CacheDir "obsconfig"
New-Item -ItemType Directory -Force -Path $CfgDir | Out-Null
$verParts = $ObsVersion.Split(".")
$obsCfg = @"
#pragma once
#define OBS_VERSION "$ObsVersion"
#define OBS_DATA_PATH ""
#define OBS_INSTALL_PREFIX ""
#define OBS_PLUGIN_DESTINATION ""
#define OBS_RELATIVE_PREFIX ""
#define OBS_RELEASE_CANDIDATE 0
#define OBS_BETA 0
#define LIBOBS_API_MAJOR_VER $($verParts[0])
#define LIBOBS_API_MINOR_VER $($verParts[1])
#define LIBOBS_API_PATCH_VER $($verParts[2])
#define HAVE_DBUS 0
#define HAVE_PULSEAUDIO 0
#define USE_XDG 0
"@
Set-Content -Path (Join-Path $CfgDir "obsconfig.h") -Value $obsCfg -Encoding ASCII

# 2. Locate obs.dll (installed OBS Studio or downloaded x64 portable zip)
$obsDll = Join-Path $ObsInstallDir "bin\64bit\obs.dll"
if (-not (Test-Path $obsDll)) {
    if (-not $DownloadObsDll) {
        throw "obs.dll not found at $obsDll. Install OBS Studio or pass -DownloadObsDll."
    }
    $zipDir = Join-Path $CacheDir "obs-bin-$ObsVersion"
    $obsDll = Join-Path $zipDir "bin\64bit\obs.dll"
    if (-not (Test-Path $obsDll)) {
        $zipPath = Join-Path $CacheDir "OBS-Studio-$ObsVersion-Windows-x64.zip"
        $zipUrl = "https://github.com/obsproject/obs-studio/releases/download/$ObsVersion/OBS-Studio-$ObsVersion-Windows-x64.zip"
        Write-Host "Downloading OBS Studio $ObsVersion Win64 zip <- $zipUrl"
        Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
        Expand-Archive -Path $zipPath -DestinationPath $zipDir -Force
    }
}

# 3. Generate obs.lib import library from obs.dll exports
$defPath = Join-Path $CacheDir "obs.def"
$libPath = Join-Path $CacheDir "obs.lib"
$exports = & dumpbin /nologo /exports $obsDll | ForEach-Object {
    if ($_ -match "^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+([A-Za-z_][A-Za-z0-9_@?$]*)") {
        $matches[1]
    }
}
@("LIBRARY obs.dll", "EXPORTS") + $exports | Set-Content -Path $defPath -Encoding ASCII
& lib /nologo /def:$defPath /machine:x64 /out:$libPath
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $libPath)) { throw "Failed to generate obs.lib" }

# 4. Build stream-shield-obs.dll via CMake
if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
& cmake -S $ObsDir -B $BuildDir -G "NMake Makefiles" `
    -DCMAKE_BUILD_TYPE=Release `
    "-DLIBOBS_INCLUDE_DIR=$LibObsInc" `
    "-DLIBOBS_CONFIG_DIR=$CfgDir" `
    "-DLIBOBS_LIBRARY=$libPath"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

& cmake --build $BuildDir
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

$builtDll = Join-Path $BuildDir "stream-shield-obs.dll"
if (-not (Test-Path $builtDll)) { throw "Expected $builtDll was not produced" }
Write-Host "Built $builtDll ($((Get-Item $builtDll).Length) bytes)"

if (-not $NoInstall) {
    $pluginDir = Join-Path $ObsInstallDir "obs-plugins\64bit"
    if (-not (Test-Path $pluginDir)) { throw "OBS plugin folder not found: $pluginDir" }
    Copy-Item -Force $builtDll (Join-Path $pluginDir "stream-shield-obs.dll")
    $oldDll = Join-Path $pluginDir "privacy-buffer.dll"
    if (Test-Path $oldDll) { Remove-Item -Force $oldDll }
    Write-Host "Installed stream-shield-obs.dll into $pluginDir. Restart OBS and add the 'Stream Shield' source."
}
