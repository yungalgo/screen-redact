<#
.SYNOPSIS
    One-time elevated setup so non-admin desktop launches of screen-redact lock NVIDIA boost clocks
    without UAC prompts (preventing Windows PowerMizer P8 210 MHz throttling during live streaming).
.NOTES
    Run once in an Administrator PowerShell window. Clocks are automatically reset to default when
    screen-redact exits.
#>
param(
    [string]$User = $env:USERNAME,
    [int]$MinGraphicsMHz = 1680,
    [int]$MinMemoryMHz = 9501
)

$ErrorActionPreference = "Stop"
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $isAdmin) {
    throw "Run this installer once in an Administrator PowerShell window."
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$onScript = Join-Path $Root "gpu-boost-on.ps1"
$offScript = Join-Path $Root "gpu-boost-off.ps1"

$maxGr = (nvidia-smi --query-gpu=clocks.max.gr --format=csv,noheader,nounits | Select-Object -First 1).Trim()
$maxMem = (nvidia-smi --query-gpu=clocks.max.mem --format=csv,noheader,nounits | Select-Object -First 1).Trim()
if (-not $maxGr) { throw "nvidia-smi not found or no NVIDIA GPU detected." }

$loGr = [Math]::Min($MinGraphicsMHz, [int]$maxGr)
$loMem = [Math]::Min($MinMemoryMHz, [int]$maxMem)

Set-Content -Path $onScript -Encoding ASCII -Value @"
nvidia-smi -lgc $loGr,$maxGr | Out-Null
nvidia-smi -lmc $loMem,$maxMem | Out-Null
"@
Set-Content -Path $offScript -Encoding ASCII -Value @"
nvidia-smi -rgc | Out-Null
nvidia-smi -rmc | Out-Null
"@

$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName "ScreenRedactGpuBoostOn" `
    -Action (New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$onScript`"") `
    -Principal $principal -Settings $settings -Force | Out-Null

Register-ScheduledTask -TaskName "ScreenRedactGpuBoostOff" `
    -Action (New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$offScript`"") `
    -Principal $principal -Settings $settings -Force | Out-Null

# Grant Task Scheduler COM Execute (GRGX) permission directly to the local user SID so non-admin
# launches can trigger ScreenRedactGpuBoostOn/Off with zero UAC prompts.
$sid = (New-Object System.Security.Principal.NTAccount($User)).Translate(
    [System.Security.Principal.SecurityIdentifier]
).Value
$svc = New-Object -ComObject "Schedule.Service"
$svc.Connect()
$folder = $svc.GetFolder("\")
foreach ($name in @("ScreenRedactGpuBoostOn", "ScreenRedactGpuBoostOff")) {
    $task = $folder.GetTask($name)
    $sddl = $task.GetSecurityDescriptor(0xF)
    if ($sddl -notlike "*$sid*") {
        $task.SetSecurityDescriptor($sddl + "(A;;GRGX;;;$sid)", 0)
    }
}

Write-Host "Installed zero-UAC GPU boost tasks for $User ($sid): graphics ${loGr}-${maxGr} MHz, memory ${loMem}-${maxMem} MHz."
