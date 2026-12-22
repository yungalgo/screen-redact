<#
.SYNOPSIS
    One-time elevated setup so non-admin desktop launches of stream-shield lock NVIDIA boost clocks
    without UAC prompts (preventing Windows PowerMizer P8 210 MHz throttling during live streaming).
.NOTES
    Run once in an Administrator PowerShell window. Clocks are automatically reset to default when
    stream-shield exits.
    Security: Tasks invoke the immutable system nvidia-smi.exe directly — NO script files are
    written to any user-writable directory.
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

$smiCmd = Get-Command "nvidia-smi.exe" -ErrorAction Stop
$smiPath = (Resolve-Path $smiCmd.Source).Path
$sysRoot = [Environment]::GetFolderPath("System")
$progFiles = [Environment]::GetFolderPath("ProgramFiles")
if (-not ($smiPath.StartsWith($sysRoot, [StringComparison]::OrdinalIgnoreCase) -or $smiPath.StartsWith($progFiles, [StringComparison]::OrdinalIgnoreCase))) {
    throw "Refusing to register SYSTEM task for nvidia-smi.exe outside System32 / Program Files: $smiPath"
}

$maxGr = (& $smiPath --query-gpu=clocks.max.gr --format=csv,noheader,nounits | Select-Object -First 1).Trim()
$maxMem = (& $smiPath --query-gpu=clocks.max.mem --format=csv,noheader,nounits | Select-Object -First 1).Trim()
if (-not $maxGr -or -not $maxMem) { throw "nvidia-smi not found or no NVIDIA GPU detected." }

$loGr = [Math]::Min($MinGraphicsMHz, [int]$maxGr)
$loMem = [Math]::Min($MinMemoryMHz, [int]$maxMem)

# Clean up any legacy writable script files left by earlier installs.
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
foreach ($legacy in @("gpu-boost-on.ps1", "gpu-boost-off.ps1")) {
    $lp = Join-Path $Root $legacy
    if (Test-Path $lp) { Remove-Item -Force $lp }
}

$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 1)

$onActions = @(
    (New-ScheduledTaskAction -Execute $smiPath -Argument "-lgc $loGr,$maxGr"),
    (New-ScheduledTaskAction -Execute $smiPath -Argument "-lmc $loMem,$maxMem")
)
$offActions = @(
    (New-ScheduledTaskAction -Execute $smiPath -Argument "-rgc"),
    (New-ScheduledTaskAction -Execute $smiPath -Argument "-rmc")
)

Register-ScheduledTask -TaskName "StreamShieldGpuBoostOn" `
    -Action $onActions -Principal $principal -Settings $settings -Force | Out-Null

Register-ScheduledTask -TaskName "StreamShieldGpuBoostOff" `
    -Action $offActions -Principal $principal -Settings $settings -Force | Out-Null

# Grant Task Scheduler COM Execute (GRGX) permission directly to the local user SID so non-admin
# launches can trigger StreamShieldGpuBoostOn/Off with zero UAC prompts.
$sid = (New-Object System.Security.Principal.NTAccount($User)).Translate(
    [System.Security.Principal.SecurityIdentifier]
).Value
$svc = New-Object -ComObject "Schedule.Service"
$svc.Connect()
$folder = $svc.GetFolder("\")
foreach ($name in @("StreamShieldGpuBoostOn", "StreamShieldGpuBoostOff")) {
    $task = $folder.GetTask($name)
    $sddl = $task.GetSecurityDescriptor(0xF)
    if ($sddl -notlike "*$sid*") {
        $task.SetSecurityDescriptor($sddl + "(A;;GRGX;;;$sid)", 0)
    }
}

Write-Host "Installed zero-UAC GPU boost tasks (direct $smiPath, no scripts) for $User ($sid): graphics ${loGr}-${maxGr} MHz, memory ${loMem}-${maxMem} MHz."
