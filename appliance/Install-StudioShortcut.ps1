# Creates a Start-menu (and optional Desktop) shortcut for the existing FAIE Studio launcher.
# Does not start Studio, the selector, or any GPU worker.
param(
    [string]$Launcher = "C:\Users\wirec\Documents\Codex\2026-11-16\re\outputs\FAIE-Studio\FAIE Studio.exe",
    [switch]$Desktop
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $Launcher)) { throw "FAIE Studio launcher not found: $Launcher" }
$startDir = Join-Path $env:AppData "Microsoft\Windows\Start Menu\Programs\FAIE"
New-Item -ItemType Directory -Force $startDir | Out-Null
function New-Shortcut([string]$Path, [string]$Target, [string]$Args, [string]$WorkDir, [string]$Desc) {
    $w = New-Object -ComObject WScript.Shell
    $s = $w.CreateShortcut($Path)
    $s.TargetPath = $Target
    $s.Arguments = $Args
    $s.WorkingDirectory = $WorkDir
    $s.Description = $Desc
    $s.WindowStyle = 1
    $s.Save()
}
$exeShortcut = Join-Path $startDir "FAIE Studio.lnk"
New-Shortcut $exeShortcut $Launcher "" (Split-Path $Launcher) "FAIE Studio (starts the :8340 controller if it is not already running)"
# UI-only shortcut: open the front-door Studio already served on :8310, no controller start.
$edge = @(
    "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($edge) {
    $uiShortcut = Join-Path $startDir "FAIE Studio (front door UI).lnk"
    New-Shortcut $uiShortcut $edge "--app=http://127.0.0.1:8310/#gpu-control --window-size=1440,1000" (Split-Path $Launcher) "FAIE Studio UI on the :8310 front door. Does not start the :8340 controller or load models."
}
if ($Desktop) {
    Copy-Item $exeShortcut (Join-Path $env:USERPROFILE "Desktop\FAIE Studio.lnk") -Force
}
Write-Output "Start menu: $startDir"
Get-ChildItem $startDir | Select-Object Name, LastWriteTime, Length
