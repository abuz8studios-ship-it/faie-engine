# Installs the FAIE2 watchdog as a user-logon scheduled task (no admin needed).
# The engine itself must run UNELEVATED for the watchdog to manage it.
# Usage: powershell -File register_watchdog.ps1 [-Uninstall]
param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'
$task = 'FAIE2-watchdog'
if ($Uninstall) { schtasks /delete /tn $task /f; return }
$ps = Join-Path $PSScriptRoot 'watchdog.ps1'
$cmd = "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$ps`""
schtasks /create /tn $task /tr $cmd /sc onlogon /rl limited /f
schtasks /run /tn $task
"watchdog task installed + started. expect_up flag: serve\\logs\\watchdog.expect_up"
"To take the engine down on purpose: FAIE2 stop (it clears the flag first)."
