# Installs the GLM server (llama.cpp :8312) as a user-logon scheduled task.
# Delayed 3 min so FAIE2-FN boots FIRST (cohabitation law: FN needs 52GB
# VRAM + 30GB pinned RAM; GLM takes the scraps). No watchdog yet: if
# llama-server dies, re-run serve_glm.ps1 (or this task) by hand.
# Usage: powershell -File register_glm.ps1 [-Uninstall]
param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'
$task = 'FAIE2-glm'
if ($Uninstall) { schtasks /delete /tn $task /f; return }
$ps = Join-Path (Split-Path $PSScriptRoot -Parent) 'serve\serve_glm.ps1'
$cmd = "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$ps`" -Ngl 2 -Ctx 2048"
schtasks /create /tn $task /tr $cmd /sc onlogon /delay 0003:00 /rl limited /f
"glm task installed (starts 3 min after logon). To start now: serve\\serve_glm.ps1"
