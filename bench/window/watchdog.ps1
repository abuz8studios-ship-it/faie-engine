# Hard cap: after AfterSec, if the window has not restored, stop it and restore. 2026-11-18 Grok Bot.
param([Parameter(Mandatory)][string]$RunDir, [int]$AfterSec = 1200)
Start-Sleep $AfterSec
if (Test-Path "$RunDir\RESTORED") { exit 0 }
"$(Get-Date -Format o) [watchdog] cap reached, forcing restore" | Out-File -Append "$RunDir\window.log"
New-Item -ItemType File -Force "$RunDir\STOP" | Out-Null
Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'window\.ps1' -and $_.CommandLine -notmatch 'watchdog' } | % { taskkill /PID $_.ProcessId /T /F | Out-Null }
& "$PSScriptRoot\restore.ps1" -RunDir $RunDir -Why watchdog
