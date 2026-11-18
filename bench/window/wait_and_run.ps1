# Wait until no other window is active and Studio's selector is ready, then run job_window.ps1 (2026-11-18 Grok Bot).
param([Parameter(Mandatory)][string]$Job, [string]$Tag = 'job', [int]$CapMin = 30, [int]$MaxWaitMin = 90)
$log = "E:\ABU\FAIE2\bench\window\wait_and_run.log"; $end = (Get-Date).AddMinutes($MaxWaitMin)
while ((Get-Date) -lt $end) {
  $busy = Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'watchdog\.ps1' -and $_.CommandLine -match '-RunDir\s+"([^"]+)"' } | ? { -not (Test-Path ([regex]::Match($_.CommandLine, '-RunDir\s+"([^"]+)"').Groups[1].Value + '\RESTORED')) }
  $ready = $false; try { $h = (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8350/health -TimeoutSec 5).Content | ConvertFrom-Json; $ready = $h.state -eq 'ready' -and -not $h.busy } catch {}
  $studio = Get-NetTCPConnection -State Listen -LocalPort 8340 -ErrorAction SilentlyContinue
  if (-not $busy -and $ready -and $studio) { "$(Get-Date -Format o) clear; starting $Job" | Out-File -Append $log
    & powershell -NoProfile -ExecutionPolicy Bypass -File "E:\ABU\FAIE2\bench\window\job_window.ps1" -Job $Job -Tag $Tag -CapMin $CapMin *>> $log; exit 0 }
  "$(Get-Date -Format o) waiting: other window=$([bool]$busy) selector ready=$ready studio=$([bool]$studio)" | Out-File -Append $log
  Start-Sleep 30 }
"$(Get-Date -Format o) gave up after $MaxWaitMin min" | Out-File -Append $log
