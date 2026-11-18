# Generic GPU window around a job script (2026-11-18 Grok Bot). Usage:
#   powershell -File job_window.ps1 -Job <job.ps1> [-Tag name] [-CapMin 30]
# Refuses to start while another window is active: a watchdog.ps1 process whose run dir has no RESTORED, or a WINDOW.lock
# that says "held" for a run dir without RESTORED. Records cmdlines, stops the Studio tree, runs the job with
# -RunDir, then restore.ps1 (the detached watchdog forces the restore after CapMin). The lock is released by rewriting it.
param([Parameter(Mandatory)][string]$Job, [string]$Tag = 'job', [int]$CapMin = 30)
$ErrorActionPreference = 'Continue'
$W = 'E:\ABU\FAIE2\bench\window'; $lock = "$W\WINDOW.lock"
function Active() {
  $a = @()
  Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'watchdog\.ps1' -and $_.CommandLine -match '-RunDir\s+"([^"]+)"' } | % {
    $rd = [regex]::Match($_.CommandLine, '-RunDir\s+"([^"]+)"').Groups[1].Value; if (-not (Test-Path "$rd\RESTORED")) { $a += "watchdog $($_.ProcessId) $rd" } }
  if (Test-Path $lock) { $l = Get-Content $lock -Raw; if ($l -match '^held (\S+)') { $rd = $Matches[1]; if (-not (Test-Path "$rd\RESTORED")) { $a += "lock $l" } } }
  return $a
}
$act = Active
if ($act) { "$(Get-Date -Format o) refusing: another window is active: $($act -join '; ')"; exit 4 }
$RunDir = "$W\runs\$(Get-Date -Format yyyyMMdd_HHmmss)_$Tag"; New-Item -ItemType Directory -Force $RunDir | Out-Null
Set-Content $lock "held $RunDir $(Get-Date -Format o) job=$Job"
function L($m) { "$(Get-Date -Format o) [$Tag] $m" | Tee-Object -Append "$RunDir\window.log" }
$studio = Get-NetTCPConnection -State Listen -LocalPort 8340 -ErrorAction SilentlyContinue | Select -First 1
if (-not $studio) { L 'Studio :8340 not running - refusing (restore target unknown)'; Set-Content $lock "released $RunDir (refused)"; exit 2 }
$sp = Get-CimInstance Win32_Process -Filter "ProcessId=$($studio.OwningProcess)"
@{cwd = 'C:\Program Files\Python311'; cmd = $sp.CommandLine} | ConvertTo-Json | Set-Content "$RunDir\studio_cmdline.json"
$ids = @($sp.ProcessId); $q = @($sp.ProcessId); while ($q.Count) { $n = @(); foreach ($x in $q) { $n += @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$x" | % ProcessId) }; $ids += $n; $q = $n }
@($ids) | % { Get-CimInstance Win32_Process -Filter "ProcessId=$_" | Select ProcessId, ParentProcessId, Name, CommandLine } | ConvertTo-Json | Set-Content "$RunDir\cmdlines_before.json"
try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8350/health -TimeoutSec 5).Content | Set-Content "$RunDir\selector_health_before.json" } catch {}
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | Set-Content "$RunDir\gpu_before.csv"
$wd = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$W\watchdog.ps1`" -RunDir `"$RunDir`" -AfterSec $($CapMin * 60)"; CurrentDirectory = $W}
L "recorded; Studio pid $($sp.ProcessId), tree $($ids -join ','); watchdog pid $($wd.ProcessId) cap $CapMin min; job $Job"
Set-Content "$RunDir\interruption_start.txt" (Get-Date -Format o)
taskkill /PID $sp.ProcessId /T /F | Out-File -Append "$RunDir\window.log"; Start-Sleep 4
L "stopped Studio tree; $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
$p = Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$Job`" -RunDir `"$RunDir`"" -PassThru -WindowStyle Hidden
$null = $p.Handle
if (-not $p.WaitForExit(($CapMin - 4) * 60 * 1000)) { L "job over $($CapMin - 4) min - killing"; taskkill /PID $p.Id /T /F | Out-Null }
L "job exit $($p.ExitCode)"
& "$W\restore.ps1" -RunDir $RunDir -Why normal
Set-Content $lock "released $RunDir $(Get-Date -Format o) restored=$(Test-Path "$RunDir\RESTORED")"
L 'window end'
