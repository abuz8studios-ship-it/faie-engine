# One-command FAIE GPU window (2026-11-18 Grok Bot). Usage: powershell -File window.ps1 [-CapMin 20] [-SkipLanes]
# 1 record cmdlines/GPU state  2 stop the Studio tree (selector + DeepSeek)  3 phase A in parallel (bench harness):
#   GPU1 Q4 v15 ref x2 + lanes 8/12/16, GPU0 Q6_K stable ref x2 + lanes  4 phase B serving path (same chain as the 297.7
#   measurement): client -> temp fn_server :8319 -> temp selector :8350 -> faie2_server worker GPU1, Q6_K / Q4 v13 / Q4 v15,
#   2 runs x 8 code prompts each  5 restore (restore.ps1; a detached watchdog forces it after CapMin no matter what).
param([int]$CapMin = 20, [switch]$SkipLanes)
$ErrorActionPreference = 'Continue'
$W = 'E:\ABU\FAIE2\bench\window'; $py = 'C:\Program Files\Python311\python.exe'
$RunDir = "$W\runs\$(Get-Date -Format yyyyMMdd_HHmmss)"; New-Item -ItemType Directory -Force $RunDir, "$W\selector_logs" | Out-Null
function L($m) { "$(Get-Date -Format o) [window] $m" | Tee-Object -Append "$RunDir\window.log" }
$G0 = 'GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23'; $G1 = 'GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0'
$HUI = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
$Q6 = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf'
$E = 'E:\ABU\FAIE2\engine'
# 1 record
$studio = Get-NetTCPConnection -State Listen -LocalPort 8340 -ErrorAction SilentlyContinue | Select -First 1
if (-not $studio) { L 'Studio :8340 not running - refusing (restore target unknown)'; exit 2 }
$sp = Get-CimInstance Win32_Process -Filter "ProcessId=$($studio.OwningProcess)"
@{cwd = 'C:\Program Files\Python311'; cmd = $sp.CommandLine} | ConvertTo-Json | Set-Content "$RunDir\studio_cmdline.json"
$ids = @($sp.ProcessId); $q = @($sp.ProcessId); while ($q.Count) { $n = @(); foreach ($x in $q) { $n += @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$x" | % ProcessId) }; $ids += $n; $q = $n }
$fd = (Get-NetTCPConnection -State Listen -LocalPort 8310 -ErrorAction SilentlyContinue | Select -First 1).OwningProcess
@($ids + $fd) | % { Get-CimInstance Win32_Process -Filter "ProcessId=$_" | Select ProcessId, ParentProcessId, Name, CommandLine } | ConvertTo-Json | Set-Content "$RunDir\cmdlines_before.json"
try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8350/health -TimeoutSec 5).Content | Set-Content "$RunDir\selector_health_before.json" } catch {}
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | Set-Content "$RunDir\gpu_before.csv"
$wd = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$W\watchdog.ps1`" -RunDir `"$RunDir`" -AfterSec $($CapMin * 60)"; CurrentDirectory = $W}
L "recorded; Studio pid $($sp.ProcessId), tree $($ids -join ','); watchdog pid $($wd.ProcessId) cap $CapMin min"
# 2 stop
$t0 = Get-Date -Format o; Set-Content "$RunDir\interruption_start.txt" $t0
taskkill /PID $sp.ProcessId /T /F | Out-File -Append "$RunDir\window.log"; Start-Sleep 4
L "stopped Studio tree; $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
# 3 phase A (parallel)
$lan = if ($SkipLanes) { '-Lanes 0' } else { '' }
$a1 = Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$W\phaseA_gpu.ps1`" -RunDir `"$RunDir`" -Tag q4v15 -Gpu $G1 -Dll `"$E\faie2_q4mix.dll`" -Model `"$HUI`" -PrevRef `"$E\q4mix\runs_20261118_v13\q4v13_ref.json`"" -PassThru -WindowStyle Hidden
$a0 = Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$W\phaseA_gpu.ps1`" -RunDir `"$RunDir`" -Tag q6k -Gpu $G0 -Dll `"$E\faie2.dll`" -Model `"$Q6`" -LanesDll `"$E\faie2_lanes16_experiment.dll`" -PrevRef `"$E\q4mix\runs_20261118_v13\q6k_ref.json`"" -PassThru -WindowStyle Hidden
foreach ($p in $a1, $a0) { if (-not $p.WaitForExit(9 * 60 * 1000)) { L "phase A job $($p.Id) over 9 min - killing"; taskkill /PID $p.Id /T /F | Out-Null } }
L 'phase A done'
# 4 phase B: serving path
if (-not (Test-Path "$RunDir\STOP")) {
  $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES = "$G0,$G1"; Remove-Item Env:FAIE2_HOST_KV, Env:FAIE2_DLL, Env:LANES_MODEL -ErrorAction SilentlyContinue
  $sel = Start-Process $py -ArgumentList '"E:\ABU\FAIE2\serve\faie_model_selector.py"', '--config', "`"$W\selector_window.json`"" -WorkingDirectory 'E:\ABU\FAIE2\serve' -PassThru -WindowStyle Hidden -RedirectStandardOutput "$RunDir\selector_window.out" -RedirectStandardError "$RunDir\selector_window.err"
  $fn = Start-Process $py -ArgumentList '"E:/ABU/FAIE2/serve/fn_server.py"', '--port', '8319', '--ctx', '16384', '--snapshots', '4', '--config', "`"$W\fn_window.json`"" -WorkingDirectory 'E:\ABU\FAIE2\serve' -PassThru -WindowStyle Hidden -RedirectStandardOutput "$RunDir\fn8319.out" -RedirectStandardError "$RunDir\fn8319.err"
  L "temp selector pid $($sel.Id), temp front door :8319 pid $($fn.Id)"
  $end = (Get-Date).AddMinutes(3); do { Start-Sleep 3; $ok = $false; try { $ok = ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8319/v1/models -TimeoutSec 3).StatusCode -eq 200) -and ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8350/health -TimeoutSec 3).StatusCode -eq 200) } catch {} } until ($ok -or (Get-Date) -gt $end)
  L "front door + selector up: $ok"
  $env:RP_PORT = '8319'
  foreach ($m in 'qwen3.8-27b-faie2', 'qwen3.8-27b-faie2-q4v13', 'qwen3.8-27b-faie2-q4v15') {
    if (Test-Path "$RunDir\STOP") { break }
    $tag = "win_$(Split-Path $RunDir -Leaf)_$m"
    $p = Start-Process $py -ArgumentList '"E:\ABU\FAIE2\bench\regress_20261117\real_path.py"', $tag, $m, 2, 0 -PassThru -NoNewWindow -RedirectStandardOutput "$RunDir\real_$m.log" -RedirectStandardError "$RunDir\real_$m.err"
    if (-not $p.WaitForExit(4 * 60 * 1000)) { L "real_path $m over 4 min - killing"; taskkill /PID $p.Id /T /F | Out-Null }
    Copy-Item "E:\ABU\FAIE2\bench\regress_20261117\real_$tag.json" "$RunDir\real_$m.json" -ErrorAction SilentlyContinue
    L "real_path $m : $((Select-String "$RunDir\real_$m.log" -Pattern 'RUN\d' | % Line) -join ' / ')"
  }
}
# 5 restore
& "$W\restore.ps1" -RunDir $RunDir -Why normal
& $py "$W\summarize.py" $RunDir *>> "$RunDir\window.log"
L "window end; interruption from $t0"
