# v16 production proof (2026-11-18 Grok Bot, Ahmad YES 12:22 ET). Sequential, ONE GPU at a time:
# 1) GPU1 lanes gate L8 with the installed engine\faie2_q4mix.dll (v16) vs REF4 (v15 single-stream reference) -> identity.
# 2) serving path: temp selector (window config) + temp front door :8319 -> profile qwen3.8-27b-faie2-q4v15 (FAIE2_DLL =
#    engine\faie2_q4mix.dll, now v16) -> real_path.py 2 rounds x 8 code prompts (same harness as the 319.7 baseline).
param([string]$RunDir)
$py = 'C:\Program Files\Python311\python.exe'; $W = 'E:\ABU\FAIE2\bench\window'; $E = 'E:\ABU\FAIE2\engine'
$G0 = 'GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23'; $G1 = 'GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0'
$REF4 = 'E:\ABU\FAIE2\bench\window\runs\20261118_080646\q4v15_ref.json'
$HUI = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
function L($m) { "$(Get-Date -Format o) [v16prove] $m" | Out-File -Append "$RunDir\window.log" }
"$((Get-FileHash "$E\faie2_q4mix.dll").Hash)" | Out-File "$RunDir\dll_sha256.txt"
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,index,power.draw,temperature.gpu,utilization.gpu,clocks.sm,memory.used --format=csv -l 1' -NoNewWindow -PassThru -RedirectStandardOutput "$RunDir\power.csv"
$null = $smi.Handle
$env:CUDA_VISIBLE_DEVICES = $G1; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:FAIE2_DLL = "$E\faie2_q4mix.dll"; $env:LANES_MODEL = $HUI
Remove-Item Env:FAIE2_QM_MT_LANES -ErrorAction SilentlyContinue
$p = Start-Process $py -ArgumentList '"E:\ABU\FAIE2\engine\q4mix\lanes_gate_q4mix.py"', 'lanes', "`"$REF4`"", 8, 4096 -NoNewWindow -PassThru -RedirectStandardOutput "$RunDir\lanes_L8.log" -RedirectStandardError "$RunDir\lanes_L8.err" -WorkingDirectory $RunDir
$null = $p.Handle
if (-not $p.WaitForExit(240000)) { taskkill /PID $p.Id /T /F | Out-Null; L 'lanes L8 TIMEOUT' } else { L "lanes L8 rc=$($p.ExitCode): $((Select-String "$RunDir\lanes_L8.log" -Pattern '^run \d|GATE' | % Line) -join ' / ')" }
if (-not (Test-Path "$RunDir\STOP")) {
  $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES = "$G0,$G1"; Remove-Item Env:FAIE2_HOST_KV, Env:FAIE2_DLL, Env:LANES_MODEL -ErrorAction SilentlyContinue
  $sel = Start-Process $py -ArgumentList '"E:\ABU\FAIE2\serve\faie_model_selector.py"', '--config', "`"$W\selector_window.json`"" -WorkingDirectory 'E:\ABU\FAIE2\serve' -PassThru -WindowStyle Hidden -RedirectStandardOutput "$RunDir\selector_window.out" -RedirectStandardError "$RunDir\selector_window.err"
  $fn = Start-Process $py -ArgumentList '"E:/ABU/FAIE2/serve/fn_server.py"', '--port', '8319', '--ctx', '16384', '--snapshots', '4', '--config', "`"$W\fn_window.json`"" -WorkingDirectory 'E:\ABU\FAIE2\serve' -PassThru -WindowStyle Hidden -RedirectStandardOutput "$RunDir\fn8319.out" -RedirectStandardError "$RunDir\fn8319.err"
  L "temp selector pid $($sel.Id), temp front door :8319 pid $($fn.Id)"
  $end = (Get-Date).AddMinutes(3); do { Start-Sleep 3; $ok = $false; try { $ok = ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8319/v1/models -TimeoutSec 3).StatusCode -eq 200) -and ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8350/health -TimeoutSec 3).StatusCode -eq 200) } catch {} } until ($ok -or (Get-Date) -gt $end)
  L "front door + selector up: $ok"
  $env:RP_PORT = '8319'; $m = 'qwen3.8-27b-faie2-q4v15'; $tag = "win_$(Split-Path $RunDir -Leaf)_v16"
  $p = Start-Process $py -ArgumentList '"E:\ABU\FAIE2\bench\regress_20261117\real_path.py"', $tag, $m, 2, 0 -PassThru -NoNewWindow -RedirectStandardOutput "$RunDir\real_v16.log" -RedirectStandardError "$RunDir\real_v16.err"
  $null = $p.Handle
  if (-not $p.WaitForExit(4 * 60 * 1000)) { L 'real_path over 4 min - killing'; taskkill /PID $p.Id /T /F | Out-Null }
  Copy-Item "E:\ABU\FAIE2\bench\regress_20261117\real_$tag.json" "$RunDir\real_v16.json" -ErrorAction SilentlyContinue
  L "real_path v16 : $((Select-String "$RunDir\real_v16.log" -Pattern 'RUN\d' | % Line) -join ' / ')"
  taskkill /PID $fn.Id /T /F | Out-Null; taskkill /PID $sel.Id /T /F | Out-Null; Start-Sleep 3
}
taskkill /PID $smi.Id /F | Out-Null
L 'job done'
