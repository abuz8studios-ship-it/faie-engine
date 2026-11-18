# Window job 1 for the lanes-throughput work (2026-11-18 Grok Bot). GPU1: Q4 v15 cb build profile + continuous-batching
# gate/bench (static vs cb, same harness). GPU0 in parallel: Q6_K 12-lanes hang investigation with util sampling.
param([string]$RunDir)
$py = 'C:\Program Files\Python311\python.exe'; $q = 'E:\ABU\FAIE2\engine\q4mix'; $E = 'E:\ABU\FAIE2\engine'
$G0 = 'GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23'; $G1 = 'GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0'
$REF4 = 'E:\ABU\FAIE2\bench\window\runs\20261118_080646\q4v15_ref.json'; $REF6 = 'E:\ABU\FAIE2\bench\window\runs\20261118_080646\q6k_ref.json'
function P($m) { "$(Get-Date -Format o) [job] $m" | Out-File -Append "$RunDir\window.log" }
function Run($gpu, $dll, $model, $argList, $log, $cap) {
  $env:CUDA_VISIBLE_DEVICES = $gpu; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:FAIE2_DLL = $dll; $env:LANES_MODEL = $model; $env:CB_OUT = $RunDir
  $p = Start-Process $py -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WorkingDirectory $RunDir
  $null = $p.Handle; return $p }
function Wait($p, $cap, $what) { if (-not $p.WaitForExit($cap * 1000)) { taskkill /PID $p.Id /T /F | Out-Null; P "$what TIMEOUT ${cap}s" } else { P "$what rc=$($p.ExitCode)" } }
$HUI = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
$Q6 = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf'
# GPU0 thread: Q6_K hang probe, as a background powershell with its own sampling
$g0 = Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"E:\ABU\FAIE2\bench\window\q6hang_probe.ps1`" -RunDir `"$RunDir`" -Ref `"$REF6`"" -PassThru -WindowStyle Hidden
$null = $g0.Handle
# GPU1 thread
$p = Run $G1 "$E\faie2_q4mix_cb.dll" $HUI @("`"$q\prof_lanes.py`"", "`"$RunDir\prof_v15cb.json`"", 1, 8, 12, 16) "$RunDir\prof.log"; Wait $p 420 'prof'
foreach ($cfg in @(@(8, 16), @(16, 32), @(12, 24))) {
  if (Test-Path "$RunDir\STOP") { break }
  $p = Run $G1 "$E\faie2_q4mix_cb.dll" $HUI @("`"$q\cb_gate.py`"", "`"$REF4`"", $cfg[0], $cfg[1], 'both') "$RunDir\cb_L$($cfg[0]).log"; Wait $p 480 "cb L$($cfg[0]) N$($cfg[1])"
}
if (-not $g0.WaitForExit(120000)) { taskkill /PID $g0.Id /T /F | Out-Null; P 'q6hang probe killed' }
P 'job done'
