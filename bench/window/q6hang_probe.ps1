# Q6_K 12-lanes hang probe on GPU0 (2026-11-18 Grok Bot): repeat the timed-out case with nvidia-smi sampling every 2 s,
# then neighbours (L 11, 13 with the lanes16 DLL; L12 with the dedicated lanes12 DLL). 100 s cap each.
param([string]$RunDir, [string]$Ref)
$py = 'C:\Program Files\Python311\python.exe'; $q = 'E:\ABU\FAIE2\engine\q4mix'; $E = 'E:\ABU\FAIE2\engine'
$env:CUDA_VISIBLE_DEVICES = 'GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23'; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:LANES_MODEL = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf'
function P($m) { "$(Get-Date -Format o) [q6hang] $m" | Out-File -Append "$RunDir\window.log" }
foreach ($c in @(@(12, 'faie2_lanes16_experiment.dll'), @(11, 'faie2_lanes16_experiment.dll'), @(13, 'faie2_lanes16_experiment.dll'), @(12, 'faie2_lanes12_experiment.dll'))) {
  if (Test-Path "$RunDir\STOP") { break }
  $L = $c[0]; $env:FAIE2_DLL = "$E\$($c[1])"; $tag = "q6_L${L}_$($c[1] -replace '\.dll','')"
  $p = Start-Process $py -ArgumentList "`"$q\lanes_gate_q4mix.py`"", 'lanes', "`"$Ref`"", $L, 4096 -NoNewWindow -PassThru -RedirectStandardOutput "$RunDir\$tag.log" -RedirectStandardError "$RunDir\$tag.err" -WorkingDirectory $RunDir
  $null = $p.Handle; $t0 = Get-Date
  while (-not $p.HasExited -and ((Get-Date) - $t0).TotalSeconds -lt 100) {
    "$([int]((Get-Date) - $t0).TotalSeconds)s $((nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader) -join '')" | Out-File -Append "$RunDir\$tag.smi"
    Start-Sleep 2 }
  if (-not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null; P "$tag TIMEOUT 100s" } else { P "$tag rc=$($p.ExitCode) in $([int]((Get-Date) - $t0).TotalSeconds)s" }
}
