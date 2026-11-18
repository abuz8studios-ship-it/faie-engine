# One GPU's sequence for job_mt2 (2026-11-18 Grok Bot). Interleaved A/B: FAIE2_QM_MT_LANES=1 (v15 behaviour) vs 2 (v16).
param([string]$RunDir, [string]$Which)
$py = 'C:\Program Files\Python311\python.exe'; $q = 'E:\ABU\FAIE2\engine\q4mix'; $E = 'E:\ABU\FAIE2\engine'
$REF4 = 'E:\ABU\FAIE2\bench\window\runs\20261118_080646\q4v15_ref.json'
$HUI = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
function P($m) { "$(Get-Date -Format o) [$Which] $m" | Out-File -Append "$RunDir\window.log" }
$gpu = if ($Which -eq 'g0') { 'GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23' } else { 'GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0' }
$items = @()
$rounds = if ($Which -eq 'all') { @(3) } else { @(1, 2) }
foreach ($r in $rounds) { foreach ($m in 1, 2) {
  if ($Which -eq 'all') {
    foreach ($L in 8, 12, 16) { $items += , @($m, "r3_mt${m}_L$L", 'lanes', "`"$REF4`"", $L, 4096) }
    $items += , @($m, "r3_mt${m}_single", 'ref', "`"$RunDir\single_r3_mt${m}.json`"")
  } elseif ($Which -eq 'g1') {
    $items += , @($m, "r${r}_mt${m}_L8", 'lanes', "`"$REF4`"", 8, 4096)
    $items += , @($m, "r${r}_mt${m}_L12", 'lanes', "`"$REF4`"", 12, 4096)
  } else {
    $items += , @($m, "r${r}_mt${m}_L16", 'lanes', "`"$REF4`"", 16, 4096)
    $items += , @($m, "r${r}_mt${m}_single", 'ref', "`"$RunDir\single_r${r}_mt${m}.json`"")
  } } }
$env:CUDA_VISIBLE_DEVICES = $gpu; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:FAIE2_DLL = "$E\faie2_q4mix_mt2.dll"; $env:LANES_MODEL = $HUI
foreach ($it in $items) {
  if (Test-Path "$RunDir\STOP") { break }
  $env:FAIE2_QM_MT_LANES = "$($it[0])"; $tag = $it[1]
  $a = @("`"$q\lanes_gate_q4mix.py`"") + $it[2..($it.Count - 1)]
  $p = Start-Process $py -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$RunDir\$tag.log" -RedirectStandardError "$RunDir\$tag.err" -WorkingDirectory $RunDir
  $null = $p.Handle
  if (-not $p.WaitForExit(240000)) { taskkill /PID $p.Id /T /F | Out-Null; P "$tag TIMEOUT" } else { P "$tag rc=$($p.ExitCode)" }
}
P 'seq done'

