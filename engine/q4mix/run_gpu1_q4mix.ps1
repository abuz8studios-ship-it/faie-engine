# q4mix (Huihui Q4_K_S, faie2_q4mix.dll) on GPU1: single-stream ref x2, lanes 8/12/16 x2 each, GSM8K 100. 2026-11-17.
$ErrorActionPreference = 'Continue'
$q = 'E:\ABU\FAIE2\engine\q4mix'; $runs = "$q\runs_20261117"; New-Item -ItemType Directory -Force $runs | Out-Null
$py = 'C:\Program Files\Python311\python.exe'
$env:CUDA_VISIBLE_DEVICES = 'GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0'; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:FAIE2_DLL = 'E:\ABU\FAIE2\engine\faie2_q4mix.dll'
$env:LANES_MODEL = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
"start $(Get-Date -Format s)" | Out-File "$runs\gpu1_progress.txt"
& $py "$q\lanes_gate_q4mix.py" ref "$runs\q4mix_ref.json" *> "$runs\q4mix_ref.log"
"ref rc=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append "$runs\gpu1_progress.txt"
& $py "$q\decode_ref.py" "$runs\q4mix_ref.json" *> "$runs\q4mix_ref_text.log"
if (Test-Path "$runs\STOP") { exit 3 }
foreach ($L in 8, 12, 16) {
  & $py "$q\lanes_gate_q4mix.py" lanes "$runs\q4mix_ref.json" $L 4096 *> "$runs\q4mix_lanes_L$L.log"
  "lanes $L rc=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append "$runs\gpu1_progress.txt"
  if (Test-Path "$runs\STOP") { exit 3 }
}
$env:GSM_MODEL = $env:LANES_MODEL
& $py "$q\gsm_eval.py" "$runs\gsm_q4mix.json" 100 *> "$runs\gsm_q4mix.log"
"gsm rc=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append "$runs\gpu1_progress.txt"
"done $(Get-Date -Format s)" | Out-File -Append "$runs\gpu1_progress.txt"
