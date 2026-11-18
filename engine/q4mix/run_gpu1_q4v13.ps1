# v13 q4mix (tile-major) on GPU1: ref x2, compare vs 2026-11-17 ref, lanes 8/12/16 (x2 if time), GSM8K 100 if time. 2026-11-18.
$ErrorActionPreference = 'Continue'
$q = 'E:\ABU\FAIE2\engine\q4mix'; $runs = "$q\runs_20261118_v13"
$py = 'C:\Program Files\Python311\python.exe'
$env:CUDA_VISIBLE_DEVICES = 'GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0'; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:FAIE2_DLL = 'E:\ABU\FAIE2\engine\faie2_q4mix.dll'
$env:LANES_MODEL = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
$deadline = [datetime]$args[0]
function P($m) { "$m $(Get-Date -Format s)" | Out-File -Append "$runs\gpu1_progress.txt" }
P 'start'
Set-Location $runs
& $py "$q\lanes_gate_q4mix.py" ref "$runs\q4v13_ref.json" *> "$runs\q4v13_ref.log"; P "ref rc=$LASTEXITCODE"
& $py -c "import json;a=json.load(open(r'$runs\q4v13_ref.json'))['cases'];b=json.load(open(r'$q\runs_20261117\q4mix_ref.json'))['cases'];d=[k for k in b if a.get(k,{}).get('out')!=b[k]['out']];print('v13 ref == 2026-11-17 v5 ref tokens:',not d,'diff:',d)" *> "$runs\ref_vs_prev.log"; P 'cmp'
foreach ($rep in 1,2) {
  foreach ($L in 8, 12, 16) {
    if ((Get-Date) -gt $deadline.AddMinutes(-3) -or (Test-Path "$runs\STOP")) { P "skip lanes $L rep $rep"; continue }
    & $py "$q\lanes_gate_q4mix.py" lanes "$runs\q4v13_ref.json" $L 4096 *> "$runs\q4v13_lanes_L${L}_r$rep.log"; P "lanes $L rep $rep rc=$LASTEXITCODE"
  }
}
if ((Get-Date).AddMinutes(9) -lt $deadline -and -not (Test-Path "$runs\STOP")) {
  $env:GSM_MODEL = $env:LANES_MODEL
  & $py "$q\gsm_eval.py" "$runs\gsm_q4v13.json" 100 *> "$runs\gsm_q4v13.log"; P "gsm rc=$LASTEXITCODE"
} else { P 'skip gsm' }
P 'done'
