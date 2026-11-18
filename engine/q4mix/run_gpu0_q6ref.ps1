# Stable Q6_K faie2.dll single-stream on GPU0, same harness (lanes_gate_q4mix.py ref). 2026-11-18.
$ErrorActionPreference = 'Continue'
$q = 'E:\ABU\FAIE2\engine\q4mix'; $runs = "$q\runs_20261118_v13"
$py = 'C:\Program Files\Python311\python.exe'
$env:CUDA_VISIBLE_DEVICES = 'GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23'; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:FAIE2_DLL = 'E:\ABU\FAIE2\engine\faie2.dll'
$env:LANES_MODEL = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf'
"start $(Get-Date -Format s)" | Out-File "$runs\gpu0_progress.txt"
Set-Location $runs
& $py "$q\lanes_gate_q4mix.py" ref "$runs\q6k_ref.json" *> "$runs\q6k_ref.log"
"ref rc=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append "$runs\gpu0_progress.txt"
