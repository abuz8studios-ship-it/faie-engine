# Q6_K reference quality (stable engine\faie2.dll, Qwen3.8-27B-ABLITERATED-Q6_K) on GPU0: GSM8K 100. 2026-11-17.
$q = 'E:\ABU\FAIE2\engine\q4mix'; $runs = "$q\runs_20261117"; New-Item -ItemType Directory -Force $runs | Out-Null
$py = 'C:\Program Files\Python311\python.exe'
$env:CUDA_VISIBLE_DEVICES = 'GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23'; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:FAIE2_DLL = 'E:\ABU\FAIE2\engine\faie2.dll'
$env:GSM_MODEL = 'E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf'
"start $(Get-Date -Format s)" | Out-File "$runs\gpu0_progress.txt"
& $py "$q\gsm_eval.py" "$runs\gsm_q6k.json" 100 *> "$runs\gsm_q6k.log"
"gsm rc=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append "$runs\gpu0_progress.txt"
