# Window job 2b (2026-11-18 Grok Bot, after the 09:16 power-loss crash): ONE GPU only (GPU1), sequential, interleaved
# A/B FAIE2_QM_MT_LANES=1 vs 2 at L 8/12/16 + single; nvidia-smi power/temp sampled every 1 s.
param([string]$RunDir)
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,index,power.draw,temperature.gpu,utilization.gpu,clocks.sm,memory.used --format=csv -l 1' -NoNewWindow -PassThru -RedirectStandardOutput "$RunDir\power.csv"
$null = $smi.Handle
& "E:\ABU\FAIE2\bench\window\job_mt2_seq.ps1" -RunDir $RunDir -Which all
taskkill /PID $smi.Id /F | Out-Null
"$(Get-Date -Format o) [job] job done" | Out-File -Append "$RunDir\window.log"
