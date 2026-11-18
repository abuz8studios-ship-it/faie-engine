# Window job 2 (2026-11-18 Grok Bot): v16 32-row CTAs for nt > 8, interleaved A/B on the 08:06 harness. GPU1: L8/L12, GPU0: L16 + single.
param([string]$RunDir)
$g0 = Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"E:\ABU\FAIE2\bench\window\job_mt2_seq.ps1`" -RunDir `"$RunDir`" -Which g0" -PassThru -WindowStyle Hidden
$null = $g0.Handle
& "E:\ABU\FAIE2\bench\window\job_mt2_seq.ps1" -RunDir $RunDir -Which g1
if (-not $g0.WaitForExit(900000)) { taskkill /PID $g0.Id /T /F | Out-Null; "$(Get-Date -Format o) [job] g0 killed" | Out-File -Append "$RunDir\window.log" }
"$(Get-Date -Format o) [job] job done" | Out-File -Append "$RunDir\window.log"
