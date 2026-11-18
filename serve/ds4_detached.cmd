@echo off
rem FAIE DeepSeek boot for train\detach.ps1; output in serve\logs\ds4_boot.log
powershell -NoProfile -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_ds4.ps1 > E:\ABU\FAIE2\serve\logs\ds4_boot.log 2>&1
echo exit=%errorlevel% >> E:\ABU\FAIE2\serve\logs\ds4_boot.log
