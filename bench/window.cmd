@echo off
rem The isolated GLM window, run through detach.ps1 so an app update cannot leave the brain down mid-window.
set PATH=C:\Program Files\Python311;C:\Program Files\Python311\Scripts;%PATH%
cd /d E:\ABU\FAIE2
del /q bench\runs\window.done 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -File bench\isolated_baseline.ps1 %* > bench\runs\window.log 2>&1
echo exit=%errorlevel% >> bench\runs\window.log
