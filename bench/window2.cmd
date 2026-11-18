@echo off
rem The cold-cache and context window, run through detach.ps1 so an app update cannot leave the brain down mid-window.
set PATH=C:\Program Files\Python311;C:\Program Files\Python311\Scripts;%PATH%
cd /d E:\ABU\FAIE2
del /q bench\runs\window2.done 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -File bench\cache_and_context.ps1 %* > bench\runs\window2.log 2>&1
echo exit=%errorlevel% >> bench\runs\window2.log
