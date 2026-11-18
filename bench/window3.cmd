@echo off
rem The clean-card window, run through detach.ps1 so an app update cannot leave the brains down mid-window.
set PATH=C:\Program Files\Python311;C:\Program Files\Python311\Scripts;%PATH%
cd /d E:\ABU\FAIE2
del /q bench\runs\window3.done 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -File bench\clean_window.ps1 > bench\runs\window3.log 2>&1
echo exit=%errorlevel% >> bench\runs\window3.log
