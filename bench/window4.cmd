@echo off
rem The profile and graph-capture window, run through detach.ps1 so an app update cannot leave GLM down mid-window.
set PATH=C:\Program Files\Python311;C:\Program Files\Python311\Scripts;%PATH%
cd /d E:\ABU\FAIE2
del /q bench\runs\profile_window.done 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -File bench\profile_window.ps1 > bench\runs\window4.log 2>&1
echo exit=%errorlevel% >> bench\runs\window4.log
