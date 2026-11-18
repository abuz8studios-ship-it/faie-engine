@echo off
cd /d E:\ABU\FAIE2
powershell -NoProfile -ExecutionPolicy Bypass -File E:\ABU\FAIE2\bench\swap_window.ps1 -New E:\ABU\FAIE2\engine\core\build-tune\maya.exe -Tag priority > E:\ABU\FAIE2\bench\runs\swap_priority.log 2>&1
echo exit=%errorlevel% >> E:\ABU\FAIE2\bench\runs\swap_priority.log
