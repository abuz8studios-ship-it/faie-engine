@echo off
rem FAIE Lab :8366 for conhost --headless launches (no window to close). 2026-11-18 Grok Bot.
cd /d E:\ABU\FAIE2\lab
"C:\Program Files\Python311\python.exe" -u E:\ABU\FAIE2\lab\lab_server.py >> E:\ABU\FAIE2\lab\lab_server.restart_20261118.log 2>&1
echo exit=%errorlevel% >> E:\ABU\FAIE2\lab\lab_server.restart_20261118.log
