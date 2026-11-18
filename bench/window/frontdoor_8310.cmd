@echo off
rem FAIE front door :8310 (serve_fn.ps1 arguments + fn_backends.brains.json) for conhost --headless launches. Logs are
rem rotated by the caller (rename, never delete). 2026-11-18 Grok Bot.
cd /d E:\ABU\FAIE2\serve
set FN_PID_FILE=E:\ABU\FAIE2\serve\logs\fn_server.pid
"C:\Program Files\Python311\python.exe" E:\ABU\FAIE2\serve\fn_server.py --port 8310 --ctx 16384 --snapshots 4 --config E:\ABU\FAIE2\serve\fn_backends.brains.json > logs\fn_server.out.log 2> logs\fn_server.err.log
echo exit=%errorlevel% >> logs\fn_server.out.log
