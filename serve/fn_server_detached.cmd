@echo off
rem FAIE2-FN server on 127.0.0.1:8310, both GPUs, launched outside the Claude app's process tree, with no window:
rem   powershell -NoProfile -File E:\ABU\02_PROJECTS\AHMAD-1\train\detach.ps1 -Name faie2fn -Cmd E:\ABU\FAIE2\serve\fn_server_detached.cmd -Hidden
rem Without -Hidden the console is a visible Windows Terminal window; closing it kills the server (2026-10-28 13:12).
rem Stop: powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1 -Stop  (PID in logs\fn_server.pid)
cd /d E:\ABU\FAIE2\serve
set FN_ONE_CARD=
set FN_PID_FILE=E:\ABU\FAIE2\serve\logs\fn_server.pid
"C:\Program Files\Python311\python.exe" fn_server.py --port 8310 --ctx 16384 --snapshots 4 > logs\fn_server.out.log 2> logs\fn_server.err.log
echo exit=%errorlevel% >> logs\fn_server.out.log
