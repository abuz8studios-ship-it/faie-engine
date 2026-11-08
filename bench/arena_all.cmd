@echo off
rem ABUZ8 Arena v2 chain, for train\detach.ps1: arena_all.cmd <out folder>
if not exist "%~1" mkdir "%~1"
powershell -NoProfile -ExecutionPolicy Bypass -File E:\ABU\FAIE2\bench\arena_all.ps1 -Out "%~1" >> "%~1\arena_all.console.log" 2>&1
echo exit=%errorlevel% >> "%~1\arena_all.console.log"
