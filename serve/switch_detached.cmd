@echo off
rem Run switch_brain.ps1 outside the Claude app tree (launch via AHMAD-1\train\detach.ps1). Args: what follows -To.
rem Each run writes its own log: a server started by the switch inherits the log handle and locks it (batch-chain trap).
cd /d E:\ABU\FAIE2\serve
set LOG=logs\switch_%RANDOM%%RANDOM%.log
echo %LOG%> logs\switch_detached.latest
echo %date% %time% start -To %* > %LOG%
powershell -NoProfile -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\switch_brain.ps1 -To %* >> %LOG% 2>&1
echo %date% %time% exit=%errorlevel% >> %LOG%
