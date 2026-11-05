@echo off
rem FAIE2 appliance lifecycle: FAIE2 start|stop|restart|status [-OneCard N] [-Port 8310]
rem Wraps serve\serve_fn.ps1 (same ports, same pidfile, same health gate).
setlocal
set ROOT=%~dp0..
set ACTION=%1
if "%ACTION%"=="" set ACTION=status
shift
set EXTRA=
rem mode file (serve\logs\mode): glm = GLM owns the box, front door without FN; anything else = FN mode
set MODE=
if exist "%ROOT%\serve\logs\mode" set /p MODE=<"%ROOT%\serve\logs\mode"
set CFG=fn_backends.glm.json
if /i "%MODE%"=="glm" set CFG=fn_backends.glmfast.json
:args
if "%1"=="" goto run
set EXTRA=%EXTRA% %1
shift
goto args
:run
if /i "%ACTION%"=="start" goto dostart
if /i "%ACTION%"=="stop" goto dostop
if /i "%ACTION%"=="restart" goto dorestart
if /i "%ACTION%"=="status" goto dostatus
echo usage: FAIE2 start^|stop^|restart^|status [-OneCard N] [-Port 8310]
exit /b 2
:dostart
echo up > "%ROOT%\serve\logs\watchdog.expect_up"
if exist "%ROOT%\python\python.exe" set FN_PYTHON=%ROOT%\python\python.exe
if defined FN_PYTHON set PYTHONNOUSERSITE=1
if defined FN_PYTHON set PYTHONPATH=
if defined FN_PYTHON set PYTHONHOME=%ROOT%\python
echo %EXTRA% | findstr /i "\-Config" >nul || set EXTRA=%EXTRA% -Config "%ROOT%\serve\%CFG%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\serve\serve_fn.ps1" %EXTRA%
exit /b %errorlevel%
:dostop
del /q "%ROOT%\serve\logs\watchdog.expect_up" 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\serve\serve_fn.ps1" -Stop
exit /b %errorlevel%
:dorestart
del /q "%ROOT%\serve\logs\watchdog.expect_up" 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\serve\serve_fn.ps1" -Stop
echo %EXTRA% | findstr /i "\-Config" >nul || set EXTRA=%EXTRA% -Config "%ROOT%\serve\%CFG%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\serve\serve_fn.ps1" %EXTRA%
set RC=%errorlevel%
echo up > "%ROOT%\serve\logs\watchdog.expect_up"
exit /b %RC%
:dostatus
for /f "tokens=*" %%h in ('curl.exe -s -m 5 http://127.0.0.1:8310/health 2^>nul') do set HEALTH=%%h
if defined HEALTH (echo %HEALTH%) else (echo DOWN: no reply on 127.0.0.1:8310)
if not exist "%ROOT%\serve\logs\fn_server.pid" echo pid=none
if not exist "%ROOT%\serve\logs\fn_server.pid" exit /b 0
set /p PID=<"%ROOT%\serve\logs\fn_server.pid"
echo pid=%PID%
exit /b 0
