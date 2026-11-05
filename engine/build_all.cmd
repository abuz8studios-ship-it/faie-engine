@echo off
rem One build for every FAIE engine. Output: engine\core\build.
call "%~dp0build_core.cmd" || exit /b 1
call "%~dp0build_packs.cmd" || exit /b 2
echo ALL_OK
