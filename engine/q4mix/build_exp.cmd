@echo off
rem timing-experiment builds of qmma_test.dll: build_exp.cmd <outname> <defines...>   (2026-11-18, Grok Bot)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set OUT=%1
shift
set DEFS=
:loop
if "%1"=="" goto go
set DEFS=%DEFS% -D%1
shift
goto loop
:go
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared %DEFS% -Xcompiler "/MD /O2 /EHsc" -o "%~dp0%OUT%" "%~dp0qmma_test.cu"
if errorlevel 1 exit /b 2
echo EXP_BUILD_OK %OUT% %DEFS%
