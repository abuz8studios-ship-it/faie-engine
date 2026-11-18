@echo off
rem build_def.cmd <out.dll> "<nvcc -D flags>"   (2026-11-18, Grok Bot)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -shared %~2 -Xcompiler "/MD /O2 /EHsc" -o "%~dp0%~1" "%~dp0qmma_test.cu"
if errorlevel 1 exit /b 2
echo BUILD_DEF_OK %1 %~2
