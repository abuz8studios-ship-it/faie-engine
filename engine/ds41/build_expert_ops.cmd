@echo off
if not exist "%~dp0cuda_tmp" mkdir "%~dp0cuda_tmp"
set TMP=%~dp0cuda_tmp
set TEMP=%~dp0cuda_tmp
pushd "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -std=c++17 -O2 -arch=sm_120 --shared --ftz=false -Xcompiler /MD "%~dp0faie_expert_ops.cu" -o "%~dp0faie_expert_ops.dll"
if errorlevel 1 exit /b 2
echo FAIE_EXPERT_OPS_BUILD_OK
popd
