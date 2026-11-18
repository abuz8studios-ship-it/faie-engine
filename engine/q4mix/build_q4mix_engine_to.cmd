@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d E:\ABU\FAIE2\engine
if "%OUT%"=="" set OUT=faie2_q4mix_cb.dll
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -Xcompiler "/MD /O2 /EHsc" -o %OUT% faie2_q4mix_experiment.cu
if errorlevel 1 exit /b 2
echo Q4MIX_ENGINE_BUILD_OK
