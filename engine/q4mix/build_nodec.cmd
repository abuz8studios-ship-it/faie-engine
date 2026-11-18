@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -DQM_NODEC -Xcompiler "/MD /O2 /EHsc" -o "%~dp0qmma_test_nodec.dll" "%~dp0qmma_test.cu"
if errorlevel 1 exit /b 2
echo NODEC_BUILD_OK
