@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d E:\ABU\FAIE2\engine\q4mix
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -Xcompiler "/MD /O2 /EHsc" -o v13ref\qmma_v13ref.dll v13ref\qmma_test.cu
if errorlevel 1 exit /b 2
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -Xcompiler "/MD /O2 /EHsc" -o qmma_test.dll qmma_test.cu
if errorlevel 1 exit /b 3
echo BOTH_OK
