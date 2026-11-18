@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -Xcompiler "/MD /O2 /EHsc" -o "E:\ABU\FAIE2\engine\faie2_hostkv_vramdraft_experiment.dll" "E:\ABU\FAIE2\engine\faie2_hostkv_vramdraft_experiment.cu"
if errorlevel 1 exit /b 2
echo VRAMDRAFT_BUILD_OK
