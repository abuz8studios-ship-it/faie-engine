@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
for %%N in (2 8) do (
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -DQM_NW_DEF=%%N -Xcompiler "/MD /O2 /EHsc" -o "%~dp0qmma_test_nw%%N.dll" "%~dp0qmma_test.cu" || exit /b 2
)
echo NW_BUILD_OK
