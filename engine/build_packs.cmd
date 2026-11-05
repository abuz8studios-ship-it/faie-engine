@echo off
rem 27B and Flash-Next from their sources, into engine\core\build. Does not touch the live DLLs.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set N=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe
set E=E:\ABU\FAIE2\engine
"%N%" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -Xcompiler "/MD /O2 /EHsc" -o "%E%\core\build\faie2.dll" "%E%\faie2.cu" || exit /b 5
"%N%" -O3 -std=c++17 -arch=sm_120 -lineinfo -shared -Xcompiler "/MD /O2 /EHsc" -o "%E%\core\build\faie2fn.dll" "%E%\faie2fn.cu" || exit /b 6
echo PACKS_OK
