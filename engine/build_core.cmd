@echo off
rem FAIE core: GLM and DeepSeek engines from engine\core. CPU build only, no GPU needed.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set V=E:\ABU\FAIE2\reference\project-maya\.venv\Scripts
set C=E:\ABU\FAIE2\engine\core
set N=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1
"%V%\cmake.exe" -G Ninja -DCMAKE_MAKE_PROGRAM=%V%\ninja.exe -S %C% -B %C%\build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF "-DCMAKE_CUDA_COMPILER=%N%\bin\nvcc.EXE" "-DCUDAToolkit_ROOT=%N%" -DSTRATA_GGML_DIR=%C%\third_party\llama.cpp || exit /b 3
"%V%\cmake.exe" --build %C%\build --target maya maya-ds4 -j 10 || exit /b 4
echo BUILD_OK
