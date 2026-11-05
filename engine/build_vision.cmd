@echo off
rem FAIE core: maya-vision, the image encoder (llama.cpp mtmd + GLM-5.3-Flash vision tower). Local sources only, no download.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set V=E:\ABU\FAIE2\reference\project-maya\.venv\Scripts
set C=E:\ABU\FAIE2\engine\core
set N=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1
"%V%\python.exe" %C%\tools\vision\glm5next_patch.py %C%\third_party\llama.cpp || exit /b 2
"%V%\python.exe" %C%\tools\vision\glm5v_alias_patch.py %C%\third_party\llama.cpp || exit /b 2
"%V%\cmake.exe" -G Ninja -DCMAKE_MAKE_PROGRAM=%V%\ninja.exe -S %C%\tools\vision -B %C%\build-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=%C%\third_party\llama.cpp -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 "-DCMAKE_CUDA_COMPILER=%N%\bin\nvcc.EXE" "-DCUDAToolkit_ROOT=%N%" || exit /b 3
"%V%\cmake.exe" --build %C%\build-vision --target maya-vision -j 6 || exit /b 4
echo BUILD_OK
