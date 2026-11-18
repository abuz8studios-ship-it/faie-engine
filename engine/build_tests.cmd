@echo off
rem FAIE core regression tests: GLM kernel parity and row tests in engine\core\build\tests (ignored by git), separate from
rem the engine binaries. CPU build only; it does not touch a running engine.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set V=E:\ABU\FAIE2\reference\project-maya\.venv\Scripts
set C=E:\ABU\FAIE2\engine\core
"%V%\cmake.exe" -G Ninja -DCMAKE_MAKE_PROGRAM=%V%\ninja.exe -S %C% -B %C%\build\tests -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GGML_DIR=%C%\third_party\llama.cpp -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON || exit /b 3
"%V%\cmake.exe" --build %C%\build\tests -j 10 --target sampler_parity glm_hc_parity glm_kda_parity glm_ffn_parity glm_dsa_parity glm_kv_stream_parity glm_layer_parity glm_model_test glm_memory_test glm_split_devices_test glm_moe_rows_test glm_rows_kernels_test glm_rows_attn_test glm_mv_nt_test -- -k 0
echo BUILD_DONE %ERRORLEVEL%
