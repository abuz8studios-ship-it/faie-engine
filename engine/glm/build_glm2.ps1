# Build faie_glm2.exe (FAIE-GLM): CUDA 13.1 for sm_120 + the AVX-512/OpenMP CPU lane. No GPU needed to build.
param([string] $Out = 'faie_glm2.exe')   # another name builds beside a running engine
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$vc = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$cuda = if ($env:CUDA_PATH_V13_1) { $env:CUDA_PATH_V13_1 } else { 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1' }
$nvcc = Join-Path $cuda 'bin\nvcc.exe'
$cmd = "call `"$vc`" >nul && cd /d `"$here`" && `"$nvcc`" -O3 -std=c++17 -arch=sm_120 -lineinfo " +
       "-Xcompiler `"/MD /O2 /EHsc /openmp /arch:AVX512`" -o $Out faie_glm2.cu glm_cpu.cpp"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "nvcc failed ($LASTEXITCODE)" }
"built $here\$Out"
