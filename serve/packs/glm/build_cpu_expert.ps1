# Build cpu_expert.exe (MSVC, AVX-512, OpenMP). No GPU, no live-engine risk.
$ErrorActionPreference = 'Stop'
$vc = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
cmd /c "call `"$vc`" >nul && cd /d `"$PSScriptRoot`" && cl /nologo /O2 /EHsc /arch:AVX512 /openmp /fp:fast cpu_expert.cpp /Fe:cpu_expert.exe"
if ($LASTEXITCODE -ne 0) { throw "cl failed ($LASTEXITCODE)" }
"built $PSScriptRoot\cpu_expert.exe"
