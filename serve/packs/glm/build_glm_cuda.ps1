# Build a GLM pack CUDA test exe (no DLL swap, no live-engine risk).
# Usage: .\build_glm_cuda.ps1 <name-without-ext>
param([string]$Name = 'router_cuda')
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$vc = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vc)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $root = & $vswhere -latest -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($root) { $vc = Join-Path $root 'VC\Auxiliary\Build\vcvars64.bat' }
    }
}
if (-not (Test-Path $vc)) { throw 'VS2022 C++ tools not found' }
$cuda = if ($env:CUDA_PATH_V13_1) { $env:CUDA_PATH_V13_1 } else { 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1' }
$nvcc = Join-Path $cuda 'bin\nvcc.exe'
if (-not (Test-Path $nvcc)) { throw "CUDA 13.1 not found ($nvcc)" }
$cmd = "call `"$vc`" >nul && `"$nvcc`" -O3 -std=c++17 -arch=sm_120 -lineinfo -Xcompiler `"/MD /O2 /EHsc`" -o `"$here\$Name.exe`" `"$here\$Name.cu`""
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "nvcc failed ($LASTEXITCODE)" }
"built $here\$Name.exe"
