# Builds the FAIE2 appliance package: ONE script, no hand assembly.
# Output: E:\ABU\releases\FAIE2-<version>\ (portable tree + zip + checksums + manifest).
# Usage: powershell -File build_installer.ps1 [-Version 1.0.20261030] [-Out E:\ABU\releases]
param([string]$Version = '', [string]$Out = 'E:\ABU\releases')
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
if (-not $Version) { $Version = '1.0.' + (Get-Date -Format 'yyyyMMdd') }
$Stage = Join-Path $Out "FAIE2-$Version"
$Cache = Join-Path $Out '_cache'
# ALWAYS start from an empty stage: stale files from a previous build would
# ship silently (2026-10-30: 63K node_modules orphans + a manifest mismatch).
if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory -Force $Stage, $Cache | Out-Null

# 1. Hermetic engine check: faie2fn.dll must import ONLY system CRT + kernel DLLs
#    (dumpbin-proven 2026-10-30). No cudart/cublas beside it needed; driver + VC++
#    redist come from the machine. Any new non-system import FAILS the build.
$dll = Join-Path $Root 'engine\faie2fn.dll'
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsroot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$dumpbin = Get-ChildItem "$vsroot\VC\Tools\MSVC" -Filter dumpbin.exe -Recurse | Select-Object -First 1 -ExpandProperty FullName
$deps = & $dumpbin /dependents $dll | Select-String '^\s+\S+\.dll\s*$' | ForEach-Object { $_.Line.Trim().ToLower() }
$allowed = @('msvcp140.dll', 'kernel32.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') + @(
    'api-ms-win-crt-runtime-l1-1-0.dll', 'api-ms-win-crt-convert-l1-1-0.dll',
    'api-ms-win-crt-math-l1-1-0.dll', 'api-ms-win-crt-string-l1-1-0.dll',
    'api-ms-win-crt-heap-l1-1-0.dll')
$bad = $deps | Where-Object { $_ -notin $allowed }
if ($bad) { throw "NEW DLL DEPENDENCY: $($bad -join ', ') -- update spec section 3, do not silently ship" }
"engine deps OK: $($deps.Count) system DLLs, no CUDA sidecars needed"

# 2. Embedded Python 3.11 (python.org only -- NEVER conda; 2026-09-30 lesson)
$pyZip = Join-Path $Cache 'python-3.11.9-embed-amd64.zip'
if (-not (Test-Path $pyZip)) {
    curl.exe -sSL -m 300 -o $pyZip 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip'
}
$pyDir = Join-Path $Stage 'python'
if (Test-Path $pyDir) { Remove-Item $pyDir -Recurse -Force }
New-Item -ItemType Directory -Force $pyDir | Out-Null
Expand-Archive $pyZip $pyDir -Force
$pth = Get-ChildItem $pyDir -Filter 'python311._pth'
# STRUCTURAL hermeticity: list Lib\site-packages explicitly, NEVER enable
# `import site` (site.main would add %APPDATA%/Roaming user site). Launcher
# env vars (PYTHONNOUSERSITE) stay as defense in depth.
$pthLines = (Get-Content $pth.FullName) | Where-Object { $_ -notmatch '^\s*import site\s*$' }
if ($pthLines -notcontains 'Lib\site-packages') { $pthLines += 'Lib\site-packages' }
$pthLines | Set-Content $pth.FullName
$getpip = Join-Path $Cache 'get-pip.py'
if (-not (Test-Path $getpip)) { curl.exe -sSL -m 120 -o $getpip 'https://bootstrap.pypa.io/get-pip.py' }
$env:PYTHONNOUSERSITE = '1'  # hermetic: NEVER resolve from %APPDATA%/Roaming or conda user site
$env:PYTHONPATH = ''
& (Join-Path $pyDir 'python.exe') $getpip --no-warn-script-location
& (Join-Path $pyDir 'python.exe') -m pip install --no-warn-script-location --no-cache-dir `
    'numpy==2.4.2' 'tokenizers==0.23.3' 'Jinja2==3.1.6' 'gguf==0.19.0'
# -E ignores ALL PYTHON* env: proves isolation is structural, not env luck.
& (Join-Path $pyDir 'python.exe') -E -c "import sys; assert not any('Roaming' in p or 'conda' in p.lower() or 'Python311' in p for p in sys.path), sys.path; import numpy,tokenizers,jinja2,gguf; print('wheels OK, structurally hermetic:', sys.path[0])"

# 3. Collect tree (copy-verify; E: archive-bit lesson: never blind rename)
$manifest = @()
function Ship($src, $dst) {
    $d = Join-Path $Stage $dst
    New-Item -ItemType Directory -Force (Split-Path $d) | Out-Null
    Copy-Item $src $d -Force
    $a = (Get-FileHash $src -Algorithm SHA256).Hash
    $b = (Get-FileHash $d -Algorithm SHA256).Hash
    if ($a -ne $b) { throw "copy-verify FAILED: $src" }
    $script:manifest += @{ path = $dst; sha256 = $b; bytes = (Get-Item $d).Length }
}
Ship $dll 'engine\faie2fn.dll'
# Bundle the CRT beside the engine (no "install vcredist" step for users):
# msvcp140 + vcruntime pair from the VS redist (redistributable binaries).
$crt = Get-ChildItem "$vsroot\VC\Redist\MSVC" -Directory | Where-Object { $_.Name -match '^\d+\.' } |
    Sort-Object Name -Descending | Select-Object -First 1
$crtDir = Join-Path $crt.FullName 'x64\Microsoft.VC143.CRT'
foreach ($c in @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')) {
    if (-not (Test-Path (Join-Path $crtDir $c))) { throw "CRT missing from VS redist: $c" }
    Ship (Join-Path $crtDir $c) "engine\$c"
}
"engine CRT bundled from $($crt.Name)"
# serve: ship ONLY what the server loads at runtime -- root files, the backends
# package, the BUILT studio assets. NEVER node_modules/src/tests/logs/caches.
$serveRoot = Join-Path $Root 'serve'
Get-ChildItem $serveRoot -File | Where-Object { $_.Extension -notin @('.log', '.pid') } | ForEach-Object {
    Ship $_.FullName ('serve\' + $_.Name)
}
Get-ChildItem (Join-Path $serveRoot 'fn_backends') -File | ForEach-Object {
    Ship $_.FullName ('serve\fn_backends\' + $_.Name)
}
$dist = Join-Path $serveRoot 'studio\dist'
if (Test-Path $dist) {
    Get-ChildItem $dist -File -Recurse | ForEach-Object {
        Ship $_.FullName ('serve\studio\dist\' + $_.FullName.Substring($dist.Length + 1))
    }
} else { Write-Output 'NOTE: studio/dist not built; server falls back to serve\studio.html' }
Get-ChildItem (Join-Path $Root 'flashnext') -Filter '*.py' | ForEach-Object { Ship $_.FullName ('flashnext\' + $_.Name) }
Get-ChildItem $PSScriptRoot -File | Where-Object { $_.Name -notin @('build_installer.ps1', 'exit_test.ps1') } | ForEach-Object {
    Ship $_.FullName ('appliance\' + $_.Name)
}
$Version | Set-Content (Join-Path $Stage 'VERSION')
$manifest += @{ path = 'VERSION'; sha256 = (Get-FileHash (Join-Path $Stage 'VERSION') -Algorithm SHA256).Hash; bytes = (Get-Item (Join-Path $Stage 'VERSION')).Length }

# 4. Checksums + manifest + zip
$sha = Join-Path $Stage 'checksums.sha256'
Get-ChildItem $Stage -File -Recurse | Where-Object { $_.Name -ne 'checksums.sha256' } | ForEach-Object {
    $rel = $_.FullName.Substring($Stage.Length + 1)
    "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash, $rel
} | Set-Content $sha
@{ version = $Version; built = (Get-Date -Format o); engine_dll_md5 = (Get-FileHash $dll -Algorithm MD5).Hash;
   files = $manifest } | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Stage 'manifest.json')
$zip = "$Stage.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive (Join-Path $Stage '*') $zip -Force
"BUILT: $Stage"
"ZIP: $zip ({0:N1} MB)" -f ((Get-Item $zip).Length / 1MB)
'Next: Inno Setup exe (needs iscc) + exit_test.ps1 on a GPU-free slot.'
