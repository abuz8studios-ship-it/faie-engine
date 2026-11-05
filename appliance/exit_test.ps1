# FAIE2 appliance exit test: fresh folder + stripped PATH + double-click equivalent.
# Proves the hermetic rule (no conda, no system python, no PATH dependence).
# Needs: NVIDIA driver, VC++ 2022 redist, a GPU slot (stops nothing itself --
# run AFTER fn_stop.cmd freed the cards, or on a second machine with weights).
# Usage: powershell -File exit_test.ps1 -Package E:\ABU\releases\FAIE2-1.0.X.zip -ModelDir E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated [-Port 8311] [-OneCard 1]
param([string]$Package = '', [string]$ModelDir = '', [int]$Port = 8311, [string]$OneCard = '')
$ErrorActionPreference = 'Stop'
if (-not $Package -or -not $ModelDir) { throw 'usage: exit_test.ps1 -Package <zip> -ModelDir <weights dir> [-Port 8311] [-OneCard 1]' }
$Work = Join-Path ([IO.Path]::GetTempPath()) ('faie2_exit_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Force $Work | Out-Null
"work dir: $Work"

# 1. Fresh + stripped: minimal PATH, no python visible
$env:PATH = 'C:\Windows\System32;C:\Windows'
try { $null = Get-Command python -ErrorAction Stop; throw 'FAIL: a python leaks into the stripped PATH' }
catch [System.Management.Automation.CommandNotFoundException] { 'PATH stripped: no python visible -- OK' }

# 2. Extract + checksum-verify every file
Expand-Archive $Package (Join-Path $Work 'pkg') -Force
$pkg = Join-Path $Work 'pkg'  # the builder zips the stage CONTENTS: no wrapper folder
if (-not (Test-Path (Join-Path $pkg 'checksums.sha256'))) {
    $sub = Get-ChildItem $pkg -Directory | Select-Object -First 1 -ExpandProperty FullName
    if ($sub -and (Test-Path (Join-Path $sub 'checksums.sha256'))) { $pkg = $sub }
}
if (-not (Test-Path (Join-Path $pkg 'checksums.sha256'))) { throw 'FAIL: no checksums.sha256 in package' }
"package root: $pkg"
$fail = 0
Get-Content (Join-Path $pkg 'checksums.sha256') | ForEach-Object {
    $h, $f = $_ -split '  ', 2
    $real = (Get-FileHash (Join-Path $pkg $f) -Algorithm SHA256).Hash
    if ($real -ne $h) { "MISMATCH: $f"; $script:fail++ }
}
if ($fail) { throw "FAIL: $fail checksum mismatches" }
'checksums: all match -- OK'

# 3. Preflight: driver + bundled CRT + VRAM
nvidia-smi -L | Out-Null
'driver: nvidia-smi answers -- OK'
# CRT must ship WITH the package (engine\msvcp140.dll + engine\vcruntime140*.dll),
# never assumed from the machine. (NativeLibrary-based load probing is off the
# table: this runs on Windows PowerShell 5.1, which has no such type. The real
# load proof is the engine boot in step 4.)
foreach ($c in @('engine\msvcp140.dll', 'engine\vcruntime140.dll', 'engine\vcruntime140_1.dll',
                 'python\vcruntime140.dll')) {
    if (-not (Test-Path (Join-Path $pkg $c))) { throw "FAIL: $c missing from package" }
}
'CRT: bundled set present -- OK (engine boot below is the true load proof)'
$free = nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits
"VRAM free (MiB): $($free -join ', ')"

# 4. Boot the packaged server (its OWN embedded python, hermetic PATH)
$py = Join-Path $pkg 'python\python.exe'
& $py --version
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPATH = ''
$env:PYTHONHOME = Join-Path $pkg 'python'
& $py -c "import sys; assert not any('Roaming' in p or 'conda' in p.lower() or 'Python311' in p for p in sys.path), sys.path; print('hermetic sys.path -- OK')"
$env:FN_MODEL = Join-Path $ModelDir 'IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf'
if ($OneCard -ne '') { $env:FN_ONE_CARD = $OneCard }
$serv = Join-Path $pkg 'serve\fn_server.py'
$out = Join-Path $Work 'srv.out.log'
$err = Join-Path $Work 'srv.err.log'
$p = Start-Process $py -ArgumentList @($serv, '--port', "$Port", '--ctx', '16384', '--snapshots', '4') `
    -WorkingDirectory (Join-Path $pkg 'serve') -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $out -RedirectStandardError $err
"server pid: $($p.Id)"
try {
    $deadline = (Get-Date).AddSeconds(600)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        $h = curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null
        if ($h -match '"status":\s*"ok"') { $ready = $true; break }
        if ($p.HasExited) { Get-Content $out -Tail 30; throw "server exited code $($p.ExitCode); see $err" }
        Start-Sleep 5
    }
    if (-not $ready) { throw 'FAIL: /health never ok within 600 s' }
    '/health ok -- engine answers from the fresh folder'

    # 5. One real completion
    # NOTE: 200-token budget, not 20 -- the model thinks on the default path and
    # a 20-token budget dies mid-thought (finish:length, empty content).
    $body = @{ model = 'qwen3.8-flash-next-faie2fn'; max_tokens = 200;
        messages = @(@{ role = 'user'; content = 'Say hello in one sentence.' }) } | ConvertTo-Json -Depth 5
    $tmp = Join-Path $Work 'req.json'
    $body | Set-Content $tmp -Encoding ascii
    $r = curl.exe -s -m 120 "http://127.0.0.1:$Port/v1/chat/completions" -H 'Content-Type: application/json' -d "@$tmp"
    $j = $r | ConvertFrom-Json
    $text = $j.choices[0].message.content
    if (-not $text) { throw "FAIL: empty completion: $r" }
    "completion: $text"
    "timings: $($j.timings | ConvertTo-Json -Compress)"
    'EXIT TEST: PASS'
}
finally {
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force; Start-Sleep 3 }
    "logs kept: $Work"
}
