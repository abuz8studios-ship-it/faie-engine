# Swap a freshly built engine into engine\core\build, gated. One window on the GLM cards; live GLM comes back at the end,
# whatever happens, and serve\glm_core.json is never written (glm_try.ps1 runs copies of it on :8313).
#
#   .\bench\swap_window.ps1 -New E:\ABU\FAIE2\engine\core\build-tune\maya.exe -Tag priority
#
# 1. wait until live GLM is idle, stop it (glm_try -StopLive: traffic check, state recorded, watchdog kept out)
# 2. gate_old: the hash gate on the binary in build\ now (greedy, one fixed path per expert, the same prompts)
# 3. archive build\maya.exe to F:\archive (copy, hash checked), copy the new binary in (hash checked)
# 4. gate_new_1, gate_new_2: the same gate on the new binary, compared prompt by prompt with gate_old
# 5. restore live GLM (now on the new binary). If the new binary fails to boot, the old one goes back first.
param([Parameter(Mandatory)] [string] $New, [string] $Tag = 'swap')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$try = Join-Path $PSScriptRoot 'glm_try.ps1'
$bench = Join-Path $PSScriptRoot 'concurrency.py'
$runs = Join-Path $PSScriptRoot 'runs'
$exe = Join-Path $root 'engine\core\build\maya.exe'
$stamp = Get-Date -Format yyyyMMdd_HHmm
$archive = "F:\archive\FAIE2_engine_core_build_maya.exe.pre_${Tag}_$stamp"
$fixed = @('MAYA_GLM_COLD_CACHE=0', 'MAYA_GLM_CPU_LANE=0', 'MAYA_GLM_PROMOTE=0', 'MAYA_GLM_CPU_RETIME=0', 'MAYA_GLM_NO_PREFILL=1')

function Wait-LiveIdle([int] $maxSeconds = 1800) {
    $until = (Get-Date).AddSeconds($maxSeconds)
    $calm = 0
    while ((Get-Date) -lt $until) {
        if (-not (Get-NetTCPConnection -LocalPort 8312 -State Listen -ErrorAction SilentlyContinue)) { return }
        $n = @(Get-NetTCPConnection -LocalPort 8312 -State Established -ErrorAction SilentlyContinue).Count
        $a = (curl.exe -s -m 5 http://127.0.0.1:8312/v1/status | ConvertFrom-Json).activity
        if ($null -ne $a -and [int] $a.in_flight -eq 0 -and [int] $a.queue.waiting -eq 0 -and $n -eq 0) { $calm++ } else { $calm = 0 }
        if ($calm -ge 3) { return }
        Start-Sleep 10
    }
    throw "GLM did not go idle in $maxSeconds s: nothing was stopped"
}

function Invoke-Gate([string] $name, [string] $ref) {
    # everything but the result path goes to the host, so the caller gets the path alone
    "=== $(Get-Date -Format HH:mm:ss) $name" | Out-Host
    & $try -Name $name -EnvPairs $fixed | Out-Host
    $cfg = Join-Path $runs "config_$name.json"
    $a = @($bench, '--name', $name, '--config', $cfg, '--phase', 'warm', '--levels', '4,8', '--runs', 'G')
    if ($ref) { $a += @('--reference', $ref) }
    python @a | Out-Host
    if ($LASTEXITCODE) { throw "bench failed: $name" }
    (Get-ChildItem (Join-Path $runs "concurrency_${name}_warm_*.json") | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
}

$newHash = (Get-FileHash $New -Algorithm SHA256).Hash
$oldHash = (Get-FileHash $exe -Algorithm SHA256).Hash
"old $oldHash`nnew $newHash"
if ($newHash -eq $oldHash) { throw 'the new binary is the one already in build\' }
$swapped = $false
try {
    "=== $(Get-Date -Format HH:mm:ss) waiting for GLM to go idle"
    Wait-LiveIdle
    & $try -StopLive
    $ref = Invoke-Gate "gate_${Tag}_old" ''
    & $try -StopLive
    Copy-Item $exe $archive
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $oldHash) { throw "archive copy does not match: $archive" }
    "archived old binary: $archive"
    Copy-Item $New $exe -Force
    if ((Get-FileHash $exe -Algorithm SHA256).Hash -ne $newHash) { throw 'the copy into build\ does not match the new binary' }
    $swapped = $true
    "=== $(Get-Date -Format HH:mm:ss) new binary in build\"
    Invoke-Gate "gate_${Tag}_new_1" $ref | Out-Null
    Invoke-Gate "gate_${Tag}_new_2" $ref | Out-Null
} catch {
    "FAILED: $($_.Exception.Message)"
    if ($swapped) {
        & $try -StopLive
        Copy-Item $archive $exe -Force
        "old binary put back in build\ (sha $((Get-FileHash $exe -Algorithm SHA256).Hash.Substring(0, 16)))"
    }
    throw
} finally {
    "=== $(Get-Date -Format HH:mm:ss) restoring live GLM"
    & $try -Restore
    "build\maya.exe sha $((Get-FileHash $exe -Algorithm SHA256).Hash.Substring(0, 16))"
    $eng = Get-Process maya -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($eng) { "live engine pid $($eng.Id) priority $($eng.PriorityClass)" }
    'WINDOW_DONE' | Set-Content (Join-Path $runs "swap_${Tag}.done")
}
