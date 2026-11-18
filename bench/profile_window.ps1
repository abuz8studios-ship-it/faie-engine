# Where a GLM token's time goes, and what graph capture buys. Four configs, each on a fresh engine start in the order
# A B C D D C B A, the same prompts each time:
#   plain   the live config
#   prof    STRATA_GLM_PROF: an event after every launch, summed per kernel (debug timing: its shape counts, not its speed)
#   nospec  the MTP drafter off (the KDA layer graphs refuse to run while it is on)
#   graph   the drafter off and the KDA layer graphs on: the one graph-capture switch the live config leaves off
# Each instance ends through /models/unload, so the engine writes its profile and graph counts before it exits.
# Live GLM comes back at the end, whatever happens. Nothing is promoted.
$ErrorActionPreference = 'Stop'
$try = Join-Path $PSScriptRoot 'glm_try.ps1'
$bench = Join-Path $PSScriptRoot 'concurrency.py'
$runs = Join-Path $PSScriptRoot 'runs'
$cfgs = @{
    plain = @()
    prof = @('MAYA_GLM_PROF=16', 'MAYA_GLM_LANE_PROF=1')
    nospec = @('MAYA_GLM_NO_SPEC=1')
    graph = @('MAYA_GLM_NO_SPEC=1', 'MAYA_GLM_KDA_GRAPH=1')
}
$order = 'plain', 'prof', 'nospec', 'graph', 'graph', 'nospec', 'prof', 'plain'

function Wait-LiveIdle([int] $maxSeconds = 3600) {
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

try {
    "=== $(Get-Date -Format HH:mm:ss) waiting for GLM to go idle"
    Wait-LiveIdle
    & $try -StopLive
    for ($i = 0; $i -lt $order.Count; $i++) {
        $c = $order[$i]
        $n = 'pw_{0:d2}_{1}' -f ($i + 1), $c
        "=== $(Get-Date -Format HH:mm:ss) $n"
        & $try -Name $n -EnvPairs $cfgs[$c]
        $cfg = Join-Path $runs "config_$n.json"
        python $bench --name $n --config $cfg --phase cold --levels 1 --runs C
        if ($LASTEXITCODE) { throw "bench failed: $n cold" }
        python $bench --name $n --config $cfg --phase warm --levels 1 --runs D
        if ($LASTEXITCODE) { throw "bench failed: $n warm" }
        curl.exe -s -m 120 -X POST http://127.0.0.1:8313/models/unload -H 'Content-Type: application/json' -d '{\"model\":\"glm-5.3-flash\"}'
        Start-Sleep 15
    }
} finally {
    "=== $(Get-Date -Format HH:mm:ss) restoring live GLM"
    & $try -Restore
    'WINDOW_DONE' | Set-Content (Join-Path $runs 'profile_window.done')
}
