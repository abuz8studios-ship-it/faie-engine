# One isolated window: the cold-cache order test, then realistic context lengths. Every instance is a fresh engine start on
# port 8313 from a copy of the live config; the live config comes back at the end, whatever happens. Nothing is promoted.
#
# Cold cache: on off on off, then off on off on, the same prompts each time, so each setting sits in every position and
# follows both itself and the other. Windows' file cache carries over between runs and cannot be emptied without
# elevation, so every run records its size at the start.
# Context: 8K, 32K and 128K tokens of real source and docs on the live config, two engine starts each. Each request is
# followed by a second turn on the same context, which shows what the prompt cache does.
param([switch] $SkipCache, [switch] $SkipContext, [switch] $NoRestore)
$ErrorActionPreference = 'Stop'
$try = Join-Path $PSScriptRoot 'glm_try.ps1'
$bench = Join-Path $PSScriptRoot 'concurrency.py'
$runs = Join-Path $PSScriptRoot 'runs'

try {
    if (-not $SkipCache) {
        $order = 'on', 'off', 'on', 'off', 'off', 'on', 'off', 'on'
        for ($i = 0; $i -lt $order.Count; $i++) {
            $n = 'cc_{0:d2}_{1}' -f ($i + 1), $order[$i]
            $envs = if ($order[$i] -eq 'off') { @('MAYA_GLM_COLD_CACHE=0') } else { @() }
            & $try -Name $n -EnvPairs $envs
            $cfg = Join-Path $runs "config_$n.json"
            python $bench --name $n --config $cfg --phase cold --levels 1 --runs C
            if ($LASTEXITCODE) { throw "bench failed: $n cold" }
            python $bench --name $n --config $cfg --phase warm --levels '1,4' --runs D
            if ($LASTEXITCODE) { throw "bench failed: $n warm" }
        }
    }
    if (-not $SkipContext) {
        $ratio = 0.0
        foreach ($start in 1, 2) {
            foreach ($size in 8000, 32000, 128000) {
                $n = 'ctx{0}k_s{1}' -f ($size / 1000), $start
                & $try -Name $n
                $cfg = Join-Path $runs "config_$n.json"
                if ($ratio -eq 0.0) {
                    # One 8K request: the engine's own prompt count gives this corpus' characters per token.
                    python $bench --name calib --config $cfg --phase cold --levels 1 --requests 1 --max-tokens 8 --runs X --prompt-tokens 8000
                    if ($LASTEXITCODE) { throw 'calibration failed' }
                    $f = Get-ChildItem (Join-Path $runs 'concurrency_calib_cold_*.json') | Sort-Object LastWriteTime | Select-Object -Last 1
                    $got = [double] (Get-Content $f.FullName -Raw | ConvertFrom-Json).levels[0].requests_detail[0].prompt_n
                    if ($got -le 0) { throw 'calibration returned no prompt count' }
                    $ratio = [math]::Round(3.0 * 8000 / $got, 3)
                    "characters per token: $ratio ($got tokens for a nominal 8000)"
                }
                python $bench --name $n --config $cfg --phase cold --levels 1 --requests 3 --followup --runs E --prompt-tokens $size --chars-per-token $ratio
                if ($LASTEXITCODE) { throw "bench failed: $n" }
            }
        }
    }
} finally {
    if (-not $NoRestore) {   # clean_window.ps1 restores GLM and OPC-1 itself
        & $try -Restore
        'WINDOW_DONE' | Set-Content (Join-Path $runs 'window2.done')
    }
}
