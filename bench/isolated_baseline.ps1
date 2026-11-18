# One isolated window on the GLM cards: kernel regression tests on empty cards, the serial baseline (two engine starts per
# config; each start a cold pass, then a warm pass), then the hash gate. The live config comes back at the end, whatever
# happens. Nothing here is promoted: every instance runs a copy of the config on port 8313.
#   .\bench\isolated_baseline.ps1            everything
#   .\bench\isolated_baseline.ps1 -SkipBaseline -SkipTests
#
# The hash gate is greedy with one fixed path per expert (CPU lane and background moves off, prompts read token by token),
# the same prompts on every start. gate_serial_1 against gate_serial_2 is the control: if two serial starts differ, the
# parallel comparison proves nothing and the gate is void.
param([switch] $SkipTests, [switch] $SkipBaseline, [switch] $SkipGate)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$try = Join-Path $PSScriptRoot 'glm_try.ps1'
$bench = Join-Path $PSScriptRoot 'concurrency.py'
$runs = Join-Path $PSScriptRoot 'runs'
$plan = @(
    @{ Name = 'serial_cc1'; Env = @(); Levels = '1,2,4,8,16,32' },   # the live config exactly as it stood
    @{ Name = 'serial_cc0'; Env = @('MAYA_GLM_COLD_CACHE=0'); Levels = '1,2,4,8' }
)
$fixed = @('MAYA_GLM_COLD_CACHE=0', 'MAYA_GLM_CPU_LANE=0', 'MAYA_GLM_PROMOTE=0', 'MAYA_GLM_CPU_RETIME=0', 'MAYA_GLM_NO_PREFILL=1')
$gate = @(
    @{ Name = 'gate_serial_1'; Parallel = 1 },
    @{ Name = 'gate_serial_2'; Parallel = 1 },
    @{ Name = 'gate_par2_1'; Parallel = 2 },
    @{ Name = 'gate_par2_2'; Parallel = 2 },
    @{ Name = 'gate_par4_1'; Parallel = 4 },
    @{ Name = 'gate_par4_2'; Parallel = 4 }
)
try {
    if (-not $SkipTests) {
        & $try -StopLive
        $ctest = Join-Path $root 'reference\project-maya\.venv\Scripts\ctest.exe'
        & $ctest --test-dir (Join-Path $root 'engine\core\build\tests') --timeout 300 --output-on-failure `
            -R '^(sampler_parity|glm_hc_parity|glm_kda_parity|glm_ffn_parity|glm_dsa_parity|glm_kv_stream_parity|glm_layer_parity|glm_model_test|glm_memory_test|glm_split_devices_test|glm_moe_rows_test|glm_rows_kernels_test|glm_rows_attn_test|glm_mv_nt_test|glm_mv_nt_generic)$' `
            *>&1 | Tee-Object (Join-Path $runs 'regression_kernels.log')
    }
    if (-not $SkipBaseline) {
        foreach ($c in $plan) {
            foreach ($start in 1, 2) {
                $n = "$($c.Name)_s$start"
                & $try -Name $n -EnvPairs $c.Env
                $cfg = Join-Path $runs "config_$n.json"
                python $bench --name $n --config $cfg --phase cold --levels 1 --runs C
                if ($LASTEXITCODE) { throw "bench failed: $n cold" }
                python $bench --name $n --config $cfg --phase warm --levels $c.Levels --runs D
                if ($LASTEXITCODE) { throw "bench failed: $n warm" }
            }
        }
    }
    if (-not $SkipGate) {
        $ref = ''
        foreach ($g in $gate) {
            $seq = if ($g.Parallel -gt 1) { 65536 } else { 0 }
            & $try -Name $g.Name -Parallel $g.Parallel -SeqCtx $seq -EnvPairs $fixed
            $cfg = Join-Path $runs "config_$($g.Name).json"
            $a = @($bench, '--name', $g.Name, '--config', $cfg, '--phase', 'warm', '--levels', '4,8', '--runs', 'G')
            if ($ref) { $a += @('--reference', $ref) }
            python @a
            if ($LASTEXITCODE) { throw "bench failed: $($g.Name)" }
            if (-not $ref) { $ref = (Get-ChildItem (Join-Path $runs "concurrency_$($g.Name)_warm_*.json") | Sort-Object LastWriteTime | Select-Object -Last 1).FullName }
        }
    }
} finally {
    & $try -Restore
    'WINDOW_DONE' | Set-Content (Join-Path $runs 'window.done')
}
