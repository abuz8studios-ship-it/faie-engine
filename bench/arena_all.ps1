# ABUZ8 Arena v2 over every brain, one after another, then GLM back live and judging the worlds.
#   powershell -NoProfile -File bench\arena_all.ps1 [-Out bench\runs\arena_<stamp>] [-Brains glm,27b,flashnext,deepseek]
# Run it detached (train\detach.ps1): it switches the cards with serve\switch_brain.ps1, which takes the live brain down
# for each switch and puts GLM back at the end, whatever happens. A switch the GPU guard refuses (another session's
# engine holds VRAM) is retried every 60 s for up to 45 minutes; nothing of theirs is stopped.
param([string] $Out = '', [string[]] $Brains = @('27b', 'flashnext', 'deepseek', 'glm'))
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$py = 'C:\Program Files\Python311\python.exe'
if (-not $Out) { $Out = Join-Path $PSScriptRoot ("runs\arena_" + (Get-Date -Format 'yyyyMMdd_HHmm')) }
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out 'arena_all.log'
# never fatal: a reader holding the log open (tail -F on Windows locks it) once stopped the whole chain at its first line
function Write-ArenaLog($m) { $l = "$(Get-Date -Format HH:mm:ss) $m"; $l; try { [IO.File]::AppendAllText($log, $l + "`r`n") } catch { } }
$plan = @{
    glm       = @{ model = 'glm-5.3-flash'; world = 8192 }
    '27b'     = @{ model = 'qwen3.8-27b-faie2'; world = 8192 }
    flashnext = @{ model = 'qwen3.8-flash-next-faie2fn'; world = 16384 }
    deepseek  = @{ model = 'deepseek-v4.1-flash'; world = 8192 }
}
# Another session's GLM window (bench\window*.cmd, profile_window.ps1, ...) frees the cards for 15 s between its configs;
# a switch in that gap would take its cards, so no switch starts while one is running.
function Wait-OtherWindows([int] $maxMinutes = 90) {
    $until = (Get-Date).AddMinutes($maxMinutes)
    while ((Get-Date) -lt $until) {
        $w = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'profile_window\.ps1|\\window\d*\.cmd|isolated_baseline\.ps1|glm_try\.ps1' }
        if (-not $w) { return }
        Write-ArenaLog "  waiting: another session's window is running (pid $(@($w)[0].ProcessId))"
        Start-Sleep 60
    }
    throw 'another session kept the cards for too long'
}
function Switch-BrainWithRetry($to) {
    Wait-OtherWindows
    $until = (Get-Date).AddMinutes(45)
    while ($true) {
        try {
            & (Join-Path $root 'serve\switch_brain.ps1') -To $to | ForEach-Object { Write-ArenaLog "  switch: $_" }
            return
        } catch {
            Write-ArenaLog "  switch to $to failed: $($_.Exception.Message)"
            if ((Get-Date) -gt $until -or $_.Exception.Message -notmatch 'GPU guard') { throw }
            Start-Sleep 60
        }
    }
}
function Wait-Model($model, $sec = 900) {
    $t = Get-Date
    $body = @{ model = $model; messages = @(@{ role = 'user'; content = 'Reply with the number 391 only.' }); max_tokens = 8;
               temperature = 0; chat_template_kwargs = @{ thinking = $false; enable_thinking = $false } } | ConvertTo-Json -Depth 5 -Compress
    $f = Join-Path $Out 'probe.json'
    [IO.File]::WriteAllText($f, $body)
    while (((Get-Date) - $t).TotalSeconds -lt $sec) {
        $r = curl.exe -s -m 120 http://127.0.0.1:8310/v1/chat/completions -H 'Content-Type: application/json' --data-binary "@$f" 2>$null
        if ($r -match '391') { return $true }
        Start-Sleep 10
    }
    return $false
}
try {
    Write-ArenaLog "=== arena over: $($Brains -join ', ') -> $Out"
    foreach ($b in $Brains) {
        $p = $plan[$b]
        Write-ArenaLog "=== $b ($($p.model))"
        if ($b -ne 'glm' -or -not (Wait-Model $p.model 30)) { Switch-BrainWithRetry $b }
        if (-not (Wait-Model $p.model)) { Write-ArenaLog "  $b did not answer; skipped"; continue }
        & $py (Join-Path $PSScriptRoot 'arena.py') run --model $p.model --name $b --out $Out --runs 2 `
            --world-max-tokens $p.world 2>&1 | ForEach-Object { Write-ArenaLog "  $_" }
    }
} finally {
    Write-ArenaLog '=== GLM back live'
    try { if (-not (Wait-Model 'glm-5.3-flash' 30)) { Switch-BrainWithRetry 'glm' } } catch { Write-ArenaLog "  GLM restore failed: $($_.Exception.Message)" }
    if (Wait-Model 'glm-5.3-flash') {
        & $py (Join-Path $PSScriptRoot 'arena.py') judge $Out 2>&1 | ForEach-Object { Write-ArenaLog "  $_" }
    }
    & $py (Join-Path $PSScriptRoot 'arena.py') board $Out 2>&1 | ForEach-Object { Write-ArenaLog "  $_" }
    Write-ArenaLog 'ARENA_DONE'
}
