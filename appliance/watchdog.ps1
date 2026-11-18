# FAIE2 watchdog: probes /health every 10 s; revives a dead engine within 30 s.
# v4 (2026-11-18 Grok Bot, Ahmad 12:57 ET): (a) no automatic GLM revival unless -GlmRevive (GLM loads on demand via
# the selector); (b) :8310 revived headless via bench\window\frontdoor_8310.cmd, logs rotated by rename (serve_fn.ps1
# not used: it deletes old logs); (c) Studio + selector + DeepSeek revived through bench\window\restore.ps1 (headless),
# ComfyUI :8188 asked to /free its VRAM first; (d) watch-only while a GPU test window holds bench\window\WINDOW.lock or a
# window watchdog's run dir lacks RESTORED; (e) children inherit this headless console (-NoNewWindow), watchdog.log
# rotates by rename at 5 MB, nothing is deleted. Backup: watchdog.ps1.bak_20261118_1258.
# Stage 2 (2026-10-31): also adopts the GLM backend (:8312) with the same
# kill-detect-revive guard. GLM has its own expect flag + banner; the FN
# logic is untouched.
# Usage: powershell -File watchdog.ps1 [-Port 8310] [-Root E:\ABU\FAIE2] [-Config fn_backends.glm.json] [-GlmPort 8312] [-NoGlm] [-GlmOnly] [-Once]
# Runs unelevated; the ENGINE must therefore run unelevated too (else Stop/Start
# cannot touch it -- see HANDOFF: fn_stop.cmd then FAIE2 start).
# -Config: backends JSON revives boot with (default: the GLM arena config, same as FAIE2.cmd).
# -GlmOnly: manage GLM only (kill-proof testing without touching the FN loop).
param([int]$Port = 8310, [string]$Root = '', [string]$Config = 'fn_backends.brains.json',
      [int]$GlmPort = 8312, [int]$GlmNgl = 2, [int]$GlmCtx = 2048,
      [switch]$NoGlm, [switch]$GlmOnly, [switch]$Once, [switch]$GlmRevive, [int]$StudioMiss = 3, [switch]$Headless)
$ErrorActionPreference = 'Continue'
# v4: the scheduled task (admin-owned, cannot be edited unelevated) starts powershell.exe in a VISIBLE Windows Terminal
# window, which can be closed by hand (the 10:27 and 12:31 deaths). So hand over to a windowless copy and exit at once:
# conhost --headless, created through WMI (outside the task, so the task's 72 h limit does not apply either).
if (-not $Headless -and -not $Once) {
    $mine = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'appliance\\watchdog\.ps1' -and $_.CommandLine -match '-Headless' }
    if (-not $mine) {
        $fwd = @(); foreach ($k in $PSBoundParameters.Keys) { $v = $PSBoundParameters[$k]; if ($v -is [switch]) { if ($v) { $fwd += "-$k" } } else { $fwd += "-$k", "`"$v`"" } }
        $cl = "conhost.exe --headless powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Headless $($fwd -join ' ')"
        [void](Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = $cl; CurrentDirectory = $PSScriptRoot})
    }
    exit 0
}
if (-not $Root) { $Root = Split-Path $PSScriptRoot -Parent }
$logs = Join-Path $Root 'serve\logs'
$flagUp = Join-Path $logs 'watchdog.expect_up'
$banner = Join-Path $logs 'watchdog.banner'
$log = Join-Path $logs 'watchdog.log'
$glmFlag = Join-Path $logs 'glm.expect_up'
$glmBanner = Join-Path $logs 'watchdog.glm.banner'
$glmPid = Join-Path $logs 'glm_server.pid'

function Say($m) {
    $line = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m
    if ((Test-Path $log) -and (Get-Item $log).Length -gt 5MB) { Move-Item $log ($log -replace '\.log$', ".$(Get-Date -Format yyyyMMdd_HHmmss).log") }
    Add-Content $log $line
    Write-Output $line
}

function InGlmMode {
    # serve\logs\mode = 'glm': GLM owns the whole box (hybrid layout); anything else = FN mode (2026-11-01)
    $m = Join-Path $logs 'mode'
    return ((Test-Path $m) -and ((Get-Content $m -Raw).Trim() -eq 'glm'))
}

function Healthy {
    $h = curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null
    return ($h -match '"status":\s*"ok"')
}

function Booting {
    # A live pidfile process younger than 180 s = a start in progress,
    # not a death. Without this, a manual FAIE2 start races Revive, which
    # kills the booting server (observed 2026-10-30: false "server exited").
    $pf = Join-Path $logs 'fn_server.pid'
    if (-not (Test-Path $pf)) { return $false }
    try { $p = Get-Process -Id ([int](Get-Content $pf)) -ErrorAction Stop }
    catch { return $false }
    return ((Get-Date) - $p.StartTime).TotalSeconds -lt 180
}

function AnyBrainUp {
    # The front door refuses to start with no backend ("NOT READY: no backend is available"), so reviving it before a
    # brain is up only burns the 600 s deadline. That ordering kept GLM down 10 min at 2026-11-07 01:27 and 02:22.
    foreach ($bp in @(8350, $GlmPort, 8300, 8311, 8314, 8315)) {
        if ((curl.exe -s -m 3 "http://127.0.0.1:$bp/health" 2>$null) -match '"status":\s*"ok"') { return $true }
    }
    return $false
}

function GpuGuardOk($who) {
    # serve\gpu_guard.ps1: refuse a boot while a foreign process holds VRAM; it logs the pid and name
    $g = Start-Process powershell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        (Join-Path $Root 'serve\gpu_guard.ps1'), '-Who', "watchdog-$who") -NoNewWindow -Wait -PassThru
    # Say writes to the output stream: un-voided, its line joins the return value and a refusal reads as $true
    if ($g.ExitCode -ne 0) { [void](Say "GPU GUARD refused $who boot (see serve\\logs\\gpu_guard.log)"); return $false }
    return $true
}

function Revive {
    # v2 (2026-10-30): never block on the launcher process itself. Fire
    # serve_fn.ps1 detached, then poll /health HERE with our own deadline.
    # (v1's `&`-wait never returned control on this box, twice observed:
    # relaunch succeeded but no post-relaunch line ever logged.)
    # v3 (2026-11-07): stop waiting as soon as the launcher exits without a healthy door.
    $t0 = Get-Date
    Say "DOWN detected -> relaunching engine"
    "DOWN $(Get-Date -Format o) -- relaunching" | Set-Content $banner
    # v4: same arguments as serve_fn.ps1 + fn_backends.brains.json, via bench\window\frontdoor_8310.cmd under a headless
    # conhost (no window to close); the previous logs are renamed, never deleted.
    $st = Get-Date -Format yyyyMMdd_HHmmss
    foreach ($n in 'fn_server.out.log', 'fn_server.err.log') { $f = Join-Path $logs $n; if (Test-Path $f) { Move-Item $f ($f -replace '\.log$', ".$st.log") } }
    $fr = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = "conhost.exe --headless cmd.exe /c `"$(Join-Path $Root 'bench\window\frontdoor_8310.cmd')`""; CurrentDirectory = (Join-Path $Root 'serve')}
    $launcher = Get-Process -Id $fr.ProcessId -ErrorAction SilentlyContinue
    $deadline = (Get-Date).AddSeconds(600)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep 2
        if (Healthy) { break }
        if (-not $launcher -or $launcher.HasExited) { Start-Sleep 2; break }
    }
    $dt = ((Get-Date) - $t0).TotalSeconds
    if (Healthy) {
        Say ("REVIVED in {0:N0}s" -f $dt)
        "OK $(Get-Date -Format o) -- revived in {0:N0}s" -f $dt | Set-Content $banner
        return $true
    }
    Say "RELAUNCH FAILED after 600 s (see serve\\logs\\fn_server.err.log)"
    "FAIL $(Get-Date -Format o) -- relaunch did not serve" | Set-Content $banner
    return $false
}

function HealthyGlm {
    $h = curl.exe -s -m 3 "http://127.0.0.1:$GlmPort/health" 2>$null
    return ($h -match '"status":\s*"ok"')
}

function BootingGlm {
    # GLM boots slower (143 GB mmap + warmup): 300 s guard.
    if (-not (Test-Path $glmPid)) { return $false }
    try { $p = Get-Process -Id ([int](Get-Content $glmPid)) -ErrorAction Stop }
    catch { return $false }
    return ((Get-Date) - $p.StartTime).TotalSeconds -lt 300
}

function ReviveGlm {
    # A prior health probe may have completed after the owner deliberately stopped GLM.
    if (-not (Test-Path $glmFlag) -or (Test-Path (Join-Path $Root 'engine\glm\GPU_EXCLUSIVE.lock'))) { return $false }
    # A refused guard is retried once a minute, not every tick.
    if ($script:glmRefusedAt -and ((Get-Date) - $script:glmRefusedAt).TotalSeconds -lt 60) { return $false }
    if (-not (GpuGuardOk 'glm')) {
        $script:glmRefusedAt = Get-Date
        "GLM REFUSED $(Get-Date -Format o) -- foreign VRAM holder, see gpu_guard.log" | Set-Content $glmBanner
        return $false
    }
    $script:glmRefusedAt = $null
    $t0 = Get-Date
    Say "GLM DOWN detected -> relaunching FAIE-GLM"
    "GLM DOWN $(Get-Date -Format o) -- relaunching" | Set-Content $glmBanner
    $glmArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Root 'serve\serve_glm.ps1'), '-Port', "$GlmPort")
    if (-not (InGlmMode)) { $glmArgs += @('-Ngl', "$GlmNgl", '-Ctx', "$GlmCtx") }   # GLM mode: serve_glm picks hybrid
    $launcher = Start-Process powershell -ArgumentList $glmArgs -WindowStyle Hidden -PassThru
    $deadline = (Get-Date).AddSeconds(900)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep 5
        if (HealthyGlm) { break }
        if ($launcher.HasExited) { Start-Sleep 3; break }   # serve_glm.ps1 throws when the engine dies; don't sit out 900 s
    }
    $dt = ((Get-Date) - $t0).TotalSeconds
    if (HealthyGlm) {
        Say ("GLM REVIVED in {0:N0}s" -f $dt)
        "GLM OK $(Get-Date -Format o) -- revived in {0:N0}s" -f $dt | Set-Content $glmBanner
        return $true
    }
    Say "GLM RELAUNCH FAILED after 900 s (see serve\\logs\\glm_server.err.log)"
    "GLM FAIL $(Get-Date -Format o) -- relaunch did not serve" | Set-Content $glmBanner
    return $false
}

function WindowActive {
    # v4: a GPU test window owns the GPUs; never revive anything while it runs (its own restore brings everything back)
    $lk = Join-Path $Root 'bench\window\WINDOW.lock'
    if (Test-Path $lk) {
        $t = (Get-Content $lk -Raw)
        if ($t -match '^held\s+(\S+)' -and -not (Test-Path (Join-Path $Matches[1] 'RESTORED'))) { return $true }
    }
    $w = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'bench\\window\\watchdog\.ps1' -and $_.CommandLine -match '-RunDir\s+"([^"]+)"' } |
        Where-Object { -not (Test-Path ([regex]::Match($_.CommandLine, '-RunDir\s+"([^"]+)"').Groups[1].Value + '\RESTORED')) }
    return [bool]$w
}

function FreeComfy {
    if (Get-NetTCPConnection -State Listen -LocalPort 8188 -ErrorAction SilentlyContinue) {
        $r = try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8188/free -Method Post -ContentType 'application/json' -Body '{"unload_models":true,"free_memory":true}' -TimeoutSec 20).StatusCode } catch { "err $($_.Exception.Message)" }
        [void](Say "ComfyUI :8188 /free -> HTTP $r")
        Start-Sleep 5
    }
}

$script:studioMiss = 0
function SuperviseStudio {
    # v4: Studio (:8340) owns the selector (:8350) and DeepSeek. If Studio is gone for $StudioMiss ticks, run the
    # headless restore.ps1 with the canonical recorded Studio command line in a fresh run dir (evidence kept).
    if (Get-NetTCPConnection -State Listen -LocalPort 8340 -ErrorAction SilentlyContinue) { $script:studioMiss = 0; return }
    $script:studioMiss++
    if ($script:studioMiss -lt $StudioMiss) { return }
    $script:studioMiss = 0
    $canon = Join-Path $Root 'bench\window\studio_cmdline.canonical.json'
    if (-not (Test-Path $canon)) { [void](Say "STUDIO DOWN but $canon missing - cannot revive"); return }
    FreeComfy
    $rd = Join-Path $Root ("bench\window\runs\{0:yyyyMMdd_HHmmss}_watchdog" -f (Get-Date))
    New-Item -ItemType Directory -Force $rd | Out-Null
    Copy-Item $canon (Join-Path $rd 'studio_cmdline.json')
    [void](Say "STUDIO DOWN on :8340 -> restore.ps1 (run dir $rd)")
    $p = Start-Process powershell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Root 'bench\window\restore.ps1'),
        '-RunDir', "`"$rd`"", '-Why', 'faie2-watchdog') -NoNewWindow -PassThru
    if (-not $p.WaitForExit(600000)) { [void](Say 'restore.ps1 over 10 min - left running') }
    $ok = Test-Path (Join-Path $rd 'RESTORED')
    [void](Say "STUDIO restore ok=$ok")
}

# Each brain behind the front door has its own expect flag. A deliberate GPU window removes the flag or holds the lock.
$brains = @(
    @{ Name = 'ds4'; Port = 8315; Launcher = (Join-Path $Root 'serve\serve_ds4.ps1'); Grace = 240 },
    @{ Name = 'faie2';  Port = 8300; Launcher = (Join-Path $Root 'serve\serve_faie2.ps1'); Grace = 180 },
    @{ Name = 'sparse'; Port = 8311; Launcher = (Join-Path $Root 'serve\serve_sparse.ps1'); Grace = 420 },
    @{ Name = 'gguf';   Port = 8314; Launcher = (Join-Path $Root 'serve\serve_gguf.ps1'); Grace = 1800 },
    @{ Name = 'evolve'; Port = 8320; Launcher = 'C:\Users\wirec\Documents\Codex\2026-11-03\use-weight-space-programming-to-make\outputs\qwen-evolution\Start-Evolution.ps1'; Grace = 60; Extra = @('-NoBrowser') }
)
$brainMiss = @{}
$brainStart = @{}

function SuperviseBrains {
    foreach ($b in $brains) {
        if (-not (Test-Path (Join-Path $logs "brain_$($b.Name).expect_up"))) { $brainMiss[$b.Name] = 0; continue }
        if (Test-Path (Join-Path $Root 'engine\glm\GPU_EXCLUSIVE.lock')) { continue }
        $h = curl.exe -s -m 3 "http://127.0.0.1:$($b.Port)/health" 2>$null
        if ($h -match '"status":\s*"ok"') {
            if ($brainStart.ContainsKey($b.Name)) {
                Say ("BRAIN {0} REVIVED in {1:N0}s" -f $b.Name, ((Get-Date) - $brainStart[$b.Name]).TotalSeconds)
                $brainStart.Remove($b.Name)
            }
            $brainMiss[$b.Name] = 0
            continue
        }
        if ($brainStart.ContainsKey($b.Name) -and ((Get-Date) - $brainStart[$b.Name]).TotalSeconds -lt $b.Grace) { continue }
        $brainMiss[$b.Name] = [int] $brainMiss[$b.Name] + 1
        if ($brainMiss[$b.Name] -lt 3) { continue }
        if (-not (GpuGuardOk $b.Name)) { $brainMiss[$b.Name] = -3; continue }   # next try in about a minute
        Say "BRAIN $($b.Name) DOWN on :$($b.Port) -> relaunching"
        $brainStart[$b.Name] = Get-Date
        $brainMiss[$b.Name] = 0
        Start-Process powershell -NoNewWindow -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $b.Launcher) + @($b.Extra | Where-Object { $_ }))
    }
}

if (-not (Test-Path $flagUp)) {
    Say "expect_up flag absent -> engine intentionally down, watching only"
}
$script:glmRefusedAt = $null
$doorWaitSaid = $false
if (-not $GlmRevive) { [void](Say 'v4 start: GLM auto-revival OFF (GLM loads on demand through the selector); Studio/DeepSeek via restore.ps1; :8310 via frontdoor_8310.cmd') }
$windowSaid = $false
do {
    if (WindowActive) {
        if (-not $windowSaid) { [void](Say 'GPU test window active (WINDOW.lock) -> watching only'); $windowSaid = $true }
        if ($Once) { break }
        Start-Sleep 10; continue
    }
    if ($windowSaid) { [void](Say 'GPU test window over -> supervising again'); $windowSaid = $false }
    if (-not $GlmOnly) { SuperviseStudio }
    # 2026-11-07: brains first, then the front door. The door cannot start without a backend, and Revive used to
    # hold the loop 600 s on it before GLM was even tried.
    if ($GlmRevive -and -not $NoGlm) {
        $glmExpected = Test-Path $glmFlag
        if ($glmExpected -and -not (Test-Path (Join-Path $Root 'engine\glm\GPU_EXCLUSIVE.lock')) -and -not (HealthyGlm) -and -not (BootingGlm)) {
            [void](ReviveGlm)
        } elseif ($glmExpected) {
            $glmPidNow = Get-Content $glmPid -ErrorAction SilentlyContinue
            "GLM OK $(Get-Date -Format o) -- pid=$glmPidNow" | Set-Content $glmBanner
        }
    }
    if (-not $GlmOnly) {
        SuperviseBrains
        $expected = Test-Path $flagUp
        if ($expected -and -not (Healthy) -and -not (Booting)) {
            if (AnyBrainUp) { [void](Revive); $doorWaitSaid = $false }
            elseif (-not $doorWaitSaid) { Say "front door down, waiting for a brain before relaunching it"; $doorWaitSaid = $true }
        } elseif ($expected) {
            $pidNow = Get-Content (Join-Path $logs 'fn_server.pid') -ErrorAction SilentlyContinue
            "OK $(Get-Date -Format o) -- pid=$pidNow" | Set-Content $banner
        }
    }
    if ($Once) { break }
    Start-Sleep 10
} while ($true)
