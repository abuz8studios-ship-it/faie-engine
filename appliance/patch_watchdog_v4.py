p = r"E:\ABU\FAIE2\appliance\watchdog.ps1"
s = open(p, encoding="utf-8-sig").read()
def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:60], s.count(old))
    s = s.replace(old, new)

# header note
rep("# FAIE2 watchdog: probes /health every 10 s; revives a dead engine within 30 s.",
    "# FAIE2 watchdog: probes /health every 10 s; revives a dead engine within 30 s.\n"
    "# v4 (2026-11-18 Grok Bot, Ahmad 12:57 ET): (a) no automatic GLM revival unless -GlmRevive (GLM loads on demand via\n"
    "# the selector); (b) :8310 revived headless via bench\\window\\frontdoor_8310.cmd, logs rotated by rename (serve_fn.ps1\n"
    "# not used: it deletes old logs); (c) Studio + selector + DeepSeek revived through bench\\window\\restore.ps1 (headless),\n"
    "# ComfyUI :8188 asked to /free its VRAM first; (d) watch-only while a GPU test window holds bench\\window\\WINDOW.lock or a\n"
    "# window watchdog's run dir lacks RESTORED; (e) children inherit this headless console (-NoNewWindow), watchdog.log\n"
    "# rotates by rename at 5 MB, nothing is deleted. Backup: watchdog.ps1.bak_20261118_1258.")

rep("[switch]$NoGlm, [switch]$GlmOnly, [switch]$Once)",
    "[switch]$NoGlm, [switch]$GlmOnly, [switch]$Once, [switch]$GlmRevive, [int]$StudioMiss = 3)")

rep("""function Say($m) {
    $line = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m
    Add-Content $log $line""",
"""function Say($m) {
    $line = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m
    if ((Test-Path $log) -and (Get-Item $log).Length -gt 5MB) { Move-Item $log ($log -replace '\\.log$', ".$(Get-Date -Format yyyyMMdd_HHmmss).log") }
    Add-Content $log $line""")

# GpuGuard + brain launchers: inherit the headless console
rep("""(Join-Path $Root 'serve\\gpu_guard.ps1'), '-Who', "watchdog-$who") -WindowStyle Hidden -Wait -PassThru""",
    """(Join-Path $Root 'serve\\gpu_guard.ps1'), '-Who', "watchdog-$who") -NoNewWindow -Wait -PassThru""")
rep("Start-Process powershell -WindowStyle Hidden -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $b.Launcher)",
    "Start-Process powershell -NoNewWindow -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $b.Launcher)")

# AnyBrainUp: the Studio-owned selector counts
rep("foreach ($bp in @($GlmPort, 8300, 8311, 8314, 8315)) {", "foreach ($bp in @(8350, $GlmPort, 8300, 8311, 8314, 8315)) {")

# Revive: headless frontdoor_8310.cmd
rep("""    $cfgArg = @()
    $cfg = if (InGlmMode) { 'fn_backends.brains.json' } else { $Config }   # GLM mode: multi-brain front door (GLM default; faie2 :8300 / FN :8311 when loaded; serve\\BRAINS.md). Was glmfast.json until 2026-11-03
    if ($cfg) {
        $cfgPath = if ([System.IO.Path]::IsPathRooted($cfg)) { $cfg } else { Join-Path $Root "serve\\$cfg" }
        $cfgArg = @('-Config', $cfgPath)
    }
    $launcher = Start-Process powershell -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        (Join-Path $Root 'serve\\serve_fn.ps1'), '-Port', "$Port") + $cfgArg) -WindowStyle Hidden -PassThru""",
"""    # v4: same arguments as serve_fn.ps1 + fn_backends.brains.json, via bench\\window\\frontdoor_8310.cmd under a headless
    # conhost (no window to close); the previous logs are renamed, never deleted.
    $st = Get-Date -Format yyyyMMdd_HHmmss
    foreach ($n in 'fn_server.out.log', 'fn_server.err.log') { $f = Join-Path $logs $n; if (Test-Path $f) { Move-Item $f ($f -replace '\\.log$', ".$st.log") } }
    $fr = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = "conhost.exe --headless cmd.exe /c `"$(Join-Path $Root 'bench\\window\\frontdoor_8310.cmd')`""; CurrentDirectory = (Join-Path $Root 'serve')}
    $launcher = Get-Process -Id $fr.ProcessId -ErrorAction SilentlyContinue""")
rep("""        if ($launcher.HasExited) { Start-Sleep 2; break }
    }
    $dt = ((Get-Date) - $t0).TotalSeconds
    if (Healthy) {""",
"""        if (-not $launcher -or $launcher.HasExited) { Start-Sleep 2; break }
    }
    $dt = ((Get-Date) - $t0).TotalSeconds
    if (Healthy) {""")

# new functions before the brains table
rep("# Each brain behind the front door has its own expect flag.",
r'''function WindowActive {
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
        $r = curl.exe -s -m 20 -o NUL -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d '{\"unload_models\":true,\"free_memory\":true}' http://127.0.0.1:8188/free 2>$null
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

# Each brain behind the front door has its own expect flag.''')

# main loop: window guard, GLM opt-in, Studio first
rep("""do {
    # 2026-11-07: brains first, then the front door.""",
"""if (-not $GlmRevive) { [void](Say 'v4 start: GLM auto-revival OFF (GLM loads on demand through the selector); Studio/DeepSeek via restore.ps1; :8310 via frontdoor_8310.cmd') }
$windowSaid = $false
do {
    if (WindowActive) {
        if (-not $windowSaid) { [void](Say 'GPU test window active (WINDOW.lock) -> watching only'); $windowSaid = $true }
        if ($Once) { break }
        Start-Sleep 10; continue
    }
    if ($windowSaid) { [void](Say 'GPU test window over -> supervising again'); $windowSaid = $false }
    if (-not $GlmOnly) { SuperviseStudio }
    # 2026-11-07: brains first, then the front door.""")
rep("    if (-not $NoGlm) {\n        $glmExpected = Test-Path $glmFlag",
    "    if ($GlmRevive -and -not $NoGlm) {\n        $glmExpected = Test-Path $glmFlag")
open(p, "w", encoding="utf-8").write(s); print("patched")
