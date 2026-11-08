# GPU guard: run before any brain boots. Refuses (exit 3) while a foreign process holds VRAM on an NVIDIA card.
# Root cause it closes: 2026-11-06 21:03-22:19 and 2026-11-07 01:37 GLM boots died with "CUDA1 has no room for the
# expert pool": another program held VRAM on the card, the engine exited, and the watchdog retried for an hour.
#
#   .\gpu_guard.ps1 [-MinMiB 256] [-WaitSec 30] [-IgnorePid 123,456] [-Who glm]
#   exit 0 = cards clear (or only allowlisted holders), exit 3 = refused; every verdict goes to logs\gpu_guard.log
#
# Who counts: every process nvidia-smi lists as a compute app, plus any process with at least -MinMiB of dedicated
# VRAM in the Windows "GPU Process Memory" counters (nvidia-smi reports [N/A] per process under WDDM).
# Allowlist: serve\gpu_guard.allow, one regex per line, matched against "name commandline". Ahmad approved clm-serve
# there on 2026-11-07. -WaitSec re-checks while a just-stopped brain releases its memory.
param([int] $MinMiB = 256, [int] $WaitSec = 30, [int[]] $IgnorePid = @(), [string] $Who = 'brain')
$ErrorActionPreference = 'Continue'
$logs = Join-Path $PSScriptRoot 'logs'
$log = Join-Path $logs 'gpu_guard.log'
$allowFile = Join-Path $PSScriptRoot 'gpu_guard.allow'

function Write-GuardLog($m) {
    $line = "{0:yyyy-MM-dd HH:mm:ss zzz} [{1}] {2}" -f (Get-Date), $Who, $m
    Add-Content $log $line
    $line
}

function Get-AllowList {
    if (-not (Test-Path $allowFile)) { return @() }
    Get-Content $allowFile | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith('#') }
}

function Get-NvidiaLuids {
    # DirectX registry: one key per adapter with its LUID; only NVIDIA cards count (the AMD iGPU drives the desktop)
    Get-ChildItem HKLM:\SOFTWARE\Microsoft\DirectX -ErrorAction SilentlyContinue | ForEach-Object {
        $p = Get-ItemProperty $_.PSPath
        if ($p.Description -like 'NVIDIA*' -and $p.AdapterLuid) { '0x{0:x8}' -f [int64] $p.AdapterLuid }
    }
}

function Get-VramHolders {
    # pid -> MiB of dedicated VRAM on an NVIDIA card (largest one); -1 when the counter has no row for it
    $mib = @{}
    $nv = @(Get-NvidiaLuids)
    try {
        (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | ForEach-Object {
            $luid = if ($_.InstanceName -match '_luid_0x[0-9a-f]+_(0x[0-9a-f]+)_') { $Matches[1] } else { '' }
            if ($nv.Count -and $luid -notin $nv) { return }
            if ($_.InstanceName -match '^pid_(\d+)_') {
                $id = [int] $Matches[1]
                $v = [math]::Round($_.CookedValue / 1MB)
                if (-not $mib.ContainsKey($id) -or $mib[$id] -lt $v) { $mib[$id] = $v }
            }
        }
    } catch { Write-GuardLog "counter read failed ($($_.Exception.Message)); using nvidia-smi only" | Out-Null }
    $ids = @{}
    foreach ($row in (nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>$null)) {
        if ($row -match '^\s*(\d+)') { $ids[[int] $Matches[1]] = $true }
    }
    foreach ($k in $mib.Keys) { if ($mib[$k] -ge $MinMiB) { $ids[$k] = $true } }
    $ids.Keys | ForEach-Object { [pscustomobject] @{ Pid = $_; MiB = $(if ($mib.ContainsKey($_)) { $mib[$_] } else { -1 }) } }
}

function Test-GuardOnce {
    $allow = Get-AllowList
    $foreign = @(); $tolerated = @()
    foreach ($h in (Get-VramHolders)) {
        if ($h.Pid -in $IgnorePid -or $h.Pid -eq $PID) { continue }
        $p = Get-CimInstance Win32_Process -Filter "ProcessId = $($h.Pid)" -ErrorAction SilentlyContinue
        if (-not $p) { continue }
        # a compute app with no counter row, or under the floor, holds too little to matter
        if ($h.MiB -ge 0 -and $h.MiB -lt $MinMiB) { continue }
        if ($h.MiB -lt 0) { continue }
        $desc = "pid $($h.Pid) $($p.Name) $($h.MiB) MiB :: $((($p.CommandLine) -replace '\s+', ' ').Trim())"
        $hay = "$($p.Name) $($p.CommandLine)"
        if ($allow | Where-Object { $hay -match $_ }) { $tolerated += $desc } else { $foreign += $desc }
    }
    return @{ Foreign = $foreign; Tolerated = $tolerated }
}

$deadline = (Get-Date).AddSeconds($WaitSec)
do {
    $r = Test-GuardOnce
    if (-not $r.Foreign.Count) { break }
    if ((Get-Date) -ge $deadline) { break }
    Start-Sleep 3
} while ($true)

$cards = (nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>$null) -join ' | '
foreach ($t in $r.Tolerated) { Write-GuardLog "allowlisted: $t" }
if ($r.Foreign.Count) {
    foreach ($f in $r.Foreign) { Write-GuardLog "REFUSED: foreign VRAM holder $f" }
    Write-GuardLog "REFUSED boot; cards: $cards"
    exit 3
}
Write-GuardLog "OK cards clear; cards: $cards"
exit 0
