# FAIE2 mode switch: one big brain owns the box at a time (product/13_GLM_30.md section 5).
#   mode.ps1 glm     GLM-5.3 hybrid on :8312 (both GPUs + CPU experts + MTP), front door :8310 without FN
#   mode.ps1 fn      Flash-Next on both GPUs behind :8310, GLM as the slow carrier beside it (-ngl 2)
#   mode.ps1 status
# The mode lives in serve\logs\mode; FAIE2.cmd, serve_glm.ps1 and watchdog.ps1 all follow it.
param([ValidateSet('glm', 'fn', 'status')] [string] $To = 'status')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$logs = Join-Path $root 'serve\logs'
$modeFile = Join-Path $logs 'mode'
$cmdFile = Join-Path $root 'appliance\FAIE2.cmd'
$glm = Join-Path $root 'serve\serve_glm.ps1'
$cur = if (Test-Path $modeFile) { (Get-Content $modeFile -Raw).Trim() } else { 'fn' }

if ($To -eq 'status') {
    "mode=$cur"
    cmd /c "`"$cmdFile`" status"
    $g = curl.exe -s -m 3 http://127.0.0.1:8312/health 2>$null
    "glm :8312 " + $(if ($g) { $g } else { 'DOWN' })
    return
}
cmd /c "`"$cmdFile`" stop"          # front door (and FN if loaded); pid-verified by serve_fn.ps1
& $glm -Stop                        # GLM; pid-verified by serve_glm.ps1
Set-Content $modeFile $To
if ($To -eq 'glm') {
    & $glm                          # hybrid layout (reads the mode file)
    cmd /c "`"$cmdFile`" start"     # front door with fn_backends.glmfast.json
} else {
    cmd /c "`"$cmdFile`" start"     # FN first: it needs ~52 GB VRAM + pinned RAM (cohabitation law)
    & $glm -Ngl 2 -Ctx 2048         # GLM carrier takes what is left
}
"mode=$To"
