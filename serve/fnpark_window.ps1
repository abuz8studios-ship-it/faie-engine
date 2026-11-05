# GPU window: gate the Flash-Next parking engine on both cards, promote only on a pass, always bring :8311 back.
param([string] $Candidate = 'E:\ABU\FAIE2\engine\candidates\fnpark_20261104')
$ErrorActionPreference = 'Stop'
$engine = 'E:\ABU\FAIE2\engine'
$logs = Join-Path $PSScriptRoot 'logs'
$flag = Join-Path $logs 'brain_sparse.expect_up'
$log = Join-Path $logs "fnpark_window_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
function Write-WindowLog($m) { $l = "$(Get-Date -Format HH:mm:ss) $m"; $l; Add-Content $log $l }

Remove-Item $flag -ErrorAction SilentlyContinue
$c = Get-NetTCPConnection -LocalPort 8311 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($c) { Stop-Process -Id $c.OwningProcess -Force; Write-WindowLog "stopped pid $($c.OwningProcess)" }
Start-Sleep 5
$passed = $false
try {
    Write-WindowLog "cards: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
    $env:FN_DLL = Join-Path $Candidate 'faie2fn.dll'
    $ErrorActionPreference = 'Continue'
    $out = & 'C:\Program Files\Python311\python.exe' 'E:\ABU\FAIE2\flashnext\test_park_fn.py' 2>&1 | Out-String
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Add-Content $log $out
    $out
    Write-WindowLog "gate exit $code"
    $passed = $code -eq 0
} finally {
    Remove-Item Env:FN_DLL -ErrorAction SilentlyContinue
    if ($passed) {
        Copy-Item "$engine\faie2fn.dll" "$engine\faie2fn.dll.bak_20261104_prepark"
        Copy-Item "$engine\faie2fn.cu" "$engine\faie2fn.cu.bak_20261104_prepark"
        Copy-Item "$Candidate\faie2fn.dll" "$engine\faie2fn.dll" -Force
        Copy-Item "$Candidate\faie2fn.cu" "$engine\faie2fn.cu" -Force
        Write-WindowLog 'PROMOTED; rollback = faie2fn.dll.bak_20261104_prepark'
    } else {
        Write-WindowLog 'NOT promoted; live engine unchanged'
    }
    & (Join-Path $PSScriptRoot 'serve_sparse.ps1') | ForEach-Object { Write-WindowLog $_ }
    $t = Get-Date
    while (((Get-Date) - $t).TotalSeconds -lt 180) {
        if ((curl.exe -s -m 3 http://127.0.0.1:8311/health 2>$null) -match '"status":\s*"ok"') { break }
        Start-Sleep 3
    }
    'up' | Set-Content $flag
    Write-WindowLog "health: $(curl.exe -s -m 3 http://127.0.0.1:8311/health)"
}
