# GPU window on the dense brain's card: gate the parked-session engine, promote it only on a pass, always restore :8300.
param([string] $Candidate = 'E:\ABU\FAIE2\engine\candidates\park_20261104', [int] $Gpu = 1)
$ErrorActionPreference = 'Stop'
$engine = 'E:\ABU\FAIE2\engine'
$logs = Join-Path $PSScriptRoot 'logs'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$log = Join-Path $logs "park_window_$stamp.log"
function Write-WindowLog($m) { $l = "$(Get-Date -Format HH:mm:ss) $m"; $l; Add-Content $log $l }

$listener = Get-NetTCPConnection -LocalPort 8300 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($listener) {
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
    if ($proc.CommandLine -notlike '*faie2_server.py*') { throw "port 8300 is not the FAIE2 server" }
    Write-WindowLog "stopping FAIE2 pid $($proc.ProcessId)"
    Stop-Process -Id $proc.ProcessId -Force
    Start-Sleep 4
}
$passed = $false
try {
    Write-WindowLog "cards: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
    $uuid = (nvidia-smi --query-gpu=index,uuid --format=csv,noheader | Where-Object { $_ -match "^$Gpu," }).Split(',')[1].Trim()
    $env:CUDA_VISIBLE_DEVICES = $uuid
    $env:FAIE2_DLL = Join-Path $Candidate 'faie2.dll'
    $out = & 'C:\Program Files\Python311\python.exe' 'E:\ABU\FAIE2\tests\test_park.py' 2>&1 | Out-String
    $code = $LASTEXITCODE
    Add-Content $log $out
    $out
    Write-WindowLog "gate exit $code"
    $passed = $code -eq 0
} finally {
    Remove-Item Env:FAIE2_DLL, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    if ($passed) {
        Copy-Item "$engine\faie2.dll" "$engine\faie2.dll.bak_20261104_prepark"
        Copy-Item "$engine\faie2.cu" "$engine\faie2.cu.bak_20261104_prepark"
        Copy-Item "$Candidate\faie2.dll" "$engine\faie2.dll" -Force
        Copy-Item "$Candidate\faie2.cu" "$engine\faie2.cu" -Force
        Write-WindowLog "PROMOTED candidate; rollback = faie2.dll.bak_20261104_prepark"
    } else {
        Write-WindowLog "NOT promoted; live engine unchanged"
    }
    & (Join-Path $PSScriptRoot 'serve_faie2.ps1') -Gpu $Gpu | ForEach-Object { Write-WindowLog $_ }
}
