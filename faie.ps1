# One command for FAIE.
#   .\faie.ps1 status            what is running, on which card
#   .\faie.ps1 list              every registered brain
#   .\faie.ps1 run flashnext     Flash-Next on both GPUs
#   .\faie.ps1 run 27b           27B on GPU1, Flash-Next on GPU0
#   .\faie.ps1 run glm           GLM on both GPUs
#   .\faie.ps1 build             build every engine (CPU only)
param([Parameter(Position = 0)][ValidateSet('status', 'list', 'run', 'build', 'hub-search', 'hub-info')][string] $Cmd = 'status',
      [Parameter(Position = 1)][string] $Brain = '', [ValidateSet(1,2,4,8)] [int] $Lanes = 1)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
switch ($Cmd) {
    { $_ -in 'hub-search','hub-info' } {
        $action = if ($Cmd -eq 'hub-search') { 'search' } else { 'inspect' }
        & 'C:/Program Files/Python311/python.exe' (Join-Path $root 'tools/faie_hub.py') $action $Brain
        exit $LASTEXITCODE
    }
    'status' {
        nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
        foreach ($port in 8300, 8310, 8311, 8312, 8315) {
            $h = curl.exe -s -m 2 "http://127.0.0.1:$port/health" 2>$null
            "port ${port}: $(if ($h) { 'up' } else { 'down' })"
        }
        $m = curl.exe -s -m 15 'http://127.0.0.1:8310/v1/models' 2>$null | ConvertFrom-Json
        $m.data | Where-Object { $_.loaded } | ForEach-Object { "loaded: $($_.id)" }
    }
    'list' {
        $m = curl.exe -s -m 15 'http://127.0.0.1:8310/v1/models' 2>$null | ConvertFrom-Json
        $m.data | ForEach-Object { '{0,-46} {1,-14} {2}' -f $_.id, $_.faie.status, $(if ($_.loaded) { 'LOADED' } else { '' }) }
    }
    'run' {
        if ($Brain -notin 'flashnext', '27b', 'glm', 'deepseek') { throw 'run takes flashnext, 27b, glm or deepseek' }
        & (Join-Path $root 'serve\switch_brain.ps1') -To $Brain -Lanes $Lanes
    }
    'build' { cmd /c (Join-Path $root 'engine\build_all.cmd'); if ($LASTEXITCODE) { throw "build failed: $LASTEXITCODE" } }
}
