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
        if ($Lanes -ne 1) { throw 'The exclusive selector uses one active request per model.' }
        $aliases = @{'flashnext'='qwen3.8-flash-next-faie2fn'; '27b'='qwen3.8-27b-faie2'; 'glm'='glm-5.3-flash'; 'deepseek'='deepseek-v4.1-flash'}
        $model = if ($aliases.ContainsKey($Brain)) { $aliases[$Brain] } else { $Brain }
        $registered = (Invoke-RestMethod 'http://127.0.0.1:8350/v1/models').data.id
        if ($model -notin $registered) { throw "Unknown selector model '$model'. Use faie.ps1 list." }
        $body = @{model=$model;prompt='Hello';max_tokens=1;temperature=0} | ConvertTo-Json
        Invoke-RestMethod 'http://127.0.0.1:8310/v1/completions' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 1800
    }
    'build' { cmd /c (Join-Path $root 'engine\build_all.cmd'); if ($LASTEXITCODE) { throw "build failed: $LASTEXITCODE" } }
}
