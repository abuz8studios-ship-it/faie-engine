# GLM-5.3-Flash hybrid placement bench (llama.cpp b11960): attention/dense/shared on GPU,
# expert banks placed per layer on CPU / CUDA0 / CUDA1 with -ot. Oracle prompt and method
# match oracle/glm_5_3_flash_q3km.md (chat, temp 0, max_tokens 150, predicted_per_second).
# Usage: .\glm_hybrid.ps1 -Cpu '([0-9]|[12][0-9]|30)' -Cuda0 '3[1-7]' -Cuda1 '(3[89]|4[0-4])' [-Threads 16] [-Runs 2] [-Keep]
#        -Cpu ALL puts every expert bank on CPU (--cpu-moe).
param([string] $Cpu = 'ALL', [string] $Cuda0 = '', [string] $Cuda1 = '', [int] $Threads = 16, [int] $Runs = 2, [int] $Warm = 3,
      [int] $Port = 8313, [int] $Ctx = 4096, [string] $Label = '', [switch] $Keep, [string[]] $Extra = @(),
      [string[]] $Fresh = @())  # extra measured runs on prompts the warm-up never saw (300 tokens each; fair for caches)
$ErrorActionPreference = 'Stop'
$RT = 'E:\ABU\MODELS\runtime\llama-b11960-cuda13\llama-server.exe'
$MODEL = 'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M_fixed\GLM-5.3-Flash-Uncensored-Q3_K_M-00001-of-00004.gguf'
$runDir = Join-Path $PSScriptRoot 'runs'   # not $runs: PowerShell names are case-insensitive (-Runs)
New-Item -ItemType Directory -Force $runDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$log = Join-Path $runDir "glm_hybrid_$stamp"

$a = @('-m', $MODEL, '--host', '127.0.0.1', '--port', "$Port", '-ngl', '99', '-c', "$Ctx",
       '--parallel', '1', '--threads', "$Threads", '--alias', 'glm-hybrid')
if ($Cpu -eq 'ALL') { $a += '--cpu-moe' }
else {
    # b11960 keeps only the LAST -ot flag: pass every rule comma-joined in one value
    $rules = @()
    if ($Cuda0) { $rules += "blk\.($Cuda0)\.ffn_.*_exps\.=CUDA0" }
    if ($Cuda1) { $rules += "blk\.($Cuda1)\.ffn_.*_exps\.=CUDA1" }
    $rules += "blk\.($Cpu)\.ffn_.*_exps\.=CPU"
    $a += @('-ot', ($rules -join ','))
}
$a += $Extra
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "port $Port busy" }
$t0 = Get-Date
$p = Start-Process -FilePath $RT -ArgumentList $a -WorkingDirectory (Split-Path $RT) -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$log.out.log" -RedirectStandardError "$log.err.log"
$up = $false
while (((Get-Date) - $t0).TotalSeconds -lt 1200) {
    Start-Sleep 5
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break }
    $h = curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null
    if ($h -match '"status"\s*:\s*"ok"') { $up = $true; break }
}
$loadS = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
if (-not $up) {
    Get-Content "$log.err.log" -Tail 25
    if (Get-Process -Id $p.Id -ErrorAction SilentlyContinue) { Stop-Process -Id $p.Id -Force }
    throw "server did not come up (load ${loadS}s); see $log.err.log"
}
$vram = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join '/'
$body = @{ model = 'glm-hybrid'; temperature = 0.0; max_tokens = 150
           messages = @(@{ role = 'user'; content = 'Say the numbers one to five, one per line, nothing else.' }) } | ConvertTo-Json -Depth 5
$bodyFile = "$log.req.json"; [IO.File]::WriteAllText($bodyFile, $body)
$results = @()
# warm-up: CPU-side expert pages fault in from the SSD over several requests (one is not enough)
$warmBody = $body -replace '"max_tokens":\s*150', '"max_tokens": 300'
$warmFile = "$log.warm.json"; [IO.File]::WriteAllText($warmFile, $warmBody)
for ($w = 1; $w -le $Warm; $w++) {
    $r = curl.exe -s -m 900 -H 'Content-Type: application/json' --data-binary "@$warmFile" "http://127.0.0.1:$Port/v1/chat/completions" | ConvertFrom-Json
    "warm $w  decode {0:N2} tok/s  n={1}" -f $r.timings.predicted_per_second, $r.timings.predicted_n
}
for ($i = 1; $i -le $Runs; $i++) {   # measured warm runs
    $r = curl.exe -s -m 900 -H 'Content-Type: application/json' --data-binary "@$bodyFile" "http://127.0.0.1:$Port/v1/chat/completions" | ConvertFrom-Json
    $tm = $r.timings
    $txt = "$($r.choices[0].message.content)".Trim()
    $results += [pscustomobject]@{ run = $i; decode_tps = [math]::Round($tm.predicted_per_second, 2)
        prefill_tps = [math]::Round($tm.prompt_per_second, 2); tokens = $tm.predicted_n; answer = $txt }
    "run $i  decode {0:N2} tok/s  prefill {1:N2}  n={2}  answer={3}" -f $tm.predicted_per_second, $tm.prompt_per_second, $tm.predicted_n, ($txt -replace "`n", ' | ')
}
$k = 0
foreach ($fp in $Fresh) {
    $k++
    $fb = @{ model = 'glm-hybrid'; temperature = 0.0; max_tokens = 300
             messages = @(@{ role = 'user'; content = $fp }) } | ConvertTo-Json -Depth 5
    $ff = "$log.fresh$k.json"; [IO.File]::WriteAllText($ff, $fb)
    $r = curl.exe -s -m 900 -H 'Content-Type: application/json' --data-binary "@$ff" "http://127.0.0.1:$Port/v1/chat/completions" | ConvertFrom-Json
    $tm = $r.timings
    $results += [pscustomobject]@{ run = "fresh$k"; decode_tps = [math]::Round($tm.predicted_per_second, 2)
        prefill_tps = [math]::Round($tm.prompt_per_second, 2); tokens = $tm.predicted_n; answer = ("$($r.choices[0].message.content)".Trim() -replace "`n", ' | ').Substring(0, [Math]::Min(80, "$($r.choices[0].message.content)".Trim().Length)) }
    "fresh $k  decode {0:N2} tok/s  n={1}  prompt='{2}'" -f $tm.predicted_per_second, $tm.predicted_n, $fp
}
$rec = [pscustomobject]@{ label = $Label; stamp = $stamp; cpu = $Cpu; cuda0 = $Cuda0; cuda1 = $Cuda1; threads = $Threads
    ctx = $Ctx; extra = ($Extra -join ' '); load_s = $loadS; vram_mib = $vram; runs = $results }
$rec | ConvertTo-Json -Depth 5 | Set-Content "$log.json" -Encoding utf8
"load ${loadS}s  vram(MiB) $vram  -> $log.json"
if ($Keep) { "kept running: pid=$($p.Id) port=$Port" } else { Stop-Process -Id $p.Id -Force; Start-Sleep 3 }
