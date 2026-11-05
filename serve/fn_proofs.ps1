# Acceptance proofs for Aisha's order "FAIE2-FN server shim" (2026-10-27), written to E:\ABU\factory\staging\fn-server\.
# Run after serve_fn.ps1 reports READY. Reads the server, writes files; starts and stops nothing.
param([int] $Port = 8310, [string] $Out = 'E:\ABU\factory\staging\fn-server', [string] $Oracle = '')
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Out | Out-Null
$base = "http://127.0.0.1:$Port"
$logs = Join-Path $PSScriptRoot 'logs'

# 1. server-start log (model loaded + listening lines)
Copy-Item (Join-Path $logs 'fn_server.out.log') (Join-Path $Out '1_server_start.log') -Force
Get-Content (Join-Path $logs 'fn_server.err.log') -ErrorAction SilentlyContinue | Set-Content (Join-Path $Out '1_server_start.err.log')

# 2. GET /health and /v1/models
curl.exe -s "$base/health" -o (Join-Path $Out '2_health.json')
curl.exe -s "$base/v1/models" -o (Join-Path $Out '2_models.json')

# 3. a Hermes-shaped system + user chat, non-streaming
$req = @{
    model = 'qwen3.8-flash-next-faie2fn'
    messages = @(
        @{ role = 'system'; content = 'You are Hermes, a concise assistant for ABUZ8. Answer directly.' },
        @{ role = 'user'; content = 'In two sentences: what is a mixture-of-experts language model?' }
    )
    max_tokens = 256
    chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 6
$reqFile = Join-Path $Out '3_chat_request.json'
[IO.File]::WriteAllText($reqFile, $req)
$t0 = Get-Date
curl.exe -s "$base/v1/chat/completions" -H 'Content-Type: application/json' --data-binary "@$reqFile" -o (Join-Path $Out '3_chat_response.json')
$wall = ((Get-Date) - $t0).TotalSeconds

# 4. timing line
$r = Get-Content (Join-Path $Out '3_chat_response.json') -Raw | ConvertFrom-Json
$t = $r.timings
$line = "prompt_tokens={0} generated_tokens={1} wall_s={2:N2} prompt_tok_s={3} decode_tok_s={4} finish_reason={5}" -f `
    $r.usage.prompt_tokens, $r.usage.completion_tokens, $wall, $t.prompt_per_second, $t.predicted_per_second, $r.choices[0].finish_reason
$line | Set-Content (Join-Path $Out '4_timing.txt')
$line

# 5. the oracle gate line from the gate run of this build
if ($Oracle -and (Test-Path $Oracle)) {
    (Select-String -Path $Oracle -Pattern 'ORACLE GATE|top-1 agreement').Line | Set-Content (Join-Path $Out '5_oracle_gate.txt')
}
Get-ChildItem $Out | Select-Object Name, Length | Format-Table -AutoSize | Out-String
