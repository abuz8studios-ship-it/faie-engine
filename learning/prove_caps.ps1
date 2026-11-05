# Real agents, one long AIME problem each. The FAIE journal shows how many tokens actually came through.
$root = 'E:\ABU\FAIE2\learning'
$out = Join-Path $root 'runs\prove_caps.log'
$cases = Get-Content (Join-Path $root 'heldout\aime26.json') -Raw -Encoding utf8 | ConvertFrom-Json
$case = $cases | Where-Object id -eq 'aime26_08'
$ask = $case.prompt + "`nDo not use any tools. Expected work is long; finish it."
function Write-ProofLog($m) { $l = "$(Get-Date -Format HH:mm:ss) $m"; $l; Add-Content $out $l }

$node = 'C:\ABUZ8-Agents\ABUZ8-OPC-1\resources\runtime\node\node.exe'
$claw = 'C:\ABUZ8-Agents\ABUZ8-OPC-1\resources\app\openclaw.mjs'
$env:OPENCLAW_STATE_DIR = 'C:\Users\wirec\.openclaw-OPC-1\home'
$env:OPENCLAW_CONFIG_PATH = 'C:\Users\wirec\.openclaw-OPC-1\home\openclaw.json'
Write-ProofLog "validate: $((& $node $claw config validate 2>&1 | Out-String).Trim())"

$t = Get-Date
$sid = 'faie-cap-proof-' + (Get-Date -Format 'yyyyMMddHHmmss')
$claw_out = & $node $claw agent --agent zait --session-id $sid --thinking high --timeout 600 --message $ask --json 2>&1 | Out-String
[IO.File]::WriteAllText((Join-Path $root 'runs\prove_caps_openclaw.txt'), $claw_out)
Write-ProofLog ("openclaw done in {0:N0}s, expected {1}, contains answer: {2}" -f ((Get-Date) - $t).TotalSeconds, $case.expected, ($claw_out -match "\b$($case.expected)\b"))

$t = Get-Date
$h_out = & hermes chat -q $ask -Q 2>&1 | Out-String
[IO.File]::WriteAllText((Join-Path $root 'runs\prove_caps_hermes.txt'), $h_out)
Write-ProofLog ("hermes done in {0:N0}s, expected {1}, contains answer: {2}" -f ((Get-Date) - $t).TotalSeconds, $case.expected, ($h_out -match "\b$($case.expected)\b"))
Write-ProofLog 'finished'
