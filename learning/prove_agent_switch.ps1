# Real OpenClaw and Hermes taking turns, short replies. The journal shows how much of each prompt was reused.
$env:OPENCLAW_STATE_DIR = 'C:\Users\wirec\.openclaw-OPC-1\home'
$env:OPENCLAW_CONFIG_PATH = 'C:\Users\wirec\.openclaw-OPC-1\home\openclaw.json'
$node = 'C:\ABUZ8-Agents\ABUZ8-OPC-1\resources\runtime\node\node.exe'
$claw = 'C:\ABUZ8-Agents\ABUZ8-OPC-1\resources\app\openclaw.mjs'
$ask = 'Reply with exactly FAIE_READY. Do not use any tools.'
$start = Get-Date
foreach ($round in 1..3) {
    $t = Get-Date
    $o = & $node $claw agent --agent zait --session-id "faie-switch-$($start.ToString('HHmmss'))-$round" --message $ask --json 2>&1 | Out-String
    "round $round openclaw {0:N1}s ready={1}" -f ((Get-Date) - $t).TotalSeconds, ($o -match 'FAIE_READY"')
    $t = Get-Date
    $h = & hermes chat -q $ask -Q 2>&1 | Out-String
    "round $round hermes   {0:N1}s ready={1}" -f ((Get-Date) - $t).TotalSeconds, ($h -match 'FAIE_READY')
}
Start-Sleep 2
$e = Get-ChildItem 'E:\ABU\FAIE2\learning\episodes' -Filter *.jsonl | Sort-Object LastWriteTime | Select-Object -Last 1
Get-Content $e.FullName | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { ([datetime]$_.ts) -ge $start -and $_.prompt_n -gt 3000 } |
    ForEach-Object { "$($_.ts) prompt=$($_.prompt_n) cached=$($_.cached_n) src=$($_.cache_source) out=$($_.completion_n) finish=$($_.finish)" }
