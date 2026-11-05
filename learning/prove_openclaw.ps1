# One long AIME problem through the live OpenClaw gateway; the FAIE journal shows the tokens that came through.
$root = 'E:\ABU\FAIE2\learning'
$case = (Get-Content "$root\heldout\aime26.json" -Raw -Encoding utf8 | ConvertFrom-Json) | Where-Object id -eq 'aime26_08'
$ask = $case.prompt + "`nDo not use any tools. Expected work is long; finish it."
$env:OPENCLAW_STATE_DIR = 'C:\Users\wirec\.openclaw-OPC-1\home'
$env:OPENCLAW_CONFIG_PATH = 'C:\Users\wirec\.openclaw-OPC-1\home\openclaw.json'
$t = Get-Date
$sid = 'faie-cap-proof-' + (Get-Date -Format 'yyyyMMddHHmmss')
$o = & 'C:\ABUZ8-Agents\ABUZ8-OPC-1\resources\runtime\node\node.exe' 'C:\ABUZ8-Agents\ABUZ8-OPC-1\resources\app\openclaw.mjs' agent --agent zait --session-id $sid --thinking high --timeout 600 --message $ask --json 2>&1 | Out-String
[IO.File]::WriteAllText("$root\runs\prove_caps_openclaw.txt", $o)
"openclaw {0:N0}s, expected {1}" -f ((Get-Date) - $t).TotalSeconds, $case.expected
$k = $o.IndexOf('"error"')
if ($k -ge 0) { $o.Substring($k, [math]::Min(200, $o.Length - $k)) }
Start-Sleep 2
$e = Get-ChildItem "$root\episodes" -Filter *.jsonl | Sort-Object LastWriteTime | Select-Object -Last 1
Get-Content $e.FullName -Tail 3 | ForEach-Object {
    $x = $_ | ConvertFrom-Json
    $a = $x.answer -replace '\s+', ' '
    "$($x.ts) out=$($x.completion_n) finish=$($x.finish) prompt=$($x.prompt_n) cached=$($x.cached_n) src=$($x.cache_source) tail=" + $a.Substring([math]::Max(0, $a.Length - 40))
}
