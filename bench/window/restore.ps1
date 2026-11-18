# Idempotent restore: stop window processes, relaunch Studio with its recorded cmdline, verify DeepSeek via :8310. 2026-11-18 Grok Bot.
param([Parameter(Mandatory)][string]$RunDir, [string]$Why = 'normal')
$ErrorActionPreference = 'Continue'
function L($m) { "$(Get-Date -Format o) [restore:$Why] $m" | Tee-Object -Append "$RunDir\window.log" }
if (Test-Path "$RunDir\RESTORED") { L 'already restored'; exit 0 }
New-Item -ItemType File -Force "$RunDir\STOP" | Out-Null
# window-only processes: benchmark clients, temp front door :8319, temp selector (only if Studio is not running)
Get-CimInstance Win32_Process | ? { (($_.Name -eq 'python.exe' -and $_.CommandLine -match 'lanes_gate_q4mix|real_path\.py|gsm_eval|cb_gate\.py|prof_lanes\.py') -or $_.CommandLine -match 'phaseA_gpu') -and $_.ProcessId -ne $PID } | % { L "kill bench pid $($_.ProcessId)"; taskkill /PID $_.ProcessId /T /F | Out-Null }
foreach ($port in 8319) { $c = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue; foreach ($p in ($c.OwningProcess | Sort -Unique)) { L "kill :$port pid $p"; taskkill /PID $p /T /F | Out-Null } }
$studio = Get-NetTCPConnection -State Listen -LocalPort 8340 -ErrorAction SilentlyContinue
if (-not $studio) {
  $c = Get-NetTCPConnection -State Listen -LocalPort 8350 -ErrorAction SilentlyContinue
  foreach ($p in ($c.OwningProcess | Sort -Unique)) { L "kill temp selector pid $p"; taskkill /PID $p /T /F | Out-Null }
  Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'selector_window\.json' } | % { taskkill /PID $_.ProcessId /T /F | Out-Null }
  Start-Sleep 3
  $j = Get-Content "$RunDir\studio_cmdline.json" -Raw | ConvertFrom-Json
  # 12:55 fix: under conhost --headless (no Windows Terminal window to close; a closed/Ctrl+C'd console killed :8310 at 12:31:59)
  $r = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = "conhost.exe --headless $($j.cmd)"; CurrentDirectory = $j.cwd}
  L "Studio relaunched pid $($r.ProcessId) rc $($r.ReturnValue)"; $studioPid = $r.ProcessId
} else { $studioPid = $studio[0].OwningProcess; L "Studio already up pid $studioPid" }
$h = $null; $end = (Get-Date).AddMinutes(6)
do { Start-Sleep 5; try { $h = (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8350/health -TimeoutSec 5).Content | ConvertFrom-Json } catch { $h = $null } } until (($h -and $h.state -eq 'ready' -and $h.active_model) -or (Get-Date) -gt $end)
L "selector: $($h.state) $($h.active_model) pid $($h.model_pid)"; $ready = Get-Date -Format o
$body = '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"What is 17 times 23? Answer with just the number."}],"max_tokens":64,"temperature":0}'
# front door :8310 (not part of the Studio tree): start it headless if it is down; logs rotated by rename, never deleted
if (-not (Get-NetTCPConnection -State Listen -LocalPort 8310 -ErrorAction SilentlyContinue)) {
  $st = Get-Date -Format yyyyMMdd_HHmmss
  foreach ($n in 'fn_server.out.log', 'fn_server.err.log') { $f = "E:\ABU\FAIE2\serve\logs\$n"; if (Test-Path $f) { Move-Item $f ($f -replace '\.log$', ".$st.log") } }
  $fr = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = 'conhost.exe --headless cmd.exe /c E:\ABU\FAIE2\bench\window\frontdoor_8310.cmd'; CurrentDirectory = 'E:\ABU\FAIE2\serve'}
  L "front door :8310 was down - started headless (conhost pid $($fr.ProcessId))"; Start-Sleep 5
}
$ans = $null; for ($i = 0; $i -lt 3 -and -not $ans; $i++) { try { $resp = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8310/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 240; $ans = ($resp.Content | ConvertFrom-Json).choices[0].message.content } catch { L "smoke err $_"; Start-Sleep 10 } }
$smokeAt = Get-Date -Format o; L "DeepSeek via :8310 answered '$ans'"
$wk = $null; try { $wk = ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8340/api/studio/gpu-control -TimeoutSec 10).Content | ConvertFrom-Json).workers } catch { L "studio status err $_" }
$selPid = (Get-NetTCPConnection -State Listen -LocalPort 8350 -ErrorAction SilentlyContinue | Select -First 1).OwningProcess
$selParent = if ($selPid) { (Get-CimInstance Win32_Process -Filter "ProcessId=$selPid").ParentProcessId } else { $null }
$res = [ordered]@{why = $Why; studio_pid = $studioPid; selector_pid = $selPid; selector_parent_pid = $selParent; selector_ready = $ready; active_model = $h.active_model;
  smoke_answer = $ans; smoke_at = $smokeAt; worker = $wk; ok = ($ans -match '391' -and $selParent -eq $studioPid -and ($wk | ? profile_id -eq 'faie-model-selector').state -eq 'running')}
$res | ConvertTo-Json -Depth 5 | Set-Content "$RunDir\restore_result.json"; L "restore ok=$($res.ok)"
if ($res.ok) { New-Item -ItemType File -Force "$RunDir\RESTORED" | Out-Null }
