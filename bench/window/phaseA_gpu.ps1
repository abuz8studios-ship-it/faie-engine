# Phase A harness job on one GPU: single-stream ref x2 (+ token check vs a previous ref) then lanes. 2026-11-18 Grok Bot.
param([string]$RunDir, [string]$Tag, [string]$Gpu, [string]$Dll, [string]$Model, [string]$LanesDll = '', [string]$PrevRef = '', [int[]]$Lanes = @(8, 12, 16), [int]$CapSec = 150)
$py = 'C:\Program Files\Python311\python.exe'; $h = 'E:\ABU\FAIE2\engine\q4mix\lanes_gate_q4mix.py'
$env:CUDA_VISIBLE_DEVICES = $Gpu; $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:LANES_MODEL = $Model
function P($m) { "$(Get-Date -Format o) [$Tag] $m" | Out-File -Append "$RunDir\window.log" }
function Run($argList, $log) {
  $p = Start-Process $py -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"; $null = $p.Handle
  if (-not $p.WaitForExit($CapSec * 1000)) { taskkill /PID $p.Id /T /F | Out-Null; return 'TIMEOUT' }; return $p.ExitCode }
Set-Location $RunDir
$env:FAIE2_DLL = $Dll; $rc = Run @("`"$h`"", 'ref', "`"$RunDir\${Tag}_ref.json`"") "$RunDir\${Tag}_ref.log"; P "ref rc=$rc"
if ($PrevRef) { & $py -c "import json;a=json.load(open(r'$RunDir\${Tag}_ref.json'))['cases'];b=json.load(open(r'$PrevRef'))['cases'];d=[k for k in b if a.get(k,{}).get('out')!=b[k]['out']];print('same tokens as $PrevRef :',not d,'diff:',d)" *> "$RunDir\${Tag}_ref_vs_prev.log"; P (Get-Content "$RunDir\${Tag}_ref_vs_prev.log" -Raw) }
if ($LanesDll) { $env:FAIE2_DLL = $LanesDll }
foreach ($L in $Lanes) {
  if (Test-Path "$RunDir\STOP") { P "STOP before lanes $L"; break }
  $rc = Run @("`"$h`"", 'lanes', "`"$RunDir\${Tag}_ref.json`"", $L, 4096) "$RunDir\${Tag}_lanes_L$L.log"; P "lanes $L rc=$rc"
}
P 'done'
