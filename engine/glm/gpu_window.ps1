# GPU window for FAIE-GLM tests: stop the served GLM (Maya), wait until both cards are empty, run the given script
# block, then start the served GLM again (detached, so the watchdog keeps owning it).
param([Parameter(Mandatory)] [scriptblock] $Body)
& E:\ABU\FAIE2\serve\serve_glm.ps1 -Stop | Out-Host
$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline) {
    $used = nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | ForEach-Object { [int] $_ }
    if (($used | Measure-Object -Maximum).Maximum -lt 1024) { break }
    Start-Sleep 2
}
"cards: $(($used | ForEach-Object { "$_ MiB" }) -join ', ')"
try { & $Body } finally {
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = 'cmd.exe /c powershell.exe -NoProfile -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_glm.ps1 > E:\ABU\FAIE2\serve\logs\serve_glm_launch.log 2>&1'
        CurrentDirectory = 'E:\ABU\FAIE2\serve' }
    "served GLM relaunch pid=$($r.ProcessId)"
}
