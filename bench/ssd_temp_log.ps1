# Logs the Samsung 9100 PRO's temperature (E:, disk 0) to bench\runs\ssd_temp.csv for the bench to read.
# Windows only gives this to an elevated process, so start it once from an Administrator PowerShell:
#   powershell -NoProfile -ExecutionPolicy Bypass -File E:\ABU\FAIE2\bench\ssd_temp_log.ps1
# It reads, writes that one file, changes no setting, installs nothing, and ends by itself after -Hours.
param([int] $Seconds = 10, [double] $Hours = 4)
$out = Join-Path $PSScriptRoot 'runs\ssd_temp.csv'
if (-not (Test-Path $out)) { 'unix_time,temp_c,temp_max_c' | Set-Content $out }
$end = (Get-Date).AddHours($Hours)
"logging to $out until $end. Leave this window open."
while ((Get-Date) -lt $end) {
    try {
        $c = Get-Disk -Number 0 | Get-StorageReliabilityCounter -ErrorAction Stop
        $line = '{0},{1},{2}' -f [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(), $c.Temperature, $c.TemperatureMax
    } catch {
        $line = '{0},,' -f [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        "read failed: $($_.Exception.Message)"
    }
    Add-Content $out $line
    Start-Sleep $Seconds
}
