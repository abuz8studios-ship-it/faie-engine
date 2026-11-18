# Runs elevated, because the board's voltage, current and fan sensors need it. Watches for bench\runs\hw_request_<label>.txt
# (its text: seconds) and logs that long; ends when the window ends. Reads sensors only: it sets no clock, voltage, power
# limit, fan curve or Windows setting. HWiNFO runs from a private copy, so the installed copy's settings stay as they are.
param([double] $Hours = 3)
$runs = Join-Path $PSScriptRoot 'runs'
$dir = Join-Path $runs 'hwinfo_portable'
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item 'C:\Program Files\HWiNFO64\HWiNFO64.EXE' $dir -Force
@'
[Settings]
SensorsOnly=1
ShowWelcomeAndProgress=0
MinimalizeSensors=1
MinimalizeMainWnd=1
OpenSensors=1
AutoUpdate=0
'@ | Set-Content (Join-Path $dir 'HWiNFO64.INI')

function Save-HardwareSnapshot([string] $label, [int] $seconds) {
    $stamp = Get-Date -Format yyyyMMdd_HHmmss
    $base = Join-Path $runs "hw_${label}_$stamp"
    nvidia-smi -q -d POWER,VOLTAGE,CLOCK,PERFORMANCE,TEMPERATURE | Set-Content "$base.nvsmi_start.txt"
    $dmon = Start-Process nvidia-smi -ArgumentList 'dmon', '-s', 'pucmet', '-d', '1', '-o', 'T', '-f', "$base.dmon.txt" -WindowStyle Hidden -PassThru
    $perf = Start-Process typeperf -ArgumentList '"\Processor Information(_Total)\Processor Frequency"', '"\Processor Information(_Total)\% Processor Performance"', '"\Processor Information(_Total)\% Processor Utility"', '"\PhysicalDisk(0 E:)\Avg. Disk sec/Read"', '"\PhysicalDisk(0 E:)\Disk Read Bytes/sec"', '"\Memory\Pages Input/sec"', '"\Memory\Available MBytes"', '-si', '1', '-sc', "$seconds", '-f', 'CSV', '-o', "$base.perf.csv", '-y' -WindowStyle Hidden -PassThru
    $hw = $null
    try {
        $hw = Start-Process (Join-Path $dir 'HWiNFO64.EXE') -ArgumentList "-l$base.hwinfo.csv", '-poll_rate=2000' -WorkingDirectory $dir -PassThru
    } catch { "HWiNFO did not start: $($_.Exception.Message)" | Set-Content "$base.hwinfo_error.txt" }
    Start-Sleep $seconds
    if ($hw) { Stop-Process -Id $hw.Id -Force -ErrorAction SilentlyContinue }
    Stop-Process -Id $dmon.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $perf.Id -Force -ErrorAction SilentlyContinue
    nvidia-smi -q -d POWER,VOLTAGE,CLOCK,PERFORMANCE,TEMPERATURE | Set-Content "$base.nvsmi_end.txt"
}

$static = [ordered] @{
    board = Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer, Product, Version
    bios = Get-CimInstance Win32_BIOS | Select-Object SMBIOSBIOSVersion, ReleaseDate
    cpu = Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, L2CacheSize, L3CacheSize
    ram = Get-CimInstance Win32_PhysicalMemory | Select-Object BankLabel, DeviceLocator, Manufacturer, PartNumber, Capacity, Speed, ConfiguredClockSpeed, ConfiguredVoltage, MinVoltage, MaxVoltage
    power_plan = (powercfg /getactivescheme) -join ' '
    pagefile = Get-CimInstance Win32_PageFileUsage | Select-Object Name, AllocatedBaseSize, CurrentUsage, PeakUsage
    ssd = Get-Disk -Number 0 | Get-StorageReliabilityCounter | Select-Object Temperature, TemperatureMax, Wear, ReadErrorsTotal, PowerOnHours
    hags = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -ErrorAction SilentlyContinue).HwSchMode
}
$static | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $runs 'hw_static.json')

$end = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $end -and -not (Test-Path (Join-Path $runs 'window3.done'))) {
    foreach ($f in Get-ChildItem $runs -Filter 'hw_request_*.txt' -ErrorAction SilentlyContinue) {
        $label = $f.BaseName.Substring('hw_request_'.Length)
        $secs = [int] (Get-Content $f.FullName -Raw)
        Remove-Item $f.FullName
        Save-HardwareSnapshot $label $secs
    }
    Start-Sleep 2
}
