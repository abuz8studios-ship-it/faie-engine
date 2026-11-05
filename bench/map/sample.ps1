# Samples the energy/traffic map once a second for N seconds -> CSV. Usage: sample.ps1 -Sec 120 -Out file.csv
param([int]$Sec = 120, [string]$Out)
$ctr = '\Processor(_Total)\% Processor Time','\PhysicalDisk(_Total)\Disk Read Bytes/sec','\Memory\Available MBytes'
"t,gpu,power_w,sm_pct,mem_pct,pcie_rx_mb,pcie_tx_mb,cpu_pct,ssd_read_mb,avail_mb" | Set-Content $Out
$dm = Start-Process nvidia-smi -ArgumentList 'dmon','-s','put','-d','1','-c',"$Sec" -NoNewWindow -PassThru -RedirectStandardOutput "$Out.dmon"
for ($i = 0; $i -lt $Sec; $i++) {
    $s = (Get-Counter $ctr -ErrorAction SilentlyContinue).CounterSamples
    "$i,sys,,,,,,$([math]::Round($s[0].CookedValue,1)),$([math]::Round($s[1].CookedValue/1MB,1)),$([math]::Round($s[2].CookedValue))" | Add-Content $Out
}
