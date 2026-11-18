p = r"E:\ABU\FAIE2\bench\window\restore.ps1"
s = open(p, encoding="utf-8-sig").read()
old = "$r = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = $j.cmd; CurrentDirectory = $j.cwd}"
new = ("# 12:55 fix: under conhost --headless (no Windows Terminal window to close; a closed/Ctrl+C'd console killed :8310 at 12:31:59)\n"
       "  $r = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = \"conhost.exe --headless $($j.cmd)\"; CurrentDirectory = $j.cwd}")
assert s.count(old) == 1; s = s.replace(old, new)
anchor = "$ans = $null; for ($i = 0;"
fd = ("# front door :8310 (not part of the Studio tree): start it headless if it is down; logs rotated by rename, never deleted\n"
      "if (-not (Get-NetTCPConnection -State Listen -LocalPort 8310 -ErrorAction SilentlyContinue)) {\n"
      "  $st = Get-Date -Format yyyyMMdd_HHmmss\n"
      "  foreach ($n in 'fn_server.out.log', 'fn_server.err.log') { $f = \"E:\\ABU\\FAIE2\\serve\\logs\\$n\"; if (Test-Path $f) { Move-Item $f ($f -replace '\\.log$', \".$st.log\") } }\n"
      "  $fr = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = 'conhost.exe --headless cmd.exe /c E:\\ABU\\FAIE2\\bench\\window\\frontdoor_8310.cmd'; CurrentDirectory = 'E:\\ABU\\FAIE2\\serve'}\n"
      "  L \"front door :8310 was down - started headless (conhost pid $($fr.ProcessId))\"; Start-Sleep 5\n"
      "}\n")
assert s.count(anchor) == 1; s = s.replace(anchor, fd + anchor)
open(p, "w", encoding="utf-8").write(s); print("ok")
