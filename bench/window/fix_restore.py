p = r"E:\ABU\FAIE2\bench\window\restore.ps1"
s = open(p, encoding="utf-8-sig").read()
old = "? { $_.CommandLine -match 'lanes_gate_q4mix|real_path\\.py|gsm_eval|phaseA_gpu' -and"
assert s.count(old) == 1, s.count(old)
new = "? { (($_.Name -eq 'python.exe' -and $_.CommandLine -match 'lanes_gate_q4mix|real_path\\.py|gsm_eval|cb_gate\\.py|prof_lanes\\.py') -or $_.CommandLine -match 'phaseA_gpu') -and"
open(p, "w", encoding="utf-8").write(s.replace(old, new)); print("ok")
