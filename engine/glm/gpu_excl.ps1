# Exclusive GPU window for SPEED benches while two builders share the cards (swarm 2026-11-03).
# Correctness runs need no lock but MUST set G2_SLOTS<=300 and G2_LOCK=0, and must not start while the lock file exists.
#   powershell -File gpu_excl.ps1 -Owner prefill -Body { ...bench commands... }   (or & .\gpu_excl.ps1 -Owner x -Body {...})
param([Parameter(Mandatory)] [scriptblock] $Body, [string] $Owner = '?')
$lock = 'E:\ABU\FAIE2\engine\glm\GPU_EXCLUSIVE.lock'
while ($true) {
    try { $fs = [IO.File]::Open($lock, 'CreateNew', 'Write', 'None'); break } catch { Start-Sleep 10 }
}
try {
    $w = [IO.StreamWriter]::new($fs)
    $w.Write("$Owner $(Get-Date -Format s)")
    $w.Flush()
    # wait until no other FAIE test process holds the cards
    while (Get-CimInstance Win32_Process -Filter "Name like 'faie_glm2%'" -ErrorAction SilentlyContinue) { Start-Sleep 5 }
    Remove-Item Env:G2_SLOTS, Env:G2_LOCK -ErrorAction SilentlyContinue
    & $Body
} finally {
    $fs.Dispose()
    Remove-Item $lock -ErrorAction SilentlyContinue
}
