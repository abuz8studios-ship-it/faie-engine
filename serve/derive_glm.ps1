# Reproduce the llama.cpp-ready GLM files from pristine orcarouter downloads. Idempotent.
# 1. Q3_K_M shard 1: arch string glm5next -> glm5-next (41 header occurrences, tensor blob untouched).
#    Shards 2-4 carry no arch strings: hardlinked, zero bytes.
# 2. mmproj: projector type glm5next -> glm5v + official KVs from zai-org/GLM-5.3-Flash:
#    clip.vision.swiglu_clamp = 10.0 (f32), image_min/max_pixels = 12544/6272000 (u32)
#    (min/max_image_tokens 16/8000 x patch_area (14x2)^2 = 784).
# Usage: .\derive_glm.ps1 [-Python py]
param([string] $Python = 'py -3.11')
$ErrorActionPreference = 'Stop'
$SRC = 'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M'
$DST = 'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M_fixed'
$MM = 'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored'
$TOOLS = Join-Path $PSScriptRoot 'gguf_tools'
$pyArgs = $Python.Split(' ', 2)
$py = $pyArgs[0]; $pyPre = @()
if ($pyArgs.Count -gt 1) { $pyPre = $pyArgs[1..($pyArgs.Count - 1)] }

function Run-Py($script, $args_) {
    & $py @pyPre (Join-Path $TOOLS $script) @args_
    if ($LASTEXITCODE -ne 0) { throw "$script failed ($LASTEXITCODE)" }
}

New-Item -ItemType Directory -Force $DST | Out-Null
$f1 = 'GLM-5.3-Flash-Uncensored-Q3_K_M-00001-of-00004.gguf'
if (-not (Test-Path (Join-Path $DST $f1))) {
    Run-Py 'gguf_rename.py' @((Join-Path $SRC $f1), (Join-Path $DST $f1), 'glm5next', 'glm5-next')
} else { "shard 1 already derived" }
foreach ($n in 2, 3, 4) {
    $f = 'GLM-5.3-Flash-Uncensored-Q3_K_M-0000{0}-of-00004.gguf' -f $n
    if (-not (Test-Path (Join-Path $DST $f))) {
        fsutil hardlink create (Join-Path $DST $f) (Join-Path $SRC $f) | Out-Null
        "hardlinked shard $n"
    } else { "shard $n already linked" }
}
$mmSrc = Join-Path $MM 'mmproj-GLM-5.3-Flash-Uncensored-F16.gguf'
$mmDst = Join-Path $MM 'mmproj-GLM-5.3-Flash-Uncensored-F16-ready.gguf'
if (-not (Test-Path $mmDst)) {
    $tmp = "$mmDst.step1"
    Run-Py 'gguf_rename.py' @($mmSrc, $tmp, 'glm5next', 'glm5v', '--force')
    Run-Py 'gguf_kv_insert.py' @($tmp, $mmDst, 'f32:clip.vision.swiglu_clamp=10.0',
        'u32:clip.vision.image_min_pixels=12544', 'u32:clip.vision.image_max_pixels=6272000')
    Remove-Item $tmp -Force
} else { "mmproj already derived" }
"DERIVE DONE"
Get-ChildItem $DST | Select-Object Name, @{n = 'GB'; e = { [math]::Round($_.Length / 1GB, 2) } }
Get-Item $mmDst | Select-Object Name, @{n = 'GB'; e = { [math]::Round($_.Length / 1GB, 2) } }
