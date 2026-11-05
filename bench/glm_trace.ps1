# Nsight Systems trace of GLM-5.3 decode on llama.cpp with the GLM-mode placement (no MTP, 48 tokens),
# then GPU busy/idle per token via nsys_busy.py. Output: bench\profiles\glm_trace_<stamp>.*
param([int] $Gen = 48, [string] $Cpu = '[0-9]|[12][0-9]')
$ErrorActionPreference = 'Continue'   # native stderr lines must not abort (PS 5.1)
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.5.2\target-windows-x64\nsys.exe'
$bench = 'E:\ABU\MODELS\runtime\llama-b11960-cuda13\llama-bench.exe'
$MODEL = 'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M_fixed\GLM-5.3-Flash-Uncensored-Q3_K_M-00001-of-00004.gguf'
$dir = Join-Path $PSScriptRoot 'profiles'; New-Item -ItemType Directory -Force $dir | Out-Null
$out = Join-Path $dir ("glm_trace_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$ot = "blk\.(3[0-7])\.ffn_.*_exps\.=CUDA0;blk\.(3[89]|4[0-4])\.ffn_.*_exps\.=CUDA1;blk\.($Cpu)\.ffn_.*_exps\.=CPU"
# untraced warm-up so the CPU-side experts are in the file cache, then the traced run
& $bench -m $MODEL -ngl 99 -ot $ot -p 0 -n $Gen -r 2 -t 16 2>&1 | Select-String 'tg|error' | ForEach-Object { "warm: $($_.Line)" }
& $nsys profile -t cuda --cuda-memory-usage=false -o $out --force-overwrite true $bench -m $MODEL -ngl 99 -ot $ot -p 0 -n $Gen -r 1 -t 16 2>&1 |
    Select-String 'tg|error|Generated' | ForEach-Object { $_.Line }
& $nsys export -t sqlite -o "$out.sqlite" --force-overwrite true "$out.nsys-rep" | Out-Null
py -3.11 (Join-Path $PSScriptRoot 'nsys_busy.py') "$out.sqlite" ($Gen + 1)
