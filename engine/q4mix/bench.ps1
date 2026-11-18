param($tag, $nt = 8)
$env:CUDA_VISIBLE_DEVICES = "GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0"
& "C:\Program Files\Python311\python.exe" qmma_bench.py $tag $nt *> "bench_$tag.log"
Get-Content "bench_$tag.log" | Select-String -NotMatch '^\{'
