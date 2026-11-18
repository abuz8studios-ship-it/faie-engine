param($tag)
$env:CUDA_VISIBLE_DEVICES = "GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0"
& "C:\Program Files\Python311\python.exe" qmma_ab.py $tag @args *> "ab_$tag.log"
Get-Content "ab_$tag.log" | Select-String -NotMatch '^\{'
