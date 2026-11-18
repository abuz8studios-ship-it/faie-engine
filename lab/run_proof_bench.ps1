# Bench the proof merge and both parents on CPU (llama.cpp b11960, -ngl 0), below-normal priority so Hermes/DeepSeek win.
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$py = 'E:\ABU\FAIE2\lab\.venv-merge\Scripts\python.exe'
Set-Location E:\ABU\FAIE2\lab
$jobs = @(
  @{ m = 'abuz8-olive-0.5b-hammer-slerp'; p = 8394 },
  @{ m = 'Qwen__Qwen2.5-0.5B-Instruct'; p = 8395 },
  @{ m = 'MadeAgents__Hammer2.0-0.5b'; p = 8396 }
)
$procs = foreach ($j in $jobs) {
  $log = "logs\bench_$($j.m).log"
  $cmd = "& '$py' bench_lab.py run --model $($j.m) --base-url http://127.0.0.1:$($j.p)/v1 --suites gsm8k,humaneval,mbpp,ifeval --n 50 --workers 2 --route 'llama.cpp b11960 CPU q8_0' *>> $log; " +
         "& '$py' bench_lab.py run --model $($j.m) --base-url http://127.0.0.1:$($j.p)/v1 --suites mmlu_pro --n 70 --workers 2 --route 'llama.cpp b11960 CPU q8_0' *>> $log; " +
         "& '$py' bench_lab.py run --model $($j.m) --base-url http://127.0.0.1:$($j.p)/v1 --suites aime --n 15 --max-tokens 1536 --workers 2 --route 'llama.cpp b11960 CPU q8_0' *>> $log"
  $pr = Start-Process -PassThru -WindowStyle Hidden powershell -ArgumentList '-NoProfile', '-Command', $cmd
  $pr.PriorityClass = 'BelowNormal'; $pr
}
"started: " + ($procs | % Id)
