# FAIE Lab — test, mix and score models (E:\ABU\FAIE2\lab)

Studio → **Lab** tab (or http://127.0.0.1:8366/). Plain buttons for everything below; the command line does the same.

## Start the Lab page
    python E:\ABU\FAIE2\lab\lab_server.py            # :8366, loopback only (8360 belongs to another app)

## Bench Lab (lab\bench_lab.py)
    $py = "E:\ABU\FAIE2\lab\.venv-merge\Scripts\python.exe"     # has lm-eval's IFEval checkers
    & $py lab\bench_lab.py suites
    & $py lab\bench_lab.py run --model deepseek-v4.1-flash --suites gsm8k,speed --n 50        # through :8310
    & $py lab\bench_lab.py run --model NAME --base-url http://127.0.0.1:8394/v1 --n 50 --workers 2 --route "llama.cpp CPU"
    & $py lab\bench_lab.py elo --models "A=http://127.0.0.1:8394/v1,B=http://127.0.0.1:8395/v1" --judge J --judge-url http://127.0.0.1:8398/v1
    & $py lab\bench_lab.py board
Suites: gsm8k, mmlu_pro (fixed 280-item subset, round-robin over 14 categories), humaneval, mbpp (sanitized), ifeval
(lm-eval official checkers, strict prompt-level + instruction-level), aime (2024+2025), speed (single-stream decode,
TTFT, prefill, lanes 1/4/8 aggregate). Greedy, thinking off, zero-shot. Results: lab\leaderboard.sqlite +
lab\leaderboard.json; per-item answers in lab\runs\. Wilson 95% intervals on every score.
**Guard:** a model that is not loaded behind :8310 is refused (it would make the selector unload the agents' brain);
`--allow-switch` only in a quiet window. Generated code runs in a separate `python -I` in a temp dir with a 15 s limit.

## Merge Lab (lab\merge_lab.py; mergekit 0.1.5 in lab\.venv-merge, CPU only)
    python lab\merge_lab.py hf-search "qwen2.5 0.5b instruct"
    python lab\merge_lab.py hf-download Qwen/Qwen2.5-0.5B-Instruct
    python lab\merge_lab.py recipes
    & $py lab\merge_lab.py merge slerp_instruct_hammer_qwen05 --name my-mix
    python lab\merge_lab.py gguf my-mix                       # llama.cpp b11960 convert_hf_to_gguf, q8_0
    python lab\merge_lab.py serve my-mix --port 8394 --engine llama     # or --engine faie --gguf (FAIE CPU worker)
Recipes: slerp, ties, dare_ties, passthrough (Frankenmerge layer stacking). lab\mk_run.py fixes transformers 5's
`layer_types` length check for stacked models. Every merge writes MERGE.json (recipe text + sha256, sources, time).
Lab CPU servers use ports 8390-8399, below-normal priority, CUDA_VISIBLE_DEVICES=-1 (no GPU memory).
