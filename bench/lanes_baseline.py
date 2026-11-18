"""Baseline for the lanes work: what one stream costs today and what a 64-row forward costs.

Measured on the 27B (faie2.dll, Q6_K + DFlash2 Q8 drafter), one card, greedy:
  spec   - faie2_spec_step loop per bench category: decode tok/s, tokens/step, GPU ms/step
  v8     - verify of an 8-token block, no drafter (GPU ms)
  f64    - prefill forward of 64 rows, no logits (GPU ms): the cost floor of 8 lanes x 8-token verify blocks
  f8     - prefill forward of 8 rows, no logits
Writes bench/runs/lanes_baseline_<stamp>.json. Usage: python lanes_baseline.py [ctx]
"""

import json
import os
import statistics as st
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from faie2 import Faie2  # noqa: E402

MODEL = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"
DRAFT = r"E:\ABU\MODELS\llm\qwen3.8-27b-dflash\dflash-Qwen3.8-27B-Q8_0.gguf"
PROMPTS = json.load(open(r"E:\ABU\FAIE2\oracle\bench_prompts_q6k.json", encoding="utf-8"))
LOAD = json.load(open(r"E:\ABU\FAIE2\tests\load_prompts.json", encoding="utf-8"))
EOS = set(PROMPTS["eos"])
NMAX = 512


def smi():
    return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().replace("\n", " | ")


def prefill(eng, prompt):
    eng.reset()
    pre = prompt[:-1]
    for i in range(0, len(pre), 64):
        eng.forward(pre[i:i + 64], want_logits=False)
    return prompt[-1]


def run_spec(eng, prompt):
    t = prefill(eng, prompt)
    eng.spec_begin(t)
    out, steps, gpu = [], 0, []
    t0 = time.perf_counter()
    while len(out) < NMAX:
        emit, _ = eng.spec_step()
        steps += 1
        gpu.append(eng.gpu_ms())
        stop = next((i for i, tok in enumerate(emit) if tok in EOS), None)
        out += emit if stop is None else emit[:stop + 1]
        if stop is not None:
            break
    return out[:NMAX], time.perf_counter() - t0, steps, st.median(gpu)


def main():
    ctx = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    res = {"ctx": ctx, "gpu_before": smi(), "dll": os.path.abspath(os.environ.get("FAIE2_DLL") or r"E:\ABU\FAIE2\engine\faie2.dll")}
    eng = Faie2()
    eng.load(MODEL, max_ctx=ctx)
    eng.load_drafter(DRAFT)
    eng.use_graphs(True)
    res["gpu_loaded"] = smi()
    print("loaded:", res["gpu_loaded"], flush=True)

    run_spec(eng, PROMPTS["cases"]["code"]["prompt_tokens"])   # warm-up: graph capture
    res["spec"] = {}
    for name, case in PROMPTS["cases"].items():
        out, dt, steps, gms = run_spec(eng, case["prompt_tokens"])
        r = {"tokens": len(out), "tok_s": round(len(out) / dt, 1), "steps": steps,
             "tok_per_step": round(len(out) / steps, 2), "gpu_ms_step": round(gms, 2),
             "wall_ms_step": round(1000 * dt / steps, 2)}
        res["spec"][name] = r
        print(f"spec {name:<12} {r['tokens']:3d} tok {r['tok_s']:6.1f} tok/s  {r['tok_per_step']:.2f} tok/step  "
              f"gpu {r['gpu_ms_step']:.2f} ms/step  wall {r['wall_ms_step']:.2f} ms/step", flush=True)

    long = []
    for case in LOAD["cases"].values():
        long += case["prompt_tokens"]
    for label, nt in (("f8", 8), ("f64", 64)):
        eng.reset()
        gpu, host = [], []
        for k, i in enumerate(range(0, nt * 24, nt)):
            eng.forward(long[i:i + nt], want_logits=False)
            if k >= 6:
                gpu.append(eng.gpu_ms())
                host.append(eng.host_ms())
        res[label] = {"gpu_ms": round(st.median(gpu), 3), "host_ms": round(st.median(host), 3),
                      "rows_per_s": round(nt * 1000 / st.median(host), 1)}
        print(f"{label}: gpu {res[label]['gpu_ms']:.3f} ms  host {res[label]['host_ms']:.3f} ms  "
              f"{res[label]['rows_per_s']:.0f} rows/s", flush=True)

    t = prefill(eng, PROMPTS["cases"]["code"]["prompt_tokens"])
    gpu = []
    for step in range(50):
        emit, _, _ = eng.verify([t] + [0] * 7)
        if step >= 10:
            gpu.append(eng.gpu_ms())
        t = emit[-1]
    res["v8"] = {"gpu_ms": round(st.median(gpu), 3)}
    print(f"v8 (verify 8, no drafter): gpu {res['v8']['gpu_ms']:.3f} ms", flush=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = rf"E:\ABU\FAIE2\bench\runs\lanes_baseline_{stamp}.json"
    json.dump(res, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
