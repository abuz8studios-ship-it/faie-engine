"""Prefill speed: a long prompt (DESIGN.md text) fed in forwards of FN_PF tokens (default 8), timed after a warm-up
pass that captures the graphs. Prints median over runs. usage: prefill_fn.py [n_tokens] [runs] [dll]"""
import os, sys, time
import numpy as np
sys.path.insert(0, r"E:\ABU\FAIE2\flashnext"); sys.path.insert(0, r"E:\ABU\FAIE2\serve")
from fn import FN, SH1
from faie2_tok import QwenTokenizer
sys.stdout.reconfigure(encoding="utf-8")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
dll = sys.argv[3] if len(sys.argv) > 3 else None
blk = int(os.environ.get("FN_PF", "8"))
tok = QwenTokenizer(SH1)
text = open(r"E:\ABU\FAIE2\DESIGN.md", encoding="utf-8").read()
ids = tok.encode(tok.render([{"role": "user", "content": "Summarize:\n" + text}], add_generation_prompt=True, enable_thinking=False))
ids = ids[:n]
fn = FN(dll) if dll else FN()
fn.load(max_ctx=8192)
res = []
for r in range(runs + 1):
    fn.reset()
    t0 = time.perf_counter()
    for p in range(0, len(ids), blk):
        am = fn.forward(ids[p:p + blk])
    dt = time.perf_counter() - t0
    if r: res.append(len(ids) / dt)
    print(f"run {r}{' (warm-up)' if not r else ''}: {len(ids)} tok in {dt*1000:.0f} ms = {len(ids)/dt:.1f} tok/s, last argmax {int(am[-1])}", flush=True)
print(f"PREFILL block {blk}: median {np.median(res):.1f} tok/s over {runs} runs ({', '.join(f'{x:.1f}' for x in res)})")
