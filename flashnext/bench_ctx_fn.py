"""FAIE2-FN decode speed vs context depth: prefill DESIGN.md text (repeated) to each depth in 8-token forwards,
then greedy decode N tokens at that depth. Whole sweep repeated (measured twice law). Same engine, same files.
usage: bench_ctx_fn.py [runs] [n_decode] [depths comma list]"""
import sys
import time

import numpy as np

sys.path.insert(0, r"E:\ABU\FAIE2\flashnext")
sys.path.insert(0, r"E:\ABU\FAIE2\serve")
from fn import FN, SH1  # noqa: E402
from faie2_tok import QwenTokenizer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
n_dec = int(sys.argv[2]) if len(sys.argv) > 2 else 64
depths = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "512,4096,8192,16000").split(",")]
tok = QwenTokenizer(SH1)
import glob  # noqa: E402
ids = []
files = sorted(glob.glob(r"E:\ABU\FAIE2\**\*.md", recursive=True))
files = [f for f in files if "reference" not in f and "node_modules" not in f]
for f in files:  # varied real text, not one repeated file
    ids += tok.encode(open(f, encoding="utf-8", errors="ignore").read())
    if len(ids) >= max(depths) + 64:
        break
text = open(r"E:\ABU\FAIE2\DESIGN.md", encoding="utf-8").read()
while len(ids) < max(depths) + 64:  # top up if the docs are shorter than the deepest point
    ids += tok.encode(text)
print(f"corpus {len(ids)} tokens from {len(files)} md files", flush=True)
fn = FN()
fn.load(max_ctx=max(depths) + n_dec + 64)
print(f"split {fn.d.fn_split()}, GPU0 {fn.d.fn_dev_gb(0):.1f} GB, GPU1 {fn.d.fn_dev_gb(1):.1f} GB, max_ctx {fn.d.fn_max_ctx()}", flush=True)
res = {d: [] for d in depths}
for r in range(runs + 1):  # run 0 warms the graphs
    fn.reset()
    pos = 0
    for d in depths:
        while pos < d:
            am = fn.forward(ids[pos:min(pos + 8, d)])
            pos = min(pos + 8, d)
        nxt = int(am[-1])
        t0 = time.perf_counter()
        for _ in range(n_dec):
            nxt = int(fn.forward([nxt])[0])
        dt = time.perf_counter() - t0
        pos += n_dec
        v = n_dec / dt
        print(f"run {r}{' (warm-up)' if not r else ''} depth {d}: decode {n_dec} tok = {v:.1f} tok/s ({fn.d.fn_last_ms():.2f} ms last forward)", flush=True)
        if r:
            res[d].append(v)
for d in depths:
    print(f"DEPTH {d}: " + " / ".join(f"{x:.1f}" for x in res[d]) + f" tok/s (median {np.median(res[d]):.1f})")
