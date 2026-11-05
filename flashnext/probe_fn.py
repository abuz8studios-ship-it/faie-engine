"""FAIE2-FN cost probes for the decode roadmap, each measured `runs` times:
  pingpong   GPU0 -> GPU1 -> GPU0 round trip of a sequence number through pinned host memory (the hand-off floor)
  forward    wall time of one forward of nt = 1..8 tokens (graphs, argmax only), median of 30
  snapshot   recurrent-state save and load (speculative decoding rolls back with these)
usage: probe_fn.py [runs] [out.json]"""

import json
import sys
import time

import numpy as np

sys.path.insert(0, r"E:\ABU\FAIE2\flashnext")
from fn import FN  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
out = sys.argv[2] if len(sys.argv) > 2 else None
fn = FN()
fn.load(max_ctx=8192)
fn.snapshot_alloc(1)
rng = np.random.default_rng(0)
res = {"pingpong_rtt_us": [], "forward_ms": [], "snapshot_save_ms": [], "snapshot_load_ms": []}
for r in range(runs):
    res["pingpong_rtt_us"].append(round(fn.pingpong(20000), 3))
    fn.reset()
    fn.prefill(rng.integers(1000, 100000, 512).tolist())
    row = {}
    for nt in range(1, 9):
        ms = []
        for _ in range(31):
            t0 = time.perf_counter()
            fn.forward(rng.integers(1000, 100000, nt).tolist())
            ms.append((time.perf_counter() - t0) * 1e3)
        row[nt] = round(float(np.median(ms[1:])), 3)
    res["forward_ms"].append(row)
    sv, ld = [], []
    for _ in range(20):
        t0 = time.perf_counter(); fn.snapshot_save(0); sv.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); fn.snapshot_load(0); ld.append((time.perf_counter() - t0) * 1e3)
    res["snapshot_save_ms"].append(round(float(np.median(sv)), 3))
    res["snapshot_load_ms"].append(round(float(np.median(ld)), 3))
    print(f"run {r + 1}: ping-pong round trip {res['pingpong_rtt_us'][-1]:.2f} us; forward ms by tokens {row}; "
          f"snapshot save {res['snapshot_save_ms'][-1]:.3f} ms, load {res['snapshot_load_ms'][-1]:.3f} ms", flush=True)
if out:
    json.dump(res, open(out, "w"), indent=1)
