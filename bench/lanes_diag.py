"""Diagnose lane drafting: the same prompt in every lane must emit the same tokens per step as one stream does."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from faie2 import Faie2  # noqa: E402
from lanes_gate import MODEL, DRAFT, BENCH  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 2
mode = sys.argv[2] if len(sys.argv) > 2 else "lanes_prefill"
P = BENCH["cases"]["code"]["prompt_tokens"]
eng = Faie2()
eng.set_lanes(L)
eng.load(MODEL, max_ctx=2048)
eng.load_drafter(DRAFT)
eng.use_graphs(False)

# one stream
eng.reset()
pre = P[:-1]
for i in range(0, len(pre), 8):
    eng.forward(pre[i:i + 8], want_logits=False)
eng.spec_begin(P[-1])
single = [len(eng.spec_step()[0]) for _ in range(12)]
print("single     tok/step:", single)

eng.reset()
for l in range(1, L):
    eng.lane_reset(l)
if mode == "copy":      # prefill lane 0 the old way, fork it
    for i in range(0, len(pre), 8):
        eng.forward(pre[i:i + 8], want_logits=False)
    for l in range(1, L):
        eng.lane_copy(0, l)
else:
    for i in range(0, len(pre), 8):
        eng.lanes_forward([pre[i:i + 8]] * L)
print("n_past per lane:", [eng.lane_npast(l) for l in range(L)])
eng.lanes_spec_begin([P[-1]] * L)
per = [[] for _ in range(L)]
for _ in range(12):
    em = eng.lanes_spec_step()
    for l in range(L):
        per[l].append(len(em[l]))
for l in range(L):
    print(f"lane {l}     tok/step:", per[l])
