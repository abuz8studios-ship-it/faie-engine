"""Where a lanes step goes: GPU ms of the draft, the forward (with and without logits), the LM head, the inject."""

import ctypes
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from faie2 import Faie2  # noqa: E402
from lanes_gate import MODEL, DRAFT  # noqa: E402

PROMPTS = json.load(open(r"E:\ABU\FAIE2\bench\lanes_code_prompts.json"))
for L in [int(a) for a in sys.argv[1:]] or [8]:
    eng = Faie2()
    eng.set_lanes(L)
    eng.load(MODEL, max_ctx=4096)
    eng.load_drafter(DRAFT)
    if os.environ.get("LANES_GEMM_R") is not None:
        eng._check(eng.lib.faie2_set_gemm_r(int(os.environ["LANES_GEMM_R"])))
    pres = [p[:-1] for _, p in PROMPTS[:L]]
    for i in range(0, max(len(p) for p in pres), 8):
        eng.lanes_forward([p[i:i + 8] for p in pres])
    eng.lanes_spec_begin([p[-1] for _, p in PROMPTS[:L]])
    for _ in range(3):
        eng.lanes_spec_step()
    row = {}
    for what, name in enumerate(["draft", "forward+logits", "forward", "lm_head", "inject", "argmax", "recur_seq", "attn_seq", "glue", "commit"]):
        ms = ctypes.c_float()
        eng._check(eng.lib.faie2_lanes_time(what, 3, ctypes.byref(ms)))
        eng._check(eng.lib.faie2_lanes_time(what, 10, ctypes.byref(ms)))
        row[name] = round(ms.value, 2)
    print(f"L={L}:", row, flush=True)
    eng.lib.faie2_free()
    del eng
