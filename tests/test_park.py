"""Gate: a parked session returns bit-identical to one that was never interrupted.

  set FAIE2_DLL=<candidate dll>; python test_park.py
Needs an empty GPU (run in a window). Compares raw logit bytes and greedy speculative tokens against a clean re-read.
"""
import ctypes
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "serve"))
from faie2 import Faie2  # noqa: E402
from faie2_tok import QwenTokenizer  # noqa: E402

MODEL = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"
DRAFT = r"E:\ABU\MODELS\llm\qwen3.8-27b-dflash\dflash-Qwen3.8-27B-Q8_0.gguf"
CTX = 32768


def prefill(eng, toks):
    for i in range(0, len(toks), 64):
        eng.forward(toks[i:i + 64], want_logits=False)


def spec(eng, anchor, n):
    eng.spec_begin(anchor)
    out = []
    while len(out) < n:
        emit, _ = eng.spec_step()
        out += emit
    return out[:n]


def main():
    root = HERE.parent
    text = (root / "DESIGN.md").read_text(encoding="utf-8", errors="replace")
    other = (root / "HANDOFF.md").read_text(encoding="utf-8", errors="replace") * 2
    tok = QwenTokenizer(MODEL)
    ids = tok.encode(text)
    alt = tok.encode(other)
    P = ids[:6000]
    E = ids[6000:9500]          # grows the parked session past its first allocation
    Q = P[:1000] + alt[:5000]   # shares a prefix, as two agents with one system preamble do
    X = ids[9500:9508]
    big = (ids * 2)[:15000]

    eng = Faie2()
    L = eng.lib
    for name, n in (("faie2_snapshot_alloc", 1), ("faie2_snapshot_save", 1), ("faie2_park_alloc", 1), ("faie2_park_free", 1),
                    ("faie2_park_save", 3), ("faie2_park_load", 2)):
        getattr(L, name).argtypes = [ctypes.c_int] * n
    eng.load(MODEL, max_ctx=CTX)
    eng.load_drafter(DRAFT)
    eng.use_graphs(True)
    eng._check(L.faie2_snapshot_alloc(4))
    eng._check(L.faie2_park_alloc(3))
    res = {}

    def clean(prefix):
        eng.reset()
        prefill(eng, prefix)

    # 1. reference: never interrupted
    clean(P)
    ref1 = eng.forward(X).tobytes()
    clean(P)
    tok1 = spec(eng, X[0], 96)
    clean(P + E)
    ref2 = eng.forward(X).tobytes()
    clean(P + E)
    tok2 = spec(eng, X[0], 96)

    # 2. park P, overwrite past the shared prefix, restore only what differs
    clean(P)
    eng._check(L.faie2_snapshot_save(0))
    eng._check(L.faie2_park_save(0, 0, 0))
    clean(Q)
    eng._check(L.faie2_park_load(0, 1000))
    res["restore_logits_identical"] = eng.forward(X).tobytes() == ref1
    clean(Q)
    eng._check(L.faie2_park_load(0, 1000))
    res["restore_spec_tokens_identical"] = spec(eng, X[0], 96) == tok1

    # 3. the same session grows; only its tail is copied, and the slot reallocates past its first capacity
    clean(P + E)
    eng._check(L.faie2_snapshot_save(1))
    eng._check(L.faie2_park_save(0, 1, len(P)))
    clean(Q)
    eng._check(L.faie2_park_load(0, 1000))
    res["grown_logits_identical"] = eng.forward(X).tobytes() == ref2
    clean(Q)
    eng._check(L.faie2_park_load(0, 1000))
    res["grown_spec_tokens_identical"] = spec(eng, X[0], 96) == tok2

    # 4. a full restore from position 0 after a reset wiped nothing it needs
    clean(alt[:7000])
    eng._check(L.faie2_park_load(0, 0))
    res["full_restore_logits_identical"] = eng.forward(X).tobytes() == ref2

    # 5. cost at agent size, measured twice
    t = []
    for _ in range(2):
        clean(big)
        eng._check(L.faie2_snapshot_save(2))
        t0 = time.perf_counter()
        eng._check(L.faie2_park_save(1, 2, 0))
        t1 = time.perf_counter()
        eng._check(L.faie2_park_load(1, 0))
        t2 = time.perf_counter()
        eng._check(L.faie2_park_free(1))
        t.append({"save_ms": round((t1 - t0) * 1e3, 1), "load_ms": round((t2 - t1) * 1e3, 1)})
    res["cost_15000_tokens"] = t
    res["bytes_15000_tokens"] = 15000 * 71680
    t0 = time.perf_counter()
    clean(big)
    res["reread_15000_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    res["passed"] = all(v for k, v in res.items() if k.endswith("identical"))
    print(json.dumps(res, indent=1), flush=True)
    (HERE.parent / "bench" / "runs" / f"park_gate_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(res, indent=1))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
