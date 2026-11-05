"""Gate: a parked Flash-Next session returns bit-identical to one never interrupted. Needs both cards free."""
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "serve"))
import fn as fnmod  # noqa: E402
from fn_tok import QwenTokenizer  # noqa: E402

f = fnmod.FN(fnmod.DLL)
f.load(max_ctx=32768, split=0, sh1=fnmod.SH1)
f.snapshot_alloc(3)
f.park_alloc(3)
tok = QwenTokenizer(fnmod.SH1)
root = HERE.parent
ids = tok.encode((root / "DESIGN.md").read_text(encoding="utf-8", errors="replace"))
alt = tok.encode((root / "HANDOFF.md").read_text(encoding="utf-8", errors="replace") * 2)
P = ids[:6001]              # stops inside a 4-token indexer block on purpose
E = ids[6001:9503]          # grows past the first allocation, ends mid-block
Q = P[:1000] + alt[:5000]
X = ids[9503:9511]
big = (ids * 2)[:15000]
res = {}


def clean(t):
    f.reset()
    f.prefill(t)


def logits(x):
    return f.forward(x, logits=True)[1].tobytes()


def greedy(a, n=96):
    return list(f.decode(a, n, ())[0])


clean(P); r1 = logits(X)
clean(P); g1 = greedy(X[0])
clean(P + E); r2 = logits(X)
clean(P + E); g2 = greedy(X[0])

clean(P); f.snapshot_save(0); f.park_save(0, 0, 0)
clean(Q); f.park_load(0, 1000); res["restore_logits_identical"] = logits(X) == r1
clean(Q); f.park_load(0, 1000); res["restore_tokens_identical"] = greedy(X[0]) == g1
clean(P + E); f.snapshot_save(1); f.park_save(0, 1, len(P))
clean(Q); f.park_load(0, 1000); res["grown_logits_identical"] = logits(X) == r2
clean(Q); f.park_load(0, 1000); res["grown_tokens_identical"] = greedy(X[0]) == g2
clean(alt[:7000]); f.park_load(0, 0); res["full_restore_logits_identical"] = logits(X) == r2
t = []
for _ in range(2):
    clean(big)
    f.snapshot_save(2)
    t0 = time.perf_counter()
    f.park_save(1, 2, 0)
    t1 = time.perf_counter()
    f.park_load(1, 0)
    t2 = time.perf_counter()
    f.park_free(1)
    t.append({"save_ms": round((t1 - t0) * 1e3, 1), "load_ms": round((t2 - t1) * 1e3, 1)})
res["cost_15000"] = t
res["bytes_per_position"] = f.park_pos_bytes()
t0 = time.perf_counter()
clean(big)
res["reread_15000_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
res["passed"] = all(v for k, v in res.items() if k.endswith("identical"))
print(json.dumps(res, indent=1), flush=True)
(root / "bench" / "runs" / f"fn_park_gate_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(res, indent=1))
sys.exit(0 if res["passed"] else 1)
