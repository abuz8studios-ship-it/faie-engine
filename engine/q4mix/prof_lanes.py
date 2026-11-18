"""Ceilings + breakdown for the lanes step (2026-11-18 Grok Bot, FAIE's own code; method idea: ceilings first, from
sybil-solutions/inference-optimisation-skill, inspiration only).
  python prof_lanes.py out.json [L ...]
1) single-stream n_emit histogram over the 16 harness prompts (k=8 verify), and the exact tokens/step a narrower verify
   width k would give with the same drafts: E[min(a, k-1) + 1], a = accepted drafts.
2) per L: median GPU ms of a full mixed/normal spec step (graph) and faie2_lanes_time parts (no graph).
"""
import ctypes, json, os, sys, time, statistics as st, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lanes_gate_q4mix import PROMPTS, MODEL, DRAFT, NMAX, EOS, cut, smi, Faie2  # noqa: E402
out_path = sys.argv[1]; LS = [int(a) for a in sys.argv[2:]] or [1, 8, 12, 16]
eng = Faie2(); eng.set_lanes(max(LS)); eng.load(MODEL, max_ctx=4096); eng.load_drafter(DRAFT); eng.use_graphs(True)
res = {"dll": eng.lib._name, "gpu_loaded": smi(), "hist": {}, "k_model": {}, "lanes": {}}
eng.lanes_set_active(1)
hist = collections.Counter()
for name, p in PROMPTS:
    eng.reset(); pre = p[:-1]
    for i in range(0, len(pre), 64): eng.forward(pre[i:i + 64], want_logits=False)
    eng.spec_begin(p[-1]); out = []
    while len(out) < NMAX and not any(t in EOS for t in out):
        emit, _ = eng.spec_step(); out += emit; hist[len(emit)] += 1
res["hist"] = dict(sorted(hist.items())); n = sum(hist.values())
for k in range(1, 9):
    res["k_model"][k] = round(sum(c * min(e, k) for e, c in hist.items()) / n, 3)   # emit e = a + 1 -> min(a, k-1) + 1 = min(e, k)
print("n_emit hist", res["hist"], "\ntokens/step if verify width k:", res["k_model"], flush=True)
names = ["draft", "forward+logits", "forward", "lm_head", "inject", "argmax", "recur_seq", "attn_seq", "glue", "commit"]
for L in LS:
    eng.lanes_set_active(L); eng.reset()
    for l in range(1, L): eng.lane_reset(l)
    pres = [p[:-1] for _, p in PROMPTS[:L]]
    for i in range(0, max(len(x) for x in pres), 8): eng.lanes_forward([x[i:i + 8] for x in pres])
    eng.lanes_spec_begin([p[-1] for _, p in PROMPTS[:L]] + [0] * (eng.nl - L))
    g = []
    for _ in range(12):
        eng.lanes_spec_step(); g.append(eng.gpu_ms())
    row = {"step_gpu_ms_median": round(st.median(g[2:]), 2)}
    for w, nm in enumerate(names):
        if nm == "commit": continue   # changes state
        ms = ctypes.c_float(); eng._check(eng.lib.faie2_lanes_time(w, 3, ctypes.byref(ms))); eng._check(eng.lib.faie2_lanes_time(w, 10, ctypes.byref(ms)))
        row[nm] = round(ms.value, 2)
    res["lanes"][L] = row; print(f"L={L}:", row, flush=True)
json.dump(res, open(out_path, "w"), indent=1); print("saved", out_path)
