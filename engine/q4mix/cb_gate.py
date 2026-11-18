"""Continuous batching gate + bench (2026-11-18, Grok Bot; FAIE's own code. Idea credit, inspiration only: continuous
batching as in vLLM/NInfer-style servers; implemented here on FAIE's lanes API).

  python cb_gate.py <single_ref.json> L NREQ [mode=both|cb|static]

Workload: NREQ requests cycling the 16 harness prompts, L lanes, greedy, NMAX tokens. Every request's tokens must equal
the single-stream reference (token identity). Both modes count prefill time:
  static: waves of L requests (faie2_lanes_forward prefill, then spec steps, finished lanes compacted) - today's path
  cb:     a finished lane takes the next request at once; its prompt goes in 8 tokens per step inside the same mixed
          step (faie2_lanes_spec_step_mix), so the other lanes keep decoding.
"""
import ctypes, json, os, sys, time, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lanes_gate_q4mix import PROMPTS, MODEL, DRAFT, NMAX, EOS, cut, run_lanes, smi, Faie2  # noqa: E402

ref = json.load(open(sys.argv[1]))["cases"]
L, NREQ = int(sys.argv[2]), int(sys.argv[3])
MODE = sys.argv[4] if len(sys.argv) > 4 else "both"
REQS = [PROMPTS[i % len(PROMPTS)] for i in range(NREQ)]

def first_diff(o, r):
    d = next((i for i, (a, b) in enumerate(zip(o, r)) if a != b), None)
    return d if d is not None or len(o) == len(r) else min(len(o), len(r))

def run_static(eng):
    outs, t0, steps = [], time.perf_counter(), 0
    for w in range(0, NREQ, L):
        o, dt, s, *_ = run_lanes(eng, [p for _, p in REQS[w:w + L]])
        outs += o; steps += s
    eng.lanes_set_active(L)
    return outs, time.perf_counter() - t0, steps

def run_cb(eng):
    lib = eng.lib
    fn = lib.faie2_lanes_spec_step_mix
    IA = ctypes.c_int * L
    emit, nem = (ctypes.c_int * (L * 8))(), IA()
    eng.lanes_set_active(L); eng.reset()
    for l in range(1, L): eng.lane_reset(l)
    queue = list(range(NREQ))
    slots = []   # per active lane: dict(req, pre, pos, out) or None (idle)
    def assign(lane, fresh):
        if not queue: return None
        r = queue.pop(0); p = REQS[r][1]
        if not fresh: eng.lane_reset(lane)
        return {"req": r, "pre": p[:-1], "anchor": p[-1], "pos": 0, "out": []}
    for l in range(L): slots.append(assign(l, True))
    outs = [None] * NREQ
    active, steps, busy_tok, busy_t, gpu = L, 0, 0, 0.0, []
    t0 = time.perf_counter()
    while active:
        fn_ = IA(); ft = (ctypes.c_int * (L * 8))(); fa = IA(); hold = IA()
        for l in range(active):
            s = slots[l]
            if s is None: hold[l] = 1; continue
            if s["pos"] < len(s["pre"]):
                ch = s["pre"][s["pos"]:s["pos"] + 8]
                fn_[l] = len(ch); fa[l] = s["anchor"]
                for t, v in enumerate(ch): ft[l * 8 + t] = v
        full = bool(queue) and all(s is not None for s in slots[:active])
        ts = time.perf_counter()
        eng._check(fn(emit, nem, hold, fn_, ft, fa))
        te = time.perf_counter(); steps += 1; gpu.append(eng.gpu_ms())
        got = 0
        for l in range(active):
            s = slots[l]
            if s is None: continue
            if fn_[l]: s["pos"] += fn_[l]; continue
            before = len(s["out"]); s["out"] = cut(s["out"] + list(emit[l * 8:l * 8 + nem[l]])); got += len(s["out"]) - before
            o = s["out"]
            if len(o) >= NMAX or (o and o[-1] in EOS):
                outs[s["req"]] = o
                slots[l] = assign(l, False)
        if full: busy_tok += got; busy_t += te - ts
        # tail: compact idle lanes away (as the static harness does) once the queue is empty
        while not queue and active and any(s is None for s in slots[:active]):
            i = next(k for k in range(active) if slots[k] is None); last = active - 1
            if i != last: eng.lane_copy(last, i); slots[i] = slots[last]
            slots.pop()
            active -= 1
            if active: eng.lanes_set_active(active)
    dt = time.perf_counter() - t0
    eng.lanes_set_active(L)
    return outs, dt, steps, (busy_tok / busy_t if busy_t else None), st.median(gpu)

eng = Faie2(); eng.set_lanes(L); eng.load(MODEL, max_ctx=4096); eng.load_drafter(DRAFT); eng.use_graphs(True)
print("loaded:", smi(), "dll", eng.lib._name, flush=True)
res = {"dll": eng.lib._name, "lanes": L, "nreq": NREQ, "nmax": NMAX, "runs": []}
ok = True
for mode in (["static", "cb"] if MODE == "both" else [MODE]):
    for rep in range(3):   # rep 0 = warm-up (graph capture), reported but not used
        if mode == "static":
            outs, dt, steps = run_static(eng); busy, gms = None, None
        else:
            outs, dt, steps, busy, gms = run_cb(eng)
        diffs = {i: first_diff(o, ref[REQS[i][0]]["out"]) for i, o in enumerate(outs)}
        ident = all(v is None for v in diffs.values())
        tot = sum(len(o) for o in outs)
        run = {"mode": mode, "rep": rep, "tokens": tot, "wall_s": round(dt, 3), "e2e_tok_s": round(tot / dt, 1), "steps": steps,
               "busy_tok_s": round(busy, 1) if busy else None, "gpu_ms_step_median": round(gms, 2) if gms else None,
               "identical": ident, "diffs": {k: v for k, v in diffs.items() if v is not None}}
        res["runs"].append(run); ok &= ident
        print(f"{mode} rep{rep}: L={L} {NREQ} req {tot} tok in {dt:.2f} s = {run['e2e_tok_s']} tok/s e2e (prefill incl.)"
              f"  busy {run['busy_tok_s']}  steps {steps}  gpu ms/step {run['gpu_ms_step_median']}  identical={ident}", flush=True)
stamp = time.strftime("%Y%m%d_%H%M%S")
path = os.path.join(os.environ.get("CB_OUT", r"E:\ABU\FAIE2\bench\runs"), f"cb_gate_L{L}_N{NREQ}_{stamp}.json")
json.dump(res, open(path, "w"), indent=1); print("saved", path, "| GATE", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)

