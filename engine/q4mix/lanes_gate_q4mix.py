"""Lanes gate and speed: L sequences through one forward must write exactly what each writes alone.

  python lanes_gate.py ref  <out.json>            one stream (lane 0, the old calls): outputs + tok/s per prompt
  python lanes_gate.py lanes <ref.json> [L] [ctx]  L lanes: every lane's tokens == the reference, aggregate tok/s

Prompts: tests/load_prompts.json (8) then oracle/bench_prompts_q6k.json (4); lanes take the first L.
Greedy, NMAX tokens or EOS. Aggregate tok/s = all tokens of all lanes / wall time of the decode loop (prefill
excluded); 'full' = the part of the run where every lane was still writing. FAIE2_DLL picks the build.
"""

import json
import os
import statistics as st
import subprocess
import sys
import time

sys.path.insert(0, r"E:\ABU\FAIE2\tests")
from faie2 import Faie2  # noqa: E402

MODEL = os.environ.get("LANES_MODEL", r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf")
DRAFT = r"E:\ABU\MODELS\llm\qwen3.8-27b-dflash\dflash-Qwen3.8-27B-Q8_0.gguf"
BENCH = json.load(open(r"E:\ABU\FAIE2\oracle\bench_prompts_q6k.json", encoding="utf-8"))
LOAD = json.load(open(r"E:\ABU\FAIE2\tests\load_prompts.json", encoding="utf-8"))
EOS = set(BENCH["eos"])
NMAX = int(os.environ.get("LANES_NMAX", "512"))
COMPACT = os.environ.get("LANES_COMPACT", "1") != "0"   # shrink the forward as lanes finish
PROMPTS = [(k, v["prompt_tokens"]) for k, v in LOAD["cases"].items()] + \
          [("b_" + k, v["prompt_tokens"]) for k, v in BENCH["cases"].items()]
PROMPTS = PROMPTS + [("dup_" + n, t) for n, t in PROMPTS[:4]]   # 16 lanes need 16 references
if os.environ.get("LANES_PROMPTS"):   # a JSON list of [name, token ids] instead (e.g. 8 code prompts)
    PROMPTS = [(n, t) for n, t in json.load(open(os.environ["LANES_PROMPTS"], encoding="utf-8"))]


def smi():
    return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().replace("\n", " | ")


def cut(out):
    stop = next((i for i, t in enumerate(out) if t in EOS), None)
    return out[:NMAX] if stop is None else out[:min(stop + 1, NMAX)]


def run_single(eng, prompt):
    eng.reset()
    pre = prompt[:-1]
    for i in range(0, len(pre), 64):
        eng.forward(pre[i:i + 64], want_logits=False)
    eng.spec_begin(prompt[-1])
    out, steps = [], 0
    t0 = time.perf_counter()
    while len(out) < NMAX and not any(t in EOS for t in out):
        emit, _ = eng.spec_step()
        out += emit
        steps += 1
    dt = time.perf_counter() - t0
    out = cut(out)
    return out, dt, steps


def mode_ref(path):
    eng = Faie2()
    eng.load(MODEL, max_ctx=4096)
    eng.load_drafter(DRAFT)
    eng.use_graphs(True)
    run_single(eng, PROMPTS[0][1])   # warm-up: graph capture
    res = {"dll": eng.lib._name, "model": MODEL, "draft": DRAFT, "gpu": smi(), "nmax": NMAX, "cases": {}, "runs": []}
    for rep in range(2):
        run = {}
        for name, P in PROMPTS:
            out, dt, steps = run_single(eng, P)
            run[name] = {"out": out, "tok_s": round(len(out) / dt, 1), "steps": steps, "tokens": len(out), "s": dt}
            print(f"ref run {rep + 1} {name:<14} {len(out):3d} tok  {len(out) / dt:6.1f} tok/s  {len(out) / steps:.2f} tok/step", flush=True)
        tot_tok = sum(c["tokens"] for c in run.values()); tot_s = sum(c["s"] for c in run.values())
        summ = {"mean_tok_s": round(st.mean(c["tok_s"] for c in run.values()), 1), "pooled_tok_s": round(tot_tok / tot_s, 1),
                "tokens": tot_tok, "mean_tok_per_step": round(tot_tok / sum(c["steps"] for c in run.values()), 2)}
        res["runs"].append({"summary": summ, "cases": {k: {kk: vv for kk, vv in v.items() if kk != "out"} for k, v in run.items()}})
        print(f"run {rep + 1}: mean single-stream {summ['mean_tok_s']} tok/s, pooled {summ['pooled_tok_s']}", flush=True)
        if rep == 0:
            res["cases"] = {k: {"out": v["out"], "tok_s": v["tok_s"], "steps": v["steps"]} for k, v in run.items()}
        else:
            res["run2_identical_to_run1"] = all(run[k]["out"] == res["cases"][k]["out"] for k in run)
    res["mean_tok_s"] = res["runs"][0]["summary"]["mean_tok_s"]
    print("run1 == run2 tokens:", res["run2_identical_to_run1"])
    json.dump(res, open(path, "w"))


def run_lanes(eng, prompts):
    L = len(prompts)
    eng.lanes_set_active(L)
    eng.reset()
    for l in range(1, L):
        eng.lane_reset(l)
    pres = [p[:-1] for p in prompts]
    t0 = time.perf_counter()
    for i in range(0, max(len(p) for p in pres), 8):
        eng.lanes_forward([p[i:i + 8] for p in pres])
    t_pre = time.perf_counter() - t0
    eng.lanes_spec_begin([p[-1] for p in prompts])
    outs = [[] for _ in range(L)]
    slot = list(range(L))    # slot -> prompt index; finished lanes are compacted away (COMPACT) or held
    active = L
    done = [False] * L       # per slot
    steps, gpu, full_tok, full_t = 0, [], 0, 0.0
    marks = []               # (seconds since decode start, tokens that step) for the fastest-second figure
    t0 = time.perf_counter()
    while active and not all(done[:active]):
        all_live = active == L and not any(done)
        ts = time.perf_counter()
        emits = eng.lanes_spec_step(hold=done)
        te = time.perf_counter()
        steps += 1
        gpu.append(eng.gpu_ms())
        got = 0
        for s in range(active):
            if done[s]:
                continue
            o = outs[slot[s]]
            before = len(o)
            o[:] = cut(o + emits[s])
            got += len(o) - before
            done[s] = len(o) >= NMAX or (bool(o) and o[-1] in EOS)
        marks.append((te - t0, got))
        if all_live:
            full_tok += got
            full_t += te - ts
        while COMPACT and active and any(done[:active]):
            s = next(i for i in range(active) if done[i])
            last = active - 1
            if s != last:
                eng.lane_copy(last, s)
                slot[s], done[s] = slot[last], done[last]
            active -= 1
            if active:
                eng.lanes_set_active(active)
    dt = time.perf_counter() - t0
    eng.lanes_set_active(L)
    peak, j, win = 0, 0, 0   # most tokens whose steps ended inside any 1.0 s window
    for i, (t, g) in enumerate(marks):
        win += g
        while t - marks[j][0] >= 1.0:
            win -= marks[j][1]
            j += 1
        peak = max(peak, win)
    return outs, dt, steps, st.median(gpu), t_pre, full_tok, full_t, peak


def mode_lanes(ref_path, L, ctx):
    ref = json.load(open(ref_path))
    eng = Faie2()
    eng.set_lanes(L)
    eng.load(MODEL, max_ctx=ctx)
    eng.load_drafter(DRAFT)
    eng.use_graphs(True)
    if os.environ.get("LANES_PDL") is not None:   # A/B: programmatic dependent launch mode 0..3
        eng._check(eng.lib.faie2_set_pdl(int(os.environ["LANES_PDL"])))
    print("loaded:", smi(), flush=True)
    names = [n for n, _ in PROMPTS[:L]]
    prompts = [p for _, p in PROMPTS[:L]]
    run_lanes(eng, prompts)   # warm-up: graph capture
    res = {"dll": eng.lib._name, "model": MODEL, "lanes": L, "ctx": ctx, "gpu": smi(), "nmax": NMAX, "runs": []}
    ok = True
    for rep in range(2):
        outs, dt, steps, gms, t_pre, full_tok, full_t, peak = run_lanes(eng, prompts)
        same = []
        for l, name in enumerate(names):
            r = ref["cases"][name]["out"]
            first = next((i for i, (a, b) in enumerate(zip(outs[l], r)) if a != b), None)
            if first is None and len(outs[l]) != len(r):
                first = min(len(outs[l]), len(r))
            same.append(first)
        ident = all(s is None for s in same)
        ok &= ident
        tot = sum(len(o) for o in outs)
        ptok = sum(len(p) - 1 for p in prompts)
        run = {"tokens": tot, "decode_s": round(dt, 3), "agg_tok_s": round(tot / dt, 1), "steps": steps,
               "gpu_ms_step": round(gms, 2), "wall_ms_step": round(1000 * dt / steps, 2),
               "full_tok_s": round(full_tok / full_t, 1) if full_t else None, "full_tokens": full_tok, "peak_1s_tokens": peak,
               "prefill_tok_s": round(ptok / t_pre, 1), "e2e_tok_s": round(tot / (dt + t_pre), 1),
               "identical_to_single": ident, "first_diff": dict(zip(names, same)),
               "per_lane_tokens": dict(zip(names, [len(o) for o in outs]))}
        res["runs"].append(run)
        print(f"run {rep + 1}: {L} lanes  {tot} tok in {dt:.2f} s = {run['agg_tok_s']} tok/s aggregate "
              f"(all lanes live: {run['full_tok_s']} tok/s over {full_tok} tok; fastest second {peak} tok)  {run['gpu_ms_step']} ms/step gpu, "
              f"{run['wall_ms_step']} wall  prefill {run['prefill_tok_s']} tok/s  e2e {run['e2e_tok_s']}  "
              f"identical={ident}", flush=True)
        if not ident:
            print("   first differing token per lane:", run["first_diff"], flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = rf"E:\ABU\FAIE2\bench\runs\lanes_gate_q4mix_L{L}_{stamp}.json"
    json.dump(res, open(path, "w"), indent=1)
    print("saved", path, "| GATE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        mode_ref(sys.argv[2])
    else:
        sys.exit(mode_lanes(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8,
                            int(sys.argv[4]) if len(sys.argv) > 4 else 4096))
