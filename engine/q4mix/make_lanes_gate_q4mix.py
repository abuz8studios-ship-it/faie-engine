"""Create engine/q4mix/lanes_gate_q4mix.py from bench/lanes_gate.py (unchanged logic) with:
 LANES_MODEL env picks the target GGUF; 16 prompts (the 12 originals + dup_ copies of the first 4, so 16 lanes have a
 reference); ref mode runs the single-stream pass twice and records whether both runs wrote the same tokens."""
import re, sys
src = open(r"E:\ABU\FAIE2\bench\lanes_gate.py", encoding="utf-8").read()
src = src.replace('MODEL = r"E:\\ABU\\MODELS\\llm\\qwen3.8-27b-abliterated\\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"',
                  'MODEL = os.environ.get("LANES_MODEL", r"E:\\ABU\\MODELS\\llm\\qwen3.8-27b-abliterated\\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf")')
assert "LANES_MODEL" in src
src = src.replace('sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))',
                  'sys.path.insert(0, r"E:\\ABU\\FAIE2\\tests")')
anchor = 'if os.environ.get("LANES_PROMPTS"):'
src = src.replace(anchor, 'PROMPTS = PROMPTS + [("dup_" + n, t) for n, t in PROMPTS[:4]]   # 16 lanes need 16 references\n' + anchor, 1)
old_ref = src[src.index("def mode_ref(path):"):src.index("def run_lanes(")]
new_ref = '''def mode_ref(path):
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


'''
src = src.replace(old_ref, new_ref)
src = src.replace('res = {"dll": eng.lib._name, "lanes": L,', 'res = {"dll": eng.lib._name, "model": MODEL, "lanes": L,')
src = src.replace('path = rf"E:\\ABU\\FAIE2\\bench\\runs\\lanes_gate_L{L}_{stamp}.json"',
                  'path = rf"E:\\ABU\\FAIE2\\bench\\runs\\lanes_gate_q4mix_L{L}_{stamp}.json"')
assert "lanes_gate_q4mix_L" in src
open(r"E:\ABU\FAIE2\engine\q4mix\lanes_gate_q4mix.py", "w", encoding="utf-8").write(src)
print("written")
