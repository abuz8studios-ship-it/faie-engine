"""Studio 27B single-reply regression window (2026-11-17, Grok Bot for Ahmad).
Holds the exclusive selector with a small 1.7B stream so DeepSeek stays unloaded and GPU1 is free,
then measures on GPU1 only, sequentially:
  bench : bench/lanes_gate.py ref (stable faie2.dll, ctx 4096, graphs, DFlash2) x2
  A     : exact selector qwen worker config (hostkv DLL, FAIE2_HOST_KV=1, ctx 262144, lanes 1) x2
  B     : old Studio owner profile config (stable DLL, ctx 2048, lanes 8, batch-wait 50) x2
  C     : stable DLL, ctx 4096, lanes 1, no host KV x2 (if time)
Each HTTP run = the 8 code prompts (bench/lanes_code_prompts.json) one at a time, /completion with token ids,
n_predict 512, greedy. Tokens compared to bench/runs/lanes_ref_code.json (prefix).
"""
import http.client, json, os, subprocess, sys, threading, time
ROOT = r"E:\ABU\FAIE2"; OUT = os.path.join(ROOT, "bench", "regress_20261117")
PY = r"C:\Program Files\Python311\python.exe"
GPU1 = "GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0"
MODEL = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"
DRAFT = r"E:\ABU\MODELS\llm\qwen3.8-27b-dflash\dflash-Qwen3.8-27B-Q8_0.gguf"
PROMPTS = json.load(open(os.path.join(ROOT, "bench", "lanes_code_prompts.json"), encoding="utf-8"))
REF = json.load(open(os.path.join(ROOT, "bench", "runs", "lanes_ref_code.json"), encoding="utf-8"))
NP = int(os.environ.get("RW_NPREDICT", "512")); BUDGET = float(os.environ.get("RW_BUDGET_S", "750"))
PHASES = os.environ.get("RW_PHASES", "bench,A,B,C").split(",")
HOLD = os.environ.get("RW_HOLD", "1") == "1"
RES = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "n_predict": NP, "phases": {}}
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def save(): json.dump(RES, open(os.path.join(OUT, os.environ.get("RW_OUT", "window_results.json")), "w"), indent=1)
def smi():
    return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().replace("\n", " | ")
def sel_health():
    c = http.client.HTTPConnection("127.0.0.1", 8350, timeout=5); c.request("GET", "/health"); h = json.loads(c.getresponse().read()); c.close(); return h
holder = {"conn": None, "chunks": 0, "stop": False, "err": None}
def hold():
    # Non-streaming raw-text counting on the 1.7B base model keeps the selector lock while we measure on GPU1.
    # Released by terminating that 1.7B worker (a process our own request started), verified by command line.
    prompt = "".join(f"{i}\n" for i in range(1, 201))
    body = json.dumps({"model": "qwen3-1.7b-base", "max_tokens": 38000, "temperature": 0, "prompt": prompt})
    for attempt in range(6):
        if holder["stop"]: return
        try:
            c = http.client.HTTPConnection("127.0.0.1", 8350, timeout=3600); holder["conn"] = c
            c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse(); holder["status"] = r.status; b = r.read(2000)
            if r.status == 503 and not holder["stop"] and "deadline" in b.decode(errors="ignore"):
                log("holder: selector queue deadline, retrying"); continue
            holder["ended"] = time.strftime("%H:%M:%S"); holder["body"] = b.decode(errors="ignore")[:300]; return
        except Exception as e:
            if holder["stop"]: holder["ended"] = time.strftime("%H:%M:%S"); return
            holder["err"] = repr(e); return
def release():
    holder["stop"] = True
    try:
        h = sel_health(); pid = h.get("model_pid")
        if h.get("active_model") == "qwen3-1.7b-base" and pid:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"], capture_output=True, text=True).stdout
            if "faie_dense_worker.py" in out and "qwen3-1.7b-base" in out:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
                log(f"holder released: stopped our 1.7B worker pid {pid}")
            else:
                log("holder release: pid did not match 1.7B worker; not killing", pid)
        else:
            log("holder release: 1.7B no longer active", h.get("active_model"))
    except Exception as e:
        log("release error", repr(e))
def tokens_match(out, ref):
    n = min(len(out), len(ref)); return n > 0 and out[:n] == ref[:n]
def ref_for(name): return REF["cases"][name]["out"]
def start_server(tag, argv, env_extra, port):
    env = dict(os.environ); env.pop("FAIE2_HOST_KV", None); env.update(env_extra)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; env["CUDA_VISIBLE_DEVICES"] = GPU1; env["PYTHONUNBUFFERED"] = "1"
    lf = open(os.path.join(OUT, f"server_{tag}.log"), "ab")
    p = subprocess.Popen([PY, os.path.join(ROOT, "serve", "faie2_server.py")] + argv + ["--port", str(port)], cwd=os.path.join(ROOT, "serve"), env=env, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        if p.poll() is not None: raise RuntimeError(f"{tag} exited rc={p.returncode}")
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/health"); r = c.getresponse(); b = r.read(); c.close()
            if r.status == 200 and b'"ok"' in b: return p, round(time.time() - t0, 1)
        except OSError: pass
        time.sleep(1)
    p.kill(); raise RuntimeError(f"{tag} load timeout")
def http_run(port, long_ok=True):
    cases = {}
    for name, ids in PROMPTS:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        t0 = time.perf_counter()
        c.request("POST", "/completion", json.dumps({"prompt": ids, "n_predict": NP, "return_tokens": True}), {"Content-Type": "application/json"})
        r = json.loads(c.getresponse().read()); wall = time.perf_counter() - t0; c.close()
        out = r.get("tokens", []); t = r.get("timings", {})
        cases[name] = {"n": len(out), "decode_tok_s": t.get("predicted_per_second"), "e2e_tok_s": round(len(out) / wall, 1),
                       "match_ref": tokens_match(out, ref_for(name)), "timings": t}
        log(f"  {name:<10} n={len(out)} decode={t.get('predicted_per_second')} e2e={len(out)/wall:.1f} match={cases[name]['match_ref']}")
    if os.environ.get("RW_LONG") == "1" and long_ok:
        long_ids = [t for _ in range(6) for _, ids in PROMPTS for t in ids]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=900); t0 = time.perf_counter()
        c.request("POST", "/completion", json.dumps({"prompt": long_ids, "n_predict": 256, "return_tokens": True}), {"Content-Type": "application/json"})
        r = json.loads(c.getresponse().read()); wall = time.perf_counter() - t0; c.close(); t = r.get("timings", {})
        LONG = {"prompt_n": len(long_ids), "n": len(r.get("tokens", [])), "decode_tok_s": t.get("predicted_per_second"), "prompt_ms": t.get("prompt_ms"), "wall_s": round(wall, 1), "tokens": r.get("tokens", [])}
        log(f"  LONG prompt={len(long_ids)} n={LONG['n']} decode={LONG['decode_tok_s']} prefill_ms={LONG['prompt_ms']}")
    else:
        LONG = None
    vals = [v["decode_tok_s"] for v in cases.values() if v["decode_tok_s"]]
    return {"cases": cases, "mean_decode_tok_s": round(sum(vals) / len(vals), 1) if vals else None,
            "all_match": all(v["match_ref"] for v in cases.values()), "long": LONG}
def phase(tag, argv, env_extra, port):
    if HOLD and ("ended" in holder or holder["err"]): log(f"skip {tag}: holder ended"); RES["phases"][tag] = {"skipped": "holder ended"}; return
    if time.time() - T0 > BUDGET - 150: log(f"skip {tag}: budget"); RES["phases"][tag] = {"skipped": "budget"}; return
    log(f"phase {tag} loading", smi()); p, load_s = start_server(tag, argv, env_extra, port)
    try:
        ph = {"argv": argv, "env": env_extra, "load_s": load_s, "gpu_after_load": smi(), "runs": []}
        for k in (1, 2):
            log(f" {tag} run {k}"); ph["runs"].append(http_run(port, long_ok=(k == 1 or os.environ.get("RW_LONG_BOTH") == "1"))); RES["phases"][tag] = ph; save()
    finally:
        p.terminate()
        try: p.wait(30)
        except Exception: p.kill()
        time.sleep(3)
log("before:", json.dumps({k: sel_health().get(k) for k in ("active_model", "busy", "state")}), smi())
RES["before"] = {"selector": sel_health(), "gpu": smi()}
if HOLD:
    th = threading.Thread(target=hold, daemon=True); th.start()
    log("holder sent; waiting for selector to switch to qwen3-1.7b-base")
    while True:
        h = sel_health()
        if h.get("active_model") == "qwen3-1.7b-base" and h.get("state") == "ready" and h.get("busy") and "ended" not in holder: break
        if holder["err"] or "ended" in holder: raise SystemExit("holder ended before window: " + str(holder))
        time.sleep(2)
T0 = time.time(); RES["window_open"] = time.strftime("%H:%M:%S"); log("window open", smi())
try:
    base = ["--host", "127.0.0.1", "--snapshots", "0", "--park-gb", "0", "--journal=", "--alias", "qwen3.8-27b-faie2"]
    if "bench" in PHASES:
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU1, FAIE2_DLL=os.environ.get("RW_BENCH_DLL", os.path.join(ROOT, "engine", "faie2.dll")),
                   LANES_PROMPTS=os.path.join(ROOT, "bench", "lanes_code_prompts.json"), LANES_NMAX=str(NP)); env.pop("FAIE2_HOST_KV", None)
        RES["phases"]["bench"] = {"dll_env": env["FAIE2_DLL"], "runs": []}
        for k in (1, 2):
            if HOLD and ("ended" in holder or holder["err"]): log("bench skip: holder ended"); break
            o = os.path.join(OUT, f"bench_ref_run{k}.json"); t = time.time()
            cp = subprocess.run([PY, os.path.join(ROOT, "bench", "lanes_gate.py"), "ref", o], env=env, cwd=os.path.join(ROOT, "bench"), capture_output=True, text=True)
            log(f"bench run {k} rc={cp.returncode} ({time.time()-t:.0f}s)\n" + cp.stdout[-1500:] + cp.stderr[-800:])
            if cp.returncode == 0:
                d = json.load(open(o)); cs = {n: {"tok_s": v["tok_s"], "n": len(v["out"]), "tok_per_step": round(len(v["out"]) / v["steps"], 2), "match_ref": tokens_match(v["out"], ref_for(n))} for n, v in d["cases"].items()}
                RES["phases"]["bench"]["runs"].append({"mean_tok_s": d["mean_tok_s"], "dll": d["dll"], "cases": cs, "all_match": all(c["match_ref"] for c in cs.values())})
            save()
    if "A" in PHASES:
        phase("A_selector_hostkv_262k_l1", base + ["--ctx", "262144", "--lanes", "1"], {"FAIE2_DLL": os.path.join(ROOT, "engine", "faie2_hostkv_experiment.dll"), "FAIE2_HOST_KV": "1"}, 8390)
    if "B" in PHASES:
        phase("B_owner_stable_2048_l8", base + ["--ctx", "2048", "--lanes", "8", "--batch-wait-ms", "50", "--model", MODEL, "--draft", DRAFT], {"FAIE2_DLL": os.path.join(ROOT, "engine", "faie2.dll")}, 8391)
    if "C" in PHASES:
        phase("C_stable_4096_l1", base + ["--ctx", "4096", "--lanes", "1"], {"FAIE2_DLL": os.path.join(ROOT, "engine", "faie2.dll")}, 8392)
    for k, x in enumerate(json.loads(os.environ.get("RW_EXTRA", "[]"))):
        os.environ["RW_LONG_BOTH"] = "1" if x.get("long_both") else "0"
        phase(x["tag"], base + ["--ctx", str(x["ctx"]), "--lanes", "1"], x["env"], 8393 + k)
finally:
    RES["window_close"] = time.strftime("%H:%M:%S")
    if HOLD: release()
    save(); log("done; window", round(time.time() - T0), "s")
