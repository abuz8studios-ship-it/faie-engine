"""Real serving-path measurement: client -> :8310 front door -> :8350 selector -> owned Qwen worker.
usage: python real_path.py TAG MODEL_ID NRUNS LONG_RUNS
8 code prompts (bench/lanes_code_prompts.json) as token ids via /v1/completions, max_tokens 512, temperature 0,
single reply (1 stream). Output text compared to detokenized bench/runs/lanes_ref_code.json (prefix of equal length)."""
import json, os, sys, time, http.client
ROOT = r"E:\ABU\FAIE2"; OUT = os.path.join(ROOT, "bench", "regress_20261117")
TAG, MODEL, NRUNS, LRUNS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
PROMPTS = json.load(open(os.path.join(ROOT, "bench", "lanes_code_prompts.json"), encoding="utf-8"))
REF = json.load(open(os.path.join(ROOT, "bench", "runs", "lanes_ref_code.json"), encoding="utf-8"))
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def post(port, path, body, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); d = r.read(); c.close()
    return r.status, json.loads(d) if d[:1] in (b"{", b"[") else {"raw": d[:300].decode("utf-8", "replace")}
def health():
    try:
        c = http.client.HTTPConnection("127.0.0.1", 8350, timeout=5); c.request("GET", "/health"); h = json.loads(c.getresponse().read()); c.close()
        return {k: h.get(k) for k in ("active_model", "state", "busy", "model_pid")}
    except Exception as e: return {"err": str(e)}
FRONT = int(os.environ.get("RP_PORT", "8310"))
def comp(ids, n):
    for attempt in range(6):
        t = time.time(); s, d = post(FRONT, "/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": n, "temperature": 0})
        if s == 200: return d, time.time() - t
        log("  retry", s, str(d)[:200]); time.sleep(5)
    raise SystemExit("failed")
RES = {"tag": TAG, "model": MODEL, "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "path": f"client -> :{os.environ.get('RP_PORT', '8310')} fn_server (live fn_backends.brains.json) -> :8350 live selector (live selector.json) -> owned worker",
       "mode": "single reply (1 stream decoding at a time; selector serialises), greedy, max_tokens 512, 8 code prompts, 3 queued client requests", "health_before": health(), "warmup": None, "runs": [], "long": []}
d, w = comp(PROMPTS[0][1], 1); RES["warmup"] = {"wall_s": round(w, 1), "health": health()}; log("warmup (incl. load)", round(w, 1), "s", RES["warmup"]["health"])
# reference texts: the serving tokenizer's cached tokenizer.json (read-only), detokenizing lanes_ref_code.json
from tokenizers import Tokenizer
TK = Tokenizer.from_file(os.path.join(ROOT, "serve", "Qwen3.8-27B-ABLITERATED-Q6_K.tokenizer.json"))
refs = {name: TK.decode(REF["cases"][name]["out"], skip_special_tokens=False) for name, _ in PROMPTS}
from concurrent.futures import ThreadPoolExecutor
# Hermes shares the selector lock; keeping 3 of our requests queued (selector has 5 slots) lowers how often Hermes's
# request wins a handoff and forces a model switch. Throughput is computed from the worker's own per-request timings.
for k in range(NRUNS):
    cases = {}
    with ThreadPoolExecutor(3) as ex:
        futs = [(name, ex.submit(comp, ids, 512)) for name, ids in PROMPTS]
        for name, f in futs:
            d, wall = f.result(); t = d.get("timings", {}); txt = d["choices"][0]["text"]; n = d["usage"]["completion_tokens"]
            ref = refs[name]; m = min(len(txt), len(ref)); match = m > 0 and txt[:m] == ref[:m]
            srv = (t.get("prompt_ms", 0) + t.get("predicted_ms", 0)) / 1e3
            cases[name] = {"n": n, "decode_tok_s": t.get("predicted_per_second"), "e2e_tok_s": round(n / srv, 1), "prompt_ms": t.get("prompt_ms"),
                           "cached_n": t.get("cached_n"), "client_wall_s_incl_queue": round(wall, 2), "match_ref": match}
            log(f"  run{k+1} {name:<10} n={n} decode={t.get('predicted_per_second')} e2e(server)={n/srv:.1f} wall={wall:.1f} match={match}")
    dec = [c["decode_tok_s"] for c in cases.values() if c["decode_tok_s"]]; e2e = [c["e2e_tok_s"] for c in cases.values()]
    RES["runs"].append({"cases": cases, "mean_decode_tok_s": round(sum(dec) / len(dec), 1), "mean_e2e_tok_s": round(sum(e2e) / len(e2e), 1),
                        "all_match": all(c["match_ref"] for c in cases.values()), "health_after": health()})
    log(f"RUN{k+1} mean decode {RES['runs'][-1]['mean_decode_tok_s']} e2e {RES['runs'][-1]['mean_e2e_tok_s']} all_match {RES['runs'][-1]['all_match']}")
    json.dump(RES, open(os.path.join(OUT, f"real_{TAG}.json"), "w"), indent=1)
long_ids = [t for _ in range(6) for _, ids in PROMPTS for t in ids]
for k in range(LRUNS):
    d, wall = comp(long_ids, 256); t = d.get("timings", {})
    RES["long"].append({"prompt_tokens": d["usage"]["prompt_tokens"], "n": d["usage"]["completion_tokens"], "decode_tok_s": t.get("predicted_per_second"),
                        "prompt_ms": t.get("prompt_ms"), "wall_s": round(wall, 1), "text_head": d["choices"][0]["text"][:200]})
    log("LONG", RES["long"][-1]["prompt_tokens"], "decode", t.get("predicted_per_second"), "prompt_ms", t.get("prompt_ms"), "wall", round(wall, 1))
    json.dump(RES, open(os.path.join(OUT, f"real_{TAG}.json"), "w"), indent=1)
RES["health_end"] = health(); json.dump(RES, open(os.path.join(OUT, f"real_{TAG}.json"), "w"), indent=1); log("DONE", RES["health_end"])
