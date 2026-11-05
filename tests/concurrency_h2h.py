"""Concurrency test for the head-to-head (2026-10-28): N simultaneous requests to one server, measured twice.

  python concurrency_h2h.py faie2  8300 conc_faie2.json
  python concurrency_h2h.py llama  8191 conc_llama.json

Each request is a /completion with 256 new tokens, greedy, thinking prompt ids from load_prompts.json (the eight
cases, cycled). N = 1, 4, 8 requests start together. Per request: latency (send to full reply) and tokens predicted.
Per N: wall time from the first send to the last reply, aggregate tok/s = all tokens / wall, and per-request latency.
Nothing here is averaged away: both runs are kept.
"""

import concurrent.futures as cf
import json
import os
import statistics
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NPRED = 256
LEVELS = (1, 4, 8)
RUNS = 2


def post(url, body, timeout=1200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def one(url, prompt_ids):
    body = {"prompt": prompt_ids, "n_predict": NPRED, "temperature": 0.0, "top_k": 1, "cache_prompt": False}
    t0 = time.perf_counter()
    res = post(url + "/completion", body)
    t1 = time.perf_counter()
    n = res.get("tokens_predicted")
    if n is None:
        n = res.get("timings", {}).get("predicted_n", 0)
    return {"t0": t0, "t1": t1, "latency_s": t1 - t0, "tokens": int(n)}


def run_level(url, prompts, n):
    jobs = [prompts[i % len(prompts)] for i in range(n)]
    start = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        reqs = list(ex.map(lambda p: one(url, p), jobs))
    wall = max(r["t1"] for r in reqs) - start
    tot = sum(r["tokens"] for r in reqs)
    lat = [r["latency_s"] for r in reqs]
    return {"n": n, "wall_s": round(wall, 2), "total_tokens": tot, "aggregate_tok_s": round(tot / wall, 1),
            "latency_s_median": round(statistics.median(lat), 2), "latency_s_max": round(max(lat), 2),
            "latency_s_all": [round(x, 2) for x in lat]}


def main():
    engine, port, out_name = sys.argv[1], sys.argv[2], sys.argv[3]
    url = f"http://127.0.0.1:{port}"
    data = json.load(open(os.path.join(HERE, "load_prompts.json"), encoding="utf-8"))
    prompts = [case["prompt_tokens"] for case in data["cases"].values()]
    health = post(url + "/completion", {"prompt": prompts[0][:32], "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
    print(f"{engine} warm-up ok ({health.get('tokens_predicted', '?')} token)", flush=True)
    results = {"engine": engine, "url": url, "n_predict": NPRED, "runs": []}
    for rnd in range(RUNS):
        for n in LEVELS:
            r = run_level(url, prompts, n)
            r["run"] = rnd + 1
            results["runs"].append(r)
            print(f"{engine} run{rnd + 1} N={n:<2} wall {r['wall_s']:7.2f}s  aggregate {r['aggregate_tok_s']:7.1f} tok/s  "
                  f"latency median {r['latency_s_median']:6.2f}s max {r['latency_s_max']:6.2f}s  tokens {r['total_tokens']}",
                  flush=True)
    json.dump(results, open(os.path.join(HERE, out_name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"saved {out_name}", flush=True)


if __name__ == "__main__":
    main()
