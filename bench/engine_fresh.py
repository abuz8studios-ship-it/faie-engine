"""Fresh-prompt decode bench for any OpenAI-compatible GLM server, with GPU power -> joules per token.

Each prompt is sent once per engine (never repeated, so caches and drafts get no free warm start). Two sets of six
prompts = two measured runs. Decode tok/s comes from the server's own timings when it reports them (llama.cpp-style
`timings.predicted_per_second`), else from streamed wall time after the first token. GPU power is sampled with
nvidia-smi every 100 ms during decode; joules/token = mean summed GPU watts / decode tok/s (GPU only, CPU not metered).

  python engine_fresh.py --url http://127.0.0.1:8312/v1 --name llamacpp --warm 1
"""
import argparse, json, statistics, subprocess, threading, time, urllib.request
from pathlib import Path

SETS = {
    "A": [
        "Write a Python function that merges overlapping intervals and explain its complexity.",
        "اشرح الفرق بين الجذر الثلاثي والوزن في الصرف العربي مع ثلاثة أمثلة.",
        "A train leaves at 3:40 pm going 84 km/h; another leaves the same station at 4:05 pm going 105 km/h. When does the second catch the first?",
        "Draft a short, firm email declining a vendor's price increase while keeping the relationship.",
        "Explain how a B-tree insert splits nodes, step by step, with a small example.",
        "Write a bash script that finds the 10 largest files under a folder and prints their sizes in GB.",
    ],
    "B": [
        "Write a TypeScript type that makes every nested property of an object optional, and show a usage example.",
        "ما هي أركان الصلاة؟ اذكرها باختصار مع دليل لكل ركن.",
        "Prove that the square root of 3 is irrational.",
        "Summarize the trade-offs between SQLite and PostgreSQL for a desktop app that syncs to a server.",
        "Write a short story (about 200 words) about a lighthouse keeper who finds a radio that talks back.",
        "Given a JSON list of orders with price and quantity, write a SQL query for the top 5 customers by revenue.",
    ],
}
WARM = ["Say hello in one short sentence."]


def gpu_watts():
    out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=5).stdout
    return sum(float(x) for x in out.split() if x.strip())


class PowerSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.on, self.stop_flag = [], False, False

    def run(self):
        while not self.stop_flag:
            if self.on:
                try:
                    self.samples.append(gpu_watts())
                except Exception:
                    pass
            time.sleep(0.1)


def chat(url, model, prompt, max_tokens, sampler):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                       "timings_per_token": False}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; n_chunks = 0; timings = None; usage = None; text = []
    sampler.samples.clear()
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            timings = ev.get("timings", timings)
            usage = ev.get("usage", usage) or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.time(); sampler.on = True
                    n_chunks += 1; text.append(piece)
    t_end = time.time(); sampler.on = False
    watts = statistics.mean(sampler.samples) if sampler.samples else float("nan")
    n_out = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or n_chunks
    if timings and timings.get("predicted_per_second"):
        tps, src = timings["predicted_per_second"], "server"
    else:
        tps, src = (n_out - 1) / max(t_end - (t_first or t0), 1e-9), "wall"
    return {"tps": round(tps, 2), "src": src, "tokens": n_out, "ttft_s": round((t_first or t_end) - t0, 2),
            "gpu_w": round(watts, 1), "j_per_tok": round(watts / tps, 2) if tps else None,
            "prompt": prompt[:60], "answer": "".join(text)[:120].replace("\n", " | ")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--sets", default="AB")
    a = ap.parse_args()
    s = PowerSampler(); s.start()
    for p in WARM[: a.warm]:
        print("warm", chat(a.url, a.model, p, 32, s)["tps"], flush=True)
    rows = []
    for k in a.sets:
        for i, p in enumerate(SETS[k]):
            r = chat(a.url, a.model, p, a.max_tokens, s); r["set"] = k; r["i"] = i; rows.append(r)
            print(f"{a.name} {k}{i}  {r['tps']:7.2f} tok/s ({r['src']})  n={r['tokens']}  ttft={r['ttft_s']}s  "
                  f"gpu={r['gpu_w']} W  {r['j_per_tok']} J/tok", flush=True)
        run = [r for r in rows if r["set"] == k]
        print(f"== {a.name} run {k}: median {statistics.median(r['tps'] for r in run):.2f} tok/s, "
              f"mean {statistics.mean(r['tps'] for r in run):.2f}, steady (last 3) "
              f"{statistics.mean(r['tps'] for r in run[-3:]):.2f}, median J/tok "
              f"{statistics.median(r['j_per_tok'] for r in run if r['j_per_tok']):.2f}", flush=True)
    s.stop_flag = True
    out = Path(__file__).parent / "runs" / f"fresh_{a.name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
