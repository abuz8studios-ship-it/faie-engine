"""Three fixed prompts through an OpenAI-compatible door; checks each answer and records decode tok/s.

  python bench/brain_probe.py --url http://127.0.0.1:8310/v1 --model deepseek-v4.1-flash --name deepseek --runs 2

Greedy (temperature 0), thinking off, one request at a time. Decode tok/s comes from llama-server's own "timings"
block when the upstream sends it (predicted_per_second); otherwise completion tokens / wall time after the first token
is unknown, so the wall rate is reported and labelled as such. Result: bench/runs/probe_<name>_<stamp>.json
"""
import argparse
import json
import pathlib
import time
import urllib.request

PROMPTS = [
    ("math", "What is 17 multiplied by 23? Reply with the number only.", ["391"]),
    ("fact", "What is the capital city of Jordan? Reply in one short sentence.", ["Amman"]),
    ("code", "Write a Python function fib(n) that returns the n-th Fibonacci number iteratively, with fib(0) = 0. "
             "Reply with the code only.", ["def fib"]),
]


def ask(url, model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
    }
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    wall = time.time() - t
    msg = out["choices"][0]["message"]
    usage = out.get("usage") or {}
    tim = out.get("timings") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning_chars": len(msg.get("reasoning_content") or ""),
        "finish": out["choices"][0].get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "wall_s": round(wall, 2),
        "decode_tok_s": round(tim["predicted_per_second"], 2) if "predicted_per_second" in tim else None,
        "prefill_tok_s": round(tim["prompt_per_second"], 2) if "prompt_per_second" in tim else None,
        "wall_tok_s": round((usage.get("completion_tokens") or 0) / wall, 2) if wall else None,
        "model_reported": out.get("model"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8310/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()
    runs = []
    for i in range(a.runs):
        rows = []
        for key, prompt, expect in PROMPTS:
            r = ask(a.url, a.model, prompt, a.max_tokens)
            r["key"] = key
            r["pass"] = all(e.lower() in r["content"].lower() for e in expect)
            rows.append(r)
            print(f"run {i + 1} {key:5s} pass={r['pass']} decode={r['decode_tok_s']} tok/s wall={r['wall_tok_s']} "
                  f"tok/s tokens={r['completion_tokens']} finish={r['finish']} :: {r['content'][:90]!r}", flush=True)
        runs.append(rows)
    for i, rows in enumerate(runs):
        d = [r["decode_tok_s"] for r in rows if r["decode_tok_s"]]
        print(f"run {i + 1}: {sum(r['pass'] for r in rows)}/{len(rows)} pass, mean decode "
              f"{(sum(d) / len(d)) if d else float('nan'):.2f} tok/s", flush=True)
    out = pathlib.Path(__file__).parent / "runs" / f"probe_{a.name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"url": a.url, "model": a.model, "runs": runs}, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
