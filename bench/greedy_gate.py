"""Greedy answer gate for a binary swap: same prompts, temperature 0, compare the text token for token.

    python bench/greedy_gate.py --save bench/runs/gate_before.json      # on the old engine
    python bench/greedy_gate.py --check bench/runs/gate_before.json     # on the new engine: exit 1 on any difference

Each prompt is sent once per call, one at a time, streaming off, so the answer depends on the engine only.
"""
import argparse
import json
import sys
import time
import urllib.request

PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "ما عاصمة الأردن؟ أجب بجملة واحدة.",
    "List three differences between TCP and UDP.",
    "What is 17 * 23? Show the steps.",
    "Explain what a mutex is in two sentences.",
    "Write a SQL query that returns the five most recent orders per customer.",
]


def ask(url, model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "top_p": 1, "stream": False, "seed": 0}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.load(r)
    m = j["choices"][0]["message"]
    return {"prompt": prompt, "text": (m.get("reasoning_content") or "") + "\n<<>>\n" + (m.get("content") or ""),
            "tokens": j.get("usage", {}).get("completion_tokens"), "s": round(time.time() - t, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8312/v1")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--max-tokens", type=int, default=96)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--save")
    g.add_argument("--check")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [ask(a.url, a.model, p, a.max_tokens) for p in PROMPTS]
    if a.save:
        json.dump(rows, open(a.save, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", a.save, [r["tokens"] for r in rows])
        return 0
    ref = json.load(open(a.check, encoding="utf-8"))
    same = 0
    for r, b in zip(rows, ref):
        ok = r["text"] == b["text"]
        same += ok
        print(("SAME " if ok else "DIFF ") + r["prompt"][:50])
        if not ok:
            print("  before:", b["text"][:160].replace("\n", " "))
            print("  after: ", r["text"][:160].replace("\n", " "))
    print(f"gate {same}/{len(rows)} identical")
    return 0 if same == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
