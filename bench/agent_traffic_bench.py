"""Agent-shaped traffic through :8310: long prompts, two clients taking turns, decode at depth.

  python agent_traffic_bench.py --tag baseline --rounds 3
Writes bench/runs/agent_traffic_<tag>_<time>.json with every raw timing. Greedy, thinking off, so outputs compare exactly.
"""
import argparse
import json
import os
import pathlib
import statistics
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
URL = "http://127.0.0.1:8310"
MODEL = os.environ.get("BENCH_MODEL", "qwen3.8-flash-next-faie2fn")


def call(path, body, timeout=900, url=URL):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as f:
        return json.load(f)


def chat(messages, max_tokens):
    t0 = time.perf_counter()
    r = call("/v1/chat/completions", {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                                      "chat_template_kwargs": {"enable_thinking": False}})
    wall = time.perf_counter() - t0
    m = r["choices"][0]["message"]
    t = r.get("timings") or {}
    return {"wall_s": round(wall, 3), "prompt_n": r["usage"]["prompt_tokens"], "completion_n": r["usage"]["completion_tokens"],
            "cached_n": t.get("cached_n"), "prefilled_n": t.get("prefilled_n"), "prompt_ms": t.get("prompt_ms"),
            "decode_tps": t.get("predicted_per_second"), "text": m.get("content") or ""}


def corpus(name, chars):
    text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
    while len(text) < chars:
        text += "\n" + text
    return text[:chars]


def alternating(rounds):
    """Two sessions take turns, as Hermes and OpenClaw do; each turn appends to its own conversation."""
    sa = "You are agent Alpha. Reference document follows.\n" + corpus("DESIGN.md", 55000)
    sb = "You are agent Beta. Reference document follows.\n" + corpus("HANDOFF.md", 26000)
    ma = [{"role": "system", "content": sa}]
    mb = [{"role": "system", "content": sb}]
    rows = []
    for i in range(rounds):
        for name, msgs in (("A", ma), ("B", mb)):
            msgs.append({"role": "user", "content": f"Round {i}: name one engineering term from the document, in one line."})
            r = chat(msgs, 48)
            msgs.append({"role": "assistant", "content": r["text"]})
            r.update(session=name, round=i)
            rows.append(r)
            print(json.dumps({k: r[k] for k in ("session", "round", "prompt_n", "cached_n", "prompt_ms", "wall_s")}), flush=True)
    return rows


def fresh_conversations(rounds):
    """Each turn opens a NEW conversation on a shared system prompt, as scheduled agent sessions do, with a rival between."""
    sa = "You are agent Alpha. Reference document follows.\n" + corpus("DESIGN.md", 55000)
    sb = "You are agent Beta. Reference document follows.\n" + corpus("HANDOFF.md", 26000)
    rows = []
    for i in range(rounds):
        for name, system in (("A", sa), ("B", sb)):
            r = chat([{"role": "system", "content": system},
                      {"role": "user", "content": f"New session {i}: name one engineering term from the document."}], 48)
            r.update(session=name, round=i)
            rows.append(r)
            print(json.dumps({k: r[k] for k in ("session", "round", "prompt_n", "cached_n", "prompt_ms", "wall_s")}), flush=True)
    return rows


def depth(depths, out_tokens):
    rows = []
    base = corpus("DESIGN.md", 76000) + "\n" + corpus("HANDOFF.md", 26000) + "\n" + corpus("FN_REPORT_2026-10-28.md", 13000)
    probe = call("/tokenize", {"content": base}, url="http://127.0.0.1:8300")["tokens"]
    per_char = len(probe) / len(base)
    for d in depths:
        chars = int(d / per_char)
        doc = base
        while len(doc) < chars:
            doc += "\n" + base
        prompt = [{"role": "user", "content": f"Depth run {d}. Document:\n{doc[:chars]}\n\nWrite a Python class LRUCache with get and put, with tests."}]
        r = chat(prompt, out_tokens)
        r.update(depth=d)
        r.pop("text")
        rows.append(r)
        print(json.dumps(r), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--depths", default="512,4096,16000,32000,60000")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="only new conversations on shared system prompts")
    a = ap.parse_args()
    out = {"tag": a.tag, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "model": MODEL}
    if a.fresh:
        out["fresh"] = [fresh_conversations(a.rounds) for _ in range(2)]
        p = HERE / "runs" / f"agent_traffic_{a.tag}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print("->", p)
        return
    runs = []
    for run in range(2):
        print(f"--- alternating run {run + 1}", flush=True)
        runs.append(alternating(a.rounds))
    out["alternating"] = runs
    switched = [r["prompt_ms"] for run in runs for r in run if r["round"] > 0]
    out["switch_prompt_ms_median"] = statistics.median(switched)
    if not a.no_depth:
        ds = [int(x) for x in a.depths.split(",")]
        out["depth"] = []
        for run in range(2):
            print(f"--- depth run {run + 1}", flush=True)
            out["depth"].append(depth(ds, 320))
    p = HERE / "runs" / f"agent_traffic_{a.tag}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("switch prompt_ms median", out["switch_prompt_ms_median"], "->", p)


if __name__ == "__main__":
    main()
