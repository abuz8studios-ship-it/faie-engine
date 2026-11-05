"""Single-stream decode tok/s by category through :8310, thinking off, measured twice. Prompts are ours, not any rival's."""
import json
import pathlib
import time
import urllib.request

URL = "http://127.0.0.1:8310/v1/chat/completions"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPTS = {
    "code": "Write a complete Python module implementing an LRU cache class, a thread-safe wrapper, and pytest tests for both.",
    "english": "Write a detailed essay on how the printing press changed European society, with an introduction and five sections.",
    "structured": "Produce a markdown table of the 50 US states with columns: state, capital, largest city, region, statehood year.",
    "json": "Output a JSON array of 40 objects describing fictional employees, each with id, name, department, title, salary, start_date, skills (3 items). JSON only.",
}


def run(prompt):
    body = {"model": "qwen3.8-27b-faie2", "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 600,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=300) as f:
        r = json.load(f)
    t = r["timings"]
    return {"tps": t["predicted_per_second"], "tokens": t["predicted_n"], "text_sha": hash(r["choices"][0]["message"].get("content"))}


def main():
    rows = {}
    for name, prompt in PROMPTS.items():
        rows[name] = [run(prompt), run(prompt)]
        a, b = rows[name]
        print(f"{name:11s} {a['tps']:7.1f} / {b['tps']:7.1f} tok/s  ({a['tokens']} tokens, identical={a['text_sha'] == b['text_sha']})", flush=True)
    p = pathlib.Path(__file__).parent / "runs" / f"category_speed_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(rows, indent=1))
    print(p)


if __name__ == "__main__":
    main()
