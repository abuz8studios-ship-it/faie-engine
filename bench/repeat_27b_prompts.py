"""Yesterday's four 27B prompts, unchanged, twice: same text as the 11-03 22:24 run, and is decode slower?"""
import importlib.util
import json
import pathlib
import time
import urllib.request

ROOT = pathlib.Path(r"E:\ABU\FAIE2")
spec = importlib.util.spec_from_file_location("pi", ROOT / "bench" / "pi_row.py")
pi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MODEL = "qwen3.8-27b-faie2"
rows = []
for run in (1, 2):
    for i, prompt in enumerate(pi.SERVED_PROMPTS):
        old = json.loads((ROOT / f"bench/runs/placement_{MODEL}_default_{i}_20261103.json").read_text(encoding="utf-8"))
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 400,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request("http://127.0.0.1:8310/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.load(OPENER.open(req, timeout=300))
        same = r["choices"][0]["message"].get("content") == old["choices"][0]["message"].get("content")
        row = {"run": run, "prompt": i, "then": old["timings"]["predicted_per_second"], "now": r["timings"]["predicted_per_second"], "same_text": same}
        rows.append(row)
        print(json.dumps(row), flush=True)
(ROOT / "bench/runs" / f"repeat_27b_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(rows, indent=1))
