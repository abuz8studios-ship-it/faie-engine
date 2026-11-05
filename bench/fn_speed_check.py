"""Flash-Next through :8310, each case twice. Edit tasks repeat their input, which is where prompt-lookup speculation pays."""
import json
import pathlib
import time
import urllib.request

URL = "http://127.0.0.1:8310/v1/chat/completions"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ROOT = pathlib.Path(r"E:\ABU\FAIE2")
SOURCE = (ROOT / "serve" / "episode_log.py").read_text(encoding="utf-8")
CASES = {
    "edit_rename": ("Rename the class EpisodeLog to TurnJournal everywhere in this file. Output the whole file and nothing else.\n\n" + SOURCE, None),
    "edit_rename_plain": ("Rename the class EpisodeLog to TurnJournal everywhere in this file. Output the whole file and nothing else.\n\n" + SOURCE, "plain"),
    "fresh_code": ("Write a complete Python module implementing an LRU cache class, a thread-safe wrapper, and pytest tests for both.", None),
    "english": ("Write a detailed essay on how the printing press changed European society, with an introduction and five sections.", None),
    "json": ("Output a JSON array of 40 objects describing fictional employees, each with id, name, department, title, salary, start_date, skills (3 items). JSON only.", None),
}


def run(prompt, mode):
    body = {"model": "qwen3.8-flash-next-faie2fn", "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 600,
            "chat_template_kwargs": {"enable_thinking": False}}
    if mode:
        body["fn_decode"] = mode
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.load(OPENER.open(req, timeout=300))
    t = r["timings"]
    return {"tps": t["predicted_per_second"], "tokens": t["predicted_n"], "mode": t.get("decode_mode"), "text": r["choices"][0]["message"].get("content")}


rows = {}
for name, (prompt, mode) in CASES.items():
    a, b = run(prompt, mode), run(prompt, mode)
    rows[name] = [a, b]
    print(f"{name:18s} {a['tps']:7.1f} / {b['tps']:7.1f} tok/s  mode={a['mode']} tokens={a['tokens']} identical={a['text'] == b['text']}", flush=True)
print("spec text equals plain:", rows["edit_rename"][0]["text"] == rows["edit_rename_plain"][0]["text"])
(ROOT / "bench" / "runs" / f"fn_speed_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(rows, indent=1))
