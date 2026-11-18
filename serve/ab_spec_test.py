"""Test the spec verify window (2..16) and spec=1 (no drafting) via strata_tune, live engine, no restart."""
import json, time, urllib.request

URL = "http://127.0.0.1:8312/v1/chat/completions"
PROMPT = "Write a Python function that merges overlapping intervals and explain its complexity."
VARIANTS = [
    ("spec1", {"spec": 1}),
    ("spec1", {"spec": 1}),
    ("spec2", {"spec": 2}),
    ("spec2", {"spec": 2}),
    ("spec8", {"spec": 8}),
    ("spec8", {"spec": 8}),
    ("spec16", {"spec": 16}),
    ("spec16", {"spec": 16}),
]

def one(tune):
    body = {"model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 300, "temperature": 0, "stream": False, "strata_tune": tune}
    t0 = time.time()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    wall = time.time() - t0
    u, t = d["usage"], d.get("timings", {})
    return {"wall": round(wall, 1), "tps": round(t.get("predicted_per_second", 0), 2),
            "draft": f"{t.get('draft_n_accepted', '?')}/{t.get('draft_n', '?')}",
            "n": u.get("completion_tokens")}

results = {}
for name, tune in VARIANTS:
    r = one(tune)
    results.setdefault(name, []).append(r)
    print(f"{name:8s} tps={r['tps']:6.2f}  draft={r['draft']:>8s}  wall={r['wall']}s  n={r['n']}", flush=True)

print("\n=== summary: all runs per variant ===")
for name, runs in results.items():
    tps = [r["tps"] for r in runs]
    print(f"{name:8s} tps={tps}")
