"""A/B test strata_tune keys against the live GLM engine (:8312), no restart.
Measures the server-reported decode rate (predicted_per_second) which excludes queue wait.
2 runs per variant, report both + min (warmest)."""
import json, time, urllib.request

URL = "http://127.0.0.1:8312/v1/chat/completions"
PROMPT = "Write a Python function that merges overlapping intervals and explain its complexity."
VARIANTS = [
    ("base", None),
    ("base", None),
    ("pcie0.0", {"pcie_frac": 0.0}),
    ("pcie0.0", {"pcie_frac": 0.0}),
    ("pcie0.2", {"pcie_frac": 0.2}),
    ("pcie0.2", {"pcie_frac": 0.2}),
    ("pcie0.35", {"pcie_frac": 0.35}),
    ("pcie0.35", {"pcie_frac": 0.35}),
    ("minp0.3", {"spec_min_p": 0.3}),
    ("minp0.3", {"spec_min_p": 0.3}),
    ("minp0.7", {"spec_min_p": 0.7}),
    ("minp0.7", {"spec_min_p": 0.7}),
]

def one(tune):
    body = {"model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 300, "temperature": 0, "stream": False}
    if tune is not None:
        body["strata_tune"] = tune
    t0 = time.time()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    wall = time.time() - t0
    u, t = d["usage"], d.get("timings", {})
    return {"wall": round(wall, 1), "tps": round(t.get("predicted_per_second", 0), 2),
            "ptps": round(t.get("prompt_per_second", 0), 2),
            "draft": f"{t.get('draft_n_accepted', '?')}/{t.get('draft_n', '?')}",
            "n": u.get("completion_tokens")}

results = {}
for name, tune in VARIANTS:
    r = one(tune)
    results.setdefault(name, []).append(r)
    print(f"{name:9s} run: tps={r['tps']:6.2f}  ptps={r['ptps']:6.2f}  draft={r['draft']}  wall={r['wall']}s  n={r['n']}", flush=True)

print("\n=== summary (second/warm run per variant) ===")
for name, runs in results.items():
    best = runs[-1]["tps"]
    print(f"{name:9s} tps runs={['{}'] .format([r['tps'] for r in runs])}  warm={best}")
