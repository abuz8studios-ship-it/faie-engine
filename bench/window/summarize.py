"""Summarize a window run dir into summary.json / prints. 2026-11-18 Grok Bot."""
import json, os, re, sys, glob
d = sys.argv[1]; out = {"run_dir": d}
for tag in ("q4v15", "q6k"):
    f = os.path.join(d, f"{tag}_ref.json")
    if os.path.exists(f):
        r = json.load(open(f)); out[f"{tag}_single"] = [x["summary"] for x in r["runs"]]; out[f"{tag}_run2_identical"] = r.get("run2_identical_to_run1")
    for L in (8, 12, 16):
        g = os.path.join(d, f"{tag}_lanes_L{L}.log")
        if os.path.exists(g):
            out[f"{tag}_L{L}"] = [ln.strip() for ln in open(g, encoding="utf-8", errors="replace") if ln.startswith("run ") or "GATE" in ln]
for f in glob.glob(os.path.join(d, "real_*.json")):
    r = json.load(open(f)); out[os.path.basename(f)] = [{k: x[k] for k in ("mean_decode_tok_s", "mean_e2e_tok_s", "all_match")} for x in r["runs"]]
json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1); print(json.dumps(out, indent=1))
