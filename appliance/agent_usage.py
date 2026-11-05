"""Host-mode usage metering v0 — per-agent accounting from trajectories.

Reads traj_log JSONL (one dir, any date files) and reports per model/backend:
requests, tokens, median tok/s, tool success, failures. Agent identity arrives
in v2 (host mode keys); v0 groups by (model, backend, mode) — the shape the
billing page will keep.
Usage: python agent_usage.py <traj_dir>
"""
import glob
import json
import os
import sys


def meter(traj_dir):
    agg = {}
    for path in glob.glob(os.path.join(traj_dir, "*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                key = (e.get("model", "?"), e.get("backend", "?"),
                       e.get("mode", "?"))
                a = agg.setdefault(key, {"requests": 0, "prompt_tokens": 0,
                                         "completion_tokens": 0, "tps": [],
                                         "tools_ok": 0, "tools_n": 0,
                                         "errors": 0})
                a["requests"] += 1
                a["prompt_tokens"] += int(e.get("prompt_tokens") or 0)
                a["completion_tokens"] += int(e.get("completion_tokens") or 0)
                if e.get("tok_s"):
                    a["tps"].append(float(e["tok_s"]))
                for t in e.get("tools") or []:
                    a["tools_n"] += 1
                    a["tools_ok"] += 1 if t.get("ok") else 0
                if e.get("outcome") not in ("done", "stop", "tool_calls",
                                            "length"):
                    a["errors"] += 1
    rows = []
    for (model, backend, mode), a in sorted(agg.items()):
        tps = sorted(a.pop("tps"))
        a["tok_s_median"] = round(tps[len(tps) // 2], 1) if tps else 0.0
        rows.append({"model": model, "backend": backend, "mode": mode, **a})
    return {"groups": rows,
            "totals": {"requests": sum(r["requests"] for r in rows),
                       "tokens": sum(r["prompt_tokens"] + r["completion_tokens"]
                                     for r in rows)}}


if __name__ == "__main__":
    print(json.dumps(meter(sys.argv[1]), indent=1))
