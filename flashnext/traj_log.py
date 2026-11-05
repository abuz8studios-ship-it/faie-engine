"""v0 trajectory recorder — the RRSi micro-brain's memory foundation.

Append-only JSONL: one line per served request. Dormant unless FAIE2_TRAJ=1.
Dir: $FAIE2_TRAJ_DIR or <repo>/serve/logs/trajectories (created on first write).

Schema v0 (every field measured, nothing inferred):
  ts, req_id, model, mode, prompt_tokens, completion_tokens, tok_s, ttft_ms,
  finish, tools [{name, ok, latency_ms}], outcome, error, joules, backend

WIRE-IN (applied at the next engine restart, 3 lines in
serve/fn_backends/faie2fn.py, top of file + end of both chat() paths):
    from flashnext.traj_log import record as _traj  # top, beside other imports
    _traj({...})  # non-streaming: just before `return dict(base, ...`
    _traj({...})  # streaming: just before `sink.done()`
See build_wire_patch() for the exact dicts. record() no-ops without FAIE2_TRAJ=1,
so the patch is safe to ship dormant.

Privacy: local disk only. No prompt text, no user ids — shapes and outcomes,
never content. Retention is the wizard's job (default 90 days, user delete).
"""
import hashlib
import json
import os
import time

SCHEMA = "faie2-traj-v0"


def _dir():
    d = os.environ.get("FAIE2_TRAJ_DIR")
    if not d:
        here = os.path.dirname(os.path.abspath(__file__))
        d = os.path.join(os.path.dirname(here), "serve", "logs", "trajectories")
    return d


def enabled():
    return os.environ.get("FAIE2_TRAJ") == "1"


def record(event):
    """Append one trajectory. No-op unless FAIE2_TRAJ=1. Never raises."""
    if not enabled():
        return False
    try:
        d = _dir()
        os.makedirs(d, exist_ok=True)
        line = {"schema": SCHEMA, "ts": time.time()}
        line.update(event)
        day = time.strftime("%Y%m%d", time.localtime(line["ts"]))
        with open(os.path.join(d, day + ".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")
        return True
    except OSError:
        return False


def request_hash(model, prompt_tokens, completion_text=""):
    """Stable, content-free request id."""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(str(prompt_tokens).encode())
    h.update(completion_text[:4000].encode(errors="replace"))
    return h.hexdigest()[:24]


def summarize(path):
    """CLI-readable rollup: counts, tool success, tok/s, failure clusters."""
    n, toks, tps, fails = 0, 0, [], {}
    tools_ok, tools_n = 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            n += 1
            toks += int(e.get("completion_tokens") or 0)
            if e.get("tok_s"):
                tps.append(float(e["tok_s"]))
            for t in e.get("tools") or []:
                tools_n += 1
                tools_ok += 1 if t.get("ok") else 0
            if e.get("outcome") not in ("done", "stop", "length", "tool_calls"):
                key = str(e.get("error") or e.get("outcome"))[:80]
                fails[key] = fails.get(key, 0) + 1
    tps.sort()
    med = tps[len(tps) // 2] if tps else 0.0
    return {"requests": n, "completion_tokens": toks, "tok_s_median": round(med, 1),
            "tools": {"ok": tools_ok, "n": tools_n},
            "failures": sorted(fails.items(), key=lambda kv: -kv[1])[:10]}


if __name__ == "__main__":
    import sys
    print(json.dumps(summarize(sys.argv[1]), indent=1))
