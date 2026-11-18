"""Decode speed of the live engine as it runs (no priority changes): idle, then with --load busy NORMAL processes.

Two runs per scenario (measured twice), fresh prompts each run, every prompt sent once.  Records the engine's
priority class so the result says which Windows priority it was measured at.

  python bench/live_speed.py --load 32
"""
import argparse
import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).parent))
from engine_fresh import SETS, PowerSampler, chat  # noqa: E402
from priority_ab import MORE, NAME, spin  # noqa: E402


def run(url, model, prompts, max_tokens, sampler, tag, rows):
    for i, p in enumerate(prompts):
        r = chat(url, model, p, max_tokens, sampler)
        r.update(run=tag, i=i)
        rows.append(r)
        print(f"{tag} {i} {r['tps']:7.2f} tok/s n={r['tokens']} ttft={r['ttft_s']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8312/v1")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--load", type=int, default=32)
    a = ap.parse_args()
    eng = next(p for p in psutil.process_iter(["name"]) if p.info["name"] == "maya.exe")
    prio = NAME.get(eng.nice(), str(eng.nice()))
    print("engine", eng.pid, "priority", prio, flush=True)
    s = PowerSampler(); s.start()
    rows = []
    chat(a.url, a.model, "Say hello in one short sentence.", 16, s)
    run(a.url, a.model, SETS["A"], a.max_tokens, s, "idle1", rows)
    run(a.url, a.model, SETS["B"], a.max_tokens, s, "idle2", rows)
    stop = mp.Event()
    procs = [mp.Process(target=spin, args=(stop,), daemon=True) for _ in range(a.load)]
    for p in procs:
        p.start()
    time.sleep(2)
    try:
        run(a.url, a.model, MORE["C"], a.max_tokens, s, "loaded1", rows)
        run(a.url, a.model, MORE["D"], a.max_tokens, s, "loaded2", rows)
    finally:
        stop.set()
        for p in procs:
            p.join(5)
            if p.is_alive():
                p.terminate()
        s.stop_flag = True
    summ = {}
    for tag in ("idle1", "idle2", "loaded1", "loaded2"):
        v = [r["tps"] for r in rows if r["run"] == tag]
        t = [r["ttft_s"] for r in rows if r["run"] == tag]
        summ[tag] = {"median_tps": round(statistics.median(v), 2), "median_ttft_s": round(statistics.median(t), 2), "n": len(v)}
        print(f"== {tag:8s} median {summ[tag]['median_tps']:6.2f} tok/s  ttft {summ[tag]['median_ttft_s']} s  n={len(v)}")
    out = Path(__file__).parent / "runs" / f"live_speed_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"pid": eng.pid, "priority": prio, "load": a.load, "summary": summ, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
