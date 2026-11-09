"""Does the engine's Windows priority class change decode speed?  A/B on the live engine, no restart.

The FAIE2 scheduled tasks (watchdog, GLM) carry Task Scheduler's default priority 7 = BELOW_NORMAL, and every brain
they start inherits it.  This flips the running engine's priority class between BELOW_NORMAL and HIGH, prompt by
prompt (alternating, the order flipped in the second run), so both conditions see the same mix of prompts and the
same cache state.  Every prompt is sent once only.  Two scenarios:

  idle    nothing else added
  loaded  --load N busy-loop processes at NORMAL priority (what a build, a game or a browser adds)

Two runs per scenario (measured twice).  The engine's original priority class is restored at the end unless --leave.

  python bench/priority_ab.py --pid 12808 --url http://127.0.0.1:8312/v1 --load 32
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

MORE = {
    "C": [
        "Write a Go function that reverses a singly linked list in place and explain each pointer move.",
        "اكتب فقرة قصيرة عن أهمية الوقت في حياة المسلم.",
        "A tank fills in 6 hours with pipe A and 9 hours with pipe B. With both open and a drain that empties it in 18 hours, how long to fill?",
        "Explain the CAP theorem with one concrete example for each trade-off.",
        "Write a PowerShell one-liner that lists the five processes using the most memory, with MB.",
        "Describe how TCP slow start and congestion avoidance work, briefly.",
    ],
    "D": [
        "Write a Rust function that counts word frequencies in a string and returns the top three.",
        "ما الفرق بين الفعل اللازم والفعل المتعدي؟ مع أمثلة.",
        "Prove that there are infinitely many prime numbers.",
        "Compare REST and gRPC for an internal service mesh in five bullet points.",
        "Write a haiku sequence (three haiku) about a desert at dawn.",
        "Write a C function that checks whether a string is a palindrome, ignoring case and spaces.",
    ],
}
PRIO = {"below": psutil.BELOW_NORMAL_PRIORITY_CLASS, "high": psutil.HIGH_PRIORITY_CLASS}
NAME = {v: k for k, v in PRIO.items()}
NAME.update({psutil.NORMAL_PRIORITY_CLASS: "normal", psutil.ABOVE_NORMAL_PRIORITY_CLASS: "above",
             psutil.IDLE_PRIORITY_CLASS: "idle", psutil.REALTIME_PRIORITY_CLASS: "realtime"})


def spin(stop):
    p = psutil.Process()
    p.nice(psutil.NORMAL_PRIORITY_CLASS)
    x = 0
    while not stop.is_set():
        for _ in range(100000):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF


def run_set(eng, url, model, prompts, first, max_tokens, sampler, tag):
    rows = []
    order = [first, "high" if first == "below" else "below"]
    for i, p in enumerate(prompts):
        cond = order[i % 2]
        eng.nice(PRIO[cond])
        time.sleep(0.5)
        r = chat(url, model, p, max_tokens, sampler)
        r.update(cond=cond, run=tag, i=i, prio_seen=NAME.get(eng.nice(), str(eng.nice())))
        rows.append(r)
        print(f"{tag} {i} {cond:5s} {r['tps']:7.2f} tok/s ({r['src']}) n={r['tokens']} ttft={r['ttft_s']}s", flush=True)
    return rows


def summary(rows):
    out = {}
    for run in sorted({r["run"] for r in rows}):
        for cond in ("below", "high"):
            v = [r["tps"] for r in rows if r["run"] == run and r["cond"] == cond]
            t = [r["ttft_s"] for r in rows if r["run"] == run and r["cond"] == cond]
            if v:
                out[f"{run} {cond}"] = {"median_tps": round(statistics.median(v), 2), "mean_tps": round(statistics.mean(v), 2),
                                        "median_ttft_s": round(statistics.median(t), 2), "n": len(v)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True, help="engine process (maya.exe)")
    ap.add_argument("--url", default="http://127.0.0.1:8312/v1")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--load", type=int, default=32, help="busy processes for the loaded scenario (0 = skip it)")
    ap.add_argument("--leave", choices=["original", "high", "below"], default="original")
    a = ap.parse_args()
    eng = psutil.Process(a.pid)
    original = eng.nice()
    print("engine", a.pid, eng.name(), "priority", NAME.get(original, original), flush=True)
    s = PowerSampler(); s.start()
    rows = []
    try:
        chat(a.url, a.model, "Say hello in one short sentence.", 16, s)
        rows += run_set(eng, a.url, a.model, SETS["A"], "below", a.max_tokens, s, "idle1")
        rows += run_set(eng, a.url, a.model, SETS["B"], "high", a.max_tokens, s, "idle2")
        if a.load:
            stop = mp.Event()
            procs = [mp.Process(target=spin, args=(stop,), daemon=True) for _ in range(a.load)]
            for p in procs:
                p.start()
            time.sleep(2)
            try:
                rows += run_set(eng, a.url, a.model, MORE["C"], "below", a.max_tokens, s, "loaded1")
                rows += run_set(eng, a.url, a.model, MORE["D"], "high", a.max_tokens, s, "loaded2")
            finally:
                stop.set()
                for p in procs:
                    p.join(5)
                    if p.is_alive():
                        p.terminate()
    finally:
        eng.nice(original if a.leave == "original" else PRIO[a.leave])
        s.stop_flag = True
        print("engine priority now", NAME.get(eng.nice(), eng.nice()), flush=True)
    summ = summary(rows)
    for k, v in summ.items():
        print(f"== {k:14s} median {v['median_tps']:6.2f} tok/s  mean {v['mean_tps']:6.2f}  ttft {v['median_ttft_s']} s  n={v['n']}")
    out = Path(__file__).parent / "runs" / f"priority_ab_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"pid": a.pid, "load": a.load, "max_tokens": a.max_tokens, "summary": summ, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
