"""FAIE2-FN on one GPU (one-card mode): routed experts that fit stay in VRAM, the rest are read from pinned RAM.

bench (default): the bench_fn.py prompt, greedy, n_decode tokens; the text is compared with the two-card baseline
  (flashnext/bf/base_bench.txt); prints decode tok/s, expert placement and the share of routed-expert reads that hit VRAM.
--collect OUT.npy: run a mixed prompt set (code, prose, chat, Arabic, JSON tools, math) and save how often each expert
  was routed ([48, 512] int32), for --profile on the next load.
usage: one_card_fn.py [n_decode] [--profile P.npy] [--collect OUT.npy] [--reserve GB] [--cap GB] [--ctx N]
The GPU comes from FN_ONE_CARD (index in PCI bus order or UUID, default 0); the other GPU is never opened."""

import argparse
import os
import sys
import time

os.environ.setdefault("FN_ONE_CARD", "0")
import numpy as np  # noqa: E402

sys.path.insert(0, r"E:\ABU\FAIE2\flashnext")
sys.path.insert(0, r"E:\ABU\FAIE2\serve")
from fn import FN, SH1  # noqa: E402
from faie2_tok import QwenTokenizer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("n_decode", nargs="?", type=int, default=160)
ap.add_argument("--profile")
ap.add_argument("--collect")
ap.add_argument("--reserve", type=float, default=1.5)
ap.add_argument("--cap", type=float, default=-1.0)
ap.add_argument("--ctx", type=int, default=8192)
a = ap.parse_args()

BENCH = "Write a Python function that checks whether a string is a palindrome, with a short explanation."
MIX = [
    "Explain how a hash map handles collisions, then give a short Rust example using std::collections::HashMap.",
    "Write a SQL query that returns the top 5 customers by total order value in 2025, with a brief explanation.",
    "اكتب فقرة قصيرة عن تاريخ مدينة بغداد في العصر العباسي.",
    "Plan a three-day trip to Kyoto for someone who likes temples, food and quiet walks.",
    "Solve: a train leaves at 9:40 and travels 210 km at 84 km/h. When does it arrive? Show the steps.",
    'Return only JSON: call the tool get_weather with {"city": "Amman", "unit": "celsius"} and explain nothing.',
    "Write a short, warm email declining a meeting invitation and proposing next Tuesday instead.",
    "Summarize the causes of the 2008 financial crisis in five bullet points.",
    "Write a bash script that finds the ten largest files under the current directory.",
    "Translate to French: The engine keeps every weight in its original format and computes in fp32.",
]


def baseline_text():
    p = r"E:\ABU\FAIE2\flashnext\bf\base_bench.txt"
    if not os.path.exists(p):
        return None
    lines = [ln.rstrip("\n") for ln in open(p, encoding="utf-8") if ln.startswith("'")]
    return lines[-1] if lines else None


def gen(fn, tok, text, n_dec):
    ids = tok.encode(tok.render([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False))
    fn.reset()
    t0 = time.perf_counter()
    for p in range(0, len(ids), 8):
        am = fn.forward(ids[p:p + 8])
    t_pf = time.perf_counter() - t0
    nxt = int(am[-1])
    out = [nxt]
    t0 = time.perf_counter()
    for _ in range(n_dec - 1):
        nxt = int(fn.forward([nxt])[0])
        out.append(nxt)
        if nxt in (tok.eos, tok.im_end):
            break
    t_dec = time.perf_counter() - t0
    return ids, out, t_pf, t_dec


tok = QwenTokenizer(SH1)
fn = FN()
if not fn.has_one_card:
    sys.exit("this faie2fn.dll has no one-card mode")
prof = np.load(a.profile) if a.profile else None
fn.expert_config(prof, a.reserve, a.cap)
t0 = time.perf_counter()
fn.load(max_ctx=a.ctx)
xi = fn.expert_info()
print(f"GPU {os.environ['FN_ONE_CARD']}: loaded in {time.perf_counter() - t0:.0f} s, one-card {xi['one_card']}, "
      f"GPU0 {fn.d.fn_dev_gb(0):.1f} GB allocated; experts in VRAM {xi['resident']}/{xi['of']} ({xi['resident_gb']:.1f} GB, "
      f"budget {xi['budget_gb']:.1f} GB), in pinned RAM {xi['host_gb']:.1f} GB; profile {'yes' if prof is not None else 'none'}",
      flush=True)
res = fn.expert_resident().astype(np.int64)

if a.collect:
    fn.route_stats(True)
    tot_tok = 0
    for i, text in enumerate(MIX):
        ids, out, t_pf, t_dec = gen(fn, tok, text, a.n_decode)
        tot_tok += len(ids) + len(out) - 1
        print(f"  prompt {i}: {len(ids)} + {len(out) - 1} tokens, decode {(len(out) - 1) / t_dec:.1f} tok/s", flush=True)
    c = fn.route_counts()
    fn.route_stats(False)
    np.save(a.collect, c)
    print(f"saved routing counts of {tot_tok} tokens to {a.collect}; hit rate of this load's placement "
          f"{(c * res).sum() / c.sum():.3f}")
    sys.exit(0)

fn.route_stats(True)
ids, out, t_pf, t_dec = gen(fn, tok, BENCH, 1)  # warm-up: graph capture
ids, out, t_pf, t_dec = gen(fn, tok, BENCH, a.n_decode)
c = fn.route_counts()
fn.route_stats(False)
ids2, out2, t_pf2, t_dec2 = gen(fn, tok, BENCH, a.n_decode)  # again without the counting kernel (graph unchanged math)
text = repr(tok.decode(out2))
print(f"prefill {len(ids)} tok in {t_pf2 * 1000:.0f} ms ({len(ids) / t_pf2:.0f} tok/s); decode {len(out2) - 1} tok in "
      f"{t_dec2 * 1000:.0f} ms ({(len(out2) - 1) / t_dec2:.1f} tok/s, last forward {fn.d.fn_last_ms():.2f} ms)")
print(f"routed-expert reads served from VRAM: {(c * res).sum() / c.sum():.3f} of {c.sum()} (counted run)")
print(f"same tokens with and without counting: {out == out2}")
print(text)
base = baseline_text()
if base is not None:
    print("TEXT vs two-card baseline:", "IDENTICAL" if text == base else "DIFFERENT")
