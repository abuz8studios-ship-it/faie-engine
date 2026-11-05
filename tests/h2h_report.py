"""Head-to-head report (2026-10-28): reads the result files written by h2h_chain.cmd and prints the tables.

  python h2h_report.py
Nothing is averaged away: each round is printed, and the mean across the two rounds is added beside it.
"""

import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
CATS = ["code", "math", "logic", "structured", "arabic", "debug", "science", "plan"]


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def per_round(res, engine):
    """tok/s per category for one round, and the round's aggregate."""
    rows = {}
    for r in res["runs"]:
        if engine == "llama":
            tok_s = r["decode_tok_s"]
        else:
            tok_s = r["decode_tok_s"]
        rows[r["name"]] = tok_s
    return rows, res["aggregate_tok_s"]


def main():
    out = []
    for engine, tag in (("llama", "llama"), ("faie2", "faie2")):
        rounds = []
        for rnd in (1, 2):
            res = load(f"load_result_{tag}_h2h_r{rnd}.json")
            if res is None:
                rounds.append(None)
                continue
            rounds.append(per_round(res, engine))
        out.append((engine, rounds))

    print("## Load test: thinking on, 8 tasks, 2,048 tokens, GPU0 alone, same Q6_K + Q8_0 files\n")
    print(f"{'task':<11} {'llama r1':>9} {'llama r2':>9} {'llama mean':>11} {'FAIE2 r1':>9} {'FAIE2 r2':>9} {'FAIE2 mean':>11} {'ratio':>7}")
    llama_rounds, faie2_rounds = out[0][1], out[1][1]
    for cat in CATS:
        lv = [r[0].get(cat) for r in llama_rounds if r]
        fv = [r[0].get(cat) for r in faie2_rounds if r]
        if not lv or not fv or None in lv or None in fv:
            print(f"{cat:<11} (missing)")
            continue
        lm, fm = sum(lv) / len(lv), sum(fv) / len(fv)
        print(f"{cat:<11} {lv[0]:>9.1f} {lv[1] if len(lv) > 1 else float('nan'):>9.1f} {lm:>11.1f} "
              f"{fv[0]:>9.1f} {fv[1] if len(fv) > 1 else float('nan'):>9.1f} {fm:>11.1f} {fm / lm:>6.2f}x")
    la = [r[1] for r in llama_rounds if r]
    fa = [r[1] for r in faie2_rounds if r]
    if la and fa:
        print(f"{'AGGREGATE':<11} {la[0]:>9.1f} {la[1] if len(la) > 1 else float('nan'):>9.1f} {sum(la) / len(la):>11.1f} "
              f"{fa[0]:>9.1f} {fa[1] if len(fa) > 1 else float('nan'):>9.1f} {sum(fa) / len(fa):>11.1f} "
              f"{(sum(fa) / len(fa)) / (sum(la) / len(la)):>6.2f}x")

    print("\n## GPU0 under load (median of busy samples)\n")
    for engine, tag in (("llama", "llama"), ("faie2", "faie2")):
        for rnd in (1, 2):
            res = load(f"load_result_{tag}_h2h_r{rnd}.json")
            if res and res.get("gpu"):
                g = res["gpu"]
                print(f"{engine} r{rnd}: SM {g['sm_mhz']['median']:.0f} MHz, power {g['power_w']['median']:.0f} W, "
                      f"temp {g['temp_c']['median']:.0f} C, util {g['util_pct']['median']:.0f}%")

    print("\n## Concurrency: N simultaneous requests, 256 tokens each, two runs\n")
    print(f"{'engine':<8} {'run':>4} {'N':>3} {'wall s':>8} {'aggregate tok/s':>16} {'latency median s':>17} {'latency max s':>14}")
    for engine, fname in (("FAIE2", "conc_faie2.json"), ("llama", "conc_llama.json")):
        res = load(fname)
        if res is None:
            print(f"{engine:<8} (not run)")
            continue
        for r in res["runs"]:
            print(f"{engine:<8} {r['run']:>4} {r['n']:>3} {r['wall_s']:>8.2f} {r['aggregate_tok_s']:>16.1f} "
                  f"{r['latency_s_median']:>17.2f} {r['latency_s_max']:>14.2f}")


if __name__ == "__main__":
    main()
