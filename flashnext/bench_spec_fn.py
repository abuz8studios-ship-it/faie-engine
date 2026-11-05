"""FAIE2-FN decode speed by task category: plain greedy decode on the cards (fn_decode) vs lossless speculative
decoding with prompt lookup (spec_fn.py), each `runs` times on one load. Every speculative run's tokens are compared
with the plain run's (md5 of the token ids): speculation that changed a single token would show here.
usage: bench_spec_fn.py [runs] [max_new] [out.json] [category ...]"""

import hashlib
import json
import sys
import time

sys.path.insert(0, r"E:\ABU\FAIE2\flashnext")
sys.path.insert(0, r"E:\ABU\FAIE2\serve")
from fn import FN, SH1  # noqa: E402
from faie2_tok import QwenTokenizer  # noqa: E402
from spec_fn import Speculator  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

from bench_prompts import CATEGORIES  # noqa: E402

runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 700
out_json = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
cats = sys.argv[4:] or list(CATEGORIES)
tok = QwenTokenizer(SH1)
stops = (tok.eos, tok.im_end)
fn = FN()
fn.load(max_ctx=8192)
fn.snapshot_alloc(1)
spec = Speculator(fn, 0, stops)
md5 = lambda t: hashlib.md5(bytes(str(list(t)), "ascii")).hexdigest()[:12]  # noqa: E731


def cut(toks):
    for i, t in enumerate(toks):
        if t in stops:
            return toks[:i + 1]
    return toks


res = {"max_new": max_new, "runs": runs, "categories": {}}
for cat in cats:
    ids = tok.encode(tok.render([{"role": "user", "content": CATEGORIES[cat]}], add_generation_prompt=True,
                                enable_thinking=False))
    rows = []
    for r in range(runs):
        for mode in ("plain", "spec"):
            fn.reset()
            fn.prefill(ids[:-1])
            t0 = time.perf_counter()
            if mode == "plain":
                toks, _ = fn.decode(ids[-1], max_new, stops)
                toks, st = cut(toks), {}
            else:
                toks, _, st = spec.generate(ids[:-1], ids[-1], max_new)
            dt = time.perf_counter() - t0
            row = {"run": r + 1, "mode": mode, "tokens": len(toks), "seconds": round(dt, 4), "tok_s": round(len(toks) / dt, 1),
                   "md5": md5(toks)}
            if st:
                row.update({"guess_steps": st["guess_steps"], "guessed": st["guessed"], "accepted": st["accepted"],
                            "rollbacks": st["rollbacks"], "plain_tokens": st["decode_tokens"],
                            "tokens_per_guess_step": round((st["accepted"] + st["guess_steps"]) / max(st["guess_steps"], 1), 2),
                            "s_guess": round(st["t_guess"], 3), "s_plain": round(st["t_decode"], 3), "s_snapshot": round(st["t_snap"], 3)})
            rows.append(row)
            print(f"{cat:15s} run {r + 1} {mode:5s}: {len(toks)} tok in {dt:.3f} s = {len(toks) / dt:6.1f} tok/s  md5 {row['md5']}"
                  + (f"  guess steps {st['guess_steps']}, accepted {st['accepted']}/{st['guessed']}, rollbacks "
                     f"{st['rollbacks']}, plain-decoded {st['decode_tokens']}" if st else ""), flush=True)
    same = len({x["md5"] for x in rows}) == 1
    print(f"{cat:15s} tokens identical across plain and speculative runs: {same}", flush=True)
    res["categories"][cat] = {"prompt_tokens": len(ids), "rows": rows, "same_tokens": same,
                              "text": tok.decode(toks)}
if out_json:
    json.dump(res, open(out_json, "w"), indent=1)
