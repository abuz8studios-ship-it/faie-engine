"""FAIE2-FN decode speed, both ways the engine can decode, on one load and the same prompt:
  host   one fn_forward per token (the host reads each argmax and sends it back)
  chain  fn_decode: the cards feed each argmax back themselves, the host only collects tokens
Prints tok/s, per-token time percentiles, and whether both produced the same tokens.
usage: bench_decode_fn.py [n_decode] [runs] [out.json]"""

import hashlib
import json
import sys
import time

import numpy as np

sys.path.insert(0, r"E:\ABU\FAIE2\flashnext")
sys.path.insert(0, r"E:\ABU\FAIE2\serve")
from fn import FN, SH1  # noqa: E402
from faie2_tok import QwenTokenizer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
n_dec = int(sys.argv[1]) if len(sys.argv) > 1 else 160
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
out_json = sys.argv[3] if len(sys.argv) > 3 else None
tok = QwenTokenizer(SH1)
msgs = [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, with a short explanation."}]
ids = tok.encode(tok.render(msgs, add_generation_prompt=True, enable_thinking=False))
stops = (tok.eos, tok.im_end)
fn = FN()
fn.load(max_ctx=8192)
print(f"split {fn.d.fn_split()}, GPU0 {fn.d.fn_dev_gb(0):.1f} GB, GPU1 {fn.d.fn_dev_gb(1):.1f} GB, prompt {len(ids)} tokens", flush=True)


def prefill():
    fn.reset()
    for p in range(0, len(ids), 8):
        am = fn.forward(ids[p:p + 8])
    return int(am[-1])


def host_loop():
    nxt = prefill()
    out, stamps = [nxt], []
    t0 = time.perf_counter()
    for _ in range(n_dec - 1):
        nxt = int(fn.forward([nxt])[0])
        stamps.append(time.perf_counter())
        out.append(nxt)
        if nxt in stops:
            break
    return out, t0, stamps


def chain():
    first = prefill()
    stamps = []
    t0 = time.perf_counter()
    toks, consumed = fn.decode(first, n_dec - 1, stops, on_token=lambda i, k: stamps.append(time.perf_counter()))
    for i, t in enumerate(toks):   # after a stop token comes the queued forward's guess past it
        if t in stops:
            toks = toks[:i + 1]
            stamps.append(time.perf_counter())
            break
    return [first] + toks, t0, stamps


offs = fn.clock_offsets()
res = {"prompt_tokens": len(ids), "n_decode": n_dec, "runs": [], "clock_offset_gpu1_minus_gpu0_ns": int(offs[1] - offs[0])}
print(f"card timer offset (GPU1 - GPU0, host-measured): {(offs[1] - offs[0]) / 1e3:.2f} us", flush=True)


def breakdown():
    """Median per-token split of the last decoded forwards, from the kernels' own timestamps (us)."""
    t = fn.stamps(64, offs)
    t = t[t[:, 1] > 0]
    g0 = (t[:-1, 2] - t[:-1, 1]) / 1e3          # GPU0: token in -> residual stream in the mailbox
    hop = (t[:-1, 3] - t[:-1, 2]) / 1e3         # mailbox -> GPU1 has it
    g1 = (t[:-1, 4] - t[:-1, 3]) / 1e3          # GPU1: residual in -> argmax in the ring
    back = (t[1:, 1] - t[:-1, 4]) / 1e3         # argmax in the ring -> next forward's GPU0 has its token
    per = (t[1:, 1] - t[:-1, 1]) / 1e3
    med = lambda x: round(float(np.median(x)), 2)  # noqa: E731
    p90 = lambda x: round(float(np.percentile(x, 90)), 2)  # noqa: E731
    return {"gpu0_us": med(g0), "gpu1_us": med(g1), "both_handoffs_us": med(per - g0 - g1),
            "hop_gpu0_to_gpu1_us": med(hop), "argmax_to_next_gpu0_us": med(back), "token_us": med(per),
            "gpu0_p90_us": p90(g0), "gpu1_p90_us": p90(g1),
            "gpu0_tail_us_per_token": round(float(np.mean(g0) - np.median(g0)), 2),
            "gpu1_tail_us_per_token": round(float(np.mean(g1) - np.median(g1)), 2), "rows": int(len(per))}


texts = {}
for r in range(runs):
    for name, f in (("host", host_loop), ("chain", chain)):
        out, t0, st = f()
        n = len(out) - 1
        dt = st[-1] - t0
        gaps = np.diff([t0] + st) * 1e3
        md5 = hashlib.md5(np.array(out, np.int32).tobytes()).hexdigest()[:12]
        texts.setdefault(name, md5)
        row = {"run": r + 1, "mode": name, "tokens": n, "seconds": round(dt, 4), "tok_s": round(n / dt, 1),
               "ms_p50": round(float(np.percentile(gaps, 50)), 3), "ms_p10": round(float(np.percentile(gaps, 10)), 3),
               "ms_p90": round(float(np.percentile(gaps, 90)), 3), "md5": md5, "split_us": breakdown()}
        res["runs"].append(row)
        print(f"run {r + 1} {name:5s}: {n} tok in {dt * 1e3:.0f} ms = {n / dt:.1f} tok/s; per token p10 {row['ms_p10']:.3f} "
              f"p50 {row['ms_p50']:.3f} p90 {row['ms_p90']:.3f} ms; tokens md5 {md5}", flush=True)
        print(f"          per token (median us): {row['split_us']}", flush=True)
same = len({r["md5"] for r in res["runs"]}) == 1
res["same_tokens"] = same
print("tokens identical across modes and runs:", same)
print(repr(tok.decode(out)))
if out_json:
    json.dump(res, open(out_json, "w"), indent=1)
