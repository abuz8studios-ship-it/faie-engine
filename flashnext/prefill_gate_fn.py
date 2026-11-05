"""PREFILL GATE + bench for fn_prefill (pipelined prefill across the two cards) and the recurrent-state snapshots.

  python flashnext/prefill_gate_fn.py [n_tokens 1024] [rounds 5]

Gate (bit for bit, every comparison exact; float32 logits compared as raw bits):
  1. reference: the prompt one token per forward (nt = 1): argmax at every position, logits of the last
  2. 8-token forwards (the current prefill): same argmax everywhere, same last logits
  3. fn_prefill with all outputs (head on every block): same argmax everywhere, same last logits
  4. fn_prefill with only the last logits (head on the last block only): same last logits
  5. fn_prefill of n-1 tokens, then the last token as a 1-token forward, then 32 greedy tokens: same logits / tokens
     as the reference continuation
  6. snapshots: prefill half, save, prefill other tokens, load, prefill the rest: same last logits as the reference
Bench (same process, same DLL, alternated): 8-token forward() blocks vs fn_prefill without outputs, `rounds` each,
median tok/s of each. 480 tok/s is the 8-token figure measured before on 1,024 tokens (prefill_fn.py).
"""

import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "serve"))
from fn import FN, SH1  # noqa: E402
from fn_tok import QwenTokenizer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
N_DEC = 32
BASELINE = 480.0


def prompt_ids(tok, n):
    """n tokens of a real chat prompt: DESIGN.md as the user message (repeated if short), cut at n."""
    src = os.path.join(HERE, "..", "DESIGN.md")
    text = open(src, encoding="utf-8").read() if os.path.exists(src) else "The quick brown fox jumps over the lazy dog. " * 400
    ids = []
    while len(ids) < n:
        ids = tok.encode(tok.render([{"role": "user", "content": text}], enable_thinking=False))
        text += "\n" + text
    return ids[:n]


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def same(a, b):
    return np.array_equal(bits(a), bits(b))


def decode(fn, first, n):
    out, t = [], first
    for _ in range(n):
        t = int(fn.forward([t])[0])
        out.append(t)
    return out


def main():
    tok = QwenTokenizer(SH1)
    ids = np.array(prompt_ids(tok, N), np.int32)
    fn = FN()
    if not fn.has_prefill or not fn.has_snapshots:
        sys.exit("this faie2fn.dll has no fn_prefill / fn_snapshot_*: rebuild it from the current engine/faie2fn.cu")
    t0 = time.time()
    fn.load(max_ctx=max(8192, N + 256))
    fn.snapshot_alloc(1)
    mt = fn.max_tokens()
    print(f"loaded in {time.time() - t0:.0f} s; split {fn.d.fn_split()}, GPU0 {fn.d.fn_dev_gb(0):.1f} GB, "
          f"GPU1 {fn.d.fn_dev_gb(1):.1f} GB; prompt {N} tokens, {mt} per block", flush=True)
    results = []

    def gate(name, ok, detail=""):
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}", flush=True)

    # 1. reference: token by token
    fn.reset()
    ref_am = np.zeros(N, np.int32)
    for i in range(N - 1):
        ref_am[i] = fn.forward(ids[i:i + 1])[0]
    a, lg = fn.forward(ids[N - 1:N], logits=True)
    ref_am[N - 1], ref_lg = a[0], lg[0].copy()
    ref_cont = decode(fn, int(ref_am[-1]), N_DEC)

    # 2. 8-token forwards
    fn.reset()
    am8 = np.zeros(N, np.int32)
    for p in range(0, N, mt):
        last = p + mt >= N
        if last:
            a, lg = fn.forward(ids[p:p + mt], logits=True)
            lg8 = lg[-1].copy()
        else:
            a = fn.forward(ids[p:p + mt])
        am8[p:p + len(a)] = a
    gate("8-token forwards == token by token (argmax at every position)", np.array_equal(am8, ref_am))
    gate("8-token forwards == token by token (last logits, bits)", same(lg8, ref_lg))

    # 3. fn_prefill, every output
    fn.reset()
    am_pp, lg_pp = fn.prefill(ids, argmax_all=True, logits_last=True)
    gate("fn_prefill (head on every block) == token by token (argmax everywhere)", np.array_equal(am_pp, ref_am),
         "" if np.array_equal(am_pp, ref_am) else f"first difference at {int(np.argmax(am_pp != ref_am))}")
    gate("fn_prefill (head on every block) == token by token (last logits)", same(lg_pp, ref_lg))
    cont = decode(fn, int(am_pp[-1]), N_DEC)
    gate(f"fn_prefill then {N_DEC} greedy tokens == reference continuation", cont == ref_cont)

    # 4. fn_prefill, last logits only
    fn.reset()
    _, lg_last = fn.prefill(ids, logits_last=True)
    gate("fn_prefill (head on the last block only) == token by token (last logits)", same(lg_last, ref_lg))

    # 5. the server's path: prefill n-1 without outputs, the last token as the first decode forward
    fn.reset()
    fn.prefill(ids[:-1])
    a, lg = fn.forward(ids[-1:], logits=True)
    gate("fn_prefill(n-1) + 1-token forward == token by token (last logits)", same(lg[0], ref_lg))
    gate(f"... then {N_DEC} greedy tokens == reference continuation", decode(fn, int(a[0]), N_DEC) == ref_cont)

    # 6. snapshots
    h = N // 2 + 3   # not a multiple of the block size or of the indexer's 4-token blocks
    fn.reset()
    fn.prefill(ids[:h])
    fn.snapshot_save(0)
    other = ids[h:][::-1].copy()                 # different tokens at the same positions
    fn.prefill(other[:min(len(other), 200)])
    decode(fn, int(other[0]), 8)
    fn.snapshot_load(0)
    np_loaded = fn.n_past()
    _, lg_s = fn.prefill(ids[h:], logits_last=True)
    gate("snapshot load + prefill rest == token by token (last logits)", np_loaded == h and same(lg_s, ref_lg),
         "" if np_loaded == h else f"n_past after load {np_loaded} != {h}")

    # bench
    print(f"bench: {N} tokens, {ROUNDS} rounds, alternated", flush=True)
    t8, tpp = [], []
    for r in range(ROUNDS):
        fn.reset()
        t0 = time.perf_counter()
        for p in range(0, N, mt):
            fn.forward(ids[p:p + mt])
        t8.append(N / (time.perf_counter() - t0))
        fn.reset()
        t0 = time.perf_counter()
        fn.prefill(ids)
        tpp.append(N / (time.perf_counter() - t0))
        print(f"  round {r + 1}: 8-token forwards {t8[-1]:.0f} tok/s, fn_prefill {tpp[-1]:.0f} tok/s", flush=True)
    m8, mpp = statistics.median(t8), statistics.median(tpp)
    print(f"median: 8-token forwards {m8:.0f} tok/s, fn_prefill {mpp:.0f} tok/s ({mpp / m8:.2f}x); "
          f"vs the 480 tok/s figure: {mpp / BASELINE:.2f}x")
    print("PREFILL GATE PASS" if all(results) else "PREFILL GATE FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
