"""Batch-size invariance of faie2fn.dll, the basis of lossless speculative decoding: the logits of a position must not
depend on how many tokens shared its forward. Feeds the same 72 tokens (bench prompt + greedy continuation) in blocks
of 1, 2, 3, ..., 8, 1, 2, ... and again one token per forward, recording the logits of every position.
record: bitcmp_nt_fn.py record <out.npz> [dll]       compare: bitcmp_nt_fn.py compare <a.npz> <b.npz>
A recording also reports whether its two schedules agree bit for bit."""

import sys

import numpy as np

sys.path.insert(0, r"E:\ABU\FAIE2\flashnext")
sys.path.insert(0, r"E:\ABU\FAIE2\serve")
sys.stdout.reconfigure(encoding="utf-8")


def record(out, dll):
    from fn import FN, SH1, DLL
    from faie2_tok import QwenTokenizer
    tok = QwenTokenizer(SH1)
    msgs = [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, with a short explanation."}]
    ids = tok.encode(tok.render(msgs, add_generation_prompt=True, enable_thinking=False))
    fn = FN(dll or DLL)
    fn.load(max_ctx=4096)
    fn.prefill(ids[:-1])
    toks, _ = fn.decode(ids[-1], 72 - len(ids) + 1)
    seq = ids + toks[:72 - len(ids)]
    lg = {}
    for name, sizes in (("mixed", [1, 2, 3, 4, 5, 6, 7, 8]), ("single", [1])):
        fn.reset()
        rows, p, i = [], 0, 0
        while p < len(seq):
            nt = min(sizes[i % len(sizes)], len(seq) - p)
            _, l = fn.forward(seq[p:p + nt], logits=True)
            rows.append(l)
            p += nt
            i += 1
        lg[name] = np.concatenate(rows)
    same = (lg["mixed"].view(np.uint32) == lg["single"].view(np.uint32)).all()
    np.savez(out, mixed=lg["mixed"], single=lg["single"], tokens=np.array(seq, np.int32))
    print(f"recorded {len(seq)} positions to {out}; blocks of 1..8 vs one token per forward: "
          f"{'BIT-IDENTICAL' if same else 'DIFFERENT (max abs ' + str(np.abs(lg['mixed'] - lg['single']).max()) + ')'}")


def compare(a, b):
    A, B = np.load(a), np.load(b)
    ok = True
    for k in ("tokens", "mixed", "single"):
        eq = (A[k].view(np.uint32) == B[k].view(np.uint32)).all() if A[k].dtype == np.float32 else (A[k] == B[k]).all()
        print(f"{k}: {'bit-identical' if eq else 'DIFFERENT'} {A[k].shape}")
        ok &= bool(eq)
    print("BIT-IDENTICAL" if ok else "DIFFERENT")


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        compare(sys.argv[2], sys.argv[3])
