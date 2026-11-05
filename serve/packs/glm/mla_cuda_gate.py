"""S1-CUDA-3a gate: GPU MLA sparse-attention core vs numpy, real blk.19.

Numpy precomputes (proven slice-5 math, verbatim): q/k/v projections +
norms, indexer top-k selection (K=16 override = real competition).
Kernel runs masked softmax attention + o_proj on GPU.
Gate: allclose 1e-4 + kernel ms reported. MLA_S env sets S (default 32).
"""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from mla_gate import np_indexer, np_mla

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
S_LEN = int(os.environ.get("MLA_S", "32"))
NH, HD = 64, 256


def main():
    np.random.seed(13)
    P = "blk.19."
    W = {
        "qa": load_tensor(P + "attn_q_a.weight"),
        "qan": load_tensor(P + "attn_q_a_norm.weight"),
        "qb": load_tensor(P + "attn_q_b.weight"),
        "kva": load_tensor(P + "attn_kv_a_mqa.weight"),
        "kan": load_tensor(P + "attn_kv_a_norm.weight"),
        "kb": load_tensor(P + "attn_k_b.weight"),
        "vb": load_tensor(P + "attn_v_b.weight"),
        "o": load_tensor(P + "attn_output.weight"),
        "wqb": load_tensor(P + "indexer.attn_q_b.weight"),
        "wk": load_tensor(P + "indexer.attn_k.weight"),
        "knw": load_tensor(P + "indexer.k_norm.weight"),
        "knb": load_tensor(P + "indexer.k_norm.bias"),
        "proj": load_tensor(P + "indexer.proj.weight"),
        "ape": load_tensor(P + "indexer_compressor_ape.weight"),
        "gate": load_tensor(P + "indexer_compressor_gate.weight"),
    }
    S = S_LEN
    hs = np.random.randn(1, S, 4096).astype(np.float32)
    # precompute: VERBATIM from np_mla (mla_gate.py) + np_indexer for sel
    qr = hs @ W["qa"].T
    qr = qr / np.sqrt((qr ** 2).mean(-1, keepdims=True) + 1e-5) * W["qan"]
    q = (qr @ W["qb"].T).reshape(1, S, NH, HD).transpose(0, 2, 1, 3)
    kv = hs @ W["kva"].T
    kv = kv / np.sqrt((kv ** 2).mean(-1, keepdims=True) + 1e-5) * W["kan"]
    k = np.einsum("bsv,hvd->bshd", kv, W["kb"]).transpose(0, 2, 1, 3)
    v = np.einsum("bsv,hdv->bshd", kv, W["vb"]).transpose(0, 2, 1, 3)
    ni = np_indexer(hs, qr, W, 16)
    exp = np_mla(hs, W, ni)
    np.save(os.path.join(HERE, "_mc_q.npy"), np.ascontiguousarray(q[0]))
    np.save(os.path.join(HERE, "_mc_k.npy"), np.ascontiguousarray(k[0]))
    np.save(os.path.join(HERE, "_mc_v.npy"), np.ascontiguousarray(v[0]))
    np.save(os.path.join(HERE, "_mc_sel.npy"), np.ascontiguousarray(ni[0]))
    np.save(os.path.join(HERE, "_mc_oproj.npy"), np.ascontiguousarray(W["o"]))
    exe = os.path.join(HERE, "mla_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build mla_cuda.exe first (build_glm_cuda.ps1 mla_cuda)")
    outp = os.path.join(HERE, "_mc_out.npy")
    args = [os.path.join(HERE, f"_mc_{n}.npy") for n in ("q", "k", "v", "sel", "oproj")]
    r = subprocess.run([exe] + args + [str(S), outp], capture_output=True, text=True, timeout=300)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("mla_cuda.exe failed")
    got = np.load(outp)
    d = np.abs(got - exp.reshape(S, -1)).max()
    ok = bool(d < 1e-4)
    print(f"GPU vs numpy: max|d|={d:.2e} (bar 1e-4) out std={got.std():.5f} expstd={exp.std():.5f}")
    if not os.environ.get("MLA_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_mc_*")):
            os.remove(f)
    print("GATE:", "PASS — GPU MLA matches numpy on real weights" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
