"""faie_indexer gate: C++ indexer index-SETS exact vs np_indexer (S=132)."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import get_tensor_raw, load_tensor
from mla_gate import np_indexer

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()


def main():
    np.random.seed(13)
    P = "blk.19."
    W = {
        "wqb": load_tensor(P + "indexer.attn_q_b.weight", False),
        "wk": load_tensor(P + "indexer.attn_k.weight", False),
        "knw": load_tensor(P + "indexer.k_norm.weight", False),
        "knb": load_tensor(P + "indexer.k_norm.bias", False),
        "proj": load_tensor(P + "indexer.proj.weight", False),
        "ape": load_tensor(P + "indexer_compressor_ape.weight", False),
        "gate": load_tensor(P + "indexer_compressor_gate.weight", False),
    }
    S = 132
    hs = np.random.randn(1, S, 4096).astype(np.float32)
    qr = np.random.randn(1, S, 1536).astype(np.float32)
    for short, full in (("wqb", "indexer.attn_q_b"), ("wk", "indexer.attn_k"),
                        ("gate", "indexer_compressor_gate")):
        raw, _, _ = get_tensor_raw(f"{P}{full}.weight")
        with open(os.path.join(HERE, f"_ix_{short}.bin"), "wb") as f:
            f.write(raw)
    np.save(os.path.join(HERE, "_ix_hs.npy"), np.ascontiguousarray(hs[0]))
    np.save(os.path.join(HERE, "_ix_qr.npy"), np.ascontiguousarray(qr[0]))
    for n_ in ("knw", "knb", "proj", "ape"):
        np.save(os.path.join(HERE, f"_ix_{n_}.npy"), np.ascontiguousarray(W[n_]))
    exe = os.path.join(HERE, "faie_indexer_test.exe")
    if not os.path.exists(exe):
        raise SystemExit("build faie_indexer_test.exe first")
    allok = True
    for topk in (2048, 16):
        exp = np_indexer(hs, qr, W, topk)[0]
        outp = os.path.join(HERE, "_ix_sel.npy")
        args = [os.path.join(HERE, f"_ix_{n}.npy") for n in ("hs", "qr")] + \
               [os.path.join(HERE, "_ix_wqb.bin"), os.path.join(HERE, "_ix_wk.bin")] + \
               [os.path.join(HERE, f"_ix_{n}.npy") for n in ("knw", "knb")] + \
               [os.path.join(HERE, "_ix_gate.bin")] + \
               [os.path.join(HERE, f"_ix_{n}.npy") for n in ("proj", "ape")] + \
               [str(S), str(topk), outp]
        r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=600)
        print(f"topk={topk}:", r.stdout.strip())
        if r.returncode != 0:
            print(r.stderr[-2000:])
            raise SystemExit("faie_indexer_test.exe failed")
        got = np.load(outp)
        setok, firstbad = True, -1
        for sqi in range(S):
            if set(got[sqi].tolist()) - {-1} != set(exp[sqi].tolist()) - {-1}:
                setok, firstbad = False, sqi
                break
        print(f"  sets exact={setok}" + ("" if setok else f" (first bad query {firstbad})"))
        allok = allok and setok
    if not os.environ.get("IX_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_ix_*")):
            os.remove(f)
    print("GATE:", "PASS — C++ indexer sets exact" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
