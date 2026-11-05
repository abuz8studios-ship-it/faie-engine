"""S1-CUDA-1 gate: GPU router vs CPU replica on real blk.4 weights.

Dumps W/B/hs .npy (same seed as slice 3), runs router_cuda.exe, compares
against router_gate.replica_router. Gate: indices bit-exact (order-free),
weights allclose 1e-4. Reports kernel us/token (first perf datum).
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from router_gate import replica_router

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    np.random.seed(7)
    W = load_tensor("blk.4.ffn_gate_inp.weight", verbose=False)
    B = load_tensor("blk.4.exp_probs_b.bias", verbose=False)
    hs = np.random.randn(64, 4096).astype(np.float32)
    np.save(os.path.join(HERE, "_rc_W.npy"), W)
    np.save(os.path.join(HERE, "_rc_B.npy"), B)
    np.save(os.path.join(HERE, "_rc_hs.npy"), hs)
    exe = os.path.join(HERE, "router_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build router_cuda.exe first (build_router_cuda.ps1)")
    io = [os.path.join(HERE, f) for f in ("_rc_W.npy", "_rc_B.npy", "_rc_hs.npy",
                                          "_rc_idx.npy", "_rc_w.npy")]
    r = subprocess.run([exe] + io, capture_output=True, text=True, timeout=300)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("router_cuda.exe failed")
    gi = np.load(io[3])
    gw = np.load(io[4])
    ni, nw = replica_router(hs, W, B, 8, 1, 1, True, 2.5)

    def canon(idx, w):
        o = np.argsort(idx, axis=-1)
        return np.take_along_axis(idx, o, -1), np.take_along_axis(w, o, -1)

    gi_c, gw_c = canon(gi, gw)
    ni_c, nw_c = canon(ni, nw)
    idx_ok = bool(np.array_equal(gi_c, ni_c))
    d = np.abs(gw_c - nw_c).max()
    w_ok = bool(d < 1e-4)
    print(f"indices bit-exact: {idx_ok}")
    print(f"weights max|d|={d:.2e} (<1e-4: {w_ok})")
    import glob as _g
    for f in _g.glob(os.path.join(HERE, "_rc_*")):
        os.remove(f)
    ok = idx_ok and w_ok
    print("GATE:", "PASS — GPU router matches CPU on real weights" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
