"""S1-CUDA-3e gate: GPU dense MLP vs n_dense, real blk.0 weights."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from block_gate import n_dense

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()


def main():
    np.random.seed(29)
    T = 2
    hs = np.random.randn(T, 4096).astype(np.float32)
    W = {
        "g": load_tensor("blk.0.ffn_gate.weight", False),
        "u": load_tensor("blk.0.ffn_up.weight", False),
        "d": load_tensor("blk.0.ffn_down.weight", False),
    }
    exp = n_dense(hs, W)
    np.save(os.path.join(HERE, "_dn_hs.npy"), np.ascontiguousarray(hs))
    np.save(os.path.join(HERE, "_dn_g.npy"), np.ascontiguousarray(W["g"]))
    np.save(os.path.join(HERE, "_dn_u.npy"), np.ascontiguousarray(W["u"]))
    np.save(os.path.join(HERE, "_dn_d.npy"), np.ascontiguousarray(W["d"]))
    exe = os.path.join(HERE, "dense_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build dense_cuda.exe first (build_glm_cuda.ps1 dense_cuda)")
    outp = os.path.join(HERE, "_dn_out.npy")
    args = [os.path.join(HERE, f"_dn_{n}.npy") for n in ("hs", "g", "u", "d")]
    r = subprocess.run([exe] + args + [str(T), outp], capture_output=True, text=True, timeout=300)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("dense_cuda.exe failed")
    got = np.load(outp)
    d = np.abs(got - exp).max()
    ok = bool(d < 1e-4)
    print(f"GPU vs numpy: max|d|={d:.2e} (bar 1e-4) out std={got.std():.5f} expstd={exp.std():.5f}")
    if not os.environ.get("DENSE_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_dn_*")):
            os.remove(f)
    print("GATE:", "PASS — GPU dense matches numpy on real weights" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
