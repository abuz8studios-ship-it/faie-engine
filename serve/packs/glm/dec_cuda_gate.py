"""S1-CUDA-3d gate: GPU decoder vs numpy, real output weights."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()


def main():
    np.random.seed(23)
    T = 2
    st = np.random.randn(T, 4, 4096).astype(np.float32)
    final_norm = load_tensor("output_norm.weight", False)
    lm_head = load_tensor("output.weight", False)
    assert lm_head.shape == (154880, 4096), lm_head.shape
    # numpy reference: VERBATIM from forward_gate.py
    hn = st.mean(1)
    hn = hn / np.sqrt((hn.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-5) * final_norm
    exp = (hn @ lm_head.T).astype(np.float32)
    etop = [int(exp[t].argmax()) for t in range(T)]
    np.save(os.path.join(HERE, "_dc_st.npy"), np.ascontiguousarray(st))
    np.save(os.path.join(HERE, "_dc_norm.npy"), np.ascontiguousarray(final_norm))
    np.save(os.path.join(HERE, "_dc_head.npy"), np.ascontiguousarray(lm_head))
    exe = os.path.join(HERE, "dec_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build dec_cuda.exe first (build_glm_cuda.ps1 dec_cuda)")
    outp = os.path.join(HERE, "_dc_out.npy")
    args = [os.path.join(HERE, f"_dc_{n}.npy") for n in ("st", "norm", "head")]
    r = subprocess.run([exe] + args + [str(T), outp], capture_output=True, text=True, timeout=300)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("dec_cuda.exe failed")
    got = np.load(outp)
    d = np.abs(got - exp).max()
    gtop = [int(got[t].argmax()) for t in range(T)]
    ok = bool(d < 1e-4 and gtop == etop)
    print(f"GPU vs numpy: max|d|={d:.2e} (bar 1e-4) top1 gpu={gtop} np={etop}")
    if not os.environ.get("DEC_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_dc_*")):
            os.remove(f)
    print("GATE:", "PASS — GPU decoder matches numpy on real weights" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
