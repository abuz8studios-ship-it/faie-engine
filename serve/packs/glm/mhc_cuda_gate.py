"""S1-CUDA-3c gate: GPU mHC vs numpy, real blk.4 weights (both tags)."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from mhc_gate import np_mhc

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
N, D = 4, 4096


def main():
    np.random.seed(19)
    P = "blk.4."
    S = 8
    st = np.random.randn(1, S, N, D).astype(np.float32)
    exe = os.path.join(HERE, "mhc_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build mhc_cuda.exe first (build_glm_cuda.ps1 mhc_cuda)")
    allok = True
    for tag in ("attn", "ffn"):
        fn = load_tensor(f"{P}hc_{tag}_fn.weight", False)
        base = load_tensor(f"{P}hc_{tag}_base.weight", False)
        scale = load_tensor(f"{P}hc_{tag}_scale.weight", False)
        epost, ecomb, ecol = np_mhc(st, fn, base, scale)
        np.save(os.path.join(HERE, "_mh_st.npy"), np.ascontiguousarray(st.reshape(S, N, D)))
        np.save(os.path.join(HERE, "_mh_fn.npy"), np.ascontiguousarray(fn))
        np.save(os.path.join(HERE, "_mh_base.npy"), np.ascontiguousarray(base))
        np.save(os.path.join(HERE, "_mh_scale.npy"), np.ascontiguousarray(scale))
        outb = os.path.join(HERE, "_mh_out")
        args = [os.path.join(HERE, f"_mh_{n}.npy") for n in ("st", "fn", "base", "scale")]
        r = subprocess.run([exe] + args + [str(S), outb], capture_output=True, text=True, timeout=300)
        print(tag, r.stdout.strip())
        if r.returncode != 0:
            print(r.stderr[-2000:])
            raise SystemExit("mhc_cuda.exe failed")
        gpost = np.load(outb + ".post.npy")
        gcomb = np.load(outb + ".comb.npy")
        gcol = np.load(outb + ".col.npy")
        dp = np.abs(gpost - epost.reshape(S, N)).max()
        dc = np.abs(gcomb - ecomb.reshape(S, N * N)).max()
        dl = np.abs(gcol - ecol.reshape(S, D)).max()
        ok = bool(max(dp, dc, dl) < 1e-4)
        print(f"  {tag}: post {dp:.2e} comb {dc:.2e} collapsed {dl:.2e} -> {'PASS' if ok else 'FAIL'}")
        allok = allok and ok
    for f in glob.glob(os.path.join(HERE, "_mh_*")):
        os.remove(f)
    print("GATE:", "PASS — GPU mHC matches numpy on real weights" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
