"""S1-CUDA-3b gate: GPU MoE core vs numpy, real blk.19 experts.

Numpy routes (proven np_route) and packs each token's 8 routed experts;
GPU runs SwiGLU + weighted combine + shared expert. Gate vs np_moe.
MOE_T env sets token count (default 1; each token packs 8 experts).
"""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from moe_gate import np_moe, np_route

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
N_TOK = int(os.environ.get("MOE_T", "1"))


def main():
    np.random.seed(17)
    P = "blk.19."
    W = {
        "inp": load_tensor(P + "ffn_gate_inp.weight"),
        "bias": load_tensor(P + "exp_probs_b.bias"),
        "ge": load_tensor(P + "ffn_gate_exps.weight"),
        "ue": load_tensor(P + "ffn_up_exps.weight"),
        "de": load_tensor(P + "ffn_down_exps.weight"),
        "gs": load_tensor(P + "ffn_gate_shexp.weight"),
        "us": load_tensor(P + "ffn_up_shexp.weight"),
        "ds": load_tensor(P + "ffn_down_shexp.weight"),
    }
    T = N_TOK
    hs = np.random.randn(T, 4096).astype(np.float32)
    tw, ti = np_route(hs, W)
    exp = np_moe(hs, W)
    GE = np.stack([[W["ge"][e] for e in ti[t]] for t in range(T)])
    UE = np.stack([[W["ue"][e] for e in ti[t]] for t in range(T)])
    DE = np.stack([[W["de"][e] for e in ti[t]] for t in range(T)])
    print(f"packed experts: {GE.shape} ({GE.nbytes / 1e9:.2f} GB x3)")
    names = ["hs", "tw", "GE", "UE", "DE", "gs", "us", "ds"]
    arrs = [hs, tw, GE, UE, DE, W["gs"], W["us"], W["ds"]]
    for n_, a in zip(names, arrs):
        np.save(os.path.join(HERE, f"_me_{n_}.npy"), np.ascontiguousarray(a))
    exe = os.path.join(HERE, "moe_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build moe_cuda.exe first (build_glm_cuda.ps1 moe_cuda)")
    outp = os.path.join(HERE, "_me_out.npy")
    args = [os.path.join(HERE, f"_me_{n_}.npy") for n_ in names]
    r = subprocess.run([exe] + args + [str(T), outp], capture_output=True, text=True, timeout=600)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("moe_cuda.exe failed")
    got = np.load(outp)
    d = np.abs(got - exp).max()
    ok = bool(d < 1e-4)
    print(f"GPU vs numpy: max|d|={d:.2e} (bar 1e-4) out std={got.std():.5f} expstd={exp.std():.5f}")
    if not os.environ.get("MOE_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_me_*")):
            os.remove(f)
    print("GATE:", "PASS — GPU MoE matches numpy on real weights" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
