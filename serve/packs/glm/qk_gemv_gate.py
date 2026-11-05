"""S1-CUDA-4 gate: QK-native GEMV vs fp32 GEMV on real quant tensors."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import get_tensor_raw, load_tensor

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()

CASES = [
    ("blk.0.ffn_gate.weight", 11),          # Q3_K (12288, 4096)
    ("blk.19.attn_output.weight", 12),      # Q4_K (4096, 8192)
    ("output.weight", 14),                  # Q6_K (154880, 4096)
    ("blk.19.indexer_compressor_gate.weight", 8),  # Q8_0 (128, 4096)
]


def find_q5():
    from ggufx import header_end_and_tensors, SHARDS
    for s in SHARDS:
        inf, _ = header_end_and_tensors(s)
        for n, (dims, dt, _) in inf.items():
            if dt == 13 and len(dims) == 2 and dims[0] >= 512:
                return n
    return None


def main():
    np.random.seed(31)
    exe = os.path.join(HERE, "qk_gemv.exe")
    if not os.path.exists(exe):
        raise SystemExit("build qk_gemv.exe first (build_glm_cuda.ps1 qk_gemv)")
    q5 = find_q5()
    print("Q5_K case:", q5)
    cases = list(CASES) + ([(q5, 13)] if q5 else [])
    allok = True
    for name, dt in cases:
        raw, dims, rdt = get_tensor_raw(name)
        assert rdt == dt, (name, rdt, dt)
        W = load_tensor(name, False)
        M, N = W.shape
        x = np.random.randn(N).astype(np.float32)
        exp = W @ x
        with open(os.path.join(HERE, "_qk_W.bin"), "wb") as f:
            f.write(raw)
        np.save(os.path.join(HERE, "_qk_x.npy"), np.ascontiguousarray(x))
        outp = os.path.join(HERE, "_qk_y.npy")
        r = subprocess.run([exe, os.path.join(HERE, "_qk_W.bin"), os.path.join(HERE, "_qk_x.npy"),
                            str(M), str(N), str(dt), outp],
                           capture_output=True, text=True, timeout=300)
        print(name.split(".")[-2], "M=%d N=%d" % (M, N), r.stdout.strip())
        if r.returncode != 0:
            print(r.stderr[-2000:])
            raise SystemExit("qk_gemv.exe failed")
        got = np.load(outp)
        d = np.abs(got - exp).max()
        ok = bool(d < 1e-4)
        print(f"  max|d|={d:.2e} std={got.std():.5f}/{exp.std():.5f} -> {'PASS' if ok else 'FAIL'}")
        allok = allok and ok
    for f in glob.glob(os.path.join(HERE, "_qk_*")):
        os.remove(f)
    print("GATE:", "PASS — QK-GEMV matches fp32 on all quants" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
