"""S1-CUDA-5 gate: full KDA+dense block on GPU vs n_block, real blk.0."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import get_tensor_raw
from block_gate import load_layer, n_block, n_dense, n_kda_block

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
S_LEN = int(os.environ.get("BLK_S", "2"))
BAR = float(os.environ.get("BLK_BAR", "1e-3"))


def main():
    np.random.seed(37)
    S = S_LEN
    W = load_layer(0, "kda", "dense")
    st = np.random.randn(1, S, 4, 4096).astype(np.float32)
    exp = n_block(st, W, lambda h: n_kda_block(h, W), lambda h: n_dense(h, W))
    P = "blk.0."
    shorts = (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("beta", "ssm_beta"),
              ("fa", "ssm_f_a"), ("fb", "ssm_f_b"), ("ga", "ssm_g_a"), ("gb", "ssm_g_b"))
    dts = []
    for short, full in shorts:
        raw, _, dt = get_tensor_raw(f"{P}{full}.weight")
        dts.append(str(dt))
        with open(os.path.join(HERE, f"_bk_{short}.bin"), "wb") as f:
            f.write(raw)
    print("DTs:", dts)
    conv = np.stack([W["cq"], W["ck"], W["cv"]])
    npy = {"streams": st[0], "conv": conv, "A": W["A"], "dt": W["dt"], "onorm": W["norm"],
           "oproj": W["o"], "afn": W["afn"], "abase": W["abase"], "ascale": W["ascale"],
           "ffn": W["ffn"], "fbase": W["fbase"], "fscale": W["fscale"], "anorm": W["anorm"],
           "fnorm": W["fnorm"], "g": W["g"], "u": W["u"], "d": W["d"]}
    order = ["streams", "conv", "A", "dt", "onorm", "oproj", "afn", "abase", "ascale", "ffn",
             "fbase", "fscale", "anorm", "fnorm", "g", "u", "d"]
    for n_ in order:
        np.save(os.path.join(HERE, f"_bk_{n_}.npy"), np.ascontiguousarray(npy[n_]))
    exe = os.path.join(HERE, "block_kda_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build block_kda_cuda.exe first (build_glm_cuda.ps1 block_kda_cuda)")
    outp = os.path.join(HERE, "_bk_out.npy")
    args = ([os.path.join(HERE, f"_bk_{s}.bin")
             for s in ("q", "k", "v", "beta", "fa", "fb", "ga", "gb")] +
            [os.path.join(HERE, f"_bk_{n_}.npy") for n_ in order] + dts + [str(S), outp])
    r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=600)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("block_kda_cuda.exe failed")
    got = np.load(outp).reshape(S, 4, 4096)
    d = np.abs(got - exp[0]).max()
    ok = bool(d < BAR)
    print(f"GPU vs numpy: max|d|={d:.2e} (bar {BAR:g}) std={got.std():.5f}/{exp.std():.5f}")
    if not os.environ.get("BLK_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_bk_*")):
            os.remove(f)
    print("GATE:", "PASS — GPU KDA block matches n_block" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
