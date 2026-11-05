"""S1-CUDA-6 gate: full MLA+MoE block on GPU vs n_block, real blk.3."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import get_tensor_raw
from block_gate import load_layer, n_block, n_mla_block, n_rms
from mhc_gate import np_mhc
from mla_gate import np_indexer
from moe_gate import np_moe

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
S_LEN = int(os.environ.get("BLK_S", "2"))
BAR = float(os.environ.get("BLK_BAR", "1e-3"))


def main():
    np.random.seed(41)
    S = S_LEN
    W = load_layer(3, "mla", "moe")
    st = np.random.randn(1, S, 4, 4096).astype(np.float32)
    def n_moe_flat(h):
        B_, T_ = h.shape[:2]
        return np_moe(h.reshape(-1, 4096), W).reshape(B_, T_, 4096)

    exp = n_block(st, W, lambda h: n_mla_block(h, W), n_moe_flat)
    # sel from the numpy pre-half (S=2: single pool, selection forced)
    post, comb, col = np_mhc(st, W["afn"], W["abase"], W["ascale"])
    h = n_rms(col, W["anorm"])
    qr = h @ W["qa"].T
    qr = qr / np.sqrt((qr ** 2).mean(-1, keepdims=True) + 1e-5) * W["qan"]
    sel = np_indexer(h, qr, W, 2048)
    P = "blk.3."
    for short, full in (("qa", "attn_q_a"), ("qb", "attn_q_b"), ("kva", "attn_kv_a_mqa"),
                        ("ge", "ffn_gate_exps"), ("ue", "ffn_up_exps"), ("de", "ffn_down_exps")):
        raw, _, _ = get_tensor_raw(f"{P}{full}.weight")
        with open(os.path.join(HERE, f"_bm_{short}.bin"), "wb") as f:
            f.write(raw)
    npy = {"streams": st[0], "qan": W["qan"], "kan": W["kan"], "kb": W["kb"], "vb": W["vb"],
           "o": W["o"], "inp": W["inp"], "bias": W["bias"], "gs": W["gs"], "us": W["us"],
           "ds": W["ds"], "afn": W["afn"], "abase": W["abase"], "ascale": W["ascale"],
           "ffn": W["ffn"], "fbase": W["fbase"], "fscale": W["fscale"], "anorm": W["anorm"],
           "fnorm": W["fnorm"], "sel": sel[0]}
    order = ["streams", "qan", "kan", "kb", "vb", "o", "inp", "bias", "gs", "us", "ds", "afn",
             "abase", "ascale", "ffn", "fbase", "fscale", "anorm", "fnorm", "sel"]
    for n_ in order:
        np.save(os.path.join(HERE, f"_bm_{n_}.npy"), np.ascontiguousarray(npy[n_]))
    exe = os.path.join(HERE, "block_mla_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build block_mla_cuda.exe first (build_glm_cuda.ps1 block_mla_cuda)")
    outp = os.path.join(HERE, "_bm_out.npy")
    args = ([os.path.join(HERE, f"_bm_{s}.bin") for s in ("qa", "qb", "kva", "ge", "ue", "de")] +
            [os.path.join(HERE, f"_bm_{n_}.npy") for n_ in order] + [str(S), outp])
    r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=600)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("block_mla_cuda.exe failed")
    got = np.load(outp).reshape(S, 4, 4096)
    d = np.abs(got - exp[0]).max()
    ok = bool(d < BAR)
    print(f"GPU vs numpy: max|d|={d:.2e} (bar {BAR:g}) std={got.std():.5f}/{exp.std():.5f}")
    if not os.environ.get("BLK_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_bm_*")):
            os.remove(f)
    print("GATE:", "PASS — GPU MLA block matches n_block" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
