"""S1-CUDA-2 gate: GPU KDA recurrence vs numpy on real blk.4 weights.

Numpy precomputes (proven slice-4 math): projections, conv+silu, l2norm,
beta/g/gate. Kernel runs recurrence + gated norm + o_proj in VRAM.
Gate: allclose 1e-4 + kernel us/step reported.
"""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from kda_gate import replica_kda, silu

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
T_STEPS = int(os.environ.get("KDA_T", "16"))
H, DH, D = 64, 128, 4096


def main():
    np.random.seed(11)
    P = "blk.4."
    W = {
        "q": load_tensor(P + "attn_q.weight", False),
        "k": load_tensor(P + "attn_k.weight", False),
        "v": load_tensor(P + "attn_v.weight", False),
        "o": load_tensor(P + "attn_output.weight", False),
        "cq": load_tensor(P + "ssm_conv1d_q.weight", False).reshape(8192, 4),
        "ck": load_tensor(P + "ssm_conv1d_k.weight", False).reshape(8192, 4),
        "cv": load_tensor(P + "ssm_conv1d_v.weight", False).reshape(8192, 4),
        "beta": load_tensor(P + "ssm_beta.weight", False),
        "fa": load_tensor(P + "ssm_f_a.weight", False),
        "fb": load_tensor(P + "ssm_f_b.weight", False),
        "dt": load_tensor(P + "ssm_dt.bias", False),
        "A": load_tensor(P + "ssm_a", False),
        "ga": load_tensor(P + "ssm_g_a.weight", False),
        "gb": load_tensor(P + "ssm_g_b.weight", False),
        "norm": load_tensor(P + "ssm_norm.weight", False),
    }
    T = T_STEPS
    hs = np.random.randn(1, T, D).astype(np.float32)
    # precompute (identical to replica_kda's first half)
    q = hs @ W["q"].T
    k = hs @ W["k"].T
    v = hs @ W["v"].T
    streams = []
    for s, cw in ((q, W["cq"]), (k, W["ck"]), (v, W["cv"])):
        xs = s.transpose(0, 2, 1)
        full = np.pad(xs, ((0, 0), (0, 0), (3, 0)))
        o = sum(cw[None, :, p:p + 1] * full[:, :, p:p + T] for p in range(4))
        streams.append(silu(o).transpose(0, 2, 1))
    q, k, v = (s.reshape(1, T, H, DH) for s in streams)
    beta_raw = hs @ W["beta"].T
    fg = ((hs @ W["fa"].T) @ W["fb"].T + W["dt"]).reshape(1, T, H, DH)
    decay = np.exp(W["A"].astype(np.float64)).astype(np.float32).reshape(1, 1, H, 1)
    g_t = (decay * fg).astype(np.float32)
    beta = (1 / (1 + np.exp(-beta_raw.astype(np.float64)))).astype(np.float32)
    gfin = (-5.0 / (1.0 + np.exp(-g_t.astype(np.float64)))).astype(np.float32)
    qn = q / np.sqrt((q.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6).astype(np.float32)
    kn = k / np.sqrt((k.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6).astype(np.float32)
    qn = (qn.astype(np.float64) * (DH ** -0.5)).astype(np.float32)
    gate = ((hs @ W["ga"].T) @ W["gb"].T).reshape(1, T, H, DH).astype(np.float32)
    names = ["q", "k", "v", "beta", "g", "gate", "onorm", "oproj"]
    arrs = [qn, kn, v, beta, gfin, gate, W["norm"], W["o"]]
    for n_, a in zip(names, arrs):
        np.save(os.path.join(HERE, f"_kc_{n_}.npy"), np.ascontiguousarray(a))
    exe = os.path.join(HERE, "kda_cuda.exe")
    if not os.path.exists(exe):
        raise SystemExit("build kda_cuda.exe first (build_glm_cuda.ps1 kda_cuda)")
    args = [os.path.join(HERE, f"_kc_{n_}.npy") for n_ in names] + [str(T),
            os.path.join(HERE, "_kc_out.npy")]
    r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=300)
    print(r.stdout.strip())
    print(f"np {qn.sum():.4f} {kn.sum():.4f} {v.sum():.4f} {beta.sum():.4f} "
          f"{gfin.sum():.4f} {gate.sum():.4f} {W['norm'].sum():.4f} {W['o'].sum():.4f}")
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("kda_cuda.exe failed")
    got = np.load(args[-1])
    exp = replica_kda(hs, W, beta_raw, g_t)[0]
    # debug: numpy o_pre (post-recurrence, pre-norm) vs kernel tap
    Sn = np.zeros((1, H, DH, DH), np.float32)
    pres = []
    for i in range(T):
        Sn = Sn * np.exp(gfin[:, i, :, :, None].astype(np.float64)).astype(np.float32)
        kv = (Sn * kn[:, i, :, :, None]).sum(-2)
        delta = (v[:, i] - kv) * beta[:, i, :, None]
        Sn = Sn + kn[:, i, :, :, None] * delta[:, :, None, :]
        pres.append((Sn * qn[:, i, :, :, None]).sum(-2))
    pre = np.stack(pres, 1)
    gpre = np.load(args[-1] + ".dbg.npy").reshape(1, T, H, DH)
    dp = np.abs(gpre - pre).max()
    print(f"o_pre: GPUvsnumpy max|d|={dp:.2e} (numpy std={pre.std():.5f}, gpu std={gpre.std():.5f})")
    d = np.abs(got - exp).max()
    ok = bool(d < 1e-4)
    print(f"GPU vs numpy: max|d|={d:.2e} (bar 1e-4) out std={got.std():.5f}")
    if os.environ.get("KDA_KEEP"):
        print("keeping _kc_* files")
    else:
        for f in glob.glob(os.path.join(HERE, "_kc_*")):
            os.remove(f)
    print("GATE:", "PASS — GPU KDA matches numpy on real weights" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
