"""S1-CUDA-6b gate: KDA 2-step decode (carried state) vs T=2 prefill."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import get_tensor_raw, load_tensor
from kda_gate import replica_kda, silu

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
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
    T = 2
    h = np.random.randn(T, D).astype(np.float32)
    hs = h.reshape(1, T, D)
    # reference: T=2 prefill via proven kda_cuda.exe (dump copied from its gate)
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
        np.save(os.path.join(HERE, f"_kd_{n_}.npy"), np.ascontiguousarray(a))
    r = subprocess.run([os.path.join(HERE, "kda_cuda.exe")] +
                       [os.path.join(HERE, f"_kd_{n_}.npy") for n_ in names] +
                       [str(T), os.path.join(HERE, "_kd_ref.npy")],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        print(r.stdout[-1000:], r.stderr[-1000:])
        raise SystemExit("kda_cuda.exe reference failed")
    ref = np.load(os.path.join(HERE, "_kd_ref.npy"))
    # decode: 2 carried steps
    shorts = (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("beta", "ssm_beta"),
              ("fa", "ssm_f_a"), ("fb", "ssm_f_b"), ("ga", "ssm_g_a"), ("gb", "ssm_g_b"))
    dts = []
    for short, full in shorts:
        raw, _, dt = get_tensor_raw(f"{P}{full}.weight")
        dts.append(str(dt))
        with open(os.path.join(HERE, f"_kd_{short}.bin"), "wb") as f:
            f.write(raw)
    conv = np.stack([W["cq"], W["ck"], W["cv"]])
    for n_, a in (("h", h), ("conv", conv), ("A", W["A"]), ("dt", W["dt"]),
                  ("onorm", W["norm"]), ("oproj", W["o"])):
        np.save(os.path.join(HERE, f"_kd_{n_}.npy"), np.ascontiguousarray(a))
    exe = os.path.join(HERE, "kda_decode.exe")
    if not os.path.exists(exe):
        raise SystemExit("build kda_decode.exe first (build_glm_cuda.ps1 kda_decode)")
    outp = os.path.join(HERE, "_kd_out.npy")
    args = ([os.path.join(HERE, f"_kd_{s}.bin") for s, _ in shorts] +
            [os.path.join(HERE, f"_kd_{n_}.npy")
             for n_ in ("h", "conv", "A", "dt", "onorm", "oproj")] + dts + [str(T), outp])
    r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=300)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("kda_decode.exe failed")
    got = np.load(outp)
    d = np.abs(got - ref).max()
    ok = bool(d < 1e-6)
    print(f"decode-vs-prefill: max|d|={d:.2e} (bar 1e-6) std={got.std():.5f}/{ref.std():.5f}")
    exp = replica_kda(hs, W, beta_raw, g_t)[0]
    d2 = np.abs(got - exp.reshape(T, -1)).max()
    print(f"decode-vs-numpy: max|d|={d2:.2e} (sanity 1e-4)")
    ok = ok and bool(d2 < 1e-4)
    if not os.environ.get("KD_KEEP"):
        for f in glob.glob(os.path.join(HERE, "_kd_*")):
            os.remove(f)
    print("GATE:", "PASS — decode carry == prefill" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
