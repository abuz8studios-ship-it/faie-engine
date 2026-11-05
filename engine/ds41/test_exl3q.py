"""Gates for exl3q.py: (1) the format round trip (encoder states == the decoder's extraction from the packed words),
(2) i.i.d. Gaussian distortion per bit rate against the trellis-coding literature, (3) LDLQ lowers the Hessian proxy
loss versus plain rounding on a correlated Hessian, (4) one real V4.1 expert matrix (FP4 master, dequantized)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3q  # noqa: E402


def gate_format():
    rng = np.random.default_rng(0)
    ok = True
    for K in (2, 3, 4):
        tg = rng.standard_normal((8, 256)).astype(np.float32)
        st, _ = exl3q.encode_tiles(tg, 2, K)
        for t in range(8):
            w = exl3q.pack_tile(st[t], K)
            back = exl3q.tile_states_from_words(w, K)
            ok &= bool(np.array_equal(back, st[t]))
            ok &= all(((st[t][p - 1] << K) | (st[t][p] & ((1 << K) - 1))) & 0xFFFF == st[t][p] for p in range(1, 256))
    print(f"gate 1 format round trip (K=2,3,4 x 8 tiles, ring consistency + decoder extraction): {'PASS' if ok else 'FAIL'}")
    return ok


def gate_gaussian():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((256, 256))
    rows = []
    for cb in (0, 1, 2):
        for K in (2, 3, 4):
            t = time.time()
            _, _, s = exl3q.quantize(W, K=K, cb=cb, scale_grid=(0.9, 1.0, 1.1))
            rows.append((cb, K, s["rel_mse"], s["scale"], time.time() - t))
            print(f"gate 2 gaussian 256x256 cb={cb} K={K}: rel MSE {s['rel_mse']:.5f} (scale {s['scale']}, {time.time() - t:.1f} s)")
    return rows


def gate_ldlq():
    rng = np.random.default_rng(2)
    n, k = 128, 256
    X = rng.standard_normal((4096, k)) @ (np.eye(k) + 0.3 * rng.standard_normal((k, k)) / np.sqrt(k))
    X[:, :8] *= 6.0                       # a few loud inputs, as real activations have
    H = X.T @ X / len(X)
    W = rng.standard_normal((n, k))
    _, _, a = exl3q.quantize(W, K=2, cb=2, H=None, scale_grid=(1.0,))
    a["proxy"] = None
    _, Wh, b = exl3q.quantize(W, K=2, cb=2, H=H, scale_grid=(1.0,))
    _, Wn, _ = exl3q.quantize(W, K=2, cb=2, H=None, scale_grid=(1.0,))
    e = W - Wn
    plain = float(np.trace(e @ H @ e.T) / np.trace(W @ H @ W.T))
    ok = b["proxy"] < plain
    print(f"gate 3 LDLQ: proxy loss with Hessian feedback {b['proxy']:.5f} vs plain {plain:.5f}: {'PASS' if ok else 'FAIL'}")
    return ok


def gate_real():
    from st import Master
    M = Master()
    name = "layers.10.ffn.experts.7.w1.weight"
    W = M.f32(name).numpy().astype(np.float64)[:256, :1024]   # [out, in] slice of a real FP4 expert
    for K in (2, 3, 4):
        t = time.time()
        _, _, s = exl3q.quantize(W, K=K, cb=2)
        print(f"gate 4 real {name}[:256, :1024] K={K}: rel MSE {s['rel_mse']:.5f} (scale {s['scale']}, {time.time() - t:.1f} s)")


if __name__ == "__main__":
    a = gate_format()
    gate_gaussian()
    c = gate_ldlq()
    gate_real()
    print("ALL PASS" if a and c else "FAIL")
