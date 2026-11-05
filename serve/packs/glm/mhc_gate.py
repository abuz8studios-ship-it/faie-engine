"""S1 slice 7: mHC hyper-connection gate.

Reference: Glm5NextTextHyperConnection.forward (modeling_glm5_next.py
L285-329), transcribed to torch. Replica: numpy. Both on REAL blk.4
hc_attn_* and hc_ffn_* weights.

Gate: post/comb/collapsed allclose 1e-5 + comb doubly-stochastic
(rows/cols sum to 1). Exit 0 = PASS.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor

N, D, ITERS, EPS, RMEPS = 4, 4096, 20, 1e-6, 1e-5


def torch_mhc(streams, fn, base, scale):
    B, S = streams.shape[:2]
    flat = streams.view(B, S, -1).float()
    flat = flat * torch.rsqrt((flat * flat).mean(-1, keepdim=True) + RMEPS)
    flat = flat @ fn.float().T
    pre_w, post_w, comb_w = flat.split([N, N, N * N], -1)
    bs = base.split([N, N, N * N])
    pre = torch.sigmoid(pre_w * scale[0] + bs[0]) + EPS
    post = 2 * torch.sigmoid(post_w * scale[1] + bs[1])
    comb = torch.softmax(comb_w.view(B, S, N, N) * scale[2] + bs[2].view(N, N), -1) + EPS
    comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    for _ in range(ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    collapsed = (pre.unsqueeze(-1) * streams).sum(2)
    return post, comb, collapsed


def np_mhc(streams, fn, base, scale):
    B, S = streams.shape[:2]
    flat = streams.reshape(B, S, -1).astype(np.float32)
    flat = flat / np.sqrt((flat.astype(np.float64) ** 2).mean(-1, keepdims=True) + RMEPS)
    flat = (flat @ fn.T).astype(np.float32)
    pre_w, post_w, comb_w = flat[..., :N], flat[..., N:2 * N], flat[..., 2 * N:]
    pre_b, post_b, comb_b = base[:N], base[N:2 * N], base[2 * N:].reshape(N, N)
    sig = lambda x: (1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32)
    pre = sig(pre_w * scale[0] + pre_b) + EPS
    post = 2 * sig(post_w * scale[1] + post_b)
    cw = comb_w.reshape(B, S, N, N) * scale[2] + comb_b
    cw = cw - cw.max(-1, keepdims=True)
    e = np.exp(cw.astype(np.float64))
    comb = (e / e.sum(-1, keepdims=True)).astype(np.float32) + EPS
    comb = comb / (comb.sum(-2, keepdims=True) + EPS)
    for _ in range(ITERS - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + EPS)
        comb = comb / (comb.sum(-2, keepdims=True) + EPS)
    collapsed = (pre[..., None] * streams).sum(2).astype(np.float32)
    return post.astype(np.float32), comb.astype(np.float32), collapsed


def main():
    torch.manual_seed(19)
    np.random.seed(19)
    P = "blk.4."
    allok = True
    for tag in ("attn", "ffn"):
        fn = load_tensor(f"{P}hc_{tag}_fn.weight", verbose=False)
        base = load_tensor(f"{P}hc_{tag}_base.weight", verbose=False)
        scale = load_tensor(f"{P}hc_{tag}_scale.weight", verbose=False)
        assert fn.shape == (24, 16384) and base.shape == (24,) and scale.shape == (3,)
        st = np.random.randn(1, 8, N, D).astype(np.float32)
        with torch.no_grad():
            rp, rc, rx = torch_mhc(torch.from_numpy(st.copy()),
                                   torch.from_numpy(fn.copy()),
                                   torch.from_numpy(base.copy()),
                                   torch.from_numpy(scale.copy()))
            rp, rc, rx = rp.numpy(), rc.numpy(), rx.numpy()
        np_, nc, nx = np_mhc(st, fn, base, scale)
        dp, dc, dx = (np.abs(rp - np_).max(), np.abs(rc - nc).max(), np.abs(rx - nx).max())
        rows = nc.sum(-1)
        cols = nc.sum(-2)
        # Reference runs 20 iters ending on column-norm: columns exact,
        # rows approximate (measured +/-0.6% on near-identity comb).
        stoch = bool(np.allclose(cols, 1, atol=1e-4) and np.allclose(rows, 1, atol=1e-2))
        ok = bool(dp < 1e-5 and dc < 1e-5 and dx < 1e-5) and stoch
        print(f"hc_{tag}: max|d| post={dp:.2e} comb={dc:.2e} collapsed={dx:.2e} "
              f"stochastic={stoch} -> {'PASS' if ok else 'FAIL'}")
        allok = allok and ok
    print("GATE:", "PASS — mHC replicas match, comb doubly-stochastic"
          if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
