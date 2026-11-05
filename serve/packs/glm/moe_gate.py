"""S1 slice 6: MoE dispatch gate (routed top-8 + shared expert).

Reference: Glm5NextTextExperts + Glm5NextTextMoE + TopkRouter
(modeling_glm5_next.py L107-206), transcribed to torch. Replica: numpy.
Both on REAL blk.19 weights (gate/up split in GGUF, fused in math).

Gate: allclose 1e-4 over 8 tokens. Exit 0 = PASS.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor

NE, TOPK, D, MID, LIM, SCALE = 288, 8, 4096, 2048, 10.0, 2.5


def torch_route(hs, W):
    logits = hs.float() @ W["inp"].float().T
    scores = logits.sigmoid()
    sfc = scores + W["bias"]
    topk_idx = torch.topk(sfc, TOPK, -1, sorted=False)[1]
    w = scores.gather(-1, topk_idx)
    return (w / (w.sum(-1, keepdim=True) + 1e-20) * SCALE), topk_idx


def torch_moe(hs, W):
    tw, ti = torch_route(hs, W)
    out = torch.zeros_like(hs)
    for e in range(NE):
        tok, pos = torch.where(ti == e)
        if tok.numel() == 0:
            continue
        g = (hs[tok] @ W["ge"][e].T).clamp(max=LIM)
        u = (hs[tok] @ W["ue"][e].T).clamp(min=-LIM, max=LIM)
        y = (F.silu(g) * u) @ W["de"][e].T * tw[tok, pos, None]
        out.index_add_(0, tok, y)
    g = (hs @ W["gs"].T).clamp(max=LIM)
    u = (hs @ W["us"].T).clamp(min=-LIM, max=LIM)
    return out + (F.silu(g) * u) @ W["ds"].T


def np_route(hs, W):
    scores = 1 / (1 + np.exp(-(hs @ W["inp"].T)))
    sfc = scores + W["bias"]
    idx = np.argpartition(sfc, -TOPK, -1)[:, -TOPK:]
    w = scores[np.arange(len(hs))[:, None], idx]
    return (w / (w.sum(-1, keepdims=True) + 1e-20) * SCALE).astype(np.float32), idx


def np_moe(hs, W):
    tw, ti = np_route(hs, W)
    out = np.zeros_like(hs)
    for e in range(NE):
        tok, pos = np.where(ti == e)
        if len(tok) == 0:
            continue
        g = np.minimum(hs[tok] @ W["ge"][e].T, LIM)
        u = np.clip(hs[tok] @ W["ue"][e].T, -LIM, LIM)
        s = g / (1 + np.exp(-g))
        y = ((s * u) @ W["de"][e].T) * tw[tok, pos, None]
        np.add.at(out, tok, y)
    g = np.minimum(hs @ W["gs"].T, LIM)
    u = np.clip(hs @ W["us"].T, -LIM, LIM)
    s = g / (1 + np.exp(-g))
    return (out + (s * u) @ W["ds"].T).astype(np.float32)


def main():
    torch.manual_seed(17)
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
    assert W["ge"].shape == (NE, MID, D), W["ge"].shape
    assert W["de"].shape == (NE, D, MID), W["de"].shape
    hs = np.random.randn(8, D).astype(np.float32)
    with torch.no_grad():
        Wt = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in W.items()}
        ref = torch_moe(torch.from_numpy(hs.copy()), Wt).numpy()
    rep = np_moe(hs, W)
    d = np.abs(ref - rep)
    print(f"out std {ref.std():.4f}, max|d|={d.max():.2e}, mean|d|={d.mean():.2e}")
    ok = bool(np.allclose(ref, rep, atol=1e-4))
    print("GATE:", "PASS — MoE replicas match on real weights" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
