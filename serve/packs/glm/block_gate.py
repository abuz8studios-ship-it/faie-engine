"""S1 slice 8: full decoder-layer assembly gate.

Assembles the proven cores (KDA/MLA+indexer/MoE/mHC slices 4-7) + norms +
dense MLP into Glm5NextTextDecoderLayer.forward (modeling L1300-1349),
torch transcription vs numpy replica, on REAL weights. All 3 flavors:
blk.1 (linear+dense), blk.4 (linear+sparse-MoE), blk.19 (sparse+MoE).

Gate: output streams allclose 1e-4 in all 3 configs. Exit 0 = PASS.
"""
import gc
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from kda_gate import torch_kda as core_tkda, replica_kda as core_nkda
from mla_gate import torch_indexer, torch_mla, np_indexer, np_mla
from moe_gate import torch_moe, np_moe
from mhc_gate import torch_mhc, np_mhc

D, N, KH, KD = 4096, 4, 64, 128


def t_rms(h, w, eps=1e-5):
    return h * torch.rsqrt((h * h).mean(-1, keepdim=True) + eps) * w


def n_rms(h, w, eps=1e-5):
    return (h / np.sqrt((h.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps)
            * w).astype(np.float32)


def t_kda_block(h, W):
    beta = h @ W["beta"].T
    fg = ((h @ W["fa"].T) @ W["fb"].T + W["dt"]).view(1, -1, KH, KD)
    gt = (torch.exp(W["A"]).view(1, 1, KH, 1) * fg)
    return core_tkda(h, {k: W[k] for k in ("q", "k", "v", "o", "cq", "ck", "cv", "ga", "gb", "norm")},
                     beta, gt)


def n_kda_block(h, W):
    beta = h @ W["beta"].T
    fg = ((h @ W["fa"].T) @ W["fb"].T + W["dt"]).reshape(1, -1, KH, KD)
    gt = (np.exp(W["A"].astype(np.float64)).astype(np.float32).reshape(1, 1, KH, 1) * fg)
    return core_nkda(h, {k: W[k] for k in ("q", "k", "v", "o", "cq", "ck", "cv", "ga", "gb", "norm")},
                     beta, gt)


def t_mla_block(h, W):
    qr = h @ W["qa"].T
    qr = qr * torch.rsqrt((qr * qr).mean(-1, keepdim=True) + 1e-5) * W["qan"]
    idx = torch_indexer(h, qr, W, 2048)
    return torch_mla(h, W, idx)


def n_mla_block(h, W):
    qr = h @ W["qa"].T
    qr = qr / np.sqrt((qr.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-5) * W["qan"]
    idx = np_indexer(h, qr, W, 2048)
    return np_mla(h, W, idx)


def t_dense(h, W):
    import torch.nn.functional as F
    g = (h @ W["g"].T).clamp(max=10.0)
    u = (h @ W["u"].T).clamp(min=-10.0, max=10.0)
    return (F.silu(g) * u) @ W["d"].T


def n_dense(h, W):
    g = np.minimum(h @ W["g"].T, 10.0)
    u = np.clip(h @ W["u"].T, -10.0, 10.0)
    s = g / (1 + np.exp(-g.astype(np.float64)))
    return ((s * u) @ W["d"].T).astype(np.float32)


def t_block(streams, W, attn, mlp):
    res = streams
    post, comb, col = torch_mhc(streams, W["afn"], W["abase"], W["ascale"])
    h = attn(t_rms(col, W["anorm"]))
    streams = post.unsqueeze(-1) * h.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), res)
    res = streams
    post, comb, col = torch_mhc(streams, W["ffn"], W["fbase"], W["fscale"])
    h = mlp(t_rms(col, W["fnorm"]))
    return post.unsqueeze(-1) * h.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), res)


def n_block(streams, W, attn, mlp):
    res = streams
    post, comb, col = np_mhc(streams, W["afn"], W["abase"], W["ascale"])
    h = attn(n_rms(col, W["anorm"]))
    streams = post[..., None] * h[:, :, None, :] + comb.transpose(0, 1, 3, 2) @ res
    res = streams
    post, comb, col = np_mhc(streams, W["ffn"], W["fbase"], W["fscale"])
    h = mlp(n_rms(col, W["fnorm"]))
    return (post[..., None] * h[:, :, None, :] + comb.transpose(0, 1, 3, 2) @ res).astype(np.float32)


def load_layer(il, attn_kind, mlp_kind):
    P = f"blk.{il}."
    W = {
        "afn": load_tensor(P + "hc_attn_fn.weight", False),
        "abase": load_tensor(P + "hc_attn_base.weight", False),
        "ascale": load_tensor(P + "hc_attn_scale.weight", False),
        "anorm": load_tensor(P + "attn_norm.weight", False),
        "ffn": load_tensor(P + "hc_ffn_fn.weight", False),
        "fbase": load_tensor(P + "hc_ffn_base.weight", False),
        "fscale": load_tensor(P + "hc_ffn_scale.weight", False),
        "fnorm": load_tensor(P + "ffn_norm.weight", False),
    }
    if attn_kind == "kda":
        for k, n in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output"),
                     ("beta", "ssm_beta"), ("fa", "ssm_f_a"), ("fb", "ssm_f_b"),
                     ("ga", "ssm_g_a"), ("gb", "ssm_g_b"), ("norm", "ssm_norm")):
            W[k] = load_tensor(f"{P}{n}.weight", False)
        for k, n in (("cq", "ssm_conv1d_q"), ("ck", "ssm_conv1d_k"), ("cv", "ssm_conv1d_v")):
            W[k] = load_tensor(f"{P}{n}.weight", False).reshape(8192, 4)
        W["dt"] = load_tensor(P + "ssm_dt.bias", False)
        W["A"] = load_tensor(P + "ssm_a", False)
    else:
        for k, n in (("qa", "attn_q_a"), ("qan", "attn_q_a_norm"), ("qb", "attn_q_b"),
                     ("kva", "attn_kv_a_mqa"), ("kan", "attn_kv_a_norm"),
                     ("kb", "attn_k_b"), ("vb", "attn_v_b"), ("o", "attn_output"),
                     ("wqb", "indexer.attn_q_b"), ("wk", "indexer.attn_k"),
                     ("knw", "indexer.k_norm"), ("proj", "indexer.proj"),
                     ("ape", "indexer_compressor_ape"), ("gate", "indexer_compressor_gate")):
            W[k] = load_tensor(f"{P}{n}.weight", False)
        W["knb"] = load_tensor(P + "indexer.k_norm.bias", False)
    if mlp_kind == "dense":
        for k, n in (("g", "ffn_gate"), ("u", "ffn_up"), ("d", "ffn_down")):
            W[k] = load_tensor(f"{P}{n}.weight", False)
    else:
        for k, n in (("inp", "ffn_gate_inp"), ("ge", "ffn_gate_exps"), ("ue", "ffn_up_exps"),
                     ("de", "ffn_down_exps"), ("gs", "ffn_gate_shexp"),
                     ("us", "ffn_up_shexp"), ("ds", "ffn_down_shexp")):
            W[k] = load_tensor(f"{P}{n}.weight", False)
        W["bias"] = load_tensor(P + "exp_probs_b.bias", False)
    return W


def run_config(il, attn_kind, mlp_kind, T, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"--- blk.{il} ({attn_kind} + {mlp_kind}), T={T} ---")
    W = load_layer(il, attn_kind, mlp_kind)
    st = np.random.randn(1, T, N, D).astype(np.float32)
    def t_moe_flat(h):
        B_, T_ = h.shape[:2]
        return torch_moe(h.reshape(-1, D), Wt).view(B_, T_, D)

    def n_moe_flat(h):
        B_, T_ = h.shape[:2]
        return np_moe(h.reshape(-1, D), W).reshape(B_, T_, D)

    ta = (lambda h: t_kda_block(h, Wt)) if attn_kind == "kda" else (lambda h: t_mla_block(h, Wt))
    tm = (lambda h: t_dense(h, Wt)) if mlp_kind == "dense" else t_moe_flat
    na = (lambda h: n_kda_block(h, W)) if attn_kind == "kda" else (lambda h: n_mla_block(h, W))
    nm = (lambda h: n_dense(h, W)) if mlp_kind == "dense" else n_moe_flat
    with torch.no_grad():
        Wt = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in W.items()}
        ref = t_block(torch.from_numpy(st.copy()), Wt, ta, tm).numpy()
    rep = n_block(st, W, na, nm)
    d = np.abs(ref - rep)
    ok = bool(np.allclose(ref, rep, atol=1e-4))
    print(f"max|d|={d.max():.2e} mean|d|={d.mean():.2e} std={ref.std():.4f} -> "
          f"{'PASS' if ok else 'FAIL'}")
    del W, Wt, ref, rep, st
    gc.collect()
    return ok


def main():
    allok = True
    allok &= run_config(1, "kda", "dense", 16, 21)
    allok &= run_config(4, "kda", "moe", 16, 22)
    allok &= run_config(19, "mla", "moe", 132, 23)
    print("GATE:", "PASS — all 3 decoder flavors match" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
