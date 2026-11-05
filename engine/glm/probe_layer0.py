"""Layer-0 probe for FAIE-GLM: every intermediate the engine dumped (G2_DBG=1 -> _dbg_*.npy) against numpy computed
from the GGUF's dequantized weights and the engine's OWN upstream values, so the first wrong stage shows by itself.

  python probe_layer0.py [token=13041]
"""
import os
import sys

import numpy as np

sys.path.insert(0, r"E:\ABU\FAIE2\serve\packs\glm")
from ggufx import deq_q3_k, get_tensor_raw, load_tensor  # noqa: E402

DIR = os.path.dirname(os.path.abspath(__file__))
TOK = int(sys.argv[1]) if len(sys.argv) > 1 else 13041
D, KH, KD = 4096, 64, 128


def dbg(n):
    return np.load(os.path.join(DIR, f"_dbg_{n}.npy"))[0].astype(np.float64)


def W(n):
    return np.asarray(load_tensor(f"blk.0.{n}", verbose=False), dtype=np.float64)


def check(name, got, ref):
    rel = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30)
    flag = "ok " if rel < 1e-4 else "BAD"
    print(f"{flag} {name:5s} rel L2 {rel:.3e}  max abs {np.abs(got - ref).max():.3e}  |ref| {np.linalg.norm(ref):.3e}")


def mhc(st, cw_raw, base, scale, nw):
    inv = 1.0 / np.sqrt((st ** 2).mean() + 1e-5)
    cw = cw_raw * inv
    pre = 1 / (1 + np.exp(-(cw[:4] * scale[0] + base[:4]))) + 1e-6
    post = 2 / (1 + np.exp(-(cw[4:8] * scale[1] + base[4:8])))
    cb = (cw[8:] * scale[2] + base[8:]).reshape(4, 4)
    cb = np.exp(cb - cb.max())
    cb = cb / cb.sum(1, keepdims=True) + 1e-6
    cb = cb / (cb.sum(0, keepdims=True) + 1e-6)
    for _ in range(19):
        cb = cb / (cb.sum(1, keepdims=True) + 1e-6)
        cb = cb / (cb.sum(0, keepdims=True) + 1e-6)
    col = (pre[:, None] * st.reshape(4, D)).sum(0)
    h = col / np.sqrt((col ** 2).mean() + 1e-5) * nw
    return post, cb, h


def mix(post, comb, o, res):
    r = res.reshape(4, D)
    return (post[:, None] * o[None, :] + comb.T @ r).reshape(-1)


raw, _, _ = get_tensor_raw("token_embd.weight")
emb = np.asarray(deq_q3_k(np.frombuffer(raw[TOK * 1760:(TOK + 1) * 1760], np.uint8), 4096), dtype=np.float64).reshape(-1)
st0 = dbg("st0")
check("embed", st0, np.tile(emb, 4))
fn = W("hc_attn_fn.weight")
check("cw", dbg("cw"), fn @ st0)
post, comb, h = mhc(st0, dbg("cw"), W("hc_attn_base.weight"), W("hc_attn_scale.weight"), W("attn_norm.weight"))
check("post", dbg("post"), post)
check("comb", dbg("comb"), comb.reshape(-1))
check("h", dbg("h"), h)
h = dbg("h")
P = dbg("P")
check("q", P[:8192], W("attn_q.weight") @ h)
check("k", P[8192:16384], W("attn_k.weight") @ h)
check("v", P[16384:], W("attn_v.weight") @ h)
check("beta", dbg("braw"), W("ssm_beta.weight") @ h)
check("fa", dbg("fa"), W("ssm_f_a.weight") @ h)
check("fb", dbg("fbo"), W("ssm_f_b.weight") @ dbg("fa"))
check("ga", dbg("gao"), W("ssm_g_a.weight") @ h)
check("gb", dbg("gbo"), W("ssm_g_b.weight") @ dbg("gao"))
# conv step from zero history: out = tap3 * cur, silu; q/k l2-normalized per head, q scaled
outs = []
for i, nm in enumerate(("q", "k", "v")):
    cw = W(f"ssm_conv1d_{nm}.weight").reshape(8192, 4)
    a = cw[:, 3] * P[i * 8192:(i + 1) * 8192]
    a = a / (1 + np.exp(-a))
    if nm != "v":
        a = a.reshape(KH, KD)
        a = a / np.sqrt((a ** 2).sum(1, keepdims=True) + 1e-6)
        a = a.reshape(-1) * (0.08838834734637419 if nm == "q" else 1.0)
    outs.append(a)
check("qn", dbg("qn"), outs[0])
check("kn", dbg("kn"), outs[1])
check("vv", dbg("vv"), outs[2])
q, k, v = (dbg(n).reshape(KH, KD) for n in ("qn", "kn", "vv"))
beta = 1 / (1 + np.exp(-dbg("braw")))
o = (k * q).sum(1, keepdims=True) * (v * beta[:, None])        # zero state: S = k (x) (v - 0) beta
o = o / np.sqrt((o ** 2).mean(1, keepdims=True) + 1e-5) * W("ssm_norm.weight")[None, :]
o = o * (1 / (1 + np.exp(-dbg("gbo").reshape(KH, KD))))
check("o8k", dbg("o8k"), o.reshape(-1))
check("o4k", dbg("o4k"), W("attn_output.weight") @ dbg("o8k"))
check("st2", dbg("st2"), mix(dbg("post"), dbg("comb").reshape(4, 4), dbg("o4k"), st0))
print("(the FFN half's post/comb were overwritten in the engine; h2 is checked from st2)")
cw2 = W("hc_ffn_fn.weight") @ dbg("st2")
_, _, h2 = mhc(dbg("st2"), cw2, W("hc_ffn_base.weight"), W("hc_ffn_scale.weight"), W("ffn_norm.weight"))
check("h2", dbg("h2"), h2)
check("fgb", dbg("fgb"), W("ffn_gate.weight") @ dbg("h2"))
check("fub", dbg("fub"), W("ffn_up.weight") @ dbg("h2"))
g = np.minimum(dbg("fgb"), 10)
u = np.clip(dbg("fub"), -10, 10)
check("mo", dbg("mo"), W("ffn_down.weight") @ (g / (1 + np.exp(-g)) * u))
