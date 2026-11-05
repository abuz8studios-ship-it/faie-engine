"""S1 slice 4: KDA linear-attention core gate (decode/recurrent form).

Reference: Glm5NextTextLinearAttention + recurrent_kimi_delta_attention +
ForgetGate + RMSNormGated (modeling_glm5_next.py L620-770, L463-513,
L339-393), transcribed to torch. Replica: independent numpy.
Both run on REAL blk.4 weights from the GGUF (Q3_K/Q4_K dequant
transcribed from quants-b11960.c L617-769; Q8_0/F32 as slice 3).

Gate: allclose atol=1e-4 over T=16 steps, fp32. Exit 0 = PASS.
"""
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")

MODEL = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored"
SHARDS = [os.path.join(MODEL, "Q3_K_M_fixed",
                       f"GLM-5.3-Flash-Uncensored-Q3_K_M-0000{n}-of-00004.gguf")
          for n in (1, 2, 3, 4)]
ALIGN = 32
DT_F32, DT_F16, DT_Q8_0, DT_Q3_K, DT_Q4_K = 0, 1, 8, 11, 12


def read_str(b, o):
    ln = U64.unpack_from(b, o)[0]
    return b[o + 8:o + 8 + ln].decode(), o + 8 + ln


def skip_val(b, o, t):
    if t in (0, 1, 7):
        return o + 1
    if t in (2, 3):
        return o + 2
    if t in (4, 5, 6):
        return o + 4
    if t in (10, 11, 12):
        return o + 8
    if t == 8:
        _, o2 = read_str(b, o)
        return o2
    if t == 9:
        at = U32.unpack_from(b, o)[0]
        n = U64.unpack_from(b, o + 4)[0]
        o += 12
        for _ in range(n):
            o = skip_val(b, o, at)
        return o
    raise SystemExit(f"bad type {t}")


def header_end_and_tensors(path):
    with open(path, "rb") as f:
        head = f.read(64 << 20)
    nt = U64.unpack_from(head, 8)[0]
    nkv = U64.unpack_from(head, 16)[0]
    o = 24
    for _ in range(nkv):
        _, o = read_str(head, o)
        o = skip_val(head, o + 4, U32.unpack_from(head, o)[0])
    infos = {}
    for _ in range(nt):
        name, o = read_str(head, o)
        nd = U32.unpack_from(head, o)[0]
        dims = struct.unpack_from("<" + "Q" * nd, head, o + 4)
        dt = U32.unpack_from(head, o + 4 + 8 * nd)[0]
        off = U64.unpack_from(head, o + 4 + 8 * nd + 4)[0]
        o += 4 + 8 * nd + 4 + 8
        infos[name] = (dims, dt, off)
    return infos, (o + ALIGN - 1) // ALIGN * ALIGN


def deq_q8_0(raw, n):
    d = np.frombuffer(raw, dtype=np.uint8).reshape(n // 32, 34)
    sc = d[:, :2].view(np.float16).astype(np.float32)
    return (d[:, 2:].view(np.int8).astype(np.float32) * sc).reshape(-1)


def deq_q4_k(raw, n):
    """quants-b11960.c L696-769: y = d*sc[q] - dmin*mn[q], 6-bit sc/mn."""
    nb = n // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = b[:, :2].view(np.float16).astype(np.float32)
    dmin = b[:, 2:4].view(np.float16).astype(np.float32)
    sc = b[:, 4:16]
    qs = b[:, 16:]
    u = sc.view(np.uint32).copy()  # 3 u32 per block; utmp[3] computed
    u3 = ((u[:, 2] >> 4) & 0x0F0F0F0F) | (((u[:, 1] >> 6) & 0x03030303) << 4)
    uaux = u[:, 1] & 0x3F3F3F3F
    u1 = (u[:, 2] & 0x0F0F0F0F) | (((u[:, 0] >> 6) & 0x03030303) << 4)
    u2 = uaux
    u0 = u[:, 0] & 0x3F3F3F3F
    scales = np.stack([u0, u1], 1).view(np.uint8)  # (nb, 8)
    mins = np.stack([u2, u3], 1).view(np.uint8)
    q = np.empty((nb, 256), np.float32)
    for j in range(4):
        q[:, 64 * j:64 * j + 32] = qs[:, 32 * j:32 * j + 32] & 0xF
        q[:, 64 * j + 32:64 * j + 64] = qs[:, 32 * j:32 * j + 32] >> 4
    g = np.arange(256) // 32
    return (d * scales[:, g] * q - dmin * mins[:, g]).reshape(-1)


def deq_q3_k(raw, n):
    """quants-b11960.c L617-694: 2-bit base + hmask high bit, 16 int8 scales-32."""
    nb = n // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 110)
    hm = b[:, :32]
    qs = b[:, 32:96]
    sc = b[:, 96:108]
    d = b[:, 108:110].view(np.float16).astype(np.float32)
    q = np.empty((nb, 256), np.float32)
    m = 1
    for j in range(2):
        base = qs[:, 32 * j:32 * j + 32].astype(np.int16)
        h = hm
        for k, sh in enumerate((0, 2, 4, 6)):
            seg = (j * 128) + k * 32
            two = (base >> sh) & 3
            high = (h.astype(np.int16) & m) != 0
            q[:, seg:seg + 32] = np.where(high, two, two - 4)
            m <<= 1
    aux = sc.view(np.uint32).copy()  # 3 u32; auxs[3] computed
    a0, a1, a2 = aux[:, 0], aux[:, 1], aux[:, 2]
    n0 = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4)
    n1 = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4)
    n2 = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4)
    n3 = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4)
    scales = np.stack([n0, n1, n2, n3], 1).view(np.int8).astype(np.float32) - 32.0
    g = np.arange(256) // 16
    return (d * scales[:, g] * q).reshape(-1)


def load_tensor(name):
    for path in SHARDS:
        infos, data_start = header_end_and_tensors(path)
        if name in infos:
            dims, dt, off = infos[name]
            n = 1
            for x in dims:
                n *= x
            with open(path, "rb") as f:
                f.seek(data_start + off)
                if dt == DT_F32:
                    arr = np.frombuffer(f.read(n * 4), np.float32, count=n).astype(np.float32)
                elif dt == DT_F16:
                    arr = np.frombuffer(f.read(n * 2), np.float16, count=n).astype(np.float32)
                elif dt == DT_Q8_0:
                    arr = deq_q8_0(f.read(n // 32 * 34), n)
                elif dt == DT_Q3_K:
                    arr = deq_q3_k(f.read(n // 256 * 110), n)
                elif dt == DT_Q4_K:
                    arr = deq_q4_k(f.read(n // 256 * 144), n)
                else:
                    raise SystemExit(f"{name}: dtype {dt} not implemented")
            a = arr.reshape(tuple(reversed(dims)))
            print(f"{name}: dims={dims} dt={dt} mean={a.mean():+.4f} std={a.std():.4f}")
            return a
    raise SystemExit(f"{name} missing")


# ---------------- torch transcription (reference math, fp32) ----------------

def torch_kda(hs, W, beta_raw, g_t, H=64, Dh=128):
    B, T, _ = hs.shape
    q = hs @ W["q"].T
    k = hs @ W["k"].T
    v = hs @ W["v"].T
    qkv = torch.cat([q, k, v], -1).transpose(1, 2)  # (B, 3*D, T)
    cw = torch.cat([W["cq"], W["ck"], W["cv"]], 0).unsqueeze(1)  # (3D,1,4)
    qkv = F.conv1d(qkv, cw, padding=3, groups=qkv.shape[1])[:, :, :T]
    qkv = F.silu(qkv).transpose(1, 2)
    q, k, v = qkv.split([H * Dh] * 3, -1)
    q = q.view(B, T, H, Dh)
    k = k.view(B, T, H, Dh)
    v = v.view(B, T, H, Dh)
    beta = torch.sigmoid(beta_raw)
    g = -5.0 * torch.sigmoid(g_t)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q * (Dh ** -0.5)
    S = torch.zeros(B, H, Dh, Dh)
    outs = []
    for i in range(T):
        gi = g[:, i, :, :, None].exp()
        bi = beta[:, i, :, None, None]
        S = S * gi
        kv = (S * k[:, i, :, :, None]).sum(-2)
        delta = (v[:, i] - kv) * bi.squeeze(-1)
        S = S + k[:, i, :, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, i, :, :, None]).sum(-2))
    o = torch.stack(outs, 1)
    gate = (hs @ W["ga"].T) @ W["gb"].T
    gate = gate.view(B, T, H, Dh)
    var = (o * o).mean(-1, keepdim=True)
    o = o * torch.rsqrt(var + 1e-5) * W["norm"] * torch.sigmoid(gate)
    return o.reshape(B, T, -1) @ W["o"].T


# ---------------- numpy replica (independent) ----------------

def silu(x):
    return x / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)


def replica_kda(hs, W, beta_raw, g_t, H=64, Dh=128):
    B, T, _ = hs.shape
    q = hs @ W["q"].T
    k = hs @ W["k"].T
    v = hs @ W["v"].T
    D = H * Dh
    streams = []
    for s, cw in ((q, W["cq"]), (k, W["ck"]), (v, W["cv"])):
        xs = s.transpose(0, 2, 1)  # (B, D, T)
        xp = np.pad(xs, ((0, 0), (0, 0), (3, 0)))[:, :, :T + 0]  # causal pad
        # out[t] = sum_{p=0..3} cw[c,p] * xpadded[t-3+p] ; xpadded has 3 lead zeros
        full = np.pad(xs, ((0, 0), (0, 0), (3, 0)))
        o = sum(cw[None, :, p:p + 1] * full[:, :, p:p + T] for p in range(4))
        streams.append(silu(o).transpose(0, 2, 1))
    q, k, v = (s.reshape(B, T, H, Dh) for s in streams)
    beta = 1.0 / (1.0 + np.exp(-beta_raw.astype(np.float64))).astype(np.float32)
    g = (-5.0 / (1.0 + np.exp(-g_t.astype(np.float64)))).astype(np.float32)
    q = q / np.sqrt((q.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6).astype(np.float32)
    k = k / np.sqrt((k.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6).astype(np.float32)
    q = (q.astype(np.float64) * (Dh ** -0.5)).astype(np.float32)
    S = np.zeros((B, H, Dh, Dh), np.float32)
    outs = []
    for i in range(T):
        S = S * np.exp(g[:, i, :, :, None].astype(np.float64)).astype(np.float32)
        kv = (S * k[:, i, :, :, None]).sum(-2)
        delta = (v[:, i] - kv) * beta[:, i, :, None]
        S = S + k[:, i, :, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, i, :, :, None]).sum(-2))
    o = np.stack(outs, 1)
    gate = ((hs @ W["ga"].T) @ W["gb"].T).reshape(B, T, H, Dh)
    var = (o.astype(np.float64) ** 2).mean(-1, keepdims=True)
    o = o * (1.0 / np.sqrt(var + 1e-5)).astype(np.float32) * W["norm"]
    o = o * (1.0 / (1.0 + np.exp(-gate.astype(np.float64)))).astype(np.float32)
    return (o.reshape(B, T, -1) @ W["o"].T).astype(np.float32)


def main():
    torch.manual_seed(11)
    np.random.seed(11)
    P = "blk.4."
    W = {
        "q": load_tensor(P + "attn_q.weight"),
        "k": load_tensor(P + "attn_k.weight"),
        "v": load_tensor(P + "attn_v.weight"),
        "o": load_tensor(P + "attn_output.weight"),
        "cq": load_tensor(P + "ssm_conv1d_q.weight").reshape(8192, 4),
        "ck": load_tensor(P + "ssm_conv1d_k.weight").reshape(8192, 4),
        "cv": load_tensor(P + "ssm_conv1d_v.weight").reshape(8192, 4),
        "beta": load_tensor(P + "ssm_beta.weight"),
        "fa": load_tensor(P + "ssm_f_a.weight"),
        "fb": load_tensor(P + "ssm_f_b.weight"),
        "dt": load_tensor(P + "ssm_dt.bias"),
        "A": load_tensor(P + "ssm_a"),
        "ga": load_tensor(P + "ssm_g_a.weight"),
        "gb": load_tensor(P + "ssm_g_b.weight"),
        "norm": load_tensor(P + "ssm_norm.weight"),
    }
    T = 16
    hs = np.random.randn(1, T, 4096).astype(np.float32)  # O(1): real hidden-state scale
    beta_raw = hs @ W["beta"].T  # (1,T,64)
    fg = ((hs @ W["fa"].T) @ W["fb"].T + W["dt"]).reshape(1, T, 64, 128)
    decay = np.exp(W["A"].astype(np.float64)).astype(np.float32).reshape(1, 1, 64, 1)
    g_t = (decay * fg).astype(np.float32)  # sigmoid applied inside cores

    with torch.no_grad():
        Wt = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in W.items()}
        ref = torch_kda(torch.from_numpy(hs.copy()), Wt,
                        torch.from_numpy(beta_raw.copy()), torch.from_numpy(g_t.copy()))
        ref = ref.numpy()
    rep = replica_kda(hs, W, beta_raw, g_t)
    d = np.abs(ref - rep)
    print(f"out std: ref {ref.std():.5f} rep {rep.std():.5f}")
    print(f"max |d| = {d.max():.3e}, mean |d| = {d.mean():.3e}")
    ok = bool(np.allclose(ref, rep, atol=1e-4))
    print("GATE:", f"PASS — KDA replica matches transcription (atol 1e-4, max {d.max():.2e})"
          if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
