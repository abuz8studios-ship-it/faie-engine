"""Shared GGUF tensor reader + dequant for the GLM pack gates.

Dequant transcribed from upstream/quants-b11960.c (Q3_K L617-694,
Q4_K L696-769). Q8_0/F32/F16 are trivial layouts. Dims come back in
numpy (C-order) convention: GGUF stores dims reversed, reshaped here.
"""
import mmap
import os
import struct
import tempfile

import numpy as np

MMAP_ELEMS = 1 << 28  # arrays bigger than 1GB live on anonymous mmap (a 9GB
# np.empty dies in fragmented 30GB+ heaps; OS virtual contiguity always wins)


class _MMArray(np.ndarray):
    pass  # carries its mmap


_MMDIR = r'E:\ABU\.tmpmmap'
os.makedirs(_MMDIR, exist_ok=True)


def _big_empty(n):
    if n <= MMAP_ELEMS:
        return np.empty(n, np.float32)
    tf = tempfile.TemporaryFile(dir=_MMDIR)
    tf.truncate(n * 4)
    mm = mmap.mmap(tf.fileno(), n * 4)
    out = np.ndarray((n,), np.float32, buffer=mm).view(_MMArray)
    out._mm = (mm, tf)  # freed with the array; no leak, no temp file
    return out

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")

MODEL = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored"
SHARDS = [os.path.join(MODEL, "Q3_K_M_fixed",
                       f"GLM-5.3-Flash-Uncensored-Q3_K_M-0000{n}-of-00004.gguf")
          for n in (1, 2, 3, 4)]
ALIGN = 32
DT_F32, DT_F16, DT_Q8_0, DT_Q3_K, DT_Q4_K, DT_Q5_K, DT_Q6_K = 0, 1, 8, 11, 12, 13, 14


def _k4_scales_mins(sc):
    u = sc.view(np.uint32).copy()
    u3 = ((u[:, 2] >> 4) & 0x0F0F0F0F) | (((u[:, 1] >> 6) & 0x03030303) << 4)
    uaux = u[:, 1] & 0x3F3F3F3F
    u1 = (u[:, 2] & 0x0F0F0F0F) | (((u[:, 0] >> 6) & 0x03030303) << 4)
    u2 = uaux
    u0 = u[:, 0] & 0x3F3F3F3F
    return (np.stack([u0, u1], 1).view(np.uint8).astype(np.float32),
            np.stack([u2, u3], 1).view(np.uint8).astype(np.float32))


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


CHUNK_BLOCKS = 1 << 12  # dequant in <=1M-elem pieces (4MB temps; 64MB chunks
# died in fragmented 30GB+ heaps even with 60GB system-free, 2026-10-31)


def deq_q8_0(raw, n):
    nb = n // 32
    out = _big_empty(n)
    d = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    for s in range(0, nb, CHUNK_BLOCKS):
        c = d[s:s + CHUNK_BLOCKS]
        sc = c[:, :2].view(np.float16).astype(np.float32)
        out[s * 32:(s + len(c)) * 32] = (c[:, 2:].view(np.int8).astype(np.float32) * sc).reshape(-1)
    return out


def deq_q4_k(raw, n):
    nb = n // 256
    out = _big_empty(n)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    g = np.arange(256) // 32
    for s in range(0, nb, CHUNK_BLOCKS):
        c = b[s:s + CHUNK_BLOCKS]
        m = len(c)
        d = c[:, :2].view(np.float16).astype(np.float32)
        dmin = c[:, 2:4].view(np.float16).astype(np.float32)
        scales, mins = _k4_scales_mins(c[:, 4:16])
        qs = c[:, 16:]
        q = np.empty((m, 256), np.float32)
        for j in range(4):
            q[:, 64 * j:64 * j + 32] = qs[:, 32 * j:32 * j + 32] & 0xF
            q[:, 64 * j + 32:64 * j + 64] = qs[:, 32 * j:32 * j + 32] >> 4
        out[s * 256:(s + m) * 256] = (d * scales[:, g] * q - dmin * mins[:, g]).reshape(-1)
    return out


def deq_q5_k(raw, n):
    """quants-b11960.c L771-849: 4-bit + high bit, same 6-bit sc/mn."""
    nb = n // 256
    out = _big_empty(n)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 176)
    g = np.arange(256) // 32
    for s in range(0, nb, CHUNK_BLOCKS):
        c = b[s:s + CHUNK_BLOCKS]
        mlen = len(c)
        d = c[:, :2].view(np.float16).astype(np.float32)
        dmin = c[:, 2:4].view(np.float16).astype(np.float32)
        qs = c[:, 4:132].astype(np.int16)
        qh = c[:, 132:164].astype(np.int16)
        scales, mins = _k4_scales_mins(c[:, 164:176])
        q = np.empty((mlen, 256), np.float32)
        m = 1
        for j in range(4):
            lo = (qs[:, 32 * j:32 * j + 32] & 0xF) + ((qh & m) != 0) * 16
            m <<= 1
            hi = (qs[:, 32 * j:32 * j + 32] >> 4) + ((qh & m) != 0) * 16
            m <<= 1
            q[:, 64 * j:64 * j + 32] = lo
            q[:, 64 * j + 32:64 * j + 64] = hi
        out[s * 256:(s + mlen) * 256] = (d * scales[:, g] * q - dmin * mins[:, g]).reshape(-1)
    return out


def deq_q6_k(raw, n):
    """quants-b11960.c L851-904: 6-bit quants, 16 int8 scales."""
    nb = n // 256
    out = _big_empty(n)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    g = np.arange(256) // 16
    for s in range(0, nb, CHUNK_BLOCKS):
        c = b[s:s + CHUNK_BLOCKS]
        mlen = len(c)
        ql = c[:, :128].astype(np.int16)
        qh = c[:, 128:192].astype(np.int16)
        scales = c[:, 192:208].view(np.int8).astype(np.float32)
        d = c[:, 208:210].view(np.float16).astype(np.float32)
        q = np.empty((mlen, 256), np.float32)
        for j in range(2):
            o = j * 128
            a, h = ql[:, 64 * j:64 * j + 64], qh[:, 32 * j:32 * j + 32]
            q[:, o:o + 32] = ((a[:, :32] & 0xF) | (((h >> 0) & 3) << 4)) - 32
            q[:, o + 32:o + 64] = ((a[:, 32:64] & 0xF) | (((h >> 2) & 3) << 4)) - 32
            q[:, o + 64:o + 96] = ((a[:, :32] >> 4) | (((h >> 4) & 3) << 4)) - 32
            q[:, o + 96:o + 128] = ((a[:, 32:64] >> 4) | (((h >> 6) & 3) << 4)) - 32
        out[s * 256:(s + mlen) * 256] = (d * scales[:, g] * q).reshape(-1)
    return out


def deq_q3_k(raw, n):
    nb = n // 256
    out = _big_empty(n)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 110)
    g = np.arange(256) // 16
    for s in range(0, nb, CHUNK_BLOCKS):
        c = b[s:s + CHUNK_BLOCKS]
        mlen = len(c)
        hm = c[:, :32]
        qs = c[:, 32:96]
        sc = c[:, 96:108]
        d = c[:, 108:110].view(np.float16).astype(np.float32)
        q = np.empty((mlen, 256), np.float32)
        m = 1
        for j in range(2):
            base = qs[:, 32 * j:32 * j + 32].astype(np.int16)
            for k, sh in enumerate((0, 2, 4, 6)):
                seg = (j * 128) + k * 32
                two = (base >> sh) & 3
                high = (hm.astype(np.int16) & m) != 0
                q[:, seg:seg + 32] = np.where(high, two, two - 4)
                m <<= 1
        aux = sc.view(np.uint32).copy()
        a0, a1, a2 = aux[:, 0], aux[:, 1], aux[:, 2]
        n0 = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4)
        n1 = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4)
        n2 = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4)
        n3 = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4)
        scales = np.stack([n0, n1, n2, n3], 1).view(np.int8).astype(np.float32) - 32.0
        out[s * 256:(s + mlen) * 256] = (d * scales[:, g] * q).reshape(-1)
    return out


QK_BYTES = {DT_Q8_0: 34, DT_Q3_K: 110, DT_Q4_K: 144, DT_Q5_K: 176, DT_Q6_K: 210}
QK_ELEMS = {DT_Q8_0: 32, DT_Q3_K: 256, DT_Q4_K: 256, DT_Q5_K: 256, DT_Q6_K: 256}


def get_tensor_raw(name):
    """Raw quant bytes + (dims, dt) without dequant (for QK-native kernels)."""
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
                    raw = f.read(n * 4)
                elif dt == DT_F16:
                    raw = f.read(n * 2)
                elif dt in QK_BYTES:
                    raw = f.read(n // QK_ELEMS[dt] * QK_BYTES[dt])
                else:
                    raise SystemExit(f"{name}: dtype {dt} not implemented")
            return raw, dims, dt
    raise SystemExit(f"{name} missing")


def load_tensor(name, verbose=True):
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
                elif dt == DT_Q5_K:
                    arr = deq_q5_k(f.read(n // 256 * 176), n)
                elif dt == DT_Q6_K:
                    arr = deq_q6_k(f.read(n // 256 * 210), n)
                else:
                    raise SystemExit(f"{name}: dtype {dt} not implemented")
            a = arr.reshape(tuple(reversed(dims)))
            if verbose:
                print(f"{name}: dims={dims} dt={dt} shape={a.shape} "
                      f"mean={a.mean():+.4f} std={a.std():.4f}")
            return a
    raise SystemExit(f"{name} missing")
