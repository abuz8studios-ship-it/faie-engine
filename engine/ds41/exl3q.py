"""FAIE's EXL3-recipe quantizer (own implementation; exllamav3 / Maya's EXL3 decoder were studied, never run).

The published format a FAIE kernel will read (W_orig is [out n, in k]; y = W_orig x):
  y = svh * H_n( Wq^T ( H_k( suh * x ) ) )      H_* = block Hadamard-128 (orthonormal), suh [k], svh [n] fp16
  Wq [k, n] is coded in 16x16 tiles; a tile is a tail-biting bitstream of 256*K bits (K = k2/2 bits per weight,
  k2 in 2..16), 256 weights; weight p reads the 16-bit state = bits [(p+1)K - 16, (p+1)K) of the ring (MSB-first
  words), value = codebook(state). Tile p -> (row, col) is the tensor-core fragment order (decode_tile below).
Encoder (this file):
  1. rotate: suh = random signs, svh = signs x per-output RMS / codebook RMS x a searched global factor;
     target T = H_k diag(1/suh) W^T diag(1/svh) H_n  (so the codebook sees ~unit-variance, ~Gaussian values)
  2. per tile, Viterbi over the 65,536 states (K new bits a step, cost = squared error), tail-biting closed with a
     second pass constrained to the first pass's wrap bits (exact ring consistency)
  3. LDLQ: rows of T (the k inputs) in 16-row blocks; each block's target gets the error feedback of the blocks before
     it through the block-unit factor of the rotated Hessian (H' = H_k diag(suh) H diag(suh) H_k); H = I without
     calibration data
Everything in fp32/fp64 numpy + numba (CPU). The full-model run belongs on the GPU (same algorithm, one CUDA kernel);
this module is its reference and gate.
"""
import math

import numba as nb
import numpy as np

STATES = 1 << 16


# ---------------------------------------------------------------- codebooks (bit-exact to the published decoder)
def _f16(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def codebook(cb):
    s = np.arange(STATES, dtype=np.uint64)
    if cb == 2:   # sum of the 4 bytes of state * 0x83DCD12D, mapped by one fp16 FMA
        x = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
        h = (1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)).astype(np.float32)
        a = np.float32(np.uint16(0x1EEE).view(np.float16))
        b = np.float32(np.uint16(0xC931).view(np.float16))
        return _f16(h.astype(np.float64) * float(a) + float(b))
    if cb == 1:
        x = (s * np.uint64(0xCBAC1FED)) & np.uint64(0xFFFFFFFF)
    else:
        x = (s * np.uint64(89226354) + np.uint64(64248484)) & np.uint64(0xFFFFFFFF)
    x = (x & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
    lo = (x & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (x >> np.uint64(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    return _f16(lo + hi)


# ---------------------------------------------------------------- tile layout
def tile_order():
    """p -> (r, c) inside a 16x16 tile, the decoder's fragment order."""
    p = np.arange(256)
    lane, j = p >> 3, p & 7
    r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1)
    c = (lane >> 2) + 8 * (j >> 2)
    return r, c


TR, TC = tile_order()


def had128(n):
    h = np.array([[1.0]])
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(128.0)


H128 = had128(128)


def had_rows(a):
    """Block Hadamard-128 along axis 0 of a [k, ...] array."""
    k = a.shape[0]
    return (H128 @ a.reshape(k // 128, 128, -1)).reshape(a.shape) if a.ndim > 1 else (H128 @ a.reshape(-1, 128).T).T.reshape(-1)


def had_cols(a):
    k, n = a.shape
    return (a.reshape(k, n // 128, 128) @ H128.T).reshape(k, n)


# ---------------------------------------------------------------- Viterbi, tail-biting, many tiles in parallel
@nb.njit(parallel=True, cache=True)
def _viterbi(targets, cbv, K, start_hi, ends_out, costs_out, states_out):
    """targets [T, 256]; start_hi [T] = -1 (free start) or the (16-K)-bit high part the first state must have.
    Writes, per tile, the 256 chosen states and the path cost; ends_out = last state."""
    T = targets.shape[0]
    LOW = 16 - K
    NU = 1 << LOW
    NT = 1 << K
    for t in nb.prange(T):
        cost = np.empty(STATES, np.float32)
        back = np.empty((256, NU), np.uint8)
        tgt = targets[t]
        h = start_hi[t]
        for s in range(STATES):
            if h >= 0 and (s >> K) != h:
                cost[s] = np.float32(3.0e38)
            else:
                d = cbv[s] - tgt[0]
                cost[s] = d * d
        minc = np.empty(NU, np.float32)
        for p in range(1, 256):
            # predecessor of s' is (hi t, low u) with u = s' >> K: keep the best t per u
            for u in range(NU):
                best = np.float32(3.4e38)
                bt = 0
                for tt in range(NT):
                    v = cost[(tt << LOW) | u]
                    if v < best:
                        best = v
                        bt = tt
                minc[u] = best
                back[p, u] = bt
            x = tgt[p]
            for s in range(STATES):
                d = cbv[s] - x
                cost[s] = minc[s >> K] + d * d
        # end state: for a tail-biting ring its low (16-K) bits must equal the first state's high bits
        best = np.float32(3.4e38)
        bs = 0
        for s in range(STATES):
            if h >= 0 and (s & (NU - 1)) != h:
                continue
            if cost[s] < best:
                best = cost[s]
                bs = s
        costs_out[t] = best
        ends_out[t] = bs
        s = bs
        states_out[t, 255] = s
        for p in range(255, 0, -1):
            u = s >> K
            s = (back[p, u] << LOW) | u
            states_out[t, p - 1] = s


def encode_tiles(targets, cb, K):
    """targets [T, 256] (fragment order) -> states [T, 256] (a consistent tail-biting ring) and squared error."""
    cbv = codebook(cb)
    T = targets.shape[0]
    tg = np.ascontiguousarray(targets, dtype=np.float32)
    ends = np.empty(T, np.int64)
    costs = np.empty(T, np.float32)
    st = np.empty((T, 256), np.int64)
    _viterbi(tg, cbv, K, np.full(T, -1, np.int64), ends, costs, st)                # pass 1: free
    hi = ends & ((1 << (16 - K)) - 1)                                               # wrap bits it chose
    _viterbi(tg, cbv, K, hi, ends, costs, st)                                       # pass 2: ring closed
    return st, costs


def pack_tile(states, K):
    """256 states (each the previous one shifted by K plus K new bits) -> 8K uint32 words of the ring, MSB first."""
    nbits = 256 * K
    bits = np.zeros(nbits, np.uint8)
    for p in range(256):
        b1 = (p + 1) * K
        for i in range(K):   # the K newest bits of state p are its low K bits, ring bits [b1-K, b1)
            bits[(b1 - K + i) % nbits] = (states[p] >> (K - 1 - i)) & 1
    words = np.zeros(nbits // 32, np.uint32)
    for w in range(nbits // 32):
        v = 0
        for i in range(32):
            v = (v << 1) | int(bits[w * 32 + i])
        words[w] = v
    return words


def tile_states_from_words(t, K):
    """The decoder's state extraction (independent of the encoder): bits [(p+1)K - 16, (p+1)K) of the ring."""
    k2 = 2 * K
    W = 4 * k2
    st = np.empty(256, np.int64)
    for p in range(256):
        b1 = ((p + 1) * k2) // 2 + 128 * k2
        i1, i0 = (b1 - 1) >> 5, (b1 - 16) >> 5
        sh = ((i1 + 1) << 5) - b1
        m = (int(t[i0 % W]) << 32) | int(t[i1 % W])
        st[p] = (m >> sh) & 0xFFFF
    return st


# ---------------------------------------------------------------- LDLQ
def block_unit_upper(Hr, bs=16):
    """H = U D U^T with U block-unit upper (bs x bs identity blocks on the diagonal)."""
    k = Hr.shape[0]
    P = np.arange(k)[::-1]
    Lf = np.linalg.cholesky(Hr[np.ix_(P, P)])            # flipped lower -> upper in original order
    U = Lf[np.ix_(P, P)]
    Ub = np.zeros_like(U)
    for b in range(0, k, bs):
        Db = U[b:b + bs, b:b + bs]
        Ub[:, b:b + bs] = U[:, b:b + bs] @ np.linalg.inv(Db)
    return Ub


def quantize(W, K=2, cb=2, H=None, seed=0, scale_grid=(0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2), log=None):
    """W [n out, k in] (float) -> dict(trellis [k/16, n/16, 8K] u32, suh, svh fp16, K, cb) + the decoded Wq and stats."""
    n, k = W.shape
    assert k % 128 == 0 and n % 128 == 0
    rng = np.random.default_rng(seed)
    W = W.astype(np.float64)
    suh = rng.choice([-1.0, 1.0], size=k)
    sgn = rng.choice([-1.0, 1.0], size=n)
    cbv = codebook(cb)
    cb_rms = float(np.sqrt(np.mean(cbv.astype(np.float64) ** 2)))
    rowrms = np.sqrt(np.mean(W ** 2, axis=1)) + 1e-12
    Hr = None
    if H is not None:   # rotated Hessian on the input side
        Hd = H * np.outer(suh, suh)
        Hr = had_cols(had_rows(Hd))
        Hr = Hr + np.eye(k) * 1e-2 * np.mean(np.diag(Hr))   # damping, as GPTQ/QuIP do
        Ub = block_unit_upper(Hr)

    def target(f):
        svh = _f16(sgn * rowrms / cb_rms * f).astype(np.float64)
        T = (W / svh[:, None] / suh[None, :]).T           # [k, n]
        return had_cols(had_rows(T)), svh

    # global factor: Viterbi on a sample of tiles (no feedback), lowest error in the original space
    best = None
    if len(scale_grid) > 1:
        for f in scale_grid:
            T, svh = target(f)
            tiles = _tiles(T)
            idx = np.random.default_rng(1).choice(len(tiles), size=min(256, len(tiles)), replace=False)
            st, c = encode_tiles(tiles[idx], cb, K)
            # error in the original space scales by svh^2 (Hadamard is orthonormal); weight by the tiles' columns
            cols = _tile_cols(T.shape)[idx]
            e = float(np.sum(c * np.mean(svh[cols] ** 2, axis=1)))
            if log:
                log(f"  scale {f:.2f}: sample err {e:.6g}")
            if best is None or e < best[0]:
                best = (e, f)
    f = best[1] if best else scale_grid[0]
    T, svh = target(f)
    kb, nbk = k // 16, n // 16
    Q = np.zeros_like(T)
    words = np.zeros((kb, nbk, 8 * K), np.uint32)
    E = np.zeros_like(T)
    for b in range(kb):
        rows = slice(b * 16, b * 16 + 16)
        tb = T[rows].copy()
        if Hr is not None and b:
            # feedback: Q_b = quant(W_b + sum_{j<b} U[j, b]^T (W_j - Q_j))
            tb += Ub[: b * 16, rows].T @ E[: b * 16]
        tiles = tb.reshape(16, nbk, 16).transpose(1, 0, 2)[:, TR, TC]   # [nbk, 256] fragment order
        st, _ = encode_tiles(tiles, cb, K)
        q = cbv[st].astype(np.float64)                                    # [nbk, 256]
        blk = np.zeros((nbk, 16, 16))
        blk[:, TR, TC] = q
        Q[rows] = blk.transpose(1, 0, 2).reshape(16, n)
        E[rows] = T[rows] - Q[rows]   # LDLQ feeds back the error against the ORIGINAL rows (QuIP, Thm. 1)
        for c in range(nbk):
            words[b, c] = pack_tile(st[c], K)
    What = dequant(words, _f16(suh), _f16(svh), K, cb, n, k)
    err = W - What
    stats = {"K": K, "cb": cb, "scale": f, "rel_mse": float(np.sum(err ** 2) / np.sum(W ** 2))}
    if H is not None:
        stats["proxy"] = float(np.trace(err @ H @ err.T) / np.trace(W @ H @ W.T))
    return {"trellis": words, "suh": _f16(suh).astype(np.float16), "svh": _f16(svh).astype(np.float16), "K": K,
            "cb": cb}, What, stats


def _tiles(T):
    k, n = T.shape
    return T.reshape(k // 16, 16, n // 16, 16).transpose(0, 2, 1, 3).reshape(-1, 16, 16)[:, TR, TC]


def _tile_cols(shape):
    k, n = shape
    c = np.arange(n).reshape(n // 16, 16)
    return np.broadcast_to(c[None], (k // 16, n // 16, 16)).reshape(-1, 16)


def dequant(words, suh, svh, K, cb, n, k):
    """The format -> W_orig [n, k], through the decoder's own path (state extraction from the words, codebook,
    fragment order, Hadamards, scales): independent of how the encoder produced the states."""
    cbv = codebook(cb)
    kb, nbk = k // 16, n // 16
    Wq = np.zeros((k, n))
    for b in range(kb):
        for c in range(nbk):
            st = tile_states_from_words(words[b, c], K)
            blk = np.zeros((16, 16))
            blk[TR, TC] = cbv[st]
            Wq[b * 16:b * 16 + 16, c * 16:c * 16 + 16] = blk
    # W_orig = diag(svh) H_n Wq^T H_k diag(suh)
    A = had_cols(had_rows(Wq))          # H_k Wq H_n  ([k, n])
    return (A.T * svh.astype(np.float64)[:, None]) * suh.astype(np.float64)[None, :]
