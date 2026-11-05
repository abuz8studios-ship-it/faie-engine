"""S1 slice 3: GLM noaux_tc router replica gate.

Reference: Glm5NextTextTopkRouter.forward (modeling_glm5_next.py lines
157-182), transcribed verbatim to torch. Replica: independent numpy
implementation. Both run on REAL weights (blk.4.ffn_gate_inp dequantized
from the GGUF + exp_probs_b) over 64 seeded hidden vectors.

Gate: index sets identical, weights allclose 1e-5, weights sum to 2.5,
bias path proven live. Exit 0 = PASS.
"""
import os
import struct
import sys
from types import SimpleNamespace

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
    data_start = (o + ALIGN - 1) // ALIGN * ALIGN
    return infos, data_start


# GGML dtype ids (ggml.h)
DT_F32, DT_F16, DT_Q8_0 = 0, 1, 8


def load_tensor(name):
    for path in SHARDS:
        infos, data_start = header_end_and_tensors(path)
        if name in infos:
            dims, dt, off = infos[name]
            n_elem = 1
            for d in dims:
                n_elem *= d
            with open(path, "rb") as f:
                f.seek(data_start + off)
                if dt == DT_F32:
                    raw = f.read(n_elem * 4)
                    arr = np.frombuffer(raw, dtype=np.float32, count=n_elem)
                elif dt == DT_Q8_0:
                    nblocks = n_elem // 32
                    raw = f.read(nblocks * 34)
                    d = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 34)
                    scales = d[:, :2].view(np.float16).astype(np.float32)
                    qs = d[:, 2:].view(np.int8).astype(np.float32)
                    arr = (qs * scales).reshape(-1)
                else:
                    raise SystemExit(f"{name}: unsupported dtype {dt}")
            print(f"{name}: dims={dims} dtype={dt} n={n_elem} shard={os.path.basename(path)}")
            return arr.reshape(tuple(reversed(dims)))
    raise SystemExit(f"{name} missing from all shards")


class RefRouter(torch.nn.Module):
    """Verbatim transcription of Glm5NextTextTopkRouter.forward (L157-182)."""

    def forward(self, hs, weight, bias, top_k, n_group, topk_group, norm, scale):
        n_exp = weight.shape[0]
        router_logits = F.linear(hs.float(), weight.float())
        scores = router_logits.sigmoid()
        scores_for_choice = scores + bias
        group_scores = (scores_for_choice.view(-1, n_group, n_exp // n_group)
                        .topk(2, dim=-1)[0].sum(dim=-1))
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (group_mask.unsqueeze(-1)
                      .expand(-1, n_group, n_exp // n_group).reshape(-1, n_exp))
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        topk_indices = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if norm:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * scale
        return topk_indices, topk_weights


def replica_router(hs, weight, bias, top_k, n_group, topk_group, norm, scale):
    """Independent numpy implementation of the same math."""
    n_exp = weight.shape[0]
    logits = hs.astype(np.float32) @ weight.astype(np.float32).T
    scores = 1.0 / (1.0 + np.exp(-logits))
    sfc = scores + bias[None, :]
    g = sfc.reshape(-1, n_group, n_exp // n_group)
    part = np.partition(g, -2, axis=-1)[:, :, -2:]
    group_scores = part.sum(axis=-1)
    gsel = np.argpartition(group_scores, -topk_group, axis=-1)[:, -topk_group:]
    mask = np.zeros_like(group_scores, dtype=bool)
    np.put_along_axis(mask, gsel, True, axis=-1)
    full = np.repeat(mask, n_exp // n_group, axis=1)
    sfc = np.where(full, sfc, -np.inf)
    idx = np.argpartition(sfc, -top_k, axis=-1)[:, -top_k:]
    w = scores[np.arange(scores.shape[0])[:, None], idx]
    if norm:
        w = w / (w.sum(axis=-1, keepdims=True) + 1e-20)
    return idx, (w * scale).astype(np.float32)


def main():
    torch.manual_seed(7)
    np.random.seed(7)
    W = load_tensor("blk.4.ffn_gate_inp.weight")      # [288, 4096]
    B = load_tensor("blk.4.exp_probs_b.bias")         # [288]
    assert W.shape == (288, 4096), W.shape
    assert B.shape == (288,), B.shape
    hs = np.random.randn(64, 4096).astype(np.float32)

    ref = RefRouter()
    with torch.no_grad():
        ri, rw = ref(torch.from_numpy(hs), torch.from_numpy(W), torch.from_numpy(B),
                     8, 1, 1, True, 2.5)
    ri, rw = ri.numpy(), rw.numpy()
    ni, nw = replica_router(hs, W, B, 8, 1, 1, True, 2.5)

    # order-invariant strict compare: sort by expert index
    def canon(idx, w):
        order = np.argsort(idx, axis=-1)
        return (np.take_along_axis(idx, order, -1),
                np.take_along_axis(w, order, -1))

    ri_c, rw_c = canon(ri, rw)
    ni_c, nw_c = canon(ni, nw)
    idx_exact = np.array_equal(ri_c, ni_c)
    w_close = np.allclose(rw_c, nw_c, atol=1e-5)
    maxdw = float(np.abs(rw_c - nw_c).max())
    sums = nw.sum(axis=-1)
    sums_ok = bool(np.allclose(sums, 2.5, atol=1e-4))
    valid = bool(((ni >= 0) & (ni < 288)).all()) and len({tuple(sorted(r)) for r in ni}) > 1
    # bias path live? zero the bias and count changed selections
    ni0, _ = replica_router(hs, W, np.zeros_like(B), 8, 1, 1, True, 2.5)
    changed = int((canon(ni, nw)[0] != canon(ni0, nw)[0]).any(axis=-1).sum())
    print(f"indices bit-exact: {idx_exact}")
    print(f"weights allclose 1e-5: {w_close} (max |d| = {maxdw:.2e})")
    print(f"weights sum to 2.5: {sums_ok} (min {sums.min():.5f}, max {sums.max():.5f})")
    print(f"selections valid + varied: {valid}")
    print(f"bias changes selections on {changed}/64 vectors (bias path live: {changed > 0})")
    ok = idx_exact and w_close and sums_ok and valid and changed > 0
    print("GATE:", "PASS — replica matches transcribed reference on real weights"
          if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
