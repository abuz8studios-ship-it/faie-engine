"""S1 slice 5: MLA + DSA-indexer gate (sparse layers, e.g. blk.19).

Reference: Glm5NextTextAttention + Glm5NextTextIndexer (modeling_glm5_next.py
L773-1101), transcribed to torch. Replica: independent numpy. Both on REAL
blk.19 weights, T=132 (33 pools), no cache, all-valid mask. Two configs:
K=2048 (all-select + tail path) and K=16 override (real top-k competition).

Gate: index SETS exact per query, outputs allclose 1e-4. Exit 0 = PASS.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor

NH, HD, IH, ID = 64, 256, 32, 128
KPOOL, TOPK = 4, 2048


def torch_indexer(hs, qr, W, topk):
    B, S, _ = hs.shape
    q = (qr @ W["wqb"].T).view(B, S, IH, ID)
    k = F.layer_norm(hs @ W["wk"].T, (ID,), W["knw"], W["knb"], 1e-6)
    gs = hs @ W["gate"].T
    valid = torch.ones(B, S, 1)
    packed = torch.cat([k, gs, valid], -1)
    keys, gsc, vld = packed.split([ID, ID, 1], -1)
    vld = vld.bool().squeeze(-1)
    npools = (S + KPOOL - 1) // KPOOL
    first = vld.long().argmax(-1)
    offs = torch.arange(npools * KPOOL).view(1, npools, KPOOL)
    pidx = first[:, None, None] + offs
    safe = pidx.clamp(0, S - 1)
    bi = torch.arange(B)[:, None, None]
    gk = keys[bi, safe]
    gg = gsc[bi, safe]
    gv = vld[bi, safe] & (pidx < S)
    pvalid = gv.all(-1)
    pidx = pidx.masked_fill(~gv, -1)
    logits = gg.float() + W["ape"].float()[None, None]
    logits = logits.masked_fill(~gv[..., None], float("-inf"))
    probs = torch.nan_to_num(logits.softmax(2)).to(gk.dtype)
    pkeys = (probs * gk).sum(2)
    keep = pvalid.any(0)
    pkeys, pidx, pvalid = pkeys[:, keep], pidx[:, keep], pvalid[:, keep]
    scores = torch.matmul(q.float(), pkeys.transpose(-1, -2).float().unsqueeze(1))
    scores = F.relu(scores * (ID ** -0.5))
    weights = (hs @ W["proj"].T).float() * (IH ** -0.5)
    iscores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
    kvpos = torch.arange(S)
    qpos = torch.arange(S)
    causal = kvpos[None, None, :] <= qpos[None, :, None]
    visible = causal & vld[:, None, :]
    pend = pidx[..., -1].clamp(0, S - 1)
    pvis = visible.gather(-1, pend[:, None, :].expand(B, S, -1))
    vcand = pvis & pvalid[:, None]
    iscores = iscores.masked_fill(~vcand, float("-inf"))
    selk = min(topk // KPOOL, iscores.shape[-1])
    sel = iscores.topk(selk, -1).indices
    sel_valid = vcand.gather(-1, sel)
    sel_idx = pidx[bi, sel]
    out = sel_idx.flatten(-2).masked_fill(
        ~sel_valid[..., None].expand_as(sel_idx).flatten(-2), -1)
    # tail
    vc = visible.long().sum(-1)
    tc = vc.remainder(KPOOL)
    toff = torch.arange(KPOOL - 1)
    tstart = first[:, None] + vc - tc
    tidx = tstart[..., None] + toff
    tvalid = (toff[None, None, :] < tc[..., None]) & tidx.lt(S)
    tvis = visible.gather(-1, tidx.clamp(0, S - 1))
    tidx = tidx.masked_fill(~(tvalid & tvis), -1)
    out = torch.cat([out, tidx], -1)
    out = F.pad(out, (0, topk + KPOOL - 1 - out.shape[-1]), value=-1)
    return out[..., :topk + KPOOL - 1].to(torch.int32)


def torch_mla(hs, W, topk_idx):
    B, S, _ = hs.shape
    qr = hs @ W["qa"].T
    qr = qr * torch.rsqrt((qr * qr).mean(-1, keepdim=True) + 1e-5) * W["qan"]
    q = (qr @ W["qb"].T).view(B, S, NH, HD).transpose(1, 2)
    kv = hs @ W["kva"].T
    kv = kv * torch.rsqrt((kv * kv).mean(-1, keepdim=True) + 1e-5) * W["kan"]
    k = torch.einsum("bsv,hvd->bshd", kv, W["kb"]).transpose(1, 2)
    v = torch.einsum("bsv,hdv->bshd", kv, W["vb"]).transpose(1, 2)
    KV = S
    sc = torch.zeros(B, S, KV, dtype=torch.int32)
    sc.scatter_add_(-1, topk_idx.clamp(0, KV - 1).long(),
                    ((topk_idx >= 0) & (topk_idx < KV)).to(torch.int32))
    mask = torch.where(sc.ne(0).unsqueeze(1), 0.0, float("-inf"))
    w = torch.matmul(q, k.transpose(2, 3)) * (HD ** -0.5) + mask
    w = torch.softmax(w.float(), -1)
    o = torch.matmul(w, v).transpose(1, 2).reshape(B, S, -1)
    return o @ W["o"].T


def np_indexer(hs, qr, W, topk):
    B, S, _ = hs.shape
    q = (hs @ W["wqb"].T if False else qr @ W["wqb"].T).reshape(B, S, IH, ID)
    kw = hs @ W["wk"].T
    kw = ((kw - kw.mean(-1, keepdims=True)) /
          np.sqrt(((kw - kw.mean(-1, keepdims=True)) ** 2).mean(-1, keepdims=True) + 1e-6)
          * W["knw"] + W["knb"])
    gs = hs @ W["gate"].T
    packed = np.concatenate([kw, gs, np.ones((B, S, 1))], -1)
    keys, gsc = packed[..., :ID], packed[..., ID:2 * ID]
    vld = packed[..., -1].astype(bool)
    npools = (S + KPOOL - 1) // KPOOL
    first = np.argmax(vld.astype(np.int64), -1)
    pidx = first[:, None, None] + np.arange(npools * KPOOL).reshape(1, npools, KPOOL)
    safe = np.clip(pidx, 0, S - 1)
    bi = np.arange(B)[:, None, None]
    gk, gg = keys[bi, safe], gsc[bi, safe]
    gv = vld[bi, safe] & (pidx < S)
    pvalid = gv.all(-1)
    pidx = np.where(gv, pidx, -1)
    logits = np.where(gv[..., None], gg + W["ape"][None, None], -np.inf)
    logits = logits - logits.max(2, keepdims=True)
    e = np.exp(np.where(np.isneginf(logits), 0, logits))
    probs = np.nan_to_num(e / e.sum(2, keepdims=True))
    pkeys = (probs * gk).sum(2)
    keep = pvalid.any(0)
    pkeys, pidx, pvalid = pkeys[:, keep], pidx[:, keep], pvalid[:, keep]
    scores = np.maximum((q @ pkeys.transpose(0, 2, 1)[:, None]) * (ID ** -0.5), 0)
    weights = (hs @ W["proj"].T) * (IH ** -0.5)
    iscores = (weights[:, :, None, :] @ scores).squeeze(-2)
    causal = np.arange(S)[None, None, :] <= np.arange(S)[None, :, None]
    visible = causal & vld[:, None, :]
    pend = np.clip(pidx[..., -1], 0, S - 1)
    pvis = np.take_along_axis(visible, pend[:, None, :], -1)
    vcand = pvis & pvalid[:, None]
    iscores = np.where(vcand, iscores, -np.inf)
    selk = min(topk // KPOOL, iscores.shape[-1])
    sel = np.argsort(-iscores, -1)[:, :, :selk]
    sel_valid = np.take_along_axis(vcand, sel, -1)
    sel_idx = pidx[bi, sel]
    out = np.where(sel_valid[..., None], sel_idx, -1).reshape(B, S, -1)
    vc = visible.astype(np.int64).sum(-1)
    tc = vc % KPOOL
    toff = np.arange(KPOOL - 1)
    tstart = first[:, None] + vc - tc
    tidx = tstart[..., None] + toff
    tvalid = (toff[None, None, :] < tc[..., None]) & (tidx < S)
    tvis = np.take_along_axis(visible, np.clip(tidx, 0, S - 1), -1)
    tidx = np.where(tvalid & tvis, tidx, -1)
    out = np.concatenate([out, tidx], -1)
    pad = (topk + KPOOL - 1) - out.shape[-1]
    if pad > 0:
        out = np.pad(out, ((0, 0), (0, 0), (0, pad)), constant_values=-1)
    return out[..., :topk + KPOOL - 1].astype(np.int32)


def np_mla(hs, W, topk_idx):
    B, S, _ = hs.shape
    qr = hs @ W["qa"].T
    qr = qr / np.sqrt((qr ** 2).mean(-1, keepdims=True) + 1e-5) * W["qan"]
    q = (qr @ W["qb"].T).reshape(B, S, NH, HD).transpose(0, 2, 1, 3)
    kv = hs @ W["kva"].T
    kv = kv / np.sqrt((kv ** 2).mean(-1, keepdims=True) + 1e-5) * W["kan"]
    k = np.einsum("bsv,hvd->bshd", kv, W["kb"]).transpose(0, 2, 1, 3)
    v = np.einsum("bsv,hdv->bshd", kv, W["vb"]).transpose(0, 2, 1, 3)
    KV = S
    sc = np.zeros((B, S, KV), np.int32)
    safe = np.clip(topk_idx, 0, KV - 1)
    ok = (topk_idx >= 0) & (topk_idx < KV)
    np.add.at(sc, (np.arange(B)[:, None, None], np.arange(S)[None, :, None], safe), ok)
    mask = np.where(sc[:, None] != 0, 0.0, -np.inf).astype(np.float32)
    w = (q @ k.transpose(0, 1, 3, 2)) * (HD ** -0.5) + mask
    w = w - w.max(-1, keepdims=True)
    e = np.exp(w, dtype=np.float64)
    w = (e / e.sum(-1, keepdims=True)).astype(np.float32)
    o = (w @ v).transpose(0, 2, 1, 3).reshape(B, S, -1)
    return (o @ W["o"].T).astype(np.float32)


def main():
    torch.manual_seed(13)
    np.random.seed(13)
    P = "blk.19."
    W = {
        "qa": load_tensor(P + "attn_q_a.weight"),
        "qan": load_tensor(P + "attn_q_a_norm.weight"),
        "qb": load_tensor(P + "attn_q_b.weight"),
        "kva": load_tensor(P + "attn_kv_a_mqa.weight"),
        "kan": load_tensor(P + "attn_kv_a_norm.weight"),
        "kb": load_tensor(P + "attn_k_b.weight"),
        "vb": load_tensor(P + "attn_v_b.weight"),
        "o": load_tensor(P + "attn_output.weight"),
        "wqb": load_tensor(P + "indexer.attn_q_b.weight"),
        "wk": load_tensor(P + "indexer.attn_k.weight"),
        "knw": load_tensor(P + "indexer.k_norm.weight"),
        "knb": load_tensor(P + "indexer.k_norm.bias"),
        "proj": load_tensor(P + "indexer.proj.weight"),
        "ape": load_tensor(P + "indexer_compressor_ape.weight"),
        "gate": load_tensor(P + "indexer_compressor_gate.weight"),
    }
    assert W["qa"].shape == (1536, 4096), W["qa"].shape
    assert W["qb"].shape == (16384, 1536), W["qb"].shape
    assert W["kb"].shape == (64, 512, 256), W["kb"].shape
    assert W["vb"].shape == (64, 256, 512), W["vb"].shape
    S = 132
    hs = np.random.randn(1, S, 4096).astype(np.float32)
    Wt = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in W.items()}
    hst = torch.from_numpy(hs.copy())
    allok = True
    for topk in (2048, 16):
        with torch.no_grad():
            qr = hst @ Wt["qa"].T
            qr = qr * torch.rsqrt((qr * qr).mean(-1, keepdim=True) + 1e-5) * Wt["qan"]
            ti = torch_indexer(hst, qr, Wt, topk).numpy()
            to = torch_mla(hst, Wt, torch.from_numpy(ti.copy())).numpy()
        qrn = hs @ W["qa"].T
        qrn = qrn / np.sqrt((qrn ** 2).mean(-1, keepdims=True) + 1e-5) * W["qan"]
        ni = np_indexer(hs, qrn, W, topk)
        no = np_mla(hs, W, ni)
        # index sets per query (order-insensitive; -1 padding excluded)
        setok = True
        for sqi in range(S):
            if set(ti[0, sqi].tolist()) - {-1} != set(ni[0, sqi].tolist()) - {-1}:
                setok = False
                print(f"  topk={topk} query {sqi}: SET MISMATCH")
                break
        d = np.abs(to - no)
        outok = bool(np.allclose(to, no, atol=1e-4))
        print(f"topk={topk}: sets exact={setok} out allclose={outok} "
              f"(max|d|={d.max():.2e}, std={to.std():.4f})")
        allok = allok and setok and outok
    print("GATE:", "PASS — MLA+indexer replicas match on real weights"
          if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
