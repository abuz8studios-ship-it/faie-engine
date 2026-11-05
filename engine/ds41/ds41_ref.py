"""FAIE-DS41 reference forward: DeepSeek-V4.1-Flash-1017 on the CPU, straight from the master on G:.

FAIE's own implementation of the published architecture (the master's inference/model.py, kernel.py and engram.py
were studied, not run; no other engine runs). It is the oracle every faster FAIE path is gated against, so it favours
plain, checkable arithmetic over speed:
  hyper-connections (hc_mult 4, Sinkhorn 20)  -> hc_mixes / hc_pre / hc_post
  Engram n-gram lookups (layers 1, 14)        -> EngramHash (compressed token map, prime buckets) + rows read from G:
  sliding-window + compressed sparse attention with the two-level indexer (compress ratios 0/2/1, shared KV/index)
  MoE: sqrtsoftplus router, bias picks / raw scores weigh, top-6 x 1.5, FP4 routed experts, 1 FP8 shared expert
Storage formats are dequantized exactly (st.py); activation quantization is simulated where the published model applies
it (FP8 E4M3 blocks of 32 with power-of-2 scales before every FP8/FP4 GEMM; FP8 window KV; FP4 index keys/queries; FP4
compressed KV with E4M3 group-16 scales), so the fast paths have a faithful target.

  python -I engine/ds41/ds41_ref.py "<prompt text>" [n_tokens] [--chat] [--threads 8]

One forward = the whole sequence from position 0 (prefill semantics). Generation re-runs the forward over the grown
sequence: correct, slow, and labelled as such in its timing. Weights are read layer by layer from G: on every forward
(the OS page cache keeps them warm, reclaimable); FAIE_DS41_CACHE=1 keeps dense weights as fp32 in RAM (~32 GB).
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ds41_config import ROOT, Cfg  # noqa: E402
from st import Master  # noqa: E402


# ---------------------------------------------------------------- simulated activation quantization
def aq8(x, block=32):
    """FP8 E4M3 per `block` along the last dim, scale = 2^ceil(log2(amax / 448)) (ue8m0), quantize-dequantize."""
    sh = x.shape
    v = x.float().reshape(*sh[:-1], sh[-1] // block, block)
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (v / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s
    return q.reshape(sh)


_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _fp4_round(v):
    """Round to the nearest E2M1 value (ties to the even code, as a hardware cast does)."""
    a = v.abs().clamp(max=6.0)
    d = (a.unsqueeze(-1) - _FP4).abs()
    idx = d.argmin(-1)
    # ties: argmin takes the lower index; even code wins exactly when the lower index is even
    lo = idx
    hi = (idx + 1).clamp(max=7)
    tie = (d.gather(-1, hi.unsqueeze(-1)).squeeze(-1) == d.gather(-1, lo.unsqueeze(-1)).squeeze(-1)) & (hi != lo)
    idx = torch.where(tie & (lo % 2 == 1), hi, lo)
    return _FP4[idx] * torch.sign(v)


def aq4(x, block, e4m3_scale=False):
    """FP4 E2M1 per `block`: scale ue8m0 = 2^ceil(log2(amax/6)) (indexer), or E4M3(amax/6) (compressed KV)."""
    sh = x.shape
    v = x.float().reshape(*sh[:-1], sh[-1] // block, block)
    amax = v.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        s = (amax.clamp_min(6 * 2.0**-9) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(6 * 2.0**-126) / 6.0)))
    return (_fp4_round((v / s).clamp(-6.0, 6.0)) * s).reshape(sh)


def bf(x):
    return x.bfloat16().float()


def rms(x, w, eps):
    x = x.float()
    return w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))


# ---------------------------------------------------------------- rope (adjacent pairs as complex numbers)
def freqs(dim, n, original, base, factor, beta_fast, beta_slow):
    f = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    if original > 0:
        def cdim(rot):
            return dim * math.log(original / (rot * 2 * math.pi)) / (2 * math.log(base))
        lo = max(math.floor(cdim(beta_fast)), 0)
        hi = min(math.ceil(cdim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float64) - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        f = f / factor * (1 - smooth) + f * smooth
    ang = torch.outer(torch.arange(n, dtype=torch.float64), f).float()
    return torch.polar(torch.ones_like(ang), ang)


def rope(x, fc, inverse=False):
    """x [..., S, (H,) 2k] rotated by fc [S, k]; returns a new tensor."""
    c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2).contiguous())
    f = fc.conj() if inverse else fc
    if c.dim() == 3:   # [S, H, k]
        f = f.unsqueeze(1)
    return torch.view_as_real(c * f).flatten(-2)


# ---------------------------------------------------------------- engram hashing (published layout, own code)
class EngramHash:
    def __init__(self, cfg: Cfg, tokenizer_path):
        from sympy import isprime
        self.cfg = cfg
        self.map, nv = compressed_token_map(tokenizer_path)
        if nv != cfg.engram_compressed_vocab_size:
            raise RuntimeError(f"compressed vocab {nv} != config {cfg.engram_compressed_vocab_size}: hashes would be wrong")
        self.pad = int(self.map[cfg.engram_pad_id])
        seen, primes = set(), []
        for _ in cfg.engram_layer_ids:
            per = []
            for _ in range(cfg.engram_max_ngram_size - 1):
                cur, sizes = cfg.engram_vocab_size - 1, []
                for _ in range(cfg.engram_n_heads):
                    cand = cur + 1
                    while not isprime(cand) or cand in seen:
                        cand += 1
                    cur = cand
                    seen.add(cand)
                    sizes.append(cand)
                per.append(sizes)
            primes.append(per)
        self.primes = np.array(primes, dtype=np.int64)            # [layers, ngram-1, heads]
        flat = self.primes.reshape(len(primes), -1)
        self.offsets = np.concatenate([np.zeros((flat.shape[0], 1), np.int64), np.cumsum(flat, 1)[:, :-1]], 1)
        self.table_rows = flat.sum(1)                              # must equal engram_num_embeddings
        bound = max(1, (np.iinfo(np.int64).max // nv) // 2)
        self.mult = np.stack([np.random.default_rng(10007 * L).integers(0, bound, size=(cfg.engram_max_ngram_size,),
                                                                        dtype=np.int64) * 2 + 1
                              for L in cfg.engram_layer_ids])     # [layers, max_ngram]

    def __call__(self, ids):
        """ids [S] -> hash rows [S, layers, (max_ngram-1)*heads] (row indices into each layer's table)."""
        c = self.map[np.asarray(ids)]
        S, N = len(c), self.cfg.engram_max_ngram_size
        toks = np.full((S, N), self.pad, dtype=np.int64)
        for sh in range(N):
            toks[sh:, sh] = c[: S - sh]
        out = []
        for L in range(len(self.cfg.engram_layer_ids)):
            prod = toks * self.mult[L]                             # int64, bounded by construction
            roll, cols = prod[:, 0], []
            for i in range(1, N):
                roll = np.bitwise_xor(roll, prod[:, i])
                cols.append(roll[:, None] % self.primes[L, i - 1][None, :])
            out.append(np.concatenate(cols, 1) + self.offsets[L])
        return np.stack(out, 1)


def compressed_token_map(tokenizer_path):
    """Every token id -> a smaller id; tokens that normalize alike (case, accents, spacing) share one. Cached as .npy."""
    cache = os.path.join(HERE, "engram_token_map.npy")
    if os.path.isfile(cache):
        m = np.load(cache)
        return m, int(m.max()) + 1
    from tokenizers import Regex, Tokenizer, normalizers
    tok = Tokenizer.from_file(tokenizer_path)
    sent = ""
    norm = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
                                 normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                                 normalizers.Replace(Regex(r"^ $"), sent), normalizers.Strip(),
                                 normalizers.Replace(sent, " ")])
    key2, out = {}, np.zeros(tok.get_vocab_size(with_added_tokens=True), dtype=np.int64)
    for i in range(len(out)):
        text = tok.decode([i], skip_special_tokens=False)
        if "�" in text:
            key = tok.id_to_token(i)
        else:
            n = norm.normalize_str(text)
            key = n if n else text
        out[i] = key2.setdefault(key, len(key2))
    np.save(cache, out)
    return out, len(key2)


# ---------------------------------------------------------------- the model
class DS41:
    def __init__(self, cfg=None, master=None, cache_dense=None, log=print):
        self.c = cfg or Cfg.load()
        self.M = master or Master()
        self.log = log
        # off by default: GLM serving locks ~89 GB of RAM on restart; this oracle must never hold RAM it needs
        self.cache_dense = os.environ.get("FAIE_DS41_CACHE") == "1" if cache_dense is None else cache_dense
        self._w = {}
        self.eh = EngramHash(self.c, os.path.join(ROOT, "tokenizer.json"))
        for L, rows in enumerate(self.eh.table_rows):
            if rows != self.c.engram_num_embeddings[L]:
                raise RuntimeError(f"engram layer {L}: primes sum to {rows}, table has {self.c.engram_num_embeddings[L]}")
        self.stats = {"expert_bytes": 0, "experts": 0, "engram_rows": 0}

    def w(self, name):
        if name in self._w:
            return self._w[name]
        t = self.M.f32(name)
        if self.cache_dense:
            self._w[name] = t
        return t

    def lin8(self, x, name):
        """FP8 (or FP4) weight GEMM with the activation FP8-quantized per 32, as the published model computes it."""
        return bf(aq8(x) @ self.w(name + ".weight").T)

    def linbf(self, x, name):
        return bf(x.float() @ self.w(name + ".weight").T)

    # -- hyper-connections
    def hc_mixes(self, h, p):
        c = self.c
        x = h.flatten(1).float()
        mixes = (x @ self.w(p + "_fn").T) * torch.rsqrt(x.square().mean(-1, keepdim=True) + c.norm_eps)
        sc, base, n = self.w(p + "_scale"), self.w(p + "_base"), c.hc_mult
        pre = torch.sigmoid(mixes[:, :n] * sc[0] + base[:n]) + c.hc_eps
        post = 2 * torch.sigmoid(mixes[:, n:2 * n] * sc[1] + base[n:2 * n])
        comb = (mixes[:, 2 * n:] * sc[2] + base[2 * n:]).view(-1, n, n)
        comb = comb.softmax(-1) + c.hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + c.hc_eps)
        for _ in range(c.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + c.hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + c.hc_eps)
        return pre, post, comb

    @staticmethod
    def hc_pre(h, mix):
        return bf((mix.unsqueeze(-1) * h.float()).sum(1))

    @staticmethod
    def hc_post(x, res, post, comb):
        # y_j = post_j * x + sum_k comb[k, j] * res_k
        return bf(post.unsqueeze(-1) * x.unsqueeze(1) + torch.einsum("skj,skd->sjd", comb, res.float()))

    # -- engram
    def engram(self, h, li, rows):
        c, p = self.c, f"layers.{li}.engram."
        ncol = rows.shape[1]
        flat = rows.reshape(-1)
        raw = self.M.rows(p + "embed.weight", flat)
        sc = self.M.rows(p + "embed.scale", flat)
        self.stats["engram_rows"] += len(flat)
        e = torch.from_numpy(np.ascontiguousarray(raw)).view(torch.float8_e4m3fn).float()
        s = torch.from_numpy(np.ascontiguousarray(sc)).view(torch.float8_e8m0fnu).float()
        e = bf((e.view(len(flat), -1, 32) * s.unsqueeze(-1)).flatten(1)).view(rows.shape[0], ncol * c.engram_head_dim)
        kv = self.lin8(e, p + "wkv")
        key = kv[:, : c.hc_mult * c.dim].view(-1, c.hc_mult, c.dim)
        val = kv[:, c.hc_mult * c.dim:]
        wt = self.w(p + "q_weight") * self.w(p + "k_weight")
        hf = h.float()
        rstd = torch.rsqrt(hf.square().mean(-1) + c.norm_eps) * torch.rsqrt(key.square().mean(-1) + c.norm_eps)
        dot = (hf * wt * key).sum(-1) * rstd * c.dim ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return bf(hf + gate.unsqueeze(-1) * val.unsqueeze(1))

    # -- attention
    def attention(self, x, li, sh, mtp=False):
        c = self.c
        p = f"layers.{li}.attn."
        S, H, hd, rd = x.shape[0], c.n_heads, c.head_dim, c.rope_head_dim
        ratio = c.compress_ratios[li]
        if ratio:
            fc = freqs(rd, S, c.original_seq_len, c.compress_rope_theta, c.rope_factor, c.beta_fast, c.beta_slow)
        else:
            fc = freqs(rd, S, 0, c.rope_theta, c.rope_factor, c.beta_fast, c.beta_slow)
        qr = bf(rms(self.lin8(x, p + "wq_a"), self.w(p + "q_norm.weight"), c.norm_eps))
        q = self.lin8(qr, p + "wq_b").view(S, H, hd)
        q = torch.cat([q[..., :-rd], bf(rope(q[..., -rd:], fc))], -1)
        # sliding window: K = V = the normed latent, RoPE on its tail, FP8 over the whole vector
        kv = bf(rms(self.lin8(x, p + "wkv"), self.w(p + "kv_norm.weight"), c.norm_eps))
        kv = torch.cat([kv[:, :-rd], bf(rope(kv[:, -rd:], fc))], -1)
        kv = bf(aq8(kv))
        pos = torch.arange(S)
        win = torch.arange(S).unsqueeze(0)
        allowed = (win <= pos.unsqueeze(1)) & (win > pos.unsqueeze(1) - c.window_size)   # [S, S] window mask
        keys, mask = kv, allowed
        if ratio:
            ckv, cmask = self.compressed(x, qr, li, S, ratio, fc, sh)
            keys = torch.cat([kv, ckv], 0)
            mask = torch.cat([allowed, cmask], 1)
        # sparse attention with a per-head sink: softmax over the selected keys plus exp(sink)
        sc = torch.einsum("shd,td->sht", q.float(), keys.float()) * hd ** -0.5
        sc = sc.masked_fill(~mask.unsqueeze(1), float("-inf"))
        m = sc.amax(-1, keepdim=True).clamp_min(-1e30)
        e = torch.exp(sc - m)
        sink = self.w(p + "attn_sink").view(1, H, 1)
        den = e.sum(-1, keepdim=True) + torch.exp(sink - m)
        o = torch.einsum("sht,td->shd", e / den, keys.float())
        o = bf(torch.cat([o[..., :-rd], rope(o[..., -rd:], fc, inverse=True)], -1))
        G = c.o_groups
        o = aq8(o.view(S, G, -1))
        wo_a = bf(self.w(p + "wo_a.weight")).view(G, c.o_lora_rank, -1)
        o = bf(torch.einsum("sgd,grd->sgr", o, wo_a))
        return self.lin8(o.flatten(1), p + "wo_b")

    def compressed(self, x, qr, li, S, ratio, fc, sh):
        """Compressed KV rows [S//ratio, hd] (source layers make them, others read the source's) and the mask of which
        of them each query attends to (the indexer's top-k, from this layer if it is an index source)."""
        c = self.c
        p = f"layers.{li}.attn."
        n = S // ratio
        if li in c.kv_source_layers:
            if ratio == 1:
                lat = bf(rms(self.linbf(x, p + "compressor.wkv"), self.w(p + "compressor.norm.weight"), c.norm_eps))
            else:
                xf = x.float()
                kvv = xf @ self.w(p + "compressor.wkv.weight").T
                scv = xf @ self.w(p + "compressor.wgate.weight").T
                kvv = kvv[: n * ratio].view(n, ratio, -1)
                scv = scv[: n * ratio].view(n, ratio, -1)
                lat = bf(rms(bf((kvv * scv.softmax(1)).sum(1)), self.w(p + "compressor.norm.weight"), c.norm_eps))
            gpos = torch.arange(n) * ratio           # a latent stands for the first token of its group
            if n:
                k = bf(rms(self.linbf(lat, p + "indexer.wk"), self.w(p + "indexer.k_norm.weight"), c.norm_eps))
                rdi = c.rope_head_dim
                k = torch.cat([k[:, :-rdi], bf(rope(k[:, -rdi:], fc[gpos]))], -1)
                sh["index_k"] = bf(aq4(k, 32))
                ckv = torch.cat([lat[:, :-rdi], bf(rope(lat[:, -rdi:], fc[gpos]))], -1)
                sh["compress_kv"] = bf(aq4(ckv, 16, e4m3_scale=True))
            else:
                sh["index_k"] = torch.zeros(0, c.index_head_dim)
                sh["compress_kv"] = torch.zeros(0, c.head_dim)
        ckv = sh["compress_kv"][:n]
        lens = (torch.arange(S) + 1) // ratio          # compressed positions visible to each query
        if li in c.index_source_layers:
            if n == 0:
                sel = torch.zeros(S, 0, dtype=torch.bool)
            else:
                rdi, nh = c.rope_head_dim, c.index_n_heads
                q = self.lin8(qr, p + "indexer.wq_b").view(S, nh, c.index_head_dim)
                q = torch.cat([q[..., :-rdi], bf(rope(q[..., -rdi:], fc))], -1)
                q = bf(aq4(q, 32))
                wts = self.linbf(x, p + "indexer.weights_proj") * (c.index_head_dim ** -0.5 * nh ** -0.5)
                ik = sh["index_k"][:n]
                score = (torch.einsum("shd,td->sht", q, ik).relu() * wts.unsqueeze(-1)).sum(1)
                score = score.masked_fill(torch.arange(n).unsqueeze(0) >= lens.unsqueeze(1), float("-inf"))
                if li == c.candidate_source_layer:
                    sh["candidates"] = candidate_blocks(score, lens, c.candidate_topk_blocks, c.candidate_block_size)
                elif 0 <= c.candidate_source_layer < li and "candidates" in sh:
                    score = score.masked_fill(~sh["candidates"][:, :n], float("-inf"))
                k = min(c.index_topk, n)
                top = score.topk(k, -1).indices
                sel = torch.zeros(S, n, dtype=torch.bool).scatter_(1, top, True) & \
                    (torch.arange(n).unsqueeze(0) < lens.unsqueeze(1))
            sh["topk"] = sel
        sel = sh["topk"][:, :n]
        return ckv, sel

    # -- MoE
    def moe(self, x, li):
        c = self.c
        p = f"layers.{li}.ffn."
        sc = x.float() @ self.w(p + "gate.weight").T
        sc = F.softplus(sc).sqrt()
        idx = (sc + self.w(p + "gate.bias")).topk(c.n_activated_experts, -1).indices
        wts = sc.gather(1, idx)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * c.route_scale
        y = torch.zeros(x.shape[0], c.dim)
        for e in sorted(set(idx.flatten().tolist())):
            r, k = torch.where(idx == e)
            y[r] += self.expert(x[r], f"{p}experts.{e}.", wts[r, k].unsqueeze(-1), cache=False)
            self.stats["experts"] += 1
        y += self.expert(x, p + "shared_experts.", None, cache=True)
        self._last_route = idx
        return bf(y)

    def expert(self, x, p, w, cache):
        lim = self.c.swiglu_limit
        get = self.w if cache else self.M.f32
        if not cache:
            self.stats["expert_bytes"] += sum(self.M.t[p + f"w{i}.weight"][4] + self.M.t[p + f"w{i}.scale"][4]
                                              for i in (1, 2, 3))
        xq = aq8(x)
        g = bf(xq @ get(p + "w1.weight").T)
        u = bf(xq @ get(p + "w3.weight").T)
        u = u.clamp(-lim, lim)
        g = g.clamp(max=lim)
        hdn = F.silu(g) * u
        if w is not None:
            hdn = w * hdn
        return aq8(bf(hdn)) @ get(p + "w2.weight").T

    # -- whole forward
    def forward(self, ids, timing=None):
        c = self.c
        ids = list(ids)
        S = len(ids)
        t0 = time.time()
        hashes = self.eh(ids)
        h = bf(self.w("embed.weight")[torch.tensor(ids)]).unsqueeze(1).repeat(1, c.hc_mult, 1)
        pre = torch.zeros(S, c.hc_mult)
        pre[:, 0] = 1.0
        sh = {}
        for li in range(c.n_layers):
            tl = time.time()
            if li in c.engram_layer_ids:
                h = self.engram(h, li, hashes[:, c.engram_layer_ids.index(li), :])
            p = f"layers.{li}."
            res = h
            a_pre, a_post, a_comb = self.hc_mixes(h, p + "hc_attn")
            x = bf(rms(self.hc_pre(h, pre), self.w(p + "attn_norm.weight"), c.norm_eps))
            x = self.attention(x, li, sh)
            h = self.hc_post(x, res, a_post, a_comb)
            res = h
            f_pre, f_post, f_comb = self.hc_mixes(h, p + "hc_ffn")
            x = bf(rms(self.hc_pre(h, a_pre), self.w(p + "ffn_norm.weight"), c.norm_eps))
            x = self.moe(x, li)
            h = self.hc_post(x, res, f_post, f_comb)
            pre = f_pre
            if timing is not None:
                timing.append(time.time() - tl)
            if os.environ.get("DS41_TRACE"):
                self.log(f"  L{li:02d} {time.time() - tl:6.2f} s  |h| {h.float().norm(dim=-1).mean():.3f}")
        x = bf(rms(self.hc_pre(h, pre), self.w("norm.weight"), c.norm_eps))
        logits = x[-1:].float() @ self.w("head.weight").T
        self.last_forward_s = time.time() - t0
        return logits[0]


def candidate_blocks(score, lens, topk_blocks, bsz):
    S, n = score.shape
    pad = (-n) % bsz
    s = F.pad(score, (0, pad), value=float("-inf")).view(S, -1, bsz).amax(-1)
    nb = s.shape[1]
    last = ((lens - 1).clamp_min(0) // bsz)
    s = s.masked_fill(torch.arange(nb).unsqueeze(0) == last.unsqueeze(1), float("inf"))
    top = s.topk(min(topk_blocks, nb), -1)
    keep = torch.zeros_like(s, dtype=torch.bool).scatter_(1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(bsz, -1)[:, :n]


def encode_chat(text):
    return "<｜begin▁of▁sentence｜><｜User｜>" + text + "<｜Assistant｜></think>"


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("n", nargs="?", type=int, default=1)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer.json"))
    text = encode_chat(a.prompt) if a.chat else "<｜begin▁of▁sentence｜>" + a.prompt
    ids = tok.encode(text, add_special_tokens=False).ids
    out = sys.stdout
    t0 = time.time()
    m = DS41()
    out.write(f"load (config, tensor index, engram primes/token map): {time.time() - t0:.1f} s\n")
    out.write(f"prompt {len(ids)} tokens: {ids}\n")
    gen, times = [], []
    for step in range(a.n):
        lt = []
        logits = m.forward(ids + gen, lt)
        times.append(m.last_forward_s)
        lp = torch.log_softmax(logits.float(), -1)
        top = lp.topk(a.top)
        nxt = int(top.indices[0])
        gen.append(nxt)
        cand = "  ".join(f"{int(i)}:{tok.decode([int(i)])!r}({float(v):.3f})" for v, i in zip(top.values, top.indices))
        out.write(f"step {step}: token {nxt} {tok.decode([nxt])!r}  forward {m.last_forward_s:.1f} s over "
                  f"{len(ids) + len(gen) - 1} positions  top{a.top}: {cand}\n")
        out.write(f"   slowest layers: {sorted(((t, i) for i, t in enumerate(lt)), reverse=True)[:3]}\n")
        out.flush()
        if nxt == m.c.eos_id:
            break
    out.write(f"text: {tok.decode(gen)!r}\n")
    out.write(f"stats: {m.stats}  experts read {m.stats['expert_bytes'] / 2**30:.2f} GiB\n")
    out.write(f"timing: first token {times[0]:.1f} s (prefill of {len(ids)}), mean forward {sum(times) / len(times):.1f} s;"
              f" recompute-per-token = {1 / (sum(times[1:]) / max(1, len(times) - 1)) if len(times) > 1 else 0:.4f} tok/s"
              f" (CPU reference, full recompute, NOT the serving path)\n")


if __name__ == "__main__":
    main(sys.argv[1:])
