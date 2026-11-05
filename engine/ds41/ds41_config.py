"""DeepSeek-V4.1-Flash-1017 configuration as FAIE reads it (the master's config.json, HF key names), and the tensor
shapes and storage dtypes that configuration implies (from the published architecture: the master's inference/model.py
and convert.py were studied, not run).
"""
import json
import os
from dataclasses import dataclass

ROOT = r"G:\Models\DeepSeek-V4.1-Flash-1017"


@dataclass
class Cfg:
    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_layers: int
    n_mtp_layers: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    n_routed_experts: int
    n_activated_experts: int
    route_scale: float
    swiglu_limit: float
    norm_eps: float
    window_size: int
    compress_ratios: list
    compress_rope_theta: float
    kv_source_layers: list
    index_source_layers: list
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    engram_layer_ids: list
    engram_num_embeddings: list
    engram_max_ngram_size: int
    engram_vocab_size: int
    engram_n_heads: int
    engram_head_dim: int
    engram_pad_id: int
    engram_compressed_vocab_size: int
    rope_theta: float
    rope_factor: float
    original_seq_len: int
    beta_fast: int
    beta_slow: int
    dspark_target_layer_ids: list
    dspark_n_routed_experts: int
    dspark_n_activated_experts: int
    dspark_markov_rank: int
    dspark_block_size: int
    bos_id: int
    eos_id: int

    @classmethod
    def load(cls, root=ROOT):
        with open(os.path.join(root, "config.json"), encoding="utf-8") as fh:
            c = json.load(fh)
        t = c["text_config"]
        rs = t["rope_scaling"]
        return cls(
            vocab_size=t["vocab_size"], dim=t["hidden_size"], moe_inter_dim=t["moe_intermediate_size"],
            n_layers=t["num_hidden_layers"], n_mtp_layers=t["num_nextn_predict_layers"],
            n_heads=t["num_attention_heads"], head_dim=t["head_dim"], rope_head_dim=t["qk_rope_head_dim"],
            q_lora_rank=t["q_lora_rank"], o_lora_rank=t["o_lora_rank"], o_groups=t["o_groups"],
            n_routed_experts=t["n_routed_experts"], n_activated_experts=t["num_experts_per_tok"],
            route_scale=t["routed_scaling_factor"], swiglu_limit=t["swiglu_limit"], norm_eps=t["rms_norm_eps"],
            window_size=t["sliding_window"], compress_ratios=t["compress_ratios"],
            compress_rope_theta=t["compress_rope_theta"], kv_source_layers=t["kv_source_layer_ids"],
            index_source_layers=t["index_source_layer_ids"], index_n_heads=t["index_n_heads"],
            index_head_dim=t["index_head_dim"], index_topk=t["index_topk"],
            candidate_source_layer=t["candidate_source_layer_id"], candidate_topk_blocks=t["candidate_topk_blocks"],
            candidate_block_size=t["candidate_block_size"], hc_mult=t["hc_mult"],
            hc_sinkhorn_iters=t["hc_sinkhorn_iters"], hc_eps=t["hc_eps"], engram_layer_ids=t["engram_layer_ids"],
            engram_num_embeddings=t["engram_num_embeddings"], engram_max_ngram_size=t["engram_max_ngram_size"],
            engram_vocab_size=t["engram_vocab_size"], engram_n_heads=t["engram_n_heads"],
            engram_head_dim=t["engram_head_dim"], engram_pad_id=t["engram_pad_token_id"],
            engram_compressed_vocab_size=t["engram_compressed_vocab_size"], rope_theta=t["rope_theta"],
            rope_factor=rs["factor"], original_seq_len=rs["original_max_position_embeddings"],
            beta_fast=rs["beta_fast"], beta_slow=rs["beta_slow"],
            dspark_target_layer_ids=t["dspark_target_layer_ids"],
            dspark_n_routed_experts=t["dspark_n_routed_experts"],
            dspark_n_activated_experts=t["dspark_num_experts_per_tok"], dspark_markov_rank=t["dspark_markov_rank"],
            dspark_block_size=t["dspark_block_size"], bos_id=c.get("bos_token_id", 0), eos_id=c.get("eos_token_id", 1))


def _q(out, inp, name, d, kind="fp8"):
    """A Linear's weight (+ scale) as stored: fp8 = E4M3 with E8M0 32x32 blocks; fp4 = E2M1 packed in I8 with E8M0
    per 32 inputs; bf16 / f32 = plain."""
    if kind == "fp8":
        d[name + ".weight"] = ((out, inp), "F8_E4M3")
        d[name + ".scale"] = (((out + 31) // 32, (inp + 31) // 32), "F8_E8M0")
    elif kind == "fp4":
        d[name + ".weight"] = ((out, inp // 2), "I8")
        d[name + ".scale"] = ((out, inp // 32), "F8_E8M0")
    else:
        d[name + ".weight"] = ((out, inp), kind)


def expected_shapes(c: Cfg):
    d = {}
    D, H, hd = c.dim, c.n_heads, c.head_dim
    mix = (2 + c.hc_mult) * c.hc_mult
    d["embed.weight"] = ((c.vocab_size, D), "BF16")
    d["head.weight"] = ((c.vocab_size, D), "BF16")
    d["norm.weight"] = ((D,), "BF16")

    def block(pfx, li, mtp):
        d[pfx + "attn_norm.weight"] = ((D,), "BF16")
        d[pfx + "ffn_norm.weight"] = ((D,), "BF16")
        a = pfx + "attn."
        d[a + "attn_sink"] = ((H,), "F32")
        _q(c.q_lora_rank, D, a + "wq_a", d)
        d[a + "q_norm.weight"] = ((c.q_lora_rank,), "BF16")
        _q(H * hd, c.q_lora_rank, a + "wq_b", d)
        _q(hd, D, a + "wkv", d)
        d[a + "kv_norm.weight"] = ((hd,), "BF16")
        _q(c.o_groups * c.o_lora_rank, H * hd // c.o_groups, a + "wo_a", d)
        _q(D, c.o_groups * c.o_lora_rank, a + "wo_b", d)
        if not mtp and li in c.kv_source_layers:
            r = c.compress_ratios[li]
            _q(hd, D, a + "compressor.wkv", d, "BF16")
            if r > 1:
                _q(hd, D, a + "compressor.wgate", d, "BF16")
            d[a + "compressor.norm.weight"] = ((hd,), "BF16")
            d[a + "indexer.wk.weight"] = ((c.index_head_dim, hd), "BF16")
            d[a + "indexer.k_norm.weight"] = ((c.index_head_dim,), "BF16")
        if not mtp and li in c.index_source_layers:
            _q(c.index_n_heads * c.index_head_dim, c.q_lora_rank, a + "indexer.wq_b", d)
            _q(c.index_n_heads, D, a + "indexer.weights_proj", d, "BF16")
        for s in ("attn", "ffn"):
            d[pfx + f"hc_{s}_fn"] = ((mix, c.hc_mult * D), "F32")
            d[pfx + f"hc_{s}_base"] = ((mix,), "F32")
            d[pfx + f"hc_{s}_scale"] = ((3,), "F32")
        ne = c.dspark_n_routed_experts if mtp else c.n_routed_experts
        d[pfx + "ffn.gate.weight"] = ((ne, D), "BF16")
        d[pfx + "ffn.gate.bias"] = ((ne,), "F32")
        d[pfx + "ffn.gate.bias_vl"] = ((ne,), "F32")
        for e in range(ne):
            x = pfx + f"ffn.experts.{e}."
            _q(c.moe_inter_dim, D, x + "w1", d, "fp4")
            _q(c.moe_inter_dim, D, x + "w3", d, "fp4")
            _q(D, c.moe_inter_dim, x + "w2", d, "fp4")
        x = pfx + "ffn.shared_experts."
        _q(c.moe_inter_dim, D, x + "w1", d)
        _q(c.moe_inter_dim, D, x + "w3", d)
        _q(D, c.moe_inter_dim, x + "w2", d)
        if not mtp and li in c.engram_layer_ids:
            k = c.engram_layer_ids.index(li)
            g = pfx + "engram."
            d[g + "embed.weight"] = ((c.engram_num_embeddings[k], c.engram_head_dim), "F8_E4M3")
            d[g + "embed.scale"] = ((c.engram_num_embeddings[k], c.engram_head_dim // 32), "F8_E8M0")
            ncol = (c.engram_max_ngram_size - 1) * c.engram_n_heads
            _q(D * (c.hc_mult + 1), ncol * c.engram_head_dim, g + "wkv", d)
            d[g + "q_weight"] = ((c.hc_mult, D), "BF16")
            d[g + "k_weight"] = ((c.hc_mult, D), "BF16")

    for li in range(c.n_layers):
        block(f"layers.{li}.", li, False)
    for m in range(c.n_mtp_layers):
        block(f"mtp.{m}.", c.n_layers + m, True)
    _q(D, D * len(c.dspark_target_layer_ids), "mtp.0.main_proj", d)
    d["mtp.0.main_norm.weight"] = ((D,), "BF16")
    last = f"mtp.{c.n_mtp_layers - 1}."
    d[last + "norm.weight"] = ((D,), "BF16")
    d[last + "markov_head.embed.weight"] = ((c.vocab_size, c.dspark_markov_rank), "BF16")
    d[last + "markov_head.head.weight"] = ((c.vocab_size, c.dspark_markov_rank), "BF16")
    d[last + "confidence_head.proj.weight"] = ((1, D + c.dspark_markov_rank), "BF16")
    return d
