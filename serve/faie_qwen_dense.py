"""FAIE dense Qwen3 decoder for local Hugging Face safetensors checkpoints."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


class DenseQwen:
    def __init__(self, directory, device):
        directory = Path(directory)
        c = json.loads((directory / "config.json").read_text())
        if (c["model_type"] != "qwen3" or c.get("rope_scaling") or c.get("use_sliding_window")
                or c.get("attention_bias") or c.get("hidden_act") != "silu"):
            raise ValueError("Unsupported dense Qwen configuration")
        self.config = c
        self.device = torch.device(device)
        self.dim = c["head_dim"]
        self.freq = c["rope_theta"] ** (-torch.arange(0, self.dim, 2, device=device).float() / self.dim)
        self.weights = {}
        index = directory / "model.safetensors.index.json"
        files = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        for name in sorted(files):
            path = directory / name
            if Path(name).name != name:
                raise ValueError("Unexpected shard path")
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    self.weights[key] = shard.get_tensor(key).to(device)

    def norm(self, x, weight):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)
                                        + self.config["rms_norm_eps"])).to(x.dtype) * weight

    @torch.inference_mode()
    def forward(self, ids, cache, offset):
        w = self.weights
        x = F.embedding(torch.tensor(ids, device=self.device), w["model.embed_tokens.weight"])
        theta = torch.outer(torch.arange(offset, offset + len(ids), device=self.device).float(), self.freq)
        phase = torch.cat([theta, theta], -1)[:, None, :]
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)

        def rotate(a):
            left, right = a.chunk(2, -1)
            return a * cos + torch.cat([-right, left], -1) * sin

        for i in range(self.config["num_hidden_layers"]):
            layer = f"model.layers.{i}."
            att = layer + "self_attn."
            h = self.norm(x, w[layer + "input_layernorm.weight"])
            q, k, v = [F.linear(h, w[att + p + "_proj.weight"]).view(len(ids), -1, self.dim)
                       for p in ("q", "k", "v")]
            q = rotate(self.norm(q, w[att + "q_norm.weight"])).transpose(0, 1)
            k = rotate(self.norm(k, w[att + "k_norm.weight"])).transpose(0, 1)
            v = v.transpose(0, 1)
            end = offset + len(ids)
            old = cache.get(i)
            if old is None or old[0].shape[1] < end:
                capacity = min(self.config["max_position_embeddings"], max(end, 128 if old is None else 2 * old[0].shape[1]))
                shape = (k.shape[0], capacity, self.dim)
                buffers = (k.new_empty(shape), v.new_empty(shape))
                if old is not None:
                    for dest, src in zip(buffers, old):
                        dest[:, :offset].copy_(src[:, :offset])
                cache[i] = buffers
            kb, vb = cache[i]
            kb[:, offset:end].copy_(k)
            vb[:, offset:end].copy_(v)
            k, v = kb[:, :end], vb[:, :end]
            h = F.scaled_dot_product_attention(q[None], k[None], v[None],
                                              is_causal=len(ids) > 1, enable_gqa=True)
            x = x + F.linear(h[0].transpose(0, 1).reshape(len(ids), -1), w[att + "o_proj.weight"])
            h = self.norm(x, w[layer + "post_attention_layernorm.weight"])
            mlp = layer + "mlp."
            gated = F.silu(F.linear(h, w[mlp + "gate_proj.weight"])) * F.linear(h, w[mlp + "up_proj.weight"])
            x = x + F.linear(gated, w[mlp + "down_proj.weight"])
        out = w.get("lm_head.weight", w["model.embed_tokens.weight"])
        return F.linear(self.norm(x[-1], w["model.norm.weight"]), out).float()
