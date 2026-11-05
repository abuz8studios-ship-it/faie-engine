"""Qwen3.8 tokenizer and chat template, built from the GGUF itself (no llama.cpp, no gguf-py at runtime).

The same tokenizer as serve/faie2_tok.py in the FAIE2 (27B) line: GPT-2 byte-level BPE (tokenizer.ggml.tokens /
.merges) with the "qwen35" pre-tokenizer split regex (llama.cpp src/llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN35).
Control and user-defined tokens (types 3 and 4) are added as special tokens, so "<|im_start|>" etc. in text become
single ids. Template: tokenizer.chat_template rendered with jinja2 the way Hugging Face transformers does.

Differences from faie2_tok.py: the GGUF metadata is read by the small reader below (the header and key/value section
only), so the Flash-Next shards' tensor types never need to be known, and the cache goes to FN_CACHE (default: this
folder). The built tokenizer is cached as <gguf stem>.tokenizer.json + .meta.json.
"""

import json
import os
import struct

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN35_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")

# GGUF value types: uint8 int8 uint16 int16 uint32 int32 float32 bool string array uint64 int64 float64
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_WANT = ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.merges",
         "tokenizer.ggml.token_type", "tokenizer.ggml.eos_token_id", "tokenizer.chat_template")


def gguf_metadata(path, want=_WANT):
    """The key/value pairs of a GGUF (v2/v3) header whose keys are in want; other values are skipped unparsed."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version < 2:
            raise ValueError(f"{path}: GGUF version {version} is not supported")

        def read(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(read("<Q")).decode("utf-8", errors="replace")

        def value(vt, keep):
            if vt in _SCALAR:
                v = read(_SCALAR[vt])
                return v if keep else None
            if vt == 8:
                if keep:
                    return string()
                f.seek(read("<Q"), 1)
                return None
            if vt == 9:
                et, n = read("<I"), read("<Q")
                if et in _SCALAR and not keep:
                    f.seek(n * struct.calcsize(_SCALAR[et]), 1)
                    return None
                if et in _SCALAR:
                    size = struct.calcsize(_SCALAR[et])
                    data = f.read(n * size)
                    return list(struct.unpack(f"<{n}{_SCALAR[et][1]}", data))
                return [value(et, keep) for _ in range(n)]
            raise ValueError(f"{path}: unknown GGUF value type {vt}")

        meta = {}
        for _ in range(n_kv):
            key = string()
            meta[key] = value(read("<I"), key in want)
        return {k: v for k, v in meta.items() if k in want}


class QwenTokenizer:
    def __init__(self, gguf_path, cache_dir=None):
        cache_dir = cache_dir or os.environ.get("FN_CACHE") or HERE
        stem = os.path.splitext(os.path.basename(gguf_path))[0]
        tok_cache = os.path.join(cache_dir, f"{stem}.tokenizer.json")
        meta_cache = os.path.join(cache_dir, f"{stem}.meta.json")
        if os.path.exists(tok_cache) and os.path.exists(meta_cache):
            self.tk = Tokenizer.from_file(tok_cache)
            with open(meta_cache, encoding="utf-8") as fh:
                meta = json.load(fh)
        else:
            m = gguf_metadata(gguf_path)
            if m.get("tokenizer.ggml.model") != "gpt2":
                raise ValueError("expected a gpt2 (byte-level BPE) vocabulary")
            if m.get("tokenizer.ggml.pre") != "qwen35":
                raise ValueError(f"pre-tokenizer {m.get('tokenizer.ggml.pre')!r} is not qwen35")
            tokens = m["tokenizer.ggml.tokens"]
            merges = [tuple(x.split(" ", 1)) for x in m["tokenizer.ggml.merges"]]
            types_ = m["tokenizer.ggml.token_type"]
            tk = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=merges, ignore_merges=False))
            tk.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(QWEN35_SPLIT), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
            tk.decoder = decoders.ByteLevel()
            specials = [tokens[i] for i, t in enumerate(types_) if t in (3, 4)]
            tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in specials])
            meta = {"eos": int(m["tokenizer.ggml.eos_token_id"]), "n_vocab": len(tokens),
                    "chat_template": m["tokenizer.chat_template"]}
            os.makedirs(cache_dir, exist_ok=True)
            tk.save(tok_cache)
            with open(meta_cache, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False)
            self.tk = tk
        self.eos = meta["eos"]
        self.n_vocab = meta["n_vocab"]
        self.template_src = meta["chat_template"]
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg):
            raise jinja2.exceptions.TemplateError(msg)

        env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False: json.dumps(
            x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)
        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(self.template_src)
        self.im_start = self.tk.token_to_id("<|im_start|>")
        self.im_end = self.tk.token_to_id("<|im_end|>")

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special=False):
        return self.tk.decode(list(ids), skip_special_tokens=skip_special)

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
