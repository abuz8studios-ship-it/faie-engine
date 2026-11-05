"""Test doubles for running the server without a GPU: a tiny GGUF holding a byte-level Qwen-style tokenizer and chat
template, and FakeFN, which has fn.FN's interface and replies with a scripted token sequence. FakeFN keeps the exact
token history it was fed, so tests can check the server's prefix-cache bookkeeping against it."""

import json
import struct

import numpy as np

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]

TEMPLATE = (
    "{%- if tools %}<|im_start|>system\n"
    "{% if messages[0].role == 'system' %}{{ messages[0].content }}\n\n{% endif %}"
    "# Tools\n{% for t in tools %}{{ t | tojson }}\n{% endfor %}<|im_end|>\n"
    "{% elif messages[0].role == 'system' %}<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n{% endif %}"
    "{%- for m in messages %}{% if m.role == 'system' %}{% continue %}{% endif %}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}"
    "{% if m.tool_calls %}{% for tc in m.tool_calls %}<tool_call>\n"
    "{\"name\": \"{{ tc.function.name }}\", \"arguments\": {{ tc.function.arguments | tojson }}}\n</tool_call>"
    "{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


def write_gguf(path, kv):
    """Minimal GGUF v3 writer (metadata only, no tensors). kv values: str, int, list[str], list[int]."""
    def s(x):
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    out = [b"GGUF", struct.pack("<IQQ", 3, 0, len(kv))]
    for k, v in kv.items():
        out.append(s(k))
        if isinstance(v, str):
            out += [struct.pack("<I", 8), s(v)]
        elif isinstance(v, int):
            out += [struct.pack("<I", 4), struct.pack("<I", v)]
        elif not v or isinstance(v[0], str):
            out += [struct.pack("<IIQ", 9, 8, len(v))] + [s(x) for x in v]
        else:
            out += [struct.pack("<IIQ", 9, 5, len(v)), struct.pack(f"<{len(v)}i", *v)]
    with open(path, "wb") as f:
        f.write(b"".join(out))


def tiny_model_kv():
    tokens = bytes_to_unicode() + SPECIALS
    types = [1] * 256 + [3] * len(SPECIALS)
    return {"general.architecture": "qwen4exp", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
            "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": [], "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.eos_token_id": 256 + SPECIALS.index("<|im_end|>"), "tokenizer.chat_template": TEMPLATE}


class FakeFN:
    """fn.FN's interface; the next token is reply[k], k = tokens fed since the generation prompt (else <|im_end|>)."""
    has_prefill = True
    has_snapshots = True

    def __init__(self, tok, vocab):
        self.tok, self.vocab = tok, vocab
        self.hist, self.snaps, self.calls = [], {}, []
        self.reply = []                     # token ids the "model" answers with
        self.replies = {}                   # last user message text -> reply text (for the tool suite)
        self.gen_prefixes = [tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
                             tok.encode("<|im_start|>assistant\n")]

    def max_tokens(self):
        return 8

    def n_past(self):
        return len(self.hist)

    def reset(self):
        self.calls.append(("reset",))
        self.hist = []

    def prefill(self, tokens, argmax_all=False, logits_last=False):
        self.calls.append(("prefill", len(tokens)))
        self.hist += [int(t) for t in tokens]
        return None, None

    def _reply_for_history(self):
        if self.replies:
            text = self.tok.decode(self.hist)
            users = text.split("<|im_start|>user\n")
            last_user = users[-1].split("<|im_end|>")[0] if len(users) > 1 else ""
            tool_turn = text.rfind("<|im_start|>tool\n") > text.rfind("<|im_start|>user\n")
            key = "#tool_result" if tool_turn else last_user
            return self.tok.encode(self.replies.get(key, "</think>\n\nI do not know."))
        return self.reply

    def _next(self):
        im_start = self.tok.im_start
        last = max((i for i, t in enumerate(self.hist) if t == im_start), default=None)
        if last is None:
            return self.tok.im_end
        for pre in self.gen_prefixes:
            if self.hist[last:last + len(pre)] == pre:
                k = len(self.hist) - (last + len(pre))
                reply = self._reply_for_history()
                return reply[k] if 0 <= k < len(reply) else self.tok.im_end
        return self.tok.im_end

    def forward(self, tokens, logits=False):
        self.calls.append(("forward", len(tokens)))
        self.hist += [int(t) for t in tokens]
        nxt = self._next()
        am = np.array([nxt], np.int32)
        if logits:
            lg = np.full((1, self.vocab), -1e9, np.float32)
            lg[0, nxt] = 0.0
            return am, lg
        return am

    def snapshot_alloc(self, n):
        self.calls.append(("snapshot_alloc", n))

    def snapshot_save(self, slot):
        self.snaps[slot] = list(self.hist)

    def snapshot_load(self, slot):
        self.hist = list(self.snaps[slot])


def tool_suite_replies():
    """Scripted answers for serve/test_tools.py's 8 cases: a wire-format check of the server, not a model result."""
    xml = ("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")

    def call(name, **params):
        return xml.format(name=name, params="".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n"
                                                    f"</parameter>\n" for k, v in params.items()))
    return {
        "What's the weather in Amman right now, in celsius?":
            "The user wants weather.</think>\n\n" + call("get_weather", city="Amman", unit="celsius"),
        "Use a tool to compute 48213 * 977 exactly.":
            "</think>\n\n<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"48213 * 977\"}}\n</tool_call>",
        "Book a 45 minute meeting titled 'FAIE2 review' on 2026-10-28 at 14:00 with ahmad@abuz8.com and lina@abuz8.com.":
            "</think>\n\n" + call("create_event", title="FAIE2 review", start="2026-10-28T14:00:00", duration_minutes=45,
                                  attendees=["ahmad@abuz8.com", "lina@abuz8.com"]),
        "Get the weather in Amman and in Dubai.":
            "</think>\n\n" + call("get_weather", city="Amman") + "\n" + call("get_weather", city="Dubai"),
        "Reply with exactly the word: ready": "</think>\n\nready",
        "ما هو الطقس الآن في عمّان؟": "</think>\n\n" + call("get_weather", city="عمّان"),
        "#tool_result": "</think>\n\nIt is 23 °C and clear in Amman.",
        "What Python files are in E:/proj/src?": "</think>\n\n" + call("list_dir", path="E:/proj/src"),
    }
