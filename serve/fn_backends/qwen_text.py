"""Generated text -> OpenAI fields for Qwen chat models: reasoning / content / tool-call split with a hold-back for
partial tags, tool-call parsing, and OpenAI messages -> what the Qwen template expects. From serve/faie2_server.py
(FAIE2 27B line); tool calls are parsed in both Qwen formats (XML parameters and JSON)."""

import json
import re
import uuid


class Stream:
    """Turns generated ids into (reasoning, content, tool-call) text with a hold-back for partial tags."""
    THINK_START = "<think>"
    THINK_END = "</think>"
    TOOL_START = "<tool_call>"

    def __init__(self, tok, thinking, stops):
        self.tok, self.ids, self.done = tok, [], 0
        self.text = ""
        self.mode = "think" if thinking else "content"
        self.body_start = 0
        self.sent = {"reasoning": 0, "content": 0}
        self.reasoning, self.content, self.tool_text = "", "", ""
        self.stops = [s for s in (stops or []) if s]
        self.stopped = False

    def push(self, ids):
        self.ids += ids
        t = self.tok.decode(self.ids[self.done:])
        if t.endswith("�") and len(self.ids) - self.done < 8:   # likely a UTF-8 sequence split across ids
            return
        self.text += t
        self.done = len(self.ids)
        self._split()

    def flush(self):
        """End of generation: take any text held back for an incomplete UTF-8 sequence."""
        if self.done < len(self.ids):
            self.text += self.tok.decode(self.ids[self.done:])
            self.done = len(self.ids)
        self._split()

    def _split(self):
        text = self.text
        if self.mode == "think":
            lead = text.lstrip()
            if lead.startswith(self.THINK_START):          # the model opened the block itself
                text = lead[len(self.THINK_START):]
            elif self.THINK_START.startswith(lead):         # maybe the start of it: wait for more
                return
            i = text.find(self.THINK_END)
            if i < 0:
                self.reasoning = text
                return
            self.reasoning = text[:i]
            self.mode = "content"
            self.body_start = len(self.text) - len(text) + i + len(self.THINK_END)
        body = self.text[self.body_start:].lstrip("\n")
        j = body.find(self.TOOL_START)
        if j >= 0:
            self.content, self.tool_text = body[:j], body[j:]
            self.mode = "tools"
        else:
            self.content = body
        for s in self.stops:
            k = self.content.find(s)
            if k >= 0:
                self.content = self.content[:k]
                self.stopped = True

    def deltas(self, final=False):
        """New reasoning/content text safe to send (holding back possible tag prefixes unless final)."""
        out = {}
        hold_r = 0 if final or self.mode != "think" else len(self.THINK_END) - 1
        r = self.reasoning[self.sent["reasoning"]:len(self.reasoning) - hold_r] if len(self.reasoning) > hold_r else ""
        if r:
            out["reasoning_content"] = r
            self.sent["reasoning"] += len(r)
        if self.mode != "think":
            hold_c = 0 if final or self.mode == "tools" else max(len(self.TOOL_START), max((len(s) for s in self.stops), default=0)) - 1
            c = self.content[self.sent["content"]:len(self.content) - hold_c] if len(self.content) > hold_c else ""
            if c:
                out["content"] = c
                self.sent["content"] += len(c)
        return out


TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
XML_FN_RE = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _typed(value, typ):
    if typ == "string":
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def parse_tool_calls(tool_text, tools):
    """<tool_call> blocks -> OpenAI tool_calls. Accepts <function=name><parameter=k>v</parameter></function> (Qwen3.5+)
    and {"name": ..., "arguments": {...}} (Qwen2.5/3) inside each block."""
    props = {}
    for t in tools or []:
        f = t.get("function", t)
        props[f.get("name")] = (f.get("parameters") or {}).get("properties") or {}
    calls = []
    for block in TOOL_BLOCK_RE.finditer(tool_text):
        inner = block.group(1).strip()
        m = XML_FN_RE.search(inner)
        if m:
            name = m.group(1).strip()
            args = {pm.group(1).strip(): _typed(pm.group(2), props.get(name, {}).get(pm.group(1).strip(), {}).get("type"))
                    for pm in PARAM_RE.finditer(m.group(2))}
        else:
            try:
                obj = json.loads(inner)
            except ValueError:
                continue
            if not isinstance(obj, dict) or "name" not in obj:
                continue
            name = str(obj["name"])
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"input": args}
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls


def normalize_messages(messages):
    """OpenAI wire format -> what the Qwen template expects (tool-call arguments as mappings, text-part lists joined)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", tc)
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                    except ValueError:
                        fn["arguments"] = {"input": fn["arguments"]}
                tcs.append(tc)
            m["tool_calls"] = tcs
        if isinstance(m.get("content"), list):   # [{"type": "text", "text": ...}, ...]
            m["content"] = "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict) and p.get("type") == "text")
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def prefix_marks(tok, prompt):
    """Snapshot points: end of the system block, start of the generation prompt (last <|im_start|>)."""
    marks = set()
    if tok.im_end in prompt:
        marks.add(prompt.index(tok.im_end) + 2)            # <|im_end|> "\n"
    starts = [i for i, t in enumerate(prompt) if t == tok.im_start]
    if starts:
        marks.add(starts[-1])
    return marks
