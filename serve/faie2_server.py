"""FAIE2 server: OpenAI-compatible chat/completions over the FAIE2 engine, no llama.cpp anywhere.

  python faie2_server.py [--port 8300] [--ctx 16384] [--snapshots 4]

Endpoints
  POST /v1/chat/completions   messages, tools (Qwen <tool_call> XML <-> OpenAI tool_calls), stream (SSE),
                              reasoning split into reasoning_content, chat_template_kwargs / reasoning_effort
  POST /v1/completions        prompt as text or token ids
  POST /completion            llama-server style (prompt text or ids, n_predict, return_tokens), for existing tools
  POST /tokenize /detokenize /apply-template   (llama-server compatible)
Pictures: chat messages may carry OpenAI image_url parts (data: URIs, file:// or local paths). FAIE's own encoder
(engine/core maya-vision, the model's mmproj) turns each into rows the engine places at its <|image_pad|> run with
interleaved M-RoPE positions (faie2_set_images). A request with pictures runs fresh and leaves no cached state.
  GET  /health /v1/models /props

Decoding is greedy (lossless DFlash2 speculation in the engine); requests that ask for temperature > 0 are served
greedily and the response says so in system_fingerprint. Default: one request at a time with prefix caching.
Opt-in --lanes 2/4/8: bounded text-only microbatches, one native worker, fresh per-lane state, no prefix reuse.
Lane mode rejects --vision and contexts over 4096; the default single-stream picture/cache paths are preserved.

Prefix cache: attention K/V is positional and the engine can snapshot its recurrent state, so a new request reuses
the longest already-computed prefix: the live state when the new prompt extends it, else the best snapshot.
Snapshots are taken at the end of the system block, at the start of the generation prompt and at the prompt end.

Parked sessions: before a diverging prompt overwrites attention K/V, the longest session it would end moves to host
RAM (--park-gb). Agents taking turns then come back in a copy instead of a full re-read of their prompt.
"""

import argparse
import base64
import ctypes
import json
import subprocess
import tempfile
import urllib.parse
import os
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
from faie2 import Faie2  # noqa: E402
from faie2_tok import QwenTokenizer  # noqa: E402
from episode_log import EpisodeLog  # noqa: E402
from faie2_lanes_worker import LaneEngine, LaneBusy, LaneInvalid  # noqa: E402

MODEL = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"
DRAFT = r"E:\ABU\MODELS\llm\qwen3.8-27b-dflash\dflash-Qwen3.8-27B-Q8_0.gguf"
MMPROJ = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\mmproj-Qwen3.8-27B-ABLITERATED-F16.gguf"
VISION_EXE = os.path.join(HERE, "..", "engine", "core", "build-vision", "bin", "maya-vision.exe")
IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054
PICTURE = "<|vision_start|><|image_pad|><|vision_end|>"
FINGERPRINT = "faie2-greedy-dflash2"
EFFORT = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}
PARK_SLOTS = 8
PARK_MIN = 1024        # tokens; shorter prompts re-read faster than they copy
PARK_POS_BYTES = 71680 # attention K/V per position: 16 x 4 x 256 + 5 x 1024 fp16, K and V
PARK_HEADROOM = 1.25   # park_reserve() allocates this much over the session length


class ContextExceeded(ValueError):
    pass


def common_prefix(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0
    diff = np.asarray(a[:n], dtype=np.int64) != np.asarray(b[:n], dtype=np.int64)
    i = int(diff.argmax())
    return i if diff[i] else n


# ---------------------------------------------------------------------------------------------
# pictures: FAIE's image encoder (maya-vision, resident) and OpenAI image_url parsing

class Vision:
    """maya-vision on demand: started for a request's pictures, closed right after (close()), so its GPU memory is
    the brain's again between requests. Kept resident it pushed GPU1 past 32 GB next to the 27B and the engine ran
    at 27 tok/s instead of ~270 (2026-11-08 13:33, Arena v2). ENC <image> <out> -> rows float32 [n, n_embd], nx x ny."""

    def __init__(self, mmproj, model, gpu=True):
        self.cmd = [VISION_EXE, "--mmproj", mmproj, "--model", model]
        if gpu:
            self.cmd.append("--gpu")
        self.proc = None
        self.lock = threading.Lock()
        self.dir = tempfile.mkdtemp(prefix="faie2_vision_")

    def _start(self):
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("maya-vision exited before READY")
            if line.startswith("READY"):
                self.n_embd = int(line.split()[1])
                return

    def encode(self, path):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            out = os.path.join(self.dir, uuid.uuid4().hex + ".sve")
            self.proc.stdin.write(f"ENC {path} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
        if not line.startswith("OK"):
            raise RuntimeError(f"picture encoder: {line or 'no answer'}")
        hdr = np.fromfile(out, dtype=np.int32, count=5)
        if hdr[0] != 0x31455653:
            raise RuntimeError("picture encoder wrote a bad record")
        n, nx, ny, d = (int(v) for v in hdr[1:])
        rows = np.fromfile(out, dtype=np.float32, offset=20, count=n * d).reshape(n, d)
        os.remove(out)
        return rows, nx, ny, float(line.split()[-1])

    def close(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=10)
                except Exception:
                    self.proc.kill()
            self.proc = None


def _image_file(url, folder):
    """data: URI, file:// URL or local path -> a local image path."""
    if url.startswith("data:"):
        head, b64 = url.split(",", 1)
        ext = ".jpg" if "jpeg" in head or "jpg" in head else ".webp" if "webp" in head else ".png"
        path = os.path.join(folder, uuid.uuid4().hex + ext)
        with open(path, "wb") as f:
            f.write(base64.b64decode(b64))
        return path
    if url.startswith("file://"):
        return urllib.parse.unquote(urllib.parse.urlparse(url).path).lstrip("/") if os.name == "nt" else \
            urllib.parse.unquote(urllib.parse.urlparse(url).path)
    if os.path.exists(url):
        return url
    raise ValueError("pictures must be data: URIs, file:// URLs or local paths (this server does not fetch the web)")


def split_pictures(messages, folder):
    """Content-part lists -> strings with one PICTURE marker per image; returns (messages, image paths in order)."""
    out, paths = [], []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            text = []
            for part in c:
                kind = part.get("type")
                if kind in ("image_url", "input_image", "image"):
                    iu = part.get("image_url") or part.get("image") or {}
                    url = iu.get("url") if isinstance(iu, dict) else iu
                    paths.append(_image_file(url, folder))
                    text.append(PICTURE)
                elif kind in ("text", "input_text"):
                    text.append(part.get("text", ""))
            m = dict(m, content="".join(text))
        out.append(m)
    return out, paths


def expand_pictures(prompt, grids):
    """One <|image_pad|> per picture -> nx*ny of them; returns (prompt, [first cell, nx, ny] per picture)."""
    out, desc, k = [], [], 0
    for t in prompt:
        if t == IMAGE_PAD and k < len(grids):
            nx, ny = grids[k]
            desc += [len(out), nx, ny]
            out += [IMAGE_PAD] * (nx * ny)
            k += 1
        else:
            out.append(t)
    if k != len(grids):
        raise ValueError(f"{len(grids)} pictures but {k} picture places in the prompt")
    return out, desc


# ---------------------------------------------------------------------------------------------
# engine with prefix cache

class Engine:
    def __init__(self, model, draft, ctx, nsnap, park_gb=0.0, lanes=1):
        import ctypes
        self.eng = Faie2()
        if lanes > 1:
            self.eng.set_lanes(lanes)
        L = self.eng.lib
        for name, args in (("faie2_snapshot_alloc", [ctypes.c_int]), ("faie2_snapshot_save", [ctypes.c_int]),
                           ("faie2_snapshot_load", [ctypes.c_int])):
            getattr(L, name).argtypes = args
        self.park_limit = int(park_gb * 2 ** 30) if hasattr(L, "faie2_park_alloc") else 0
        self.parks = {}          # slot -> (tokens tuple, last_used)
        self.park_sys = set()    # slots holding a system block; conversations never grow into these
        self.live_sys = 0        # length of the live prompt's system block
        if self.park_limit:
            for name, args in (("faie2_park_alloc", [ctypes.c_int]), ("faie2_park_free", [ctypes.c_int]),
                               ("faie2_park_save", [ctypes.c_int] * 3), ("faie2_park_load", [ctypes.c_int] * 2)):
                getattr(L, name).argtypes = args
        self.has_images = hasattr(L, "faie2_set_images")
        if self.has_images:
            L.faie2_set_images.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        self.pictures = False    # the current request has pictures: run fresh, keep nothing
        t0 = time.time()
        self.eng.load(model, max_ctx=ctx)
        self.eng.load_drafter(draft)
        self.eng.use_graphs(True)
        self.eng._check(L.faie2_snapshot_alloc(nsnap))
        if self.park_limit:
            self.eng._check(L.faie2_park_alloc(PARK_SLOTS))
        self.source = "fresh"
        self.ctx = ctx
        self.nsnap = nsnap
        self.snaps = {}          # slot -> (tokens tuple, last_used)
        self.hist = []           # tokens committed in the engine, positions 0..n_past-1
        self.load_s = time.time() - t0
        self.lock = threading.Lock()

    def _save(self, toks):
        toks = tuple(toks)
        if not self.nsnap or any(v[0] == toks for v in self.snaps.values()):
            return
        free = [s for s in range(self.nsnap) if s not in self.snaps]
        slot = free[0] if free else min(self.snaps, key=lambda s: self.snaps[s][1])
        self.eng._check(self.eng.lib.faie2_snapshot_save(slot))
        self.snaps[slot] = (toks, time.time())

    def _park_cost(self, toks):
        return int(len(toks) * PARK_POS_BYTES * PARK_HEADROOM)

    def _park_drop(self, slot):
        self.eng._check(self.eng.lib.faie2_park_free(slot))
        self.parks.pop(slot, None)
        self.park_sys.discard(slot)

    def _park_live(self, target):
        """target will overwrite K/V past the shared prefix: keep the longest session that would end."""
        if not self.park_limit:
            return
        shared = common_prefix(self.hist, target)
        doomed = [(len(t), s) for s, (t, _) in self.snaps.items() if len(t) > shared and len(t) >= PARK_MIN]
        if not doomed:
            return
        n, snap = max(doomed)
        toks = self.snaps[snap][0]
        for s, (t, _) in self.parks.items():          # a system block stays warm while conversations use it
            if s in self.park_sys and toks[:len(t)] == t:
                self.parks[s] = (t, time.time())
        system = next((s for m, s in doomed if m == self.live_sys and m != n), None)
        self._park_one(snap, False)
        if system is not None:                        # every new conversation on this system block starts here
            self._park_one(system, True)

    def _park_one(self, snap, system):
        toks = self.snaps[snap][0]
        n = len(toks)
        for s, (t, _) in self.parks.items():
            if t == toks:
                self.parks[s] = (t, time.time())
                return
        slot, start = None, 0
        if not system:
            for s, (t, _) in self.parks.items():      # the same conversation, grown: copy only its new tail
                if s not in self.park_sys and len(t) <= n and len(t) >= start and toks[:len(t)] == t:
                    slot, start = s, len(t)
        if slot is None:
            free = [s for s in range(PARK_SLOTS) if s not in self.parks]
            slot = free[0] if free else min(self.parks, key=lambda s: self.parks[s][1])
            if slot in self.parks:
                self._park_drop(slot)
        self.eng._check(self.eng.lib.faie2_park_save(slot, snap, start))
        self.parks[slot] = (toks, time.time())
        if system:
            self.park_sys.add(slot)
        while len(self.parks) > 1 and sum(self._park_cost(t) for t, _ in self.parks.values()) > self.park_limit:
            self._park_drop(min((s for s in self.parks if s != slot), key=lambda s: self.parks[s][1]))

    def prepare(self, prompt, marks):
        """Bring the engine to state prompt[:-1]; returns (anchor token, tokens reused, tokens prefilled)."""
        if self.pictures:   # picture cells all hold the same token id: no prefix of another prompt may stand in
            target = prompt[:-1]
            self.eng.reset()
            self.hist, self.snaps, self.source = [], {}, "fresh-pictures"
            for pos in range(0, len(target), 64):
                self.eng.forward(target[pos:pos + 64], want_logits=False)
            return prompt[-1], 0, len(target)
        # Native snapshots restore recurrent state only. Positional attention memory is shared:
        # another prompt can overwrite it, so retain snapshots only along the current live token path.
        live = tuple(self.hist)
        self.snaps = {slot: entry for slot, entry in self.snaps.items()
                      if len(entry[0]) <= len(live) and live[:len(entry[0])] == entry[0]}
        target = prompt[:-1]
        best, src = -1, None
        if len(self.hist) <= len(target) and target[:len(self.hist)] == self.hist:
            best, src = len(self.hist), "live"
        else:
            self._park_live(target)
        for slot, (toks, _) in self.snaps.items():
            n = len(toks)
            if n > best and n <= len(target) and tuple(target[:n]) == toks:
                best, src = n, slot
        for slot, (toks, _) in self.parks.items():
            n = len(toks)
            if n > best and n <= len(target) and tuple(target[:n]) == toks:
                best, src = n, ("park", slot)
        if src is None:
            self.eng.reset()
            self.hist = []
            self.source = "fresh"
        elif isinstance(src, tuple):
            toks = self.parks[src[1]][0]
            self.eng._check(self.eng.lib.faie2_park_load(src[1], common_prefix(self.hist, toks)))
            self.hist = list(toks)
            self.parks[src[1]] = (toks, time.time())
            self.source = "park"
        elif src != "live":
            self.eng._check(self.eng.lib.faie2_snapshot_load(src))
            self.hist = list(self.snaps[src][0])
            self.snaps[src] = (self.snaps[src][0], time.time())
            self.source = "snapshot"
        else:
            self.source = "live"
        self.live_sys = min(marks, default=0)
        reused = len(self.hist)
        pos = reused
        for b in sorted({m for m in marks if reused < m <= len(target)} | {len(target)}):
            while pos < b:
                chunk = target[pos:min(pos + 64, b)]   # 64-token prefill forwards (bit-identical to 8-token ones)
                self.eng.forward(chunk, want_logits=False)
                pos += len(chunk)
            self.hist = list(target[:pos])
            if b > reused:
                self._save(self.hist)
        return prompt[-1], reused, len(target) - reused

    def generate(self, prompt, max_new, marks, on_tokens, pictures=None):
        """Speculative greedy decode. on_tokens(new_ids) -> True to stop. Returns (tokens, finish, stats).
        pictures: (rows float32 [n, D], desc [first, nx, ny]*k) for a prompt whose picture runs are expanded."""
        if pictures:
            if not self.has_images:
                raise RuntimeError("this faie2.dll has no picture path (faie2_set_images)")
            rows, desc = pictures
            rows = np.ascontiguousarray(rows, dtype=np.float32)
            d = np.ascontiguousarray(desc, dtype=np.int32)
            self.eng._check(self.eng.lib.faie2_set_images(rows.ctypes.data, rows.shape[0], d.ctypes.data, len(desc) // 3))
            self.pictures = True
            try:
                return self._generate(prompt, max_new, marks, on_tokens)
            finally:
                self.pictures = False
                self.eng.reset()
                self.hist, self.snaps = [], {}
                self.eng._check(self.eng.lib.faie2_set_images(None, 0, None, 0))
        return self._generate(prompt, max_new, marks, on_tokens)

    def _generate(self, prompt, max_new, marks, on_tokens):
        t0 = time.perf_counter()
        try:
            anchor, reused, prefilled = self.prepare(prompt, marks)
        except RuntimeError:
            # hist can no longer be trusted to match the engine; a later request must not reuse this state
            self.eng.reset()
            self.hist, self.snaps = [], {}
            raise
        t1 = time.perf_counter()
        self.eng.spec_begin(anchor)
        pending, out, finish = anchor, [], "length"
        while len(out) < max_new:
            if self.eng.n_past() + 8 > self.ctx:
                break
            emit, _ = self.eng.spec_step()
            self.hist += [pending] + emit[:-1]
            pending = emit[-1]
            stop = next((i for i, t in enumerate(emit) if t == EOS), None)
            new = emit if stop is None else emit[:stop]
            new = new[:max_new - len(out)]
            out += new
            if stop is not None:
                finish = "stop"
                if new:
                    on_tokens(new)
                break
            if on_tokens(new):
                finish = "stop"
                break
        t2 = time.perf_counter()
        stats = {"prompt_n": len(prompt), "cached_n": reused, "cache_source": self.source, "prompt_ms": round((t1 - t0) * 1e3, 1),
                 "prefilled_n": prefilled, "predicted_n": len(out), "predicted_ms": round((t2 - t1) * 1e3, 1),
                 "predicted_per_second": round(len(out) / max(t2 - t1, 1e-9), 1)}
        return out, finish, stats


# ---------------------------------------------------------------------------------------------
# text: incremental decode, reasoning / content / tool-call split

class Stream:
    """Turns generated ids into (reasoning, content, tool-call) text with a hold-back for partial tags."""
    THINK_END = "</think>"
    TOOL_START = "<tool_call>"

    def __init__(self, tok, thinking, stops):
        self.tok, self.ids, self.done = tok, [], 0
        self.text = ""
        self.mode = "think" if thinking else "content"
        self.sent = {"reasoning": 0, "content": 0}
        self.reasoning, self.content, self.tool_text = "", "", ""
        self.stops = [s for s in (stops or []) if s]
        self.stopped = False

    def push(self, ids):
        self.ids += ids
        t = self.tok.decode(self.ids[self.done:])
        if t.endswith("\ufffd") and len(self.ids) - self.done < 8:   # likely a UTF-8 sequence split across ids
            return
        self.text += t
        self.done = len(self.ids)
        self._split()

    def _split(self):
        text = self.text
        if self.mode == "think":
            i = text.find(self.THINK_END)
            if i < 0:
                self.reasoning = text
                return
            self.reasoning = text[:i]
            self.mode = "content"
            self.body_start = i + len(self.THINK_END)
        body = text[getattr(self, "body_start", 0):].lstrip("\n")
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


TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(tool_text, tools):
    props = {}
    for t in tools or []:
        f = t.get("function", t)
        props[f.get("name")] = (f.get("parameters") or {}).get("properties") or {}
    calls = []
    for m in TOOL_RE.finditer(tool_text):
        name = m.group(1).strip()
        args = {}
        for pm in PARAM_RE.finditer(m.group(2)):
            k, v = pm.group(1).strip(), pm.group(2)
            typ = props.get(name, {}).get(k, {}).get("type")
            if typ == "string":
                args[k] = v
            else:
                try:
                    args[k] = json.loads(v)
                except (ValueError, TypeError):
                    args[k] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls


def normalize_messages(messages):
    """OpenAI wire format -> what the Qwen template expects (tool-call arguments as mappings)."""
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
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def prefix_marks(tok, prompt):
    """Snapshot points: end of the system block, start of the generation prompt (last <|im_start|>)."""
    im_start, im_end = tok.tk.token_to_id("<|im_start|>"), tok.im_end
    marks = set()
    if im_end in prompt:
        i = prompt.index(im_end)
        marks.add(i + 2)                                   # <|im_end|> "\n"
    starts = [i for i, t in enumerate(prompt) if t == im_start]
    if starts:
        marks.add(starts[-1])
    return marks


# ---------------------------------------------------------------------------------------------
# HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FAIE2"

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            return self._json(200, {"status": "ok", "lanes": getattr(ENG, "lanes", 1),
                                     "queue_depth": ENG.pending.qsize() if isinstance(ENG, LaneEngine) else 0})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": ARGS.alias, "object": "model", "owned_by": "faie2"}]})
        if self.path == "/props":
            return self._json(200, {"model": ARGS.alias, "n_ctx": ENG.ctx, "snapshots": ENG.nsnap,
                                    "load_s": round(ENG.load_s, 1), "engine": "FAIE2",
                                    "park_gb": round(ENG.park_limit / 2 ** 30, 1),
                                    "parked_sessions": sorted(len(t) for t, _ in list(ENG.parks.values()))})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if isinstance(ENG, LaneEngine):
            self.connection.settimeout(30)  # slow clients cannot retain a handler indefinitely
        try:
            req = self._body()
            route = {"/v1/chat/completions": self.chat, "/chat/completions": self.chat,
                     "/v1/completions": self.completions, "/completion": self.completion_llama,
                     "/tokenize": self.tokenize, "/detokenize": self.detokenize,
                     "/apply-template": self.apply_template}.get(self.path)
            if not route:
                return self._json(404, {"error": "not found"})
            route(req)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True
        except LaneBusy as e:
            if getattr(self, "_sse_started", False):
                self.wfile.write(b"data: " + json.dumps({"error": {"message": str(e), "type": "overloaded"}}).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                self._json(503, {"error": {"message": str(e), "type": "overloaded"}})
        except LaneInvalid as e:
            self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except ContextExceeded as e:
            self._json(400, {"error": {"message": str(e), "type": "invalid_request_error", "code": "context_length_exceeded"}})
        except Exception as e:  # report, keep serving
            traceback.print_exc()
            try:
                self._json(500, {"error": {"message": str(e), "type": type(e).__name__}})
            except Exception:
                pass

    # --- helpers ---
    def tokenize(self, req):
        self._json(200, {"tokens": TOK.encode(req.get("content", ""))})

    def detokenize(self, req):
        self._json(200, {"content": TOK.decode(req.get("tokens", []))})

    def _template_kwargs(self, req):
        kw = dict(req.get("chat_template_kwargs") or {})
        if "reasoning_effort" in req and "reasoning_effort" not in kw:
            kw["reasoning_effort"] = req["reasoning_effort"]
        if "reasoning_effort" in kw:
            # The template accepts only low/medium/xhigh and raises on anything else; agents send the wider OpenAI set.
            effort = str(kw.pop("reasoning_effort") or "").strip().lower()
            if effort in ("none", "off", "disabled"):
                kw["enable_thinking"] = False
            elif effort in EFFORT:
                kw["reasoning_effort"] = EFFORT[effort]
        return kw

    def apply_template(self, req):
        text = TOK.render(normalize_messages(req["messages"]), tools=req.get("tools"), **self._template_kwargs(req))
        self._json(200, {"prompt": text})

    def _max_new(self, req, prompt_len):
        m = req.get("max_completion_tokens") or req.get("max_tokens") or req.get("n_predict") or -1
        room = ENG.ctx - prompt_len - 8
        if room < 1:
            raise ContextExceeded(f"context_length_exceeded: prompt has {prompt_len} tokens, over this model's "
                                  f"maximum context length of {ENG.ctx} tokens")
        return room if m is None or m < 0 else min(m, room)

    # --- llama-server style /completion (used by the existing benchmarks) ---
    def completion_llama(self, req):
        p = req.get("prompt", "")
        prompt = p if isinstance(p, list) else TOK.encode(p)
        max_new = self._max_new(req, len(prompt))
        with ENG.lock:
            out, finish, stats = ENG.generate(prompt, max_new, prefix_marks(TOK, prompt), lambda ids: False)
        res = {"content": TOK.decode(out), "stop_type": "eos" if finish == "stop" else "limit", "timings": stats,
               "tokens_predicted": len(out), "tokens_evaluated": len(prompt)}
        if req.get("return_tokens"):
            res["tokens"] = out
        self._json(200, res)

    # --- OpenAI /v1/completions ---
    def completions(self, req):
        p = req.get("prompt", "")
        prompt = p if isinstance(p, list) and p and isinstance(p[0], int) else TOK.encode(p if isinstance(p, str) else p[0])
        max_new = self._max_new(req, len(prompt))
        stops = req.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        st = Stream(TOK, False, stops)
        with ENG.lock:
            out, finish, stats = ENG.generate(prompt, max_new, prefix_marks(TOK, prompt),
                                              lambda ids: (st.push(ids), st.stopped)[1])
        self._json(200, {"id": "cmpl-" + uuid.uuid4().hex[:24], "object": "text_completion", "created": int(time.time()),
                         "model": ARGS.alias, "system_fingerprint": FINGERPRINT,
                         "choices": [{"index": 0, "text": st.content, "finish_reason": finish}],
                         "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(out),
                                   "total_tokens": len(prompt) + len(out)}, "timings": stats})

    def _journal(self, req, st, calls, finish, stats):
        if JOURNAL and not self.headers.get("X-FAIE-No-Journal"):
            JOURNAL.add(ARGS.alias, req["messages"], st.content, len(st.reasoning),
                        [c["function"]["name"] for c in calls], finish, stats)

    # --- OpenAI /v1/chat/completions ---
    def chat(self, req):
        tools = req.get("tools") if req.get("tool_choice") != "none" else None
        kw = self._template_kwargs(req)
        thinking = kw.get("enable_thinking", True) is not False
        messages, paths = split_pictures(req["messages"], VISION.dir if VISION else tempfile.gettempdir())
        if paths and isinstance(ENG, LaneEngine):
            raise LaneInvalid("Lane mode is text-only; use the single-stream server for images")
        if paths and VISION is None:
            raise ValueError("pictures are off on this server (FAIE has no picture encoder of its own yet)")
        text = TOK.render(normalize_messages(messages), tools=tools, **kw)
        prompt = TOK.encode(text)
        pictures, vis_ms = None, 0.0
        if paths:
            t_enc = time.perf_counter()
            try:
                enc = [VISION.encode(pth) for pth in paths]
            finally:
                VISION.close()   # its VRAM back to the engine before the prefill
            vis_wall = round((time.perf_counter() - t_enc) * 1e3, 1)
            prompt, desc = expand_pictures(prompt, [(nx, ny) for _, nx, ny, _ in enc])
            pictures = (np.concatenate([r for r, _, _, _ in enc]), desc)
            vis_ms = sum(ms for _, _, _, ms in enc)
        max_new = self._max_new(req, len(prompt))
        stops = req.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        st = Stream(TOK, thinking, stops)
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        base = {"id": cid, "created": created, "model": ARGS.alias, "system_fingerprint": FINGERPRINT}

        if not req.get("stream"):
            with ENG.lock:
                out, finish, stats = ENG.generate(prompt, max_new, prefix_marks(TOK, prompt),
                                                  lambda ids: (st.push(ids), st.stopped)[1], pictures)
            if pictures:
                stats["pictures"], stats["vision_ms"], stats["vision_wall_ms"] = len(desc) // 3, vis_ms, vis_wall
            msg = {"role": "assistant", "content": st.content.strip() or None}
            if thinking:
                msg["reasoning_content"] = st.reasoning.strip()
            calls = parse_tool_calls(st.tool_text, tools) if st.tool_text else []
            if calls:
                msg["tool_calls"] = calls
                finish = "tool_calls"
            self._journal(req, st, calls, finish, stats)
            return self._json(200, dict(base, object="chat.completion",
                                        choices=[{"index": 0, "message": msg, "finish_reason": finish}],
                                        usage={"prompt_tokens": len(prompt), "completion_tokens": len(out),
                                               "total_tokens": len(prompt) + len(out),
                                               "prompt_tokens_details": {"cached_tokens": stats["cached_n"]}},
                                        timings=stats))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(delta, finish=None, extra=None):
            chunk = dict(base, object="chat.completion.chunk",
                         choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
            if extra:
                chunk.update(extra)
            self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        self._sse_started = True
        send({"role": "assistant", "content": ""})

        def on_tokens(ids):
            st.push(ids)
            d = st.deltas()
            if d:
                send(d)
            return st.stopped

        with ENG.lock:
            out, finish, stats = ENG.generate(prompt, max_new, prefix_marks(TOK, prompt), on_tokens, pictures)
        d = st.deltas(final=True)
        if d:
            send(d)
        calls = parse_tool_calls(st.tool_text, tools) if st.tool_text else []
        if calls:
            send({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})
            finish = "tool_calls"
        self._journal(req, st, calls, finish, stats)
        usage ={"prompt_tokens": len(prompt), "completion_tokens": len(out), "total_tokens": len(prompt) + len(out)}
        send({}, finish, {"usage": usage, "timings": stats})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


VISION = None


def main():
    global ARGS, ENG, TOK, EOS, JOURNAL, VISION
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--draft", default=DRAFT)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--snapshots", type=int, default=4)
    ap.add_argument("--lanes", type=int, choices=(1, 2, 4, 8), default=1, help="opt-in text microbatch lanes; fresh cache per batch")
    ap.add_argument("--batch-wait-ms", type=float, default=20.0, help="microbatch collection window, 0..100 ms")
    ap.add_argument("--alias", default="qwen3.8-27b-faie2")
    ap.add_argument("--mmproj", default=MMPROJ, help="the model's vision tower + projector (pictures)")
    ap.add_argument("--vision", action="store_true", help="pictures on (opt-in: the only encoder today is engine/core's "
                    "maya-vision, Project Maya's code, which Ahmad ruled 2026-11-09 is not ours and is never run)")
    ap.add_argument("--vision-cpu", action="store_true", help="run the picture encoder on the CPU")
    ap.add_argument("--park-gb", type=float, default=12.0, help="host RAM for parked sessions; 0 turns parking off")
    ap.add_argument("--journal", default=os.path.join(HERE, "..", "learning", "episodes"), help="empty turns the journal off")
    ARGS = ap.parse_args()
    if not 0 <= ARGS.batch_wait_ms <= 100:
        ap.error("--batch-wait-ms must be between 0 and 100")
    if ARGS.lanes > 1 and ARGS.vision:
        ap.error("lane mode is text-only; use --lanes 1 for images")
    if ARGS.lanes > 1 and ARGS.ctx > 4096:
        ap.error("lane mode currently supports at most 4096 context tokens per lane")
    JOURNAL = EpisodeLog(ARGS.journal) if ARGS.journal else None
    TOK = QwenTokenizer(ARGS.model)
    EOS = TOK.eos
    ENG = Engine(ARGS.model, ARGS.draft, ARGS.ctx, ARGS.snapshots if ARGS.lanes == 1 else 0,
                 ARGS.park_gb if ARGS.lanes == 1 else 0, lanes=ARGS.lanes)
    if ARGS.lanes > 1:
        ENG = LaneEngine(ENG, ARGS.lanes, EOS, wait_ms=ARGS.batch_wait_ms)
    if ARGS.vision and os.path.exists(ARGS.mmproj) and os.path.exists(VISION_EXE) and ENG.has_images:
        VISION = Vision(ARGS.mmproj, ARGS.model, gpu=not ARGS.vision_cpu)
    # Eight simultaneous clients must not overflow Python's five-connection default backlog.
    ThreadingHTTPServer.request_queue_size = 128
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    print(f"FAIE2 server ready on http://{ARGS.host}:{ARGS.port}  ctx={ARGS.ctx} snapshots={ARGS.snapshots} "
          f"load {ENG.load_s:.1f} s  GPU={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}  "
          f"pictures={'on' if VISION else 'off'}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
