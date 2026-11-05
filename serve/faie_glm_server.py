"""FAIE-GLM HTTP front: OpenAI-style API on 127.0.0.1:8312 over ONE faie_glm2.exe --serve process (FAIE's own engine).
fn_server.py on :8310 routes model "glm-5.3-flash" here (fn_backends.glm*.json, backend type "openai").

  python -I faie_glm_server.py [--port 8312]

  GET  /health                 {"status": "ok"} once the engine printed READY
  GET  /v1/models
  POST /v1/chat/completions    messages, max_tokens, stream (SSE), reasoning_effort; greedy; concurrent requests
                               (each its own engine lane, continuously batched; more than the lanes wait in the engine)
Reasoning (text before </think>) goes out as reasoning_content, the rest as content. Tools are not handled yet.
Tokenizer: engine/glm/vendor/strata_tokenizer.py (copied from Project Maya, MIT, see vendor/MAYA_LICENSE).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import queue
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ENGINE_DIR = r"E:\ABU\FAIE2\engine\glm"
sys.path.insert(0, os.path.join(ENGINE_DIR, "vendor"))
import jinja2  # noqa: E402
import strata_tokenizer as ST  # noqa: E402

PACK = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M_fixed\pack\tokenizer"
MODEL = "glm-5.3-flash"
STOPS = (154820, 154827, 154829)   # <|endoftext|> <|user|> <|observation|>
THINK, UNTHINK = 154841, 154842    # <think> </think>

tok = ST.Tokenizer.from_dir(PACK)
tpl = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).from_string(
    open(os.path.join(PACK, "chat_template.jinja"), encoding="utf-8").read())


class Engine:
    def __init__(self):
        self.lock = threading.Lock()   # one writer on the engine's stdin
        self.ready = False
        self.maxctx = 0
        self.lanes = 1
        self.q = {}                    # request id -> queue of the engine's lines for it
        self.n = 0
        self.p = subprocess.Popen([os.path.join(ENGINE_DIR, "faie_glm2.exe"), "--serve"], cwd=ENGINE_DIR,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        for line in self.p.stdout:
            print("engine:", line.rstrip(), flush=True)
            if line.startswith("READY"):
                f = line.split()
                self.maxctx = int(f[1])
                self.lanes = int(f[2]) if len(f) > 2 else 1
                self.ready = True
                threading.Thread(target=self._read, daemon=True).start()
                return
            if line.startswith("FAIL"):
                break
        raise SystemExit("engine did not reach READY")

    def _read(self):
        """The engine's stdout: T/END/ERR <rid> ... lines to their request's queue; FAIL or exit to every request."""
        for line in self.p.stdout:
            f = line.split()
            if len(f) > 1 and f[0] in ("T", "END", "ERR") and f[1] in self.q:
                self.q[f[1]].put(f)
            elif f and f[0] == "FAIL":
                print("engine:", line.rstrip(), flush=True)
                self.ready = False
                for q in list(self.q.values()):
                    q.put(f)
            elif f:
                print("engine:", line.rstrip(), flush=True)
        self.ready = False
        for q in list(self.q.values()):
            q.put(["FAIL", "engine exited"])

    def generate(self, ids, nmax):
        """Yields token ids, then a final dict with the engine's END numbers."""
        q = queue.Queue()
        with self.lock:
            self.n += 1
            rid = f"r{self.n}"
            self.q[rid] = q
            self.p.stdin.write(f"R {rid} {nmax} {','.join(map(str, STOPS))} {','.join(map(str, ids))}\n")
            self.p.stdin.flush()
        try:
            while True:
                f = q.get()
                if f[0] == "T":
                    yield int(f[2])
                elif f[0] == "END":
                    _, _, npr, ngen, ttft, tps = f
                    yield {"prompt_tokens": int(npr), "completion_tokens": int(ngen), "ttft_ms": float(ttft),
                           "decode_tps": float(tps)}
                    return
                elif f[0] == "ERR":
                    raise ValueError(" ".join(f[2:]))
                else:
                    raise RuntimeError(" ".join(f))
        finally:
            self.q.pop(rid, None)


class Splitter:
    """Generated ids -> (reasoning, content) text deltas; holds back a partial UTF-8 character."""

    def __init__(self, thinking):
        self.part = {"reasoning": [], "content": []}
        self.sent = {"reasoning": 0, "content": 0}
        self.cur = "reasoning" if thinking else "content"

    def push(self, t):
        if t == UNTHINK:
            self.cur = "content"
            return None
        if t in STOPS or t == THINK:
            return None
        self.part[self.cur].append(t)
        text = tok.decode(self.part[self.cur])
        if text.endswith("\ufffd"):
            return None
        d = text[self.sent[self.cur]:]
        self.sent[self.cur] = len(text)
        return (self.cur, d) if d else None

    def text(self, k):
        return tok.decode(self.part[k])


engine = None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        print(time.strftime("%H:%M:%S"), fmt % a, flush=True)

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            ok = engine is not None and engine.ready
            return self._json(200 if ok else 503, {"status": "ok" if ok else "loading", "engine": "faie_glm2"})
        if self.path in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "faie"}]})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": "not found"})
        if engine is None or not engine.ready:
            return self._json(503, {"error": {"message": "FAIE engine is loading or unavailable", "type": "engine_not_ready"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            kw = {"messages": req["messages"], "add_generation_prompt": True}
            if req.get("reasoning_effort"):
                kw["reasoning_effort"] = req["reasoning_effort"]
            ids = tok.encode(tpl.render(**kw), parse_special=True)
        except Exception as e:  # noqa: BLE001
            return self._json(400, {"error": {"message": f"bad request: {e}"}})
        room = engine.maxctx - len(ids)
        if room < 1:
            return self._json(400, {"error": {"message": f"prompt is {len(ids)} tokens; FAIE-GLM stage 1 holds "
                                              f"{engine.maxctx} positions"}})
        nmax = min(int(req.get("max_tokens") or req.get("max_completion_tokens") or room), room)
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        sp = Splitter(ids[-1] == THINK)
        stream = bool(req.get("stream"))
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
        stats, last = None, None
        try:
            for x in engine.generate(ids, nmax):
                if isinstance(x, dict):
                    stats = x
                    break
                last = x
                d = sp.push(x)
                if stream and d:
                    key = "reasoning_content" if d[0] == "reasoning" else "content"
                    self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                               "choices": [{"index": 0, "delta": {key: d[1]}, "finish_reason": None}]})
        # a client that hangs up mid-stream is ignored by _sse, so the loop above still drains the engine's request
        except Exception as e:  # noqa: BLE001
            if stream:
                return self._sse({"error": {"message": str(e)}}, end=True)
            return self._json(500, {"error": {"message": str(e)}})
        finish = "stop" if last in STOPS else "length"
        usage = {"prompt_tokens": stats["prompt_tokens"], "completion_tokens": stats["completion_tokens"],
                 "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"],
                 "faie": {"ttft_ms": stats["ttft_ms"], "decode_tps": stats["decode_tps"]}}
        print(f"served: {usage}", flush=True)
        if stream:
            return self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                              "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}, end=True)
        msg = {"role": "assistant", "content": sp.text("content")}
        if sp.part["reasoning"]:
            msg["reasoning_content"] = sp.text("reasoning")
        self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})

    def _sse(self, obj, end=False):
        try:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            if end:
                self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8312)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()   # /health answers "loading" during the load
    print(f"FAIE-GLM front on 127.0.0.1:{a.port}, loading engine ...", flush=True)
    engine = Engine()
    print("FAIE-GLM ready", flush=True)
    # Exit with the engine so the watchdog can recover a dead front.
    while engine.p.poll() is None:
        time.sleep(1)
    raise SystemExit(f"FAIE engine exited with code {engine.p.returncode}; front is stopping for watchdog recovery")
