"""FAIE2-FN server: one OpenAI-compatible front door on 127.0.0.1:8310 over the FAIE2-FN engine and, optionally,
other backends (llama.cpp, Modular MAX, vLLM, a cloud API with your own key). See fn_backends/__init__.py.

  python serve/fn_server.py [--port 8310] [--config fn_backends.json] [--ctx 16384] [--snapshots 4]
                            [--sampling greedy|honor] [--alias ID] [--model PATH] [--dll PATH]

Endpoints (the shape of serve/faie2_server.py in the FAIE2 27B line)
  POST /v1/chat/completions   messages, tools (Qwen <tool_call> <-> OpenAI tool_calls), stream (SSE), reasoning split
                              into reasoning_content, chat_template_kwargs / reasoning_effort
  POST /v1/completions        prompt as text or token ids
  POST /completion            llama-server style (prompt text or ids, n_predict, return_tokens)
  POST /tokenize /detokenize /apply-template    (FAIE2-FN backend)
  GET  /health /v1/models /props   /v1/models: loaded brains, then every brain in serve/brains.json (loaded: false)
  GET  /  (/studio, /bench)   FAIE2 Studio: chat, live benchmark, engine telemetry (serve/studio.html)
  GET  /bench/prompts /bench/system /studio/measurements    its prompts, the machine, the measured engine figures
  Request extension: "fn_decode": "spec" | "plain" | "host" picks the greedy decode path (identical tokens).

One request at a time per local engine (a lock queues the others). Listens on the loopback interface only.
"""

import argparse
import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "flashnext"))   # bench_prompts (the /bench page's prompts)
from fn_backends import BackendError, Registry, load_config  # noqa: E402

LOOPBACK = ("127.0.0.1", "localhost")


class Sink:
    """Server-sent events on one HTTP response."""

    def __init__(self, handler, backend):
        self.h, self.backend, self.started = handler, backend, False

    def start(self):
        if self.started:
            return
        self.started = True
        h = self.h
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Cache-Control", "no-cache")
        h.send_header("Connection", "close")
        h.send_header("X-FN-Backend", self.backend.name)
        h.end_headers()

    def chunk(self, obj):
        self.h.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
        self.h.wfile.flush()

    def done(self):
        self.h.wfile.write(b"data: [DONE]\n\n")
        self.h.wfile.flush()
        self.h.close_connection = True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FAIE2-FN"

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _json(self, code, obj, backend=None):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if backend is not None:
            self.send_header("X-FN-Backend", backend.name)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, message, kind="invalid_request_error"):
        self._json(code, {"error": {"message": message, "type": kind, "code": code}})

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _local(self):
        """The FAIE2-FN backend, for the endpoints only it serves."""
        b = next((b for b in self.server.reg.available() if b.kind == "faie2fn"), None)
        if b is None:
            raise BackendError(503, "the FAIE2-FN backend is not available: "
                               + (next((x.reason for x in self.server.reg.backends if x.kind == "faie2fn"), "") or "not configured"))
        return b

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/v1/health"):
            h = self.server.reg.health()
            return self._json(200 if h["status"] == "ok" else 503, h)
        if path in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": self.server.reg.models()})
        if path == "/props":
            return self._json(200, {"default": self.server.reg.default, "backends": [b.props() for b in self.server.reg.backends]})
        if path.startswith("/api/studio/"):
            return studio_api(self, "GET", path)
        dist = os.path.join(HERE, "studio", "dist")
        if path in ("/", "/studio", "/studio/", "/bench", "/bench/"):
            built = os.path.join(dist, "index.html")
            return self._file(built if os.path.isfile(built) else os.path.join(HERE, "studio.html"), "text/html; charset=utf-8")
        if path == "/classic":
            return self._file(os.path.join(HERE, "studio.html"), "text/html; charset=utf-8")
        if path.startswith("/assets/") and os.path.isdir(dist):
            f = os.path.normpath(os.path.join(dist, path.lstrip("/")))
            if f.startswith(os.path.normpath(dist) + os.sep) and os.path.isfile(f):
                return self._file(f, STATIC_TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))
        if path == "/studio/measurements":
            return self._json(200, measurements())
        if path == "/bench/prompts":
            from bench_prompts import CATEGORIES
            return self._json(200, CATEGORIES)
        if path == "/bench/system":
            return self._json(200, system_info(self.server.reg))
        self._error(404, "not found")

    def _file(self, fpath, ctype):
        with open(fpath, "rb") as fh:
            body = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/studio/"):
            return studio_api(self, "POST", path)
        route = {"/v1/chat/completions": self.chat, "/chat/completions": self.chat,
                 "/v1/completions": self.completions, "/completions": self.completions,
                 "/completion": self.completion_llama, "/tokenize": self.tokenize, "/detokenize": self.detokenize,
                 "/apply-template": self.apply_template}.get(path)
        if not route:
            return self._error(404, "not found")
        self.sink = None
        try:
            req = self._body()
            if not isinstance(req, dict):
                raise BackendError(400, "the request body must be a JSON object")
            route(req)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except BackendError as e:
            self._fail(e.status, e.message, e.kind)
        except ValueError as e:
            self._fail(400, f"bad request: {e}", "invalid_request_error")
        except Exception as e:  # report, keep serving
            traceback.print_exc()
            self._fail(500, f"{type(e).__name__}: {e}", "server_error")

    def _fail(self, code, message, kind):
        try:
            if self.sink is not None and self.sink.started:   # mid-stream: an error event, then end the stream
                self.sink.chunk({"error": {"message": message, "type": kind, "code": code}})
                self.sink.done()
            else:
                self._error(code, message, kind)
        except Exception:
            pass

    def chat(self, req):
        backend, model = self.server.reg.route(req.get("model"))
        if req.get("stream"):
            self.sink = Sink(self, backend)
            return backend.chat(req, model, self.sink)
        self._json(200, backend.chat(req, model, None), backend)

    def completions(self, req):
        backend, model = self.server.reg.route(req.get("model"))
        if req.get("stream"):
            self.sink = Sink(self, backend)
            return backend.completions(req, model, self.sink)
        self._json(200, backend.completions(req, model, None), backend)

    def completion_llama(self, req):
        b = self._local()
        p = req.get("prompt", "")
        prompt = p if isinstance(p, list) else b.tokenize(p)
        body = {"prompt": prompt, "max_tokens": req.get("n_predict", -1), "stop": req.get("stop"),
                "return_tokens": req.get("return_tokens")}
        r = b.completions(body, b.model, None)
        out = {"content": r["choices"][0]["text"], "timings": r["timings"],
               "stop_type": "eos" if r["choices"][0]["finish_reason"] == "stop" else "limit",
               "tokens_predicted": r["usage"]["completion_tokens"], "tokens_evaluated": r["usage"]["prompt_tokens"]}
        if "tokens" in r:
            out["tokens"] = r["tokens"]
        self._json(200, out, b)

    def tokenize(self, req):
        self._json(200, {"tokens": self._local().tokenize(req.get("content", ""))})

    def detokenize(self, req):
        self._json(200, {"content": self._local().detokenize(req.get("tokens", []))})

    def apply_template(self, req):
        text, _, _ = self._local().render(req)
        self._json(200, {"prompt": text})


STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                ".png": "image/png", ".ico": "image/x-icon", ".woff2": "font/woff2", ".json": "application/json"}


def studio_api(handler, method, path):
    """/api/studio/* belongs to serve/studio_api.py (the Studio app's own endpoints), re-imported on every call so
    the app can grow its API without a server restart. Its handle(handler, method, path, reg) answers the request."""
    import importlib
    try:
        mod = importlib.reload(sys.modules["studio_api"]) if "studio_api" in sys.modules else importlib.import_module("studio_api")
    except ModuleNotFoundError:
        return handler._error(404, "no studio_api.py")
    try:
        return mod.handle(handler, method, path, handler.server.reg)
    except Exception as e:  # report, keep serving
        traceback.print_exc()
        return handler._error(500, f"{type(e).__name__}: {e}", "server_error")


MEASURED = os.path.join(HERE, "..", "flashnext", "hop_20261028")


def measurements():
    """The latest measured engine figures on disk (probe_fn.py, bench_decode_fn.py), for the Studio's engine page."""
    out = {}
    for key, name in (("probe", "probe_ntall.json"), ("decode", "decode_ship.json"), ("spec", "spec_ship.json")):
        try:
            with open(os.path.join(MEASURED, name), encoding="utf-8") as fh:
                out[key] = json.load(fh)
        except (OSError, ValueError):
            pass
    return out


def system_info(reg):
    """The machine the benchmark page reports: GPUs as nvidia-smi reads them now, and the engine's own properties."""
    import subprocess
    q = "index,name,driver_model.current,pcie.link.gen.max,pcie.link.width.current,display_active,memory.used,memory.total,temperature.gpu,clocks.sm,power.draw"
    gpus = []
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10)
        keys = q.split(",")
        gpus = [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in r.stdout.strip().splitlines()]
    except (OSError, subprocess.SubprocessError):
        pass
    return {"gpus": gpus, "backends": [b.props() for b in reg.backends], "os": sys.getwindowsversion().build
            if hasattr(sys, "getwindowsversion") else None}


def build_registry(a):
    cfg = load_config(a.config)
    fn_over = {k: v for k, v in (("ctx", a.ctx), ("snapshots", a.snapshots), ("sampling", a.sampling),
                                 ("model", a.alias), ("model_path", a.model), ("dll", a.dll),
                                 ("skip_gpucheck", a.skip_gpucheck or None)) if v is not None}
    overrides = {b["name"]: fn_over for b in cfg.get("backends", []) if b.get("type") == "faie2fn"}
    reg = Registry(cfg, overrides)
    brains = a.brains if a.brains is not None else os.path.join(HERE, "brains.json")
    if brains and os.path.isfile(brains):   # serve/brains_scan.py writes it; /v1/models lists every brain in it
        with open(brains, encoding="utf-8") as fh:
            reg.brains = json.load(fh).get("brains", [])
    return reg


def main(argv=None):
    ap = argparse.ArgumentParser(description="FAIE2-FN OpenAI-compatible server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8310)
    ap.add_argument("--config", default=None, help="backends JSON (default: the FAIE2-FN engine only)")
    ap.add_argument("--ctx", type=int, default=None, help="context for the FAIE2-FN engine (default 16384)")
    ap.add_argument("--snapshots", type=int, default=None, help="prefix-cache snapshots (default 4)")
    ap.add_argument("--sampling", choices=["greedy", "honor"], default=None)
    ap.add_argument("--alias", default=None, help="model id the FAIE2-FN engine answers to")
    ap.add_argument("--model", default=None, help="path of GGUF shard 1 (default: FN_MODEL)")
    ap.add_argument("--dll", default=None, help="path of faie2fn.dll (default: FN_DLL)")
    ap.add_argument("--skip-gpucheck", action="store_true")
    ap.add_argument("--brains", default=None, help="brain registry JSON (default serve/brains.json if present; a path that does not exist = none)")
    a = ap.parse_args(argv)
    if a.host not in LOOPBACK:
        sys.exit(f"refusing to listen on {a.host!r}: this server has no authentication and binds to the loopback "
                 f"interface only ({', '.join(LOOPBACK)})")
    reg = build_registry(a)
    srv = ThreadingHTTPServer(("127.0.0.1" if a.host == "localhost" else a.host, a.port), Handler)  # port busy: fail now
    srv.reg = reg
    t0 = time.time()
    if not reg.start():
        print("NOT READY: no backend is available (see the reasons above). FAIE2-FN needs Windows and two RTX 5090-class "
              "GPUs; on other machines add a llama.cpp / MAX / vLLM backend to --config (README, 'Fallback').", flush=True)
        sys.exit(2)
    print(f"FAIE2-FN server ready on http://{a.host}:{a.port}/v1  models: "
          f"{', '.join(m['id'] for m in reg.models())}  (start {time.time() - t0:.1f} s)", flush=True)
    if os.environ.get("FN_PID_FILE"):  # set by fn_server_detached.cmd, so serve_fn.ps1 -Stop finds this process
        with open(os.environ["FN_PID_FILE"], "w") as fh:
            fh.write(str(os.getpid()))
    srv.serve_forever()


if __name__ == "__main__":
    main()
