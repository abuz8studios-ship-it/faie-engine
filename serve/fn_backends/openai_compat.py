"""Proxy backend for any OpenAI-compatible server: llama.cpp's llama-server, Modular MAX (`max serve`), vLLM, or a
cloud API with the user's own key. The front door does not install, start or stop these servers; it only forwards.

Config keys:
  base_url      e.g. http://127.0.0.1:8080/v1
  models        {"public id": "upstream model id"}; requests name the public id
  api_key_env   name of the environment variable holding the key (never the key itself)
  cloud         true for a remote API: never the default, never a fallback, no network call at start
  free_only     (cloud, default true) refuse upstream ids that do not end in ":free" (OpenRouter's free tier)
  fallback      (local only) serve requests whose backend is down
  timeout       seconds, default 900
"""

import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request

from . import register
from .base import Backend, BackendError

LOOPBACK = ("127.0.0.1", "localhost", "::1", "[::1]")


@register("openai")
class OpenAICompat(Backend):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.base = (cfg.get("base_url") or "").rstrip("/")
        self.map = dict(cfg.get("models") or {})
        self.timeout = float(cfg.get("timeout", 900))
        self.free_only = bool(cfg.get("free_only", True)) if self.cloud else False
        host = urllib.parse.urlparse(self.base).hostname or ""
        # local upstreams bypass HTTP(S)_PROXY; remote ones use the system's proxy settings
        handlers = [urllib.request.ProxyHandler({})] if host in LOOPBACK else []
        self.opener = urllib.request.build_opener(*handlers)

    def model_ids(self):
        return list(self.map)

    def _headers(self):
        h = {"Content-Type": "application/json"}
        env = self.cfg.get("api_key_env")
        if env and os.environ.get(env):
            h["Authorization"] = "Bearer " + os.environ[env]
        return h

    def start(self):
        if not self.base or not self.map:
            raise ValueError("needs base_url and models")
        if self.cloud:
            env = self.cfg.get("api_key_env")
            if not env or not os.environ.get(env):
                self.available, self.reason = False, f"set {env or 'api_key_env'} to your own API key to enable it"
                return
            if self.free_only:
                paid = [u for u in self.map.values() if not str(u).endswith(":free")]
                if paid:
                    self.available, self.reason = False, (f"free_only is on and {paid} are not free-tier ids "
                                                          "(':free' suffix); set free_only false only if you accept charges")
                    return
            self.available, self.reason = True, ""
            return
        try:   # local upstream: is it running?
            with self.opener.open(urllib.request.Request(self.base + "/models", headers=self._headers()), timeout=3) as r:
                raw = r.read()
                if self.cfg.get("managed_selector"):
                    rows = json.loads(raw).get("data", [])
                    self.selector_models = {m["id"]: m for m in rows if isinstance(m, dict) and isinstance(m.get("id"), str)}
            self.available, self.reason = True, ""
        except (urllib.error.URLError, socket.timeout, ConnectionError, OSError, ValueError) as e:
            self.available, self.reason = False, f"no OpenAI-compatible server at {self.base} ({getattr(e, 'reason', e)})"

    def _post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode("utf-8"), headers=self._headers())
        try:
            return self.opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:2000]
            raise BackendError(e.code, f"{self.name}: upstream returned {e.code}: {detail}", "upstream_error")
        except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
            raise BackendError(502, f"{self.name}: upstream {self.base} unreachable ({getattr(e, 'reason', e)})", "upstream_error")

    def _relay(self, path, req, model, sink):
        body = dict(req, model=self.map[model])
        resp = self._post(path, body)
        if sink is None:
            with resp:
                out = json.loads(resp.read())
            out["model"] = model
            return out
        sink.start()
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if isinstance(obj, dict) and "model" in obj:
                    obj["model"] = model
                sink.chunk(obj)
        sink.done()
        return None

    def chat(self, req, model, sink=None):
        return self._relay("/chat/completions", req, model, sink)

    def completions(self, req, model, sink=None):
        return self._relay("/completions", req, model, sink)

    def props(self):
        return {"backend": self.name, "type": self.kind, "base_url": self.base, "cloud": self.cloud,
                "free_only": self.free_only, "models": self.map}
