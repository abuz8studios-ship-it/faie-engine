"""Loopback-only FAIE Studio sidecar. Does not replace the inference front door."""
from __future__ import annotations

import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import socket
import time
from urllib.parse import unquote, urlsplit

from faie_gpu_control import GPUController, ControlError

VERSION = "0.1.0"
MAX_BODY = 1024 * 1024
MAX_INFERENCE_BODY = 64 * 1024 * 1024


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


class ControlServer(ThreadingHTTPServer):
    daemon_threads = True
    # Admit dual eight-lane bursts without TCP retry delays before GPU batching.
    # This is the socket accept backlog, not the bounded native work queue.
    request_queue_size = 128
    allow_reuse_address = False


def make_server(controller, host="127.0.0.1", port=8340, dist=None,
                upstream="http://127.0.0.1:8310", memory=None):
    if host != "127.0.0.1":
        raise ValueError("FAIE control server only binds 127.0.0.1")
    endpoint = urlsplit(upstream)
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost"} or endpoint.username or endpoint.password or endpoint.path not in {"", "/"} or endpoint.query or endpoint.fragment:
        raise ValueError("Upstream must be a fixed owner-selected HTTP loopback origin")
    upstream_port = endpoint.port or 80
    if port and upstream_port == port:
        raise ValueError("Upstream cannot be this control server's own port")
    root = Path(dist).resolve() if dist else None
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            # Request bodies, prompts, credentials and profile environments are never logged.
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def _json(self, status, obj):
            payload = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def _origin_guard(self, mutation=False):
            port = self.server.server_address[1]
            hosts = {"127.0.0.1:" + str(port), "localhost:" + str(port)}
            if self.headers.get("Host", "") not in hosts:
                raise ControlError("Unexpected Host header", 403)
            origin = self.headers.get("Origin")
            if origin is not None and origin not in {"http://" + h for h in hosts}:
                raise ControlError("Cross-origin requests are refused", 403)
            if self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}:
                raise ControlError("Cross-site requests are refused", 403)
            if mutation and not hmac.compare_digest(self.headers.get("X-FAIE-Control-Token", ""), token):
                raise ControlError("Missing or invalid FAIE control token; refresh Studio", 403)

        def _path(self):
            parsed = urlsplit(self.path)
            if parsed.scheme or parsed.netloc or not self.path.startswith("/"):
                raise ControlError("Absolute proxy URLs are refused", 400)
            return parsed

        def _body(self, limit=MAX_BODY):
            if self.headers.get("Transfer-Encoding") is not None:
                raise ControlError("Chunked request bodies are unsupported", 400)
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1:
                raise ControlError("Exactly one Content-Length is required", 411)
            try:
                length = int(lengths[0])
            except ValueError:
                raise ControlError("Invalid Content-Length", 400)
            if length < 0 or length > limit:
                raise ControlError("Request body exceeds the route byte limit", 413)
            data = self.rfile.read(length)
            if len(data) != length:
                raise ControlError("Incomplete request body", 400)
            return data

        def _proxy(self, path, data=None, port=None):
            destination = upstream_port if port is None else port
            if destination == self.server.server_address[1]:
                raise ControlError("Refusing a recursive model route", 409)
            conn = http.client.HTTPConnection("127.0.0.1", destination, timeout=1800)
            response_started = False
            try:
                headers = {"Accept": self.headers.get("Accept", "application/json")}
                if data is not None:
                    headers["Content-Type"] = "application/json"
                    headers["Content-Length"] = str(len(data))
                conn.request(self.command, path, body=data, headers=headers)
                response = conn.getresponse()
                # Do not follow redirects or relay hop-by-hop/CORS/cookie headers.
                self.send_response(response.status)
                self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self.end_headers()
                response_started = True
                self.close_connection = True
                while True:
                    chunk = response.read1(64 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (OSError, http.client.HTTPException, TimeoutError):
                self.close_connection = True
                if not response_started:
                    self._json(502, {"error": "Inference upstream unavailable or timed out; existing jobs were not changed"})
            finally:
                conn.close()

        def _models(self):
            deadline = time.monotonic() + 4
            models, upstream_error = [], None
            conn = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=2)
            try:
                conn.request("GET", "/v1/models")
                response = conn.getresponse()
                data = response.read(MAX_BODY + 1)
                if response.status != 200 or len(data) > MAX_BODY:
                    raise ValueError("Invalid upstream model list")
                parsed = json.loads(data)
                models = [m for m in parsed.get("data", []) if isinstance(m, dict) and isinstance(m.get("id"), str) and not m["id"].startswith("faie:")][:256]
            except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError):
                upstream_error = "Existing inference front door is unavailable"
            finally:
                conn.close()
            for route in controller.model_routes():
                # The model list probes readiness; ordinary telemetry polling does not.
                if time.monotonic() >= deadline:
                    models.append({k: v for k, v in route.items() if k not in {"endpoint_port", "model_id"}})
                    continue
                c = http.client.HTTPConnection("127.0.0.1", route["endpoint_port"], timeout=0.5)
                try:
                    if route["endpoint_port"] == self.server.server_address[1]:
                        raise ValueError("Recursive endpoint")
                    c.request("GET", "/health")
                    response = c.getresponse()
                    data = response.read(4097)
                    if response.status == 200 and len(data) <= 4096 and json.loads(data).get("status") == "ok":
                        route["readiness"] = "ready"
                    else:
                        route["readiness"] = "starting"
                except (OSError, http.client.HTTPException, ValueError, AttributeError):
                    route["readiness"] = "starting"
                finally:
                    c.close()
                # The browser gets route identity, never an arbitrary destination input.
                models.append({k: v for k, v in route.items() if k not in {"endpoint_port", "model_id"}})
            self._json(200, dict(object="list", data=models, upstream_error=upstream_error))

        def do_GET(self):
            try:
                self._origin_guard()
                parsed = self._path()
                path = parsed.path
                if path in {"/health", "/api/studio/gpu-control/health"}:
                    self._json(200, dict(service="faie-gpu-control", version=VERSION, status="ok"))
                elif path == "/api/studio/gpu-control":
                    state = controller.state()
                    state.update(csrf_token=token, service="faie-gpu-control", version=VERSION)
                    self._json(200, state)
                elif path == "/api/studio/semantic-memory":
                    if memory is None:
                        raise ControlError("Semantic memory is not configured", 503)
                    self._json(200, memory.status())
                elif path == "/v1/models":
                    self._models()
                elif path.startswith("/api/studio/") or path.startswith("/v1/") or path.startswith("/bench/") or path in {"/studio/measurements", "/props"}:
                    self._proxy(self.path)
                else:
                    self._static(path)
            except ControlError as e:
                self.close_connection = True
                self._json(e.status, dict(error=str(e)))
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                self.close_connection = True
            except Exception:
                self.close_connection = True
                self._json(500, dict(error="FAIE control request failed"))

        def _static(self, path):
            if root is None or not root.is_dir():
                raise ControlError("Studio build not installed; build serve/studio and supply --dist", 503)
            decoded = unquote(path)
            if "\x00" in decoded or "\\" in decoded:
                raise ControlError("Invalid asset path", 400)
            target = (root / decoded.lstrip("/")).resolve()
            if not target.is_relative_to(root):
                raise ControlError("Asset path is outside Studio", 403)
            if target.is_dir():
                target = target / "index.html"
            if not target.is_file():
                # Vite SPA entry only for extensionless routes.
                if Path(decoded).suffix:
                    raise ControlError("Asset not found", 404)
                target = root / "index.html"
            target = target.resolve()
            if not target.is_relative_to(root) or not target.is_file():
                raise ControlError("Studio entry point is missing", 404)
            size = target.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(str(target))[0] or "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            with target.open("rb") as source:
                while data := source.read(64 * 1024):
                    self.wfile.write(data)

        def do_POST(self):
            try:
                self._origin_guard(mutation=True)
                parsed = self._path()
                path = parsed.path
                if self.headers.get_content_type() != "application/json":
                    raise ControlError("Content-Type must be application/json", 415)
                data = self._body(MAX_INFERENCE_BODY if path in {"/v1/chat/completions", "/v1/completions", "/v1/embeddings"} else MAX_BODY)
                try:
                    payload = json.loads(data.decode("utf-8"), object_pairs_hook=_json_object,
                                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Non-finite JSON")))
                except (ValueError, UnicodeDecodeError):
                    raise ControlError("Invalid JSON request", 400)
                if path in {"/api/studio/gpu-control/start", "/api/studio/gpu-control/stop"}:
                    key = "profile_id" if path.endswith("/start") else "worker_id"
                    if not isinstance(payload, dict) or set(payload) != {key}:
                        raise ControlError("Request must contain only " + key, 400)
                    worker = controller.start(payload[key]) if key == "profile_id" else controller.stop(payload[key])
                    self._json(200, dict(worker=worker))
                elif path == "/api/studio/semantic-memory/query":
                    if memory is None:
                        raise ControlError("Semantic memory is not configured", 503)
                    try:
                        self._json(200, memory.query(payload))
                    except ValueError as e:
                        raise ControlError(str(e), 400)
                elif path in {"/v1/chat/completions", "/v1/completions", "/v1/embeddings"}:
                    model = payload.get("model") if isinstance(payload, dict) else None
                    if isinstance(model, str) and model.startswith("faie:"):
                        if path not in {"/v1/chat/completions", "/v1/completions"}:
                            raise ControlError("Owned model routes currently support text completions only", 409)
                        route = controller.resolve_model(model)
                        payload["model"] = route["model_id"]
                        self._proxy(self.path, json.dumps(payload, ensure_ascii=False).encode("utf-8"), port=route["endpoint_port"])
                    else:
                        self._proxy(self.path, data)
                else:
                    raise ControlError("This mutation is not exposed by the GPU controller; legacy restart and global lifecycle controls are disabled", 403)
            except ControlError as e:
                self.close_connection = True
                self._json(e.status, dict(error=str(e)))
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                self.close_connection = True
            except Exception:
                self.close_connection = True
                self._json(500, dict(error="FAIE control operation failed"))

        def do_OPTIONS(self):
            self._json(403, dict(error="Cross-origin access is disabled"))

    server = ControlServer((host, port), Handler)
    server.controller = controller
    server.csrf_token = token
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8340)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--registry", "--profiles", dest="registry", type=Path, required=True)
    parser.add_argument("--upstream", default="http://127.0.0.1:8310")
    parser.add_argument("--memory-cli", type=Path)
    parser.add_argument("--memory-checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".local" / "share"))) / "FAIE" / "GPUControl")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be 1024..65535")
    controller = GPUController(args.registry, args.data_dir)
    if bool(args.memory_cli) != bool(args.memory_checkpoint):
        parser.error("memory-cli and memory-checkpoint must be supplied together")
    memory = None
    if args.memory_cli:
        from faie_studio_memory import StudioMemory
        memory = StudioMemory(args.memory_cli, args.memory_checkpoint)
    server = make_server(controller, port=args.port, dist=args.dist, upstream=args.upstream, memory=memory)
    # Startup is explicit owner configuration; absent means preserve manual lifecycle.
    startup_profiles = json.loads(args.registry.read_text(encoding="utf-8")).get("startup_profiles", [])
    if (not isinstance(startup_profiles, list) or
            any(not isinstance(p, str) or not p for p in startup_profiles) or
            len(set(startup_profiles)) != len(startup_profiles)):
        server.server_close()
        controller.close()
        parser.error("startup_profiles must contain distinct owner profile IDs")
    try:
        for profile_id in startup_profiles:
            controller.start(profile_id)
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        controller.close()


if __name__ == "__main__":
    main()
