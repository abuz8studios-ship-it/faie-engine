"""FAIE Studio desk: local API keys, front-door usage, and chat tools.

Our own code. Endpoints live under /api/studio/desk/* and are served by the
hot-reloaded studio_api handle(), so the running :8310 process can grow this
API without a restart. Mutable runtime state is kept in the faie_desk_runtime
module so a reload does not drop the request probe or pending shell approvals
that have not yet been written to disk.

Loopback only. API key secrets are shown once at creation and stored as SHA-256.
Shell commands never run until the operator approves that exact command.
Web fetch does not forward cookies or Authorization headers.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local"), "FAIE", "studio_desk")
KEYS_PATH = os.path.join(DATA, "keys.json")
USAGE_PATH = os.path.join(DATA, "usage.jsonl")
CONFIG_PATH = os.path.join(DATA, "tools_config.json")
PENDING_PATH = os.path.join(DATA, "shell_pending.json")
USAGE_MAX = 4000
SHELL_TIMEOUT_S = 30
FETCH_LIMIT = 1_000_000
FETCH_TIMEOUT = 15
MAX_READ = 256_000

# Built-in tool schemas used by Studio chat (OpenAI tools format).
BUILTIN_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fs_list",
            "description": "List files and folders inside an allow-listed filesystem root.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs_read",
            "description": "Read a text file inside an allow-listed filesystem root (capped).",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "max_bytes": {"type": "integer"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs_write",
            "description": "Write a text file inside an allow-listed filesystem root. Overwrites if the file exists.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch a public http or https URL and return text. Does not send cookies or credentials.",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Request a local shell command. The command is not run until the operator approves it in Studio.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "cwd": {"type": "string"}}, "required": ["command"]},
        },
    },
]


def _runtime():
    name = "faie_desk_runtime"
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        mod.lock = threading.RLock()
        mod.events = []
        mod.probe_installed = False
        sys.modules[name] = mod
    return mod


def _now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _ensure_data():
    os.makedirs(DATA, exist_ok=True)


def _read_json(path, fallback):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return fallback


def _write_json(path, obj):
    _ensure_data()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def _keys():
    data = _read_json(KEYS_PATH, {"keys": []})
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
        return {"keys": []}
    return data


def _config():
    data = _read_json(CONFIG_PATH, None)
    if not isinstance(data, dict):
        data = {
            "roots": [],
            "mcp": [],
            "require_key": False,
        }
    data.setdefault("roots", [])
    data.setdefault("mcp", [])
    data.setdefault("require_key", False)
    return data


def _public_key(row):
    return {
        "id": row.get("id"),
        "name": row.get("name"),
        "prefix": row.get("prefix"),
        "created": row.get("created"),
        "last_used": row.get("last_used"),
        "revoked": bool(row.get("revoked")),
        "requests": int(row.get("requests") or 0),
    }


def _hash_key(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _key_from_headers(headers) -> dict | None:
    raw = headers.get("Authorization") or headers.get("X-Api-Key") or ""
    secret = ""
    if raw.lower().startswith("bearer "):
        secret = raw[7:].strip()
    elif raw:
        secret = raw.strip()
    if not secret:
        return None
    digest = _hash_key(secret)
    for row in _keys().get("keys", []):
        if row.get("sha256") == digest and not row.get("revoked"):
            return row
    return {"id": None, "name": "unknown-key", "prefix": secret[:7] + "…", "sha256": digest, "unknown": True}


def _append_usage(event: dict):
    rt = _runtime()
    with rt.lock:
        rt.events.append(event)
        if len(rt.events) > USAGE_MAX:
            rt.events = rt.events[-USAGE_MAX:]
        _ensure_data()
        try:
            with open(USAGE_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass
        # Update last_used on known keys without storing the secret.
        kid = event.get("key_id")
        if kid:
            data = _keys()
            changed = False
            for row in data["keys"]:
                if row.get("id") == kid:
                    row["last_used"] = event.get("t")
                    row["requests"] = int(row.get("requests") or 0) + 1
                    changed = True
                    break
            if changed:
                _write_json(KEYS_PATH, data)


def _load_usage_cache():
    rt = _runtime()
    with rt.lock:
        if rt.events:
            return
        try:
            with open(USAGE_PATH, "r", encoding="utf-8") as fh:
                lines = fh.readlines()[-USAGE_MAX:]
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    rt.events.append(json.loads(line))
                except ValueError:
                    continue
        except OSError:
            return


def install_probe():
    """Fail-open wrapper around the live front-door Handler. Never blocks a request."""
    rt = _runtime()
    classes = []
    seen = set()
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        cls = getattr(mod, "Handler", None)
        # The live front door is often running as __main__ (python fn_server.py),
        # so wrapping a second import of fn_server would miss the real Handler.
        if not (isinstance(cls, type) and hasattr(cls, "do_POST") and hasattr(cls, "chat") and hasattr(cls, "do_GET")):
            continue
        if id(cls) in seen:
            continue
        seen.add(id(cls))
        classes.append((name, cls))
    if not classes:
        return {"ok": False, "installed": False, "error": "live Handler class not found in this process"}

    def _record(self, method, t0):
        try:
            path = (self.path or "").split("?", 1)[0]
            if path.startswith("/api/studio/desk"):
                return
            if not (path.startswith("/v1/") or path in ("/chat/completions", "/completions", "/models", "/health", "/v1/health")):
                return
            key = _key_from_headers(self.headers)
            event = {
                "t": _now_iso(),
                "ts": time.time(),
                "method": method,
                "path": path,
                "status": getattr(self, "_desk_status", None),
                "ms": int((time.time() - t0) * 1000),
                "client": (self.client_address[0] if getattr(self, "client_address", None) else ""),
                "ua": (self.headers.get("User-Agent") or "")[:180],
                "key_id": (key or {}).get("id"),
                "key_name": (key or {}).get("name") or ("no-key" if key is None else "unknown-key"),
                "key_prefix": (key or {}).get("prefix"),
            }
            _append_usage(event)
        except Exception:
            return

    wrapped = []
    already = []
    for name, cls in classes:
        if getattr(cls, "_faie_desk_probe", False):
            already.append(name)
            continue
        orig_post = cls.do_POST
        orig_get = cls.do_GET
        orig_send = cls.send_response

        def send_response(self, code, *args, _orig=orig_send, **kwargs):
            try:
                self._desk_status = code
            except Exception:
                pass
            return _orig(self, code, *args, **kwargs)

        def do_POST(self, _orig=orig_post):
            t0 = time.time()
            try:
                return _orig(self)
            finally:
                _record(self, "POST", t0)

        def do_GET(self, _orig=orig_get):
            t0 = time.time()
            try:
                return _orig(self)
            finally:
                _record(self, "GET", t0)

        cls.send_response = send_response
        cls.do_POST = do_POST
        cls.do_GET = do_GET
        cls._faie_desk_probe = True
        wrapped.append(name)
    rt.probe_installed = True
    return {"ok": True, "installed": True, "already": not wrapped, "modules": already + wrapped, "newly_wrapped": wrapped}



def _endpoint_info():
    return {
        "base_url": "http://127.0.0.1:8310/v1",
        "chat_completions": "http://127.0.0.1:8310/v1/chat/completions",
        "models": "http://127.0.0.1:8310/v1/models",
        "auth_header": "Authorization: Bearer <your-key>",
        "require_key": bool(_config().get("require_key")),
        "note": "The front door is OpenAI-compatible and loopback-only. A key identifies the client in the usage panel. Unauthenticated local requests still work, so Hermes and existing apps are not broken. Enforcing keys would need a planned :8310 restart.",
        "cursor_example": {
            "openai.baseUrl": "http://127.0.0.1:8310/v1",
            "openai.apiKey": "<paste a FAIE key>",
        },
    }


def _create_key(name: str):
    name = (name or "").strip() or "untitled"
    if len(name) > 80:
        name = name[:80]
    secret = "sk-faie-" + secrets.token_urlsafe(32)
    row = {
        "id": secrets.token_hex(8),
        "name": name,
        "prefix": secret[:12] + "…",
        "sha256": _hash_key(secret),
        "created": _now_iso(),
        "last_used": None,
        "revoked": False,
        "requests": 0,
    }
    data = _keys()
    data["keys"].append(row)
    _write_json(KEYS_PATH, data)
    out = _public_key(row)
    out["secret"] = secret
    out["warning"] = "This is the only time the full key is shown. Copy it now. It is stored as a hash, never in git."
    return out


def _revoke_key(kid: str):
    data = _keys()
    for row in data["keys"]:
        if row.get("id") == kid:
            row["revoked"] = True
            _write_json(KEYS_PATH, data)
            return {"ok": True, "key": _public_key(row)}
    return {"ok": False, "error": "key not found"}


def _clients_view():
    _load_usage_cache()
    rt = _runtime()
    now = time.time()
    with rt.lock:
        events = list(rt.events)
    groups = {}
    for ev in events:
        label = ev.get("key_name") or "no-key"
        if ev.get("key_id"):
            ident = "key:" + ev["key_id"]
        else:
            ident = "ua:" + (ev.get("ua") or ev.get("client") or "unknown")
        g = groups.setdefault(ident, {
            "id": ident,
            "label": label if ev.get("key_id") else (ev.get("ua") or "anonymous local client"),
            "key_id": ev.get("key_id"),
            "key_prefix": ev.get("key_prefix"),
            "client": ev.get("client"),
            "ua": ev.get("ua"),
            "requests": 0,
            "errors": 0,
            "ms_sum": 0,
            "last": None,
            "paths": {},
        })
        g["requests"] += 1
        status = ev.get("status")
        if isinstance(status, int) and status >= 400:
            g["errors"] += 1
        g["ms_sum"] += int(ev.get("ms") or 0)
        g["last"] = ev
        path = ev.get("path") or "?"
        g["paths"][path] = g["paths"].get(path, 0) + 1
    clients = []
    for g in groups.values():
        last = g["last"] or {}
        clients.append({
            "id": g["id"],
            "label": g["label"],
            "key_id": g["key_id"],
            "key_prefix": g["key_prefix"],
            "client": g["client"],
            "ua": g["ua"],
            "requests": g["requests"],
            "errors": g["errors"],
            "avg_ms": int(g["ms_sum"] / g["requests"]) if g["requests"] else 0,
            "last_t": last.get("t"),
            "last_path": last.get("path"),
            "last_status": last.get("status"),
            "last_ms": last.get("ms"),
            "paths": g["paths"],
            "active": bool(last.get("ts") and now - float(last["ts"]) < 60),
        })
    clients.sort(key=lambda c: (not c["active"], -(c["requests"] or 0)))
    recent = list(reversed(events[-80:]))
    # Drop any accidental secret-looking fields
    for ev in recent:
        ev.pop("authorization", None)
        ev.pop("secret", None)
    probe = install_probe()
    return {
        "probe": probe,
        "since_events": len(events),
        "data_dir": DATA,
        "clients": clients,
        "recent": recent,
        "note": "Live rows come from front-door /v1 requests observed after the usage probe was installed. Earlier traffic is not backfilled. Token counts appear when the server reports them on a later hook; duration and status are recorded now.",
    }


def _safe_root_path(raw: str) -> str:
    path = os.path.abspath(os.path.expandvars(os.path.expanduser(raw or "")))
    return path


def _allowed_path(path: str) -> str:
    full = _safe_root_path(path)
    roots = [_safe_root_path(r) for r in _config().get("roots") or [] if r]
    if not roots:
        raise ValueError("No filesystem roots are allow-listed. Add a folder in the Tools / Endpoints panel first.")
    for root in roots:
        try:
            if os.path.commonpath([full, root]) == root:
                return full
        except ValueError:
            continue
    raise ValueError("Path is outside the allow-listed folders.")


def _fs_list(path: str):
    full = _allowed_path(path)
    if not os.path.exists(full):
        return {"ok": False, "error": "path does not exist", "path": full}
    if os.path.isfile(full):
        st = os.stat(full)
        return {"ok": True, "path": full, "type": "file", "bytes": st.st_size}
    entries = []
    try:
        names = os.listdir(full)
    except OSError as exc:
        return {"ok": False, "error": str(exc), "path": full}
    for name in sorted(names, key=str.lower)[:400]:
        p = os.path.join(full, name)
        typ = "dir" if os.path.isdir(p) else "file"
        try:
            size = os.path.getsize(p) if typ == "file" else None
        except OSError:
            size = None
        entries.append({"name": name, "type": typ, "bytes": size})
    return {"ok": True, "path": full, "type": "dir", "entries": entries, "count": len(entries)}


def _fs_read(path: str, max_bytes: int | None = None):
    full = _allowed_path(path)
    cap = min(int(max_bytes or MAX_READ), MAX_READ)
    if not os.path.isfile(full):
        return {"ok": False, "error": "not a file", "path": full}
    with open(full, "rb") as fh:
        data = fh.read(cap + 1)
    truncated = len(data) > cap
    data = data[:cap]
    try:
        text = data.decode("utf-8")
        enc = "utf-8"
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
        enc = "utf-8-replace"
    return {"ok": True, "path": full, "bytes": len(data), "truncated": truncated, "encoding": enc, "content": text}


def _fs_write(path: str, content: str):
    full = _allowed_path(path)
    parent = os.path.dirname(full)
    if not os.path.isdir(parent):
        raise ValueError("Parent folder does not exist inside an allow-listed root.")
    data = (content or "").encode("utf-8")
    if len(data) > 2_000_000:
        raise ValueError("Write is capped at 2 MB.")
    with open(full, "wb") as fh:
        fh.write(data)
    return {"ok": True, "path": full, "bytes": len(data)}


def _web_fetch(url: str):
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Only http and https URLs are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are refused.")
    req = urllib.request.Request(raw, headers={"User-Agent": "FAIE-Studio/desk (no-credentials)", "Accept": "text/*, application/json, application/xhtml+xml"})
    try:
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
            final = resp.geturl()
            final_p = urlparse(final)
            if final_p.scheme not in ("http", "https"):
                raise ValueError("Redirect to a non-http URL was refused.")
            ctype = resp.headers.get("Content-Type") or ""
            buf = resp.read(FETCH_LIMIT + 1)
    except urllib.error.HTTPError as exc:
        body = exc.read(4000).decode("utf-8", errors="replace") if exc.fp else ""
        return {"ok": False, "error": f"HTTP {exc.code}", "url": raw, "body": body[:2000]}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "url": raw}
    truncated = len(buf) > FETCH_LIMIT
    buf = buf[:FETCH_LIMIT]
    text = buf.decode("utf-8", errors="replace")
    return {"ok": True, "url": raw, "final_url": final, "content_type": ctype, "bytes": len(buf), "truncated": truncated, "content": text}


def _pending():
    data = _read_json(PENDING_PATH, {"items": []})
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return {"items": []}
    return data


def _shell_request(command: str, cwd: str | None = None):
    command = (command or "").strip()
    if not command:
        raise ValueError("Command is empty.")
    if len(command) > 4000:
        raise ValueError("Command is too long.")
    item = {
        "id": secrets.token_hex(8),
        "command": command,
        "cwd": cwd or os.path.expanduser("~"),
        "requested": _now_iso(),
        "status": "pending",
        "stdout": None,
        "stderr": None,
        "exit_code": None,
    }
    data = _pending()
    data["items"] = [x for x in data["items"] if x.get("status") == "pending"][-40:] + [item]
    _write_json(PENDING_PATH, data)
    return {"ok": True, "pending": True, "id": item["id"], "command": command, "cwd": item["cwd"], "note": "Waiting for operator approval in Studio. The command has not been run."}


def _shell_decide(pid: str, approve: bool):
    data = _pending()
    item = next((x for x in data["items"] if x.get("id") == pid), None)
    if not item:
        return {"ok": False, "error": "pending command not found"}
    if item.get("status") != "pending":
        return {"ok": False, "error": f"already {item.get('status')}", "item": item}
    if not approve:
        item["status"] = "denied"
        item["decided"] = _now_iso()
        _write_json(PENDING_PATH, data)
        return {"ok": True, "status": "denied", "item": item}
    cwd = item.get("cwd") or os.path.expanduser("~")
    if not os.path.isdir(cwd):
        item["status"] = "error"
        item["stderr"] = "cwd does not exist"
        item["decided"] = _now_iso()
        _write_json(PENDING_PATH, data)
        return {"ok": False, "error": "cwd does not exist", "item": item}
    # Run the exact approved string through cmd.exe so the operator sees the same text they approved.
    try:
        proc = subprocess.run(
            ["cmd.exe", "/d", "/c", item["command"]],
            cwd=cwd,
            capture_output=True,
            timeout=SHELL_TIMEOUT_S,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        item["status"] = "ran"
        item["exit_code"] = proc.returncode
        item["stdout"] = (proc.stdout or "")[:20000]
        item["stderr"] = (proc.stderr or "")[:8000]
    except subprocess.TimeoutExpired:
        item["status"] = "timeout"
        item["stderr"] = f"Timed out after {SHELL_TIMEOUT_S}s."
        item["exit_code"] = None
    except Exception as exc:
        item["status"] = "error"
        item["stderr"] = str(exc)
    item["decided"] = _now_iso()
    _write_json(PENDING_PATH, data)
    return {"ok": True, "status": item["status"], "item": item}


def _set_config(body: dict):
    cfg = _config()
    if "roots" in body:
        roots = []
        for item in body.get("roots") or []:
            if not isinstance(item, str):
                continue
            path = _safe_root_path(item)
            if os.path.isdir(path) and path not in roots:
                roots.append(path)
        cfg["roots"] = roots
    if "mcp" in body:
        servers = []
        for item in body.get("mcp") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            command = str(item.get("command") or "").strip()
            if not name or not command:
                continue
            args = item.get("args") if isinstance(item.get("args"), list) else []
            servers.append({
                "id": str(item.get("id") or secrets.token_hex(6)),
                "name": name[:60],
                "command": command,
                "args": [str(a) for a in args][:30],
                "enabled": bool(item.get("enabled", True)),
            })
        cfg["mcp"] = servers
    if "require_key" in body:
        # Stored for the UI only; the live front door does not enforce this until a planned restart.
        cfg["require_key"] = bool(body.get("require_key"))
    _write_json(CONFIG_PATH, cfg)
    return {"ok": True, "config": _public_config(cfg)}


def _public_config(cfg=None):
    cfg = cfg or _config()
    return {
        "roots": cfg.get("roots") or [],
        "mcp": cfg.get("mcp") or [],
        "require_key": bool(cfg.get("require_key")),
        "builtin_tools": [t["function"]["name"] for t in BUILTIN_TOOLS],
        "data_dir": DATA,
        "shell_timeout_s": SHELL_TIMEOUT_S,
    }


def _mcp_list_tools(server_id: str):
    cfg = _config()
    server = next((s for s in cfg.get("mcp") or [] if s.get("id") == server_id), None)
    if not server:
        return {"ok": False, "error": "MCP server not found"}
    if not server.get("enabled", True):
        return {"ok": False, "error": "MCP server is disabled"}
    # Minimal stdio initialize + tools/list. Fail closed on timeout; do not keep a standing process.
    cmd = [server["command"], *[str(a) for a in server.get("args") or []]]
    payload_init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "faie-studio", "version": "1.0"}}}
    payload_list = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"ok": False, "error": f"could not start MCP server: {exc}", "command": cmd[0]}
    try:
        raw, err = proc.communicate(_encode_mcp([payload_init, {"jsonrpc": "2.0", "method": "notifications/initialized"}, payload_list]), timeout=12)
    except subprocess.TimeoutExpired:
        proc.kill()
        return {"ok": False, "error": "MCP server timed out"}
    tools = []
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            if line.startswith("{"):
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
            else:
                continue
        result = msg.get("result") if isinstance(msg, dict) else None
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            tools = result["tools"]
    return {"ok": True, "server": server.get("name"), "tools": tools, "stderr": (err or "")[:2000]}


def _encode_mcp(messages):
    # MCP stdio uses Content-Length framed messages; also try newline JSON as a fallback by writing frames.
    out = []
    for msg in messages:
        body = json.dumps(msg, ensure_ascii=False)
        out.append(f"Content-Length: {len(body.encode('utf-8'))}\r\n\r\n{body}")
    return "".join(out)


def execute_builtin(name: str, args: dict):
    args = args or {}
    if name == "fs_list":
        return _fs_list(str(args.get("path") or ""))
    if name == "fs_read":
        return _fs_read(str(args.get("path") or ""), args.get("max_bytes"))
    if name == "fs_write":
        return _fs_write(str(args.get("path") or ""), str(args.get("content") or ""))
    if name == "web_fetch":
        return _web_fetch(str(args.get("url") or ""))
    if name == "shell":
        return _shell_request(str(args.get("command") or ""), args.get("cwd"))
    return {"ok": False, "error": f"unknown tool {name}"}


def _body(handler):
    try:
        n = int(handler.headers.get("Content-Length") or 0)
        return json.loads(handler.rfile.read(n) or b"{}") if n else {}
    except ValueError:
        return {}


def handle(handler, method, path, reg):
    install_probe()
    parts = path.rstrip("/").split("/")
    # /api/studio/desk/...
    rest = parts[4:] if len(parts) >= 4 else []
    route = "/".join(rest)

    if method == "GET" and route in ("", "info"):
        return handler._json(200, {
            "ok": True,
            "endpoint": _endpoint_info(),
            "config": _public_config(),
            "tools": BUILTIN_TOOLS,
            "probe": {"installed": bool(getattr(_runtime(), "probe_installed", False))},
        })
    if method == "GET" and route == "keys":
        keys = [_public_key(k) for k in _keys().get("keys", [])]
        return handler._json(200, {"ok": True, "keys": keys, "endpoint": _endpoint_info()})
    if method == "POST" and route == "keys":
        body = _body(handler)
        return handler._json(200, {"ok": True, "key": _create_key(str(body.get("name") or "")) , "endpoint": _endpoint_info()})
    if method == "POST" and route.startswith("keys/") and route.endswith("/revoke"):
        kid = route.split("/")[1]
        result = _revoke_key(kid)
        return handler._json(200 if result.get("ok") else 404, result)
    if method == "GET" and route in ("clients", "usage"):
        return handler._json(200, {"ok": True, **_clients_view()})
    if method == "GET" and route == "tools/config":
        return handler._json(200, {"ok": True, "config": _public_config(), "tools": BUILTIN_TOOLS})
    if method == "POST" and route == "tools/config":
        return handler._json(200, _set_config(_body(handler)))
    if method == "POST" and route == "tools/exec":
        body = _body(handler)
        name = str(body.get("name") or "")
        args = body.get("arguments") if isinstance(body.get("arguments"), dict) else {}
        try:
            result = execute_builtin(name, args)
            return handler._json(200, result)
        except ValueError as exc:
            return handler._json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            return handler._json(500, {"ok": False, "error": str(exc)})
    if method == "GET" and route == "tools/shell/pending":
        items = [x for x in _pending().get("items", [])]
        return handler._json(200, {"ok": True, "items": list(reversed(items[-40:]))})
    if method == "POST" and route == "tools/shell/decide":
        body = _body(handler)
        result = _shell_decide(str(body.get("id") or ""), bool(body.get("approve")))
        return handler._json(200 if result.get("ok") else 400, result)
    if method == "POST" and route.startswith("mcp/") and route.endswith("/tools"):
        sid = route.split("/")[1]
        return handler._json(200, _mcp_list_tools(sid))

    return handler._error(404, f"unknown desk endpoint {method} {path}")
