"""Endpoints of the FAIE2 Studio app under /api/studio/ (owned by the Studio app; fn_server.py re-imports this module
on every request). handle(handler, method, path, reg) must answer: handler._json(code, obj) or handler._error(...).
Every value returned must come from the machine or the engine at request time, never a constant.

Because the module is re-executed on every request, anything that must outlive one request (caches, the request log,
background hashing) lives on the registry object (reg._studio), never in module globals.

GET  /api/studio/ping          backends that are up
GET  /api/studio/process       server process, engine state, live and recent requests
GET  /api/studio/gpus          nvidia-smi per GPU, graphics/compute apps per GPU
GET  /api/studio/gates         latest correctness-gate results on disk (flashnext/gates_*)
GET  /api/studio/startup       how the server was started: command line, launch scripts, logs
GET  /api/studio/clean         prefix-cache snapshots, context use, what disk caches hold
POST /api/studio/clean/prefix-cache   drop the prefix-cache snapshots (the next request re-reads its prompt)
GET  /api/studio/boost         decode modes, Windows findings from the latest FN report, live Windows checks
GET  /api/studio/isnad         isnad/manifest.json claims with verify status; loopback-only status
POST /api/studio/isnad/verify  hash every claimed file again (large files in the background)
GET  /api/studio/storage       model and engine files, VRAM, RAM, disks
GET  /api/studio/apps          connection values, backends, MCP bridge (serve/fn_mcp.py)
GET  /api/studio/restore       engine build snapshots in F:/archive/FAIE2_snapshots (read-only)
GET  /api/studio/agents        Hermes, OPC-1, OpenCode: which loopback endpoints their configs name (read-only;
                               only loopback URLs leave this module, never keys or other config values)
GET  /api/studio/models        appliance console: model-registry completeness (fast subtree scan, no full-disk walk)
POST /api/studio/restart       appliance console: orderly suicide; the watchdog revives the engine (~30 s).
                               Refused unless the watchdog task exists and the expect_up flag is set.

Request log: the first /api/studio call after the engine loads wraps the FAIE2-FN Engine instance's generate() with a
pass-through recorder (prompt size, tokens, timings; the arguments and the result are passed on unchanged). Nothing is
written to disk. POST /api/studio/recorder {"on": false} restores the original method.
"""

import collections
import datetime
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FLASH = os.path.join(ROOT, "flashnext")
SNAPSHOTS = os.environ.get("FAIE2_SNAPSHOTS") or r"F:\archive\FAIE2_snapshots"
ISNAD = os.path.join(ROOT, "isnad", "manifest.json")
MCP = os.path.join(HERE, "fn_mcp.py")
INLINE_HASH_MAX = 256 << 20          # files up to this size are hashed inside the request; larger ones in a thread
SMI_FIELDS = ("index,name,uuid,driver_version,driver_model.current,pstate,pcie.link.gen.current,pcie.link.gen.max,"
              "pcie.link.width.current,pcie.link.width.max,display_active,memory.used,memory.total,memory.reserved,"
              "utilization.gpu,utilization.memory,temperature.gpu,fan.speed,power.draw,power.limit,clocks.sm,clocks.mem,"
              "clocks.max.sm,clocks_event_reasons.active,vbios_version")
LOOPBACK_URL = re.compile(r"https?://(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{2,5})?(?:/[A-Za-z0-9._~/%-]*)?")


def agent_configs():
    """Where each agent keeps its model connection (environment first, then the known install location)."""
    home = os.path.expanduser("~")
    hermes = os.environ.get("HERMES_HOME") or r"E:\ABU\HERMES\home"
    return [
        ("Hermes", os.path.join(hermes, "config.yaml")),
        ("OPC-1", os.environ.get("OPENCLAW_CONFIG_PATH") or os.path.join(home, ".openclaw-OPC-1", "home", "openclaw.json")),
        ("OpenCode", os.path.join(home, ".config", "opencode", "opencode.jsonc")),
    ]


# ------------------------------------------------------------------------------------------------- shared state

def state(reg):
    st = reg.__dict__.get("_studio")
    if st is None:
        st = reg.__dict__.setdefault("_studio", {"cache": {}, "requests": collections.deque(maxlen=200), "live": {},
                                                 "hashes": {}, "hashing": {}, "lock": threading.Lock(), "seq": 0})
    return st


def cached(st, key, ttl, fn):
    hit = st["cache"].get(key)
    now = time.time()
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    st["cache"][key] = (now, val)
    return val


def fn_backend(reg):
    return next((b for b in reg.backends if getattr(b, "kind", "") == "faie2fn"), None)


def iso(t):
    return datetime.datetime.fromtimestamp(t).isoformat(timespec="seconds") if t else None


def finfo(path):
    try:
        s = os.stat(path)
        return {"path": path, "exists": True, "bytes": s.st_size, "mtime": s.st_mtime, "mtime_iso": iso(s.st_mtime)}
    except OSError:
        return {"path": path, "exists": False}


def dir_size(path, cap_files=200000):
    total = n = 0
    newest = 0.0
    for dp, _dn, fns in os.walk(path):
        for f in fns:
            try:
                s = os.stat(os.path.join(dp, f))
            except OSError:
                continue
            total += s.st_size
            n += 1
            newest = max(newest, s.st_mtime)
            if n >= cap_files:
                return total, n, newest
    return total, n, newest


def sha256_file(path, chunk=8 << 20, progress=None):
    h = hashlib.sha256()
    done = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress is not None:
                progress["done"] = done
    return h.hexdigest()


def file_hash(st, path, inline=True):
    """SHA-256 of a file, cached by (path, size, mtime). Returns (hex or None, status)."""
    try:
        s = os.stat(path)
    except OSError:
        return None, "missing"
    key = (os.path.normcase(path), s.st_size, s.st_mtime)
    if key in st["hashes"]:
        return st["hashes"][key], "hashed"
    job = st["hashing"].get(key)
    if job is not None:
        return None, "hashing"
    if inline and s.st_size <= INLINE_HASH_MAX:
        h = sha256_file(path)
        st["hashes"][key] = h
        return h, "hashed"
    return None, "not hashed yet"


def hash_in_background(st, path):
    try:
        s = os.stat(path)
    except OSError:
        return
    key = (os.path.normcase(path), s.st_size, s.st_mtime)
    with st["lock"]:
        if key in st["hashes"] or key in st["hashing"]:
            return
        job = st["hashing"][key] = {"path": path, "bytes": s.st_size, "done": 0, "started": time.time()}

    def run():
        try:
            st["hashes"][key] = sha256_file(path, progress=job)
        except OSError as e:
            job["error"] = str(e)
            time.sleep(5)
        finally:
            st["hashing"].pop(key, None)
    threading.Thread(target=run, name="studio-hash", daemon=True).start()


# ------------------------------------------------------------------------------------------------- machine probes

def smi(st):
    def run():
        out = {"gpus": [], "apps": [], "error": None, "time": time.time()}
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            keys = SMI_FIELDS.split(",")
            for line in r.stdout.strip().splitlines():
                vals = [v.strip() for v in line.split(",")]
                if len(vals) == len(keys):
                    out["gpus"].append(dict(zip(keys, vals)))
            if r.returncode and not out["gpus"]:
                out["error"] = (r.stderr or r.stdout).strip()[:300]
            r = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
            by_uuid = {g["uuid"]: g["index"] for g in out["gpus"]}
            for line in r.stdout.strip().splitlines():
                p = [v.strip() for v in line.split(",", 3)]
                if len(p) == 4:
                    name = p[2]
                    out["apps"].append({"gpu": by_uuid.get(p[0]), "pid": int(p[1]) if p[1].isdigit() else None,
                                        "name": os.path.basename(name) if not name.startswith("[") else name,
                                        "path": name, "used_mib": p[3] if p[3][:1].isdigit() else None})
        except (OSError, subprocess.SubprocessError) as e:
            out["error"] = f"{type(e).__name__}: {e}"
        return out
    return cached(st, "smi", 1.0, run)


def psutil_mod():
    try:
        import psutil
        return psutil
    except ImportError:
        return None


def server_proc(st):
    ps = psutil_mod()
    if ps is None:
        return None
    p = st.get("proc")
    if p is None or p.pid != os.getpid():
        p = st["proc"] = ps.Process(os.getpid())
        p.cpu_percent(None)
    return p


def listening(st):
    """The server's own listening sockets (pid = this process)."""
    ps = psutil_mod()
    if ps is None:
        return []
    def run():
        out = []
        try:
            for c in ps.net_connections(kind="inet"):
                if c.pid == os.getpid() and c.status == "LISTEN":
                    out.append({"ip": c.laddr.ip, "port": c.laddr.port})
        except (ps.AccessDenied, OSError):
            p = server_proc(st)
            for c in p.net_connections(kind="inet") if p else []:
                if c.status == "LISTEN":
                    out.append({"ip": c.laddr.ip, "port": c.laddr.port})
        return out
    return cached(st, "listen", 5.0, run)


def run_text(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def device_guard(st):
    def run():
        txt = run_text(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                        "Get-CimInstance -Namespace root\\Microsoft\\Windows\\DeviceGuard -ClassName Win32_DeviceGuard | "
                        "Select-Object SecurityServicesRunning,SecurityServicesConfigured,VirtualizationBasedSecurityStatus | "
                        "ConvertTo-Json -Compress"], timeout=20)
        try:
            d = json.loads(txt)
        except ValueError:
            return {"read": False}
        running = d.get("SecurityServicesRunning") or []
        running = running if isinstance(running, list) else [running]
        return {"read": True, "hvci_running": 2 in running, "credential_guard_running": 1 in running,
                "vbs_status": {0: "off", 1: "enabled, not running", 2: "running"}.get(d.get("VirtualizationBasedSecurityStatus"),
                                                                                str(d.get("VirtualizationBasedSecurityStatus"))),
                "services_running": running}
    return cached(st, "devguard", 120.0, run)


def power_plan(st):
    def run():
        m = re.search(r"GUID:\s*([0-9a-f-]+)\s*\((.*)\)", run_text(["powercfg", "/getactivescheme"]))
        return {"guid": m.group(1), "name": m.group(2)} if m else None
    return cached(st, "power", 60.0, run)


# ------------------------------------------------------------------------------------------------- request recorder

def install_recorder(reg, st):
    b = fn_backend(reg)
    eng = getattr(b, "eng", None) if b else None
    if eng is None or st.get("recorder_off") or getattr(eng, "_studio_orig", None) is not None:
        return
    orig = getattr(eng, "generate", None)
    if orig is None:
        return

    def generate(*args, **kw):
        rec = None
        try:
            st["seq"] += 1
            prompt = args[0] if args else kw.get("prompt")
            rec = {"id": st["seq"], "backend": b.name, "start": time.time(), "first": None, "last": None, "tokens": 0,
                   "prompt_n": len(prompt) if prompt is not None else None, "max_new": args[1] if len(args) > 1 else kw.get("max_new"),
                   "mode_asked": (args[5] if len(args) > 5 else kw.get("mode")) or "default", "state": "running"}
            st["live"][rec["id"]] = rec
            cb_pos = 3 if len(args) > 3 and callable(args[3]) else None
            inner = args[cb_pos] if cb_pos is not None else kw.get("on_tokens")
            if callable(inner):
                def counted(ids, _inner=inner, _rec=rec):
                    try:
                        now = time.time()
                        _rec["first"] = _rec["first"] or now
                        _rec["last"] = now
                        _rec["tokens"] += len(ids)
                    except Exception:  # bookkeeping never touches the request
                        pass
                    return _inner(ids)
                if cb_pos is not None:
                    args = args[:cb_pos] + (counted,) + args[cb_pos + 1:]
                else:
                    kw["on_tokens"] = counted
        except Exception:
            rec = None
        try:
            out = orig(*args, **kw)
        except BaseException as e:
            if rec is not None:
                rec.update(state="error", end=time.time(), error=f"{type(e).__name__}: {e}"[:300])
                st["live"].pop(rec["id"], None)
                st["requests"].appendleft(rec)
            raise
        if rec is not None:
            try:
                toks, finish, stats = out
                rec.update(state="done", end=time.time(), finish=finish, tokens=len(toks), timings=stats)
            except Exception:
                rec.update(state="done", end=time.time())
            st["live"].pop(rec["id"], None)
            st["requests"].appendleft(rec)
        return out

    eng._studio_orig = orig
    eng.generate = generate


def remove_recorder(reg, st):
    b = fn_backend(reg)
    eng = getattr(b, "eng", None) if b else None
    if eng is not None and getattr(eng, "_studio_orig", None) is not None:
        try:
            del eng.generate             # the instance attribute; the class method is back
        except AttributeError:
            pass
        eng._studio_orig = None


def rec_view(r, now):
    out = {k: r.get(k) for k in ("id", "backend", "prompt_n", "max_new", "mode_asked", "state", "tokens", "finish",
                                 "error", "timings")}
    out["start_iso"] = iso(r["start"])
    out["start"] = r["start"]
    end = r.get("end") or now
    out["elapsed_s"] = round(end - r["start"], 3)
    if r.get("first") and r.get("last") and r["tokens"] > 1 and r["last"] > r["first"]:
        out["live_tok_s"] = round((r["tokens"] - 1) / (r["last"] - r["first"]), 1)
    out["ttft_ms"] = round((r["first"] - r["start"]) * 1e3, 1) if r.get("first") else None
    return out


# ------------------------------------------------------------------------------------------------- endpoints

def ep_process(h, reg, st):
    now = time.time()
    p = server_proc(st)
    proc = {"pid": os.getpid(), "python": sys.version.split()[0], "executable": sys.executable}
    if p is not None:
        with p.oneshot():
            mi = p.memory_info()
            proc.update(started=p.create_time(), started_iso=iso(p.create_time()), uptime_s=round(now - p.create_time()),
                        cpu_percent=p.cpu_percent(None), threads=p.num_threads(), rss=mi.rss,
                        private=getattr(mi, "private", None), handles=getattr(p, "num_handles", lambda: None)(),
                        cmdline=p.cmdline(), cwd=p.cwd())
            try:
                par = p.parent()
                proc["parent"] = {"pid": par.pid, "name": par.name()} if par else None
            except Exception:
                proc["parent"] = None
    proc["cpu_count"] = os.cpu_count()
    engine = []
    for b in reg.backends:
        e = {"name": b.name, "kind": getattr(b, "kind", None), "available": b.available, "reason": b.reason or None,
             "models": b.model_ids() if b.available else []}
        eng = getattr(b, "eng", None)
        if eng is not None:
            lk = getattr(eng, "lock", None)
            e.update(busy=bool(lk.locked()) if lk is not None else None, n_past=len(getattr(eng, "hist", []) or []),
                     ctx=getattr(eng, "ctx", None), snapshots_used=len(getattr(eng, "snaps", {}) or {}),
                     snapshots=getattr(eng, "nsnap", None), speculation=getattr(eng, "spec", None) is not None,
                     last_split=getattr(eng, "split", None), recorder=getattr(eng, "_studio_orig", None) is not None)
        engine.append(e)
    live = [rec_view(r, now) for r in list(st["live"].values())]
    recent = [rec_view(r, now) for r in list(st["requests"])[:60]]
    return {"time": now, "process": proc, "engine": engine, "live": live, "recent": recent,
            "recorder_since": st.get("recorder_since")}


def ep_gpus(h, reg, st):
    s = smi(st)
    return {"time": s["time"], "gpus": s["gpus"], "apps": s["apps"], "error": s["error"], "server_pid": os.getpid()}


VERDICT = re.compile(r"(GATE PASS|GATE FAIL|BIT-IDENTICAL|NOT IDENTICAL|DIFFERS|^\s*(PASS|FAIL)\b|\bFAIL(ED)?\b)", re.M)


def ep_gates(h, reg, st):
    dirs = sorted((d for d in glob.glob(os.path.join(FLASH, "gates_*")) if os.path.isdir(d)), key=os.path.getmtime)
    if not dirs:
        return {"dir": None, "gates": []}
    d = dirs[-1]
    latest = {}
    for f in glob.glob(os.path.join(d, "*.txt")) + glob.glob(os.path.join(d, "*.log")):
        name = os.path.splitext(os.path.basename(f))[0]
        key = re.sub(r"^final_", "", name)
        m = os.path.getmtime(f)
        if key in latest and latest[key]["mtime"] >= m:
            continue
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                text = fh.read(400000)
        except OSError:
            continue
        lines = [ln for ln in text.splitlines() if ln.strip()]
        found = [m_.group(0).strip() for m_ in VERDICT.finditer(text)]
        fails = [x for x in found if "FAIL" in x or x in ("DIFFERS", "NOT IDENTICAL")]
        passes = [x for x in found if x not in fails]
        verdict = "fail" if fails else "pass" if passes else "report"
        # no verdict line (decode benches end with the decoded text): the last measurement line says more
        summary = next((ln.strip() for ln in reversed(lines) if VERDICT.search(ln)),
                       next((ln.strip() for ln in reversed(lines) if "tok/s" in ln), lines[-1].strip() if lines else ""))
        latest[key] = {"gate": key, "file": f, "mtime": m, "mtime_iso": iso(m), "verdict": verdict, "summary": summary[:240],
                       "lines": len(lines), "passes": len(passes), "fails": len(fails), "head": "\n".join(lines[:14])[:2400]}
    chain = None
    logs = sorted(glob.glob(os.path.join(d, "*chain.log")), key=os.path.getmtime)
    if logs:
        with open(logs[-1], encoding="utf-8", errors="replace") as fh:
            steps, cur = [], None
            for ln in fh:
                m1 = re.match(r"=== (\S+) (\d\d:\d\d:\d\d)", ln)
                m2 = re.match(r"exit=(-?\d+) (\d\d:\d\d:\d\d)", ln)
                if m1:
                    cur = {"step": m1.group(1), "start": m1.group(2)}
                    steps.append(cur)
                elif m2 and cur is not None:
                    cur.update(exit=int(m2.group(1)), end=m2.group(2))
        chain = {"file": logs[-1], "mtime_iso": iso(os.path.getmtime(logs[-1])), "steps": steps}
    gates = sorted(latest.values(), key=lambda g: -g["mtime"])
    return {"dir": d, "dirs": [os.path.basename(x) for x in dirs], "gates": gates, "chain": chain}


def read_text(path, limit=200000):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return None


def tail(path, n=40):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 64 * 1024))
            return fh.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


def ep_startup(h, reg, st):
    p = server_proc(st)
    cmd = p.cmdline() if p else None
    scripts = []
    for name in ("fn_server_detached.cmd", "serve_fn.ps1"):
        f = os.path.join(HERE, name)
        txt = read_text(f, 20000)
        if txt is None:
            continue
        comments = [re.sub(r"^\s*(rem|#)\s?", "", ln, flags=re.I) for ln in txt.splitlines()
                    if re.match(r"^\s*(rem\b|#)", ln, re.I)]
        commands = [ln for ln in txt.splitlines() if ln.strip() and not re.match(r"^\s*(rem\b|#|@echo)", ln, re.I)]
        scripts.append(dict(finfo(f), name=name, comments=comments[:12], commands=commands[:6] if name.endswith(".cmd") else []))
    logs = []
    for f in sorted(glob.glob(os.path.join(HERE, "logs", "fn_server.*"))):
        logs.append(dict(finfo(f), name=os.path.basename(f), tail=tail(f, 30)))
    env = {k: os.environ.get(k) for k in ("FN_ONE_CARD", "FN_MODEL", "FN_DLL", "CUDA_PATH", "FN_PYTHON") if os.environ.get(k)}
    backends = []
    for b in reg.backends:
        cfg = {k: v for k, v in (getattr(b, "cfg", {}) or {}).items() if "key" not in k.lower()}
        backends.append({"name": b.name, "kind": getattr(b, "kind", None), "available": b.available,
                         "reason": b.reason or None, "config": cfg, "load_s": getattr(b, "load_s", None)})
    started = p.create_time() if p else None
    return {"pid": os.getpid(), "cmdline": cmd, "started_iso": iso(started), "uptime_s": round(time.time() - started) if started else None,
            "parent": (lambda q: {"pid": q.pid, "name": q.name()} if q else None)(p.parent()) if p else None,
            "default_backend": reg.default, "backends": backends, "scripts": scripts, "logs": logs, "env": env,
            "listening": listening(st)}


def ep_clean(h, reg, st):
    b = fn_backend(reg)
    eng = getattr(b, "eng", None) if b else None
    snaps = []
    if eng is not None:
        now = time.time()
        for slot, val in sorted((getattr(eng, "snaps", {}) or {}).items()):
            try:
                toks, used = val
                snaps.append({"slot": slot, "tokens": len(toks), "last_used_iso": iso(used), "idle_s": round(now - used)})
            except (TypeError, ValueError):
                snaps.append({"slot": slot})
    probe = {}
    try:
        with open(os.path.join(FLASH, "hop_20261028", "probe_ntall.json"), encoding="utf-8") as fh:
            pj = json.load(fh)
        probe = {"snapshot_save_ms": pj.get("snapshot_save_ms"), "snapshot_load_ms": pj.get("snapshot_load_ms"),
                 "file": os.path.join(FLASH, "hop_20261028", "probe_ntall.json")}
    except (OSError, ValueError):
        pass

    def disk():
        groups = []
        def add(label, pattern, note):
            files = [f for f in glob.glob(pattern, recursive=True) if os.path.isfile(f)]
            groups.append({"label": label, "pattern": pattern, "files": len(files), "bytes": sum(os.path.getsize(f) for f in files),
                           "newest_iso": iso(max((os.path.getmtime(f) for f in files), default=0)), "note": note})
        add("Bit-compare and gate records (.npz)", os.path.join(FLASH, "gates_*", "*.npz"), "gate evidence; archive, never delete")
        add("Experimental engine DLLs", os.path.join(FLASH, "hop_*", "*.dll"), "A/B builds kept next to their benchmark JSON")
        add("Profiler captures (.nsys-rep, .sqlite)", os.path.join(FLASH, "prof_*"), "Nsight Systems traces")
        add("Python bytecode caches", os.path.join(ROOT, "**", "__pycache__", "*.pyc"), "rebuilt automatically")
        add("Server logs", os.path.join(HERE, "logs", "*"), "current run's stdout and stderr")
        return groups
    return {"engine": {"available": eng is not None, "busy": bool(getattr(getattr(eng, "lock", None), "locked", lambda: False)()),
                       "n_past": len(getattr(eng, "hist", []) or []) if eng else None, "ctx": getattr(eng, "ctx", None),
                       "snapshot_slots": getattr(eng, "nsnap", None), "snapshots": snaps,
                       "speculation_slot": getattr(eng, "spec", None) is not None},
            "probe": probe, "disk": cached(st, "clean_disk", 30.0, disk), "archive": os.path.dirname(SNAPSHOTS)}


def act_clear_prefix(h, reg, st):
    b = fn_backend(reg)
    eng = getattr(b, "eng", None) if b else None
    if eng is None:
        return 503, {"ok": False, "message": "the FAIE2-FN engine is not loaded"}
    lk = getattr(eng, "lock", None)
    if lk is None or not lk.acquire(timeout=0.5):
        return 409, {"ok": False, "message": "the engine is decoding a request; try again when it is idle"}
    try:
        n = len(eng.snaps)
        eng.snaps.clear()        # slots stay allocated; the next request re-reads its prompt and refills them
        eng.dirty = True         # the next request resets the live state too
    finally:
        lk.release()
    return 200, {"ok": True, "dropped": n, "time": time.time()}


def windows_findings():
    reports = sorted(glob.glob(os.path.join(ROOT, "FN_REPORT_*.md")), key=os.path.getmtime)
    for f in reversed(reports):
        txt = read_text(f) or ""
        m = re.search(r"\*\*What Windows does cost, measured\.\*\*[ \t]*\n\s*((?:\|[^\n]*(?:\n|\Z))+)", txt)
        if not m:
            continue
        rows = []
        for ln in m.group(1).splitlines():
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) >= 3 and not re.match(r"^-+$", cells[0]) and cells[0] != "Finding":
                rows.append({"finding": cells[0], "measured": cells[1], "fix": cells[2]})
        return dict(finfo(f), name=os.path.basename(f), rows=rows)
    return None


def ep_boost(h, reg, st):
    s = smi(st)
    props = [b.props() for b in reg.backends]
    tails = []
    dj = os.path.join(FLASH, "hop_20261028", "decode_ship.json")
    try:
        with open(dj, encoding="utf-8") as fh:
            d = json.load(fh)
        for r in d.get("runs", []):
            sp = r.get("split_us") or {}
            tails.append({"run": r.get("run"), "mode": r.get("mode"), "tok_s": r.get("tok_s"),
                          "gpu0_us": sp.get("gpu0_us"), "gpu0_p90_us": sp.get("gpu0_p90_us"),
                          "gpu0_tail_us_per_token": sp.get("gpu0_tail_us_per_token"),
                          "gpu1_us": sp.get("gpu1_us"), "gpu1_p90_us": sp.get("gpu1_p90_us"),
                          "gpu1_tail_us_per_token": sp.get("gpu1_tail_us_per_token")})
    except (OSError, ValueError):
        pass
    gpu0 = next((g for g in s["gpus"] if g.get("index") == "0"), None)
    apps0 = [a for a in s["apps"] if a.get("gpu") == "0" and a.get("pid") != os.getpid()]
    ps = psutil_mod()
    return {"props": props, "modes": ["spec", "plain", "host"], "findings": cached(st, "findings", 30.0, windows_findings),
            "tails": {"file": dj, "mtime_iso": iso(os.path.getmtime(dj)) if os.path.exists(dj) else None, "runs": tails},
            "live": {"displays": [{"gpu": g.get("index"), "display_active": g.get("display_active")} for g in s["gpus"]],
                     "gpu0_other_apps": apps0, "device_guard": device_guard(st), "power_plan": power_plan(st),
                     "processes": len(ps.pids()) if ps else None}}


def norm_claims(man):
    items = man if isinstance(man, list) else next((man[k] for k in ("claims", "entries", "items", "files")
                                                    if isinstance(man, dict) and isinstance(man.get(k), list)), [])
    out = []
    for i, c in enumerate(items):
        if not isinstance(c, dict):
            continue
        text = next((c[k] for k in ("claim", "text", "statement", "title", "name", "id") if c.get(k)), f"claim {i + 1}")
        srcs = c.get("sources") or c.get("evidence") or c.get("files")
        if not isinstance(srcs, list):
            srcs = [c]
        norm = []
        for s in srcs:
            if isinstance(s, str):
                s = {"file": s}
            if not isinstance(s, dict):
                continue
            f = next((s[k] for k in ("source", "file", "path", "source_file") if isinstance(s.get(k), str)), None)
            if f is None:
                continue
            norm.append({"file": f, "sha256": s.get("sha256") or s.get("sha") or s.get("hash"),
                         "mtime": s.get("mtime") if s.get("mtime") is not None else s.get("mtime_iso") or s.get("modified"),
                         "bytes": s.get("bytes") or s.get("size")})
        out.append({"claim": text, "id": c.get("id"), "value": c.get("value"), "sources": norm,
                    "extra": {k: v for k, v in c.items() if k in ("measured", "date", "kind", "runs", "unit")}})
    return out


def mtime_matches(claimed, actual):
    if claimed is None:
        return None
    try:
        return abs(float(claimed) - actual) < 2.0
    except (TypeError, ValueError):
        pass
    try:
        t = datetime.datetime.fromisoformat(str(claimed).replace("Z", "+00:00"))
        ts = t.timestamp() if t.tzinfo else time.mktime(t.timetuple()) + t.microsecond / 1e6
        return abs(ts - actual) < 2.0
    except ValueError:
        return None


def ep_isnad(h, reg, st, verify=False):
    man = finfo(ISNAD)
    claims, error = [], None
    if man["exists"]:
        try:
            with open(ISNAD, encoding="utf-8") as fh:
                raw = json.load(fh)
            claims = norm_claims(raw)
            man["generated"] = raw.get("generated") or raw.get("created") or raw.get("time") if isinstance(raw, dict) else None
        except (OSError, ValueError) as e:
            error = f"{type(e).__name__}: {e}"
    base = os.path.dirname(ISNAD)
    counts = collections.Counter()
    for c in claims:
        for s in c["sources"]:
            f = s["file"]
            path = f if os.path.isabs(f) else next((p for p in (os.path.join(ROOT, f), os.path.join(base, f)) if os.path.exists(p)),
                                                   os.path.join(ROOT, f))
            fi = finfo(path)
            s["resolved"] = path
            s["exists"] = fi["exists"]
            if not fi["exists"]:
                s["status"] = "missing"
            else:
                s["actual_mtime_iso"] = fi["mtime_iso"]
                s["actual_bytes"] = fi["bytes"]
                s["mtime_ok"] = mtime_matches(s["mtime"], fi["mtime"])
                if verify and fi["bytes"] > INLINE_HASH_MAX:
                    hash_in_background(st, path)
                hx, how = file_hash(st, path, inline=verify or fi["bytes"] <= 16 << 20)
                s["actual_sha256"] = hx
                if hx is None:
                    s["status"] = how if how in ("hashing",) else "pending"
                    job = next((j for k, j in st["hashing"].items() if k[0] == os.path.normcase(path)), None)
                    if job:
                        s["progress"] = round(job["done"] / max(job["bytes"], 1), 3)
                elif not s["sha256"]:
                    s["status"] = "no hash claimed"
                elif hx.lower() == str(s["sha256"]).lower():
                    s["status"] = "verified" if s["mtime_ok"] is not False else "verified, touched"
                else:
                    s["status"] = "changed"
            counts[s["status"]] += 1
        sts = [s["status"] for s in c["sources"]]
        c["status"] = ("changed" if "changed" in sts else "missing" if "missing" in sts else
                       "verified" if sts and all(x.startswith("verified") for x in sts) else "pending" if sts else "no source")
    lst = listening(st)
    return {"manifest": man, "error": error, "claims": claims, "counts": dict(counts),
            "loopback": {"listening": lst, "loopback_only": bool(lst) and all(x["ip"] in ("127.0.0.1", "::1") for x in lst),
                         "server_host_rule": "fn_server.py refuses any --host other than 127.0.0.1 / localhost"
                         if "refusing to listen on" in (read_text(os.path.join(HERE, "fn_server.py")) or "") else None}}


def ep_storage(h, reg, st):
    fnm = sys.modules.get("fn")
    b = fn_backend(reg)
    cfg = getattr(b, "cfg", {}) if b else {}
    sh1 = cfg.get("model_path") or getattr(fnm, "SH1", None)
    sh2 = sh1.replace("00001-of", "00002-of") if sh1 else None
    dll = cfg.get("dll") or getattr(fnm, "DLL", None)
    files = []
    for role, f in (("model shard 1", sh1), ("model shard 2", sh2), ("engine DLL (loaded)", dll)):
        if f:
            files.append(dict(finfo(f), role=role))
    for f in sorted(glob.glob(os.path.join(HERE, "*.tokenizer.json")) + glob.glob(os.path.join(HERE, "*.meta.json"))):
        files.append(dict(finfo(f), role="tokenizer" if f.endswith("tokenizer.json") else "model metadata"))
    for f in sorted(glob.glob(os.path.join(ROOT, "engine", "*.dll")) + glob.glob(os.path.join(ROOT, "engine", "*.cu"))):
        if not dll or os.path.normcase(f) != os.path.normcase(dll):
            files.append(dict(finfo(f), role="engine source" if f.endswith(".cu") else "engine DLL"))
    model_dir = os.path.dirname(sh1) if sh1 else None
    if model_dir and os.path.isdir(model_dir):
        for f in sorted(glob.glob(os.path.join(model_dir, "*"))):
            if os.path.isfile(f) and f not in (sh1, sh2):
                files.append(dict(finfo(f), role="model folder"))
    s = smi(st)
    ps = psutil_mod()
    ram = proc = None
    disks = []
    if ps is not None:
        vm = ps.virtual_memory()
        ram = {"total": vm.total, "available": vm.available, "used": vm.total - vm.available, "percent": vm.percent}
        p = server_proc(st)
        if p is not None:
            mi = p.memory_info()
            proc = {"pid": p.pid, "rss": mi.rss, "private": getattr(mi, "private", None), "pagefile": getattr(mi, "pagefile", None)}
        seen = set()
        for f in [x["path"] for x in files if x.get("exists")] + [HERE, SNAPSHOTS]:
            drive = os.path.splitdrive(os.path.abspath(f))[0].upper() + "\\"
            if drive in seen or not os.path.exists(drive):
                continue
            seen.add(drive)
            u = ps.disk_usage(drive)
            disks.append({"drive": drive, "total": u.total, "used": u.used, "free": u.free, "percent": u.percent})
    vram = [{"gpu": g.get("index"), "name": g.get("name"), "used_mib": g.get("memory.used"), "total_mib": g.get("memory.total"),
             "reserved_mib": g.get("memory.reserved")} for g in s["gpus"]]
    exp = None
    if b is not None and b.available:
        try:
            exp = b.props().get("experts")
        except Exception:
            exp = None
    return {"files": files, "vram": vram, "ram": ram, "process": proc, "disks": disks, "experts": exp,
            "model_dir": model_dir}


def mcp_info():
    fi = finfo(MCP)
    if not fi["exists"]:
        return fi
    txt = read_text(MCP, 60000) or ""
    m = re.match(r'\s*(?:#.*\n)*\s*(?:r|u)?("""|\'\'\')(.*?)\1', txt, re.S)
    fi["doc"] = m.group(2).strip()[:3000] if m else None
    fi["tools"] = sorted(set(re.findall(r'"name"\s*:\s*"([A-Za-z0-9_.-]+)"', txt)))[:40]
    return fi


def ep_apps(h, reg, st):
    host = h.headers.get("Host") or "127.0.0.1:8310"
    port = h.server.server_address[1]
    ip = h.server.server_address[0]
    models = reg.models()
    return {"base_url": f"http://{ip}:{port}/v1", "seen_host": host, "models": models,
            "default": reg.default, "backends": [dict(b.props(), available=b.available, reason=b.reason or None,
                                                      cloud=getattr(b, "cloud", False), fallback=getattr(b, "fallback", False))
                                                 for b in reg.backends],
            "endpoints": sorted({"/v1/chat/completions", "/v1/completions", "/completion", "/tokenize", "/detokenize",
                                 "/apply-template", "/health", "/props", "/v1/models"}),
            "example_backends": finfo(os.path.join(HERE, "fn_backends.example.json")), "mcp": mcp_info()}


def ep_restore(h, reg, st):
    def scan():
        cur_dll = os.path.join(ROOT, "engine", "faie2fn.dll")
        cur = file_hash(st, cur_dll)[0] if os.path.exists(cur_dll) else None
        out = []
        roots = [(SNAPSHOTS, "F: archive"), (os.path.join(ROOT, "engine", "archive"), "engine/archive")]
        for root, where in roots:
            if not os.path.isdir(root):
                continue
            for name in sorted(os.listdir(root)):
                d = os.path.join(root, name)
                if os.path.isfile(d):
                    fi = finfo(d)
                    if d.endswith(".dll"):
                        fi["sha256"] = file_hash(st, d)[0]
                        fi["matches_current"] = fi["sha256"] == cur
                    out.append(dict(fi, name=name, where=where, kind="file"))
                    continue
                size, n, newest = dir_size(d)
                dlls = [f for f in glob.glob(os.path.join(d, "**", "faie2fn.dll"), recursive=True)] + \
                       [f for f in glob.glob(os.path.join(d, "**", "faie2.dll"), recursive=True)]
                dll_rows = []
                for f in dlls[:4]:
                    hx = file_hash(st, f)[0]
                    dll_rows.append({"path": f, "bytes": os.path.getsize(f), "sha256": hx, "matches_current": hx == cur})
                m = re.search(r"(\d{8})_(\d{6})", name) or re.search(r"(\d{4}-\d\d-\d\d)", name)
                out.append({"name": name, "path": d, "where": where, "kind": "folder", "bytes": size, "files": n,
                            "mtime": os.path.getmtime(d), "mtime_iso": iso(os.path.getmtime(d)), "newest_iso": iso(newest),
                            "stamp": m.group(0) if m else None, "dlls": dll_rows,
                            "has_design": os.path.exists(os.path.join(d, "DESIGN.md")),
                            "top": sorted(os.listdir(d))[:12]})
        out.sort(key=lambda x: -(x.get("mtime") or 0))
        return {"current_dll": dict(finfo(cur_dll), sha256=cur), "snapshots": out, "root": SNAPSHOTS}
    return cached(st, "restore", 20.0, scan)


def ep_agents(h, reg, st):
    port = h.server.server_address[1]
    model = (reg.models() or [{}])[0].get("id")
    out = []
    for name, path in agent_configs():
        fi = finfo(path)
        row = {"agent": name, "config": path, "exists": fi["exists"], "mtime_iso": fi.get("mtime_iso"), "bytes": fi.get("bytes")}
        if fi["exists"]:
            txt = read_text(path, 2_000_000) or ""
            urls = collections.Counter(u.rstrip("/.,") for u in LOOPBACK_URL.findall(txt))
            row["loopback_urls"] = [{"url": u, "count": n, "port": int(re.search(r":(\d+)", u.split("//", 1)[1]).group(1))
                                     if re.search(r":(\d+)", u.split("//", 1)[1]) else None} for u, n in urls.most_common(20)]
            row["names_faie2"] = any(r["port"] == port for r in row["loopback_urls"])
            row["names_model"] = bool(model) and model in txt
        out.append(row)
    return {"port": port, "base_url": f"http://127.0.0.1:{port}/v1", "model": model, "agents": out}


def ep_models(h, reg, st):
    inv = os.path.join(ROOT, "appliance", "model_inventory.py")
    reg_json = os.path.join(ROOT, "appliance", "models.json")
    if not os.path.isfile(inv):
        return {"complete": None, "error": "appliance kit not installed beside this server"}
    roots = []
    for cand in (os.environ.get("FAIE2_MODELS"),
                 r"E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated"):
        if cand and os.path.isdir(cand):
            roots = ["--root", cand]
            break
    try:
        out = subprocess.run([sys.executable, inv] + roots + [reg_json],
                             capture_output=True, text=True, timeout=120)
        rep = json.loads(out.stdout or "{}")
        rep["inventory_error"] = (out.stderr or "")[-500:] if out.returncode else None
        return rep
    except (OSError, ValueError) as e:
        return {"complete": None, "error": f"{type(e).__name__}: {e}"}


def _watchdog_present():
    try:
        out = subprocess.run(["schtasks", "/query", "/tn", "FAIE2-watchdog"],
                             capture_output=True, text=True, timeout=15)
        return out.returncode == 0
    except OSError:
        return False


def ep_restart(h, reg, st):
    flag = os.path.join(HERE, "logs", "watchdog.expect_up")
    if not os.path.isfile(flag):
        return {"ok": False, "error": "refused: expect_up flag absent (engine intentionally down?)"}
    if not _watchdog_present():
        return {"ok": False, "error": "refused: FAIE2-watchdog task not installed (suicide with no reviver)"}

    def _die():
        time.sleep(2)
        os._exit(0)

    threading.Thread(target=_die, daemon=True).start()
    return {"ok": True, "reviving": "watchdog, ~30 s", "note": "this process exits in 2 s"}



def act_refresh_proxy_discovery(h, reg, st):
    """Apply owner-configured removal of unavailable local proxies without GPU lifecycle changes."""
    port = h.server.server_address[1]
    hosts = {"127.0.0.1:" + str(port), "localhost:" + str(port)}
    if (h.headers.get("Host") not in hosts or h.headers.get("X-FAIE-Refresh-Config") != "1" or
            h.headers.get("Origin") not in {None, *{"http://" + v for v in hosts}}):
        return 403, {"ok": False, "error": "Owner same-origin refresh header required"}
    if body(h) != {}:
        return 400, {"ok": False, "error": "No configuration may be supplied by the request"}
    cfg = json.loads(read_text(os.path.join(HERE, "fn_backends.brains.json"), 1000000) or "{}")
    if cfg.get("default") != reg.default:
        return 409, {"ok": False, "error": "Default changes require an explicit restart"}
    enabled = {b["name"] for b in cfg.get("backends", []) if b.get("enabled", True)}
    current = {b.name for b in reg.backends}
    if not enabled <= current:
        return 409, {"ok": False, "error": "Adding backends requires an explicit restart"}
    removed = [b for b in reg.backends if b.name not in enabled]
    if any(b.kind != "openai" or b.cloud or b.available for b in removed):
        return 409, {"ok": False, "error": "Only unavailable local proxy adapters may be removed"}
    reg.backends = [b for b in reg.backends if b.name in enabled]
    return 200, {"ok": True, "removed_unavailable_proxies": [b.name for b in removed],
                 "model_processes_changed": False}


ROUTES = {
    ("GET", "/api/studio/process"): ep_process,
    ("GET", "/api/studio/gpus"): ep_gpus,
    ("GET", "/api/studio/gates"): ep_gates,
    ("GET", "/api/studio/startup"): ep_startup,
    ("GET", "/api/studio/clean"): ep_clean,
    ("GET", "/api/studio/boost"): ep_boost,
    ("GET", "/api/studio/isnad"): ep_isnad,
    ("GET", "/api/studio/storage"): ep_storage,
    ("GET", "/api/studio/apps"): ep_apps,
    ("GET", "/api/studio/restore"): ep_restore,
    ("GET", "/api/studio/agents"): ep_agents,
    ("GET", "/api/studio/models"): ep_models,
    ("POST", "/api/studio/restart"): ep_restart,
}


def body(handler):
    try:
        n = int(handler.headers.get("Content-Length") or 0)
        return json.loads(handler.rfile.read(n) or b"{}") if n else {}
    except ValueError:
        return {}


def handle(handler, method, path, reg):
    st = state(reg)
    if not st.get("recorder_off"):
        install_recorder(reg, st)
        st.setdefault("recorder_since", time.time())
    if method == "GET" and path == "/api/studio/ping":
        return handler._json(200, {"ok": True, "time": time.time(),
                                   "backends": [b.name for b in reg.available()]})
    if method == "POST" and path == "/api/studio/refresh-proxy-discovery":
        code, obj = act_refresh_proxy_discovery(handler, reg, st)
        return handler._json(code, obj)
    fn = ROUTES.get((method, path))
    if fn is not None:
        return handler._json(200, fn(handler, reg, st))
    if method == "POST" and path == "/api/studio/clean/prefix-cache":
        code, obj = act_clear_prefix(handler, reg, st)
        return handler._json(code, obj)
    if method == "POST" and path == "/api/studio/isnad/verify":
        return handler._json(200, ep_isnad(handler, reg, st, verify=True))
    if method == "POST" and path == "/api/studio/recorder":
        on = bool(body(handler).get("on", True))
        st["recorder_off"] = not on
        if on:
            install_recorder(reg, st)
        else:
            remove_recorder(reg, st)
        return handler._json(200, {"ok": True, "recorder": on})
    if path.startswith("/api/studio/desk"):
        import importlib
        import studio_desk
        studio_desk = importlib.reload(studio_desk)
        return studio_desk.handle(handler, method, path, reg)
    return handler._error(404, f"unknown studio endpoint {method} {path}")
