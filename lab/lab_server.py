r"""FAIE Lab server: the API + page behind Studio's Lab tab. Loopback only, port 8366.

  python lab\lab_server.py [--port 8366]
  open http://127.0.0.1:8366/  (or Studio -> Lab)

Everything it does goes through lab\bench_lab.py and lab\merge_lab.py as separate processes (logs in lab\logs\jobs),
so a crash in a job never takes the page down. It never stops, starts or switches the live brains: benchmark targets
are the models already loaded behind :8310 (the selector guard refuses a switch) or the Lab's own CPU endpoints
(lab\endpoints.json). POSTs need the page's per-start token and a loopback Origin.
"""
import argparse, json, os, pathlib, re, secrets, subprocess, sys, threading, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
PY = str(HERE / ".venv-merge" / "Scripts" / "python.exe")
SYS_PY = r"C:\Program Files\Python311\python.exe"
JOBS_DIR = HERE / "logs" / "jobs"; JOBS_DIR.mkdir(parents=True, exist_ok=True)
TOKEN = secrets.token_urlsafe(24)
JOBS = {}; LOCK = threading.Lock()
SUITES = ["gsm8k", "mmlu_pro", "humaneval", "mbpp", "ifeval", "aime", "speed"]
NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}$"); REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}/[A-Za-z0-9._-]{1,96}$")


def jget(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def endpoints():
    p = HERE / "endpoints.json"
    eps = json.loads(p.read_text()) if p.exists() else {}
    for k, e in eps.items():
        try:
            jget(e["base_url"].rsplit("/v1", 1)[0] + "/health", 1.5); e["live"] = True
        except Exception:
            e["live"] = False
    return eps


def door_models():
    try:
        h = jget("http://127.0.0.1:8350/health", 3)
        return dict(active=h.get("active_model"), busy=h.get("busy"),
                    models=[dict(id=m["id"], loaded=m.get("loaded"), context=m.get("context_capacity")) for m in h.get("models", [])])
    except Exception as e:
        return dict(error=f"selector unreachable ({type(e).__name__})", models=[])


def local_models():
    out = []
    for kind in ("models", "merges"):
        for d in sorted((HERE / kind).glob("*")):
            if d.is_dir():
                card = d / "MERGE.json"
                out.append(dict(kind=kind[:-1], name=d.name, gguf=[p.name for p in d.glob("*.gguf")],
                                merge=json.loads(card.read_text(encoding="utf-8")) if card.exists() else None))
    return out


def recipes():
    out = []
    for p in sorted((HERE / "recipes").glob("*.yml")):
        t = p.read_text(encoding="utf-8"); m = re.search(r"merge_method:\s*(\S+)", t)
        out.append(dict(name=p.stem, method=m.group(1) if m else "?", about=" ".join(l[1:].strip() for l in t.splitlines() if l.startswith("#")), text=t))
    return out


def start_job(kind, argv, label):
    jid = time.strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(3)
    log = JOBS_DIR / f"{jid}.log"
    f = open(log, "wb")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen(argv, cwd=str(HERE), stdout=f, stderr=subprocess.STDOUT, env=env,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    with LOCK:
        JOBS[jid] = dict(id=jid, kind=kind, label=label, argv=argv[1:], pid=p.pid, started=time.strftime("%H:%M:%S"), proc=p, log=str(log))
    return jid


def job_view(j, tail=True):
    rc = j["proc"].poll()
    v = {k: j[k] for k in ("id", "kind", "label", "pid", "started")}
    v["state"] = "running" if rc is None else ("done" if rc == 0 else f"failed (exit {rc})")
    if tail:
        txt = pathlib.Path(j["log"]).read_text(encoding="utf-8", errors="replace")
        lines = [l for l in re.split(r"[\r\n]+", txt) if l.strip()]
        v["tail"] = "\n".join(lines[-25:])
    return v


class H(BaseHTTPRequestHandler):
    server_version = "FAIE-Lab/1"

    def log_message(self, *a):
        pass

    def send(self, code, obj, ctype="application/json"):
        raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers(); self.wfile.write(raw)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query); p = u.path
        try:
            if p in ("/", "/index.html"):
                html = (HERE / "ui" / "index.html").read_text(encoding="utf-8").replace("__LAB_TOKEN__", TOKEN)
                return self.send(200, html.encode(), "text/html; charset=utf-8")
            if p == "/health":
                return self.send(200, dict(status="ok", service="faie-lab"))
            if p == "/api/lab/board":
                sys.path.insert(0, str(HERE)); import bench_lab
                return self.send(200, bench_lab.export())
            if p == "/api/lab/models":
                return self.send(200, dict(door=door_models(), endpoints=endpoints(), local=local_models()))
            if p == "/api/lab/recipes":
                return self.send(200, recipes())
            if p == "/api/lab/jobs":
                with LOCK:
                    js = list(JOBS.values())
                return self.send(200, [job_view(j, tail=False) for j in js][::-1])
            if p.startswith("/api/lab/jobs/"):
                j = JOBS.get(p.rsplit("/", 1)[1])
                return self.send(200, job_view(j)) if j else self.send(404, dict(error="no such job"))
            if p == "/api/lab/hf/search":
                from huggingface_hub import HfApi
                term = (q.get("q") or [""])[0][:100]
                res = [dict(id=m.id, downloads=m.downloads, likes=m.likes, task=m.pipeline_tag)
                       for m in HfApi().list_models(search=term, sort="downloads", limit=20, expand=["downloads", "likes", "pipeline_tag"])]
                return self.send(200, res)
            return self.send(404, dict(error="not found"))
        except Exception as e:
            return self.send(500, dict(error=f"{type(e).__name__}: {str(e)[:300]}"))

    def do_POST(self):
        try:
            origin = self.headers.get("Origin")
            if origin and not re.match(r"^http://(127\.0\.0\.1|localhost):(8366|8340)$", origin):
                return self.send(403, dict(error="origin refused"))
            if self.headers.get("X-Lab-Token") != TOKEN:
                return self.send(403, dict(error="missing page token (reload the Lab page)"))
            n = int(self.headers.get("Content-Length") or 0)
            if n > 65536:
                return self.send(413, dict(error="too big"))
            body = json.loads(self.rfile.read(n) or b"{}"); p = urllib.parse.urlparse(self.path).path
            if p == "/api/lab/run":
                suites = [s for s in body.get("suites", []) if s in SUITES]
                if not suites:
                    return self.send(400, dict(error="pick at least one test"))
                size = int(body.get("n") or 20); size = max(1, min(size, 1319))
                target = str(body.get("target", ""))
                eps = endpoints()
                if target in eps:
                    e = eps[target]; base, model, route = e["base_url"], e["model"], f"lab endpoint {target} ({e.get('engine')})"
                elif NAME_RE.match(target) and any(m["id"] == target for m in door_models().get("models", [])):
                    base, model, route = "http://127.0.0.1:8310/v1", target, "FAIE front door :8310"
                else:
                    return self.send(400, dict(error="unknown model"))
                argv = [PY, "bench_lab.py", "run", "--model", model, "--base-url", base, "--suites", ",".join(suites),
                        "--n", str(size), "--workers", str(max(1, min(int(body.get("workers") or 2), 8))), "--route", route]
                if body.get("label") and NAME_RE.match(body["label"]):
                    argv += ["--label", body["label"]]
                return self.send(200, dict(job=start_job("bench", argv, f"{model}: {','.join(suites)} n={size}")))
            if p == "/api/lab/merge":
                r, name = str(body.get("recipe", "")), str(body.get("name") or body.get("recipe", ""))
                if not (NAME_RE.match(r) and (HERE / "recipes" / f"{r}.yml").exists() and NAME_RE.match(name)):
                    return self.send(400, dict(error="unknown recipe or bad name"))
                return self.send(200, dict(job=start_job("merge", [PY, "merge_lab.py", "merge", r, "--name", name], f"merge {r} -> {name}")))
            if p == "/api/lab/gguf":
                name = str(body.get("name", ""))
                if not NAME_RE.match(name):
                    return self.send(400, dict(error="bad name"))
                return self.send(200, dict(job=start_job("gguf", [SYS_PY, "merge_lab.py", "gguf", name, "--outtype", "q8_0"], f"gguf {name}")))
            if p == "/api/lab/serve":
                name = str(body.get("name", "")); port = int(body.get("port") or 0)
                if not NAME_RE.match(name) or not (8390 <= port <= 8399):
                    return self.send(400, dict(error="bad name or port (Lab CPU ports are 8390-8399)"))
                return self.send(200, dict(job=start_job("serve", [SYS_PY, "merge_lab.py", "serve", name, "--port", str(port), "--engine", "llama", "--threads", "4"], f"serve {name} on :{port} (CPU)")))
            if p == "/api/lab/hf/download":
                repo = str(body.get("repo", ""))
                if not REPO_RE.match(repo):
                    return self.send(400, dict(error="repo must look like owner/name"))
                return self.send(200, dict(job=start_job("download", [SYS_PY, "merge_lab.py", "hf-download", repo], f"download {repo}")))
            if p == "/api/lab/elo":
                eps = endpoints(); ms = [m for m in body.get("models", []) if m in eps]; judge = body.get("judge")
                if len(ms) < 2 or judge not in eps:
                    return self.send(400, dict(error="pick two or more Lab models and a judge"))
                spec = ",".join(f"{eps[m]['model']}={eps[m]['base_url']}" for m in ms)
                argv = [PY, "bench_lab.py", "elo", "--models", spec, "--judge", eps[judge]["model"], "--judge-url", eps[judge]["base_url"],
                        "--prompts", str(max(1, min(int(body.get("prompts") or 12), 12)))]
                return self.send(200, dict(job=start_job("elo", argv, f"elo {','.join(ms)} judged by {judge}")))
            return self.send(404, dict(error="not found"))
        except Exception as e:
            return self.send(500, dict(error=f"{type(e).__name__}: {str(e)[:300]}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8366); a = ap.parse_args()
    print(f"FAIE Lab on http://127.0.0.1:{a.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
