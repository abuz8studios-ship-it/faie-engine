"""FAIE concurrency bench: levels 1, 2, 4, 8, 16, 32 against any OpenAI-style FAIE port.

Each level is a closed burst: N clients at once, one fresh request each (level 1, 2 run four requests, N at a time, so
one prompt cannot decide the number).  Prompts are never reused inside a run, and run A and run B use different prompts.
Every figure comes from what the client received: no cached replay, no batch counts, no draft counts.

  aggregate tok/s     completion tokens of all requests / wall time of the level
  per-request tok/s   completion tokens / (last token - first token), per request, median
  TTFT                request sent to first token, client clock
  queue wait          TTFT - the server's prompt_ms (time spent waiting for the engine, not reading the prompt)
  latency             p50 / p95 / p99 of the whole request, and of the gap between stream chunks
  correctness         sha256 of each output, compared by prompt id with a --reference run (temperature 0)

  decode              tok/s per request from the server's own timings, p50 / p95
  phase               cold: the first requests after an engine start; warm: the same process after that, fresh prompts
  isolated            True only when the engine logged exactly the requests this bench sent in that level

  python bench/concurrency.py --name serial --config bench/runs/config_serial.json --phase cold --levels 1 --runs C
  python bench/concurrency.py --name serial --config bench/runs/config_serial.json --phase warm --runs D

A hash comparison is a correctness gate only with greedy decoding, one fixed path per expert (MAYA_GLM_CPU_LANE=0,
MAYA_GLM_PROMOTE=0), identical prompts, and a serial control across restarts that matched.  temperature is always 0 and
the seed fixed here; the CPU lane setting of the run is written in its metadata.
"""
import argparse, ctypes, hashlib, json, statistics, subprocess, threading, time, urllib.request
from pathlib import Path

import psutil

LEVELS = [1, 2, 4, 8, 16, 32]

TEMPLATES = [
    "Task {i}: Write a Python function that returns the {a}th Fibonacci number modulo {b}, then state its complexity.",
    "Task {i}: A tank holds {b} litres and drains at {a} litres a minute. How long until it is one third full? Show the steps.",
    "Task {i}: Explain, with a worked example using {a} keys, how a hash table resizes when its load factor passes 0.75.",
    "المهمة {i}: اشرح الفرق بين الفعل المجرد والمزيد مع {a} أمثلة قصيرة.",
    "Task {i}: Prove that the sum of the first {a} odd numbers equals {a} squared, then generalize it.",
    "Task {i}: Write a SQL query for the top {a} products by revenue, given tables orders and order_items, and explain it.",
    "Task {i}: Summarize the trade-offs of using {a} replicas versus {b} shards for a read-heavy database.",
    "Task {i}: Write a bash script that keeps only the newest {a} files in a folder, and explain each line.",
]


# --prompt-tokens: real text the size of a working context, the engine's own source and docs, a different slice per prompt
# so no two prompts share a prefix.  A follow-up keeps the slice and asks something else: the next turn of a conversation.
PROMPT_TOKENS, CHARS_PER_TOKEN, CORPUS = 0, 3.0, ""
QUESTIONS = ["Summarize in about 100 words what the code above is responsible for.",
             "Name the three most likely sources of a bug in the code above, and say why.",
             "Which function above would you test first, and with what input?",
             "Explain the main data structure above to a new engineer."]


def load_corpus():
    global CORPUS
    if not CORPUS:
        core = Path(__file__).resolve().parents[1] / "engine" / "core"
        files = sorted((core / "src" / "core").glob("*.cu")) + sorted((core / "docs").glob("*.md"))
        CORPUS = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    return CORPUS


def prompt_for(run, pid, question=0):
    if PROMPT_TOKENS:
        c, n = load_corpus(), int(PROMPT_TOKENS * CHARS_PER_TOKEN)
        if n >= len(c):
            raise SystemExit(f"the corpus holds {len(c)} chars, {n} asked")
        at = (pid * 104729 + ord(run) * 7919) % (len(c) - n)
        return f"Context {run}{pid:03d}.\n\n{c[at:at + n]}\n\nTask: {QUESTIONS[(pid + question) % len(QUESTIONS)]}"
    t = TEMPLATES[pid % len(TEMPLATES)]
    salt = (ord(run) * 97 + pid * 31) % 251
    return t.format(i=f"{run}{pid:03d}", a=3 + salt % 17, b=100 + salt * 7)


class MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_gb():
    m = MemStatus()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return (m.ullTotalPageFile - m.ullAvailPageFile) / 2 ** 30, m.ullTotalPageFile / 2 ** 30


class PerfInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t), ("PhysicalAvailable", ctypes.c_size_t),
                ("SystemCache", ctypes.c_size_t), ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t), ("HandleCount", ctypes.c_ulong),
                ("ProcessCount", ctypes.c_ulong), ("ThreadCount", ctypes.c_ulong)]


def file_cache_gb():
    """Windows' file cache with its standby pages: what a buffered expert read can hit."""
    i = PerfInfo()
    i.cb = ctypes.sizeof(i)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(i), i.cb)
    return i.SystemCache * i.PageSize / 2 ** 30


def disk0():
    return psutil.disk_io_counters(perdisk=True).get("PhysicalDrive0")


def ssd_temp(t0, t1):
    """bench/ssd_temp_log.ps1's readings inside this window; None when it is not running."""
    f = Path(__file__).parent / "runs" / "ssd_temp.csv"
    if not f.exists():
        return None
    v = []
    for line in f.read_text(encoding="utf-8").splitlines()[1:]:
        a = line.split(",")
        if len(a) >= 2 and a[1] and t0 - 15 <= float(a[0]) <= t1 + 15:
            v.append(float(a[1]))
    return {"min": min(v), "max": max(v), "n": len(v)} if v else None


def run_settings(config):
    """What this engine was started with: the fields every result must carry."""
    if not config:
        return {}
    c = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    args, env = c.get("args", []), c.get("env", {})
    val = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    return {"config": str(config), "context_length": val("--max-context"), "parallel": int(val("--parallel", 1)),
            "seq_ctx": env.get("MAYA_GLM_SEQ_CTX"), "cpu_lane": env.get("MAYA_GLM_CPU_LANE", "default on"),
            "cold_cache": env.get("MAYA_GLM_COLD_CACHE", "0"), "promote": env.get("MAYA_GLM_PROMOTE", "default on"),
            "expert_cache": val("--expert-cache"), "kv_streaming": val("--kv-streaming"), "env": env,
            "engine_log": str(Path(config).with_name("server_" + Path(config).stem[len("config_"):] + ".out.log"))}


def done_count(log):
    if not log or not Path(log).exists():
        return None
    return Path(log).read_text(encoding="utf-8", errors="replace").count("] done:")


def pct(values, q):
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, max(0, int(round(q / 100 * (len(v) - 1)))))], 3)


class Sampler(threading.Thread):
    """GPU and CPU once a second while a level runs."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid) if pid else None
        self.rows, self.go = [], True

    def run(self):
        psutil.cpu_percent(None)
        while self.go:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                gpus = [[float(x) for x in ln.split(",")] for ln in out.strip().splitlines()]
                used, limit = commit_gb()
                row = {"cpu": psutil.cpu_percent(None), "ram_avail_gb": psutil.virtual_memory().available / 2 ** 30,
                       "commit_gb": used, "commit_limit_gb": limit, "swap_pct": psutil.swap_memory().percent,
                       "file_cache_gb": file_cache_gb(),
                       "gpu_util": [g[0] for g in gpus], "vram_mb": [g[1] for g in gpus], "watts": sum(g[2] for g in gpus)}
                if self.proc:
                    m = self.proc.memory_info()
                    row["engine_ws_gb"], row["engine_private_gb"] = m.rss / 2 ** 30, m.private / 2 ** 30
                self.rows.append(row)
            except Exception:
                pass
            time.sleep(1)

    def summary(self):
        if not self.rows:
            return {}
        mean = lambda f: round(statistics.mean(f(r) for r in self.rows), 1)
        s = {"cpu_pct": mean(lambda r: r["cpu"]), "ram_avail_gb_min": round(min(r["ram_avail_gb"] for r in self.rows), 1),
             "commit_gb_max": round(max(r["commit_gb"] for r in self.rows), 1),
             "file_cache_gb": [round(self.rows[0]["file_cache_gb"], 1), round(self.rows[-1]["file_cache_gb"], 1)],
             "commit_limit_gb": round(self.rows[0]["commit_limit_gb"], 1),
             "pagefile_pct_max": round(max(r["swap_pct"] for r in self.rows), 1),
             "gpu_watts": mean(lambda r: r["watts"]),
             "gpu_util_pct": [mean(lambda r, i=i: r["gpu_util"][i]) for i in range(len(self.rows[0]["gpu_util"]))],
             "vram_gb_max": [round(max(r["vram_mb"][i] for r in self.rows) / 1024, 1)
                             for i in range(len(self.rows[0]["vram_mb"]))]}
        if "engine_ws_gb" in self.rows[0]:
            s["engine_ws_gb_max"] = round(max(r["engine_ws_gb"] for r in self.rows), 1)
            s["engine_private_gb_max"] = round(max(r["engine_private_gb"] for r in self.rows), 1)
        return s


def one(url, model, run, pid, max_tokens, timeout, question=0):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt_for(run, pid, question)}], "temperature": 0,
                       "seed": 1234, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    r = {"pid": f"{run}{pid}", "ok": False, "error": None, "tokens": 0}
    t0 = time.perf_counter(); first = last = None; gaps = []; text = []; timings = usage = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                timings = ev.get("timings", timings)
                usage = ev.get("usage", usage) or usage
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece:
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        else:
                            gaps.append((now - last) * 1000)
                        last = now
                        text.append(piece)
        out = "".join(text)
        r.update(ok=bool(out), tokens=(usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or 0,
                 sha=hashlib.sha256(out.encode()).hexdigest()[:16], chars=len(out))
        r["ttft_s"] = round((first or time.perf_counter()) - t0, 3)
        r["latency_s"] = round((last or time.perf_counter()) - t0, 3)
        r["stream_tps"] = round((r["tokens"] - 1) / (last - first), 2) if first and last and last > first else None
        r["prompt_ms"] = (timings or {}).get("prompt_ms")
        r["server_tps"] = (timings or {}).get("predicted_per_second")
        r["prompt_n"] = (timings or {}).get("prompt_n")
        r["cache_n"] = (timings or {}).get("cache_n")
        r["queue_s"] = round(max(0.0, r["ttft_s"] - (r["prompt_ms"] or 0) / 1000), 3)
        r["draft"] = [(timings or {}).get("draft_n_accepted"), (timings or {}).get("draft_n")]
        r["gaps"] = gaps
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"[:200]
    return r


def level(url, model, run, n, start, max_tokens, timeout, engine_pid, log, total=0, followup=False):
    total = total or max(n, 4)
    ids = list(range(start, start + total))
    results, turns, lock, pending = [], [], threading.Lock(), list(ids)

    def worker():
        while True:
            with lock:
                if not pending:
                    return
                p = pending.pop(0)
            res = one(url, model, run, p, max_tokens, timeout)
            turn = one(url, model, run, p, max_tokens, timeout, question=1) if followup else None
            with lock:
                results.append(res)
                if turn:
                    turns.append(turn)

    done0 = done_count(log)
    d0, wall0 = disk0(), time.time()
    s = Sampler(engine_pid); s.start()
    t0 = time.perf_counter()
    th = [threading.Thread(target=worker) for _ in range(n)]
    [t.start() for t in th]; [t.join() for t in th]
    wall = time.perf_counter() - t0
    s.go = False; s.join(3)
    d1 = disk0()
    reads = max(1, d1.read_count - d0.read_count)
    disk = {"reads_per_s": round(reads / wall), "read_gb": round((d1.read_bytes - d0.read_bytes) / 2 ** 30, 1),
            "avg_read_ms": round((d1.read_time - d0.read_time) / reads, 2)}
    time.sleep(2)   # the engine's DONE line lands just after the last token
    foreign = None if done0 is None else done_count(log) - done0 - total - len(turns)
    good = [r for r in results if r["ok"]]
    toks = sum(r["tokens"] for r in good)
    gaps = [g for r in good for g in r.pop("gaps", [])]
    row = {"level": n, "requests": total, "ok": len(good), "errors": [r["error"] for r in results if r["error"]],
           "wall_s": round(wall, 1), "tokens": toks, "aggregate_tps": round(toks / wall, 2),
           "isolated": None if foreign is None else foreign == 0, "foreign_requests": foreign,
           "decode_tps": {f"p{q}": pct([r["server_tps"] for r in good if r["server_tps"]], q) for q in (50, 95)},
           "per_request_tps_median": pct([r["stream_tps"] for r in good if r["stream_tps"]], 50),
           "per_request_tps_min": min([r["stream_tps"] for r in good if r["stream_tps"]], default=None),
           "ttft_s": {f"p{q}": pct([r["ttft_s"] for r in good], q) for q in (50, 95, 99)},
           "queue_s": {f"p{q}": pct([r["queue_s"] for r in good], q) for q in (50, 95, 99)},
           "latency_s": {f"p{q}": pct([r["latency_s"] for r in good], q) for q in (50, 95, 99)},
           "chunk_gap_ms": {f"p{q}": pct(gaps, q) for q in (50, 95, 99)},
           "prompt_n": {f"p{q}": pct([r["prompt_n"] for r in good if r.get("prompt_n")], q) for q in (50,)},
           "prompt_tps": {f"p{q}": pct([r["prompt_n"] * 1000 / r["prompt_ms"] for r in good if r.get("prompt_ms")], q) for q in (50,)},
           "disk0": disk, "ssd_temp_c": ssd_temp(wall0, time.time()),
           "system": s.summary(), "requests_detail": sorted(results, key=lambda r: r["pid"])}
    if turns:
        for r in turns:
            r.pop("gaps", None)
        row["followup"] = {"ok": sum(r["ok"] for r in turns), "errors": [r["error"] for r in turns if r["error"]],
                           "ttft_s": [r.get("ttft_s") for r in turns], "cache_n": [r.get("cache_n") for r in turns],
                           "prompt_n": [r.get("prompt_n") for r in turns], "decode_tps": [r.get("server_tps") for r in turns]}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8313/v1")   # the test instance, never the live brain
    ap.add_argument("--config", default="", help="the config the engine was started with (written into the result)")
    ap.add_argument("--phase", default="warm", choices=["cold", "warm"])
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", default="AB")
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--engine-pid", type=int, default=0)
    ap.add_argument("--reference", default="")
    ap.add_argument("--prompt-tokens", type=int, default=0, help="prompts of about this many tokens of real text")
    ap.add_argument("--chars-per-token", type=float, default=3.0)
    ap.add_argument("--requests", type=int, default=0, help="requests in a level (default: the level, at least 4)")
    ap.add_argument("--followup", action="store_true", help="after each request, the next turn on the same context")
    a = ap.parse_args()
    global PROMPT_TOKENS, CHARS_PER_TOKEN
    PROMPT_TOKENS, CHARS_PER_TOKEN = a.prompt_tokens, a.chars_per_token
    if not a.engine_pid:
        for p in psutil.process_iter(["name"]):
            if p.info["name"] == "maya.exe":
                a.engine_pid = p.pid
    ref = {}
    if a.reference:
        for row in json.loads(Path(a.reference).read_text(encoding="utf-8"))["levels"]:
            for r in row["requests_detail"]:
                if r.get("sha"):
                    ref[r["pid"]] = r["sha"]
    settings = run_settings(a.config)
    out = {"name": a.name, "url": a.url, "max_tokens": a.max_tokens, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "phase": a.phase, "settings": settings, "temperature": 0, "seed": 1234, "reference": a.reference,
           "prompt_tokens": a.prompt_tokens, "levels": []}
    path = Path(__file__).parent / "runs" / f"concurrency_{a.name}_{a.phase}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    print(f"phase={a.phase} lane={settings.get('cpu_lane')} cold_cache={settings.get('cold_cache')} "
          f"ctx={settings.get('context_length')} parallel={settings.get('parallel')} seq_ctx={settings.get('seq_ctx')}", flush=True)
    print(f"{'run':3} {'lvl':>3} {'ok':>5} {'agg t/s':>8} {'dec p50':>8} {'dec p95':>8} {'ttft p50':>8} {'p95':>7} {'queue p50':>9} "
          f"{'lat p95':>8} {'errs':>4} {'commit':>7} {'ram free':>8} {'iso':>5} {'same':>6}", flush=True)
    for run in a.runs:
        start = 0
        for n in [int(x) for x in a.levels.split(",")]:
            row = level(a.url, a.model, run, n, start, a.max_tokens, a.timeout, a.engine_pid, settings.get("engine_log"),
                        a.requests, a.followup)
            row["run"] = run
            start += row["requests"]
            same = [r["sha"] == ref[r["pid"]] for r in row["requests_detail"] if r.get("sha") and r["pid"] in ref]
            row["identical_to_reference"] = f"{sum(same)}/{len(same)}" if same else None
            out["levels"].append(row)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            y = row["system"]
            print(f"{run:3} {n:3d} {row['ok']:2d}/{row['requests']:<2d} {row['aggregate_tps']:8.2f} "
                  f"{row['decode_tps']['p50'] or 0:8.2f} {row['decode_tps']['p95'] or 0:8.2f} {row['ttft_s']['p50']:8.2f} "
                  f"{row['ttft_s']['p95']:7.2f} {row['queue_s']['p50']:9.2f} {row['latency_s']['p95']:8.2f} "
                  f"{len(row['errors']):4d} {y.get('commit_gb_max', 0):7.1f} {y.get('ram_avail_gb_min', 0):8.1f} "
                  f"{str(row['isolated']):>5} {row['identical_to_reference'] or '-':>6}", flush=True)
            if row["errors"]:
                print("   errors:", row["errors"][:3], flush=True)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
