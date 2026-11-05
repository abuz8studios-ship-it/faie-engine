"""THE PI LOOP harness: one row of the attribution sheet (bench/PI_LEDGER.md), every line measured by FAIE itself.

  python -I bench/pi_row.py <label> [--install <exe in engine/glm>]   (--install: with serving stopped, the current
                                       faie_glm2.exe goes to faie_glm2.exe.bak_pi_<label> and <exe> replaces it)

GPU window (serving stopped): chain gate (engine/glm/gate_chains.py run, compared with bench/pi_chain_baseline.json, the
chains of row 0), then ONE faie_glm2.exe --serve load: prefill (368-token corpus prompt, TTFT), lane gate (16 solo chains,
then 5 and 16 at once, each must equal its solo chain), aggregate at N = 1/4/8/16 (128 tokens a lane) with per-lane
inter-token p50/p95, VRAM expert hit % (engine STATS over the aggregate runs), GPU energy (nvidia-smi power.draw of both
cards, sampled every 200 ms, integrated) -> tok/J. Serving window: serve_glm.ps1 restarts FAIE-GLM on :8312, one warm-up
request, then bench/faie_glm_served.py's 4 prompts x 400 through :8310 -> served decode, e2e, TTFT p50/p95, tok/J.
tok/J counts the two GPUs only (no CPU package power on this box's tools).
Row -> bench/runs/pi_rows.jsonl (+ printed). Serving is up again when it returns (also on failure).
"""
import json
import os
import queue
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = r"E:\ABU\FAIE2"
GLM = os.path.join(ROOT, "engine", "glm")
SERVE = os.path.join(ROOT, "serve", "serve_glm.ps1")
BASE = os.path.join(ROOT, "bench", "pi_chain_baseline.json")
ROWS = os.path.join(ROOT, "bench", "runs", "pi_rows.jsonl")
URL = "http://127.0.0.1:8310/v1/chat/completions"
SERVED_PROMPTS = [   # bench/faie_glm_served.py's
    "Explain how a bicycle stays upright while moving.",
    "Write a short Python function that checks whether a string is a palindrome, with one example.",
    "اشرح باختصار لماذا تتغير فصول السنة.",
    "Give three practical tips for a small business owner to improve cash flow.",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


class Power:
    """nvidia-smi power.draw of every card every 200 ms; energy(t0, t1) integrates the sum of the cards."""

    def __init__(self):
        self.s = []
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits",
                                   "-lms", "200"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        cur, tcur = {}, None
        for line in self.p.stdout:
            t = time.perf_counter()
            try:
                i, w = line.split(",")
                i, w = int(i), float(w)
            except ValueError:
                continue
            if i in cur:   # a new sample set starts
                self.s.append((tcur, sum(cur.values())))
                cur = {}
            if not cur:
                tcur = t
            cur[i] = w

    def energy(self, t0, t1):
        pts = [(t, w) for t, w in self.s if t0 <= t <= t1]
        if len(pts) < 2:
            return float("nan"), float("nan")
        mean_w = statistics.fmean(w for _, w in pts)
        return mean_w * (t1 - t0), mean_w

    def stop(self):
        self.p.kill()


def serve(stop):
    # Detached Windows children can inherit capture pipes and keep communicate() waiting after PowerShell exits.
    import tempfile
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out:
        result = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SERVE] + (["-Stop"] if stop else []),
                                stdout=out, stderr=out, text=True, timeout=960)
        out.seek(0)
        detail = out.read()
    if result.returncode:
        raise RuntimeError("FAIE lifecycle command failed: " + detail[-2000:])
    if stop:
        for _ in range(600):   # an engine with ~90 GB of locked pages takes minutes to exit
            if "faie_glm2.exe" not in subprocess.run(["tasklist"], capture_output=True, text=True).stdout:
                return
            time.sleep(1)
        raise SystemExit("faie_glm2.exe still running 10 min after serve -Stop")
    for _ in range(180):
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:8312/health", timeout=3)).get("status") == "ok":
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    raise SystemExit("serving did not come back: " + detail[-800:])


def chain_gate():
    r = subprocess.run([sys.executable, "-I", os.path.join(GLM, "gate_chains.py"), "run"], capture_output=True, text=True,
                       cwd=GLM, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError("chain harness failed: " + r.stderr[-2000:])
    got = [l.split("got", 1)[1].strip() for l in r.stdout.splitlines() if l.strip().startswith("got")]
    npass = sum(1 for l in r.stdout.splitlines() if l.startswith("PASS"))
    if len(got) != 5:
        raise RuntimeError(f"incomplete chain gate: {len(got)}/5 chains")
    if not os.path.exists(BASE):
        json.dump(got, open(BASE, "w"), indent=1)
        log("chain baseline written:", BASE)
    same = got == json.load(open(BASE))
    return {"chain_pass": npass, "chain_identical": same, "chain_got": got}


class Eng:
    def __init__(self, executable="faie_glm2.exe"):
        self.p = subprocess.Popen([os.path.join(GLM, executable), "--serve"], cwd=GLM, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        ready = False
        startup_log = []
        for line in self.p.stdout:
            startup_log.append(line.rstrip())
            if line.startswith("READY"):
                ready = True
                break
            if line.startswith("FAIL"):
                raise SystemExit(line)
        if not ready:
            raise RuntimeError(f"FAIE exited before READY (code {self.p.wait()}): " + " | ".join(startup_log[-8:]))
        self.q, self.stats = {}, queue.Queue()
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            t = time.perf_counter()
            f = line.split()
            if not f:
                continue
            if f[0] == "STATS":
                self.stats.put([float(x) for x in f[1:]])
            elif f[0] in ("T", "END", "ERR") and len(f) > 1 and f[1] in self.q:
                self.q[f[1]].put((t, f))
            elif f[0] == "FAIL":
                for q in self.q.values():
                    q.put((t, f))

        error = RuntimeError(f"FAIE exited while a request was pending (code {self.p.wait()})")
        for q in list(self.q.values()):
            q.put((time.perf_counter(), ["FAIL", str(error)]))
        self.stats.put(error)

    def send(self, s):
        with self.lock:
            self.p.stdin.write(s + "\n")
            self.p.stdin.flush()

    def stat(self):
        self.send("STATS")
        result = self.stats.get(timeout=60)
        if isinstance(result, Exception):
            raise result
        return result

    def run(self, reqs, gen):
        t0 = time.perf_counter()
        qs = []
        for rid, ids in reqs:
            self.q[rid] = queue.Queue()
            qs.append((rid, self.q[rid]))
            self.send(f"R {rid} {gen} - {','.join(map(str, ids))}")
        out = {}
        for rid, q in qs:
            toks, ts = [], []
            while True:
                t, f = q.get(timeout=1800)
                if f[0] == "T":
                    toks.append(int(f[2]))
                    ts.append(t)
                elif f[0] == "END":
                    out[rid] = {"toks": toks, "ts": ts, "t0": t0, "ttft_ms": float(f[4])}
                    break
                else:
                    raise RuntimeError(" ".join(f))
            del self.q[rid]
        return out, time.perf_counter() - t0


def corpus():
    L = [list(map(int, l.split(","))) for l in open(os.path.join(GLM, "route_corpus_20261103.txt")) if l.strip()]
    long_ = max(L, key=len)
    return long_, [x for x in L if len(x) <= 120][:16]


def engine_part(pw):
    r = {}
    p368, P = corpus()
    started = time.perf_counter()
    e = Eng()
    r["engine_startup_s"] = time.perf_counter() - started
    log("engine READY in", round(r["engine_startup_s"], 3), "seconds")
    try:
        refs = json.load(open(os.path.join(GLM, "gate_chains_ref.json"), encoding="utf-8"))
        got = []
        npass = 0
        for i, ref in enumerate(refs):
            o, _ = e.run([(f"gate{i}", ref["ids"])], 16)
            tokens = o[f"gate{i}"]["toks"]
            got.append(str(tokens))
            npass += tokens == ref["gen"]
        if len(got) != 5:
            raise RuntimeError("incomplete chain gate")
        if not os.path.exists(BASE):
            raise RuntimeError("missing approved chain baseline")
        r.update(chain_pass=npass, chain_identical=got == json.load(open(BASE)), chain_got=got)
        log("chains", npass, "reference matches; identical to FAIE baseline:", r["chain_identical"])
        if not r["chain_identical"]:
            raise RuntimeError("FAIE chain regression")
        e.run([("warm", P[0])], 16)
        tt = []
        for k in range(2):
            o, _ = e.run([(f"pre{k}", p368)], 1)
            tt.append(o[f"pre{k}"]["ttft_ms"])
        r["prefill_ttft_ms"] = statistics.median(tt)
        r["prefill_tps"] = len(p368) * 1000.0 / r["prefill_ttft_ms"]
        r["prefill_ms_per_tok"] = r["prefill_ttft_ms"] / len(p368)
        solo = {}
        for i, ids in enumerate(P):
            o, _ = e.run([(f"s{i}", ids)], 32)
            solo[i] = o[f"s{i}"]["toks"]
        ok = True
        for k in (5, 16):
            o, _ = e.run([(f"c{k}_{i}", P[i]) for i in range(k)], 32)
            same = sum(o[f"c{k}_{i}"]["toks"] == solo[i] for i in range(k))
            r[f"lanes_identical_{k}"] = f"{same}/{k}"
            ok = ok and same == k
        r["lanes_gate"] = ok
        log("prefill and lane gates", r)
        s0 = e.stat()
        for k in (1, 4, 8, 16):
            log("aggregate", k)
            o, wall = e.run([(f"b{k}_{i}", P[i % len(P)]) for i in range(k)], 128)
            t1 = time.perf_counter()
            ntok = sum(len(x["toks"]) for x in o.values())
            r[f"agg_{k}"] = ntok / wall
            itl = [(b - a) * 1e3 for x in o.values() for a, b in zip(x["ts"], x["ts"][1:])]
            r[f"itl_p50_{k}"], r[f"itl_p95_{k}"] = pct(itl, 50), pct(itl, 95)
            ttft = [x["ttft_ms"] for x in o.values()]
            r[f"ttft_p50_{k}"], r[f"ttft_p95_{k}"] = pct(ttft, 50), pct(ttft, 95)
            j, w = pw.energy(t1 - wall, t1)
            r[f"tokJ_{k}"], r[f"watts_{k}"] = ntok / j, w
        s1 = e.stat()
        h, m = s1[0] - s0[0], s1[1] - s0[1]
        r["vram_hit_pct"] = 100.0 * h / max(1.0, h + m)
        r["promotions"] = s1[2] - s0[2]
        r["cpu_busy_s"] = s1[3] - s0[3]
        r["slots"] = [int(s1[6]), int(s1[7])]
    finally:
        e.p.stdin.close()
        e.p.wait(timeout=180)
    return r


def post(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def served_part(pw):
    post({"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "Hello."}], "max_tokens": 32})
    dec_tok, dec_s, tok, wall_all, ttft = 0, 0.0, 0, 0.0, []
    t_start = time.perf_counter()
    for p in SERVED_PROMPTS:
        t0 = time.perf_counter()
        u = post({"model": "glm-5.3-flash", "messages": [{"role": "user", "content": p}], "max_tokens": 400})["usage"]
        wall_all += time.perf_counter() - t0
        n, f = u["completion_tokens"], u["faie"]
        tok += n
        ttft.append(f["ttft_ms"])
        if n > 1 and f["decode_tps"] > 0:
            dec_tok += n - 1
            dec_s += (n - 1) / f["decode_tps"]
    j, w = pw.energy(t_start, time.perf_counter())
    return {"served_decode": dec_tok / dec_s, "served_e2e": tok / wall_all, "served_ttft_p50_ms": pct(ttft, 50),
            "served_ttft_p95_ms": pct(ttft, 95), "served_tokJ": tok / j, "served_watts": w}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "row"
    inst = sys.argv[sys.argv.index("--install") + 1] if "--install" in sys.argv else None
    row = {"label": label, "time": time.strftime("%Y-%m-%d %H:%M"),
           "settings": {k: os.environ.get(k, "default") for k in ("G2_LOCK", "G2_PIN", "G2_THREADS", "G2_ZC", "G2_SLOTS", "G2_CACHE_GUARD", "G2_ADAPT")}}
    pw = Power()
    partial = os.path.join(ROOT, "bench", "runs", label + "_" + time.strftime("%Y%m%d_%H%M%S") + ".partial.json")
    try:
        log("stop serving")
        serve(True)
        if inst:
            cur = os.path.join(GLM, "faie_glm2.exe")
            shutil.copy2(cur, cur + ".bak_pi_" + label)
            shutil.copy2(os.path.join(GLM, inst), cur)
            log("installed", inst, "(previous exe -> faie_glm2.exe.bak_pi_" + label + ")")
            row["installed"] = inst
        log("engine: one load, chains, prefill, lane gate, aggregate")
        row.update(engine_part(pw))
    finally:
        # Keep expensive measurements even if service recovery fails. Partial rows are not ledger wins.
        with open(partial, "x", encoding="utf-8") as f:
            json.dump(row, f, indent=2)
        pw.stop()
        log("saved partial measurements", partial)
        log("restart serving")
        started = time.perf_counter()
        serve(False)
        row["service_startup_s"] = time.perf_counter() - started
    log("served bench")
    pw = Power()
    try:
        row.update(served_part(pw))
    finally:
        pw.stop()
    os.makedirs(os.path.dirname(ROWS), exist_ok=True)
    with open(ROWS, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    show = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "chain_got"}
    print(json.dumps(show, indent=1), flush=True)


if __name__ == "__main__":
    main()
