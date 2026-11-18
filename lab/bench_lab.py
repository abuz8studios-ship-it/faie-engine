r"""FAIE Bench Lab: standard suites + speed + local Elo against any OpenAI-compatible endpoint (default the FAIE front
door :8310). Every number in the leaderboard is one that this script measured; nothing is copied from model cards.

  python lab\bench_lab.py run   --model qwen3.8-27b-faie2 [--suites gsm8k,mmlu_pro,humaneval,mbpp,ifeval,aime,speed]
                                [--n 50] [--base-url http://127.0.0.1:8310/v1] [--label NAME] [--workers 1]
  python lab\bench_lab.py elo   --models A,B[,C] --judge J [--prompts 12] [--base-url ...] [--judge-url ...]
                                (a model may be given as name=URL to point it at its own endpoint)
  python lab\bench_lab.py board [--json]
  python lab\bench_lab.py suites

Guard: through :8310 a model that is not the one loaded makes the selector switch the GPUs (unloading whatever
agents are using). The run refuses that unless --allow-switch is given.
Storage: lab\leaderboard.sqlite (tables runs, items, elo_matches) + lab\leaderboard.json (export, rewritten each run).
Per-run details: lab\runs\<stamp>_<label>\<suite>.json (every item, the model's answer tail and the verdict).
"""
import argparse, concurrent.futures as cf, json, math, os, pathlib, re, sqlite3, subprocess, sys, tempfile, threading
import time, urllib.request, urllib.error

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
DB = HERE / "leaderboard.sqlite"
RUNS = HERE / "runs"
DOOR = "http://127.0.0.1:8310/v1"
SELECTOR = "http://127.0.0.1:8350/health"
NO_THINK = {"thinking": False, "enable_thinking": False}
SUITES = {
    "gsm8k":     dict(metric="accuracy", n=100, max_tokens=768, about="GSM8K test (openai/gsm8k), first N, greedy, '#### <n>' answer"),
    "mmlu_pro":  dict(metric="accuracy", n=140, max_tokens=512, about="MMLU-Pro (TIGER-Lab) fixed 280-item subset, 20/category, 10 options, round-robin over categories"),
    "humaneval": dict(metric="pass@1",   n=164, max_tokens=768, about="HumanEval (openai), greedy pass@1, run against the official tests"),
    "mbpp":      dict(metric="pass@1",   n=100, max_tokens=512, about="MBPP sanitized test (google), greedy pass@1, run against the listed asserts"),
    "ifeval":    dict(metric="prompt_strict", n=100, max_tokens=1024, about="IFEval (google), lm-eval's official instruction checkers, strict"),
    "aime":      dict(metric="accuracy", n=30,  max_tokens=4096, about="AIME 2024 + 2025 (HuggingFaceH4, MathArena), integer answer"),
    "speed":     dict(metric="tok/s",    n=0,   max_tokens=256, about="single-stream decode tok/s, TTFT, prefill tok/s (~2k-token prompt), lanes 1/4/8 aggregate"),
}


# ------------------------------------------------------------------------------------------------ http
def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def chat(base, model, content, max_tokens, think=False, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "stream": False}
    if not think:
        body["chat_template_kwargs"] = NO_THINK
    t = time.time()
    out = post(base.rstrip("/") + "/chat/completions", body)
    m = out["choices"][0]["message"]
    text = m.get("content") or ""
    if not text.strip():
        text = m.get("reasoning_content") or ""
    u = out.get("usage") or {}
    return text, time.time() - t, int(u.get("completion_tokens") or 0)


def guard(base, model, allow_switch):
    if ":8310" not in base:
        return "direct endpoint"
    try:
        h = get(SELECTOR, 5)
    except Exception:
        return "selector unreachable; door routes as configured"
    loaded = {m["id"] for m in h.get("models", []) if m.get("loaded")}
    known = {m["id"] for m in h.get("models", [])}
    if model in known and model not in loaded and not allow_switch:
        sys.exit(f"REFUSED: {model} is not loaded (active: {h.get('active_model')}). Asking for it through :8310 makes the "
                 f"selector unload the active model that agents use. Re-run with --allow-switch in a quiet window.")
    return f"selector active={h.get('active_model')}"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def load(name, n):
    rows = [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if name == "mmlu_pro":  # round-robin over categories so a small N still covers all 14
        by = {}
        for r in rows:
            by.setdefault(r["category"], []).append(r)
        cats = sorted(by); rows = [by[c][i] for i in range(20) for c in cats if i < len(by[c])]
    return rows[:n] if n else rows


# ------------------------------------------------------------------------------------------------ scorers
def last_num(s):
    s = s.replace(",", "").replace("$", "")
    m = re.findall(r"####\s*(-?\d+(?:\.\d+)?)", s) or re.findall(r"[Aa]nswer\s*[:is]*\s*\**\s*(-?\d+(?:\.\d+)?)", s) \
        or re.findall(r"\\boxed\{\s*(-?\d+(?:\.\d+)?)", s) or re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = m[-1]
    return v[:-2] if v.endswith(".0") else (v.rstrip("0").rstrip(".") if "." in v else v)


def code_block(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.S)  # unterminated (hit max_tokens)
    return m.group(1) if m else text


def run_py(src, timeout=15):
    # model-written code runs in a separate isolated interpreter, in a temp dir, with a wall-clock limit
    with tempfile.TemporaryDirectory(prefix="faie-lab-exec-") as d:
        p = pathlib.Path(d) / "t.py"; p.write_text(src, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(p)], cwd=d, capture_output=True, text=True, timeout=timeout)
            return r.returncode == 0, (r.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def item_gsm8k(base, model, ex, cfg):
    text, wall, ntok = chat(base, model, ex["question"] + '\nReason briefly, then end with "#### <number>".', cfg["max_tokens"])
    pred = last_num(text)
    return dict(id=ex["id"], ok=pred is not None and pred == str(ex["answer"]), pred=pred, ref=ex["answer"], tokens=ntok, tail=text[-200:])


LET = "ABCDEFGHIJ"


def item_mmlu_pro(base, model, ex, cfg):
    opts = "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(ex["options"]))
    q = f"{ex['question']}\n\n{opts}\n\nThink briefly, then end with 'Answer: X' where X is the letter of the correct option."
    text, wall, ntok = chat(base, model, q, cfg["max_tokens"])
    m = re.findall(r"[Aa]nswer\s*(?:is)?\s*[:：]?\s*\(?\**([A-J])\b", text) or re.findall(r"\b([A-J])\b", text[-40:])
    pred = m[-1] if m else None
    return dict(id=ex["id"], category=ex["category"], ok=pred == ex["answer"], pred=pred, ref=ex["answer"], tokens=ntok, tail=text[-200:])


def item_humaneval(base, model, ex, cfg):
    q = ("Complete this Python function. Reply with the complete function (signature included) in one ```python block.\n\n"
         + ex["prompt"])
    text, wall, ntok = chat(base, model, q, cfg["max_tokens"])
    code = code_block(text)
    if f"def {ex['entry_point']}" not in code:
        code = ex["prompt"] + code
    head = "\n".join(l for l in ex["prompt"].splitlines() if l.startswith(("import ", "from ")))
    ok, err = run_py(head + "\n" + code + "\n\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n")
    return dict(id=ex["id"], ok=ok, err=err, tokens=ntok, tail=text[-200:])


def item_mbpp(base, model, ex, cfg):
    q = (f"{ex['prompt']}\nYour code should pass these tests:\n" + "\n".join(ex["tests"])
         + "\nReply with the Python code only, in one ```python block.")
    text, wall, ntok = chat(base, model, q, cfg["max_tokens"])
    code = code_block(text)
    ok, err = run_py("\n".join(ex.get("imports") or []) + "\n" + code + "\n\n" + "\n".join(ex["tests"]) + "\n")
    return dict(id=ex["id"], ok=ok, err=err, tokens=ntok, tail=text[-200:])


_IF = None


def item_ifeval(base, model, ex, cfg):
    global _IF
    if _IF is None:
        from lm_eval.tasks.ifeval import instructions_registry
        _IF = instructions_registry.INSTRUCTION_DICT
    text, wall, ntok = chat(base, model, ex["prompt"], cfg["max_tokens"])
    follow = []
    for iid, kw in zip(ex["instruction_id_list"], ex["kwargs"]):
        inst = _IF[iid](iid)
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        inst.build_description(**kw)
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=ex["prompt"])
        follow.append(bool(text.strip()) and bool(inst.check_following(text)))
    return dict(id=ex["id"], ok=all(follow), inst=follow, tokens=ntok, tail=text[-200:])


def item_aime(base, model, ex, cfg):
    text, wall, ntok = chat(base, model, ex["question"] + "\nSolve it, then end with 'Answer: <integer>'.", cfg["max_tokens"])
    pred = last_num(text)
    try:
        ok = pred is not None and int(float(pred)) == int(ex["answer"])
    except ValueError:
        ok = False
    return dict(id=ex["id"], ok=ok, pred=pred, ref=ex["answer"], tokens=ntok, tail=text[-200:])


# ------------------------------------------------------------------------------------------------ speed
def stream_once(base, model, content, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": NO_THINK,
            "ignore_eos": True, "cache_prompt": False}  # cache_prompt off: a cached prompt would fake prefill speed
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; chunks = 0; usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                dl = ch.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content"):
                    now = time.perf_counter(); first = first or now; last = now; chunks += 1
    n = int(usage.get("completion_tokens") or chunks)
    ptok = int(usage.get("prompt_tokens") or 0)
    ttft = (first - t0) if first else None
    wall = time.perf_counter() - t0
    streamed = chunks > 2 and first and last and last > first
    dec = (n - 1) / (last - first) if streamed and n > 1 else None
    if not streamed:  # server sent the whole reply at once: no real TTFT, report end-to-end rate instead
        ttft = None
        dec = n / wall if wall > 0 else None
    return dict(ttft_s=ttft, decode_tps=dec, completion_tokens=n, prompt_tokens=ptok, wall_s=wall, streamed=bool(streamed),
                rate_kind="decode" if streamed else "end-to-end (server does not stream)",
                token_count_source="usage" if usage.get("completion_tokens") else "stream chunks")


def suite_speed(base, model, cfg, args):
    res = {}
    stream_once(base, model, "Say hi.", 8)  # warm-up
    s = [stream_once(base, model, "Write a Python function that parses an ISO-8601 date and explain it.", cfg["max_tokens"]) for _ in range(2)]
    res["single"] = s
    res["single_decode_tps"] = round(sum(x["decode_tps"] or 0 for x in s) / len(s), 2)
    tt = [x["ttft_s"] for x in s if x["ttft_s"] is not None]
    res["ttft_short_s"] = round(sum(tt) / len(tt), 3) if tt else None
    res["rate_kind"] = s[0]["rate_kind"]
    long_prompt = (f"[run {time.time_ns()}] Summarize the following log in one sentence.\n" + "\n".join(
        f"2026-11-18 03:{i % 60:02d}:{(i * 7) % 60:02d} worker[{i % 9}] step={i} loss={1 / (i + 1):.5f} ok" for i in range(args.prefill_lines)))
    p = stream_once(base, model, long_prompt, 16)
    res["prefill"] = p
    res["prefill_tps"] = round(p["prompt_tokens"] / p["ttft_s"], 1) if p["prompt_tokens"] and p["ttft_s"] else None  # None when not streamed
    lanes = {}
    for k in [int(x) for x in args.lanes.split(",") if x]:
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(k) as ex:
            outs = list(ex.map(lambda i: stream_once(base, model, f"Write a short story about lane {i}.", cfg["max_tokens"]), range(k)))
        wall = time.perf_counter() - t0
        lanes[str(k)] = dict(aggregate_tps=round(sum(o["completion_tokens"] for o in outs) / wall, 2), wall_s=round(wall, 2),
                             per_lane_decode_tps=[round(o["decode_tps"] or 0, 1) for o in outs])
    res["lanes"] = lanes
    res["note"] = ("decode tok/s = (completion_tokens-1)/(last chunk - first chunk); lanes aggregate includes prefill and is "
                   "wall-clock; ignore_eos requested so lengths are equal where the server honours it")
    return res


ITEM = dict(gsm8k=item_gsm8k, mmlu_pro=item_mmlu_pro, humaneval=item_humaneval, mbpp=item_mbpp, ifeval=item_ifeval, aime=item_aime)


# ------------------------------------------------------------------------------------------------ db
def db():
    c = sqlite3.connect(DB, timeout=120)  # several runs write at once
    c.executescript("""
    create table if not exists runs(id integer primary key, ts text, model text, label text, base_url text, route text,
        suite text, n integer, correct integer, score real, metric text, ci_lo real, ci_hi real, wall_s real,
        gen_tokens integer, details text, extra text);
    create table if not exists elo_matches(id integer primary key, ts text, prompt_id text, a text, b text, winner text,
        judge text, verdict_ab text, verdict_ba text);
    """)
    return c


def export():
    c = db()
    rows = [dict(zip([d[0] for d in c.execute("select * from runs").description], r))
            for r in c.execute("select * from runs order by id")]
    best = {}
    for r in rows:  # latest measured row per (label, suite)
        best.setdefault(r["label"], {})[r["suite"]] = r
    board = []
    for label, suites in best.items():
        row = {"label": label, "model": next(iter(suites.values()))["model"], "route": next(iter(suites.values()))["route"]}
        for s, r in suites.items():
            if s == "speed":
                x = json.loads(r["extra"] or "{}")
                row["speed"] = dict(single_decode_tps=x.get("single_decode_tps"), ttft_s=x.get("ttft_short_s"),
                                    prefill_tps=x.get("prefill_tps"), lanes={k: v["aggregate_tps"] for k, v in (x.get("lanes") or {}).items()})
            else:
                row[s] = dict(score=r["score"], n=r["n"], correct=r["correct"], metric=r["metric"], ci=[r["ci_lo"], r["ci_hi"]], ts=r["ts"])
        board.append(row)
    elo, games = elo_table(c)
    for row in board:
        if row["label"] in elo:
            row["elo"] = dict(rating=round(elo[row["label"]]), games=games[row["label"]])
    out = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), suites={k: v["about"] for k, v in SUITES.items()},
               board=board, elo=[dict(label=k, rating=round(v), games=games[k]) for k, v in sorted(elo.items(), key=lambda x: -x[1])],
               runs=rows[-200:])
    (HERE / "leaderboard.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def elo_table(c, k=16):
    r, g = {}, {}
    for a, b, w in c.execute("select a, b, winner from elo_matches order by id"):
        for x in (a, b):
            r.setdefault(x, 1000.0); g.setdefault(x, 0)
        ea = 1 / (1 + 10 ** ((r[b] - r[a]) / 400)); sa = 1.0 if w == a else 0.0 if w == b else 0.5
        r[a] += k * (sa - ea); r[b] -= k * (sa - ea); g[a] += 1; g[b] += 1
    return r, g


# ------------------------------------------------------------------------------------------------ commands
def cmd_run(args):
    base = args.base_url; route = guard(base, args.model, args.allow_switch)
    if args.route:
        route = f"{args.route} ({route})"
    label = args.label or args.model
    stamp = time.strftime("%Y%m%d_%H%M%S")
    outdir = RUNS / f"{stamp}_{re.sub(r'[^A-Za-z0-9._-]+', '_', label)}"; outdir.mkdir(parents=True, exist_ok=True)
    c = db()
    for suite in [s for s in args.suites.split(",") if s]:
        cfg = dict(SUITES[suite]); n = args.n if args.n is not None else cfg["n"]
        if args.max_tokens:
            cfg["max_tokens"] = args.max_tokens
        t0 = time.time(); print(f"== {label} {suite} n={n} via {base} ({route})", flush=True)
        if suite == "speed":
            res = suite_speed(base, args.model, cfg, args)
            wall = time.time() - t0
            c.execute("insert into runs(ts,model,label,base_url,route,suite,n,correct,score,metric,ci_lo,ci_hi,wall_s,gen_tokens,details,extra)"
                      " values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (time.strftime("%Y-%m-%d %H:%M:%S"), args.model, label, base, route, suite, 0, None, res["single_decode_tps"],
                       "tok/s", None, None, round(wall, 1), None, str(outdir / "speed.json"), json.dumps(res)))
            (outdir / "speed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(f"   single {res['single_decode_tps']} tok/s, ttft {res['ttft_short_s']} s, prefill {res['prefill_tps']} tok/s, "
                  f"lanes {({k: v['aggregate_tps'] for k, v in res['lanes'].items()})}", flush=True)
        else:
            items = load(suite, n); done = []; lock = threading.Lock()
            def one(ex):
                try:
                    r = ITEM[suite](base, args.model, ex, cfg)
                except Exception as e:
                    r = dict(id=ex.get("id"), ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
                with lock:
                    done.append(r); k = sum(x["ok"] for x in done)
                    print(f"   {len(done):4d}/{len(items)} ok={r['ok']}  running {k}/{len(done)}", flush=True)
                return r
            with cf.ThreadPoolExecutor(args.workers) as ex:
                results = list(ex.map(one, items))
            k = sum(r["ok"] for r in results); errs = sum(1 for r in results if "error" in r)
            wall = time.time() - t0; lo, hi = wilson(k, len(results))
            extra = {"errors": errs, "max_tokens": cfg["max_tokens"], "workers": args.workers}
            if suite == "ifeval":
                inst = [b for r in results for b in r.get("inst", [])]
                extra["inst_strict"] = round(sum(inst) / len(inst), 4) if inst else None
            (outdir / f"{suite}.json").write_text(json.dumps(dict(suite=suite, about=cfg["about"], model=args.model, label=label,
                                                  base_url=base, correct=k, n=len(results), extra=extra, items=results), indent=1), encoding="utf-8")
            c.execute("insert into runs(ts,model,label,base_url,route,suite,n,correct,score,metric,ci_lo,ci_hi,wall_s,gen_tokens,details,extra)"
                      " values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (time.strftime("%Y-%m-%d %H:%M:%S"), args.model, label, base, route, suite, len(results), k,
                       round(k / len(results), 4) if results else None, cfg["metric"], lo, hi, round(wall, 1),
                       sum(r.get("tokens", 0) for r in results), str(outdir / f"{suite}.json"), json.dumps(extra)))
            print(f"   {suite}: {k}/{len(results)} = {k / max(1, len(results)):.3f}  (95% CI {lo}-{hi}, {errs} errors, {wall:.0f} s)", flush=True)
        c.commit()
    export(); print("leaderboard:", HERE / "leaderboard.json")


ELO_PROMPTS = HERE / "data" / "elo_prompts.json"


def cmd_elo(args):
    prompts = json.loads(ELO_PROMPTS.read_text(encoding="utf-8"))[: args.prompts]
    models = []
    for m in args.models.split(","):
        name, _, url = m.partition("=")
        models.append((name, url or args.base_url))
    for name, url in models + [(args.judge, args.judge_url or args.base_url)]:
        guard(url, name, args.allow_switch)
    c = db(); ans = {}
    for name, url in models:
        for p in prompts:
            ans[(name, p["id"])] = chat(url, name, p["prompt"], args.max_tokens)[0]
    jurl = args.judge_url or args.base_url
    def judge(p, x, y):
        q = (f"You are judging two answers to the same request. Pick the more helpful, correct and well-written answer.\n\n"
             f"[Request]\n{p['prompt']}\n\n[Answer A]\n{x}\n\n[Answer B]\n{y}\n\nReply with exactly one word: A, B or TIE.")
        t = chat(jurl, args.judge, q, 8)[0].strip().upper()
        return "A" if t.startswith("A") else "B" if t.startswith("B") else "TIE"
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b = models[i][0], models[j][0]
            for p in prompts:
                v1 = judge(p, ans[(a, p["id"])], ans[(b, p["id"])])   # a shown first
                v2 = judge(p, ans[(b, p["id"])], ans[(a, p["id"])])   # b shown first (cancels position bias)
                w = a if (v1, v2) == ("A", "B") else b if (v1, v2) == ("B", "A") else "tie"
                c.execute("insert into elo_matches(ts,prompt_id,a,b,winner,judge,verdict_ab,verdict_ba) values(?,?,?,?,?,?,?,?)",
                          (time.strftime("%Y-%m-%d %H:%M:%S"), p["id"], a, b, w, args.judge, v1, v2))
                print(f"   {p['id']}: {a} vs {b} -> {w}  ({v1}/{v2})", flush=True)
            c.commit()
    out = export()
    for e in out["elo"]:
        print(f"   ELO {e['label']}: {e['rating']} ({e['games']} games)")


def cmd_board(args):
    out = export()
    if args.json:
        print(json.dumps(out["board"], indent=1)); return
    cols = ["gsm8k", "mmlu_pro", "humaneval", "mbpp", "ifeval", "aime"]
    print(f"{'label':40s} " + " ".join(f"{c:>10s}" for c in cols) + f" {'tok/s':>8s} {'elo':>6s}")
    for r in out["board"]:
        cells = [f"{r[c]['score'] * 100:6.1f}/{r[c]['n']:<3d}" if c in r else f"{'-':>10s}" for c in cols]
        sp = r.get("speed", {}).get("single_decode_tps"); el = r.get("elo", {}).get("rating")
        print(f"{r['label'][:40]:40s} " + " ".join(cells) + f" {sp if sp else '-':>8} {el if el else '-':>6}")


def cmd_ingest(args):
    """Record suite results that were measured and saved to lab\runs\ but never reached the DB (e.g. a locked DB)."""
    c = db(); have = {r[0] for r in c.execute("select details from runs")}; added = 0
    for f in sorted(RUNS.glob("*/*.json")):
        if f.name == "speed.json" or str(f) in have:
            continue
        j = json.loads(f.read_text(encoding="utf-8")); items = j["items"]; k = sum(i["ok"] for i in items); lo, hi = wilson(k, len(items))
        c.execute("insert into runs(ts,model,label,base_url,route,suite,n,correct,score,metric,ci_lo,ci_hi,wall_s,gen_tokens,details,extra)"
                  " values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime)), j["model"], j["label"], j["base_url"],
                   "ingested from " + f.parent.name, j["suite"], len(items), k, round(k / len(items), 4) if items else None,
                   SUITES[j["suite"]]["metric"], lo, hi, None, sum(i.get("tokens", 0) for i in items), str(f), json.dumps(j.get("extra", {}))))
        added += 1; print("ingested", f)
    c.commit(); export(); print("added", added)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--base-url", default=DOOR)
    r.add_argument("--suites", default="gsm8k,mmlu_pro,humaneval,mbpp,ifeval,aime,speed"); r.add_argument("--n", type=int)
    r.add_argument("--label"); r.add_argument("--workers", type=int, default=1); r.add_argument("--max-tokens", type=int)
    r.add_argument("--lanes", default="1,4,8"); r.add_argument("--route", help="engine label stored with the row, e.g. 'FAIE dense worker CPU'"); r.add_argument("--allow-switch", action="store_true")
    r.add_argument("--prefill-lines", type=int, default=50, help="~30 tokens each; 50 = ~1.5k-token prompt (fits a 2k slot), 500 = ~15k")
    e = sp.add_parser("elo"); e.add_argument("--models", required=True); e.add_argument("--judge", required=True)
    e.add_argument("--base-url", default=DOOR); e.add_argument("--judge-url"); e.add_argument("--prompts", type=int, default=12)
    e.add_argument("--max-tokens", type=int, default=400); e.add_argument("--allow-switch", action="store_true")
    b = sp.add_parser("board"); b.add_argument("--json", action="store_true")
    sp.add_parser("suites"); sp.add_parser("ingest")
    args = ap.parse_args()
    if args.cmd == "suites":
        for k, v in SUITES.items():
            print(f"{k:10s} default n={v['n']:<4d} {v['about']}")
        return
    dict(run=cmd_run, elo=cmd_elo, board=cmd_board, ingest=cmd_ingest)[args.cmd](args)


if __name__ == "__main__":
    main()
