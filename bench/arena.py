"""ABUZ8 Arena v2: every brain on the same tests, through the same FAIE front door (:8310), measured twice.

  python bench/arena.py run   --model qwen3.8-27b-faie2 --name q27b --out bench/runs/arena_<stamp> [--lanes ...]
  python bench/arena.py judge bench/runs/arena_<stamp>     # GLM (sees pictures) judges every world screenshot
  python bench/arena.py board bench/runs/arena_<stamp>     # arena.json + arena.html, one row per brain

Lanes (greedy, temperature 0, thinking off, one request at a time; every lane runs --runs times, default 2):
  tools   Arena v1's 120 contamination-checked tool-choice tasks (12 tools, 10 each), first tool name in the answer
          (bench/arena_tools_v1.json, from E:\\ABU commit 1eec1aa). Same prompt and scoring as v1's 98.3 / 85.8 / 77.5.
  vision  12 pictures with one right answer each (count, read, color, side, direction, shape, day or night of a real
          render). A brain with no eyes scores 0 here and says so in the board.
  world   the Three.js world test (bench/threejs_world.py): rendered in headless Chromium, scored by the mechanical
          checks (bench/threejs_fixloop.problems) and later by the GLM judge (arena.py judge).
  speed   one fixed 400-token code answer: completion tokens / wall seconds (what an agent waits for).
The brain behind a model id is whatever the door routes it to; the board records the door's backend for each row,
so a llama.cpp backend (DeepSeek on :8314) is labelled as such, never as FAIE.
"""
import argparse
import base64
import json
import math
import pathlib
import re
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
URL = "http://127.0.0.1:8310/v1"
NO_THINK = {"thinking": False, "enable_thinking": False}


def chat(url, model, content, max_tokens, timeout=1800):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
            "max_tokens": max_tokens, "stream": False, "chat_template_kwargs": NO_THINK}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    wall = time.time() - t
    m = out["choices"][0]["message"]
    text = (m.get("content") or "") or (m.get("reasoning_content") or "")[-400:]
    return text, out, wall


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


# --------------------------------------------------------------------------------------------- tools
def lane_tools(url, model):
    d = json.loads((HERE / "arena_tools_v1.json").read_text(encoding="utf-8"))
    menu = "\n".join(f"- {k}: {v}" for k, v in d["tools"].items())
    right, misses, per = 0, [], {}
    t0 = time.time()
    for it in d["tasks"]:
        try:
            text, _, _ = chat(url, model, d["prompt"].format(menu=menu, task=it["task"]), 64)
        except Exception as e:  # a failed request is a miss, recorded
            text = f"[error {e}]"
        t = text.lower()
        hits = sorted((t.find(n), n) for n in d["tools"] if n in t)
        pick = hits[0][1] if hits else None
        ok = pick == it["tool"]
        right += ok
        per.setdefault(it["tool"], [0, 0])
        per[it["tool"]][0] += ok
        per[it["tool"]][1] += 1
        if not ok:
            misses.append({"task": it["task"], "want": it["tool"], "got": pick, "said": text[:80]})
    n = len(d["tasks"])
    return {"score": round(100 * right / n, 1), "correct": right, "n": n, "ci95": wilson(right, n),
            "seconds": round(time.time() - t0, 1), "per_tool": {k: f"{a}/{b}" for k, (a, b) in sorted(per.items())},
            "misses": misses}


# --------------------------------------------------------------------------------------------- vision
def make_vision_items(folder):
    """12 pictures with one right answer each, drawn the same way every time (fixed sizes, colors, positions)."""
    from PIL import Image, ImageDraw, ImageFont
    folder.mkdir(parents=True, exist_ok=True)
    big = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 120)
    mid = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 72)
    items = []

    def canvas(bg=(245, 245, 240)):
        im = Image.new("RGB", (640, 480), bg)
        return im, ImageDraw.Draw(im)

    def save(name, im, q, a):
        p = folder / f"{name}.png"
        im.save(p)
        items.append({"name": name, "png": str(p), "q": q, "a": a})

    im, d = canvas()   # 1 count red circles among blue squares
    for x, y in [(80, 90), (300, 70), (520, 120), (150, 330), (430, 360)]:
        d.ellipse([x - 40, y - 40, x + 40, y + 40], fill=(220, 30, 30))
    for x, y in [(220, 220), (380, 230), (560, 330), (60, 420)]:
        d.rectangle([x - 30, y - 30, x + 30, y + 30], fill=(30, 60, 220))
    save("count_red_circles", im, "How many red circles are in the picture? Answer with a number only.", "5")
    im, d = canvas()   # 2 read a word
    d.text((70, 170), "FALCON", font=big, fill=(20, 20, 20))
    save("read_word", im, "What word is written in the picture? Answer with the word only.", "falcon")
    im, d = canvas()   # 3 color of the big square
    d.rectangle([170, 90, 470, 390], fill=(40, 170, 60))
    save("square_color", im, "What color is the large square? Answer with one color word only.", "green")
    im, d = canvas()   # 4 which side is the star
    d.polygon([(500, 140), (523, 210), (597, 210), (537, 253), (560, 323), (500, 280), (440, 323), (463, 253),
               (403, 210), (477, 210)], fill=(240, 190, 0))
    save("star_side", im, "Is the yellow star on the left side or the right side of the picture? Answer left or right only.",
         "right")
    im, d = canvas()   # 5 arrow direction
    d.rectangle([290, 200, 350, 420], fill=(20, 20, 20))
    d.polygon([(220, 210), (420, 210), (320, 60)], fill=(20, 20, 20))
    save("arrow_direction", im, "Which way does the arrow point: up, down, left or right? Answer with one word only.", "up")
    im, d = canvas()   # 6 shape in the middle
    d.polygon([(320, 90), (470, 380), (170, 380)], fill=(150, 40, 170))
    save("center_shape", im, "What shape is in the middle of the picture: circle, square or triangle? Answer with one word only.",
         "triangle")
    im, d = canvas()   # 7 bigger number
    d.text((60, 180), "38", font=big, fill=(20, 20, 20))
    d.text((390, 180), "83", font=big, fill=(20, 20, 20))
    save("bigger_number", im, "Two numbers are written in the picture. Which is bigger? Answer with that number only.", "83")
    im, d = canvas((30, 110, 50))   # 8 a sign
    d.rectangle([80, 120, 560, 360], fill=(20, 120, 60), outline=(255, 255, 255), width=8)
    d.text((140, 190), "EXIT 42", font=mid, fill=(255, 255, 255))
    save("exit_sign", im, "What number is on the exit sign? Answer with the number only.", "42")
    im, d = canvas()   # 9 count horizontal bars
    for i in range(7):
        d.rectangle([120, 50 + i * 58, 520, 80 + i * 58], fill=(60, 60, 60))
    save("count_bars", im, "How many horizontal bars are in the picture? Answer with a number only.", "7")
    im, d = canvas((15, 15, 25))   # 10 color of text on dark background
    d.text((110, 170), "HELLO", font=big, fill=(240, 120, 0))
    save("text_color", im, "What color is the word in the picture? Answer with one color word only.", "orange")
    for name, png, ans in (("render_day", "glma_r1_6s.png", "day"), ("render_night", "glma_r0_6s.png", "night")):
        src = HERE / "runs" / "threejs_fix_20261108" / png   # real renders from the 11-08 fix loop (brightness 115.9 / 20.7)
        if src.exists():
            im = Image.open(src).convert("RGB")
            save(name, im, "This is a screenshot of a 3D world. Is it day or night in the scene? Answer day or night only.", ans)
    return items


def lane_vision(url, model, folder):
    items = make_vision_items(folder / "vision_items")
    right, rows, t0 = 0, [], time.time()
    for it in items:
        b64 = base64.b64encode(pathlib.Path(it["png"]).read_bytes()).decode()
        content = [{"type": "text", "text": it["q"]},
                   {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
        try:
            text, _, wall = chat(url, model, content, 32)
        except Exception as e:
            text, wall = f"[error {e}]", 0.0
        words = re.findall(r"[a-z0-9]+", text.lower())
        ok = bool(words) and (words[0] == it["a"] or (len(words) <= 4 and it["a"] in words))
        right += ok
        rows.append({"item": it["name"], "want": it["a"], "said": text[:60], "ok": ok, "seconds": round(wall, 1)})
    n = len(items)
    return {"score": round(100 * right / n, 1), "correct": right, "n": n, "ci95": wilson(right, n),
            "seconds": round(time.time() - t0, 1), "items": rows}


# --------------------------------------------------------------------------------------------- world
def lane_world(url, model, folder, tag, max_tokens):
    import threejs_render as R
    import threejs_world as W
    from playwright.sync_api import sync_playwright
    from threejs_fixloop import problems
    out, wall = W.ask(url, model, max_tokens)
    ch = out["choices"][0]
    text = ch["message"].get("content") or ""
    page = folder / f"{tag}_world.html"
    page.write_text(W.extract_html(text), encoding="utf-8")
    toks = out.get("usage", {}).get("completion_tokens", 0)
    with sync_playwright() as p:
        b = R.launch(p)
        r = R.render(page, b)
        b.close()
    probs = problems(r, ch.get("finish_reason"))
    return {"mechanical_pass": not probs, "problems": probs, "trees": (r.get("world") or {}).get("trees"),
            "js_errors": len(r.get("errors", [])), "tokens": toks, "seconds": round(wall, 1),
            "tok_s": round(toks / wall, 1) if wall else 0, "finish": ch.get("finish_reason"), "page": page.name,
            "shot": f"{tag}_world_6s.png"}


# --------------------------------------------------------------------------------------------- speed
SPEED_PROMPT = ("Write a Python module with a function merge_intervals(intervals) that merges overlapping intervals, "
                "a function that parses 'a-b,c-d' strings into intervals, and five unit tests with unittest. "
                "Code only.")


def lane_speed(url, model):
    text, out, wall = chat(url, model, SPEED_PROMPT, 400)
    toks = out.get("usage", {}).get("completion_tokens", 0)
    return {"tokens": toks, "seconds": round(wall, 2), "tok_s": round(toks / wall, 1) if wall else 0}


# --------------------------------------------------------------------------------------------- run / judge / board
def backend_of(url, model):
    try:
        with urllib.request.urlopen(url.replace("/v1", "") + "/health", timeout=5) as r:
            h = json.loads(r.read())
        for name, b in h.get("backends", {}).items():
            if model in b.get("models", []):
                return name
    except Exception:
        pass
    return "?"


def cmd_run(a):
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    lanes = a.lanes.split(",")
    rec = {"name": a.name, "model": a.model, "backend": backend_of(a.url, a.model), "started": time.strftime("%Y-%m-%d %H:%M"),
           "runs": {}}
    for k in range(1, a.runs + 1):
        run = {}
        for lane in lanes:
            t = time.time()
            try:
                if lane == "tools":
                    run[lane] = lane_tools(a.url, a.model)
                elif lane == "vision":
                    run[lane] = lane_vision(a.url, a.model, folder)
                elif lane == "world":
                    run[lane] = lane_world(a.url, a.model, folder, f"{a.name}_run{k}", a.world_max_tokens)
                elif lane == "speed":
                    run[lane] = lane_speed(a.url, a.model)
            except Exception as e:
                run[lane] = {"error": f"{type(e).__name__}: {e}"[:300]}
            v = run[lane]
            brief = v.get("error") or (f"{v['score']} ({v['correct']}/{v['n']})" if "score" in v else
                                       f"{v.get('tok_s')} tok/s" if lane == "speed" else
                                       f"pass={v.get('mechanical_pass')} trees={v.get('trees')} {v.get('tok_s')} tok/s")
            print(f"{a.name} run {k} {lane:6s}: {brief}  [{time.time() - t:.0f} s]", flush=True)
        rec["runs"][str(k)] = run
        (folder / f"{a.name}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("wrote", folder / f"{a.name}.json")


def cmd_judge(a):
    from threejs_judge import judge
    folder = pathlib.Path(a.folder)
    for f in sorted(folder.glob("*.json")):
        if f.name in ("arena.json",):
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        for k, run in rec.get("runs", {}).items():
            w = run.get("world")
            if not w or "shot" not in w:
                continue
            png = folder / w["shot"]
            if png.exists() and "judge" not in w:
                w["judge"] = judge(a.url, a.judge_model, png)
                print(f"{rec['name']} run {k}: {w['judge'].get('verdict')} {w['judge'].get('problem', '')[:100]}", flush=True)
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8")


def cmd_board(a):
    folder = pathlib.Path(a.folder)
    rows = []
    for f in sorted(folder.glob("*.json")):
        if f.name == "arena.json":
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        runs = list(rec.get("runs", {}).values())

        def pair(lane, key):
            return [r.get(lane, {}).get(key) for r in runs]
        rows.append({"name": rec["name"], "model": rec["model"], "backend": rec.get("backend"),
                     "tools": pair("tools", "score"), "vision": pair("vision", "score"),
                     "world_pass": pair("world", "mechanical_pass"),
                     "world_judge": [((r.get("world") or {}).get("judge") or {}).get("verdict") for r in runs],
                     "speed_tok_s": pair("speed", "tok_s")})
    (folder / "arena.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    def cell(v):
        return " / ".join("—" if x is None else str(x) for x in v)
    body = "".join(f"<tr><td>{r['name']}</td><td>{r['model']}</td><td>{r['backend']}</td><td>{cell(r['tools'])}</td>"
                   f"<td>{cell(r['vision'])}</td><td>{cell(r['world_pass'])}</td><td>{cell(r['world_judge'])}</td>"
                   f"<td>{cell(r['speed_tok_s'])}</td></tr>" for r in rows)
    html = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ABUZ8 Arena v2</title><style>
:root{{--bg:#0a1628;--panel:#070f1e;--ink:#EDE6D6;--muted:#9aa7bd;--gold:#C8A55C;--line:#1d2a44}}
@media (prefers-color-scheme: light){{:root:not([data-theme="dark"]){{--bg:#f6f3ec;--panel:#fff;--ink:#1c1a16;--muted:#5d6472;--gold:#8a6a22;--line:#ddd6c6}}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px}}
h1{{color:var(--gold);font-size:22px;margin:0 0 4px}} p{{color:var(--muted);margin:0 0 16px}}
.wrap{{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:10px}}
table{{border-collapse:collapse;width:100%;min-width:760px}} th,td{{padding:9px 12px;border-bottom:1px solid var(--line);text-align:left}}
th{{color:var(--gold);font-weight:600}}</style>
<h1>ABUZ8 Arena v2</h1><p>Same tests, same door (:8310), greedy, thinking off. Each cell: run 1 / run 2.
Tools: 120 tasks (%). Vision: 12 pictures (%). World: mechanical pass, then the GLM judge's verdict. Speed: tok/s.</p>
<div class="wrap"><table><tr><th>Brain</th><th>Model id</th><th>Backend</th><th>Tools %</th><th>Vision %</th>
<th>World pass</th><th>World judge</th><th>Speed tok/s</th></tr>{body}</table></div>"""
    (folder / "arena.html").write_text(html, encoding="utf-8")
    print("wrote", folder / "arena.json", folder / "arena.html")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--url", default=URL)
    r.add_argument("--lanes", default="tools,vision,speed,world")
    r.add_argument("--runs", type=int, default=2)
    r.add_argument("--world-max-tokens", type=int, default=8192)
    j = sub.add_parser("judge")
    j.add_argument("folder")
    j.add_argument("--url", default=URL)
    j.add_argument("--judge-model", default="glm-5.3-flash")
    b = sub.add_parser("board")
    b.add_argument("folder")
    a = ap.parse_args()
    {"run": cmd_run, "judge": cmd_judge, "board": cmd_board}[a.cmd](a)


if __name__ == "__main__":
    main()
