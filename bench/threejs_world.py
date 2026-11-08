"""Same-prompt Three.js world test: one brain writes a small playable 3D world as a single HTML file.

  python bench/threejs_world.py --model glm-5.3-flash --name glm --out bench/runs/threejs_<stamp> --runs 2

Greedy (temperature 0), thinking off, one request at a time, through the front door (:8310). Saves per run:
<name>_run<n>.html (the page the brain wrote), <name>_run<n>.json (raw answer, tokens, time). Render and score with
bench/threejs_render.py. The brain is told to load Three.js 0.169.0 from jsdelivr; the renderer serves those URLs from a
local copy, so the test needs no network.
"""
import argparse
import json
import pathlib
import re
import time
import urllib.request

PROMPT = """Build a small living 3D world as ONE self-contained HTML file using Three.js.

Load Three.js only with this import map (exact URLs, no other libraries):
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.169.0/examples/jsm/"}}</script>

The world must have:
1. Rolling terrain made from a subdivided plane displaced by a smooth noise or sine function, colored by height (sand, grass, rock, snow).
2. A water plane at a fixed height with a slightly transparent blue material.
3. At least 200 trees placed on the terrain above the water using InstancedMesh (trunk + crown).
4. A sun (DirectionalLight with shadows) that moves across the sky in a 60-second day/night cycle; sky color and fog change with it.
5. A player character (a simple capsule or box figure) that walks on the terrain surface with W/A/S/D and follows the terrain height; a third-person camera follows it smoothly.
6. A small HUD in the corner showing FPS and the time of day.
7. The canvas fills the window and resizes with it.

When the scene is built and the first frame is drawn, set window.__world = {ready: true, trees: <number of trees>}.
Reply with the complete HTML file only, in one ```html code block."""


def ask(url, model, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
    }
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    return out, time.time() - t


def extract_html(text):
    m = re.search(r"```html\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"(<!DOCTYPE html.*?</html>)", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"```html\s*(.*)", text, re.S | re.I)  # cut off before the closing fence
    return m.group(1).strip() if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8310/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=2)
    # 12000 made the GLM engine fail "glm lending copies: out of memory" and restart (2026-11-08 01:20); 8192 answers.
    ap.add_argument("--max-tokens", type=int, default=8192)
    a = ap.parse_args()
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, a.runs + 1):
        out, wall = ask(a.url, a.model, a.max_tokens)
        msg = out["choices"][0]["message"]
        text = msg.get("content") or ""
        usage = out.get("usage") or {}
        tim = out.get("timings") or {}
        html = extract_html(text)
        n = usage.get("completion_tokens")
        rec = {
            "name": a.name, "model": a.model, "run": i, "wall_s": round(wall, 1),
            "completion_tokens": n, "prompt_tokens": usage.get("prompt_tokens"),
            "wall_tok_s": round(n / wall, 2) if n and wall else None,
            "decode_tok_s": round(tim["predicted_per_second"], 2) if "predicted_per_second" in tim else None,
            "finish": out["choices"][0].get("finish_reason"), "html_chars": len(html),
            "model_reported": out.get("model"), "content": text,
        }
        (out_dir / f"{a.name}_run{i}.html").write_text(html, encoding="utf-8")
        (out_dir / f"{a.name}_run{i}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"{a.name} run {i}: {n} tokens in {wall:.1f} s = {rec['wall_tok_s']} tok/s (wall), "
              f"finish={rec['finish']}, html {len(html)} chars", flush=True)


if __name__ == "__main__":
    main()
