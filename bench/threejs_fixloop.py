"""Fix loop for the Three.js world test: the brain sees what its page did, and rewrites it until the checks pass.

  python bench/threejs_fixloop.py --model glm-5.3-flash --name glm --start bench/runs/.../glm_run2.html \
      --out bench/runs/threejs_fix_<stamp> --rounds 4 [--vision] [--max-tokens 8192] [--tag a]

Round 0 is the start page. Each round: render it (bench/threejs_render.render), turn the results into a plain list of
problems, and if there are any, send the brain the original prompt, its last page, and the problems (plus the 6 s
screenshot when --vision), asking for the complete corrected file. Stops when a round has no problems. Only the last
page is sent back, not the whole history, so the prompt stays one page long. Greedy, thinking off, through :8310.
Writes <name><tag>_r<k>.html/.render.json/PNGs and <name><tag>_loop.json.
"""
import argparse
import base64
import json
import pathlib
import re
import shutil
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from threejs_render import launch, render  # noqa: E402
from threejs_world import PROMPT, extract_html  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

DAY, NIGHT = range(8, 17), (21, 22, 23, 0, 1, 2, 3, 4)


def problems(r, finish):
    out = []
    if finish == "length":
        out.append("Your answer was cut off before the file ended (token limit). Write a complete file that is shorter.")
    if not r.get("html_chars"):
        out.append("There was no HTML file in your answer.")
        return out
    for e in r["errors"][:6]:
        out.append(f"The browser reported a JavaScript error: {e}")
    if not r.get("canvas"):
        out.append("No <canvas> element exists after the page loads.")
    if r.get("picture_stddev", 0) <= 5:
        out.append("The screen is blank (one flat color) 6 seconds after loading.")
    w = r.get("world")
    if not (isinstance(w, dict) and w.get("ready")):
        out.append(f"window.__world.ready is not true after loading (window.__world = {json.dumps(w)}).")
    elif (w.get("trees") or 0) < 200:
        out.append(f"window.__world.trees is {w.get('trees')}; the world needs at least 200 trees.")
    if r.get("walk_diff", 0) < 0.5:
        out.append("Holding W for 2 seconds after clicking the page did not move the player or the camera.")
    m = re.search(r"(\d{1,2}):(\d{2})", r.get("hud") or "")
    b = r.get("brightness")
    if m and b is not None:
        h = int(m.group(1))
        if h in DAY and b < 35:
            out.append(f"The HUD clock says {m.group(0)} (daytime) but the scene is as dark as night "
                       f"(mean brightness {b} of 255): the clock and the sun position disagree.")
        if h in NIGHT and b > 90:
            out.append(f"The HUD clock says {m.group(0)} (night) but the scene is bright like day "
                       f"(mean brightness {b} of 255): the clock and the sun position disagree.")
    return out


def ask(url, model, page_html, issues, shot, max_tokens):
    text = ("You wrote the HTML file below for the task above. I ran it in Chrome at 1280x720 and checked it.\n\n"
            "Problems found:\n" + "\n".join(f"- {p}" for p in issues) +
            "\n\nFix every problem, keep everything that already works, and reply with the complete corrected HTML "
            "file only, in one ```html code block.\n\n```html\n" + page_html + "\n```")
    content = text
    if shot:
        b64 = base64.b64encode(pathlib.Path(shot).read_bytes()).decode()
        content = [{"type": "text", "text": text + "\n\nThe attached image is the screen 6 seconds after loading."},
                   {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
            "messages": [{"role": "user", "content": PROMPT}, {"role": "user", "content": content}]}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    return out, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8310/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.name}{a.tag}"
    page = out / f"{stem}_r0.html"
    shutil.copyfile(a.start, page)
    start_json = pathlib.Path(a.start).with_suffix(".json")
    finish = json.loads(start_json.read_text(encoding="utf-8")).get("finish") if start_json.exists() else None
    log = {"model": a.model, "name": a.name, "start": a.start, "vision": a.vision, "max_tokens": a.max_tokens, "rounds": []}
    with sync_playwright() as p:
        browser = launch(p)
        for k in range(a.rounds + 1):
            r = render(page, browser)
            issues = problems(r, finish)
            page.with_suffix(".render.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
            row = {"round": k, "problems": issues, "errors": r["errors"], "world": r.get("world"), "hud": r.get("hud"),
                   "brightness": r.get("brightness"), "walk_diff": r.get("walk_diff"), "stddev": r.get("picture_stddev")}
            log["rounds"].append(row)
            print(f"{stem} round {k}: {len(issues)} problem(s)" + "".join(f"\n    - {i[:160]}" for i in issues), flush=True)
            if not issues or k == a.rounds:
                break
            shot = str(page.with_suffix("")) + "_6s.png" if a.vision else None
            ans, wall = ask(a.url, a.model, page.read_text(encoding="utf-8"), issues, shot, a.max_tokens)
            text = ans["choices"][0]["message"].get("content") or ""
            finish = ans["choices"][0].get("finish_reason")
            n = (ans.get("usage") or {}).get("completion_tokens")
            row.update({"fix_tokens": n, "fix_wall_s": round(wall, 1), "fix_tok_s": round(n / wall, 2) if n else None,
                        "fix_finish": finish})
            print(f"    fix: {n} tokens in {wall:.1f} s = {row['fix_tok_s']} tok/s (wall), finish={finish}", flush=True)
            page = out / f"{stem}_r{k + 1}.html"
            page.write_text(extract_html(text), encoding="utf-8")
            (out / f"{stem}_r{k + 1}.answer.txt").write_text(text, encoding="utf-8")
        browser.close()
    log["passed"] = not log["rounds"][-1]["problems"]
    log["rounds_used"] = len(log["rounds"]) - 1
    (out / f"{stem}_loop.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"{stem}: {'PASS' if log['passed'] else 'NOT FIXED'} after {log['rounds_used']} fix round(s)", flush=True)


if __name__ == "__main__":
    main()
