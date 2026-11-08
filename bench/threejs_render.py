"""Render and score the pages from bench/threejs_world.py in headless Chromium (Playwright), no network.

  python bench/threejs_render.py bench/runs/threejs_<stamp>

For every <name>_run<n>.html: serves Three.js 0.169.0 from a local copy for any jsdelivr/unpkg three URL, loads the
page at 1280x720, and records JS errors, window.__world, screenshots at 3 s and 6 s (animated?), and one after holding
W for 2 s (does the player move the view?). Writes <name>_run<n>.render.json + PNGs and compare.html for the folder.
Checks are mechanical; the screenshots are for a human (or a seeing brain) to judge.
"""
import json
import pathlib
import re
import sys

from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import sync_playwright

THREE = pathlib.Path(r"E:\ABU\abuz8ai-site\world\node_modules\three")  # 0.169.0
CHROME = str(pathlib.Path.home() / r"AppData\Local\ms-playwright\chromium-1248\chrome-win64\chrome.exe")
FEATURES = {
    "InstancedMesh": r"InstancedMesh",
    "shadows": r"shadowMap\.enabled\s*=\s*true",
    "fog": r"\bFog(Exp2)?\b",
    "water": r"(?i)water",
    "WASD": r"(?i)key(down|up)",
    "day_cycle": r"(?i)(dayTime|timeOfDay|sunAngle|cycle)",
    "resize": r"(?i)resize",
    "ready_hook": r"__world",
}


def route_three(route):
    url = route.request.url
    m = re.search(r"three@[^/]+/(.*)$", url) or re.search(r"/three/(build/.*|examples/.*)$", url)
    if m:
        f = THREE / m.group(1).split("?")[0]
        if f.is_file():
            return route.fulfill(path=str(f), content_type="application/javascript")
    return route.abort()


def stats(png):
    im = Image.open(png).convert("L")
    return ImageStat.Stat(im).stddev[0]


def diff(a, b):
    d = ImageChops.difference(Image.open(a).convert("L"), Image.open(b).convert("L"))
    return ImageStat.Stat(d).mean[0]


def render(page_file, browser):
    base = page_file.with_suffix("")
    src = page_file.read_text(encoding="utf-8")
    rec = {"page": page_file.name, "html_chars": len(src), "errors": [],
           "features": {k: bool(re.search(v, src)) for k, v in FEATURES.items()}}
    if not src.strip():
        rec["errors"].append("empty page (no html in the answer)")
        return rec
    ctx = browser.new_context(viewport={"width": 1280, "height": 720})
    page = ctx.new_page()
    page.route(re.compile(r"https?://.*"), route_three)
    page.on("pageerror", lambda e: rec["errors"].append(f"pageerror: {e}"[:300]))
    page.on("console", lambda m: m.type == "error" and rec["errors"].append(f"console: {m.text}"[:300]))
    page.goto(page_file.resolve().as_uri())
    page.wait_for_timeout(3000)
    s3, s6, sw = f"{base}_3s.png", f"{base}_6s.png", f"{base}_walk.png"
    page.screenshot(path=s3)
    page.wait_for_timeout(3000)
    page.screenshot(path=s6)
    rec["hud"] = page.evaluate("() => (document.body.innerText || '').slice(0, 200)")  # read with the 6 s shot
    page.mouse.click(640, 360)
    page.keyboard.down("w")
    page.wait_for_timeout(2000)
    page.keyboard.up("w")
    page.screenshot(path=sw)
    rec["world"] = page.evaluate("() => { try { return JSON.parse(JSON.stringify(window.__world || null)) } catch (e) { return String(e) } }")
    rec["canvas"] = page.evaluate("() => !!document.querySelector('canvas')")
    ctx.close()
    rec["picture_stddev"] = round(stats(s6), 1)       # ~0 = blank
    rec["brightness"] = round(ImageStat.Stat(Image.open(s6).convert("L")).mean[0], 1)  # 0 black .. 255 white
    rec["animated_diff"] = round(diff(s3, s6), 2)       # > 0 = something moved between 3 s and 6 s
    rec["walk_diff"] = round(diff(s6, sw), 2)           # > 0 = holding W changed the view
    rec["shots"] = [pathlib.Path(p).name for p in (s3, s6, sw)]
    return rec


def launch(p):
    # The installed Playwright wants headless-shell 1234, which is not on disk; use the Chromium that is (no download).
    return p.chromium.launch(executable_path=CHROME, headless=True,
                             args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])


def main():
    folder = pathlib.Path(sys.argv[1])
    rows = []
    with sync_playwright() as p:
        browser = launch(p)
        for f in sorted(folder.glob("*_run*.html")):
            if f.name.endswith(".render.html"):
                continue
            r = render(f, browser)
            gen = f.with_suffix(".json")
            if gen.exists():
                g = json.loads(gen.read_text(encoding="utf-8"))
                r.update({k: g.get(k) for k in ("name", "model", "run", "wall_s", "completion_tokens", "wall_tok_s", "finish")})
            f.with_suffix(".render.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
            ok = r.get("canvas") and r.get("picture_stddev", 0) > 5 and not any("pageerror" in e for e in r["errors"])
            r["renders"] = bool(ok)
            rows.append(r)
            print(f"{f.name}: renders={r['renders']} errors={len(r['errors'])} world={r.get('world')} "
                  f"stddev={r.get('picture_stddev')} animated={r.get('animated_diff')} walk={r.get('walk_diff')} "
                  f"features={sum(r['features'].values())}/{len(FEATURES)}", flush=True)
        browser.close()
    write_compare(folder, rows)


def write_compare(folder, rows):
    cards = []
    for r in rows:
        shots = "".join(f'<img src="{s}" alt="{s}">' for s in r.get("shots", []))
        feats = " ".join(f'<span class="{"y" if v else "n"}">{k}</span>' for k, v in r["features"].items())
        errs = "<br>".join(e.replace("<", "&lt;") for e in r["errors"][:4]) or "none"
        cards.append(f"""<section><h2>{r.get('name')} run {r.get('run')} <small>{r.get('model')}</small></h2>
<p>{r.get('completion_tokens')} tokens in {r.get('wall_s')} s = {r.get('wall_tok_s')} tok/s (wall) · finish {r.get('finish')}
 · renders <b>{r.get('renders')}</b> · window.__world {json.dumps(r.get('world'))} · moved between 3 s and 6 s {r.get('animated_diff')}
 · W key moved view {r.get('walk_diff')}</p><p>{feats}</p><p class="e">JS errors: {errs}</p><div class="shots">{shots}</div>
<p class="cap">3 s · 6 s · after holding W 2 s · <a href="{r['page']}">open the page</a></p></section>""")
    (folder / "compare.html").write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Three.js World Test</title><style>
:root{{--bg:#fff;--fg:#111;--mut:#666;--y:#0a7a3a;--n:#b3261e;--card:#f4f4f4}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mut:#999;--card:#1c1c1c;--y:#4ade80;--n:#f87171}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1300px;padding:16px}}
section{{background:var(--card);border-radius:10px;padding:12px 16px;margin:16px 0}} small,.cap{{color:var(--mut)}}
.shots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:8px}} img{{width:100%;border-radius:6px}}
span{{margin-right:8px}} .y{{color:var(--y)}} .n{{color:var(--n);text-decoration:line-through}} .e{{color:var(--mut);font-size:12px}}
</style><h1>Three.js world test</h1><p>Same prompt to every brain, greedy, thinking off, through the FAIE front door (:8310).
Rendered in headless Chromium (software WebGL) with Three.js 0.169.0 served locally.</p>{''.join(cards)}""", encoding="utf-8")
    print("wrote", folder / "compare.html")


if __name__ == "__main__":
    main()
