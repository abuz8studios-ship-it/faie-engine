"""Make the tray/desktop icon from Ahmad's official FAIE logo (faie-icon.svg, animated SVG).

Renders one still frame in headless Chromium (animations paused at --at seconds), transparent background,
then writes faie-icon.ico (16..256 px) and faie-icon-still.png (512 px) next to this script.

    python docs/brand/make_ico.py            # frame at 2.0 s: gold shine centred on the cube, core at rest
    python docs/brand/make_ico.py --at 1.0
"""
import argparse
import io
import os
import pathlib

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
SVG = os.path.join(HERE, "faie-icon.svg")
# The installed Playwright wants a headless-shell build that is not on disk; use the Chromium that is (no download),
# the same one bench/threejs_render.py uses.
CHROME = str(pathlib.Path.home() / r"AppData\Local\ms-playwright\chromium-1248\chrome-win64\chrome.exe")
SIZES = [256, 128, 64, 48, 40, 32, 24, 20, 16]


def render(at, px=512):
    svg = open(SVG, encoding="utf-8").read().replace("<svg ", f'<svg width="{px}" height="{px}" ', 1)
    html = f"<!doctype html><html><body style='margin:0;background:transparent'>{svg}</body></html>"
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, headless=True)
        page = b.new_page(viewport={"width": px, "height": px})
        page.set_content(html)
        page.evaluate(f"() => {{ const s = document.querySelector('svg'); s.pauseAnimations(); s.setCurrentTime({at}); }}")
        page.wait_for_timeout(200)
        png = page.locator("svg").screenshot(omit_background=True)
        b.close()
    return Image.open(io.BytesIO(png)).convert("RGBA")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--at", type=float, default=2.0, help="animation time of the still frame, seconds")
    a = ap.parse_args()
    img = render(a.at)
    img.save(os.path.join(HERE, "faie-icon-still.png"))
    img.save(os.path.join(HERE, "faie-icon.ico"), sizes=[(s, s) for s in SIZES])
    ico = Image.open(os.path.join(HERE, "faie-icon.ico"))
    print("frame", a.at, "s; png", img.size, "; ico sizes", sorted(ico.info.get("sizes", [])))


if __name__ == "__main__":
    main()
