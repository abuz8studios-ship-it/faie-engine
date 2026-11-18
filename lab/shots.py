r"""Screenshots of the Lab page and Studio's Lab tab (headless Chromium already on disk, no network).
  python lab\shots.py [tag]"""
import pathlib, sys, time
from playwright.sync_api import sync_playwright
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "screenshots"; OUT.mkdir(exist_ok=True)
CHROME = str(pathlib.Path.home() / r"AppData\Local\ms-playwright\chromium-1248\chrome-win64\chrome.exe")
tag = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%H%M")
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME, headless=True, args=["--disable-gpu"])
    pg = b.new_page(viewport={"width": 1440, "height": 1000})
    shots = [("lab_scoreboard", "http://127.0.0.1:8366/", None), ("lab_models", "http://127.0.0.1:8366/", "models"),
             ("lab_test", "http://127.0.0.1:8366/", "run"), ("lab_mix", "http://127.0.0.1:8366/", "merge"),
             ("studio_lab_tab", "http://127.0.0.1:8340/#lab", None)]
    for name, url, tab in shots:
        pg.goto(url, wait_until="networkidle"); time.sleep(2)
        if tab:
            pg.click(f"#tabs button[data-t={tab}]"); time.sleep(3)
        if name == "studio_lab_tab":
            time.sleep(4)
        f = OUT / f"{tag}_{name}.png"; pg.screenshot(path=str(f), full_page=(name != "studio_lab_tab")); print(f)
    b.close()
