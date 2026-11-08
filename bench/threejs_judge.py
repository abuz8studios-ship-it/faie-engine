"""Vision judge for the Three.js world test: GLM-5.3 (it sees pictures) looks at each screenshot and says what is wrong.

  python bench/threejs_judge.py bench/runs/threejs_fix_<stamp> [--model glm-5.3-flash]

For every <stem>_loop.json in the folder it judges the first and the last round's 6 s and after-W screenshots. Greedy,
thinking off, one request at a time, through :8310. Writes judge.json in the folder and prints one line per picture.
The mechanical checks (threejs_fixloop.problems) cannot see a camera buried in the ground; this can.
"""
import argparse
import base64
import json
import pathlib
import re
import time
import urllib.request

ASK = """This is a screenshot of a small 3D world made with Three.js. It is supposed to show, from a third-person
camera behind and above a player character: rolling terrain, trees, water, and the sky (day or night), with a small HUD.
Judge only what you can see. Reply with JSON only, no other text:
{"terrain": true/false, "trees": true/false, "water": true/false, "sky": true/false, "player": true/false,
 "camera_ok": true/false, "verdict": "good" | "flawed" | "broken", "problem": "<one sentence, or empty>"}
camera_ok is false if the camera is inside the ground, inside an object, or looking at nothing useful."""


def judge(url, model, png):
    b64 = base64.b64encode(pathlib.Path(png).read_bytes()).decode()
    body = {"model": model, "temperature": 0, "max_tokens": 300, "stream": False,
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": ASK},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    text = out["choices"][0]["message"].get("content") or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        v = json.loads(m.group(0)) if m else {"verdict": "unparsed", "problem": text[:200]}
    except json.JSONDecodeError:
        v = {"verdict": "unparsed", "problem": text[:200]}
    v["seconds"] = round(time.time() - t, 1)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--url", default="http://127.0.0.1:8310/v1")
    ap.add_argument("--model", default="glm-5.3-flash")
    a = ap.parse_args()
    folder = pathlib.Path(a.folder)
    rows = []
    for lj in sorted(folder.glob("*_loop.json")):
        loop = json.loads(lj.read_text(encoding="utf-8"))
        stem = lj.name[:-len("_loop.json")]
        last = loop["rounds"][-1]["round"]
        for k in sorted({0, last}):
            for shot in ("6s", "walk"):
                png = folder / f"{stem}_r{k}_{shot}.png"
                if not png.exists():
                    continue
                v = judge(a.url, a.model, png)
                v.update({"loop": stem, "round": k, "shot": shot, "png": png.name,
                          "mechanical_problems": len(loop["rounds"][k]["problems"])})
                rows.append(v)
                print(f"{stem} r{k} {shot:4s}: {v.get('verdict'):8s} camera_ok={v.get('camera_ok')} "
                      f"(mechanical problems {v['mechanical_problems']}) {v.get('problem', '')[:120]}", flush=True)
    (folder / "judge.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("wrote", folder / "judge.json")


if __name__ == "__main__":
    main()
