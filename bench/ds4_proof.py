"""DeepSeek V4.1 Flash on FAIE (faie-ds4.exe, :8315): known-answer + 12 Arena pictures, run twice, raw JSON saved.

Usage: python bench\\ds4_proof.py [--url http://127.0.0.1:8315/v1] [--out bench\\runs\\ds4_faie_YYYYMMDD]
Every request and every raw response is written to disk; nothing is summarized without the raw file next to it.
"""
import argparse, base64, hashlib, json, pathlib, re, sys, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def post(url, body, timeout=600):
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw), time.time() - t


def text_of(resp):
    m = resp["choices"][0]["message"]
    return (m.get("content") or ""), (m.get("reasoning_content") or m.get("reasoning") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8315/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(HERE / "runs" / ("ds4_faie_" + time.strftime("%Y%m%d"))))
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(a.url.replace("/v1", "") + "/health", timeout=5) as r:
        (out / "health.json").write_bytes(r.read())

    from arena import make_vision_items
    items = make_vision_items(out / "vision_items")
    summary = {"url": a.url, "model": a.model, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": {}}
    nothink = {"chat_template_kwargs": {"enable_thinking": False}}
    for k in range(1, a.runs + 1):
        run = {}
        body = {"model": a.model, "temperature": 0, "max_tokens": 64, **nothink,
                "messages": [{"role": "user", "content": "Reply with the number 391 only."}]}
        resp, wall = post(a.url, body)
        (out / f"run{k}_391_request.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
        (out / f"run{k}_391_response.json").write_text(json.dumps(resp, indent=1), encoding="utf-8")
        c, rz = text_of(resp)
        run["known_answer"] = {"content": c, "reasoning_chars": len(rz), "ok": c.strip() == "391",
                               "sha256": hashlib.sha256(c.encode()).hexdigest()[:16], "seconds": round(wall, 2),
                               "usage": resp.get("usage")}
        print(f"run {k} 391: {c!r} ok={run['known_answer']['ok']} {wall:.1f}s", flush=True)
        rows, right = [], 0
        for it in items:
            b64 = base64.b64encode(pathlib.Path(it["png"]).read_bytes()).decode()
            body = {"model": a.model, "temperature": 0, "max_tokens": 32, **nothink,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": it["q"]},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
            try:
                resp, wall = post(a.url, body)
                c, _ = text_of(resp)
            except Exception as e:
                resp, wall, c = {"error": str(e)}, 0.0, f"[error {e}]"
            (out / f"run{k}_vision_{it['name']}_response.json").write_text(json.dumps(resp, indent=1), encoding="utf-8")
            words = re.findall(r"[a-z0-9]+", c.lower())
            ok = bool(words) and (words[0] == it["a"] or (len(words) <= 4 and it["a"] in words))
            right += ok
            rows.append({"item": it["name"], "want": it["a"], "said": c[:80], "ok": ok, "seconds": round(wall, 2)})
            print(f"run {k} vision {it['name']:18s} want={it['a']:8s} said={c[:40]!r} ok={ok} {wall:.1f}s", flush=True)
        run["vision"] = {"correct": right, "n": len(items), "items": rows}
        summary["runs"][str(k)] = run
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    r = summary["runs"]
    if "1" in r and "2" in r:
        summary["known_answer_byte_identical"] = r["1"]["known_answer"]["sha256"] == r["2"]["known_answer"]["sha256"]
        summary["vision_answers_identical"] = [x["said"] for x in r["1"]["vision"]["items"]] == \
                                              [x["said"] for x in r["2"]["vision"]["items"]]
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
