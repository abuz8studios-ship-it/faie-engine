"""Score a FAIE brain on AIME, and compare two scored runs. Greedy, so a repeat of the same weights is deterministic.

  python hard_eval.py run --cases heldout/aime25.json --label champion --url http://127.0.0.1:8300 --model qwen3.8-27b-faie2
  python hard_eval.py compare runs/hard_a.json runs/hard_b.json

The decision rule lives here, outside anything a proposer can edit: a challenger is promoted only on an exact one-sided
sign test p < 0.05 over discordant problems on the held-out set, with no more losses than half its wins.
"""
import argparse
import hashlib
import json
import math
import pathlib
import re
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
RUNS = HERE / "runs"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def final_integer(text):
    boxed = re.findall(r"\\boxed\{\s*(\d+)\s*\}", text)
    if boxed:
        return str(int(boxed[-1]))
    found = re.findall(r"\d+", text.replace(",", "")[-240:])
    return str(int(found[-1])) if found else None


def run(a):
    raw = pathlib.Path(a.cases).read_bytes()
    cases = json.loads(raw)
    out = RUNS / f"hard_{a.label}_{pathlib.Path(a.cases).stem}.json"
    res = {"label": a.label, "model": a.model, "url": a.url, "cases_sha256": hashlib.sha256(raw).hexdigest(),
           "max_tokens": a.max_tokens, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    RUNS.mkdir(exist_ok=True)
    if out.exists():
        prior = json.loads(out.read_text(encoding="utf-8"))
        if prior["cases_sha256"] != res["cases_sha256"] or prior["max_tokens"] != a.max_tokens or prior["model"] != a.model:
            raise SystemExit(f"{out} holds a different protocol; use a new label")
        res = prior
    done = {r["id"] for r in res["results"]}
    for c in cases:
        if c["id"] in done:
            continue
        body = {"model": a.model, "messages": [{"role": "user", "content": c["prompt"]}], "temperature": 0,
                "max_tokens": a.max_tokens, "chat_template_kwargs": {"enable_thinking": True}}
        req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-FAIE-No-Journal": "1"})
        t0 = time.perf_counter()
        with OPENER.open(req, timeout=1800) as f:
            r = json.load(f)
        if r.get("model") != a.model:
            raise SystemExit(f"wrong model identity: {r.get('model')}")
        msg = r["choices"][0]["message"]
        text = msg.get("content") or ""
        got = final_integer(text)
        row = {"id": c["id"], "expected": c["expected"], "got": got, "correct": got == c["expected"],
               "finish": r["choices"][0].get("finish_reason"), "completion_tokens": r["usage"]["completion_tokens"],
               "seconds": round(time.perf_counter() - t0, 1), "decode_tps": (r.get("timings") or {}).get("predicted_per_second"),
               "answer_text": text[-400:]}
        res["results"].append(row)
        res["score"] = sum(x["correct"] for x in res["results"])
        res["total"] = len(res["results"])
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: row[k] for k in ("id", "correct", "got", "finish", "completion_tokens", "seconds")}), flush=True)
    print(f"{a.label}: {res['score']}/{res['total']} -> {out}")


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def compare(a):
    x, y = (json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in (a.champion, a.challenger))
    if x["cases_sha256"] != y["cases_sha256"] or x["max_tokens"] != y["max_tokens"]:
        raise SystemExit("runs are not comparable: different cases or token budget")
    cx = {r["id"]: r["correct"] for r in x["results"]}
    cy = {r["id"]: r["correct"] for r in y["results"]}
    if set(cx) != set(cy):
        raise SystemExit("runs are incomplete")
    wins = sorted(k for k in cx if cy[k] and not cx[k])
    losses = sorted(k for k in cx if cx[k] and not cy[k])
    p = sign_test(len(wins), len(losses))
    verdict = "PROMOTE" if p < 0.05 and len(losses) * 2 <= len(wins) else "KEEP_CHAMPION"
    print(json.dumps({"champion": sum(cx.values()), "challenger": sum(cy.values()), "total": len(cx), "wins": wins,
                      "losses": losses, "sign_test_p": round(p, 4), "verdict": verdict}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cases", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--url", default="http://127.0.0.1:8300")
    r.add_argument("--model", default="qwen3.8-27b-faie2")
    r.add_argument("--max-tokens", type=int, default=16384)
    r.set_defaults(fn=run)
    c = sub.add_parser("compare")
    c.add_argument("champion")
    c.add_argument("challenger")
    c.set_defaults(fn=compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
