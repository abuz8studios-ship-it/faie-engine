"""Service checks through :8310 after an engine or server change: identity, oversize rejection, state after a rejection,
A -> B -> A replay across parked sessions, tool calls."""
import json
import pathlib
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8310/v1/chat/completions"
MODEL = "qwen3.8-flash-next-faie2fn"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ROOT = pathlib.Path(__file__).resolve().parent.parent


def post(body, timeout=300):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with OPENER.open(req, timeout=timeout) as f:
            return f.status, json.load(f), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.perf_counter() - t0


def ask(messages, max_tokens=64, **extra):
    return post({"messages": messages, "max_tokens": max_tokens, "temperature": 0,
                 "chat_template_kwargs": {"enable_thinking": False}, **extra})


def text(r):
    return r["choices"][0]["message"].get("content") or ""


def main():
    out = {}
    q = [{"role": "user", "content": "What is the capital of Jordan? One sentence."}]
    s, r, _ = ask(q)
    first = text(r)
    out["default_model"] = r.get("model")
    out["identity_ok"] = s == 200 and r.get("model") == MODEL and "Amman" in first

    huge = (ROOT / "DESIGN.md").read_text(encoding="utf-8", errors="replace") * 14
    s, r, secs = ask([{"role": "user", "content": huge}])
    message = (r.get("error") or {}).get("message", "")
    out["oversize"] = {"status": s, "message": message, "seconds": round(secs, 2)}
    out["oversize_ok"] = s == 400 and "context_length_exceeded" in message and "maximum context length" in message

    s, r, _ = ask(q)
    out["same_answer_after_reject"] = s == 200 and text(r) == first

    doc_a = "Agent A.\n" + (ROOT / "DESIGN.md").read_text(encoding="utf-8", errors="replace")[:30000]
    doc_b = "Agent B.\n" + (ROOT / "HANDOFF.md").read_text(encoding="utf-8", errors="replace")[:20000]
    a = [{"role": "system", "content": doc_a}, {"role": "user", "content": "Name the main engine in one line."}]
    b = [{"role": "system", "content": doc_b}, {"role": "user", "content": "Name the main brain in one line."}]
    _, ra1, _ = ask(a)
    _, rb1, _ = ask(b)
    _, ra2, _ = ask(a)
    _, rb2, _ = ask(b)
    out["replay_identical"] = text(ra1) == text(ra2) and text(rb1) == text(rb2)
    out["replay_prompt_ms"] = [x["timings"]["prompt_ms"] for x in (ra1, rb1, ra2, rb2)]

    tools = [{"type": "function", "function": {"name": "add_integers", "description": "Add two integers.",
              "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]
    s, r, _ = ask([{"role": "user", "content": "Use the tool to add 27 and 15."}], 256, tools=tools)
    calls = r["choices"][0]["message"].get("tool_calls") or []
    out["tool_call_ok"] = bool(calls) and calls[0]["function"]["name"] == "add_integers" and json.loads(calls[0]["function"]["arguments"]) == {"a": 27, "b": 15}

    out["passed"] = all(v for k, v in out.items() if k.endswith(("_ok", "_identical", "_reject")))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    (ROOT / "bench" / "runs" / f"serve_safety_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
