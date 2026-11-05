"""Every reasoning_effort an agent may send must answer 200 through :8310."""
import json
import urllib.error
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "weird", None):
    body = {"messages": [{"role": "user", "content": "Reply with the word ready."}], "max_tokens": 60, "temperature": 0}
    if effort is not None:
        body["reasoning_effort"] = effort
    req = urllib.request.Request("http://127.0.0.1:8310/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(OPENER.open(req, timeout=60))
        thought = len(r["choices"][0]["message"].get("reasoning_content") or "")
        print(f"{str(effort):8s} 200 tokens={r['usage']['completion_tokens']} reasoning_chars={thought}")
    except urllib.error.HTTPError as e:
        print(f"{str(effort):8s} {e.code}")
