"""Served FAIE-GLM benchmark through the :8310 front door (model glm-5.3-flash): fresh prompts, one at a time, the
engine's own ttft / decode numbers plus end-to-end wall per request. Then one streamed request (SSE) as a smoke check.

  python faie_glm_served.py [max_tokens]
"""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8310/v1/chat/completions"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
PROMPTS = [
    "Explain how a bicycle stays upright while moving.",
    "Write a short Python function that checks whether a string is a palindrome, with one example.",
    "اشرح باختصار لماذا تتغير فصول السنة.",
    "Give three practical tips for a small business owner to improve cash flow.",
]


def post(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=900)


tot_tok, tot_wall, tot_dec_tok, tot_dec_s = 0, 0.0, 0, 0.0
for p in PROMPTS:
    t0 = time.time()
    r = json.load(post({"model": "glm-5.3-flash", "messages": [{"role": "user", "content": p}], "max_tokens": N}))
    wall = time.time() - t0
    u = r["usage"]
    f = u["faie"]
    n = u["completion_tokens"]
    tot_tok += n
    tot_wall += wall
    if n > 1 and f["decode_tps"] > 0:
        tot_dec_tok += n - 1
        tot_dec_s += (n - 1) / f["decode_tps"]
    print(f"prompt {u['prompt_tokens']:4d}  gen {n:4d}  ttft {f['ttft_ms'] / 1000:5.1f} s  decode {f['decode_tps']:5.2f} tok/s  "
          f"wall {wall:5.1f} s  e2e {n / wall:5.2f} tok/s  finish {r['choices'][0]['finish_reason']}")
print(f"TOTAL decode {tot_dec_tok / tot_dec_s:.2f} tok/s (engine, {tot_dec_tok} tokens) | end-to-end {tot_tok / tot_wall:.2f} tok/s "
      f"({tot_tok} tokens / {tot_wall:.1f} s wall incl. prefill)")

t0 = time.time()
chunks, first = 0, None
with post({"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "Say hello in Arabic."}],
           "max_tokens": 120, "stream": True}) as s:
    for line in s:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks += 1
            first = first or time.time() - t0
print(f"stream: {chunks} SSE chunks, first chunk after {first:.1f} s, done in {time.time() - t0:.1f} s")
