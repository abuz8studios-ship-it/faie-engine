"""Chain gate: FAIE-GLM's greedy tokens against llama.cpp's on several prompts (llama.cpp dequantizes with ggml).

  python -I gate_chains.py ref     # llama.cpp up on :8312: tokenize the prompts, record its greedy chains
  python -I gate_chains.py run     # llama.cpp down: run faie_glm2.exe on the same ids, compare token by token
"""
import json
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "gate_chains_ref.json")
N = 16
PROMPTS = [
    "The capital of Jordan is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "اللغة العربية لغة",
    "Water boils at 100 degrees Celsius because",
]


def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:8312" + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


if sys.argv[1] == "ref":
    out = [{"ids": [13041, 220, 16]}]
    for p in PROMPTS:
        out.append({"text": p, "ids": post("/tokenize", {"content": p, "add_special": False})["tokens"]})
    for o in out:
        r = post("/completion", {"prompt": o["ids"], "n_predict": N, "temperature": 0, "top_k": 1,
                                 "cache_prompt": False, "return_tokens": True})
        o["gen"] = r["tokens"]
        print(len(o["ids"]), "->", o["gen"])
    json.dump(out, open(REF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
else:
    ok = 0
    for o in json.load(open(REF, encoding="utf-8")):
        r = subprocess.run([os.path.join(HERE, "faie_glm2.exe"), ",".join(map(str, o["ids"])), str(N)],
                           capture_output=True, text=True, cwd=HERE)
        line = [l for l in r.stdout.splitlines() if l.startswith("ids:")]
        got = [int(x) for x in line[0].split()[1:]][len(o["ids"]):] if line else []
        same = 0
        while same < min(len(got), len(o["gen"])) and got[same] == o["gen"][same]:
            same += 1
        ok += same == len(o["gen"])
        print(f"{'PASS' if same == len(o['gen']) else 'FAIL'} {same}/{len(o['gen'])}  ref {o['gen']}\n      got {got}")
    print(f"{ok} of the prompts identical")
