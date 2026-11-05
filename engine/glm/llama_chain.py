"""Greedy token chain from the llama.cpp server (:8312) for a prompt given as token ids - the reference FAIE-GLM's
chain must match (llama.cpp dequantizes every format with ggml's own code).

  python -I llama_chain.py 13041 8
"""
import json
import sys
import urllib.request

ids = [int(x) for x in sys.argv[1].split(",")]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
body = json.dumps({"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False,
                   "return_tokens": True, "n_probs": 3}).encode()
req = urllib.request.Request("http://127.0.0.1:8312/completion", data=body, headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
toks = r.get("tokens") or [p["id"] for p in r.get("completion_probabilities", [])]
print("llama.cpp ids:", " ".join(str(t) for t in ids + toks))
for p in r.get("completion_probabilities", [])[:3]:
    print("  ", [(c.get("id"), round(c.get("logprob", 0), 3)) for c in p.get("top_logprobs", p.get("probs", []))])
