"""Teacher-forced check: is the lfm2 divergence numerics or a decode bug? llama.cpp (CPU) generates 32 greedy tokens with
top-5 probs; patched HybridQwen scores the same sequence; report per-step argmax agreement and llama's top1-top2 margin
at disagreements. Numerics-only => disagreements only at small margins and high top-k overlap."""
import importlib.util, json, os, subprocess, sys, time, http.client
import torch
torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = r"E:\ABU\FAIE2"; sys.path.insert(0, os.path.join(ROOT, "serve"))
spec = importlib.util.spec_from_file_location("hq", os.path.join(HERE, "faie_qwen35_gguf.py")); hq = importlib.util.module_from_spec(spec); spec.loader.exec_module(hq)
from tokenizers import Tokenizer
LFM = r"E:\ABU\MODELS\llm\lfm2.5-2.6b\LFM2.5-2.6B-Q4_K_M.gguf"
tk = Tokenizer.from_file(os.path.join(HERE, "tok_cache", "LFM2.5-2.6B-Q4_K_M.tokenizer.json"))
texts = ["The capital of France is", "def fibonacci(n):\n", "Water boils at a temperature of"]
srv = subprocess.Popen([r"E:\ABU\MODELS\runtime\llama-b11960-cuda13\llama-server.exe", "-m", LFM, "-ngl", "0", "--port", "8399", "-c", "2048", "-t", "8", "--no-warmup"],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=open(os.path.join(HERE, "llama_ref_server2.log"), "w"), stderr=subprocess.STDOUT)
refs = []
try:
    for _ in range(120):
        try:
            c = http.client.HTTPConnection("127.0.0.1", 8399, timeout=2); c.request("GET", "/health")
            if c.getresponse().status == 200: break
        except OSError: pass
        time.sleep(1)
    for s in texts:
        ids = [1] + tk.encode(s, add_special_tokens=False).ids
        c = http.client.HTTPConnection("127.0.0.1", 8399, timeout=300)
        c.request("POST", "/completion", json.dumps({"prompt": ids, "n_predict": 32, "temperature": 0, "top_k": 1, "cache_prompt": False, "n_probs": 5,
                  "post_sampling_probs": False, "return_tokens": True}), {"Content-Type": "application/json"})
        refs.append((ids, json.loads(c.getresponse().read())))
finally:
    srv.terminate(); srv.wait(30)
m = hq.HybridQwen(LFM, "cpu")
out = []
for ids, d in refs:
    toks = d["tokens"]; probs = d.get("completion_probabilities", [])
    cache = {}; logits = m.forward(list(ids), cache, 0); pos = len(ids); agree = 0; dis = []
    for i, t in enumerate(toks):
        lp = torch.log_softmax(logits, -1); mine = int(torch.argmax(lp))
        top = probs[i]["top_logprobs"] if i < len(probs) and "top_logprobs" in probs[i] else (probs[i].get("probs") if i < len(probs) else None)
        if mine == t: agree += 1
        else:
            margin = None
            if top and len(top) >= 2:
                a, b = top[0], top[1]; la = a.get("logprob", None); lb = b.get("logprob", None)
                margin = round(la - lb, 3) if la is not None and lb is not None else None
            dis.append({"step": i, "llama": t, "mine": mine, "llama_top1_minus_top2_logprob": margin,
                        "mine_lp_of_llama_tok": round(float(lp[t]), 3), "mine_lp_of_mine": round(float(lp[mine]), 3)})
        logits = m.forward([t], cache, pos); pos += 1
    out.append({"prompt": tk.decode(ids[1:]), "steps": len(toks), "argmax_agree": agree, "disagreements": dis})
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open(os.path.join(HERE, "lfm2_teacher_forced.json"), "w"), indent=1)
