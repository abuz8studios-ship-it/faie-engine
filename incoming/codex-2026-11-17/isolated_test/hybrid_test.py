"""Isolated forward test of Codex's patched HybridQwen (faie_qwen35_gguf.py in isolated_test/), CPU only.
T3 lfm2: greedy 16 tokens on 3 prompts vs llama.cpp b11960 llama-server (CPU, -ngl 0) on the same token ids.
T4 qwen35 regression: patched vs live HybridQwen on qwen3.5-4b Q4_K_M, greedy 16 tokens on 3 prompts, must be identical."""
import importlib.util, json, os, subprocess, sys, time, http.client
import torch
torch.set_num_threads(int(os.environ.get("HT_THREADS", "8")))
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = r"E:\ABU\FAIE2"
sys.path.insert(0, os.path.join(ROOT, "serve"))     # live faie2_tok (_reader) for both; the patched module is loaded by path
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
which = sys.argv[1]
res_path = os.path.join(HERE, "hybrid_test_result.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
def greedy(model, ids, n=16):
    cache = {}; out = []; logits = model.forward(list(ids), cache, 0); pos = len(ids)
    for _ in range(n):
        t = int(torch.argmax(logits)); out.append(t); logits = model.forward([t], cache, pos); pos += 1
    return out
from tokenizers import Tokenizer
if which == "lfm2":
    LFM = r"E:\ABU\MODELS\llm\lfm2.5-2.6b\LFM2.5-2.6B-Q4_K_M.gguf"
    tk = Tokenizer.from_file(os.path.join(HERE, "tok_cache", "LFM2.5-2.6B-Q4_K_M.tokenizer.json"))
    texts = ["The capital of France is", "def fibonacci(n):\n", "Water boils at a temperature of"]
    srv = subprocess.Popen([r"E:\ABU\MODELS\runtime\llama-b11960-cuda13\llama-server.exe", "-m", LFM, "-ngl", "0", "--port", "8399",
                            "-c", "2048", "-t", "8", "--no-warmup"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                           stdout=open(os.path.join(HERE, "llama_ref_server.log"), "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                c = http.client.HTTPConnection("127.0.0.1", 8399, timeout=2); c.request("GET", "/health")
                if c.getresponse().status == 200: break
            except OSError: pass
            time.sleep(1)
        bos = 1
        refs = []
        for s in texts:
            ids = [bos] + tk.encode(s, add_special_tokens=False).ids
            c = http.client.HTTPConnection("127.0.0.1", 8399, timeout=300)
            c.request("POST", "/completion", json.dumps({"prompt": ids, "n_predict": 16, "temperature": 0, "top_k": 1, "cache_prompt": False,
                      "return_tokens": True, "n_probs": 0}), {"Content-Type": "application/json"})
            d = json.loads(c.getresponse().read()); refs.append((ids, d.get("tokens"), d.get("content")))
    finally:
        srv.terminate(); srv.wait(30)
    patched = load("hq_patched", os.path.join(HERE, "faie_qwen35_gguf.py"))
    t = time.time(); m = patched.HybridQwen(LFM, "cpu"); load_s = time.time() - t
    rows = []
    for ids, ref, txt in refs:
        mine = greedy(m, ids)
        rows.append({"prompt_ids": len(ids), "ref": ref, "mine": mine, "ref_text": txt, "mine_text": tk.decode(mine), "match": ref == mine})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    res["T3_lfm2_forward"] = {"bos_id": bos, "load_s": round(load_s, 1), "cases": rows, "pass": all(r["match"] for r in rows)}
else:
    Q35 = r"E:\ABU\MODELS\llm\Qwen3.5-4B\Qwen3.5-4B-Q4_K_M.gguf"
    live = load("hq_live", os.path.join(ROOT, "serve", "faie_qwen35_gguf.py"))
    patched = load("hq_patched", os.path.join(HERE, "faie_qwen35_gguf.py"))
    sys.path.insert(0, os.path.join(ROOT, "serve")); import faie2_tok
    tok = faie2_tok.QwenTokenizer(Q35, cache_dir=os.path.join(HERE, "tok_cache"))
    prompts = [tok.encode(s) for s in ["The capital of France is", "def fibonacci(n):\n", "Water boils at a temperature of"]]
    outs = {}
    for tag, mod in (("live", live), ("patched", patched)):
        m = mod.HybridQwen(Q35, "cpu"); outs[tag] = [greedy(m, p) for p in prompts]; del m
        print(tag, outs[tag], flush=True)
    res["T4_qwen35_regression"] = {"live": outs["live"], "patched": outs["patched"], "texts": [tok.decode(o) for o in outs["patched"]],
                                   "pass": outs["live"] == outs["patched"]}
json.dump(res, open(res_path, "w"), indent=1, ensure_ascii=False)
print({k: v.get("pass") for k, v in res.items() if isinstance(v, dict)})
