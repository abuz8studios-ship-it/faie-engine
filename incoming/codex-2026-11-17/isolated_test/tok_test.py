"""Isolated tokenizer test for Codex's patched faie2_tok.py (run from isolated_test/, never imports serve/ for the patched side).
T1 qwen35 regression: patched vs live tokenizer on the Q6_K GGUF must give identical ids and identical chat render.
T2 lfm2: patched tokenizer ids vs llama.cpp b11960 llama-tokenize (reference) on sample strings."""
import importlib.util, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = r"E:\ABU\FAIE2"
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
patched = load("tok_patched", os.path.join(HERE, "faie2_tok.py"))
live = load("tok_live", os.path.join(ROOT, "serve", "faie2_tok.py"))
Q6 = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"
LFM = r"E:\ABU\MODELS\llm\lfm2.5-2.6b\LFM2.5-2.6B-Q4_K_M.gguf"
cache = os.path.join(HERE, "tok_cache"); os.makedirs(cache, exist_ok=True)
SAMPLES = ["Hello, world!", "def f(x):\n    return x**2  # square\n", "The year 2026 has 365 days; 12345678 tokens.",
           "naïve café — 東京 🙂 ﷺ", "  leading spaces\n\n\ttabs\r\nCRLF", "I'm can't we'll they'd", "<|im_start|>user\nhi<|im_end|>"]
prompts = json.load(open(os.path.join(ROOT, "bench", "lanes_code_prompts.json"), encoding="utf-8"))
res = {}
lt = live.QwenTokenizer(Q6)                       # live: uses serve/ cache (read-only)
pt = patched.QwenTokenizer(Q6, cache_dir=cache)   # patched: builds from the GGUF into isolated cache
texts = SAMPLES + [lt.decode(ids) for _, ids in prompts]
diff = [i for i, s in enumerate(texts) if lt.encode(s) != pt.encode(s)]
msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Write hello world in C."}]
r_live = lt.template.render(messages=msgs, add_generation_prompt=True); r_pat = pt.template.render(messages=msgs, add_generation_prompt=True)
res["T1_qwen35"] = {"texts": len(texts), "id_mismatches": diff, "render_equal": r_live == r_pat, "pass": not diff and r_live == r_pat}
print("T1", res["T1_qwen35"], flush=True)
try:
    lf = patched.QwenTokenizer(LFM, cache_dir=cache); res["T2_lfm2_construct"] = {"ok": True}
except Exception as e:
    res["T2_lfm2_construct"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    print("T2 construct FAILED:", res["T2_lfm2_construct"]["error"], flush=True)
    from tokenizers import Tokenizer   # ids-only check from the tokenizer.json the patch saved before failing
    class _T: pass
    lf = _T(); _tk = Tokenizer.from_file(os.path.join(cache, os.path.splitext(os.path.basename(LFM))[0] + ".tokenizer.json"))
    lf.encode = lambda s: _tk.encode(s, add_special_tokens=False).ids
exe = r"E:\ABU\MODELS\runtime\llama-b11960-cuda13\llama-tokenize.exe"
mism = []
for s in SAMPLES:
    out = subprocess.run([exe, "-m", LFM, "-p", s, "--ids", "--log-disable", "--no-bos"], capture_output=True, text=True, encoding="utf-8")
    line = [l for l in out.stdout.strip().splitlines() if l.startswith("[")]
    ref = json.loads(line[-1]) if line else None
    mine = lf.encode(s)
    if ref != mine: mism.append({"text": s, "ref": ref, "mine": mine, "stderr": out.stderr[-300:] if ref is None else ""})
res["T2_lfm2"] = {"samples": len(SAMPLES), "mismatches": mism, "ids_pass": not mism, "pass": (not mism) and res["T2_lfm2_construct"]["ok"]}
print("T2", json.dumps(res["T2_lfm2"], ensure_ascii=False)[:1500], flush=True)
json.dump(res, open(os.path.join(HERE, "tok_test_result.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
