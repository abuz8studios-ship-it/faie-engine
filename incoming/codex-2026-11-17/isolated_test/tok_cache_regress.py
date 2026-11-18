"""Before deploying the patched faie2_tok.py: for every cached tokenizer in serve/ (used by the live servers), the
patched module must load from the same cache and render the chat template identically to the live module."""
import importlib.util, json, os, sys
ROOT = r"E:\ABU\FAIE2"; HERE = os.path.dirname(os.path.abspath(__file__)); SERVE = os.path.join(ROOT, "serve")
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
live = load("tl", os.path.join(SERVE, "faie2_tok.py")); pat = load("tp", os.path.join(HERE, "faie2_tok.py"))
convs = [[{"role": "user", "content": "hi"}],
         [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}, {"role": "user", "content": "and 3+3?"}]]
out = {}
for f in sorted(os.listdir(SERVE)):
    if not f.endswith(".meta.json"): continue
    stem = f[:-len(".meta.json")]; fake = os.path.join(SERVE, stem + ".gguf")   # path only names the cache; files are read from cache
    a = live.QwenTokenizer(fake, cache_dir=SERVE); b = pat.QwenTokenizer(fake, cache_dir=SERVE)
    eq = all(a.render(c) == b.render(c) for c in convs)
    ids = a.encode("Hello world, 2026!") == b.encode("Hello world, 2026!")
    out[stem] = {"render_equal": eq, "ids_equal": ids}; print(stem, out[stem], flush=True)
json.dump(out, open(os.path.join(HERE, "tok_cache_regress_result.json"), "w"), indent=1)
print("PASS" if all(v["render_equal"] and v["ids_equal"] for v in out.values()) else "FAIL")
