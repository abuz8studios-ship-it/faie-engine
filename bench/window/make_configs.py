"""Build the window-only selector + front-door configs (copies; live configs untouched). 2026-11-18 Grok Bot."""
import json, copy
SEL = r"E:\ABU\FAIE2\registry\exclusive_models\selector.json"; FN = r"E:\ABU\FAIE2\serve\fn_backends.brains.json"
HUI = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf"
Q4 = {"qwen3.8-27b-faie2-q4v13": r"E:\ABU\FAIE2\engine\q4mix\faie2_q4mix_v13build.dll", "qwen3.8-27b-faie2-q4v15": r"E:\ABU\FAIE2\engine\faie2_q4mix.dll"}
s = json.load(open(SEL)); s["default_model"] = "qwen3.8-27b-faie2"   # no DeepSeek auto-load in the window
s["log_dir"] = r"E:\ABU\FAIE2\bench\window\selector_logs"
base = next(w for w in s["workers"] if w["model"] == "qwen3.8-27b-faie2")
for mid, dll in Q4.items():
    w = copy.deepcopy(base); w["id"] = mid; w["model"] = mid; w["env"]["FAIE2_DLL"] = dll
    a = w["argv"]; a[a.index("--alias") + 1] = mid; a += ["--model", HUI]; w["_doc"] = "window-only Q4 profile (same as qwen, Huihui Q4_K_S, q4mix DLL)"
    s["workers"].append(w)
s["workers"] = [w for w in s["workers"] if w["model"].startswith("qwen3.8-27b-faie2") and w["model"] != "qwen3.8-27b-faie2-262k"]   # window-only: no DeepSeek/GLM, so Hermes calls fail fast instead of forcing a model switch
json.dump(s, open(r"E:\ABU\FAIE2\bench\window\selector_window.json", "w"), indent=1)
f = json.load(open(FN))
for b in f["backends"]:
    if b["name"] == "faie2":
        for mid in Q4: b["models"][mid] = mid
json.dump(f, open(r"E:\ABU\FAIE2\bench\window\fn_window.json", "w"), indent=1)
print("ok", [w["model"] for w in s["workers"]][:3], list(Q4))

