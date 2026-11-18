import json, sys
sys.path.insert(0, r"E:\ABU\FAIE2\serve")
from faie2_tok import QwenTokenizer
tok = QwenTokenizer(r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf")
r = json.load(open(sys.argv[1]))
print("run2_identical_to_run1:", r.get("run2_identical_to_run1"), "| summaries:", [x["summary"] for x in r.get("runs", [])])
for k, v in list(r["cases"].items())[:3]:
    print("==", k, len(v["out"]), "tok:", repr(tok.decode(v["out"])[:300]))
