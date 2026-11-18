"""Huihui Q4_K_S and the Q6_K file must share the tokenizer (same token strings, eos), so prompts/refs are comparable."""
import sys; sys.path.insert(0, r"E:\ABU\FAIE2\tests")
from faie2 import gguf_reader
def toks(p):
    r = gguf_reader(p); f = r.fields["tokenizer.ggml.tokens"]
    return [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data], {k: int(r.fields[k].parts[-1][0]) for k in ("tokenizer.ggml.eos_token_id",) if k in r.fields}
a = toks(r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf")
b = toks(r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf")
print("n tokens", len(a[0]), len(b[0]), "identical", a[0] == b[0], "eos", a[1], b[1])
