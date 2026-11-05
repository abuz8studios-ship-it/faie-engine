"""Writes a vocab-only GGUF (no tensors) from a GLM-5.3-Flash shard, renaming the architecture the way the pinned
llama.cpp knows it (glm5-next -> glm-dsa). Used by maya-vision, which only reads the tokenizer. Local only.
  python make_vocab_gguf.py <shard1.gguf> <out.gguf> [from_arch] [to_arch]"""
import sys
sys.path.insert(0, r"E:\ABU\FAIE2\engine\core\third_party\llama.cpp\gguf-py")
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src, out = sys.argv[1], sys.argv[2]
a_from = sys.argv[3] if len(sys.argv) > 3 else "glm5-next"
a_to = sys.argv[4] if len(sys.argv) > 4 else "glm-dsa"
r = GGUFReader(src)
w = GGUFWriter(out, a_to)
n = 0
for k, f in r.fields.items():
    if k in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture") or k.startswith("split."): continue
    key = k.replace(a_from + ".", a_to + ".", 1) if k.startswith(a_from + ".") else k
    t = f.types
    if t[0] == GGUFValueType.ARRAY:
        sub = t[-1]
        vals = [bytes(f.parts[i]).decode("utf-8") if sub == GGUFValueType.STRING else f.parts[i].tolist()[0] for i in f.data]
        w.add_array(key, vals)
    elif t[0] == GGUFValueType.STRING:
        w.add_string(key, bytes(f.parts[f.data[0]]).decode("utf-8"))
    else:
        w.add_key_value(key, f.parts[f.data[0]].tolist()[0] if hasattr(f.parts[f.data[0]], "tolist") else f.parts[f.data[0]], t[0])
    n += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out, n, "keys")
