"""Per-layer, per-component weight bytes read per decoded token, for the token map (read-only on the GGUF).

  python -I fn_layers_extract.py        -> writes fn_layers.js beside this file

Layers 0..25 on GPU0, 26..47 + LM head on GPU1 (split 26, FN_REPORT_2026-10-28 §1). Routed experts read 10 of 512
experts per layer, so 10/512 of each *_exps tensor. Measured card spans and hop are from FN_REPORT_2026-10-28 §1-§2.
"""
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, r"E:\ABU\FAIE2\tests")
from faie2 import gguf_reader  # noqa: E402

SH1 = (r"E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated\IQ3_XXS"
       r"\Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
SPLIT, K, E, VOCAB = 26, 10, 512, 248320


def group(rest):
    if "_exps" in rest:
        return "routed experts"
    if "_shexp" in rest:
        return "shared expert"
    if rest.startswith("ffn_gate_inp"):
        return "router"
    if rest.startswith("hc_"):
        return "hyper-connections"
    if rest.startswith(("ssm_out", "attn_output")):
        return "mixer out"
    if rest.startswith(("attn_", "ssm_", "ix_")):
        return "mixer in"
    return "norms & small"


layers = defaultdict(lambda: {"bytes": defaultdict(float), "kind": "deltanet"})
extra = {"embedding + n-gram": 0.0, "LM head": 0.0}
for t in gguf_reader(SH1).tensors:
    name, nb = t.name, int(t.n_bytes)
    m = re.match(r"blk\.(\d+)\.(.+?)(\.weight|\.bias)?$", name)
    if m:
        li, rest = int(m.group(1)), m.group(2)
        read = nb * K / E if "_exps" in rest else nb
        layers[li]["bytes"][group(rest)] += read
        if rest.startswith("attn_output") or rest == "attn_q":
            layers[li]["kind"] = "attention"
    elif name == "token_embd.weight":
        extra["embedding + n-gram"] += nb / VOCAB
    elif name.startswith("output"):
        extra["LM head"] += nb
    else:
        extra["embedding + n-gram"] += nb

out = {
    "source": os.path.basename(SH1),
    "split": SPLIT,
    "measured": {"gpu0_us": 2736, "gpu1_us": 2670, "hop_us": 2.78, "token_us": 5408,
                 "note": "FN_REPORT_2026-10-28 §1, median of 63 tokens, run 1; hop = both directions"},
    "old_hop_us": 233,
    "layers": [{"i": i, "card": 0 if i < SPLIT else 1, "kind": layers[i]["kind"],
                "bytes": {k: round(v) for k, v in layers[i]["bytes"].items()}} for i in sorted(layers)],
    "extra": {k: round(v) for k, v in extra.items()},
}
here = os.path.dirname(os.path.abspath(__file__))
dst = os.path.join(here, "fn_layers.js")
with open(dst, "w", encoding="utf-8") as fh:
    fh.write("window.FN = " + json.dumps(out) + ";\n")
# the page carries its data inline, so it works from file://, data: and on another device
page = os.path.join(here, "fn_token_map.html")
html = open(page, encoding="utf-8").read()
html = re.sub(r'<script id="fn-data">.*?</script>',
              lambda _: '<script id="fn-data">/* FN-DATA (written by fn_layers_extract.py) */ window.FN = '
              + json.dumps(out) + ";</script>", html, count=1, flags=re.S)
with open(page, "w", encoding="utf-8") as fh:
    fh.write(html)
tot = [sum(sum(L["bytes"].values()) for L in out["layers"] if L["card"] == c) for c in (0, 1)]
print(f"layers {len(out['layers'])}  attention {sum(1 for L in out['layers'] if L['kind'] == 'attention')}  "
      f"GPU0 layers {tot[0] / 1e9:.3f} GB  GPU1 layers {tot[1] / 1e9:.3f} GB  extra {out['extra']}")
print("groups:", sorted({g for L in out["layers"] for g in L["bytes"]}))
print("wrote", dst)
