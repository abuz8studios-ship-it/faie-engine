"""Model facts from the GGUF headers and config_text.json (read-only): shard sizes, parameter counts, layer mix.

Output: isnad/evidence/model_params.json
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
FAIE2 = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(FAIE2, "tests"))
from faie2 import gguf_reader  # noqa: E402

SH1 = (r"E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated\IQ3_XXS"
       r"\Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
SH2 = SH1.replace("00001-of", "00002-of")


def main(out=os.path.join(FAIE2, "isnad", "evidence", "model_params.json")):
    cfg = json.load(open(os.path.join(FAIE2, "flashnext", "config_text.json"), encoding="utf-8"))
    res = {"shards": {}, "config": {}}
    params = defaultdict(int)
    for shard, p in enumerate((SH1, SH2), 1):
        r = gguf_reader(p)
        n = b = 0
        for t in r.tensors:
            ne, nb = int(t.n_elements), int(t.n_bytes)
            n += ne
            b += nb
            name = t.name
            if shard == 2:  # shard 2 holds only the n-gram embedding table
                params["ngram_table"] += ne
                res["ngram_table_tensor"] = name
            elif "_exps" in name:
                params["routed_experts"] += ne
            elif "ngram" in name or name.startswith("ple") or ".ple" in name:
                params["ngram_ple"] += ne
            elif name in ("token_embd.weight",):
                params["token_embd"] += ne
            elif name in ("output.weight",):
                params["output"] += ne
            else:
                params["other"] += ne
        res["shards"][os.path.basename(p)] = {"file_bytes": os.path.getsize(p), "tensor_bytes": b, "params": n,
                                              "tensors": len(r.tensors)}
    total = sum(params.values())
    k, E = cfg["num_experts_per_tok"], cfg["num_experts"]
    # active per token: everything except routed experts and the n-gram/PLE table, plus k/E of the routed experts;
    # the n-gram table contributes only the looked-up rows (negligible) and is counted as 0 here.
    active = (total - params["routed_experts"] - params["ngram_table"] - params["ngram_ple"] - params["token_embd"]
              + params["routed_experts"] * k / E)
    L = cfg["num_hidden_layers"]
    attn = L // cfg["full_attention_interval"]
    res["params"] = dict(params)
    res["params_total"] = total
    res["params_active_per_token_est"] = int(active)
    res["config"] = {"layers": L, "attention_layers": attn, "deltanet_layers": L - attn,
                     "experts": E, "experts_per_token": k,
                     "shared_expert": cfg.get("shared_expert_intermediate_size", 0) > 0,
                     "hc_streams": cfg["hc_count"], "hidden_size": cfg["hidden_size"],
                     "residual_floats": cfg["hc_count"] * cfg["hidden_size"],
                     "residual_bytes": cfg["hc_count"] * cfg["hidden_size"] * 4,
                     "vocab": cfg["vocab_size"]}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
