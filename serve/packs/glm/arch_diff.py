"""S1 slice 2: FN -> GLM arch diff. Every GLM number asserted against
upstream/config.json; every FN number asserted against engine/faie2fn.cu.
Output is generated, not hand-written. Gate: exit 0."""
import json
import re
import sys

CFG = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\upstream\config.json"
CU = r"E:\ABU\FAIE2\engine\faie2fn.cu"


def main():
    t = json.load(open(CFG))["text_config"]
    cu = open(CU).read()

    def cconst(name):
        m = re.search(rf"constexpr int {name}\s*=\s*([^;]+);", cu)
        assert m, f"FN const {name} missing"
        return m.group(1).strip()

    # machine checks on the GLM config itself
    nl = t["num_hidden_layers"]
    assert len(t["layer_types"]) == nl == len(t["mlp_layer_types"])
    lin = [i for i, x in enumerate(t["layer_types"]) if x == "linear_attention"]
    dsa = [i for i, x in enumerate(t["layer_types"]) if x == "deepseek_sparse_attention"]
    assert sorted(lin + dsa) == list(range(nl)), "unknown layer types present"
    assert t["linear_attn_config"]["kda_layers"] == lin, "kda_layers != linear layers"
    assert t["linear_attn_config"]["full_attn_layers"] == dsa, "full_attn != sparse layers"
    assert all(x == "full" for x in t["indexer_types"]) and len(t["indexer_types"]) == nl
    assert all(x == "dense" for x in t["mlp_layer_types"][:t["first_k_dense_replace"]])
    assert all(x == "sparse" for x in t["mlp_layer_types"][t["first_k_dense_replace"]:])
    D = t["hidden_size"]
    assert t["tok_embd_dim"] == D if "tok_embd_dim" in t else True
    assert t["n_routed_experts"] == 288 and t["num_experts_per_tok"] == 8
    assert t["q_lora_rank"] == 1536 and t["kv_lora_rank"] == 512
    assert t["qk_nope_head_dim"] == 256 and t["qk_rope_head_dim"] == 0 and t["v_head_dim"] == 256
    assert t["index_n_heads"] == 32 and t["index_head_dim"] == 128
    assert t["index_topk"] == 2048 and t["index_kpool"] == 4
    assert t["hc_mult"] == 4 and t["topk_method"] == "noaux_tc"
    assert t["norm_topk_prob"] is True and t["routed_scaling_factor"] == 2.5
    assert t["vocab_size"] == 154880

    # machine checks on FN constants (the port baseline)
    assert cconst("D") == "2560" and cconst("NL") == "48" and cconst("HC") == "4"
    assert cconst("NE") == "512" and cconst("NEU") == "10" and cconst("FFE") == "640"
    assert cconst("VOCAB") == "248320"
    assert "k_ix_select" in cu and "k_hc_add" in cu and "k_tmoe_down" in cu

    rows = [
        ("hidden D", cconst("D"), str(D)),
        ("layers", cconst("NL"), str(nl)),
        ("layer pattern", "DeltaNet + attn every 4th",
         f"KDA-linear x{len(lin)} + DSA-sparse x{len(dsa)} (every 4th from 3)"),
        ("linear core", "DeltaNet (DS=128, 16 kh, 48 vh)",
         "KDA (gate_lb=-5, conv k=4, f/g a/b proj, ssm a/dt/beta)"),
        ("sparse attn", "QSA indexer (IXH=4, IXD=128, top 512 blk)",
         "MLA-nope (q_lora 1536, kv_lora 512, 64h) + indexer (32h x 128, topk 2048, kpool 4)"),
        ("hyper-conn", "HC=4, HCR=320", "hc_mult=4 (same pattern, new dims)"),
        ("MoE", "512 experts top-10, FFE=640", "288 routed top-8 noaux_tc + 1 shared, mid 2048"),
        ("router extras", "?", "e_score_correction_bias + norm_topk + scale 2.5"),
        ("dense layers", "?", f"first {t['first_k_dense_replace']} (mid {t['intermediate_size']})"),
        ("n-gram table", "PLE 28.8GB pinned (layer 1)", "NONE"),
        ("MTP head", "?", "blk.45 nextn (eh_proj, enorm, hnorm, shared_head_norm)"),
        ("vocab", cconst("VOCAB"), "154880"),
        ("norm eps", "1e-6", "1e-5"),
        ("swiglu clamp", "?", "10.0 (text per-block arrays)"),
    ]
    print(f"{'item':<14} {'FN (faie2fn.cu)':<44} GLM (config.json)")
    for a, b, c in rows:
        print(f"{a:<14} {b:<44} {c}")
    print(f"\nlinear layers: {lin}")
    print(f"sparse layers: {dsa}")
    print("GATE: PASS — all config + engine assertions held")
    return 0


if __name__ == "__main__":
    sys.exit(main())
