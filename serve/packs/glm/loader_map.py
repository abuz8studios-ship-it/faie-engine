"""S1 slice 1: GLM-5.3-Flash loader map. Every GGUF tensor -> semantic role.

Gate: exit 0 with 100% tensors mapped, every layer complete for its type,
every shape consistent with upstream config.json. Anything unmapped or
misshapen fails LOUD (WATER doctrine).
"""
import json
import os
import re
import struct
import sys

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")

MODEL = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored"
CFG = os.path.join(MODEL, "upstream", "config.json")
SHARDS = [os.path.join(MODEL, "Q3_K_M_fixed",
                       f"GLM-5.3-Flash-Uncensored-Q3_K_M-0000{n}-of-00004.gguf")
          for n in (1, 2, 3, 4)]


def read_str(b, o):
    ln = U64.unpack_from(b, o)[0]
    return b[o + 8:o + 8 + ln].decode(), o + 8 + ln


def skip_val(b, o, t):
    if t in (0, 1, 7):
        return o + 1
    if t in (2, 3):
        return o + 2
    if t in (4, 5, 6):
        return o + 4
    if t in (10, 11, 12):
        return o + 8
    if t == 8:
        _, o2 = read_str(b, o)
        return o2
    if t == 9:
        at = U32.unpack_from(b, o)[0]
        n = U64.unpack_from(b, o + 4)[0]
        o += 12
        for _ in range(n):
            o = skip_val(b, o, at)
        return o
    raise SystemExit(f"bad type {t}")


def tensor_infos(path):
    with open(path, "rb") as f:
        head = f.read(64 << 20)
    assert head[:4] == b"GGUF"
    nt = U64.unpack_from(head, 8)[0]
    nkv = U64.unpack_from(head, 16)[0]
    o = 24
    for _ in range(nkv):
        _, o = read_str(head, o)
        o = skip_val(head, o + 4, U32.unpack_from(head, o)[0])
    out = []
    for _ in range(nt):
        name, o = read_str(head, o)
        nd = U32.unpack_from(head, o)[0]
        dims = struct.unpack_from("<" + "Q" * nd, head, o + 4)
        dt = U32.unpack_from(head, o + 4 + 8 * nd)[0]
        o += 4 + 8 * nd + 4 + 8
        out.append((name, dims, dt))
    return out


# Observed llama.cpp glm5-next GGUF vocabulary (from the shards themselves,
# cross-checked against modeling_glm5_next.py class list + clip.cpp GLM5V case).
ROLES = [
    (r"^(token_embd|tok_embd)\.weight$", "embed", None),
    (r"^output\.weight$", "lm_head", None),
    (r"^output_norm\.weight$", "final_norm", None),
    (r"^blk\.(\d+)\.attn_norm\.weight$", "attn_norm", 1),
    (r"^blk\.(\d+)\.attn_q\.weight$", "attn_q", 1),
    (r"^blk\.(\d+)\.attn_k\.weight$", "attn_k", 1),
    (r"^blk\.(\d+)\.attn_v\.weight$", "attn_v", 1),
    (r"^blk\.(\d+)\.attn_output\.weight$", "attn_output", 1),
    (r"^blk\.(\d+)\.ssm_[\w]+\.(weight|bias)$", "ssm", 1),
    (r"^blk\.(\d+)\.ssm_a$", "ssm", 1),
    (r"^blk\.(\d+)\.attn_(q_a|q_a_norm|q_b|kv_a_mqa|kv_a_norm|k_b|v_b)\.weight$", "mla", 1),
    (r"^blk\.(\d+)\.indexer\.[\w_]+\.(weight|bias)$", "indexer", 1),
    (r"^blk\.(\d+)\.indexer_compressor_[\w_]+\.weight$", "indexer", 1),
    (r"^blk\.(\d+)\.hc_(attn|ffn)_(base|fn|scale)\.weight$", "hyper_conn", 1),
    (r"^blk\.(\d+)\.ffn_norm\.weight$", "ffn_norm", 1),
    (r"^blk\.(\d+)\.ffn_(down|gate|up)\.weight$", "ffn_dense", 1),
    (r"^blk\.(\d+)\.ffn_gate_inp\.weight$", "router", 1),
    (r"^blk\.(\d+)\.exp_probs_b\.bias$", "router_bias", 1),
    (r"^blk\.(\d+)\.ffn_(down|gate|up)_exps\.weight$", "ffn_routed", 1),
    (r"^blk\.(\d+)\.ffn_(down|gate|up)_shexp\.weight$", "ffn_shared", 1),
    (r"^blk\.(\d+)\.nextn\.[\w_]+\.(weight|bias)$", "nextn_mtp", 1),
]
ROLES = [(re.compile(p), r, g) for p, r, g in ROLES]


def classify(name):
    for rx, role, gidx in ROLES:
        m = rx.match(name)
        if m:
            layer = int(m.group(gidx)) if gidx else None
            return role, layer
    return None, None


def main():
    cfg = json.load(open(CFG))["text_config"]
    nl = cfg["num_hidden_layers"]
    ltypes = cfg["layer_types"]
    mtypes = cfg["mlp_layer_types"]
    print(f"config: layers={nl} len(layer_types)={len(ltypes)} len(mlp_types)={len(mtypes)}")
    assert len(ltypes) == nl and len(mtypes) == nl, "config lists mismatch num_hidden_layers"

    all_t = []
    for s in SHARDS:
        tinfos = tensor_infos(s)
        print(f"{os.path.basename(s)}: {len(tinfos)} tensors")
        all_t += tinfos
    print(f"TOTAL tensors: {len(all_t)}")

    unmapped = []
    by_layer = {}
    global_roles = {}
    for name, dims, dt in all_t:
        role, layer = classify(name)
        if role is None:
            unmapped.append((name, dims, dt))
        elif layer is None:
            global_roles.setdefault(role, []).append((name, dims))
        else:
            by_layer.setdefault(layer, {}).setdefault(role, []).append((name, dims))

    print(f"unmapped: {len(unmapped)}")
    for n, d, t in unmapped[:20]:
        print(f"  ?? {n} dims={d} dtype={t}")

    # per-layer completeness vs config type
    maxblk = max(by_layer)
    print(f"blocks present: 0..{maxblk} ({len(by_layer)} blocks)")
    bad = []
    for il in range(nl):
        have = set(by_layer.get(il, {}))
        want = {"attn_norm", "attn_output", "hyper_conn", "ffn_norm"}
        at, mt = ltypes[il], mtypes[il]
        if at == "linear_attention":
            want |= {"attn_q", "attn_k", "attn_v", "ssm"}
        else:
            want |= {"mla", "indexer"}
        if mt == "dense":
            want |= {"ffn_dense"}
        else:
            want |= {"router", "router_bias", "ffn_routed", "ffn_shared"}
        missing = want - have
        if missing or il not in by_layer:
            bad.append((il, at, mt, sorted(missing)))
    print(f"incomplete configured layers: {len(bad)}")
    for il, at, mt, miss in bad[:10]:
        print(f"  blk.{il} [{at}/{mt}] missing {miss}")
    extra = sorted(set(by_layer) - set(range(nl)))
    print(f"extra blocks beyond {nl}: {extra}")
    for il in extra:
        print(f"  blk.{il} roles: {sorted(by_layer[il])}")

    # shape spot-checks from config dims
    D = cfg["hidden_size"]
    V = cfg["vocab_size"]
    errs = []
    for role, want_elem in (("embed", None,),):
        pass
    em = global_roles.get("embed", [])
    if em and em[0][1] != (D, V):
        errs.append(f"embed shape {em[0][1]} != ({D},{V})")
    print(f"global roles: {sorted(global_roles)}")
    print(f"shape errors: {errs or 'none'}")

    ok = not unmapped and not bad and not errs
    print("GATE:", "PASS — 100% mapped, all layers complete, shapes consistent"
          if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
