"""DeepSeek-V4.1-Flash-1017 tensor map: every tensor in the master, its role, layer, dtype, shape, bytes and shard,
checked against the shapes the config implies (engine/ds41/ds41_config.py derives them; this file never types a shape).

  python -I engine/ds41/tensor_map.py      -> engine/ds41/tensor_map.json + TENSOR_MAP_2026-11-03.md (+ printed verdict)
"""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ds41_config import Cfg, expected_shapes  # noqa: E402
from st import Master, SIZE  # noqa: E402


def role(name):
    n = re.sub(r"\.\d+\.", ".N.", name)
    if name.startswith("vision.") or name.startswith("aligner.") or name.startswith("image_"):
        return "vision"
    if ".ffn.experts." in name:
        return "mtp_experts" if name.startswith("mtp.") else "routed_experts"
    if ".shared_experts." in name:
        return "shared_expert"
    if ".engram.embed." in name:
        return "engram_table"
    if ".engram." in name:
        return "engram_proj"
    if ".hc_" in name:
        return "hyper_connection"
    if ".ffn.gate." in name:
        return "router"
    if ".attn.indexer." in name:
        return "indexer"
    if ".attn.compressor." in name:
        return "compressor"
    if ".attn." in name:
        return "attention"
    if n.endswith("_norm.weight") or name == "norm.weight" or n.endswith(".norm.weight"):
        return "norm"
    if name in ("embed.weight", "head.weight"):
        return "embed_head"
    if name.startswith("mtp."):
        return "mtp_dspark"
    return "other"


def main():
    cfg = Cfg.load()
    M = Master()
    exp = expected_shapes(cfg)
    rows, bad, unexpected = [], [], []
    groups = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for name, (p, dt, shape, off, nb) in sorted(M.t.items()):
        r = role(name)
        lm = re.match(r"(layers|mtp)\.(\d+)\.", name)
        layer = (int(lm.group(2)) + (cfg.n_layers if lm.group(1) == "mtp" else 0)) if lm else None
        n_el = 1
        for s in shape:
            n_el *= s
        ok_bytes = n_el * SIZE[dt] == nb
        want = exp.get(name)
        if want is None and r != "vision":
            unexpected.append(name)
        elif want is not None and (tuple(want[0]) != shape or want[1] != dt):
            bad.append((name, shape, dt, want))
        if not ok_bytes:
            bad.append((name, shape, dt, "byte count"))
        rows.append({"name": name, "role": r, "layer": layer, "dtype": dt, "shape": shape, "bytes": nb,
                     "shard": os.path.basename(p), "offset": off})
        g = groups[r]
        g[0] += nb
        g[1] += 1
        g[2][dt] += nb
    missing = sorted(set(exp) - set(M.t))
    with open(os.path.join(HERE, "tensor_map.json"), "w", encoding="utf-8") as fh:
        json.dump({"master": M.root, "tensors": rows}, fh)
    tot = sum(g[0] for g in groups.values())
    lines = ["# DeepSeek-V4.1-Flash-1017 tensor map (engine/ds41/tensor_map.py, 2026-11-03)",
             f"Master `{M.root}`: {len(rows)} tensors, {tot / 2**30:.2f} GiB, 48 shards. Shapes checked against the "
             f"config (`ds41_config.expected_shapes`): **{len(exp) - len(missing)} / {len(exp)} expected tensors present, "
             f"{len(bad)} shape/dtype mismatches, {len(unexpected)} unexpected (non-vision), {len(missing)} missing.**", "",
             "| role | tensors | GiB | dtypes (GiB) |", "|---|---|---|---|"]
    for r, (nb, cnt, dts) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
        d = ", ".join(f"{k} {v / 2**30:.2f}" for k, v in dts.most_common())
        lines.append(f"| {r} | {cnt} | {nb / 2**30:.2f} | {d} |")
    lines += ["", "## One block (layer 2: kv + index source, compress ratio 2), every tensor", "",
              "| tensor | dtype | shape | bytes |", "|---|---|---|---|"]
    for x in rows:
        if x["layer"] == 2 and ".experts." not in x["name"]:
            lines.append(f"| `{x['name']}` | {x['dtype']} | {list(x['shape'])} | {x['bytes']:,} |")
    e0 = [x for x in rows if x["name"].startswith("layers.2.ffn.experts.0.")]
    lines += [f"| `layers.2.ffn.experts.{{0..{cfg.n_routed_experts - 1}}}.*` (one expert shown) | | | |"]
    for x in e0:
        lines.append(f"| `{x['name']}` | {x['dtype']} | {list(x['shape'])} | {x['bytes']:,} |")
    lines += ["", "## Layer roles from the config", "",
              "| layer | compress ratio | kv source | index source | engram | candidate source |", "|---|---|---|---|---|---|"]
    for i in range(cfg.n_layers):
        lines.append(f"| {i} | {cfg.compress_ratios[i]} | {'yes' if i in cfg.kv_source_layers else ''} | "
                     f"{'yes' if i in cfg.index_source_layers else ''} | {'yes' if i in cfg.engram_layer_ids else ''} | "
                     f"{'yes' if i == cfg.candidate_source_layer else ''} |")
    if bad or unexpected or missing:
        lines += ["", "## Mismatches", ""] + [f"- {b}" for b in bad] + [f"- unexpected `{u}`" for u in unexpected[:50]] \
                 + [f"- missing `{m}`" for m in missing[:50]]
    with open(os.path.join(HERE, "TENSOR_MAP_2026-11-03.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))
    print(f"mismatch {len(bad)} unexpected {len(unexpected)} missing {len(missing)}")
    for b in bad[:20]:
        print("BAD", b)
    for u in unexpected[:20]:
        print("UNEXPECTED", u)
    for m in missing[:20]:
        print("MISSING", m)
    return 0 if not (bad or unexpected or missing) else 1


if __name__ == "__main__":
    sys.exit(main())
