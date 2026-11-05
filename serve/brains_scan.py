"""FAIE brain registry: every model on disk, the FAIE engine (if any) that serves its architecture, and its budget.

  python -I serve/brains_scan.py            -> writes serve/brains.json (read by fn_server.py for /v1/models)

Each model's architecture, layer/expert counts and bytes are read from its own files (GGUF header of shard 1, or
config.json + safetensors sizes), never typed in. What FAIE can do with an architecture comes from ENGINES below:
  served        a FAIE engine for it is built, gated and wired behind :8310 (it answers when its engine is loaded)
  engine-built  a FAIE engine exists and was gated, not wired into the front door by default
  building      FAIE engine work in progress (dir named)
  no-engine     on disk, no FAIE engine for this architecture yet
Budgets are the measured footprints where a gate measured them (cited), else weights bytes from disk (labelled).
"""
import glob
import json
import os
import struct
import sys
import time

ROOTS = [r"E:\ABU\MODELS\llm", r"G:\Models"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brains.json")
FAIE = r"E:\ABU\FAIE2"

# architecture -> FAIE engine. id = the public model id the front door answers to.
ENGINES = {
    "glm5-next": {
        "status": "served", "id": "glm-5.3-flash", "backend": "glm",
        "engine": "faie_glm2.exe --serve (engine/glm/faie_glm2.cu, faie_core.cuh, glm_cpu.cpp)",
        "server": "serve/faie_glm_server.py", "port": 8312, "launch": "serve/serve_glm.ps1",
        "budget": {"gpus": 2, "vram_gb_per_gpu": 30.5, "ram_gb_locked": 89.4,
                   "source": "HANDOFF 2: 2303/2307 expert slots 27.5 GB each + dense; 89.4 GB cold experts locked"},
        "measured": "11.31 tok/s served decode, 23.52 aggregate @16 lanes (HANDOFF 2d)",
        "prefer": "Q3_K_M_fixed",
    },
    "qwen4exp": {
        "status": "engine-built", "id": "qwen3.8-flash-next-faie2fn", "backend": "faie2fn",
        "engine": "engine/faie2fn.dll (in-process in a fn_server.py instance)", "server": "serve/fn_server.py", "port": 8311,
        "launch": "fn_server.py --port 8311 --config fn_backends.onecard.json (one card) or fn_backends.glm.json (two)",
        "budget": {"gpus": 2, "vram_gb_total": 47.5, "ram_gb_pinned": "n-gram (PLE) table",
                   "one_card": "GPU n + routed experts from pinned RAM (fn_backends.onecard.json)",
                   "source": "SHIPLOG_FN_SERVING_2026-10-27 fn_gpucheck: 47.5 GB + KV + snapshots"},
        "measured": "161-173 tok/s decode (HANDOFF_HOW_TO_RUN bench_fn gate)",
        "prefer": "IQ3_XXS",
    },
    "qwen35": {
        "status": "engine-built", "id": "qwen3.8-27b-faie2", "backend": "faie2",
        "engine": "engine/faie2.dll (tests/faie2.py)", "server": "serve/faie2_server.py", "port": 8300,
        "launch": "serve/serve_faie2.ps1 -Gpu N (one card)",
        "budget": {"gpus": 1, "vram_gb_per_gpu": "weights 22.4 + drafter 2.1 + KV", "source": "file sizes (not a gate)"},
        "only_files": ["Qwen3.8-27B-ABLITERATED-Q6_K.gguf"],
    },
    "deepseek_v41": {
        "status": "building", "id": "deepseek-v4.1-flash-1017", "backend": None,
        "engine": "engine/ds41/ (tensor map, architecture module, FAIE EXL3-recipe quantizer)",
        "budget": {"gpus": 2, "plan": "dense ~11 GiB resident + hot experts in VRAM, warm in RAM, cold + Engram on NVMe",
                   "source": "research/v41/V41_RESIDENCY_STUDY_2026-11-03.md (MODEL, not measured)"},
    },
    "qwen35moe": {
        "status": "planned", "id": "ornith-1.5-35b-a3b", "backend": None,
        "engine": "FN engine family (qwen4exp minus mHC/PLE/indexer); order step 3: small fast brain, then GLM drafter",
        "budget": {"gpus": 1, "plan": "weights 21.9 GB on one card, or attention on GPU + experts from RAM"},
    },
}


# files that are part of another brain (drafters, MTP heads), and arch spellings of the same family
COMPONENTS = {"dflash-Qwen3.8-27B-Q8_0.gguf": "qwen3.8-27b-faie2 (DFlash2 drafter)",
              "mtp-Qwen3.8-Flash-Next-Q8_0.gguf": "qwen3.8-flash-next-faie2fn (MTP head)"}
ALIASES = {"glm5next": "glm5-next"}


def gguf_kv(path, want=("general.architecture", "general.name", "block_count", "expert_count", "expert_used_count",
                        "embedding_length", "context_length", "general.file_type")):
    def rd(f, fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    def rs(f):
        n, = rd(f, "Q")
        return f.read(n).decode("utf-8", "replace")

    fixed = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rv(f, t, keep):
        if t == 8:
            return rs(f)
        if t == 9:
            et, n = rd(f, "IQ")
            if et in fixed and not keep:   # skip big arrays (tokenizer) without decoding them
                f.seek(n * struct.calcsize("<" + fixed[et]), 1)
                return None
            return [rv(f, et, keep) for _ in range(n)] if keep else [rv(f, et, False) for _ in range(n)] and None
        return rd(f, fixed[t])[0]

    out = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return None
        rd(f, "I")
        _, nkv = rd(f, "QQ")
        for _ in range(nkv):
            k = rs(f)
            t, = rd(f, "I")
            keep = any(k == w or k.endswith("." + w) for w in want)
            v = rv(f, t, keep)
            if keep:
                out[k.split(".")[-1] if not k.startswith("general.") else k] = v
    return out


def model_dirs():
    for root in ROOTS:
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.isdir(d):
                yield d


def entries(d):
    """One entry per distinct model in folder d (a GGUF set, or a safetensors checkpoint)."""
    found = []
    ggufs = [p for p in glob.glob(os.path.join(d, "**", "*.gguf"), recursive=True)
             if "mmproj" not in os.path.basename(p).lower() and ".cache" not in p]
    sets = {}
    for p in ggufs:
        b = os.path.basename(p)
        key = os.path.join(os.path.dirname(p), b.split("-0000")[0]) if "-of-0000" in b else p
        sets.setdefault(key, []).append(p)
    for key, files in sorted(sets.items()):
        files.sort()
        first = files[0]
        try:
            kv = gguf_kv(first)
        except (OSError, struct.error, KeyError, UnicodeDecodeError) as e:
            kv = {"error": f"{type(e).__name__}"}
        nb = sum(os.path.getsize(p) for p in files)
        m = os.path.basename(first).split("-of-")[0]
        m = m[:-5] if m.endswith(".gguf") else m
        m = m[:-6] if m[-6:-5] == "-" and m[-5:].isdigit() else m
        expect = None
        if "-of-" in os.path.basename(first):
            expect = int(os.path.basename(first).split("-of-")[1].split(".")[0])
        found.append({"format": "gguf", "files": files, "bytes": nb, "kv": kv or {},
                      "complete": expect is None or len(files) == expect, "shards": [len(files), expect], "stem": m})
    cfg = os.path.join(d, "config.json")
    st = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    if os.path.isfile(cfg) and st:
        with open(cfg, encoding="utf-8") as fh:
            c = json.load(fh)
        tc = c.get("text_config", c)
        found.append({"format": "safetensors", "files": [cfg] + st, "bytes": sum(os.path.getsize(p) for p in st),
                      "kv": {"general.architecture": c.get("model_type"), "block_count": tc.get("num_hidden_layers"),
                             "expert_count": tc.get("n_routed_experts") or tc.get("num_experts"),
                             "expert_used_count": tc.get("num_experts_per_tok"), "embedding_length": tc.get("hidden_size")},
                      "complete": True, "shards": [len(st), len(st)], "stem": os.path.basename(d)})
    return found


def main():
    brains = []
    for d in model_dirs():
        for e in entries(d):
            arch = e["kv"].get("general.architecture")
            eng = ENGINES.get(arch)
            if eng and eng.get("only_files") and not any(os.path.basename(p) in eng["only_files"] for p in e["files"]):
                eng = None
            if eng and eng.get("prefer") and eng["prefer"] not in e["files"][0]:
                eng = None   # another copy/quant of a served arch: the engine is wired to one file set
            b = {"id": eng["id"] if eng else e["stem"].lower(), "arch": arch, "name": e["kv"].get("general.name") or e["stem"],
                 "format": e["format"], "dir": d, "files": e["files"], "gb_on_disk": round(e["bytes"] / 1e9, 2),
                 "complete": e["complete"], "shards": e["shards"],
                 "layers": e["kv"].get("block_count"), "experts": e["kv"].get("expert_count"),
                 "experts_used": e["kv"].get("expert_used_count"), "hidden": e["kv"].get("embedding_length")}
            if eng:
                b.update({k: v for k, v in eng.items() if k not in ("id", "only_files", "prefer")})
            else:
                comp = COMPONENTS.get(os.path.basename(e["files"][0]))
                b.update({"status": "component" if comp else ("arch-known" if arch in ENGINES or arch in ALIASES
                                                               else "no-engine"), "backend": None,
                          "budget": {"weights_gb": round(e["bytes"] / 1e9, 2), "source": "file bytes (not a gate)"}})
            if not eng and comp:
                b["component_of"] = comp
            elif not eng and b["status"] == "arch-known":
                b["note"] = (f"same architecture as a FAIE engine ({ALIASES.get(arch, arch)}); the engine is wired to one "
                             "file set (dims/quant types), this file is not gated on it")
            if not e["complete"]:
                b["status"] = "incomplete-download"
            brains.append(b)
    ids = [b["id"] for b in brains]
    for i, b in enumerate(brains):   # make ids unique (two quants of one model)
        if ids.count(b["id"]) > 1 and b["status"] not in ("served", "engine-built", "building", "planned"):
            b["id"] = f"{b['id']}@{os.path.basename(b['dir'])}"
    doc = {"generated": time.strftime("%Y-%m-%d %H:%M"), "generator": "serve/brains_scan.py", "roots": ROOTS,
           "brains": brains}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    w = max(len(b["id"]) for b in brains)
    for b in brains:
        print(f"{b['id']:<{w}}  {str(b['arch']):<16} {b['status']:<19} {b['gb_on_disk']:>8.1f} GB  "
              f"L={b['layers']} E={b['experts']}/{b['experts_used']}")
    print(f"{len(brains)} models -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
