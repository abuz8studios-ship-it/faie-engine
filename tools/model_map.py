#!/usr/bin/env python3
"""FAIE model map.

Finds every model on every local drive, reads each file's own header (GGUF key/values + tensor
table, safetensors header, config.json, adapter_config.json, Ollama manifests), groups shards,
marks what is loaded right now, and maps every architecture to FAIE and to the llama.cpp door.

Read-only. Writes only into --out. Never opens cloud-only (OneDrive / iCloud placeholder) files.
Stdlib only, Python 3.8+.

  py -3 -I E:\\ABU\\FAIE2\\tools\\model_map.py                 every fixed + removable drive
  py -3 -I E:\\ABU\\FAIE2\\tools\\model_map.py --roots E:\\ G:\\  chosen roots only

Output (default E:\\ABU\\FAIE2\\registry\\model_map): MODEL_MAP.md, models.json, models.csv
"""
import argparse, csv, json, os, re, struct, subprocess, sys, time, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

FAIE = Path(r"E:\ABU\FAIE2")
SKIP = {"windows", "$recycle.bin", "system volume information", "node_modules", ".git", "__pycache__",
        "site-packages", "dist-packages", "winsxs", "abu_crm_forensic", ".npm", ".cargo", ".rustup",
        "recovery", "perflogs", "$windows.~bt", "$winreagent", "config.msi", ".gradle", "_cacache",
        "$sysreset", "msocache", "windowsapps"}
EXT = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".engine", ".plan", ".trt",
       ".tflite", ".h5", ".keras", ".nemo", ".ggml", ".llamafile", ".pte"}
HF_BIN = re.compile(r"^(pytorch_model|model|adapter_model|diffusion_pytorch_model|consolidated)([-.].*)?\.bin$", re.I)
SHARD = re.compile(r"^(?P<stem>.+?)-(?P<i>\d{5})-of-(?P<n>\d{5})\.(gguf|safetensors)$", re.I)
TRAIN_STATE = re.compile(r"^(optimizer|scheduler|rng_state.*|scaler|training_args|trainer_state)\.(pt|pth|bin)$", re.I)
CKPT = re.compile(r"^(checkpoint|global_step|step|ckpt|epoch)[-_]?\d+$", re.I)
CLOUD = 0x1000 | 0x40000 | 0x400000          # OFFLINE | RECALL_ON_OPEN | RECALL_ON_DATA_ACCESS
REPARSE = 0x400
TEXT_ROLES = ("llm", "vlm", "drafter", "embedding")
STATUS_ORDER = ["served", "engine-built", "built-ungated", "arch-known", "planned", "vision-path",
                "adapter", "no-engine", "not-a-text-brain"]

# What FAIE can do per architecture, from E:\ABU\FAIE2 README.md, LOG.md, serve\BRAINS.md (2026-11-03..08).
# Files FAIE actually serves come from serve\brains.json (status served / engine-built).
ARCH_FAIE = {
    "qwen35": ("arch-known", "engine/faie2.cu (27B), wired to one file set"),
    "qwen4exp": ("arch-known", "engine/faie2fn.cu (Flash-Next), wired to one file set"),
    "glm5next": ("arch-known", "engine/core GLM (maya.exe)"),
    "glm5-next": ("arch-known", "engine/core GLM (maya.exe)"),
    "glm-dsa": ("arch-known", "engine/core GLM (maya.exe)"),
    "deepseek41": ("built-ungated", "engine/core ds4, built 11-05, never run on the cards"),
    "deepseek_v41": ("built-ungated", "engine/core ds4, built 11-05, never run on the cards"),
    "deepseek4": ("built-ungated", "engine/core ds4, built 11-05, never run on the cards"),
    "qwen35moe": ("planned", "Flash-Next family minus mHC/PLE/indexer (Ornith)"),
}

GT = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
      11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
      19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
      27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 42: "Q2_0"}
VT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


# ----------------------------------------------------------------------------------- headers
class Rd:
    def __init__(self, f):
        self.f = f

    def n(self, fmt):
        s = struct.calcsize(fmt)
        b = self.f.read(s)
        if len(b) < s:
            raise EOFError("truncated header")
        return struct.unpack(fmt, b)[0]

    def s(self, keep=True):
        k = self.n("<Q")
        if k > 1 << 26:
            raise ValueError("bad string length")
        if keep:
            return self.f.read(k).decode("utf-8", "replace")
        self.f.seek(k, 1)


def gval(r, t):
    if t == 8:
        return r.s()
    if t == 9:
        et, k = r.n("<I"), r.n("<Q")
        if et == 8:
            for _ in range(k):
                r.s(False)
            return "[%d strings]" % k
        if et not in VT:
            raise ValueError("array of type %d" % et)
        r.f.seek(struct.calcsize(VT[et]) * k, 1)
        return "[%d]" % k
    if t not in VT:
        raise ValueError("value type %d" % t)
    return r.n(VT[t])


def norm(name):
    name = re.sub(r"\.\d+(?=\.|$)", ".#", name)
    return name[:-7] if name.endswith(".weight") else name


def read_gguf(p, meta=True):
    with open(p, "rb", buffering=1 << 20) as f:
        r = Rd(f)
        if f.read(4) != b"GGUF":
            raise ValueError("no GGUF magic")
        ver, nt, nkv = r.n("<I"), r.n("<Q"), r.n("<Q")
        kv = {}
        for _ in range(nkv):
            k = r.s()
            v = gval(r, r.n("<I"))
            if meta:
                kv[k] = "[%d chars]" % len(v) if isinstance(v, str) and len(v) > 300 else v
        types, names, params = Counter(), set(), 0
        for _ in range(nt):
            name = r.s()
            dims = [r.n("<Q") for _ in range(r.n("<I"))]
            tt = r.n("<I")
            r.n("<Q")
            types[GT.get(tt, "T%d" % tt)] += 1
            names.add(norm(name))
            c = 1
            for d in dims:
                c *= d
            params += c
    return {"ver": ver, "tensors": nt, "kv": kv, "types": types, "names": names, "params": params}


def read_st(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 512 << 20:
            raise ValueError("safetensors header too big")
        h = json.loads(f.read(n))
    md = h.pop("__metadata__", None) or {}
    types, names, params = Counter(), set(), 0
    for k, v in h.items():
        types[v.get("dtype", "?")] += 1
        names.add(norm(k))
        c = 1
        for d in v.get("shape", []):
            c *= d
        params += c
    return {"tensors": len(h), "kv": md, "types": types, "names": names, "params": params}


def jload(p):
    try:
        with open(p, encoding="utf-8", errors="ignore") as f:
            return json.load(f)
    except Exception:
        return None


# ----------------------------------------------------------------------------------- walk
def drives():
    if os.name != "nt":
        return ["/"]
    import ctypes
    k = ctypes.windll.kernel32
    m, out = k.GetLogicalDrives(), []
    for i in range(26):
        if m >> i & 1:
            d = "%s:\\" % chr(65 + i)
            if k.GetDriveTypeW(ctypes.c_wchar_p(d)) in (2, 3):
                out.append(d)
    return out


class Scan:
    def __init__(self, min_b):
        self.min_b, self.dirs, self.bundles = min_b, {}, []
        self.ollama, self.cloud, self.ndirs, self.denied = set(), [], 0, 0

    def walk(self, root):
        stack = [root]
        while stack:
            d = stack.pop()
            try:
                ents = list(os.scandir(d))
            except OSError:
                self.denied += 1
                continue
            self.ndirs += 1
            if self.ndirs % 25000 == 0:
                print("  %7d folders  %s" % (self.ndirs, d[:110]), flush=True)
            names = {e.name.lower() for e in ents}
            if "manifests" in names and "blobs" in names:
                self.ollama.add(d)
            conf = "config.json" in names
            cand, raw = [], []
            for e in ents:
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name.lower() in SKIP:
                            continue
                        if getattr(e.stat(follow_symlinks=False), "st_file_attributes", 0) & REPARSE:
                            continue                     # junctions, OneDrive roots, loops
                        stack.append(e.path)
                        continue
                    ext = os.path.splitext(e.name)[1].lower()
                    if ext not in EXT:
                        continue
                    if e.is_symlink() and os.path.isdir(e.path):
                        continue
                    if getattr(e.stat(follow_symlinks=False), "st_file_attributes", 0) & CLOUD:
                        self.cloud.append(e.path)
                        continue
                    st = os.stat(e.path)                 # follows HF-cache symlinks
                    rec = (e.name, e.path, st.st_size, (st.st_dev, st.st_ino))
                    if ext == ".bin" and not (HF_BIN.match(e.name) or conf):
                        raw.append(rec)
                        if st.st_size >= 256 << 20:
                            cand.append(rec)
                        continue
                    floor = 1 << 20 if ext in (".gguf", ".onnx") else self.min_b
                    if st.st_size >= floor:
                        cand.append(rec)
                except OSError:
                    pass
            big = sum(r[2] for r in raw)
            if len(raw) >= 16 and big >= 1 << 30:
                self.bundles.append((d, len(raw), big))
                inbundle = {r[1] for r in raw}
                cand = [c for c in cand if c[1] not in inbundle]
            if cand:
                self.dirs[d] = {"files": cand, "conf": conf, "names": names}


# ----------------------------------------------------------------------------------- classify
FOLDER_ROLE = {"lora": "lora", "loras": "lora", "vae": "vae", "vae_approx": "vae", "checkpoints": "diffusion-checkpoint",
               "unet": "diffusion", "diffusion_models": "diffusion", "text_encoders": "text-encoder",
               "clip_vision": "vision-encoder", "clip": "text-encoder", "controlnet": "controlnet",
               "upscale_models": "upscaler", "ipadapter": "ip-adapter", "insightface": "face", "instantid": "face",
               "facerestore_models": "face", "sams": "segmentation", "sam2": "segmentation", "rembg": "segmentation",
               ".u2net": "segmentation", "birefnet": "segmentation", "audio_encoders": "audio", "rvc": "audio-voice",
               "voicebank": "audio-voice", "whisper": "audio-asr", "tts": "audio-tts", "triposr": "3d",
               "freesplatter": "3d", "freesplatter-models": "3d", "style_models": "style", "gligen": "diffusion",
               "hypernetworks": "lora", "photomaker": "face", "latent_upscale_models": "upscaler"}
GGUF_EMB = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "xlm-roberta", "modern-bert", "neo-bert"}
GGUF_TXT_ENC = {"t5", "t5encoder", "umt5"}
GGUF_DIFF = {"flux", "sd1", "sdxl", "sd3", "aura", "lumina2", "hidream", "qwen_image", "chroma", "cosmos"}
GGUF_VIDEO = {"wan", "ltxv", "hyvid", "mochi"}


def folder_role(path):
    for part in reversed(Path(path).parts[:-1]):
        r = FOLDER_ROLE.get(part.lower())
        if r:
            return r
    return None


def name_role(names):
    j = "\n".join(names)
    if re.search(r"lora_(a|b|up|down)|\.lora\.|lora_unet|lora_te", j, re.I):
        return "lora"
    if "double_blocks" in j or "single_blocks" in j:
        return "diffusion"
    if j.startswith("model.diffusion_model") or "\nmodel.diffusion_model" in j:
        return "diffusion-checkpoint"
    if "patch_embedding" in j and "cross_attn" in j:
        return "diffusion-video"
    if "decoder.conv_in" in j or "first_stage_model" in j or "decoder.up_blocks" in j:
        return "vae"
    if "encoder.block.#.layer" in j:
        return "text-encoder"
    if "text_model.encoder" in j:
        return "text-encoder"
    if re.search(r"(model\.)?layers\.#\.(self_attn|attention|mixer)", j):
        return "llm"
    if "vision_model" in j:
        return "vision-encoder"
    return None


def classify(e, h, cfg, adapter):
    low = e["dir"].lower() + "\\" + e["name"].lower()
    if e["kind"] == "bundle":
        return "raw-bin-bundle", "folder"
    if any(CKPT.match(p) for p in Path(e["dir"]).parts):
        return "training-checkpoint", "folder"
    if all(TRAIN_STATE.match(os.path.basename(f)) for f in e["files"]):
        return "training-state", "name"
    if e["ext"] == ".gguf" or e["kind"] == "ollama":
        a = (e.get("arch") or "").lower()
        kv = h.get("kv", {}) if h else {}
        if a == "clip" or "mmproj" in low:
            return "mmproj", "header"
        if a in GGUF_EMB or any(k.endswith(".pooling_type") for k in kv):
            return "embedding", "header"
        if a in GGUF_TXT_ENC:
            return "text-encoder", "header"
        if a in GGUF_VIDEO:
            return "diffusion-video", "header"
        if a in GGUF_DIFF:
            return "diffusion", "header"
        if a == "dflash" or re.search(r"(^|[\\/_-])(mtp|draft|dflash)", low):
            return "drafter", "header"
        if any(".vision." in k or k.startswith("clip.") for k in kv):
            return "vlm", "header"
        return ("llm", "header") if a else ("unknown", "none")
    if adapter is not None:
        return "lora", "adapter_config.json"
    if cfg:
        cls = str(cfg.get("_class_name", ""))
        arcs = " ".join(cfg.get("architectures") or [])
        if cls:
            if "Autoencoder" in cls:
                return "vae", "config"
            if re.search(r"3D|Wan|LTX|Hunyuan|Mochi|CogVideo|Video", cls):
                return "diffusion-video", "config"
            if "ControlNet" in cls:
                return "controlnet", "config"
            return "diffusion", "config"
        if "Whisper" in arcs:
            return "audio-asr", "config"
        if re.search(r"T5EncoderModel|CLIPTextModel|UMT5Encoder", arcs):
            return "text-encoder", "config"
        if re.search(r"(CLIP|Siglip)VisionModel", arcs):
            return "vision-encoder", "config"
        if re.search(r"ForCausalLM|LMHeadModel|ForConditionalGeneration|Model$", arcs):
            if any(k in cfg for k in ("vision_config", "visual", "vision_tower")):
                return "vlm", "config"
            if re.search(r"Bert|Roberta|Embedding|Nomic", arcs):
                return "embedding", "config"
            return "llm", "config"
    r = folder_role(e["files"][0])
    if r:
        return r, "folder"
    r = name_role(h["names"]) if h else None
    if r:
        return r, "tensor names"
    if re.search(r"wan|ltx|hunyuan.?video|cogvideo|mochi", low):
        return "diffusion-video", "name"
    if re.search(r"flux|sdxl|sd3|stable.?diffusion|sd_?1\.5", low):
        return "diffusion", "name"
    if re.search(r"whisper|kokoro|piper|xtts|chatterbox|f5.?tts|voice", low):
        return "audio", "name"
    return {".onnx": "onnx-other", ".pt": "torch-other", ".pth": "torch-other", ".ckpt": "torch-other"}.get(e["ext"], "other"), "none"


def signature(names, kv):
    j = "\n".join(names)
    flags = []
    for flag, pat in (("moe", r"_exps|\.experts\.|experts\.#|ffn_gate_inp"), ("shared-expert", r"_shexp|shared_expert"),
                      ("mla", r"kv_a_mqa|kv_a_proj|q_a_proj|attn_q_a"), ("ssm", r"ssm_|mamba|A_log|\.mixer\."),
                      ("short-conv", r"shortconv|conv1d|\.conv\.|_conv"), ("indexer", r"indexer"),
                      ("per-layer-emb", r"per_layer|altup|laurel"), ("mtp/nextn", r"nextn|\bmtp|\.mtp\."),
                      ("hyper-conn", r"\.hc_|hyper"), ("vision-in-file", r"(^|\n)(v\.|vision|visual|model\.vision)"),
                      ("audio-in-file", r"(^|\n)(a\.|audio)")):
        if re.search(pat, j):
            flags.append(flag)
    if any(k.endswith("sliding_window") for k in kv):
        flags.append("sliding-window")
    return flags


# ----------------------------------------------------------------------------------- entries
def fill(e, h, cfg):
    kv = h.get("kv", {}) if h else {}
    if h:
        e["tensors"] = h["tensors"]
        e["params_b"] = round(h["params"] / 1e9, 3) if h["params"] else None
        e["quant"] = ", ".join("%s:%d" % t for t in h["types"].most_common(5))
    if e["ext"] == ".gguf" or e["kind"] == "ollama":
        a = kv.get("general.architecture")
        e["arch"] = a
        e["model_name"] = kv.get("general.name")
        g = lambda k: kv.get("%s.%s" % (a, k))
        e.update(layers=g("block_count"), hidden=g("embedding_length"), ctx=g("context_length"),
                 experts=g("expert_count"), experts_used=g("expert_used_count"),
                 heads=g("attention.head_count"), kv_heads=g("attention.head_count_kv"))
        e["meta"] = {k: v for k, v in kv.items() if not k.startswith("tokenizer.")}
    elif cfg:
        tc = cfg.get("text_config") or cfg.get("llm_config") or cfg.get("language_config") or cfg
        first = lambda *ks: next((tc.get(k) for k in ks if tc.get(k) is not None), None)
        e["arch"] = cfg.get("model_type") or cfg.get("_class_name")
        e["architectures"] = cfg.get("architectures")
        e.update(layers=first("num_hidden_layers", "n_layer", "num_layers"), hidden=first("hidden_size", "d_model", "n_embd"),
                 ctx=first("max_position_embeddings", "seq_length"),
                 experts=first("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"),
                 experts_used=first("num_experts_per_tok", "moe_k", "top_k"),
                 heads=first("num_attention_heads"), kv_heads=first("num_key_value_heads"))
    elif kv:
        e["arch"] = kv.get("modelspec.architecture") or kv.get("ss_base_model_version")


def mk(kind, d, files, info):
    first = files[0][0]
    m = SHARD.match(first)
    e = {"kind": kind, "dir": d, "files": [f[1] for f in files], "n_files": len(files),
         "bytes": sum(f[2] for f in files), "drive": d[:2].upper(), "ext": os.path.splitext(first)[1].lower(),
         "name": m.group("stem") if m else os.path.splitext(first)[0]}
    if m:
        e["shards"] = "%d/%d" % (len(files), int(m.group("n")))
        e["complete"] = len(files) == int(m.group("n"))
    h = cfg = adapter = None
    try:
        if e["ext"] == ".gguf":
            h = read_gguf(files[0][1])
            for f in files[1:]:
                x = read_gguf(f[1], meta=False)
                h["types"] += x["types"]
                h["names"] |= x["names"]
                h["params"] += x["params"]
                h["tensors"] += x["tensors"]
        elif e["ext"] == ".safetensors":
            for f in files:
                x = read_st(f[1])
                if h is None:
                    h = x
                else:
                    h["types"] += x["types"]
                    h["names"] |= x["names"]
                    h["params"] += x["params"]
                    h["tensors"] += x["tensors"]
        if kind == "hf":
            cfg = jload(os.path.join(d, "config.json"))
            parts = Path(d).parts
            e["name"] = next((p[8:].replace("--", "/") for p in parts if p.startswith("models--")), Path(d).name)
        if "adapter_config.json" in info.get("names", ()):
            adapter = jload(os.path.join(d, "adapter_config.json")) or {}
            e["base_model"] = adapter.get("base_model_name_or_path")
    except Exception as x:
        e["error"] = "%s: %s" % (type(x).__name__, str(x)[:140])
    fill(e, h, cfg)
    e["role"], e["role_source"] = classify(e, h, cfg, adapter)
    e["_names"] = h["names"] if h else set()
    e["_kv"] = h["kv"] if h else {}
    e["_types"] = h["types"] if h else Counter()
    return e


def group(scan, seen):
    out = []
    for d, info in scan.dirs.items():
        files = [f for f in info["files"] if f[3] not in seen]
        for f in files:
            seen.add(f[3])
        if not files:
            continue
        gg = [f for f in files if f[0].lower().endswith(".gguf")]
        hf = [f for f in files if info["conf"] and f[0].lower().endswith((".safetensors", ".bin")) and not TRAIN_STATE.match(f[0])]
        rest = [f for f in files if f not in gg and f not in hf]
        for fs in bucket(gg).values():
            out.append(mk("gguf", d, fs, info))
        if hf:
            out.append(mk("hf", d, sorted(hf), info))
        for fs in bucket(rest).values():
            out.append(mk("file", d, fs, info))
    return out


def bucket(files):
    b = defaultdict(list)
    for f in files:
        m = SHARD.match(f[0])
        b[(m.group("stem") if m else f[0]).lower()].append(f)
    return {k: sorted(v) for k, v in b.items()}


def ollama_entries(scan, seen):
    roots = set(scan.ollama)
    for r in (os.environ.get("OLLAMA_MODELS"), os.path.join(os.path.expanduser("~"), ".ollama", "models")):
        if r and os.path.isdir(os.path.join(r, "manifests")) and os.path.isdir(os.path.join(r, "blobs")):
            roots.add(os.path.normpath(r))
    out = []
    for root in roots:
        man = os.path.join(root, "manifests")
        for d, _, fs in os.walk(man):
            for fn in fs:
                mp = os.path.join(d, fn)
                m = jload(mp)
                if not isinstance(m, dict):
                    continue
                parts = os.path.relpath(mp, man).replace("\\", "/").split("/")
                host, mid, tag = parts[0], parts[1:-1], parts[-1]
                name = ("/".join(mid[1:]) if host == "registry.ollama.ai" and mid[:1] == ["library"]
                        else "/".join([host] + mid)) + ":" + tag
                for L in m.get("layers", []):
                    mt = L.get("mediaType", "")
                    if not mt.endswith((".model", ".projector", ".adapter")):
                        continue
                    blob = os.path.join(root, "blobs", L.get("digest", "").replace(":", "-"))
                    try:
                        st = os.stat(blob)
                    except OSError:
                        continue
                    if (st.st_dev, st.st_ino) in seen:
                        continue
                    seen.add((st.st_dev, st.st_ino))
                    e = {"kind": "ollama", "dir": root, "files": [blob], "n_files": 1, "bytes": st.st_size,
                         "drive": root[:2].upper(), "ext": ".gguf", "name": name + ("" if mt.endswith(".model") else " (" + mt.rsplit(".", 1)[1] + ")")}
                    h = None
                    try:
                        h = read_gguf(blob)
                    except Exception as x:
                        e["error"] = "%s: %s" % (type(x).__name__, str(x)[:140])
                    fill(e, h, None)
                    e["role"], e["role_source"] = ("mmproj", "manifest") if mt.endswith(".projector") else \
                        ("lora", "manifest") if mt.endswith(".adapter") else classify(e, h, None, None)
                    e["_names"], e["_kv"], e["_types"] = (h["names"], h["kv"], h["types"]) if h else (set(), {}, Counter())
                    out.append(e)
    return out


# ----------------------------------------------------------------------------------- FAIE, door, live
def load_brains():
    m = {}
    b = jload(FAIE / "serve" / "brains.json") or {}
    for x in b.get("brains", []):
        if x.get("status") in ("served", "engine-built"):
            for f in x.get("files", []):
                m[os.path.normcase(f)] = (x["status"], "%s :%s" % (x.get("engine", ""), x.get("port")), x["id"])
    return m


def llamacpp_archs():
    for p in (FAIE / "engine/core/third_party/llama.cpp/src/llama-arch.cpp", Path(r"E:\ABU\llama.cpp\src\llama-arch.cpp")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        names = set(re.findall(r'\{\s*LLM_ARCH_\w+\s*,\s*"([^"]+)"\s*\}', txt))
        if names:
            return names, str(p)
    return set(), None


def faie_status(e, served):
    for f in e["files"]:
        h = served.get(os.path.normcase(f))
        if h:
            return h[0], h[1]
    if e["role"] == "mmproj":
        return "vision-path", "engine/core maya-vision (llama.cpp mtmd)"
    if e["role"] == "lora":
        return "adapter", "merge into its base to run"
    if e["role"] not in TEXT_ROLES:
        return "not-a-text-brain", ""
    a = (e.get("arch") or "").lower()
    if "minimax" in a:
        return "built-ungated", "engine/core mm3, built 11-05, never run on the cards"
    return ARCH_FAIE.get(a, ("no-engine", ""))


def live_procs():
    if os.name != "nt":
        return [], []
    ps = ("$p=Get-CimInstance Win32_Process | select ProcessId,Name,CommandLine;"
          "$l=Get-NetTCPConnection -State Listen -EA SilentlyContinue | select LocalPort,OwningProcess;"
          "$g=(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -EA SilentlyContinue).CounterSamples |"
          " ?{$_.CookedValue -gt 300MB} | select InstanceName,CookedValue;"
          "@{p=@($p);l=@($l);g=@($g)} | ConvertTo-Json -Depth 3 -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=180).stdout
        j = json.loads(out)
    except Exception as x:
        print("  live scan failed:", x, flush=True)
        return [], []
    ports, vram, pname, pcmd = defaultdict(set), Counter(), {}, {}
    for l in j.get("l") or []:
        ports[l.get("OwningProcess")].add(l.get("LocalPort"))
    for g in j.get("g") or []:
        m = re.match(r"pid_(\d+)_", g.get("InstanceName") or "")
        if m:
            vram[int(m.group(1))] += g.get("CookedValue") or 0
    procs = []
    for p in j.get("p") or []:
        pid, cl = p.get("ProcessId"), p.get("CommandLine") or ""
        pname[pid], pcmd[pid] = p.get("Name"), cl
        text = cl
        for jp in re.findall(r'[A-Za-z]:[\\/][^"\s]+\.(?:json|yaml|yml|ini|toml)', cl):
            try:
                with open(jp, encoding="utf-8", errors="ignore") as f:
                    text += "\n" + f.read(2_000_000)
            except OSError:
                pass
        text = text.lower().replace("\\\\", "\\").replace("/", "\\")
        if cl and re.search(r"\.(gguf|safetensors|onnx|bin|pth?|ckpt)\b|models?\\", text):
            procs.append({"pid": pid, "name": pname[pid], "ports": sorted(ports.get(pid, ())), "text": text,
                          "cmd": cl[:300], "vram_gb": round(vram.get(pid, 0) / 1e9, 1)})
    holders = sorted(({"pid": pid, "name": pname.get(pid, "?"), "vram_gb": round(v / 1e9, 1),
                       "ports": sorted(ports.get(pid, ())), "cmd": (pcmd.get(pid) or "")[:160]}
                      for pid, v in vram.items()), key=lambda x: -x["vram_gb"])
    return procs, holders


def ram_total():
    if os.name != "nt":
        return 0
    import ctypes

    class M(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
    m = M()
    m.dwLength = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.tp


def runnable(e, door, budget):
    r, k, a = e["role"], e["kind"], (e.get("arch") or "").lower()
    if e["faie"] in ("served", "engine-built"):
        return "FAIE native"
    if r in TEXT_ROLES:
        if e["ext"] == ".gguf" or k == "ollama":
            if e.get("complete") is False:
                return "incomplete download"
            if door and a not in door:
                return "nothing (llama.cpp lacks arch)"
            if budget and e["bytes"] > budget:
                return "door, bigger than VRAM+RAM"
            return "FAIE door (llama.cpp)" + ("" if door else " ?arch")
        return "convert to GGUF first"
    return {"mmproj": "eyes (loads with its brain)", "lora": "merge into its base",
            "training-checkpoint": "intermediate, not a brain", "training-state": "intermediate, not a brain",
            "raw-bin-bundle": "engine-specific pack"}.get(r) or ("Ollama" if k == "ollama" else
            "ComfyUI" if "comfyui" in e["dir"].lower() else "app-specific")


def ollama_loaded():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2) as r:
            return {m.get("name") for m in json.load(r).get("models", [])}
    except Exception:
        return set()


def gpus():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,power.draw",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    except Exception:
        return []


# ----------------------------------------------------------------------------------- output
def slug(s):
    return re.sub(r"[^a-z0-9.]+", "-", (s or "model").lower()).strip("-")[:90] or "model"


def gb(b):
    return round(b / 1e9, 2)


def write(out, entries, archs, holders, orphans, gpu, meta):
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "role", "arch", "runnable", "quant_new", "faie", "faie_engine", "door", "live", "model_name", "name", "params_b", "layers",
            "hidden", "experts", "experts_used", "ctx", "quant", "gb", "n_files", "shards", "complete", "kind", "drive",
            "dir", "dup_group", "base_model", "error"]
    with open(out / "models.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for e in entries:
            w.writerow(dict(e, gb=gb(e["bytes"]), live=";".join("%s:%s" % (l["name"], l["pid"]) for l in e.get("live", []))))
    clean = [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries]
    with open(out / "models.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "gpus": gpu, "architectures": archs, "loaded_not_found": orphans, "models": clean},
                  f, indent=1, default=str)

    L = []
    w = L.append
    tb = sum(e["bytes"] for e in entries)
    w("# FAIE model map\n")
    w("Generated %s by tools/model_map.py in %d s. Roots: %s. %d folders walked, %d unreadable, %d cloud-only files skipped."
      % (meta["when"], meta["secs"], " ".join(meta["roots"]), meta["dirs"], meta["denied"], meta["cloud"]))
    w("llama.cpp door architectures read from: %s (%d)\n" % (meta["door_src"], meta["door_n"]))
    w("**%d models, %.1f GB.** By role: %s\n" % (len(entries), tb / 1e9, ", ".join(
        "%s %d (%.0f GB)" % (r, n, sum(e["bytes"] for e in entries if e["role"] == r) / 1e9)
        for r, n in Counter(e["role"] for e in entries).most_common())))
    w("FAIE status of text brains: %s\n" % ", ".join("%s %d" % kv for kv in Counter(
        e["faie"] for e in entries if e["role"] in TEXT_ROLES).most_common()))

    w("## Loaded right now\n")
    w("GPUs: " + (" | ".join(gpu) or "nvidia-smi not available") + "\n")
    w("GPU memory by process (>0.3 GB):\n")
    for h in holders:
        w("- %s pid %s: %.1f GB VRAM, ports %s :: %s" % (h["name"], h["pid"], h["vram_gb"], ",".join(map(str, h["ports"])) or "-", h["cmd"][:120]))
    w("")
    live = [e for e in entries if e.get("live")]
    if live or orphans:
        w("| model | role | GB | process (pid) | ports |\n|---|---|---|---|---|")
        for e in live:
            for l in e["live"]:
                w("| %s | %s | %.1f | %s (%s) | %s |" % (e["name"], e["role"], e["bytes"] / 1e9, l["name"], l["pid"], ",".join(map(str, l["ports"]))))
        for o in orphans:
            w("| (not found in scan) %s | | | %s (%s) | %s |" % (o["cmd"][:90].replace("|", "/"), o["name"], o["pid"], ",".join(map(str, o["ports"]))))
    else:
        w("No model file is named in any running process command line or config.")
    w("")

    w("## Text brains (llm / vlm / drafter / embedding)\n")
    w("| id | role | arch | params B | GB | shards | runnable | FAIE | quant FAIE lacks | live | path |\n|---|---|---|---|---|---|---|---|---|---|---|")
    tx = sorted([e for e in entries if e["role"] in TEXT_ROLES],
                key=lambda e: (STATUS_ORDER.index(e["faie"]) if e["faie"] in STATUS_ORDER else 99, -e["bytes"]))
    for e in tx:
        w("| %s | %s | %s | %s | %.1f | %s | %s | %s | %s | %s | %s |" % (
            e["id"], e["role"], e.get("arch") or "?", e.get("params_b") or "", e["bytes"] / 1e9,
            e.get("shards", ""), e["runnable"], e["faie"], e.get("quant_new", ""), "yes" if e.get("live") else "", e["dir"]))
    w("")

    w("## Architectures: what FAIE has and what it still needs\n")
    w("Components = normalized tensor names (layer numbers as #) that appear in this architecture and in no architecture "
      "FAIE already serves in the same format. They are the kernels and wiring to add.\n")
    w("FAIE-proven GGUF quant types: %s\n" % " ".join(meta["faie_proven_quants"]))
    w("| arch | fmt | models | GB | FAIE | door | quant FAIE lacks | signature | components FAIE does not have yet |\n|---|---|---|---|---|---|---|---|---|")
    for a in archs:
        w("| %s | %s | %d | %.1f | %s | %s | %s | %s | %s |" % (a["arch"], a["fmt"], a["models"], a["gb"], a["faie"], a["door"], " ".join(a["quant_new"]),
          " ".join(a["signature"]), (", ".join(a["missing"][:14]) + (" ... +%d" % (len(a["missing"]) - 14) if len(a["missing"]) > 14 else "")) or "-"))
    w("")

    w("## Eyes and ears (mmproj, vision and audio encoders)\n")
    ee = [e for e in entries if e["role"] in ("mmproj", "vision-encoder", "audio", "audio-asr", "audio-tts", "audio-voice")]
    w("| name | role | arch / projector | GB | path |\n|---|---|---|---|---|")
    for e in sorted(ee, key=lambda e: -e["bytes"]):
        pj = (e.get("meta") or {}).get("clip.projector_type", "")
        w("| %s | %s | %s %s | %.2f | %s |" % (e["name"], e["role"], e.get("arch") or "", pj, e["bytes"] / 1e9, e["dir"]))
    w("")

    w("## Image, video, 3D and other models\n")
    other = [e for e in entries if e["role"] not in TEXT_ROLES and e not in ee]
    w("| role | count | GB |\n|---|---|---|")
    for r, n in Counter(e["role"] for e in other).most_common():
        w("| %s | %d | %.1f |" % (r, n, sum(e["bytes"] for e in other if e["role"] == r) / 1e9))
    w("\nLargest 30:\n\n| name | role | GB | path |\n|---|---|---|---|")
    for e in sorted(other, key=lambda e: -e["bytes"])[:30]:
        w("| %s | %s | %.1f | %s |" % (e["name"], e["role"], e["bytes"] / 1e9, e["dir"]))
    w("")

    dups = defaultdict(list)
    for e in entries:
        if e.get("dup_group"):
            dups[e["dup_group"]].append(e)
    w("## Duplicates (same file names and bytes in more than one place)\n")
    waste = sum(g[0]["bytes"] * (len(g) - 1) for g in dups.values())
    w("%d groups, %.1f GB in extra copies. Report only; deleting is Ahmad's call.\n" % (len(dups), waste / 1e9))
    for g in sorted(dups.values(), key=lambda g: -g[0]["bytes"] * (len(g) - 1))[:40]:
        w("- **%s** %.1f GB x%d: %s" % (g[0]["name"], g[0]["bytes"] / 1e9, len(g), " | ".join(x["dir"] for x in g)))
    w("")
    bad = [e for e in entries if e.get("error")]
    if bad:
        w("## Headers not read\n")
        for e in bad[:60]:
            w("- %s: %s" % (e["files"][0], e["error"]))
    (out / "MODEL_MAP.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------- main
def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="*")
    ap.add_argument("--out", default=str(FAIE / "registry" / "model_map"))
    ap.add_argument("--min-mb", type=float, default=8.0, help="smallest .safetensors/.pt/.ckpt/.bin counted (default 8)")
    ap.add_argument("--no-live", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    roots = a.roots or drives()
    print("FAIE model map | roots: %s" % " ".join(roots), flush=True)
    sc = Scan(int(a.min_mb * 1e6))
    for r in roots:
        print("walking %s" % r, flush=True)
        sc.walk(r)
    print("walked %d folders in %d s; reading headers of %d folders" % (sc.ndirs, time.time() - t0, len(sc.dirs)), flush=True)

    seen = set()
    entries = group(sc, seen)
    entries += ollama_entries(sc, seen)
    for d, n, b in sc.bundles:
        e = {"kind": "bundle", "dir": d, "files": [d], "n_files": n, "bytes": b, "drive": d[:2].upper(), "ext": ".bin",
             "name": "%s (%d raw .bin files)" % (Path(d).name, n), "_names": set(), "_kv": {}, "_types": Counter()}
        e["role"], e["role_source"] = "raw-bin-bundle", "folder"
        entries.append(e)

    served = load_brains()
    door, door_src = llamacpp_archs()
    ids = Counter()
    for e in entries:
        e["faie"], e["faie_engine"] = faie_status(e, served)
        a_ = (e.get("arch") or "").lower()
        if e["role"] in TEXT_ROLES or e["role"] == "mmproj":
            e["door"] = ("yes" if (a_ in door or e["role"] == "mmproj") else "no") if e["ext"] == ".gguf" or e["kind"] == "ollama" else "needs GGUF"
        else:
            e["door"] = ""
        base = slug(e.get("model_name") or e["name"])
        ids[base] += 1
        e["id"] = base if ids[base] == 1 else "%s-%d" % (base, ids[base])

    keys = defaultdict(list)
    for e in entries:
        if e["kind"] != "bundle":
            keys[(tuple(sorted(os.path.basename(f).lower() for f in e["files"])), e["bytes"])].append(e)
    for i, g in enumerate([g for g in keys.values() if len(g) > 1], 1):
        for e in g:
            e["dup_group"] = "dup%d" % i

    procs, holders = ([], []) if a.no_live else live_procs()
    loaded_ollama = ollama_loaded()
    matched = set()
    for e in entries:
        keys_ = [os.path.normcase(f) for f in e["files"]] + ([os.path.normcase(e["dir"]) + "\\"] if e["kind"] == "hf" else [])
        for p in procs:
            if any(k in p["text"] for k in keys_):
                e.setdefault("live", []).append({"pid": p["pid"], "name": p["name"], "ports": p["ports"], "vram_gb": p["vram_gb"]})
                matched.add(p["pid"])
        if e["kind"] == "ollama" and e["name"] in loaded_ollama:
            e.setdefault("live", []).append({"pid": "ollama", "name": "ollama", "ports": [11434], "vram_gb": ""})
    orphans = [{"pid": p["pid"], "name": p["name"], "ports": p["ports"], "cmd": p["cmd"], "vram_gb": p["vram_gb"]} for p in procs
               if p["pid"] not in matched and re.search(r"\.(gguf|safetensors)\b", p["text"]) and p["ports"]]

    gpu = [] if a.no_live else gpus()
    vram_total = sum(int(m) for g in gpu for m in re.findall(r"(\d+) MiB", g)[1:2]) * 1048576
    budget = vram_total + int(0.7 * ram_total()) if vram_total else 0
    proven = set()
    for e in entries:
        if e["faie"] in ("served", "engine-built") and e["ext"] == ".gguf":
            proven |= set(e["_types"])
    for e in entries:
        e["runnable"] = runnable(e, door, budget)
        if e["role"] in TEXT_ROLES and (e["ext"] == ".gguf" or e["kind"] == "ollama") and proven:
            e["quant_new"] = " ".join(sorted(set(e["_types"]) - proven))

    comp = defaultdict(lambda: {"names": set(), "kv": {}, "models": 0, "bytes": 0, "faie": Counter(), "door": Counter(),
                                "types": set(), "run": Counter()})
    for e in entries:
        if e["role"] in TEXT_ROLES and e.get("arch"):
            fmt = "gguf" if e["ext"] == ".gguf" or e["kind"] == "ollama" else "hf"
            c = comp[(fmt, str(e["arch"]).lower())]
            c["names"] |= e["_names"]
            c["kv"].update(e["_kv"])
            c["models"] += 1
            c["bytes"] += e["bytes"]
            c["faie"][e["faie"]] += 1
            c["door"][e["door"]] += 1
            c["types"] |= set(e["_types"])
            c["run"][e["runnable"]] += 1
    covered = defaultdict(set)
    for (fmt, arch), c in comp.items():
        if c["faie"]["served"] or c["faie"]["engine-built"]:
            covered[fmt] |= c["names"]
    archs = []
    for (fmt, arch), c in comp.items():
        best = min(c["faie"], key=lambda s: STATUS_ORDER.index(s) if s in STATUS_ORDER else 99)
        miss = [] if (c["faie"]["served"] or c["faie"]["engine-built"]) else sorted(
            n for n in c["names"] - covered[fmt] if not re.match(r"(output_norm|token_embd|output)$", n))
        archs.append({"arch": arch, "fmt": fmt, "models": c["models"], "gb": gb(c["bytes"]), "faie": best,
                      "door": c["door"].most_common(1)[0][0], "signature": signature(c["names"], c["kv"]), "missing": miss,
                      "quant_new": sorted(c["types"] - proven) if fmt == "gguf" and proven else [],
                      "runnable": dict(c["run"])})
    archs.sort(key=lambda a: (STATUS_ORDER.index(a["faie"]) if a["faie"] in STATUS_ORDER else 99, -a["gb"]))

    entries.sort(key=lambda e: (e["role"] not in TEXT_ROLES, -e["bytes"]))
    meta = {"when": time.strftime("%Y-%m-%d %H:%M"), "secs": int(time.time() - t0), "roots": roots, "dirs": sc.ndirs,
            "denied": sc.denied, "cloud": len(sc.cloud), "door_src": door_src, "door_n": len(door),
            "faie_brains_json": str(FAIE / "serve" / "brains.json"), "vram_gb": gb(vram_total),
            "ram_gb": gb(ram_total()), "door_budget_gb": gb(budget), "faie_proven_quants": sorted(proven)}
    out = Path(a.out)
    write(out, entries, archs, holders, orphans, gpu, meta)

    tx = [e for e in entries if e["role"] in TEXT_ROLES]
    print("\nDONE in %d s: %d models, %.1f GB | text brains %d | live %d" % (
        meta["secs"], len(entries), sum(e["bytes"] for e in entries) / 1e9, len(tx), sum(1 for e in entries if e.get("live"))))
    print("FAIE: " + ", ".join("%s %d" % kv for kv in Counter(e["faie"] for e in tx).most_common()))
    print("runnable: " + ", ".join("%s %d" % kv for kv in Counter(e["runnable"] for e in tx).most_common()))
    print("wrote %s\\MODEL_MAP.md, models.json, models.csv" % out, flush=True)


if __name__ == "__main__":
    main()
