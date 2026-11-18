"""Interleaved A/B of qmma_test DLL builds on the whole-model shape groups (same groups/rotation as qmma_bench.py).
2026-11-18, Grok Bot. Each group: wait until GPU util <= QB_IDLE % (nvidia-smi, other tenants such as DeepSeek), then
REPS rounds alternating the DLLs, best per DLL. Usage: python qmma_ab.py <tag> <dllA> <dllB> [...]  -> qmma_ab_<tag>.json"""
import ctypes, json, os, sys, time, collections, subprocess
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
HERE = os.path.dirname(os.path.abspath(__file__))
tag, dlls = sys.argv[1], sys.argv[2:]
NT = int(os.environ.get("QB_NT", "8")); REPS = int(os.environ.get("QB_REPS", "5")); IDLE = int(os.environ.get("QB_IDLE", "5"))
GPU_IDX = os.environ.get("QB_SMI_IDX", "1")
vp, ci = ctypes.c_void_p, ctypes.c_int
libs = []
for d in dlls:
    l = ctypes.CDLL(os.path.join(HERE, d)); l.faie_qmma_test.argtypes = [ci, vp, ci, ci, vp, ci, vp, ci, ctypes.POINTER(ctypes.c_float)]; libs.append(l)
P = 'E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
r = GGUFReader(P)
groups = collections.OrderedDict()
for t in r.tensors:
    if len(t.shape) != 2 or t.name in ('token_embd.weight', 'output.weight') or not t.name.startswith('blk.'): continue
    if t.tensor_type.name not in ('Q8_0','Q3_K','Q4_K','Q5_K','Q6_K','IQ2_XS','IQ3_XXS','IQ4_NL','IQ3_S','IQ2_S','IQ4_XS'): continue
    groups.setdefault((t.tensor_type.name, int(t.shape[1]), int(t.shape[0])), []).append(t)
def util():
    o = subprocess.run(["nvidia-smi", "-i", GPU_IDX, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(o.strip() or 100)
def wait_idle(maxs=600):
    t0 = time.time(); n = 0
    while time.time() - t0 < maxs:
        if util() <= IDLE:
            n += 1
            if n >= 2: return time.time() - t0
        else: n = 0
        time.sleep(0.3)
    return -1
rng = np.random.default_rng(7)
x = (rng.standard_normal((8 * ((NT + 7) // 8), 17408)) * 0.5).astype(np.float16)
res = {"date": time.strftime('%Y-%m-%d %H:%M:%S'), "tag": tag, "dlls": dlls, "nt": NT, "reps": REPS, "idle_pct": IDLE,
       "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "groups": []}
tot = [0.0] * len(libs); by_fmt = collections.defaultdict(lambda: [0.0] + [0.0] * len(libs))
for (fmt, rows, cols), ts in groups.items():
    t = ts[0]; raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
    xs = np.ascontiguousarray(x[:, :cols]); y = np.zeros((NT, rows), np.float32); best = [1e9] * len(libs)
    waited = wait_idle(); u_after = None
    for _ in range(REPS):
        for i, l in enumerate(libs):
            ms = ctypes.c_float()
            assert l.faie_qmma_test(int(t.tensor_type), raw.ctypes.data, rows, cols, xs.ctypes.data, NT, y.ctypes.data, 40, ctypes.byref(ms)) == 0
            best[i] = min(best[i], ms.value)
    u_after = util()
    n = len(ts); g = {"fmt": fmt, "rows": rows, "cols": cols, "count": n, "MB": round(raw.nbytes / 1e6, 2), "idle_wait_s": round(waited, 1),
                      "util_after": u_after, "us": [round(b * 1e3, 1) for b in best], "GBps": [round(raw.nbytes / (b * 1e-3) / 1e9, 1) for b in best]}
    res["groups"].append(g); by_fmt[fmt][0] += n * raw.nbytes
    for i, b in enumerate(best): tot[i] += n * b; by_fmt[fmt][1 + i] += n * b
    print(json.dumps(g), flush=True)
res["per_format"] = {f: {"GB": round(v[0] / 1e9, 3), "ms": [round(m, 3) for m in v[1:]], "eff_GBps": [round(v[0] / (m * 1e-3) / 1e9, 1) for m in v[1:]]} for f, v in by_fmt.items()}
res["gemm_ms_per_forward"] = [round(t_, 3) for t_ in tot]
json.dump(res, open(os.path.join(HERE, f"qmma_ab_{tag}.json"), "w"), indent=1)
print("dlls:", dlls)
for f, v in sorted(res["per_format"].items(), key=lambda kv: -kv[1]["GB"]): print(f"{f:8} {v['GB']:6.2f} GB  ms {v['ms']}  GB/s {v['eff_GBps']}")
print("TOTAL ms/forward", res["gemm_ms_per_forward"])
