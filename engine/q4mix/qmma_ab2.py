"""Contention-robust A/B (2026-11-18, Grok Bot): per-launch event timing (faie_qmma_time), min over launches and rounds,
DLLs interleaved. Whole-model shape groups as qmma_ab.py. Records GPU util samples. Usage: python qmma_ab2.py tag dllA dllB ..."""
import ctypes, json, os, sys, time, collections, subprocess
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
HERE = os.path.dirname(os.path.abspath(__file__))
tag, dlls = sys.argv[1], sys.argv[2:]
NTS = [int(v) for v in os.environ.get("QB_NTS", "8").split(",")]; REPS = int(os.environ.get("QB_REPS", "6")); IT = int(os.environ.get("QB_IT", "60"))
GPU_IDX = os.environ.get("QB_SMI_IDX", "1"); ONLY = os.environ.get("QB_ONLY")
vp, ci = ctypes.c_void_p, ctypes.c_int
libs = []
for d in dlls:
    l = ctypes.CDLL(os.path.join(HERE, d)); l.faie_qmma_time.argtypes = [ci, vp, ci, ci, vp, ci, ci, ctypes.POINTER(ctypes.c_float)]; libs.append(l)
r = GGUFReader('E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf')
groups = collections.OrderedDict()
for t in r.tensors:
    if len(t.shape) != 2 or not t.name.startswith('blk.'): continue
    if t.tensor_type.name not in ('Q8_0','Q3_K','Q4_K','Q5_K','Q6_K','IQ2_XS','IQ3_XXS','IQ4_NL','IQ3_S','IQ2_S','IQ4_XS'): continue
    if ONLY and t.tensor_type.name not in ONLY.split(','): continue
    groups.setdefault((t.tensor_type.name, int(t.shape[1]), int(t.shape[0])), []).append(t)
def util():
    o = subprocess.run(["nvidia-smi", "-i", GPU_IDX, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    try: return int(o.strip())
    except Exception: return -1
rng = np.random.default_rng(7); x = (rng.standard_normal((64, 17408)) * 0.5).astype(np.float16)
res = {"date": time.strftime('%Y-%m-%d %H:%M:%S'), "tag": tag, "dlls": dlls, "nts": NTS, "reps": REPS, "iters": IT, "env": {k: v for k, v in os.environ.items() if k.startswith("QM_")}, "groups": [], "util": []}
tot = {nt: [0.0] * len(libs) for nt in NTS}; byf = {nt: collections.defaultdict(lambda: [0.0] + [0.0] * len(libs)) for nt in NTS}
per = (ctypes.c_float * IT)()
for (fmt, rows, cols), ts in groups.items():
    t = ts[0]; raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1); n = len(ts)
    for nt in NTS:
        xs = np.ascontiguousarray(x[:(nt + 7) // 8 * 8, :cols]); best = [1e9] * len(libs); u = util(); res["util"].append(u)
        for _ in range(REPS):
            for i, l in enumerate(libs):
                assert l.faie_qmma_time(int(t.tensor_type), raw.ctypes.data, rows, cols, xs.ctypes.data, nt, IT, per) == 0
                best[i] = min(best[i], min(per[k] for k in range(2, IT)))
        g = {"fmt": fmt, "rows": rows, "cols": cols, "nt": nt, "count": n, "MB": round(raw.nbytes / 1e6, 2), "util_before": u, "us": [round(b * 1e3, 1) for b in best], "GBps": [round(raw.nbytes / (b * 1e-3) / 1e9, 1) for b in best]}
        res["groups"].append(g); print(json.dumps(g), flush=True)
        byf[nt][fmt][0] += n * raw.nbytes
        for i, b in enumerate(best): tot[nt][i] += n * b; byf[nt][fmt][1 + i] += n * b
res["per_format"] = {nt: {f: {"GB": round(v[0] / 1e9, 3), "ms": [round(m, 3) for m in v[1:]], "eff_GBps": [round(v[0] / (m * 1e-3) / 1e9, 1) for m in v[1:]]} for f, v in byf[nt].items()} for nt in NTS}
res["gemm_ms_per_forward"] = {nt: [round(v, 3) for v in tot[nt]] for nt in NTS}
json.dump(res, open(os.path.join(HERE, f"qmma_ab2_{tag}.json"), "w"), indent=1)
print("dlls:", dlls, "util samples min/med/max", min(res["util"]), sorted(res["util"])[len(res["util"]) // 2], max(res["util"]))
for nt in NTS:
    print(f"-- nt {nt}")
    for f, v in sorted(res["per_format"][nt].items(), key=lambda kv: -kv[1]["GB"]): print(f"{f:8} {v['GB']:6.2f} GB  ms {v['ms']}  GB/s {v['eff_GBps']}")
    print("TOTAL ms/forward", res["gemm_ms_per_forward"][nt])
