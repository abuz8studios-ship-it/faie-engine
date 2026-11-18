"""Whole-model projection bench for faie_qmma.cuh (qmma_test.dll), 2026-11-18, Grok Bot.
Groups every layer matrix of the Huihui Q4_K_S file by (type, rows, cols) - the shapes qm_gemm sees in the engine
(token_embd and the repacked Q6_K LM head excluded) - times one representative per group at nt (default 8 = one
verify block) rotating >256 MiB of copies (DRAM, not L2), best of REPS, and sums count x time = GEMM ms per forward.
Usage: python qmma_bench.py <tag> [nt]   -> qmma_bench_<tag>.json"""
import ctypes, json, os, sys, time, collections, subprocess
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, os.environ.get('QB_DLL', 'qmma_test.dll')))
vp, ci = ctypes.c_void_p, ctypes.c_int
lib.faie_qmma_test.argtypes = [ci, vp, ci, ci, vp, ci, vp, ci, ctypes.POINTER(ctypes.c_float)]
P = 'E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
tag = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 8; REPS = int(os.environ.get("QB_REPS", "3"))
r = GGUFReader(P)
groups = collections.OrderedDict()
for t in r.tensors:
    if len(t.shape) != 2 or t.name in ('token_embd.weight', 'output.weight') or not t.name.startswith('blk.'): continue
    if t.tensor_type.name not in ('Q8_0','Q3_K','Q4_K','Q5_K','Q6_K','IQ2_XS','IQ3_XXS','IQ4_NL','IQ3_S','IQ2_S','IQ4_XS'): continue
    k = (t.tensor_type.name, int(t.shape[1]), int(t.shape[0]))
    groups.setdefault(k, []).append(t)
rng = np.random.default_rng(7)
x = (rng.standard_normal((8 * ((NT + 7) // 8), 17408)) * 0.5).astype(np.float16)
res = {"date": time.strftime('%Y-%m-%d %H:%M:%S'), "tag": tag, "nt": NT, "reps": REPS,
       "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "groups": []}
smi = lambda: subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().replace("\n", " | ")
res["smi_before"] = smi()
tot_ms = 0.0; by_fmt = collections.defaultdict(lambda: [0.0, 0.0])
for (fmt, rows, cols), ts in groups.items():
    t = ts[0]; raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
    xs = np.ascontiguousarray(x[:, :cols]); y = np.zeros((NT, rows), np.float32); best = 1e9
    for _ in range(REPS):
        ms = ctypes.c_float()
        rc = lib.faie_qmma_test(int(t.tensor_type), raw.ctypes.data, rows, cols, xs.ctypes.data, NT, y.ctypes.data, 40, ctypes.byref(ms))
        assert rc == 0, (t.name, rc)
        best = min(best, ms.value)
    n = len(ts); g = {"fmt": fmt, "rows": rows, "cols": cols, "count": n, "MB": round(raw.nbytes / 1e6, 2),
                      "us": round(best * 1e3, 1), "GBps": round(raw.nbytes / (best * 1e-3) / 1e9, 1)}
    res["groups"].append(g); tot_ms += n * best; by_fmt[fmt][0] += n * raw.nbytes; by_fmt[fmt][1] += n * best
    print(json.dumps(g), flush=True)
res["smi_after"] = smi()
res["per_format"] = {f: {"GB": round(b / 1e9, 3), "ms": round(m, 3), "eff_GBps": round(b / (m * 1e-3) / 1e9, 1)} for f, (b, m) in by_fmt.items()}
res["total_GB"] = round(sum(b for b, _ in by_fmt.values()) / 1e9, 3); res["gemm_ms_per_forward"] = round(tot_ms, 3)
res["eff_GBps_all"] = round(res["total_GB"] / (tot_ms * 1e-3), 1)
json.dump(res, open(os.path.join(HERE, f"qmma_bench_{tag}.json"), "w"), indent=1)
for f, v in sorted(res["per_format"].items(), key=lambda kv: -kv[1]["GB"]): print(f"{f:8} {v['GB']:6.2f} GB {v['ms']:7.2f} ms {v['eff_GBps']:7.1f} GB/s")
print(f"TOTAL {res['total_GB']} GB  {res['gemm_ms_per_forward']} ms/forward  {res['eff_GBps_all']} GB/s  ({res['smi_before']} -> {res['smi_after']})")
