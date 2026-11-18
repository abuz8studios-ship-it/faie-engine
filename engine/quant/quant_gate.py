"""Correctness gate + DRAM microbench for faie_quant_gemv.dll on every quant format in the Huihui 27B Q4_K_S file.
Reference: gguf-py dequantize (float64 matmul) - the same decode llama.cpp's gguf-py uses.
Per format: up to N largest tensors (default 3). Pass if max|err|/max|ref| < 1e-4 on every tensor.
Timing rotates over >256 MiB of weight copies so it is a DRAM number. Usage: python quant_gate.py [N] [FORMATS,...]"""
import ctypes, json, os, sys, time
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader, quants
from gguf.quants import dequantize
from gguf.constants import GGMLQuantizationType as Q
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, 'faie_quant_gemv.dll'))
lib.faie_qgemv_test.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
lib.faie_qgemv_set_tables.argtypes = [ctypes.c_void_p] * 5
def table(cls, k):
    cls.init_grid() if getattr(cls, 'grid', None) is None else None
    g = np.asarray(cls.grid, dtype=np.float32).reshape(-1, k); u = g.astype(np.uint8)
    assert np.array_equal(u.astype(np.float32), g), cls.__name__; return np.ascontiguousarray(u)
T = [table(quants.IQ3_XXS, 4), table(quants.IQ3_S, 4), table(quants.IQ2_XS, 8), table(quants.IQ2_S, 8)]
ks = np.frombuffer(quants.IQ2_XXS.ksigns, dtype=np.uint8).copy()
assert [t.shape[0] for t in T] == [256, 512, 512, 1024] and ks.size == 128
assert lib.faie_qgemv_set_tables(*[t.ctypes.data for t in T], ks.ctypes.data) == 0
P = 'E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
r = GGUFReader(P)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ORDER = ['IQ4_XS', 'Q5_K', 'Q3_K', 'IQ3_S', 'IQ3_XXS', 'Q4_K', 'Q6_K', 'IQ4_NL', 'Q8_0', 'IQ2_XS', 'IQ2_S']
want = sys.argv[2].split(',') if len(sys.argv) > 2 else ORDER
rng = np.random.default_rng(314)
res = {"date": time.strftime('%Y-%m-%d %H:%M:%S'), "file": P, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "default"), "formats": {}}
ok_all = True
for name in want:
    qt = Q[name]; ts = sorted([t for t in r.tensors if t.tensor_type == qt], key=lambda t: -int(t.n_bytes))
    rows_out = []
    # float64 reference of the 248K-vocab embedding would need ~10 GB RAM: test tensors up to 150M weights
    for t in [t for t in ts if int(t.n_elements) <= 150_000_000][:N]:
        cols = int(t.shape[0]); rows = int(np.prod([int(s) for s in t.shape[1:]]))
        raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
        x = rng.standard_normal(cols).astype(np.float32)
        Wd = dequantize(raw, qt).astype(np.float64).reshape(rows, cols)
        ref = Wd @ x.astype(np.float64); del Wd
        y = np.zeros(rows, np.float32); ms = ctypes.c_float()
        rc = lib.faie_qgemv_test(int(qt), raw.ctypes.data, rows, cols, x.ctypes.data, y.ctypes.data, 100, ctypes.byref(ms))
        err = float(np.max(np.abs(y - ref)) / max(1e-30, np.max(np.abs(ref))))
        gbs = raw.nbytes / (ms.value * 1e-3) / 1e9 if ms.value else 0
        ok = rc == 0 and err < 1e-4; ok_all &= ok
        row = {"name": t.name, "rows": rows, "cols": cols, "MB": round(raw.nbytes / 1e6, 2), "rc": rc, "rel_err": err,
               "us": round(ms.value * 1e3, 1), "DRAM_GBps": round(gbs, 1), "pass": ok}
        rows_out.append(row); print(name, json.dumps(row), flush=True)
    res["formats"][name] = {"tensors_in_file": len(ts), "GB_in_file": round(sum(int(t.n_bytes) for t in ts) / 1e9, 2),
                            "tested": rows_out, "pass": bool(rows_out) and all(x["pass"] for x in rows_out)}
    json.dump(res, open(os.path.join(HERE, 'quant_gate_result.json'), 'w'), indent=1)
res["all_pass"] = ok_all and all(v["pass"] for v in res["formats"].values())
json.dump(res, open(os.path.join(HERE, 'quant_gate_result.json'), 'w'), indent=1)
print({k: v["pass"] for k, v in res["formats"].items()}); print("ALL PASS" if res["all_pass"] else "FAIL")
