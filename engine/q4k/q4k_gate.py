"""Gate + microbench for faie_q4k_gemv.dll on real Q4_K tensors from the 27B Q4_K_S file.
Reference: gguf-py dequantize (float64 matmul). Pass if max |err| / max|ref| < 1e-4 on every tensor.
Bandwidth = weight bytes / kernel time. Usage: python q4k_gate.py [n_tensors]"""
import ctypes, json, sys, time, os
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
from gguf.constants import GGMLQuantizationType as Q
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, 'faie_q4k_gemv.dll'))
lib.faie_q4k_gemv_test.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
P = 'E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
r = GGUFReader(P)
ts = [t for t in r.tensors if t.tensor_type == Q.Q4_K]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
pick = sorted(ts, key=lambda t: -int(t.n_bytes))[:N]
rng = np.random.default_rng(314)
res = {"date": time.strftime('%Y-%m-%d %H:%M:%S'), "file": P, "tensors": []}
ok_all = True
for t in pick:
    cols, rows = int(t.shape[0]), int(t.shape[1])
    raw = np.ascontiguousarray(t.data).view(np.uint8)
    x = rng.standard_normal(cols).astype(np.float32)
    ref = dequantize(raw.reshape(-1), Q.Q4_K).astype(np.float64).reshape(rows, cols) @ x.astype(np.float64)
    y = np.zeros(rows, np.float32); ms = ctypes.c_float()
    rc = lib.faie_q4k_gemv_test(raw.ctypes.data, rows, cols, x.ctypes.data, y.ctypes.data, 200, ctypes.byref(ms))
    err = float(np.max(np.abs(y - ref)) / max(1e-30, np.max(np.abs(ref))))
    gbs = raw.nbytes / (ms.value * 1e-3) / 1e9 if ms.value else 0
    ok = rc == 0 and err < 1e-4; ok_all &= ok
    row = {"name": t.name, "rows": rows, "cols": cols, "bytes": int(raw.nbytes), "rc": rc, "rel_err": err, "us": round(ms.value * 1e3, 1), "GBps": round(gbs, 1), "pass": ok}
    res["tensors"].append(row); print(json.dumps(row), flush=True)
res["all_pass"] = ok_all
json.dump(res, open(os.path.join(HERE, 'q4k_gate_result.json'), 'w'), indent=1)
print("ALL PASS" if ok_all else "FAIL")
