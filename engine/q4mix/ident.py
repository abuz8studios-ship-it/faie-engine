import ctypes, os, sys
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
lib = ctypes.CDLL(os.path.abspath(sys.argv[1])); vp, ci = ctypes.c_void_p, ctypes.c_int
lib.faie_qmma_test.argtypes = [ci, vp, ci, ci, vp, ci, vp, ci, ctypes.POINTER(ctypes.c_float)]
r = GGUFReader('E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf')
shapes = [s.split(':') for s in sys.argv[2].split(',')]
rng = np.random.default_rng(3)
for fmt, R, C in shapes:
    R, C = int(R), int(C)
    t = next(t for t in r.tensors if t.tensor_type.name == fmt and len(t.shape) == 2 and int(t.shape[1]) == R and int(t.shape[0]) == C)
    raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
    x = (rng.standard_normal((64, C)) * 0.5).astype(np.float16)
    def run(nt):
        y = np.zeros((nt, R), np.float32); ms = ctypes.c_float(); xp = np.zeros(((nt + 7)//8*8, C), np.float16); xp[:nt] = x[:nt]
        rc = lib.faie_qmma_test(int(t.tensor_type), raw.ctypes.data, R, C, xp.ctypes.data, nt, y.ctypes.data, 0, ctypes.byref(ms)); assert rc == 0, rc
        return y
    y64 = run(64); y64b = run(64); out = {"rerun64": bool((y64 == y64b).all())}
    for nt in (1, 8, 13, 40):
        y = run(nt); d = (y != y64[:nt]); out[nt] = int(d.sum())
    print(fmt, R, C, out, "max", float(np.abs(y64).max()), flush=True)
