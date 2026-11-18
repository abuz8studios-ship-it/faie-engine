"""One k_qmma launch on a real tensor for Nsight Compute: python prof_one.py <FMT> <rows> <cols> [nt]"""
import ctypes, os, sys
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get('QB_DLL', 'qmma_test.dll')))
vp, ci = ctypes.c_void_p, ctypes.c_int
lib.faie_qmma_test.argtypes = [ci, vp, ci, ci, vp, ci, vp, ci, ctypes.POINTER(ctypes.c_float)]
r = GGUFReader('E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf')
fmt, R, C = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); nt = int(sys.argv[4]) if len(sys.argv) > 4 else 8
t = next(t for t in r.tensors if t.tensor_type.name == fmt and len(t.shape) == 2 and int(t.shape[1]) == R and int(t.shape[0]) == C)
cols, rows = int(t.shape[0]), int(t.shape[1]); raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
x = np.zeros((8 * ((nt + 7) // 8), cols), np.float16); y = np.zeros((nt, rows), np.float32); ms = ctypes.c_float()
print(t.name, t.tensor_type.name, rows, cols, lib.faie_qmma_test(int(t.tensor_type), raw.ctypes.data, rows, cols, x.ctypes.data, nt, y.ctypes.data, 0, ctypes.byref(ms)))
