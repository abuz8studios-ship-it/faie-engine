"""Quick interleaved A/B on single shapes: python quick_ab.py FMT:ROWS:COLS[,...] dllA dllB ...  (2026-11-18, Grok Bot)
nt 8 (QB_NT), best of QB_REPS (default 40) interleaved calls, each call = the harness's rotating 40-launch timing."""
import ctypes, json, os, sys
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
HERE = os.path.dirname(os.path.abspath(__file__))
shapes = [s.split(':') for s in sys.argv[1].split(',')]; dlls = sys.argv[2:]
NT = int(os.environ.get("QB_NT", "8")); REPS = int(os.environ.get("QB_REPS", "40"))
vp, ci = ctypes.c_void_p, ctypes.c_int
libs = []
for d in dlls:
    l = ctypes.CDLL(os.path.join(HERE, d)); l.faie_qmma_test.argtypes = [ci, vp, ci, ci, vp, ci, vp, ci, ctypes.POINTER(ctypes.c_float)]; libs.append(l)
r = GGUFReader('E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf')
rng = np.random.default_rng(7); x = (rng.standard_normal((8 * ((NT + 7) // 8), 17408)) * 0.5).astype(np.float16)
out = []
for fmt, R, C in shapes:
    R, C = int(R), int(C)
    t = next(t for t in r.tensors if t.tensor_type.name == fmt and len(t.shape) == 2 and int(t.shape[1]) == R and int(t.shape[0]) == C)
    raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1); xs = np.ascontiguousarray(x[:, :C]); y = np.zeros((NT, R), np.float32)
    best = [1e9] * len(libs)
    for _ in range(REPS):
        for i, l in enumerate(libs):
            ms = ctypes.c_float(); assert l.faie_qmma_test(int(t.tensor_type), raw.ctypes.data, R, C, xs.ctypes.data, NT, y.ctypes.data, 40, ctypes.byref(ms)) == 0
            best[i] = min(best[i], ms.value)
    row = {"tensor": t.name, "fmt": fmt, "rows": R, "cols": C, "MB": round(raw.nbytes / 1e6, 2), "us": [round(b * 1e3, 1) for b in best], "GBps": [round(raw.nbytes / (b * 1e-3) / 1e9, 1) for b in best]}
    out.append(row); print(json.dumps(row), flush=True)
