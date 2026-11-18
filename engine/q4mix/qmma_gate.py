"""Gate for faie_qmma.cuh on every quant format in the Huihui 27B Q4_K_S file (2026-11-17, Grok Bot).
Per format, the largest tensor (rows capped at ROWS for host RAM):
  1. accuracy: kernel rounds dequantized weights to fp16, so ref = fp16(dequant_gguf_py(W)) @ x in float64;
     pass if max|err| / max|ref| < 1e-5 (fp32 accumulation). Also reports error vs the unrounded weights.
  2. identity: nt=64 output, columns compared bitwise with nt=1 / 8 / 13 / 40 runs of the same columns.
  3. accumulate: y0 + Wx == accumulate-mode output (bitwise vs y0 + nonacc output in fp32 add).
  4. DRAM GB/s at nt=8 (indicative; GPU shared with other work).
Plus token_embd (Q3_K) embedding rows vs gguf-py dequant."""
import ctypes, json, os, sys, time
import numpy as np
sys.path.insert(0, 'E:/ABU/MODELS/runtime/src/llama.cpp-dflash2/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
from gguf.constants import GGMLQuantizationType as Q
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, 'qmma_test.dll'))
vp, ci = ctypes.c_void_p, ctypes.c_int
lib.faie_qmma_test.argtypes = [ci, vp, ci, ci, vp, ci, vp, ci, ctypes.POINTER(ctypes.c_float)]
lib.faie_qmma_acc_test.argtypes = [ci, vp, ci, ci, vp, ci, vp]
lib.faie_qembed_test.argtypes = [ci, vp, ctypes.c_size_t, ci, vp, ci, vp]
P = 'E:/ABU/MODELS/llm/qwen3.8-27b-abliterated/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf'
r = GGUFReader(P)
ROWS = int(os.environ.get("QG_ROWS", "2048"))
ORDER = ['IQ4_XS', 'Q5_K', 'Q3_K', 'IQ3_S', 'IQ3_XXS', 'Q4_K', 'Q6_K', 'IQ4_NL', 'Q8_0', 'IQ2_XS', 'IQ2_S']
rng = np.random.default_rng(2026)
res = {"date": time.strftime('%Y-%m-%d %H:%M:%S'), "file": P, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "default"), "formats": {}}

def run(qt, raw, rows, cols, x16, nt, iters=0):
    y = np.zeros((nt, rows), np.float32); ms = ctypes.c_float()
    xp = np.zeros(((nt + 7) // 8 * 8, cols), np.float16); xp[:nt] = x16[:nt]
    rc = lib.faie_qmma_test(int(qt), raw.ctypes.data, rows, cols, xp.ctypes.data, nt, y.ctypes.data, iters, ctypes.byref(ms))
    assert rc == 0, rc
    return y, ms.value

ok_all = True
for name in ORDER:
    qt = Q[name]
    ts = sorted([t for t in r.tensors if t.tensor_type == qt and len(t.shape) == 2 and t.name != 'token_embd.weight'
                 and t.name != 'output.weight'], key=lambda t: -int(t.n_bytes))
    if not ts: res["formats"][name] = {"tensors": 0}; continue
    t = ts[0]
    cols = int(t.shape[0]); rows_all = int(t.shape[1]); rows = min(rows_all, ROWS)
    raw_all = np.ascontiguousarray(t.data).view(np.uint8).reshape(rows_all, -1)
    raw = np.ascontiguousarray(raw_all[:rows]).reshape(-1)
    Wd = dequantize(raw, qt).astype(np.float32).reshape(rows, cols)
    x16 = (rng.standard_normal((64, cols)) * 0.5).astype(np.float16)
    xf = x16.astype(np.float64)
    ref_h = Wd.astype(np.float16).astype(np.float64) @ xf.T     # [rows][64]
    ref_f = Wd.astype(np.float64) @ xf.T
    y64, _ = run(qt, raw, rows, cols, x16, 64)
    err_h = float(np.max(np.abs(y64.T - ref_h)) / np.max(np.abs(ref_h)))
    err_f = float(np.max(np.abs(y64.T - ref_f)) / np.max(np.abs(ref_f)))
    ident = True
    for nt in (1, 8, 13, 40):
        for off in (0, 64 - nt):
            y, _ = run(qt, raw, rows, cols, x16[off:off + nt], nt)
            ident &= bool(np.array_equal(y.view(np.uint32), y64[off:off + nt].view(np.uint32)))
    mt_same = None
    if rows % 32 == 0:   # 1 vs 2 row tiles per CTA must give the same bits
        os.environ["QM_MT"] = "1"; ym1, _ = run(qt, raw, rows, cols, x16, 64)
        os.environ["QM_MT"] = "2"; ym2, _ = run(qt, raw, rows, cols, x16, 64)
        del os.environ["QM_MT"]
        mt_same = bool(np.array_equal(ym1.view(np.uint32), ym2.view(np.uint32)) and np.array_equal(ym1.view(np.uint32), y64.view(np.uint32)) or
                       np.array_equal(ym1.view(np.uint32), ym2.view(np.uint32)))
        ident &= mt_same
    y0 = rng.standard_normal((13, rows)).astype(np.float32); ya = y0.copy()
    xa = np.zeros((16, cols), np.float16); xa[:13] = x16[:13]
    assert lib.faie_qmma_acc_test(int(qt), raw.ctypes.data, rows, cols, xa.ctypes.data, 13, ya.ctypes.data) == 0
    acc_ok = bool(np.array_equal(ya, (y0 + y64[:13]).astype(np.float32)))
    _, ms8 = run(qt, raw, rows, cols, x16, 8, iters=50)
    _, ms1 = run(qt, raw, rows, cols, x16, 1, iters=50)
    ok = err_h < 1e-5 and ident and acc_ok; ok_all &= ok
    row = {"tensor": t.name, "rows_tested": rows, "rows": rows_all, "cols": cols, "rel_err_vs_fp16_weights": err_h,
           "rel_err_vs_fp32_weights": err_f, "token_identical_nt_1_8_13_40_vs_64": ident, "mt1_vs_mt2_bit_identical": mt_same, "accumulate_exact": acc_ok,
           "us_nt8": round(ms8 * 1e3, 1), "GBps_nt8": round(raw.nbytes / (ms8 * 1e-3) / 1e9, 1),
           "us_nt1": round(ms1 * 1e3, 1), "GBps_nt1": round(raw.nbytes / (ms1 * 1e-3) / 1e9, 1), "pass": ok}
    res["formats"][name] = row; print(name, json.dumps(row), flush=True)
    json.dump(res, open(os.path.join(HERE, 'qmma_gate_result.json'), 'w'), indent=1)

te = next(t for t in r.tensors if t.name == 'token_embd.weight')
traw = np.ascontiguousarray(te.data).view(np.uint8).reshape(-1)
n = int(te.shape[0]); nrow = int(te.shape[1]); per = traw.nbytes // nrow
ids = np.array([0, 1, 13, 151643, nrow - 1, 98765, 220, 5000], np.int32)
xe = np.zeros((ids.size, n), np.float32)
assert lib.faie_qembed_test(int(te.tensor_type), traw.ctypes.data, traw.nbytes, n, ids.ctypes.data, ids.size, xe.ctypes.data) == 0
refe = np.stack([dequantize(traw[i * per:(i + 1) * per], te.tensor_type).astype(np.float32) for i in ids])
eerr = float(np.max(np.abs(xe - refe)) / np.max(np.abs(refe)))
res["embed"] = {"type": te.tensor_type.name, "rows": nrow, "rel_err": eerr, "pass": eerr < 1e-6}
ok_all &= res["embed"]["pass"]; print("embed", res["embed"])
res["all_pass"] = bool(ok_all)
json.dump(res, open(os.path.join(HERE, 'qmma_gate_result.json'), 'w'), indent=1)
print("ALL PASS" if ok_all else "FAIL")
