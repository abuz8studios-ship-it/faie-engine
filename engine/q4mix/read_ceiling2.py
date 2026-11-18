"""Pure DRAM read ceiling, per-launch min timing (2026-11-18, Grok Bot). python read_ceiling2.py dll"""
import ctypes, os, sys, subprocess
lib = ctypes.CDLL(os.path.abspath(sys.argv[1]))
lib.faie_read_time.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
IT = 60; per = (ctypes.c_float * IT)()
u = subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
print("util", u)
for mb in (2.95, 16.71, 17.69, 27.85, 29.49, 47.35, 50.14, 61.28):
    best = 1e9; bb = 0
    for blocks in (340, 680, 1360, 2720, 5440):
        for _ in range(4):
            assert lib.faie_read_time(int(mb * 1e6) // 16 * 16, IT, blocks, per) == 0
            m = min(per[k] for k in range(2, IT))
            if m < best: best, bb = m, blocks
    print(f"read {mb:6.2f} MB: {mb * 1e6 / (best * 1e-3) / 1e9:7.1f} GB/s ({best * 1e3:.1f} us, grid {bb})", flush=True)
