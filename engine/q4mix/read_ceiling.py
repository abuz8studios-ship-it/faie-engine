import ctypes, os
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qmma_test.dll'))
lib.faie_read_test.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
for mb in (17.69, 29.49, 50.14, 73.11):
    best = None
    for blocks in (680, 1360, 2720, 5440):
        ms = ctypes.c_float(); assert lib.faie_read_test(int(mb * 1e6) // 16 * 16, 40, blocks, ctypes.byref(ms)) == 0
        gb = mb * 1e6 / (ms.value * 1e-3) / 1e9; best = max(best or 0, gb)
    print(f"read ceiling {mb:6.2f} MB: {best:7.1f} GB/s (best of grid sizes)")
