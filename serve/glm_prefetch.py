"""Warm the Windows file cache with GLM's CPU-side expert banks, so a fresh conversation does not page
experts in from the SSD one fault at a time (measured 2026-11-01: first fresh prompt 6.5 tok/s cold vs ~15 warm).
  py -3.11 glm_prefetch.py [layer-regex]      default: layers 0-29 (the GLM-mode CPU layers)
Reads each matching ffn_*_exps tensor sequentially in 64 MB chunks; the bytes go nowhere, the cache keeps them."""
import os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'packs', 'glm'))
import ggufx

pat = re.compile(r'blk\.(' + (sys.argv[1] if len(sys.argv) > 1 else r'[0-9]|[12][0-9]') + r')\.ffn_(gate|up|down)_exps\.')
t0, total = time.time(), 0
for path in ggufx.SHARDS:
    infos, data_start = ggufx.header_end_and_tensors(path)
    spans = []
    for name, (dims, dt, off) in infos.items():
        if pat.match(name):
            n = 1
            for x in dims:
                n *= x
            spans.append((data_start + off, n // ggufx.QK_ELEMS[dt] * ggufx.QK_BYTES[dt]))
    with open(path, 'rb', buffering=0) as f:
        for start, size in sorted(spans):
            f.seek(start)
            left = size
            while left > 0:
                b = f.read(min(left, 64 << 20))
                if not b:
                    break
                left -= len(b)
                total += len(b)
dt = time.time() - t0
print(f'prefetched {total / 1e9:.1f} GB in {dt:.1f} s ({total / 1e9 / max(dt, 1e-9):.1f} GB/s)')
