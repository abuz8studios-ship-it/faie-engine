"""Engram on NVMe: latency of the random row reads a token needs (24 rows x 256 B + 24 scale rows x 8 B per Engram
layer, 2 layers) from the master on G:, read with plain unbuffered seeks (no prefetch, no threads). Owed by
research/v41 section 3. Rows are uniform random (cold page cache for most of them)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st import Master  # noqa: E402

M = Master()
rng = np.random.default_rng(int(time.time()))
for li in (1, 14):
    n = M.shape(f"layers.{li}.engram.embed.weight")[0]
    for trial in range(3):
        rows = rng.integers(0, n, size=24 * 50)
        t = time.perf_counter()
        for k in range(50):
            M.rows(f"layers.{li}.engram.embed.weight", rows[k * 24:(k + 1) * 24])
            M.rows(f"layers.{li}.engram.embed.scale", rows[k * 24:(k + 1) * 24])
        dt = (time.perf_counter() - t) / 50
        print(f"layer {li} trial {trial}: {dt * 1e3:.2f} ms per token-layer (48 random reads), {dt / 48 * 1e6:.0f} us/read")
