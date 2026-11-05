"""Can this machine run the FAIE2-FN engine? Prints what it found and, for every problem, what to do.

  python serve/fn_gpucheck.py [--model PATH] [--dll PATH] [--ctx 16384] [--snapshots 4]
  exit code 0 = ready, 1 = not ready (the server then uses a fallback backend if one is configured)

Requirements (the engine is built for exactly this): Windows; two NVIDIA GPUs of compute capability 12.x (RTX 5090,
RTX PRO 6000 Blackwell); about 50 GB of free VRAM across the two (memory needed is estimated from the measured
footprint: 23.3 + 24.7 GB at 8K context, plus KV cache and snapshots); about 30 GB of free system RAM (the 28.8 GB
n-gram table lives in pinned host memory); the two IQ3_XXS GGUF shards; faie2fn.dll built from engine/faie2fn.cu.

One-card mode (FN_ONE_CARD set, or --one-card GPU): one GPU of compute 12.x with at least ~8 GB free; every layer on it,
the routed experts that do not fit in pinned RAM (read over PCIe, slower), the n-gram table left in the file mapping.
RAM needed = the experts left out of VRAM (42.7 GB minus what fits) plus a margin.
"""

import argparse
import ctypes
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "flashnext"))

WEIGHTS_GB = 47.5          # resident weights + working buffers (fn_dev_gb sum at 8K ctx minus its KV cache)
KV_BYTES_PER_CTX = 55296   # 12 attention layers x (2 x 2 heads x 256 + 128 indexer) x 4 bytes per position
SNAP_GB = 0.121            # one recurrent-state snapshot (36 DeltaNet layers + n-gram history)
RESERVE_GB = 2.0 + 1.0     # GPU0 keeps 2 GB free (it drives the desktop) + ~0.5 GB CUDA context per card
NGRAM_GB = 28.8            # shard 2, pinned in host RAM
ONE_FIXED_GB = 5.1         # one-card mode: everything but the routed experts at 8K ctx (fn_dev_gb, 2026-10-27)
EXPERTS_GB = 42.7          # routed experts, all 48 layers
ONE_RESERVE_GB = 1.5 + 1.0  # one card: VRAM left free by the expert placement + CUDA context
VERIFIED_SIZES = {"00001": 47342144896, "00002": 28800138432}
MODEL_URL = "https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/main/IQ3_XXS"


def gpus():
    """[(index, name, compute_cap float, total GB, free GB, driver)] from nvidia-smi, or None if there is no driver."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    q = "index,name,compute_cap,memory.total,memory.free,driver_version"
    try:
        out = subprocess.run([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 6:
            continue
        try:
            rows.append((int(f[0]), f[1], float(f[2]), float(f[3]) / 1024, float(f[4]) / 1024, f[5]))
        except ValueError:
            continue
    return rows


def ram_gb():
    """(total, available) GB of system RAM, or (None, None)."""
    if platform.system() == "Windows":
        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ave", ctypes.c_ulonglong)]
        m = MS()
        m.len = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.total / 2**30, m.avail / 2**30
        return None, None
    try:
        info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
        return int(info["MemTotal"].split()[0]) / 2**20, int(info["MemAvailable"].split()[0]) / 2**20
    except (OSError, KeyError, ValueError):
        return None, None


def need_vram_gb(ctx, snapshots):
    return WEIGHTS_GB + ctx * KV_BYTES_PER_CTX / 1e9 + snapshots * SNAP_GB + RESERVE_GB


def check_one_card(rows, gpu, ctx, snapshots, info, problems):
    """One-card mode: the chosen GPU (index in PCI bus order as nvidia-smi lists it, or UUID-less index) and RAM."""
    if str(gpu).startswith("GPU-"):
        try:
            result = subprocess.run([shutil.which("nvidia-smi") or "nvidia-smi", "--id", str(gpu),
                                     "--query-gpu=index", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=20)
            if result.returncode:
                raise ValueError("GPU UUID lookup failed")
            gpu = int(result.stdout.strip())
        except (OSError, ValueError, subprocess.TimeoutExpired):
            problems.append("Cannot resolve the requested GPU UUID; refusing to choose another card.")
            return
    pick = [r for r in rows if str(r[0]) == str(gpu)]
    if not pick or not 12.0 <= pick[0][2] < 13.0:
        problems.append(f"One-card mode needs a GPU of compute capability 12.x at index {gpu}; set FN_ONE_CARD to its index.")
        return
    free = pick[0][4]
    fixed = ONE_FIXED_GB + max(0, ctx - 8192) * KV_BYTES_PER_CTX / 1e9 + snapshots * SNAP_GB
    room = free - fixed - ONE_RESERVE_GB
    host = max(0.0, EXPERTS_GB - max(0.0, room))
    info.append(f"one-card mode on GPU{pick[0][0]}: {free:.1f} GB free, about {fixed:.1f} GB for everything but the "
                f"routed experts; {max(0.0, room):.1f} GB of experts fit in VRAM, {host:.1f} GB go to pinned RAM")
    if room < 0:
        problems.append(f"Not enough free VRAM on GPU{pick[0][0]} for one-card mode: {free:.1f} GB free, about "
                        f"{fixed + ONE_RESERVE_GB:.1f} GB needed before any expert. Close other GPU programs.")
    total, avail = ram_gb()
    if avail is not None:
        info.append(f"RAM: {avail:.1f} of {total:.1f} GB available")
        if avail < host + 8:
            problems.append(f"Not enough free system RAM for one-card mode: {avail:.1f} GB available, about "
                            f"{host + 8:.0f} GB needed ({host:.1f} GB of experts pinned + 8 GB margin).")


def check(model=None, dll=None, ctx=16384, snapshots=4, one_card=None):
    """(ok, info lines, problem lines). Each problem line says what is wrong and what to do.
    one_card: GPU index for one-card mode (default: FN_ONE_CARD from the environment; None/'' = two cards)."""
    one_card = one_card if one_card not in (None, "") else os.environ.get("FN_ONE_CARD") or None
    import fn  # flashnext/fn.py: default paths (FN_MODEL, FN_DLL)
    model = model or fn.SH1
    dll = dll or fn.DLL
    info, problems = [], []
    if platform.system() != "Windows":
        problems.append(f"FAIE2-FN runs on Windows only (the engine is a Windows DLL built with MSVC); this is "
                        f"{platform.system()}. Use a llama.cpp / MAX / vLLM backend instead (see README, 'Fallback').")
    rows = gpus()
    if rows is None:
        problems.append("No NVIDIA driver found (nvidia-smi is not on PATH). Install the current NVIDIA driver.")
        rows = []
    for r in rows:
        info.append(f"GPU{r[0]}: {r[1]}, compute {r[2]:.1f}, {r[4]:.1f} of {r[3]:.1f} GB free, driver {r[5]}")
    ok_gpus = [r for r in rows if 12.0 <= r[2] < 13.0]
    if one_card is not None:
        check_one_card(rows, one_card, ctx, snapshots, info, problems)
        ok_gpus = []  # skip the two-card checks below
    elif rows and len(ok_gpus) < 2:
        problems.append(f"FAIE2-FN needs two GPUs of compute capability 12.x (RTX 5090 / RTX PRO 6000 Blackwell); "
                        f"found {len(ok_gpus)} of {len(rows)}. The engine splits the 48 layers across exactly two cards.")
    if len(ok_gpus) >= 2:
        two = ok_gpus[:2]
        free = sum(r[4] for r in two)
        need = need_vram_gb(ctx, snapshots)
        info.append(f"VRAM: {free:.1f} GB free on GPU{two[0][0]}+GPU{two[1][0]}, about {need:.1f} GB needed "
                    f"(ctx {ctx}, {snapshots} snapshots)")
        if free < need:
            problems.append(f"Not enough free VRAM: {free:.1f} GB free, about {need:.1f} GB needed. Close other GPU "
                            f"programs, or lower --ctx / --snapshots.")
        if len(rows) > 2 and [r[0] for r in two] != [0, 1]:
            problems.append("The engine uses CUDA devices 0 and 1: set CUDA_VISIBLE_DEVICES to the two Blackwell cards.")
    total, avail = ram_gb() if one_card is None else (None, None)  # one card: RAM checked in check_one_card
    if avail is not None:
        info.append(f"RAM: {avail:.1f} of {total:.1f} GB available")
        if avail < NGRAM_GB + 1.5:
            problems.append(f"Not enough free system RAM: {avail:.1f} GB available, about {NGRAM_GB + 1.5:.0f} GB needed "
                            f"(the n-gram table is pinned in host memory). 64 GB of RAM or more is recommended.")
    for part, path in (("00001", model), ("00002", model.replace("00001-of", "00002-of"))):
        if not os.path.isfile(path):
            problems.append(f"Model shard missing: {path}. Download both IQ3_XXS shards from {MODEL_URL} and set "
                            f"FN_MODEL to the full path of the -00001-of-00002.gguf file.")
        elif os.path.getsize(path) != VERIFIED_SIZES[part]:
            info.append(f"note: {os.path.basename(path)} is {os.path.getsize(path)} bytes, not the verified "
                        f"{VERIFIED_SIZES[part]}; the engine checks the tensor formats when it loads")
    if not os.path.isfile(dll):
        problems.append(f"Engine DLL missing: {dll}. Build it: powershell -ExecutionPolicy Bypass -File engine\\build_fn.ps1 "
                        f"(needs CUDA 13.1 and Visual Studio 2022 Build Tools), or set FN_DLL.")
    return not problems, info, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model")
    ap.add_argument("--dll")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--snapshots", type=int, default=4)
    ap.add_argument("--one-card", help="GPU index for one-card mode (default: FN_ONE_CARD)")
    a = ap.parse_args()
    ok, info, problems = check(a.model, a.dll, a.ctx, a.snapshots, a.one_card)
    for line in info:
        print("  " + line)
    for p in problems:
        print("PROBLEM: " + p)
    print("READY: this machine can run FAIE2-FN" if ok else "NOT READY: fix the problems above, or use a fallback backend")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
