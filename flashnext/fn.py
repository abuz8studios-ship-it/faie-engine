"""ctypes wrapper for faie2fn.dll (FAIE2 engine for Qwen3.8-Flash-Next).

Paths come from the environment when set, else the defaults below:
  FN_DLL    the engine DLL              (default: ..\\engine\\faie2fn.dll next to this folder)
  FN_MODEL  shard 1 of the IQ3_XXS GGUF (shard 2 is found next to it)
  CUDA_PATH CUDA 13.x install (the CUDA installer sets it); its bin folders are added to the DLL search path
  FN_ONE_CARD  run on one GPU (its index in PCI bus order, or its UUID): the engine then keeps every layer on that card
            and the routed experts that do not fit in pinned RAM. Must be set before this module is imported; the other
            GPU is never opened.
"""

import ctypes as C
import os

import numpy as np

if os.environ.get("FN_ONE_CARD"):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["FN_ONE_CARD"]

HERE = os.path.dirname(os.path.abspath(__file__))
DLL = os.environ.get("FN_DLL") or os.path.normpath(os.path.join(HERE, "..", "engine", "faie2fn.dll"))
SH1 = os.environ.get("FN_MODEL") or (r"E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated\IQ3_XXS"
                                     r"\Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
SH2 = SH1.replace("00001-of", "00002-of")
VOCAB = 248320
HCD = 10240
NL = 48
CUDA_DEFAULT = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"

P = np.ctypeslib.ndpointer
F32 = P(np.float32, flags="C_CONTIGUOUS")
I32 = P(np.int32, flags="C_CONTIGUOUS")
U8 = P(np.uint8, flags="C_CONTIGUOUS")
DECODE_CB = C.CFUNCTYPE(C.c_int, C.c_int, C.c_int)


def cuda_bin_dirs():
    roots = [r for r in (os.environ.get("CUDA_PATH"), CUDA_DEFAULT) if r]
    return [d for r in roots for d in (os.path.join(r, "bin", "x64"), os.path.join(r, "bin")) if os.path.isdir(d)]


class FN:
    def __init__(self, dll=DLL):
        if hasattr(os, "add_dll_directory"):
            for d in cuda_bin_dirs():
                os.add_dll_directory(d)
        d = self.d = C.CDLL(dll)
        d.fn_error.restype = C.c_char_p
        d.fn_load.argtypes = [C.c_char_p, C.c_char_p, C.c_int, C.c_int]
        d.fn_forward.argtypes = [I32, C.c_int, C.c_void_p, C.c_void_p]
        d.fn_debug_layers.argtypes = [C.c_void_p]
        d.fn_test_dequant.argtypes = [C.c_uint32, U8, C.c_int, C.c_int, F32]
        d.fn_test_gemv.argtypes = [C.c_uint32, U8, C.c_int, C.c_int, F32, C.c_int, F32]
        d.fn_dev_gb.restype = C.c_double
        d.fn_dev_gb.argtypes = [C.c_int]
        d.fn_last_ms.restype = C.c_double
        # added 2026-10-27; an older DLL lacks them and the callers fall back to fn_forward
        self.has_prefill = hasattr(d, "fn_prefill")
        self.has_snapshots = hasattr(d, "fn_snapshot_alloc")
        # added 2026-10-30 (abliteration switch); older DLLs lack them entirely
        self.has_steer = all(hasattr(d, n) for n in ("fn_steer_load", "fn_steer_scale", "fn_steer_clear"))
        if self.has_steer:
            d.fn_steer_load.argtypes = [C.c_int, C.c_void_p, C.c_int]
            d.fn_steer_scale.argtypes = [C.c_float]
            d.fn_steer_clear.argtypes = []
        if self.has_prefill:
            d.fn_prefill.argtypes = [I32, C.c_int, C.c_void_p, C.c_void_p]
        if self.has_snapshots:
            for name in ("fn_snapshot_alloc", "fn_snapshot_save", "fn_snapshot_load"):
                getattr(d, name).argtypes = [C.c_int]
        # added 2026-11-04: parked sessions in host RAM; an older DLL lacks them and the server skips parking
        self.has_park = hasattr(d, "fn_park_alloc")
        if self.has_park:
            for name, n in (("fn_park_alloc", 1), ("fn_park_free", 1), ("fn_park_save", 3), ("fn_park_load", 2)):
                getattr(d, name).argtypes = [C.c_int] * n
        # added 2026-10-28: greedy decode chained on the cards (no host round trip between tokens)
        self.has_decode = hasattr(d, "fn_decode")
        if self.has_decode:
            d.fn_decode.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
            d.fn_stamps.argtypes = [C.c_int, C.c_void_p]
            d.fn_clock_offsets.argtypes = [C.c_void_p]
            d.fn_pingpong.argtypes = [C.c_int, C.POINTER(C.c_double)]
        # added 2026-10-27 (one-card mode)
        self.has_one_card = hasattr(d, "fn_expert_config")
        if self.has_one_card:
            d.fn_expert_config.argtypes = [C.c_void_p, C.c_double, C.c_double]
            d.fn_expert_config.restype = None
            d.fn_expert_info.argtypes = [C.c_void_p]
            d.fn_expert_resident.argtypes = [C.c_void_p]
            d.fn_route_stats.argtypes = [C.c_int]
            d.fn_route_counts.argtypes = [C.c_void_p]

    def expert_config(self, counts=None, reserve_gb=1.5, cap_gb=-1.0):
        """For the next load in one-card mode: routing profile counts [48, 512] (most used experts go to VRAM first),
        VRAM to leave free, optional cap on the resident experts' VRAM."""
        c = None if counts is None else np.ascontiguousarray(counts, dtype=np.int32).reshape(-1)
        self._prof = c  # keep alive until the load
        self.d.fn_expert_config(c.ctypes.data if c is not None else None, float(reserve_gb), float(cap_gb))

    def expert_info(self):
        o = np.zeros(5, np.float64)
        self.check(self.d.fn_expert_info(o.ctypes.data))
        return {"resident_gb": o[0], "host_gb": o[1], "resident": int(o[2]), "of": NL * 512, "budget_gb": o[3],
                "one_card": bool(o[4])}

    def expert_resident(self):
        o = np.zeros((NL, 512), np.uint8)
        self.check(self.d.fn_expert_resident(o.ctypes.data))
        return o

    def route_stats(self, on):
        self.check(self.d.fn_route_stats(1 if on else 0))

    def route_counts(self):
        o = np.zeros((NL, 512), np.int32)
        self.check(self.d.fn_route_counts(o.ctypes.data))
        return o

    def check(self, rc):
        if rc != 0:
            raise RuntimeError(self.d.fn_error().decode())

    def load(self, max_ctx=32768, split=0, sh1=None):
        sh1 = sh1 or SH1
        self.check(self.d.fn_load(sh1.encode(), sh1.replace("00001-of", "00002-of").encode(), max_ctx, split))

    def reset(self):
        self.check(self.d.fn_reset())

    def max_tokens(self):
        return self.d.fn_max_tokens() if hasattr(self.d, "fn_max_tokens") else 8

    def n_past(self):
        return self.d.fn_n_past()

    def forward(self, tokens, logits=False):
        t = np.ascontiguousarray(tokens, dtype=np.int32)
        am = np.zeros(len(t), np.int32)
        lg = np.zeros((len(t), VOCAB), np.float32) if logits else None
        self.check(self.d.fn_forward(t, len(t), lg.ctypes.data if logits else None, am.ctypes.data))
        return (am, lg) if logits else am

    def decode(self, tok, n, stop=(), on_token=None):
        """Greedy decode of up to n tokens with fn_decode: the cards feed each argmax back themselves, the host only
        collects tokens. on_token(id, index) runs while the next token computes; a true return stops.
        Returns (tokens, consumed): tokens end with the stop token when one was hit; consumed = tokens the engine
        read (tok, then tokens[...]), which can include the stop token (see fn_decode)."""
        st = np.ascontiguousarray(list(stop), np.int32)
        out = np.zeros(max(n, 1), np.int32)
        cons = C.c_int(0)
        err = []

        def hook(i, k):
            try:
                return 1 if on_token(i, k) else 0
            except Exception as e:  # noqa: BLE001 -- surfaced after the call
                err.append(e)
                return 1

        cb = DECODE_CB(hook) if on_token else None
        m = self.d.fn_decode(int(tok), int(n), st.ctypes.data if len(st) else None, len(st), out.ctypes.data,
                             C.byref(cons), cb)
        if m < 0:
            raise RuntimeError(self.d.fn_error().decode())
        if err:
            raise err[0]
        return out[:m].tolist(), cons.value

    def pingpong(self, n=20000):
        """Mean GPU0 -> GPU1 -> GPU0 round trip of a sequence number through pinned host memory (us)."""
        r = C.c_double(0)
        self.check(self.d.fn_pingpong(n, C.byref(r)))
        return r.value

    def clock_offsets(self):
        """Per card: host clock minus the card's %globaltimer (ns), for reading fn_stamps across cards."""
        o = np.zeros(2, np.int64)
        self.check(self.d.fn_clock_offsets(o.ctypes.data))
        return o

    def stamps(self, n=64, offsets=None):
        """Timeline of the last n forwards as rows {seq, t0 GPU0 has token, t1 residual in mailbox, t2 GPU1 has it,
        t3 argmax in ring} (ns). With offsets (clock_offsets()), every time is moved to the host clock, so the
        cross-card gaps (t2 - t1: GPU0 -> GPU1, next t0 - t3: argmax -> next GPU0 start) can be read directly."""
        o = np.zeros((n, 5), np.uint64)
        k = self.d.fn_stamps(n, o.ctypes.data)
        if k < 0:
            raise RuntimeError(self.d.fn_error().decode())
        t = o[:k].astype(np.int64)
        if offsets is not None:
            last = offsets[1] if self.d.fn_split() < NL else offsets[0]   # the card with the LM head
            t[:, 1:3] += offsets[0]
            t[:, 3:5] += last
        return t

    def prefill(self, tokens, argmax_all=False, logits_last=False):
        """Prefill any number of tokens. With fn_prefill in the DLL the blocks are pipelined (GPU0 runs block k+1 while
        GPU1 runs block k); with an older DLL, one synchronous forward per block.
        Returns (argmax of every position or None, logits of the last position or None)."""
        t = np.ascontiguousarray(tokens, dtype=np.int32)
        am = np.zeros(len(t), np.int32) if argmax_all else None
        lg = np.zeros(VOCAB, np.float32) if logits_last else None
        if self.has_prefill:
            self.check(self.d.fn_prefill(t, len(t), am.ctypes.data if argmax_all else None,
                                         lg.ctypes.data if logits_last else None))
            return am, lg
        mt = self.max_tokens()
        for p in range(0, len(t), mt):
            if logits_last and p + mt >= len(t):
                a, l_ = self.forward(t[p:p + mt], logits=True)
                lg[:] = l_[-1]
            else:
                a = self.forward(t[p:p + mt])
            if argmax_all:
                am[p:p + len(a)] = a
        return am, lg

    def park_alloc(self, n):
        self.check(self.d.fn_park_alloc(n))

    def park_save(self, slot, snap, start):
        self.check(self.d.fn_park_save(slot, snap, start))

    def park_load(self, slot, start):
        self.check(self.d.fn_park_load(slot, start))

    def park_free(self, slot):
        self.check(self.d.fn_park_free(slot))

    def park_pos_bytes(self):
        return self.d.fn_park_pos_bytes()

    def snapshot_alloc(self, n):
        self.check(self.d.fn_snapshot_alloc(n))

    def snapshot_save(self, slot):
        self.check(self.d.fn_snapshot_save(slot))

    def snapshot_load(self, slot):
        self.check(self.d.fn_snapshot_load(slot))

    def debug_layers(self, buf):
        self.check(self.d.fn_debug_layers(buf.ctypes.data if buf is not None else None))

    def steer_load(self, path):
        """Load refusal directions (.npz from appliance/refusal_probe.py) to the cards.
        Each layer normalized to unit norm: scale then means residual-stream
        units (raw probe norms are 10-30x too big; scale 1.0 unnormalized
        collapses output -- observed 2026-10-30)."""
        if not self.has_steer:
            raise RuntimeError("steering needs a DLL built after 2026-10-30 (fn_steer_*)")
        d = np.ascontiguousarray(np.load(path)["direction"], dtype=np.float32)
        if d.shape != (NL, HCD):
            raise ValueError(f"direction shape {d.shape}, expected {(NL, HCD)}")
        n = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(n, 1e-12)
        for il in range(NL):
            self.check(self.d.fn_steer_load(il, d[il].ctypes.data, HCD))

    def steer_scale(self, s):
        """0 = off (bit-exact); >0 steers (output changes BY DESIGN)."""
        if not self.has_steer:
            raise RuntimeError("steering needs a DLL built after 2026-10-30 (fn_steer_*)")
        self.check(self.d.fn_steer_scale(float(s)))

    def steer_clear(self):
        if not self.has_steer:
            return
        self.check(self.d.fn_steer_clear())

    def dequant(self, qtype, raw, rows, cols):
        out = np.zeros((rows, cols), np.float32)
        self.check(self.d.fn_test_dequant(int(qtype), np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1), rows, cols, out))
        return out

    def gemv(self, qtype, raw, rows, cols, x):
        nt = x.shape[0]
        y = np.zeros((nt, rows), np.float32)
        self.check(self.d.fn_test_gemv(int(qtype), np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1), rows, cols,
                                       np.ascontiguousarray(x, dtype=np.float32), nt, y))
        return y
