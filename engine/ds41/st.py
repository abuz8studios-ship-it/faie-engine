"""FAIE's own safetensors reader for the DeepSeek-V4.1 master on G: (no safetensors package; headers are JSON).

  M = Master()                    every tensor's shard, dtype, shape, byte range (headers of all 48 shards, ~1 s)
  M.raw(name) -> np.ndarray        the stored bytes as their numpy dtype (uint8 for F8/E8M0, int8 for packed FP4)
  M.f32(name) -> torch.Tensor      dequantized fp32: F8_E4M3 x E8M0 32x32 blocks, packed FP4 x E8M0 per 32, BF16, F32
  M.rows(name, idx)                selected rows only (Engram tables: ~48 random reads a token, never the whole table)

Read-only. Files are opened unbuffered per read; nothing on G: is ever written.
"""
import json
import os
import struct

import numpy as np
import torch

ROOT = r"G:\Models\DeepSeek-V4.1-Flash-1017"
NP = {"F32": np.float32, "BF16": np.uint16, "F16": np.float16, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8,
      "I8": np.int8, "I32": np.int32, "I64": np.int64, "U8": np.uint8}
SIZE = {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "I32": 4, "I64": 8, "U8": 1}
FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class Master:
    def __init__(self, root=ROOT):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json"), encoding="utf-8") as fh:
            self.weight_map = json.load(fh)["weight_map"]
        self.t = {}   # name -> (path, dtype, shape, absolute offset, nbytes)
        for shard in sorted(set(self.weight_map.values())):
            p = os.path.join(root, shard)
            with open(p, "rb") as fh:
                n, = struct.unpack("<Q", fh.read(8))
                hdr = json.loads(fh.read(n))
            base = 8 + n
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.t[k] = (p, v["dtype"], tuple(v["shape"]), base + a, b - a)

    def __contains__(self, name):
        return name in self.t

    def raw(self, name):
        p, dt, shape, off, nb = self.t[name]
        with open(p, "rb", buffering=0) as fh:
            fh.seek(off)
            buf = fh.read(nb)
        return np.frombuffer(buf, dtype=NP[dt]).reshape(shape)

    def rows(self, name, idx):
        """Rows idx (1-D ints) of a 2-D tensor, one read per row, without reading the rest."""
        p, dt, shape, off, nb = self.t[name]
        rb = nb // shape[0]
        out = np.empty((len(idx), rb), dtype=np.uint8)
        with open(p, "rb", buffering=0) as fh:
            for i, r in enumerate(np.asarray(idx).tolist()):
                fh.seek(off + int(r) * rb)
                out[i] = np.frombuffer(fh.read(rb), dtype=np.uint8)
        return out.view(NP[dt]).reshape((len(idx),) + shape[1:])

    def dtype(self, name):
        return self.t[name][1]

    def shape(self, name):
        return self.t[name][2]

    def f32(self, name):
        """The tensor in fp32. Quantized weights are combined with their `.scale` sibling."""
        dt = self.dtype(name)
        a = self.raw(name)
        if dt == "F32":
            return torch.from_numpy(a.copy())
        if dt == "BF16":
            return bf16(a)
        if dt == "F8_E4M3":
            w = e4m3(a)
            sn = name[:-len("weight")] + "scale" if name.endswith("weight") else None
            if sn and sn in self.t:
                s = e8m0(self.raw(sn))
                if w.dim() == 2 and s.shape == ((w.shape[0] + 31) // 32, (w.shape[1] + 31) // 32):
                    s = s.repeat_interleave(32, 0)[: w.shape[0]].repeat_interleave(32, 1)[:, : w.shape[1]]
                elif w.dim() == 2 and s.shape == (w.shape[0], w.shape[1] // 32):   # per-row blocks (Engram table)
                    s = s.repeat_interleave(32, 1)
                else:
                    raise ValueError(f"{name}: scale {tuple(s.shape)} does not fit weight {tuple(w.shape)}")
                w = w * s
            return w
        if dt == "I8":   # packed FP4 (E2M1), two per byte, low nibble first, with per-32 E8M0 scales along K
            w = fp4(a)
            s = e8m0(self.raw(name[:-len("weight")] + "scale"))
            return w * s.repeat_interleave(32, 1)
        if dt == "F8_E8M0":
            return e8m0(a)
        return torch.from_numpy(a.astype(np.float32))


def bf16(a):
    return torch.from_numpy(a.astype(np.uint16).astype(np.int32) << 16).view(torch.float32).clone()


def e4m3(a):
    return torch.from_numpy(np.ascontiguousarray(a)).view(torch.float8_e4m3fn).float()


def e8m0(a):
    """2^(b - 127); 255 is NaN in the format (not expected in weights)."""
    return torch.from_numpy(np.ascontiguousarray(a)).view(torch.float8_e8m0fnu).float()


def fp4(a):
    u = torch.from_numpy(np.ascontiguousarray(a).view(np.uint8)).long()
    return torch.stack([FP4[u & 15], FP4[u >> 4]], -1).flatten(-2)
