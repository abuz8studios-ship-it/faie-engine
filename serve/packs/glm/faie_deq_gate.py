"""faie_deq gate: C++ dequant BIT-EXACT vs ggufx on real tensors."""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import get_tensor_raw, load_tensor

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()

CASES = [
    ("blk.0.ffn_gate.weight", 11),
    ("blk.19.attn_output.weight", 12),
    ("blk.0.attn_v.weight", 13),
    ("output.weight", 14),
    ("blk.19.indexer_compressor_gate.weight", 8),
    ("blk.0.attn_norm.weight", 0),
]


def main():
    exe = os.path.join(HERE, "faie_deq_test.exe")
    if not os.path.exists(exe):
        raise SystemExit("build faie_deq_test.exe first (build_glm_cuda.ps1 faie_deq_test)")
    allok = True
    for name, dt in CASES:
        raw, _, rdt = get_tensor_raw(name)
        assert rdt == dt, (name, rdt)
        exp = load_tensor(name, False)
        with open(os.path.join(HERE, "_dq_W.bin"), "wb") as f:
            f.write(raw)
        outp = os.path.join(HERE, "_dq_out.bin")
        r = subprocess.run([exe, os.path.join(HERE, "_dq_W.bin"), str(exp.size), str(dt), outp],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            print(r.stdout[-500:], r.stderr[-500:])
            raise SystemExit("faie_deq_test.exe failed")
        got = np.fromfile(outp, np.float32)
        same = bool(got.shape == exp.reshape(-1).shape and
                    (got.view(np.uint32) == exp.reshape(-1).view(np.uint32)).all())
        nd = int((got.view(np.uint32) != exp.reshape(-1).view(np.uint32)).sum()) if not same else 0
        print(f"{name.split('.')[-2]} DT={dt}: {'BIT-EXACT' if same else f'{nd} DIFFS'}")
        allok = allok and same
    for f in glob.glob(os.path.join(HERE, "_dq_*")):
        os.remove(f)
    print("GATE:", "PASS — C++ dequant bit-exact" if allok else "FAIL")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
