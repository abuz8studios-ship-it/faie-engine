"""Count the GPU entry kernels in an engine DLL with cuobjdump (read-only).

Usage: python dll_kernels.py [dll] [out.json]
Default: engine/faie2fn.dll -> isnad/evidence/dll_kernels.json
"""
import collections
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAIE2 = os.path.normpath(os.path.join(HERE, "..", ".."))
CUOBJDUMP = os.path.join(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"),
                         "bin", "cuobjdump.exe")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def family(mangled):
    m = re.match(r"_Z(\d+)", mangled)  # Itanium mangling: _Z<length><name>...
    return mangled[m.end():m.end() + int(m.group(1))] if m else mangled


def main(dll=os.path.join(FAIE2, "engine", "faie2fn.dll"), out=os.path.join(FAIE2, "isnad", "evidence", "dll_kernels.json")):
    sass = subprocess.run([CUOBJDUMP, "-sass", dll], capture_output=True, text=True, errors="replace").stdout
    funcs = re.findall(r"^\s+Function : (\S+)", sass, re.M)
    fam = collections.Counter(family(f) for f in funcs)
    gemv = {k: v for k, v in fam.items() if "gemv" in k.lower()}
    ver = subprocess.run([CUOBJDUMP, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    res = {
        "dll": os.path.relpath(dll, FAIE2), "dll_sha256": sha256(dll), "dll_bytes": os.path.getsize(dll),
        "tool": ver, "command": f'cuobjdump -sass "{dll}"  (count of "Function :" headers)',
        "entry_kernels": len(funcs), "gemv_kernels": sum(gemv.values()), "gemv_by_family": gemv,
        "families": dict(sorted(fam.items())),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "families"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
