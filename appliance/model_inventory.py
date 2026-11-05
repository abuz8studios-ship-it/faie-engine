"""FAIE2 model inventory: find known GGUFs on all fixed disks BEFORE any network.

Rule: inventory first, fetch only what's missing, verify every byte.
Usage: python model_inventory.py [--registry models.json] [--verify]
  --verify also sha256-checks found files (slow on 76 GB; default: name+size).
Exit 0 + JSON report on stdout. Never downloads, never deletes.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def fixed_roots():
    roots = []
    if os.name == "nt":
        import string
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        for i, letter in enumerate(string.ascii_uppercase):
            if not (mask >> i) & 1:
                continue
            root = letter + ":\\"
            try:
                dtype = ctypes.windll.kernel32.GetDriveTypeW(root)
            except OSError:
                continue
            if dtype == 3:  # DRIVE_FIXED
                roots.append(root)
    else:
        roots = ["/"]
    return roots


def sha256_of(path, head_only=0):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if head_only:
            h.update(f.read(head_only))
        else:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def main():
    registry = os.path.join(HERE, "models.json")
    verify = False
    roots = None
    args = list(sys.argv[1:])
    while args:
        a = args.pop(0)
        if a == "--verify":
            verify = True
        elif a == "--root" and args:
            roots = [args.pop(0)]
        elif a.endswith(".json"):
            registry = a
    if roots is None:
        roots = fixed_roots()
    with open(registry) as f:
        reg = json.load(f)

    # Index wanted files by basename -> spec (first hit wins; sizes must match).
    wanted = {}
    for model in reg["models"]:
        for spec in model["files"]:
            wanted.setdefault(os.path.basename(spec["path"]), []).append(
                (model["id"], spec)
            )

    found, missing = {}, set()
    for model in reg["models"]:
        for spec in model["files"]:
            missing.add((model["id"], spec["path"]))

    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if fn not in wanted:
                    continue
                full = os.path.join(dirpath, fn)
                try:
                    size = os.path.getsize(full)
                except OSError:
                    continue
                for model_id, spec in wanted[fn]:
                    if size != spec["size"]:
                        continue
                    key = (model_id, spec["path"])
                    if key in found:
                        continue
                    entry = {"path": full, "size": size, "sha256": None,
                             "ok": None}
                    if verify:
                        entry["sha256"] = sha256_of(full)
                        entry["ok"] = (entry["sha256"] == spec["sha256"])
                    found[key] = entry
                    missing.discard(key)
            if not missing:
                break

    report = {
        "roots": roots,
        "found": [{"model": m, "file": p, **e} for (m, p), e in sorted(found.items())],
        "missing": [{"model": m, "file": p} for (m, p) in sorted(missing)],
        "complete": not missing,
    }
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
