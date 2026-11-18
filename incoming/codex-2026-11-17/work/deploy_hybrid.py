import hashlib
import json
import os
import sys
from pathlib import Path

src = Path(__file__).resolve().parent
root = Path("E:/ABU/FAIE2")
package = Path("C:/Users/wirec/Documents/Codex/2026-11-16/re/outputs/FAIE-Studio")
sys.path.insert(0,str(root/"serve"))
from brains_scan import gguf_kv

rel = Path("registry/exclusive_models/selector.json")
front = root/"serve/fn_backends.brains.json"
manifest = package/"MANIFEST.sha256.json"
catalog = json.loads((root/"serve/brains.json").read_bytes())["brains"]
cfg = json.loads((root/rel).read_bytes())
assert (root/rel).read_bytes()==(package/rel).read_bytes()
routes = json.loads(front.read_bytes())
backend = next(b for b in routes["backends"] if b["name"]=="faie-dense")
for card in catalog:
    if card["arch"]!="qwen35" or card["id"] in {p["model"] for p in cfg["workers"]}:
        continue
    file = Path(card["files"][0])
    if not file.is_file() or "q4_k" not in file.name.lower():
        continue
    meta = gguf_kv(file)
    assert meta["general.architecture"]=="qwen35"
    model=card["id"]
    cfg["workers"].append(dict(id=model, model=model, context=meta["context_length"],
        port=8316, cwd=str(root/"serve"), startup_timeout=600,
        argv=[sys.executable,str(root/"serve/faie_dense_worker.py"),"--directory",str(file),"--alias",model,"--port","8316"]))
    backend["models"][model]=model
print("Registered",list(backend["models"]))
def data(obj):
    return (json.dumps(obj,indent=2)+"\n").encode()
updates={root/rel:data(cfg),package/rel:data(cfg),front:data(routes)}
hashes=json.loads(manifest.read_bytes())
hashes[rel.as_posix()]=hashlib.sha256(updates[package/rel]).hexdigest()
updates[manifest]=data(hashes)
for name in ("faie_qwen35_gguf.py","faie_dense_worker.py"):
    updates[root/"serve"/name]=(src/name).read_bytes()
updates[root/"LOG.md"]=(root/"LOG.md").read_bytes()+b"\n- Added dense qwen35 GGUF text execution to the FAIE worker; mixed-precision GGUF block decoding, recurrent state and attention, shape-driven layer placement.\n"
backup=src/"hybrid_before"
backup.mkdir()
orig={p:p.read_bytes() if p.exists() else None for p in updates}
(backup/"paths.json").write_bytes(data([str(p) for p in updates]))
applied=[]
try:
    for i,(p,b) in enumerate(updates.items()):
        if orig[p] is not None:
            (backup/str(i)).write_bytes(orig[p])
        assert (p.read_bytes() if p.exists() else None)==orig[p]
        tmp=p.with_suffix(p.suffix+".hybrid-tmp")
        with tmp.open("xb") as f:
            f.write(b)
        os.replace(tmp,p)
        applied.append(p)
except Exception:
    for p in reversed(applied):
        if p.read_bytes()==updates[p]:
            if orig[p] is None:
                p.unlink()
            else:
                p.write_bytes(orig[p])
    raise
