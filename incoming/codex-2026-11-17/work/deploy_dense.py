import hashlib
import json
import os
import sys
from pathlib import Path

src = Path(__file__).resolve().parent
root = Path("E:/ABU/FAIE2")
package = Path("C:/Users/wirec/Documents/Codex/2026-11-16/re/outputs/FAIE-Studio")
updates = {}


def data(obj):
    return (json.dumps(obj, indent=2) + "\n").encode()


for filename, directory in [("faie_qwen_dense.py","serve"), ("faie_dense_worker.py","serve"), ("faie_hub.py","tools")]:
    dest = root/directory/filename
    assert not dest.exists()
    updates[dest] = (src/filename).read_bytes()

models = {"qwen3-1.7b-base":Path("E:/ABU/MODELS/llm/qwen3-1.7b-base"),
          "qwen3-4b-base":Path("E:/ABU/MODELS/hf_cache/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539")}
rel = Path("registry/exclusive_models/selector.json")
cfg = json.loads((root/rel).read_bytes())
for model, directory in models.items():
    cfg_model = json.loads((directory/"config.json").read_bytes())
    idx = json.loads((directory/"model.safetensors.index.json").read_bytes())
    assert all((directory/name).is_file() for name in set(idx["weight_map"].values()))
    cfg["workers"].append(dict(id=model, model=model, context=cfg_model["max_position_embeddings"],
        port=8316, cwd=str(root/"serve"), startup_timeout=600,
        argv=[sys.executable,str(root/"serve/faie_dense_worker.py"),"--directory",str(directory),
              "--alias",model,"--port","8316"]))
assert (root/rel).read_bytes() == (package/rel).read_bytes()
updates[root/rel] = updates[package/rel] = data(cfg)
front = root/"serve/fn_backends.brains.json"
fc = json.loads(front.read_bytes())
fc["backends"].append(dict(name="faie-dense",type="openai",enabled=True,fallback=False,
    base_url="http://127.0.0.1:8350/v1",models={m:m for m in models},timeout=1800,managed_selector=True))
updates[front] = data(fc)
manifest = package/"MANIFEST.sha256.json"
hashes = json.loads(manifest.read_bytes())
hashes[rel.as_posix()] = hashlib.sha256(updates[package/rel]).hexdigest()
updates[manifest] = data(hashes)
cli = root/"faie.ps1"
old = cli.read_text()
assert "'status', 'list', 'run', 'build'" in old
new = old.replace("'status', 'list', 'run', 'build'", "'status', 'list', 'run', 'build', 'hub-search', 'hub-info'")
new = new.replace("    'status' {", """    { $_ -in 'hub-search','hub-info' } {
        $action = if ($Cmd -eq 'hub-search') { 'search' } else { 'inspect' }
        & 'C:/Program Files/Python311/python.exe' (Join-Path $root 'tools/faie_hub.py') $action $Brain
        exit $LASTEXITCODE
    }
    'status' {""")
updates[cli] = new.encode()
log = root/"LOG.md"
updates[log] = log.read_bytes() + b"\n- Added FAIE dense Qwen3 safetensors worker and public Hugging Face metadata commands, preserving exclusive selection.\n"
backup = src/"dense_before"
backup.mkdir()
originals = {p:p.read_bytes() if p.exists() else None for p in updates}
for i,(p,b) in enumerate(originals.items()):
    if b is not None:
        (backup/str(i)).write_bytes(b)
(backup/"paths.json").write_bytes(data([str(p) for p in updates]))
applied = []
try:
    for p,b in updates.items():
        assert (p.read_bytes() if p.exists() else None) == originals[p]
        tmp = p.with_suffix(p.suffix+".faie-dense-tmp")
        with tmp.open("xb") as handle:
            handle.write(b)
        os.replace(tmp,p)
        applied.append(p)
except Exception:
    for p in reversed(applied):
        if p.read_bytes() == updates[p]:
            if originals[p] is None:
                p.unlink()
            else:
                p.write_bytes(originals[p])
    raise
print("Installed", len(updates), "files/updates")
