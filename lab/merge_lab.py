r"""FAIE Merge Lab: find and download Hugging Face models, merge them with mergekit (SLERP, TIES, DARE, passthrough
Frankenmerge), convert to GGUF and serve the result on CPU so Bench Lab can score it. Free tools only.

  python lab\merge_lab.py recipes                                  # recipes in lab\recipes\*.yml
  python lab\merge_lab.py hf-search "qwen2.5 0.5b instruct" [--limit 10]
  python lab\merge_lab.py hf-download Qwen/Qwen2.5-0.5B-Instruct   # -> lab\models\Qwen__Qwen2.5-0.5B-Instruct
  python lab\merge_lab.py merge slerp_qwen05 [--name NAME]         # -> lab\merges\NAME (safetensors + MERGE.json)
  python lab\merge_lab.py gguf NAME [--outtype q8_0]               # -> lab\merges\NAME\NAME-q8_0.gguf
  python lab\merge_lab.py serve NAME --port 8391 [--engine faie|llama] [--threads 6]
  python lab\merge_lab.py list                                     # downloaded models + merges

mergekit runs in lab\.venv-merge (isolated; the system Python packages that serve the live models are untouched).
Merges run on CPU (no GPU memory). Recipe paths are relative to lab\.
"""
import argparse, hashlib, json, os, pathlib, re, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
VENV_PY = HERE / ".venv-merge" / "Scripts" / "python.exe"
SYS_PY = r"C:\Program Files\Python311\python.exe"
LLAMA_SRC = pathlib.Path(r"E:\ABU\MODELS\runtime\src\llama.cpp-b11960")
LLAMA_BIN = pathlib.Path(r"E:\ABU\MODELS\runtime\llama-b11960-cuda13")
FAIE_SERVE = HERE.parent / "serve"


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def cmd_recipes(a):
    for p in sorted((HERE / "recipes").glob("*.yml")):
        txt = p.read_text(encoding="utf-8"); m = re.search(r"merge_method:\s*(\S+)", txt)
        doc = " ".join(l[1:].strip() for l in txt.splitlines() if l.startswith("#"))
        print(f"{p.stem:36s} {m.group(1) if m else '?':12s} {doc[:110]}")


def cmd_hf_search(a):
    from huggingface_hub import HfApi
    for m in HfApi().list_models(search=a.query, sort="downloads", limit=a.limit, expand=["downloads", "likes", "pipeline_tag", "safetensors"]):
        params = getattr(m, "safetensors", None); total = getattr(params, "total", None) if params else None
        print(f"{m.id:60s} downloads={getattr(m, 'downloads', 0) or 0:<10} likes={getattr(m, 'likes', 0) or 0:<6} "
              f"params={f'{total / 1e9:.2f}B' if total else '?':>7} {getattr(m, 'pipeline_tag', '') or ''}")


def cmd_hf_download(a):
    dest = HERE / "models" / a.repo.replace("/", "__")
    cmd = ["hf", "download", a.repo, "--local-dir", str(dest)] + sum((["--include", i] for i in a.include), [])
    if not a.include:
        cmd += ["--exclude", "*.gguf", "--exclude", "*.pth", "--exclude", "original/*"]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


def cmd_merge(a):
    recipe = HERE / "recipes" / f"{a.recipe}.yml"
    name = a.name or a.recipe
    out = HERE / "merges" / name
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already exists; pick another --name (nothing is overwritten)")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(VENV_PY), "-m", "mergekit.scripts.run_yaml", str(recipe), str(out), "--copy-tokenizer", "--lazy-unpickle",
           "--allow-crimes", "--out-shard-size", "5B"]
    t0 = time.time(); print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(HERE))  # mergekit default is --no-cuda; hiding GPUs breaks torch's triton probe
    if rc:
        sys.exit(f"mergekit failed rc={rc}")
    srcs = sorted(set(re.findall(r"models/[^\s\]]+", recipe.read_text(encoding="utf-8"))))
    card = dict(name=name, recipe=recipe.name, recipe_sha256=sha(recipe), recipe_text=recipe.read_text(encoding="utf-8"),
                sources=[dict(path=s, revision=_rev(HERE / s)) for s in srcs], mergekit=_ver(),
                wall_s=round(time.time() - t0, 1), made=time.strftime("%Y-%m-%d %H:%M:%S"), device="cpu",
                files={p.name: p.stat().st_size for p in out.iterdir() if p.is_file()})
    (out / "MERGE.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    print(json.dumps({k: card[k] for k in ("name", "recipe", "wall_s", "files")}, indent=1))


def _rev(p):
    for f in (p / ".cache" / "huggingface" / "download").glob("*.metadata") if (p / ".cache").exists() else []:
        try:
            return f.read_text().splitlines()[0]
        except Exception:
            pass
    return None


def _ver():
    try:
        return subprocess.check_output([str(VENV_PY), "-c", "import importlib.metadata as m;print(m.version('mergekit'))"], text=True).strip()
    except Exception:
        return None


def cmd_gguf(a):
    d = HERE / "merges" / a.name if (HERE / "merges" / a.name).exists() else HERE / "models" / a.name
    out = d / f"{a.name}-{a.outtype}.gguf"
    if out.exists():
        sys.exit(f"{out} already exists (nothing is overwritten)")
    env = {**os.environ, "PYTHONPATH": str(LLAMA_SRC / "gguf-py")}
    cmd = [SYS_PY, str(LLAMA_SRC / "convert_hf_to_gguf.py"), str(d), "--outfile", str(out), "--outtype", a.outtype]
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env)
    if rc == 0:
        print(f"{out}  {out.stat().st_size / 1e6:.1f} MB  sha256 {sha(out)[:16]}")
    sys.exit(rc)


def cmd_serve(a):
    d = HERE / "merges" / a.name if (HERE / "merges" / a.name).exists() else HERE / "models" / a.name
    gg = sorted(d.glob("*.gguf"))
    log = open(HERE / "logs" / f"serve_{a.name}_{a.port}.log", "ab")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads)}
    if a.engine == "faie":
        src = str(gg[0]) if (a.gguf and gg) else str(d)
        cmd = [SYS_PY, str(FAIE_SERVE / "faie_dense_worker.py"), "--directory", src, "--alias", a.name, "--port", str(a.port), "--device", "cpu"]
        if a.gguf:
            cmd.append("--gguf")
        cwd = str(FAIE_SERVE)
    else:
        if not gg:
            sys.exit("no GGUF yet: run merge_lab.py gguf first")
        cmd = [str(LLAMA_BIN / "llama-server.exe"), "-m", str(gg[0]), "--alias", a.name, "--port", str(a.port), "--host", "127.0.0.1",
               "-t", str(a.threads), "-ngl", "0", "-c", str(a.ctx), "-np", str(a.parallel), "--jinja"]
        cwd = str(HERE)
    print(" ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0))
    eps = HERE / "endpoints.json"; cur = json.loads(eps.read_text()) if eps.exists() else {}
    cur[f"{a.name}@{a.port}"] = dict(base_url=f"http://127.0.0.1:{a.port}/v1", model=a.name, engine=a.engine, pid=p.pid, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    eps.write_text(json.dumps(cur, indent=1))
    print(f"pid {p.pid}  http://127.0.0.1:{a.port}/v1  model={a.name}  (registered in lab\\endpoints.json)")


def cmd_list(a):
    for kind in ("models", "merges"):
        for d in sorted((HERE / kind).glob("*")):
            if d.is_dir():
                size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and ".cache" not in f.parts)
                print(f"{kind:7s} {d.name:48s} {size / 1e9:6.2f} GB  gguf={','.join(p.name for p in d.glob('*.gguf')) or '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("recipes"); sp.add_parser("list")
    s = sp.add_parser("hf-search"); s.add_argument("query"); s.add_argument("--limit", type=int, default=10)
    s = sp.add_parser("hf-download"); s.add_argument("repo"); s.add_argument("--include", action="append", default=[])
    s = sp.add_parser("merge"); s.add_argument("recipe"); s.add_argument("--name")
    s = sp.add_parser("gguf"); s.add_argument("name"); s.add_argument("--outtype", default="q8_0")
    s = sp.add_parser("serve"); s.add_argument("name"); s.add_argument("--port", type=int, required=True)
    s.add_argument("--engine", choices=["faie", "llama"], default="faie"); s.add_argument("--gguf", action="store_true")
    s.add_argument("--threads", type=int, default=6); s.add_argument("--ctx", type=int, default=8192); s.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    dict(recipes=cmd_recipes, list=cmd_list, **{"hf-search": cmd_hf_search, "hf-download": cmd_hf_download},
         merge=cmd_merge, gguf=cmd_gguf, serve=cmd_serve)[a.cmd](a)


if __name__ == "__main__":
    main()
