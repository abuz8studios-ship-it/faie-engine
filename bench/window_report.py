"""Summarize one isolated window: kernels, per-config engine plan and stats, every run's required fields."""
import glob, json, re, statistics as st
from pathlib import Path

R = Path(__file__).parent / "runs"


def text(p):
    b = Path(p).read_bytes()
    return (b.decode("utf-16") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8", "replace")).replace("\x00", "")


k = R / "regression_kernels.log"
if k.exists():
    s = text(k)
    print("== kernels")
    print("\n".join(l[:110] for l in s.splitlines() if re.search(r"tests passed|tests failed|Test +#\d+|\*\*\*|Not Run|No tests", l)))

print("\n== engine plan per instance")
for log in sorted(R.glob("engine_*.log")):
    s = text(log)
    ram = [float(x) for x in re.findall(r"RAM tier ([\d.]+) GB pinned", s)]
    pool = [float(x) for x in re.findall(r"expert pool ([\d.]+) GB", s)]
    warn = re.findall(r"caps the RAM tier (\d+) GB below the free RAM \(([\d.]+) GB free", s)
    free = re.findall(r"WARNING - ([\d.]+) GB of RAM free", s)
    stats = [tuple(map(float, m)) for m in re.findall(
        r"decode ([\d.]+) ms/tok.*?hit ([\d.]+)%.*?ram fetches ([\d.]+)/tok.*?disk ([\d.]+) reads/tok in [\d.]+ waits/tok, ([\d.]+) ms/tok.*?promotions ([\d.]+)/tok.*?cpu lane ([\d.]+)/tok in ([\d.]+) ms", s)]
    med = [round(st.median(r[i] for r in stats), 1) for i in range(8)] if stats else []
    acc = re.findall(r"(\d+) of (\d+) drafts accepted", s)
    a, b = sum(int(x) for x, _ in acc), sum(int(y) for _, y in acc)
    print(f"{log.stem[7:]:16} pool {sum(pool[:2]):5.1f} GB  ram {sum(ram[:2]):5.1f} GB  capped {warn[:1]} after-free {free[:1]}  "
          f"n={len(stats)} [ms/tok hit ramf diskrd diskms promo cpun cpums] {med}  draft {a}/{b} {100 * a / max(b, 1):.0f}%  done={s.count('] done:')}")

print("\n== runs")
print(f"{'name':16} {'phase':4} {'lane':10} {'cc':2} {'par':3} {'ctx':6} {'lvl':>3} {'ok':>5} {'tput':>6} {'dec50':>6} {'dec95':>6} "
      f"{'ttft50':>7} {'ttft95':>7} {'errs':>4} {'commit':>6} {'ramfree':>7} {'pf%':>4} {'foreign':>7} {'same':>6}")
for f in sorted(glob.glob(str(R / "concurrency_*_*_2026*.json")), key=lambda x: Path(x).stat().st_mtime):
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    z = d.get("settings") or {}
    if not z:
        continue
    for r in d["levels"]:
        y = r["system"]
        print(f"{d['name']:16} {d['phase']:4} {str(z.get('cpu_lane')):10} {z.get('cold_cache'):2} {z.get('parallel'):3d} {z.get('context_length'):6} "
              f"{r['level']:3d} {r['ok']:2d}/{r['requests']:<2d} {r['aggregate_tps']:6.2f} {r['decode_tps']['p50'] or 0:6.1f} {r['decode_tps']['p95'] or 0:6.1f} "
              f"{r['ttft_s']['p50']:7.2f} {r['ttft_s']['p95']:7.2f} {len(r['errors']):4d} {y.get('commit_gb_max', 0):6.1f} {y.get('ram_avail_gb_min', 0):7.1f} "
              f"{y.get('pagefile_pct_max', 0):4.0f} {str(r.get('foreign_requests')):>7} {r.get('identical_to_reference') or '-':>6}")
