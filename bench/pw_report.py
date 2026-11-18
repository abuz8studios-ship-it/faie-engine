"""Per-token table for the 2026-11-08 profile window (bench/profile_window.ps1).

Reads bench/runs/concurrency_pw_*_{cold,warm}_*.json and bench/runs/engine_pw_*.log.
Prints: per start and phase decode/aggregate/J per token, engine `glm stat` means
(first 4 requests = cold, last 4 = warm), KDA graph lines, spec acceptance,
`glm fast prof` per card and the last `glm lane prof` line.
Usage: python bench/pw_report.py [runs_dir]
"""
import glob, json, os, re, statistics, sys

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "runs")
STAT = re.compile(r"glm stat: decode ([\d.]+) ms/tok .*?vram hit ([\d.]+)% \| ram fetches ([\d.]+)/tok \| "
                  r"disk ([\d.]+) reads/tok in [\d.]+ waits/tok, ([\d.]+) ms/tok \| promotions [\d.]+/tok \| "
                  r"cpu lane ([\d.]+)/tok in ([\d.]+) ms/tok")


def starts():
    out = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "concurrency_pw_*_*_*.json"))):
        m = re.search(r"concurrency_pw_(\d+)_(\w+?)_(cold|warm)_", os.path.basename(f))
        if m:
            out.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = f
    return out


def level1(path):
    d = json.load(open(path))
    lv = d["levels"][0]
    w = lv["system"]["gpu_watts"]
    return dict(agg=lv["aggregate_tps"], dec=lv["decode_tps"]["p50"], ttft=lv["ttft_s"]["p50"], watts=w,
                jtok=w / lv["aggregate_tps"], util=lv["system"]["gpu_util_pct"], ok=f'{lv["ok"]}/{lv["requests"]}',
                iso=lv["isolated"])


def engine(num, name):
    p = os.path.join(RUNS, f"engine_pw_{num}_{name}.log")
    txt = open(p, errors="replace").read() if os.path.exists(p) else ""
    stats = [tuple(map(float, m.groups())) for m in STAT.finditer(txt)]
    half = len(stats) // 2
    def mean(rows):
        return [statistics.mean(c) for c in zip(*rows)] if rows else None
    prof = {}
    for m in re.finditer(r"glm fast prof (CUDA\d) \((\d+) tokens, ([\d.]+) ms/token of GPU stream time\):\n((?:  \S+\s+[\d.]+ ms/token\s+[\d.]+%\n)+)", txt):
        rows = re.findall(r"  (\S+)\s+([\d.]+) ms/token\s+([\d.]+)%", m.group(4))
        prof[m.group(1)] = (int(m.group(2)), float(m.group(3)), rows)
    lane = re.findall(r"glm lane prof: .*", txt)
    return dict(cold=mean(stats[:half]), warm=mean(stats[half:]), n=len(stats),
                kda=re.findall(r"glm KDA graphs: .*", txt), spec=re.findall(r"glm spec: .*", txt),
                prof=prof, lane=lane[-1] if lane else None)


def main():
    S = starts()
    by_cfg = {}
    for (num, name), ph in S.items():
        by_cfg.setdefault(name, []).append(num)
    print("## Level-1 serial, 4 requests x 128 tokens per phase; J/token = gpu_watts / aggregate_tps (GPU only)\n")
    print("| config | start | phase | ok | agg tok/s | decode p50 | TTFT p50 s | GPU W | J/token |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in ("plain", "prof", "nospec", "graph"):
        for num in sorted(by_cfg.get(name, [])):
            for phase in ("cold", "warm"):
                f = S[(num, name)].get(phase)
                if not f:
                    print(f"| {name} | {num} | {phase} | missing | | | | | |"); continue
                r = level1(f)
                print(f"| {name} | {num} | {phase} | {r['ok']} | {r['agg']:.2f} | {r['dec']:.1f} | {r['ttft']:.2f} | {r['watts']:.0f} | {r['jtok']:.1f} |")
    print("\n## Engine `glm stat` means (requests 1-4 cold, 5-8 warm)\n")
    print("| config | start | phase | decode ms/tok | VRAM hit % | RAM fetch/tok | disk reads/tok | disk ms/tok | CPU lane experts/tok | CPU lane ms/tok |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    E = {}
    for name in ("plain", "prof", "nospec", "graph"):
        for num in sorted(by_cfg.get(name, [])):
            e = E[(num, name)] = engine(num, name)
            for phase in ("cold", "warm"):
                v = e[phase]
                if v:
                    print(f"| {name} | {num} | {phase} | {v[0]:.1f} | {v[1]:.1f} | {v[2]:.2f} | {v[3]:.2f} | {v[4]:.2f} | {v[5]:.1f} | {v[6]:.1f} |")
    print("\n## Graphs and speculation\n")
    for (num, name), e in sorted(E.items()):
        print(f"- {num} {name}: stat lines {e['n']}; KDA: {e['kda'] or 'none'}; spec: {e['spec'] or 'none'}")
    print("\n## `glm fast prof` per card (prof starts; cold+warm together; 'start' = wait for the previous card)\n")
    for (num, name), e in sorted(E.items()):
        if not e["prof"]:
            continue
        for card, (ntok, ms, rows) in sorted(e["prof"].items()):
            print(f"- start {num} {card}: {ntok} tokens, {ms:.2f} ms/token GPU stream time")
            print("  " + ", ".join(f"{k} {v}" for k, v, _ in rows[:10]))
        print(f"- start {num} lane: {e['lane']}")


if __name__ == "__main__":
    main()
