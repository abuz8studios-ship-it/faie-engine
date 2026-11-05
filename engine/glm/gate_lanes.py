"""Multi-lane gate for faie_glm2.exe --serve (one load for everything).

  python -I gate_lanes.py gate  [gen]     solo chains of 16 corpus prompts, then 5 and 16 of them at once:
                                          every concurrent chain must equal its solo chain token for token
  python -I gate_lanes.py bench [gen]     aggregate tok/s + per-lane p50/p95 (inter-token ms, ttft) at 1, 4, 8, 16

Environment passes through to the engine (G2_ADAPT=0 freezes expert placement, so a row's math can't depend on what
else ran before it).
"""
import os
import statistics
import subprocess
import sys
import threading
import time
import queue

HERE = os.path.dirname(os.path.abspath(__file__))
STOPS = "-"


class Eng:
    def __init__(self):
        self.p = subprocess.Popen([os.path.join(HERE, "faie_glm2.exe"), "--serve"], cwd=HERE, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        for line in self.p.stdout:
            print("engine:", line.rstrip(), flush=True)
            if line.startswith("READY"):
                break
            if line.startswith("FAIL"):
                raise SystemExit(line)
        self.q = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            t = time.perf_counter()
            f = line.split()
            if not f:
                continue
            if f[0] in ("T", "END", "ERR") and len(f) > 1 and f[1] in self.q:
                self.q[f[1]].put((t, f))
            else:
                print("engine:", line.rstrip(), flush=True)
                if f[0] == "FAIL":
                    for q in self.q.values():
                        q.put((t, f))

    def submit(self, rid, ids, gen):
        q = queue.Queue()
        self.q[rid] = q
        with self.lock:
            self.p.stdin.write(f"R {rid} {gen} {STOPS} {','.join(map(str, ids))}\n")
            self.p.stdin.flush()
        return q

    @staticmethod
    def collect(q, t0):
        toks, ts, end = [], [], None
        while True:
            t, f = q.get()
            if f[0] == "T":
                toks.append(int(f[2]))
                ts.append(t)
            elif f[0] == "END":
                end = f
                break
            else:
                raise RuntimeError(" ".join(f))
        return {"toks": toks, "ts": ts, "t0": t0, "end": end}

    def run(self, reqs, gen):
        """reqs: list of (rid, ids), all submitted at once; returns rid -> result"""
        t0 = time.perf_counter()
        qs = [(rid, self.submit(rid, ids, gen)) for rid, ids in reqs]
        out = {rid: self.collect(q, t0) for rid, q in qs}
        for rid, _ in qs:
            del self.q[rid]
        return out, time.perf_counter() - t0


def prompts(n):
    L = [l.strip() for l in open(os.path.join(HERE, "route_corpus_20261103.txt")) if l.strip()]
    L = [list(map(int, l.split(","))) for l in L]
    L = [x for x in L if len(x) <= 120]   # the 360-token lines are the prefill gate's
    return L[:n]


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def gate(gen):
    P = prompts(16)
    e = Eng()
    solo = {}
    for i, ids in enumerate(P):
        r, _ = e.run([(f"s{i}", ids)], gen)
        solo[i] = r[f"s{i}"]["toks"]
        print(f"solo {i:2d} ({len(ids)} prompt): {solo[i]}", flush=True)
    ok_all = True
    for k in (5, 16):
        res, wall = e.run([(f"c{k}_{i}", P[i]) for i in range(k)], gen)
        ok = 0
        for i in range(k):
            got = res[f"c{k}_{i}"]["toks"]
            same = 0
            while same < min(len(got), len(solo[i])) and got[same] == solo[i][same]:
                same += 1
            good = same == len(solo[i]) == len(got)
            ok += good
            if not good:
                print(f"  c{k} lane {i}: FAIL at {same}: solo {solo[i]}\n                 got  {got}", flush=True)
        ok_all = ok_all and ok == k
        print(f"{k} concurrent: {ok}/{k} identical to their solo chains ({k * gen / wall:.2f} tok/s aggregate)", flush=True)
    print("GATE", "PASS" if ok_all else "FAIL", flush=True)
    e.p.stdin.close()
    e.p.wait()


def bench(gen):
    P = prompts(16)
    e = Eng()
    e.run([("warm", P[0])], 16)
    for k in (1, 4, 8, 16):
        res, wall = e.run([(f"b{k}_{i}", P[i % len(P)]) for i in range(k)], gen)
        itl, ttft, ntok = [], [], 0
        for r in res.values():
            ntok += len(r["toks"])
            ttft.append((r["ts"][0] - r["t0"]) * 1e3)
            itl += [(b - a) * 1e3 for a, b in zip(r["ts"], r["ts"][1:])]
        lane_tps = [(len(r["toks"]) - 1) / (r["ts"][-1] - r["ts"][0]) for r in res.values() if len(r["toks"]) > 1]
        print(f"N={k:2d}: aggregate {ntok / wall:6.2f} tok/s ({ntok} tokens, {wall:.1f} s) | per-lane decode "
              f"{statistics.median(lane_tps):5.2f} tok/s median | inter-token p50 {pct(itl, 50):6.1f} ms p95 "
              f"{pct(itl, 95):6.1f} ms | ttft p50 {pct(ttft, 50):7.0f} ms p95 {pct(ttft, 95):7.0f} ms", flush=True)
    e.p.stdin.close()
    e.p.wait()


if __name__ == "__main__":
    gen = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    {"gate": gate, "bench": bench}[sys.argv[1]](gen)
