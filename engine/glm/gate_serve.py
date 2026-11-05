"""Serve-mode gate: ONE faie_glm2.exe --serve load, every gate_chains_ref.json prompt sent back to back (state reset between
requests), each greedy chain compared token by token with the reference.

  python -I gate_serve.py            # cards must be free
"""
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
N = 16
refs = json.load(open(os.path.join(HERE, "gate_chains_ref.json"), encoding="utf-8"))
t0 = time.time()
p = subprocess.Popen([os.path.join(HERE, "faie_glm2.exe"), "--serve"], cwd=HERE, stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, text=True, bufsize=1)
for line in p.stdout:
    if line.startswith("READY"):
        break
    if line.startswith("FAIL"):
        raise SystemExit(line)
print(f"ready in {time.time() - t0:.1f} s")
ok = 0
for o in refs + refs[:1]:   # prompt 0 again at the end: the reset must give the same chain as the first request
    p.stdin.write(f"{N} - {','.join(map(str, o['ids']))}\n")
    p.stdin.flush()
    got, end = [], ""
    for line in p.stdout:
        if line.startswith("T "):
            got.append(int(line.split()[1]))
        elif line.startswith(("END", "ERR", "FAIL")):
            end = line.strip()
            break
    same = 0
    while same < min(len(got), len(o["gen"])) and got[same] == o["gen"][same]:
        same += 1
    ok += same == len(o["gen"])
    print(f"{'PASS' if same == len(o['gen']) else 'FAIL'} {same}/{len(o['gen'])}  {end}\n      got {got}")
print(f"{ok} of {len(refs) + 1} requests identical")
p.stdin.close()
p.wait(timeout=120)
