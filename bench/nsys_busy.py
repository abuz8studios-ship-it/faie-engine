"""GPU busy vs idle from an nsys sqlite export: where does a decode token's time go?
  py -3.11 nsys_busy.py trace.sqlite [n_tokens]
Prints per device: kernel count, busy ms (union of kernel intervals), span ms, plus top kernels by time."""
import sqlite3, sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 0
names = dict(db.execute('select id, value from StringIds'))
rows = db.execute('select start, end, deviceId, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall()
if not rows:
    sys.exit('no kernels in trace')
t0, t1 = rows[0][0], max(r[1] for r in rows)
print(f'trace span {(t1 - t0) / 1e6:.1f} ms, kernels {len(rows)}')
by_dev = defaultdict(list)
for s, e, d, n in rows:
    by_dev[d].append((s, e, n))
for d, ks in sorted(by_dev.items()):
    busy, cur_s, cur_e = 0, None, None
    for s, e, _ in ks:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = ks[-1][1] - ks[0][0]
    line = f'GPU{d}: kernels {len(ks)}  busy {busy / 1e6:.1f} ms  span {span / 1e6:.1f} ms  busy% {100 * busy / span:.1f}'
    if ntok:
        line += f'  | per token: {len(ks) / ntok:.0f} kernels, {busy / 1e6 / ntok:.2f} ms busy'
    print(line)
    tot = defaultdict(int)
    for s, e, n in ks:
        tot[names.get(n, str(n))] += e - s
    for n, t in sorted(tot.items(), key=lambda x: -x[1])[:8]:
        print(f'    {t / 1e6:8.1f} ms  {n[:90]}')
for tbl in ('CUPTI_ACTIVITY_KIND_MEMCPY',):
    try:
        m = db.execute(f'select count(*), sum(end-start), sum(bytes) from {tbl}').fetchone()
        print(f'{tbl}: n={m[0]} time={(m[1] or 0) / 1e6:.1f} ms bytes={(m[2] or 0) / 1e6:.1f} MB')
    except sqlite3.Error as ex:
        print(tbl, ex)
