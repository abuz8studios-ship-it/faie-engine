"""Re-derive the old cross-GPU hop breakdown (FN_REPORT_2026-10-28 section 2) from the post-fusion nsys trace.

Input:  flashnext/prof_fusion/final.sqlite (nsys export, 2026-10-26 21:21, the fusion build that preceded the
        zero-copy hop). Output: isnad/evidence/hop_profile.json.

Per decode step, on the critical path from GPU0's last compute kernel to GPU1's first kernel:
  kernel_to_copy   GPU0 last kernel end -> 40 KB device-to-host copy start
  d2h              that copy's duration
  copy_to_advance  copy end -> k_advance end on GPU0 (k_advance + graph end before the event can fire)
  event            k_advance end -> the 40 KB host-to-device copy starts on GPU1 (the cross-card event)
  h2d              that copy's duration
  copy_to_kernel   copy end -> GPU1's first kernel start
  total            GPU0 last kernel end -> GPU1 first kernel start
Also: wall time per step (consecutive k_embed starts on GPU0) and kernels per step (both cards).
"""
import json
import os
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAIE2 = os.path.normpath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(FAIE2, "flashnext", "prof_fusion", "final.sqlite")
OUT = os.path.join(FAIE2, "isnad", "evidence", "hop_profile.json")
HOP_BYTES = 40960


def main(src=SRC, out=OUT):
    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    kern = [(s, e, d, names[n]) for s, e, d, n in con.execute(
        "SELECT start, end, deviceId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    copies = con.execute("SELECT start, end, deviceId, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                         "WHERE bytes = ? ORDER BY start", (HOP_BYTES,)).fetchall()
    d2h = [(s, e) for s, e, d, k in copies if d == 0 and k == 2]
    h2d = [(s, e) for s, e, d, k in copies if d == 1 and k == 1]
    k0 = [(s, e, n) for s, e, d, n in kern if d == 0]
    k1 = [(s, e, n) for s, e, d, n in kern if d == 1]

    pieces = {k: [] for k in ("kernel_to_copy", "d2h", "copy_to_advance", "event", "h2d", "copy_to_kernel", "total")}
    for s, e in d2h:
        last0 = max((x for x in k0 if x[1] <= s and x[2] != "k_advance"), key=lambda x: x[1], default=None)
        adv = next((x for x in k0 if x[0] >= e and x[2] == "k_advance"), None)
        hd = next((x for x in h2d if x[0] >= e), None)
        if not (last0 and adv and hd):
            continue
        first1 = next((x for x in k1 if x[0] >= hd[1]), None)
        if not first1:
            continue
        total = first1[0] - last0[1]
        if total > 5_000_000:  # a load-time copy, not a decode step
            continue
        pieces["kernel_to_copy"].append(s - last0[1])
        pieces["d2h"].append(e - s)
        pieces["copy_to_advance"].append(adv[1] - e)
        pieces["event"].append(hd[0] - adv[1])
        pieces["h2d"].append(hd[1] - hd[0])
        pieces["copy_to_kernel"].append(first1[0] - hd[1])
        pieces["total"].append(total)

    res = {"source": os.path.relpath(src, FAIE2), "hop_events": len(pieces["total"])}
    # "steps": every hop after the first (the first follows graph warm-up); the report states 58 steps.
    # "all_events": every hop in the trace, kept so the effect of that choice is on the record.
    for label, sl in (("steps", slice(1, None)), ("all_events", slice(None))):
        us = {k: np.array(v[sl], dtype=np.float64) / 1000.0 for k, v in pieces.items()}
        res[label] = {"n": int(len(us["total"])),
                      "median_us": {k: round(float(np.median(v)), 2) for k, v in us.items()},
                      "p10_us": {k: round(float(np.percentile(v, 10)), 2) for k, v in us.items()},
                      "p90_us": {k: round(float(np.percentile(v, 90)), 2) for k, v in us.items()}}

    embeds = [s for s, e, n in k0 if n == "k_embed"]
    walls = np.diff(np.array(embeds, dtype=np.float64)) / 1e6
    res["wall_ms_per_step_median"] = round(float(np.median(walls)), 3)
    starts = [s for s, e, d, n in kern]
    counts = []
    for a, b in zip(embeds[:-1], embeds[1:]):
        counts.append(sum(1 for t in starts if a <= t < b))
    res["kernels_per_step_median"] = int(np.median(counts))
    res["kernels_per_step_min_max"] = [int(min(counts)), int(max(counts))]
    res["embed_steps"] = len(walls)
    res["note"] = ("wall time and kernels per step span consecutive k_embed launches on GPU0 (one decode token); "
                   "steps include the profiler's own overhead")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
