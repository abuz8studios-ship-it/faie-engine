"""Benchmark prompts shared by bench_spec_fn.py and the server's live benchmark page (/bench): two code edits that
repeat a file, a JSON update, fresh code and prose. Written for these benchmarks."""

import json

MODULE = '''import csv
import math
from collections import defaultdict


def parse_record(line, sep=","):
    fields = [f.strip() for f in line.split(sep)]
    if len(fields) != 4:
        raise ValueError(f"expected 4 fields, got {len(fields)}: {line!r}")
    name, region, qty, price = fields
    return {"name": name, "region": region, "qty": int(qty), "price": float(price)}


def load_records(path):
    records = []
    with open(path, newline="") as fh:
        for i, line in enumerate(fh):
            if i == 0 or not line.strip():
                continue
            records.append(parse_record(line))
    return records


def total_value(records):
    return sum(r["qty"] * r["price"] for r in records)


def by_region(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["region"]].append(r)
    return dict(groups)


def region_report(records):
    lines = []
    for region, rows in sorted(by_region(records).items()):
        value = total_value(rows)
        lines.append(f"{region:<12} {len(rows):>4} items  {value:>12,.2f}")
    return "\\n".join(lines)


def price_stats(records):
    prices = [r["price"] for r in records]
    if not prices:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "stdev": 0.0}
    mean = sum(prices) / len(prices)
    var = sum((p - mean) ** 2 for p in prices) / len(prices)
    return {"min": min(prices), "max": max(prices), "mean": mean, "stdev": math.sqrt(var)}


def write_summary(records, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "items", "value"])
        for region, rows in sorted(by_region(records).items()):
            w.writerow([region, len(rows), round(total_value(rows), 2)])


if __name__ == "__main__":
    import sys
    recs = load_records(sys.argv[1])
    print(region_report(recs))
    print(price_stats(recs))
    write_summary(recs, sys.argv[2])
'''

ITEMS = json.dumps([{"sku": f"A-{100 + i}", "name": n, "price": p, "stock": s} for i, (n, p, s) in enumerate([
    ("desk lamp", 24.5, 40), ("office chair", 189.0, 12), ("monitor arm", 59.99, 25), ("usb hub", 18.75, 80),
    ("webcam", 64.0, 33), ("keyboard", 79.5, 51), ("mouse pad", 9.99, 140), ("headset", 112.0, 19),
    ("cable kit", 14.25, 95), ("standing mat", 45.0, 22), ("laptop stand", 38.4, 47), ("whiteboard", 72.0, 9)])], indent=2)

CATEGORIES = {
    "edit_rename": "Rename the function `parse_record` to `parse_entry` everywhere in this file (its definition and every "
                   "call). Output the complete updated file in one Python code block and nothing else.\n\n```python\n"
                   + MODULE + "```",
    "edit_docstrings": "Add a short one-line docstring to every function in this file. Change nothing else. Output the "
                       "complete updated file in one Python code block and nothing else.\n\n```python\n" + MODULE + "```",
    "json_update": "Here is a JSON list of products. Return the same list with the stock of every product reduced by 5. "
                   "Keep every other field and the formatting exactly as they are. Output only the JSON.\n\n" + ITEMS,
    "fresh_code": "Write a Python function that checks whether a string is a palindrome, with a short explanation.",
    "prose": "Explain in about 250 words how a CPU cache hierarchy works and why it matters for performance.",
}
