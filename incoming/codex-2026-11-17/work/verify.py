import hashlib
import json
import re
from pathlib import Path

root = Path("outputs")
fixture = (root / "frozen-cases.json").read_bytes()
cases = {c["seed"]: c for c in json.loads(fixture)}
for line in (root / "measurements.jsonl").read_text().splitlines():
    row = json.loads(line)
    case = cases[row["seed"]]
    assert row["fixture_sha256"] == hashlib.sha256(fixture).hexdigest()
    pairs = re.findall(r"^(R\d{8}) = (\d{8})$", case["prompt"], flags=re.M)
    lookup = dict(pairs)
    assert len(lookup) == len(pairs)
    query = case["prompt"].split("Look up these IDs in order: ")[1].split(".")[0]
    expected = [lookup.get(k, "ABSENT") for k in query.split(", ")]
    assert expected == case["expected"] and expected.count("ABSENT") == 1
    assert row["response_model"] == "deepseek-v4.1-flash"
    try:
        answer = json.loads(row["answer"])
    except (TypeError, ValueError):
        answer = None
    assert row["passed"] == (answer == expected and row["finish_reason"] == "stop")
    samples = [s for s in row["samples"] if "gpu_used_mib" in s]
    print(row["seed"],row["passed"],row["usage"],round(row["elapsed_s"],2),
          "RAM free GiB min/max",*[round(f(s["available_ram_gib"] for s in samples),2) for f in (min,max)],
          "GPU MiB min/max",[(min(col),max(col)) for col in zip(*(s["gpu_used_mib"] for s in samples))])
