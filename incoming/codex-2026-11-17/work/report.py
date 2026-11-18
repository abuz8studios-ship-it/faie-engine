import json
from pathlib import Path

out = Path("outputs")
runs = [json.loads(line) for line in (out/"measurements.jsonl").read_text().splitlines()]
cases = json.loads((out/"frozen-cases.json").read_bytes())
assert [r["seed"] for r in runs] == [c["seed"] for c in cases[:len(runs)]]
lines = [
    "# DeepSeek selected-model retention gate",
    "",
    f"{sum(row['passed'] for row in runs)} of {len(runs)} completed requests passed. Four cases were frozen before the first request.",
    "",
    "| Seed | Input tokens | Cached tokens | Output tokens | Wall seconds | Exact fields | Available RAM range (GiB) | GPU 0 / 1 peak (MiB) |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in runs:
    u = r["usage"]
    samples = [s for s in r["samples"] if "gpu_used_mib" in s]
    ram = [s["available_ram_gib"] for s in samples]
    gpu = list(map(max,zip(*(s["gpu_used_mib"] for s in samples))))
    lines.append(f"| {r['seed']} | {u['prompt_tokens']:,} | {u['prompt_tokens_details']['cached_tokens']:,} | "
                 f"{u['completion_tokens']} | {r['elapsed_s']:.2f} | {sum(r['checks'])}/4 | "
                 f"{min(ram):.2f}–{max(ram):.2f} | {gpu[0]:,} / {gpu[1]:,} |")
lines += [
    "", "## Method", "",
    "Each synthetic registry used a distinct seed. Three requested codes occurred near 3%, 50% and 97% of the rows. A fourth ID was absent. The query shuffled their order. The grader required a JSON array of four exact strings in order, with leading zeros preserved, and a normal stop. An independent verifier rebuilds the answer key from the prompt rows and checks the recorded grades and response model.",
    "",
    "The client sent non-streaming requests through the local front on port 8310 to the resident DeepSeek model. Temperature was zero, thinking was disabled and the output limit was 96 tokens. Wall time spans the HTTP request and response. The input column uses server usage. The fixture’s approximate sizing used the pack vocabulary and merges.",
    "",
    "The runner sampled machine-wide available RAM and GPU memory at request boundaries and approximately every two seconds. Peaks between samples can be missed. These measurements include other processes. This gate tests short structured retrieval in English. Full-window recall, long generated output, sustained memory behavior and cancellation require separate tests.",
    "",
    "## Client configuration", "",
    "The Hermes configuration at E:/ABU/HERMES/home/config.yaml points to port 8310, selects deepseek-v4.1-flash and sets DeepSeek context_length to 65,536. Its model section sets max_tokens to 48,000. The OpenClaw OPC-1 configuration also points to port 8310 and selects the same model, with contextWindow 65,536 and maxTokens 8,192. This check inspected configuration on disk. Live client tool workflows and effective output capacity were outside this run.",
]
(out/"RETENTION_GATE.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
