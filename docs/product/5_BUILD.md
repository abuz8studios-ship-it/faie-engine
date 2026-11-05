# 5. BUILD — build, gate, benchmark, reproduce

**Private. Not for GitHub or any public host.**

## Requirements

- Windows 11, NVIDIA driver with CUDA 13.1 support, two RTX 5090 (one works in one-card mode, slower).
- CUDA Toolkit 13.1, Visual Studio 2022 Build Tools (Desktop C++), Python 3.11 with numpy and tokenizers.
- ~128 GB RAM (47 GB weights staged at load, 28.8 GB n-gram table pinned).
- Model: `E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated\IQ3_XXS\` (two GGUF shards).

## Build

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\ABU\FAIE2\engine\build_fn.ps1
```

About 35 s. It builds `faie2fn_new.dll` and swaps it in only on success. The DLL holds 1,232 GEMV kernels
(13 formats × chunk sizes × token counts 1–8).

## Gate (every change; the server must be stopped, it holds both GPUs)

```bash
bash /e/ABU/FAIE2/flashnext/gates_20261028/run_final.sh
```

| Gate | Script | Passes when |
|---|---|---|
| PDL audit | `pdl_audit_fn.py` | no kernel loads data its predecessor writes before `griddepcontrol.wait` |
| Quant | `test_fn_quants.py` | 13 formats dequantize with exactly 0 error vs gguf-py; GEMV rel err ~1e-7 |
| Bit-identical | `bitcmp_fn.py record` + `compare` | logits (54 × 248,320) and residual stream (48 × 38 × 10,240) equal the reference build bit for bit |
| Batch invariance | `bitcmp_nt_fn.py` | logits are the same whether a position ran in a 1-, 2-, …, 8-token forward |
| Oracle | `gate_fn_ref.py` | 21/21 top-1 vs float64 transformers; per-layer residual error ≤ 1e-5 |
| Prefill | `prefill_gate_fn.py 1024 5` | pipelined prefill faster than 8-token forwards |

The quant gate imports transformers, which pulls `accelerate` → `boto3`. Since 2026-10-27 23:32 `boto3` and
`botocore` in the user site-packages have mismatched versions, so the gate runs with a stub `boto3` placed in the
process (see `run_final.sh`); nothing it compares comes from transformers.

## Benchmark (two runs each, always)

| What | Command | Output |
|---|---|---|
| Plain decode, host loop vs on-device loop, per-token split | `python bench_decode_fn.py 160 2 out.json` | tok/s, p10/p50/p90 ms, GPU0/GPU1/hand-off µs |
| Plain vs speculative by task | `python bench_spec_fn.py 2 700 out.json` | tok/s per category, guesses kept, identical-text check |
| Costs | `python probe_fn.py 2 out.json` | forward ms for 1–8 tokens, snapshot ms, GPU0↔GPU1 round trip |
| Live, through the server | Studio → Bench → Full suite | client and engine tok/s, output hashes |

## How the per-token split is measured

Four kernels stamp each forward with `%globaltimer`: GPU0 has its token, GPU0's residual stream is in pinned memory,
GPU1 has it, the argmax is in pinned memory. GPU0's and GPU1's spans each use one card's clock. The two hand-offs
together are the token period minus both spans, so the offset between the two cards' clocks (which drifts by
microseconds per second) never enters. `fn_clock_offsets` estimates that offset for splitting the two directions;
treat that split as ±1 µs.
