# 4. SPEC — architecture and measured spec sheet

**Private. Not for GitHub or any public host.** Every speed figure: two independent runs, both shown, measured
2026-10-28 on the shipping DLL. Raw JSON in `flashnext\hop_20261028\` (`decode_ship.json`, `spec_ship.json`,
`probe_ntall.json`).

## Hardware and model

| | |
|---|---|
| Machine | Ryzen 9 9950X (16 cores), 128 GB RAM, X870E board, Windows 11 Pro build 26300 |
| GPUs | 2× RTX 5090 32 GB, WDDM, driver 32.0.16.1088; GPU0 PCIe 5.0 x8 (monitor attached), GPU1 PCIe 4.0 x8 (headless); topology PXB, no peer access |
| Model | Qwen3.8-Flash-Next GSQ-RCO abliterated, IQ3_XXS: 180B parameters, ~6B active per token, 48 layers (36 Gated DeltaNet + 12 attention with sparse indexer), 512 experts top-10 + shared expert, 4-stream hyper-connections, vocabulary 248,320 |
| Weights | 47.3 GB in VRAM (GPU0 23.3 GB layers 0–25 + embedding; GPU1 24.7 GB layers 26–47 + head), 28.8 GB n-gram table pinned in RAM |
| Math | fp32 accumulation, fp32 KV cache; 13 storage formats decoded in-kernel |

## Architecture

```
client ──OpenAI API──▶ fn_server.py (127.0.0.1:8310) ──ctypes──▶ faie2fn.dll
                         │  prefix cache (state snapshots)          │
                         │  spec_fn.py (prompt-lookup speculation)  ├─ GPU0 graph: k_tok_in → embed → n-gram → layers 0–25 → k_hop_put ─┐
                         │  Studio (studio.html)                    │                                   pinned RAM, seq numbers       │
                                                                    └─ GPU1 graph: k_hop_get → layers 26–47 → head → argmax → k_finish ◀┘
                                                                         argmax ring in pinned RAM ──▶ next GPU0 forward (fn_decode)
```

- One CUDA graph per card per token count (1–8) plus a chained single-token graph for GPU0; 1,071 kernels per token;
  programmatic dependent launch on every compute kernel.
- No copy engines and no CUDA events between the cards in decode: kernels write and read pinned host memory with
  system-scope release/acquire on sequence numbers kept in device memory.
- GEMV: tiled weight layout repacked at load, one kernel instantiation per (format, chunk size, token count 1–8).
- Speculation: prompt lookup, verification of up to 8 tokens per forward, rollback by recurrent-state snapshot,
  guess count chosen from the measured costs below.

## Measured: decode

| Bench prompt, 159 tokens (`bench_decode_fn.py 160 2`) | Run 1 | Run 2 |
|---|---:|---:|
| tok/s, decode on the cards (`fn_decode`) | 183.6 | 184.9 |
| tok/s, host loop (one `fn_forward` per token) | 182.9 | 183.9 |
| ms per token p10 / p50 / p90, on the cards | 5.395 / 5.408 / 5.425 | 5.397 / 5.407 / 5.419 |
| GPU0 span (layers 0–25), median µs | 2,739.6 | 2,735.9 |
| GPU1 span (layers 26–47 + head), median µs | 2,670.2 | 2,671.1 |
| Both cross-GPU hand-offs, median µs | 2.78 | 2.75 |
| Tokens identical across modes and runs | yes | yes |

Baseline before this work (10-27 build, `bench_fn.py 160`): 172.8 / 173.1 tok/s.

## Measured: speculation by task (`bench_spec_fn.py 2 700`)

| Task | Plain tok/s | Speculative tok/s | Same tokens |
|---|---:|---:|---|
| Rename a function in a file, output the file | 181.4 / 181.8 | **386.4 / 390.3** | yes |
| Add docstrings, output the file | 181.7 / 181.7 | **323.4 / 324.8** | yes |
| Update every value in a JSON list | 181.7 / 181.7 | 242.7 / 243.2 | yes |
| Fresh code with explanation | 183.6 / 183.6 | 178.6 / 178.7 | yes |
| Prose, 250 words | 183.8 / 183.8 | 183.1 / 182.6 | yes |

Through the server and Studio (client-side, streamed): edit rename 382.9 / 380.6 speculative, 179.1 / 180.6 plain.

## Measured: costs (`probe_fn.py 2`)

| Forward of N tokens, ms | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Run 1 | 5.52 | 6.81 | 8.19 | 9.44 | 11.11 | 12.54 | 14.94 | 16.61 |
| Run 2 | 5.57 | 6.82 | 8.23 | 9.45 | 11.14 | 12.74 | 15.04 | 16.70 |

| | Run 1 | Run 2 |
|---|---:|---:|
| GPU0 → GPU1 → GPU0 signal round trip through pinned RAM | 4.18 µs | 2.54 µs |
| Recurrent-state snapshot save / load | 0.55 / 0.54 ms | 0.63 / 0.63 ms |
| Prefill, 1,024 tokens (`prefill_gate_fn.py`): 8-token forwards / pipelined | 506 tok/s / 948 tok/s (median of 5) | |

## Correctness gates (shipping DLL)

| Gate | Result |
|---|---|
| Oracle vs float64 transformers | PASS: 21/21 top-1, max log-prob diff 0.0000, residual error ≤ 1.02e-5 at every layer |
| Quant (13 formats vs gguf-py) | PASS: dequant error exactly 0, GEMV rel err ≤ 1.8e-7 |
| Bit-identical vs 10-27 build | tokens, argmax, 54 × 248,320 logits, 48 × 38 × 10,240 residual: identical |
| Batch invariance | 72 positions: blocks of 1–8 tokens vs one per forward, identical logits |
| PDL load audit | no new hazard kinds |

## API

OpenAI-compatible on `http://127.0.0.1:8310/v1` (see `README.md`), plus `"fn_decode": "spec" | "plain" | "host"`.
`timings` in every response: prompt and decode tok/s, cached prompt tokens, decode mode, and either the per-token
GPU0/GPU1/hand-off split or the speculation counts.

## Limits

One request decodes at a time (no continuous batching yet). Greedy decoding only on the fast paths; sampling copies
1 MB of logits per token to the host. Context 16,384 by default (configurable). Loopback only, no authentication.
