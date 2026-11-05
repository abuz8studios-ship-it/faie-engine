# FAIE-GLM concurrency design (2026-11-03, Ahmad: "concurrency, parallel, every manner, not just single")

## Where stage 1 stands (read from faie_glm2.cu)
- One token per forward. `gemv(..., 1, s)`: the FN GEMV core already takes up to `GW = MAXT = 8` tokens per launch.
- Everything else is single-token, single-state: `k_mhc`, `k_kda_conv/elem/step` (one `S`, one `hist` per layer),
  MLA (`cache` + one `d_pos`), `k_router`/`k_topk` (one `sel[8]`), `k_xgu`/`k_xdown` (grid `NEU`), CPU lane job
  (one token's misses), `k_moe_combine`, hand-off box (one residual), `k_argmax` (one id), `k_advance` (one pos).

## Why batching is the speed lever (measured basis, run 1 of 2026-11-03)
A decode step reads ~336 experts x 11.93 MB + ~5 GB dense = ~9 GB and spends ~77 ms of 103 in the CPU lane.
B tokens in one forward read each dense weight ONCE (GEMV -> skinny GEMM) and each routed expert once per distinct
expert across the batch, so bytes/token fall roughly as 1/B for dense and as (distinct experts)/(B*8) for MoE.
Aggregate tok/s rises with B; per-lane latency rises slowly. This is what every serving engine (SGLang, vLLM) does.

## One batched forward, two modes
`Batch { n; lane[n]; tok[n]; pos[n] }`, n <= 8 (GW), later 16 (two GW tiles).
- **Multi-lane decode**: n lanes, one token each, each lane its own state.
- **Batched prefill**: one lane, n consecutive prompt tokens (positions p..p+n-1), causal inside the chunk.
- Mixed (continuous batching): prefill chunks of new requests + decode tokens of running lanes in the same forward.

## Per-lane state (the memory cost)
- KDA layers: `S` = KH*KHD*KHD*4 = 4 MiB/layer/lane, `hist` tiny. -> `S[lane]`.
- MLA layers: latent cache KVL(512)*4 B*MAXCTX per layer per lane (~4 MiB at 2051). -> `cache[lane]`, `pos[lane]`.
- 16 lanes x 45 layers x ~4 MiB = ~2.9 GB spread on two cards: comes out of expert slots (~240 slots). Measured
  trade-off, to gate.

## Kernel work, in gate order (each step: chain gate exact at n=1, then n>1 lanes must equal their n=1 chains)
1. Batch plumbing: `tok[n]`, `pos[n]`, `lane[n]`; residual stream `st` as [n][HCD]; hand-off box [n]; argmax[n].
   All `gemv(...,1,...)` -> `gemv(...,n,...)`. Gate: n=1 identical.
2. Elementwise/norm kernels over n rows: k_mhc, k_mix, k_rmsn, k_swiglu, k_head_norm. Gate.
3. KDA: conv/elem per row; `k_kda_step` per (lane, head) for decode; sequential scan over the chunk for prefill. Gate.
4. MLA: per-lane cache + pos; scores/softmax/ctx batched over rows with per-row pos (causal in chunk). Gate.
5. MoE: router/top-k per row; build the distinct-expert list over the batch; `k_xgu/k_xdown` grid = distinct experts,
   each expert multiplies all its rows (skinny GEMM); CPU lane job takes rows x missed experts; combine per row. Gate.
6. Scheduler in `--serve`: request queue, lane alloc/free, chunked prefill (8 tokens/forward), continuous batching,
   per-lane streaming (`T <lane> <id>`), HTTP front concurrent. Gate: 16 concurrent requests each equal to its solo chain.
7. Measure: aggregate tok/s + per-lane p50/p95 latency at 1, 4, 8, 16 lanes (the order's hard gate).

## What is NOT claimed
No aggregate or per-lane number exists until step 7 runs. Graph capture must be re-done per n (or n padded to 8).
