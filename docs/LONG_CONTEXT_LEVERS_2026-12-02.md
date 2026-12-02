# FAIE long-context levers — 2026-12-02

Bismillah. Read-only study of every donor engine in `reference/donors` (vLLM, SGLang, FlashInfer, LMCache,
TensorRT-LLM, Dynamo, llama.cpp + dflash2 fork, exllamav3, Modular MAX, ktransformers, ThunderKittens, mlx-lm,
ollama, FreeToken, project-maya, Strata, PolyStrata, MegaCapybara). Nothing of theirs was run. Rival numbers below are
**published**, quoted from their own files.

## 1. What is true about context and speed

- Qwen3.8-27B is hybrid: 48 Gated DeltaNet layers (fixed-size state, no KV) + 16 full-attention layers
  (4 KV heads × 256). KV = **64 KiB/token fp16**, 34 KiB q8_0, ~24 KiB 6-bit, ~17 KiB q4.
- **A large max context costs nothing** if KV memory is mapped as it is used. Ahmad is right on this: a 400-token
  prompt under a 262K or 1M ceiling should run at full speed.
- **Context actually filled does cost speed**: dense attention reads every stored token each step. One verify
  forward reads ~19.5 GiB of Q6_K weights plus the KV. At 262K filled: fp16 +16 GiB, q8 +8.5 GiB, 6-bit +6.4 GiB.
  That is bandwidth physics, not a training limit. Only sparse attention escapes it, and Qwen3.8 was not trained
  with an indexer, so sparse attention here would change answers.
- No donor file shows any model at 660 tok/s with 1M tokens *filled*. "1M" in the published tables means the ceiling.

## 2. Why FAIE Qwen is at 288–291 tok/s today (measured twice 2026-12-02)

`engine/faie2_hostkv_experiment.cu` `kvalloc()` puts the **whole** K/V cache (and the drafter KV) in
`cudaHostAllocMapped` host RAM whenever `FAIE2_HOST_KV=1`, for every request, so every attention read crosses PCIe.
No donor does this. The stable VRAM DLL with an 81,920 cap measured 386–390 on code edits (LOG 2026-10-28).

## 3. The bar (published, same model, same card)

| Source | Setup | Single-stream |
|---|---|---|
| MegaCapybara README:202-206 | Qwen3.8-27B, 1× RTX 5090, DFlash2 + draft forest, FP8 activations, coding ≤2,000 tok | Tiny 537 · Small 499 · Medium 436 · Large 372 (18.66 GiB) · XXL 307 (23.58 GiB) |
| MegaCapybara USAGE.md:31-36 | `large_c1`: 262,144 native, **all in VRAM**, 6/6-bit KV | — |
| SGLang cookbook Qwen3.8-27B.mdx:315 | 1× RTX 5090, DFlash2, ISL 8192 / OSL 1024 | 4.92 ms TPOT ≈ 203 tok/s |
| FAIE (ours, measured) | Q6_K 20.89 GB, stable DLL, 81,920 cap | 386–390 code edits (2026-10-28) |
| FAIE (ours, measured) | Q6_K, host-KV DLL, 262,144 | 288.5 / 291.0 code, 149.4 / 149.3 thinking prose |

FAIE's weights (19.45 GiB) sit between their Large and XXL. Target: **262K resident in VRAM at ≥ 390 tok/s on code**,
then go past Large's 372 with the speed levers below.

## 4. Levers, in port order

| # | Lever | Where it lives | Helps | FAIE status |
|---|---|---|---|---|
| 1 | **KV grown on demand at fixed addresses** (CUDA VMM: reserve virtual range for max ctx, `cuMemCreate`/`cuMemMap` 4,096-row chunks as tokens arrive; graphs stay valid) | PolyStrata `src/poly/engine.cpp` `Engine::kv_alloc` ~761, `Engine::cover` ~883, `trim_card_kv`; SGLang `mem_cache/kv_vmm_backing.py` `KvVmmArena` | short prompts under huge ceiling: full speed | **missing in Qwen DLL** |
| 2 | **Quantized KV read inside the attention kernel** (q8 / 6-bit / k8v4) **with Hadamard rotation** | FAIE core `engine/core/src/kernels/cuda/kv_q8.cu`, `kv_stream.cu`, `qsa_decode_attn.cu` (HD=256 already); llama.cpp `llama-kv-cache.cpp:300-345` rotation; exllamav3 `q_cache_kernels.cuh` | 262K fits in VRAM; fewer bytes per step | **ours, built for GLM/DS, not wired to Qwen** |
| 3 | **Multi-query (1–8 token) split-KV verify kernel that dequantizes in-kernel**, each KV byte read once per verify block (8 tok × 6 q-heads = 48 rows per KV head as one MMA tile) | FlashInfer XQA `csrc/xqa/mha.cu` (SM120, d256, fp8 KV, in-kernel split-K reduce); trap: llama.cpp MMA path converts whole KV to f16 first (`fattn-common.cuh:1037`) | filled-context decode | FAIE has split-KV fp16 `k_attn`; needs quantized variant |
| 4 | **Host RAM only past the VRAM budget**, attended as a separate split-KV partition merged by log-sum-exp | policy from project-maya `kv_plan()` `src/core/layer.cpp:491` | 1M ceiling; slows only when filled beyond VRAM | missing |
| 5 | **Drafter KV ring** (DFlash2 attends its last window only; lossless since target verifies) | dflash2 fork `src/models/dflash.cpp:38-88`; maya `kv_stream.hpp:19` | keeps drafter flat at long ctx | missing |
| 6 | **GDN state + KV prefix cache at turn boundaries** | vLLM `MambaManager` align mode; SGLang `UnifiedRadixCache`; Strata `docs/MESSAGE_BOUNDARY_CACHE.md` | multi-turn agents: only new tokens prefilled | FAIE has snapshots (`faie2_snapshot_*`), single slot |
| 7 | **ReplaySSM verify fold** (keep raw GDN inputs per draft token, fold accepted prefix) | FlashInfer `gdn_kernels/gdn_replayssm_spec_fold.py` | verify cost | FAIE has `k_gdn_commit` history — compare |
| 8 | **FP8 activations + draft forest** | MegaCapybara 1.35 notes | raw speed (their 537) | missing — later |
| 9 | Chunked prefill 1024–2048 | SGLang cookbook :301-346 | TTFT, activation memory | FAIE MAXP=64 rows/forward |

Not taken (change answers): sliding window, attention sinks, context shift, Quest/RocketKV, ktransformers sparse
CPU attention, Strata KVA (measured slower decode).

## 5. VRAM budget for lever 1+2 on GPU0 (32 GB)

Measured 2026-12-02: GPU0 holds 24.06 GB with KV on host (weights, drafter, mmproj, scratch). Free ≈ 8.5 GB.
262,144 × q8_0 KV = 8.5 GiB (too tight with drafter KV) → **6-bit K / 6-bit V or k8v4 ≈ 5.5–6.5 GiB fits**;
1M needs lever 4 or GPU1 (now empty: 32 GB) holding half the attention layers' KV.
