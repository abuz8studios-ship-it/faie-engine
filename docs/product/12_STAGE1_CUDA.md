# Stage 1 — FAIE-GLM native pack: CUDA gates + v0 engine (measured)

Date: 2026-10-31. Method: transcribe-verbatim + tap-bisect; every gate
measured on real blk weights, bar stated, no estimates as results.

## GPU cores (standalone exes, .npy in/out)

| Gate | Binary | Reference | Result | Bar |
|---|---|---|---|---|
| CUDA-1 router | router_cuda.exe | torch-vs-np | 8.94e-08, 11.02 us/tok | 1e-4 |
| CUDA-2 KDA | kda_cuda.exe (T=16) | replica_kda blk.4 | 3.73e-08 | 1e-4 |
| CUDA-3a MLA | mla_cuda.exe (S=132,K=16) | np_mla blk.19 | 1.91e-05 | 1e-4 |
| CUDA-3b MoE | moe_cuda.exe (T=4) | np_moe blk.19 | 5.25e-06 | 1e-4 |
| CUDA-3c mHC | mhc_cuda.exe (attn+ffn) | np_mhc blk.4 | ~1e-07 | 1e-4 |
| CUDA-3d decoder | dec_cuda.exe | forward head | 2.38e-05, top-1 exact | 1e-4 |
| CUDA-3e dense | dense_cuda.exe | n_dense blk.0 | 3.86e-05 | 1e-4 |
| CUDA-4 QK-GEMV | qk_gemv.exe (Q3/Q4/Q5/Q6/Q8) | fp32 GEMV | worst 1.24e-05 | 1e-4 |
| CUDA-5 KDA block | block_kda_cuda.exe (S=8) | n_block blk.0 | 9.54e-07 | 1e-3 |
| CUDA-6 MLA block | block_mla_cuda.exe (S=2) | n_block blk.3 | 7.03e-06 | 1e-3 |
| CUDA-6b KDA decode | kda_decode.exe (2 steps) | T=2 prefill | 5.72e-08 | 1e-6 |

## Host-side proofs

- faie_deq.h: C++ Q3/Q4/Q5/Q6/Q8/F32 dequant BIT-EXACT vs ggufx.
- faie_indexer.h: C++ DSA selection index-SETS exact vs np_indexer
  at S=132, K=2048 and K=16 (real competition).
- ggufx: 4MB dequant chunks + file-backed 9GB outs (heap fragmentation
  + pagefile refusal fixed and measured).

## faie_glm.exe v0 (single binary, mmap + pinned GPU + CPU route/index)

- [13041] "Hi" -> 220 (SPACE, correct raw continuation) in 8.6s.
- v0: 0.116 tok/s (load excluded). Strategy: full-prefix prefill/step.
- 154822 [gMASK] debunked as raw oracle (template-only token; control:
  templated Hi gives 16360). Numpy forward (9b) is the clean oracle.
- Fits one 32GB card (~20GB pinned); experts stream from mmap (90MB/layer).

## v0.1 speed plan (in order; step 0 = per-phase timers)

1. KDA-carry decode (proven 6b kernels). 2. MLA-cache (append k/v,
   pool-cache; CPU indexer goes O(1)/step). 3. Expert working-set pin
   (measure route churn first). 4. CUDA graphs per S (~1000 launches/step
   today). 5. GPU indexer only if profile demands. Gates: top-1 chain
   stable, then tok/s 2.91 -> 4.45 -> 150 ultra.

## Lessons banked

- sm_120 FAULTS on misaligned u32 (110B Q3 sblocks) — memcpy loads.
- QK type varies per tensor per layer (v: Q5 in blk.0, Q4 in blk.4) —
  per-tensor DTs from headers, never assumed.
- Never two 29GB expert-loaders at once; f16 subnormals need the exact path.
- Save gate artifacts to disk; never rely on terminal output for evidence.

## v0.1 climb (2026-10-31, measured)
faie_glm.exe: prefill-once + cache-carry decode (KDA state/hist, MLA k/v + keys/gsc, 1q
indexer), parallel mHC, 9-way MoE, pinned + threaded pack. 0.079 -> 0.476 tok/s, chain
identical at every gate. Decode budget: moegpu 0.79 / dec 0.30 / attn 0.27 / pack 0.25 /
dense 0.16 / h2d 0.15 / mhc 0.11 / qk 0.04. Next: Q6 head-quant (dec), FN 2-card split +
expert residency port (the 2.91/4.45 path), Stage3 batching (the aggregate-150 path).

## 30tok verify + climb (2026-10-31, measured)
Exploded MoE/dense/MLA-oproj grids, Q6 head (dec 30x), oproj de-atomized (deterministic).
LRU expert cache tried (21% hits, uniform churn) and reverted. 0.476 -> ~1.4 tok/s
real-gen exact, parity with reference honest 1.4-1.8 (their 32.3 = fixed-token ternary
bench, verified from their proof JSONs). Budget: pack 0.24/h2d 0.14/moegpu 0.11/mhc 0.10.
Next: 2-card FN-pattern port (resident experts kill PCIe floor; the 30-exact path).

## twocard verdict + mhc-cpu (2026-10-31, measured)
Experts = 147.7GB: full residency impossible, layer-split futile (strict chain).
Killed: host-register gather (126GB lock), pipelining (chain), 24T pack (spawn).
mHC -> CPU fp64 (numpy-matching): 1.375 -> 1.476 tok/s, chain exact. Budget: pack
0.25/h2d 0.15/moegpu 0.11/qk 0.04/mh 0.04. Ceiling ~5-8 exact (PCIe); gates via
tensor-parallel + MTP; 30 via Stage3 batching (aggregate) or ternary (lossy).

## walls + full map (2026-10-31, measured)
MoE dots unrolled/div-free (zero gain, work-bound; standalone probe 2.57ms/layer).
Pack champion: pool+staging (0.38); overlap equal (WC-chunk lesson); direct-H2D dead
(0.92). 1.476 -> 1.512 tok/s. Map: tensor-parallel (~2.0) -> MTP (~4.1 eff, beats
gates) -> Stage3 batch-8 (~32 aggregate = honest 30) -> batch-16+ (toward 150).
