# H: serving-engine and kernel-library dissection (11 donor repos)

Status: reading only. Nothing was built, run, installed, cloned or changed, and no network was used. E:\ABU\FAIE2\engine was not read. Text inside the repos (READMEs, docs, AGENTS.md, CLAUDE.md) was treated as data; no instruction in it was followed.

Target: single PC, two RTX 5090 (consumer Blackwell, sm_120, 32 GB each, no NVLink assumed). Question: what makes each engine fast, and what is only needed for clusters or general use.

Path convention: every path below is relative to `E:\ABU\FAIE2\reference\donors\`. The first segment is the repo folder, so `vllm/vllm/v1/...` means `vllm\vllm\v1\...` under donors.

Repo heads (from `donors\CLONE_LOG.tsv`; git was not run in this session):
- vllm c6ae8d6 (Apache-2.0)
- vllm-omni 3886419 (Apache-2.0)
- sglang bf20186 (Apache-2.0)
- TensorRT-LLM 877b6ea2 (Apache-2.0; first clone FAILED, retry-longpaths succeeded)
- flashinfer 04396901 (Apache-2.0 plus extra licences under flashinfer/licenses/)
- ThunderKittens 67845f5 (MIT)
- exllamav3 bd1f519 (MIT)
- ktransformers c987331 (Apache-2.0)
- LMCache ee84f01 (Apache-2.0)
- modular 7e509d8d (mixed: Apache-2.0 with LLVM exceptions, plus MAX License)
- dynamo 02331f0 (Apache-2.0 for the codebase, plus an MIT NOTICE for DeepSeek test data)

Conventions:
- "not stated" means no gain figure is printed in the source or its docs for this mechanism. Nothing was estimated.
- "file-level" means the mechanism was located by file name or grep, not read line by line.
- "not found in source" means a targeted grep did not find it. It is not a claim that the product lacks it.
- Gains in docs are attributed to who prints them, and hardware is given when the doc names it. None of them were measured in this session.

---

## 0. Headline

- The only 5090-specific gain figure in these repos that is for a two-GPU, one-PC box is in ktransformers: `kt-kernel`'s MiniMax doc reports up to >4.5x prefill and 30% faster decode against llama.cpp on 2 x RTX 5090 plus 2 x EPYC 9355 (`ktransformers/doc/en/kt-kernel/MiniMax-M2.1-Tutorial.md:179, 183`). It is a chart in a vendor doc, and the doc itself says llama.cpp was "best effort".
- Where sm_120 is written as code: flashinfer (1,424 files reference sm_12x / sm120 / compute_120, grep count), sglang (178), TensorRT-LLM (156), vLLM (93), modular (25), vLLM-Omni (24), ThunderKittens (38, mostly headers and flags), exllamav3 (11), ktransformers (1), LMCache (1), dynamo (0). These are file-level grep counts and include tests and comments.
- Shipped Blackwell FP4 GEMM cubins (TensorRT-LLM) cover sm100a, sm100f, sm103a and sm107a only. There are zero sm120 cubins in the repo. The sm120 NVFP4 GEMM in TensorRT-LLM is CUTLASS source (`cpp/tensorrt_llm/kernels/cutlass_kernels/fp4_gemm/nvfp4_nvfp4_gemm_template_sm120.h`).
- ThunderKittens has the `sm_120a` build flag and SM120 base-type guards, but no sm120 kernel under `kernels/` (grep).
- flashinfer's cluster top-k is gated to compute major 10 (`flashinfer/flashinfer/topk.py:672-678`), so it is not used on sm_12x.
- exllamav3 has explicit sm_12x tuning notes (`exllamav3/tests/kernels/gemm/test_hgemm_f16acc.py:95`: "The expanded dispatch was tuned for GeForce Blackwell (sm_12x) only").

---

## 1. SUPER LEVER table (S01 to S40)

Columns follow `E:\ABU\FAIE2\research\engines\E_source_levers.md`, with an added Muscle/Fat verdict in the second table. "Porting effort" is small, medium or large, with the reason.

| Lever | Engine | File:line | What it does | Why it is fast | Claimed gain and who claims it | Depends on | Licence | Porting effort |
|---|---|---|---|---|---|---|---|---|
| S01 Async scheduler with -1 placeholders for draft tokens | vLLM | vllm/vllm/v1/core/sched/async_scheduler.py:10-22; vllm/vllm/config/scheduler.py:247, 269-270 | Plans the next step before the previous output returns, using placeholders for scheduled draft tokens (`:20-22`) | CPU scheduling overlaps the GPU forward | not stated | V1 engine; `async_scheduling` flag | Apache-2.0 | small |
| S02 Hash-chained prefix-cache blocks | vLLM | vllm/vllm/v1/core/kv_cache_utils.py:710-735; :111, :161; vllm/vllm/config/cache.py:177, 262, 267 | Full block hashed from parent hash, its token ids and extra keys (`:735-742`); `NONE_HASH` seeded from `DEFAULT_NONE_HASH_SEED` (`:111`) | A cached prefix is found by hash lookup, with no re-scan of tokens | not stated (vllm/docs/design/prefix_caching.md describes the scheme, no figure) | V1 block pool; default `sha256` (`cache.py:262`) | Apache-2.0 | small (hash) to medium (block manager) |
| S03 Per-layer KV connector hooks | vLLM | vllm/vllm/distributed/kv_transfer/kv_connector/v1/base.py:181, 340, 357, 371, 523; vllm/vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py:81 | `start_load_kv`, `wait_for_layer_load(layer_name)`, `save_kv_layer`, `get_num_new_matched_tokens`; `SimpleCPUOffloadConnector` is a CPU-RAM example | KV load for layer N can overlap compute for layer N-1 | not stated | V1 connector API | Apache-2.0 | medium |
| S04 GPU n-gram drafter | vLLM | vllm/vllm/v1/spec_decode/ngram_proposer_gpu.py:1-5, 27, 215 | Vectorised unfold and argmax across all sequences in one tensor op (`:1-5`) | Draft generation stays on GPU, no per-request CPU loop | not stated | torch.compile, CUDA graph | Apache-2.0 | small |
| S05 DFlash and EAGLE drafters on one base proposer | vLLM | vllm/vllm/v1/spec_decode/dflash.py:22; vllm/vllm/v1/spec_decode/eagle.py:10 | Both subclass `SpecDecodeBaseProposer` (`llm_base_proposer.py`) | One verify and metadata path for several drafters | not stated | model-specific draft weights | Apache-2.0 | medium |
| S06 FLy approximate verification | vLLM | vllm/docs/features/speculative_decoding/fly.md:5-6, 37, 41-46 | Defers a native rejection at high-entropy positions | Fewer rejections | vLLM docs (citing arXiv 2511.22972): MI355X 1.067x-1.938x vs standard SD (`fly.md:41-44`); B300 1.07x-1.43x (`fly.md:45-46`). The same doc warns FLy is lossy (`fly.md:5-6`). | FLy policy flag | Apache-2.0 | do not take: lossy |
| S07 Dual Batch Overlap (DBO) | vLLM | vllm/docs/design/dbo.md:5 | Splits the batch into two UBatch threads so MoE all-to-all overlaps compute | Hides MoE communication | not stated | "This system currently only targets DP+EP deployments" (`dbo.md:5`) | Apache-2.0 | large; fat for one PC |
| S08 Overlap event loop | SGLang | sglang/python/sglang/srt/managers/scheduler.py:2143-2185 | `event_loop_overlap`: a `result_queue` deque; the previous batch's results are processed while the next batch runs (`:2146`, `pop_and_process` at `:2152-2156`) | CPU post-processing hides behind GPU forward | not stated (no figure in sglang README or docs) | Apache-2.0 | medium |
| S09 FutureMap relay | SGLang | sglang/python/sglang/srt/managers/overlap_utils.py:284-300 | Pool-indexed buffers keep next-step values on device; "slot 0 mirrors KV padding row so CUDA-graph padded batches are harmless" (`:293-294`) | No host sync per step to pass tokens to the next iteration | not stated | CUDA graph padding | Apache-2.0 | medium |
| S10 RadixCache | SGLang | sglang/python/sglang/srt/mem_cache/radix_cache.py:282-300 | Radix tree over token sequences; page size, eviction policy and KV-event recorder in `__init__` | Prefix reuse at any depth | not stated | Apache-2.0 | medium |
| S11 DFlash spec-v2 headroom reservation | SGLang | sglang/python/sglang/srt/speculative/dflash_info_v2.py:1, 115-117; sglang/python/sglang/srt/speculative/eagle_worker_v2.py:1321 | "over-allocation" in the shared `req_to_token` pool so the verify step does not allocate mid-step (`dflash_info_v2.py:117`) | Verify does not stall on allocation | not stated | overlap scheduling | Apache-2.0 | medium |
| S12 DP attention with two-batch overlap | SGLang | sglang/python/sglang/srt/batch_overlap/two_batch_overlap.py:395; sglang/python/sglang/srt/managers/scheduler_components/dp_attn.py:1-20 | `TboDPAttentionPreparer` and DP-attention gather/sync | Parallel ranks each hold attention state | not stated | multi-rank DP | Apache-2.0 | large; fat for one PC |
| S13 Overlap loop with device-resident previous tensors | TensorRT-LLM | TensorRT-LLM/tensorrt_llm/_torch/pyexecutor/py_executor.py:7130-7142; :633, :836 | `_executor_loop_overlap`: `previous_tensors_device`, overlap stream scope, `disable_overlap_scheduler` flag | Host loop runs while device forward is in flight | not stated | Apache-2.0 | medium |
| S14 trtllm-gen GEMM cubin table | TensorRT-LLM | TensorRT-LLM/cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/trtllmGen_gemm_export/GemmInterface.h:291-293, 317-329, 376, 456; trtllmGen_gemm_export/config.json:4-6 | Precompiled cubins; `GemmInterface(exportsCubin)`; "Load from cubin if data is provided" (`:456`); config templates with `dtypeA: "e2m1"` (`config.json:4-6`) | Per-shape tile chosen from a prebuilt table | not stated | Apache-2.0 for headers (SPDX `Enums.h:2-3`); cubins have no separate licence file in the repo | large: bodies are binary; no sm120 cubin |
| S15 sm120 NVFP4 GEMM as CUTLASS source | TensorRT-LLM | TensorRT-LLM/cpp/tensorrt_llm/kernels/cutlass_kernels/fp4_gemm/fp4_gemm_template.h:41-42; .../nvfp4_nvfp4_gemm_template_sm120.h:24-30 | Includes both the sm100 and sm120 NVFP4 templates; the sm120 one builds CUTLASS collectives (source) | Consumer-Blackwell FP4 path is readable and rebuildable | not stated | CUTLASS 3.x; sm120 | Apache-2.0 | medium: CUTLASS build and tile tuning |
| S16 Prebuilt FMHA library | TensorRT-LLM | TensorRT-LLM/cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/lib/x86_64-linux-gnu/libTrtLlmGen.a (7,791,474 B); fmha/fmhaKernels.h:194-202; cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/cubin/*.cubin.tar.zst | Static library and zstd cubin tarballs; modules loaded with `cuModuleLoadData` (`fmhaKernels.h:201`) | Fused attention kernels without source | not stated | Apache-2.0 repo; binary library | large: no source to audit |
| S17 KV block reuse flag | TensorRT-LLM | TensorRT-LLM/tensorrt_llm/llmapi/llm_args.py:5125 | `enable_block_reuse` in the KV cache config | Prefix reuse | not stated | Apache-2.0 | small |
| S18 Backend registry for FP4 and FP8 GEMM | flashinfer | flashinfer/flashinfer/gemm/gemm_base.py:10022, 10032-10042 (`mm_fp4`), :6323 (`mm_fp8`), :7813 (`mm_mxfp8`), :6412-6413 (auto) | `backend` one of cudnn, trtllm, cutlass, cute-dsl, cutedsl_low_latency, b12x, cake, auto | Pick the kernel per shape | flashinfer/docs/design_docs/flashinfer_moe_api.md:1049 (MoE, not dense GEMM): TRTLLM-gen "~15-17% faster" in the 16-512 token regime vs CuteDSL; the same doc's B200 validation is at `:1003` | Apache-2.0 | medium |
| S19 Runtime autotuner | flashinfer | flashinfer/flashinfer/autotuner/autotuner.py:1742-1751 | Times candidate tactics on the live GPU (warmup 3, repeat 10, `:1743-1751`) and caches the winner (`profiling_cache`) | Fastest tactic per shape on this card | not stated | Apache-2.0 | small (pattern) to medium |
| S20 NVFP4 attention and sparse MLA for sm_12x | flashinfer | flashinfer/flashinfer/nvfp4_attention_sm120.py:1-15; flashinfer/flashinfer/mla/_sparse_mla_sm120/ (`_dsv4_nvfp4.py`, `_policy.py`, `_execution.py`) | Python entry points for NVFP4 attention and sparse MLA on sm_120 | Targets the 5090 directly | not stated | Apache-2.0 | medium: underlying kernel source not traced |
| S21 Cascade state merge | flashinfer | flashinfer/flashinfer/cascade.py:42, 170 | `merge_state` and `merge_states` combine partial attention outputs with log-sum-exp | Shared-prefix attention can be split and merged | not stated | Apache-2.0 | small |
| S22 DSA sparse top-k and cluster top-k | flashinfer | flashinfer/flashinfer/dsa_sparse_attention.py:103, 266, 359; flashinfer/flashinfer/topk.py:560-573, 672-678 | Sparse attention entry points; cluster top-k gated to `cap[0] == 10` | Reads top-k KV only | not stated | Apache-2.0 | cluster path is not eligible on sm_12x (see gate) |
| S23 Tile DSL with TCGEN05 and NVFP4 tiles | ThunderKittens | ThunderKittens/include/ops/group/mma/tcgen05.cuh; include/types/shared/descriptor.cuh; kernels/gemm/nvfp4_b200/nvfp4_b200_gemm.cu:41-55 | `st_fp4e2m1_2` shared tiles, `gl<fp4e2m1_2>` globals, TCGEN05 wrappers | Explicit register, shared and TMA tiling on Blackwell | not stated (README.md:28 names Blackwell MXFP8/NVFP4 support; no speed figure in kernels) | MIT | large |
| S24 sm_120a build hook | ThunderKittens | ThunderKittens/kernels/common.mk:84-96; include/common/base_types.cuh:64, 70, 78, 86, 91, 114 | `ARCH=SM120` gives `-DKITTENS_SM120 -gencode arch=compute_120a,code=sm_120a`; base types guarded for SM120 | A consumer-Blackwell target exists in the build system | not stated | MIT | medium: no sm120 kernel in `kernels/` |
| S25 EXL3 trellis format with mul1 codebook | exllamav3 | exllamav3/exllamav3/exllamav3_ext/quant/codebook.cuh:36-38, 66-67, 102-103; quant/exl3_dq.cuh:17-30; exllamav3/doc/convert.md:16, 36-38, 58 | Trellis-coded weights; codebook decoded from integer products; per-tensor bit budget from `--bits` or a recipe | Small weight reads at the target bits per weight (target only: `target_bpw: 4.0` is a recipe example at `convert.md:38`) | not stated in text; quality is in figures (`exllamav3/doc/qb_kld.png`, `doc/llama31_8b_instruct_kld_bpw.png`) | MIT | large (quantiser) / medium (decoder) |
| S26 Small-m GEMV for trellis weights | exllamav3 | exllamav3/exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh:1-15 | Warps split K, no block barrier in the main loop, B streamed with `ld.global.cs`, `m16n8k16` MMA with fp16 accumulation | Decode-shape GEMV without block syncs | not stated | MIT | medium |
| S27 CPU mul1 MoE GEMM | exllamav3 | exllamav3/exllamav3/exllamav3_ext/cpu/moe_mul1.h:8-15 | Affine mul1 codebook fused into integer dot products; runtime AVX2 / AVX-512BW / AVX-512+VNNI dispatch | Experts computed without a float decode | not stated | MIT | medium |
| S28 Pinned expert arena | exllamav3 | exllamav3/doc/env_vars.md:630-640 | Gate, up and down trellis tensors laid out contiguously and DMA'd from the arena; removes the stager memcpy | Streamed prefill is no longer bound by the stager | doc: 4k prefill 700 -> 1850 tok/s on mistral-small-4 119B, 54 GiB experts, gen5 x16 (`env_vars.md:638-639`, doc's own run) | MIT | medium |
| S29 Host-core reservation and CPU spread | exllamav3 | exllamav3/doc/env_vars.md:818-820, 824-837 | Keeps the host process off worker cores | Stops a host thread becoming a straggler at barriers | doc: decode 11-32 tok/s unpinned -> 30-36 tok/s with a reserved core (Ryzen 9 7900X, RTX 4090, `env_vars.md:835-837`); 240 vs 222-225 tok/s (Threadripper 7960X, LFM2.5-8B, `:818-819`) | MIT | small |
| S30 Layerwise prefill with FP8 host transport | ktransformers | ktransformers/kt-kernel/fp8_layerwise_transport.hpp:1-25; ktransformers/doc/en/DeepSeek-V4-Flash.md:82-84; ktransformers/doc/en/kt-kernel/GLM-5-Tutorial.md:138 | Expert weights of one MoE layer are streamed to GPU through two host slots (`kFP8LayerwiseHostSlots = 2`, `:12`); on by default for prompts of 2,048 tokens or more (`DeepSeek-V4-Flash.md:82`) | Prefill is GPU-bound, not CPU-bound | ktransformers/doc/en/kt-kernel/MiniMax-M2.1-Tutorial.md:179, 183: ">4.5x prefill and 30% faster decode vs llama.cpp", chart, 2 x RTX 5090 + 2 x EPYC 9355 (doc says llama.cpp was "best effort") | Apache-2.0 | medium |
| S31 AMX or AVX-512 CPU experts | ktransformers | ktransformers/kt-kernel/operators/amx/bf16-moe.hpp:59; amx/fp8-moe.hpp:61; kt-kernel/CMakeLists.txt:477-482; ktransformers/doc/en/kt-kernel/MiniMax-M2.1-Tutorial.md:30 | AMX tile path when `__AMXBF16__` is defined; otherwise the AVX-512 path. The MiniMax doc requires AVX-512 (`:30`) and ran on EPYC (no AMX claimed) | CPU computes routed experts in parallel with GPU | same as S30 (`MiniMax...:183`) | Apache-2.0 | large |
| S32 NUMA-bound worker pools | ktransformers | ktransformers/kt-kernel/cpu_backend/worker_pool.h:14, 28-31 | `numa_bitmask_alloc` and `numa_bind` per worker | Local DRAM bandwidth for expert weights | not stated | Apache-2.0; libnuma (Linux) | medium: Windows path not found in source |
| S33 L1 DRAM and L2 file tiers | LMCache | lmcache/v1/distributed/l1_manager/dram.py, devdax.py, gds.py, factory.py (file-level); lmcache/v1/distributed/l2_adapters/fs_l2_adapter.py:1-8; lmcache/v1/memory_management.py:469 (`PinnedAllocFree`) | L2 stores each object as raw tensor bytes in a `.data` file via aiofiles; L1 holds pinned DRAM | KV reused from RAM or disk instead of recomputed | not stated (README.md:70 lists the tiers, no figure) | Apache-2.0 | medium |
| S34 Eviction policy set | LMCache | lmcache/v1/distributed/eviction_policy/lru.py, arc.py, isolated_lru.py, factory.py | Pluggable policies (LRU, ARC, isolated LRU, no-op) | Keeps hot KV in the tier | not stated | Apache-2.0 | small |
| S35 SM100 block-scaled FP4 matmul in Mojo | modular | modular/max/kernels/src/linalg/matmul/gpu/sm100/block_scaled_matmul.mojo; block_scaled_dispatch.mojo; testbed_block_scaled_fp4.mojo; max/kernels/src/linalg/fp4_utils.mojo | Block-scaled FP4 matmul for SM100 written in Mojo | Mojo-generated kernels | not stated | Apache-2.0 with LLVM exceptions (1,931 of 1,931 `max/kernels/src` files carry the Apache-LLVM header; 0 carry MAX License) | large: Mojo toolchain |
| S36 Diffusion stage roles | vLLM-Omni | vllm-omni/vllm_omni/config/stage_config.py:236-270; vllm-omni/vllm_omni/config/pipeline_registry.py:143-147; vllm-omni/vllm_omni/model_executor/models/wan2_2/pipeline.py:48-68 | `DiffusionStageRole`: FULL, ENCODE, DENOISE, DENOISE_DECODE, DECODE (`stage_config.py:252-270`); Wan2.2 configured as stages | A DiT pipeline can be split across processes or GPUs | not stated | Apache-2.0 | large; fat for one PC unless a stage gets its own GPU |
| S37 TeaCache | vLLM-Omni | vllm-omni/docs/design/feature/teacache.md:23, 401; vllm-omni/vllm_omni/diffusion/cache/teacache/backend.py | Skips transformer block recompute when the modulated input changes less than a threshold | Fewer DiT forwards | vllm-omni docs: "up to 1.5x-2.0x speedup" with calibrated coefficients; "few-step distilled models gain less" (`teacache.md:23`). Not measured here. | Calibrated coefficients per model | Apache-2.0 | medium |
| S38 Worker-side chunked MP4 encode | vLLM-Omni | vllm-omni/vllm_omni/diffusion/models/wan2_2/chunked_mp4.py:1-6 | Encodes VAE temporal chunks in the worker ("Worker-side MP4 encoding for Wan VAE temporal chunks") | Encode overlaps denoise | not stated | Apache-2.0 | small |
| S39 KVBM tiers G1, G2, G3 | Dynamo | dynamo/lib/kvbm-logical/src/lib.rs:91-102; dynamo/lib/kvbm-config/src/cache.rs:6; dynamo/lib/kvbm-config/src/offload.rs:125, 130; dynamo/lib/kvbm-config/src/onboard.rs:7 | G1 GPU, G2 host pinned, G3 disk; G4 object storage is external (`lib.rs:91`); offload G1->G2 and G2->G3 policies; onboard G2->G1 | Tiered KV reuse | not stated | Apache-2.0 | large (Rust) |
| S40 KV-aware router | Dynamo | dynamo/lib/kv-router; dynamo/README.md:103 | Picks a worker by load and KV overlap | Fewer redundant prefills across workers | README.md:103 (NVIDIA): "2x faster TTFT" for KV-aware routing; no baseline or hardware stated in source | Apache-2.0 | fat for one PC |

---

## 2. Muscle vs fat, per engine

"Muscle" = a mechanism worth porting to one 5090 box. "Fat" = needed only for clusters, multi-tenant serving, or other platforms.

| Engine | Muscle worth taking | Fat to leave | Why |
|---|---|---|---|
| vLLM | S01 async scheduling; S02 hash-chained prefix blocks; S03 per-layer KV connector hooks; S04 GPU n-gram drafter | S06 FLy (lossy); S07 DBO (DP+EP only); the connector ecosystem (NIXL, Mooncake, etc.) | One-box gains come from overlap, prefix hashing and per-layer KV I/O. DBO needs DP+EP. FLy gives up exactness (the doc says so). |
| vLLM-Omni | S37 TeaCache; S38 chunked MP4 | S36 stage split across processes unless a stage gets its own GPU | TeaCache is a per-model cache and works on one GPU. Stage splitting only pays when stages run on separate GPUs. |
| SGLang | S08 overlap loop; S09 FutureMap; S10 RadixCache; S11 spec-v2 headroom | S12 DP attention with TBO; elastic DP ranks | Overlap and radix cache are per-process. DP attention needs several ranks. |
| TensorRT-LLM | S15 sm120 NVFP4 CUTLASS source; S13 overlap loop pattern; S17 block reuse flag | S14 e2m1 cubins (sm100/103/107 only); S16 prebuilt FMHA lib (no source) | The only sm120 FP4 GEMM is source. The cubins cannot be audited and do not target sm120. |
| flashinfer | S20 sm120 NVFP4 attention and sparse MLA; S18 backend registry; S19 autotuner; S21 cascade merge | S22 cluster top-k (sm10x only); the CuteDSL / B200 regime | sm_12x references are in 1,424 files. Autotuning is the right pattern. Cluster top-k is gated off on sm_12x. |
| ThunderKittens | S24 sm_120a build hook (as a starting point); S23 tile DSL (as a reference) | Hopper and B200 kernel files; educational kernels | No sm_120 kernel is in `kernels/`. The DSL is worth reading. The kernels are not for a 5090. |
| exllamav3 | S25 EXL3 format and codebook; S26 small-m GEMV; S27 CPU mul1; S28 pinned arena; S29 host-core reservation | Vision, PLE and MTP architecture code; eval scripts | The only repo here that pairs a weight format, decode kernels, CPU expert compute and offload measurements on consumer GPUs. Its sm_12x dispatch notes are in source. |
| ktransformers | S30 layerwise prefill; S31 AMX or AVX-512 CPU experts; S32 NUMA binding | Multi-concurrency, SFT, ROCm, SYCL and Ascend backends | The MiniMax doc is the only 2 x 5090 comparison found, and it is vendor-reported. |
| LMCache | S33 L1 DRAM and L2 file tiers; S34 eviction | NIXL, BigTable, DAX, GDS, Mooncake, mp coordinator, distributed controllers | The RAM and disk tiers are what fits one box. The rest is for clusters. |
| modular | S35 SM100 block-scaled FP4 matmul (design reading only) | MAX Graph, MLRT, GraphCompiler, Target (MAX License) | Kernel code is Apache-LLVM. Compiler and runtime are MAX-licensed, and MAX License 1.4(d) limits AI-assisted reimplementation. Needs Ahmad's call before reuse. |
| dynamo | S39 KVBM G1/G2/G3 tier design (as an idea) | Router, planner, NIXL, Kubernetes, multi-node | dynamo/README.md:62: "If you're running a single model on a single GPU, your inference engine alone is probably sufficient." |

---

## 3. Per-repo sections

### 3.1 vLLM (vllm/)
- V1 core: `EngineCore` at `vllm/vllm/v1/engine/core.py:129`, `step()` at `:710`, busy loop at `:1765`. Scheduler `Scheduler` at `vllm/vllm/v1/core/sched/scheduler.py:85`, `schedule()` at `:717` (returns `SchedulerOutput`), `update_from_output()` at `:2324`. Async variant at `async_scheduler.py:10`.
- Pipeline-parallel decode stagger: `async_scheduler.py:13-16` (XPU-only override of `decode_stagger`).
- Prefix cache: `kv_cache_utils.py:710-742` (`hash_block_tokens`: parent hash, tokens, extra keys). `NONE_HASH` derived at `:161` from the seed in `:111`. Hash choices at `cache.py:177`; default `sha256` at `:262`; the `sha256_cbor` note at `:267`.
- Spec decode: `dflash.py:22` (`DFlashProposer`), `eagle.py:10` (`EagleProposer`), `ngram_proposer_gpu.py:215` (`NgramProposerGPU`) with the vectorised kernel at `:27`.
- KV connector: `base.py:181` (`KVConnectorBase_V1`), per-layer hooks at `:340`, `:357`, `:371`; `:523` `get_num_new_matched_tokens`. CPU offload example at `simple_cpu_offload_connector.py:81`.
- Docs: `docs/design/dbo.md:5` (DP+EP only); `docs/design/prefix_caching.md` (scheme, no figure); `docs/design/model_runner_v2.md` (a V2 runner design, read only at its header).
- Printed gains: only FLy (`fly.md:37, 41-46`), and that doc warns FLy is lossy (`fly.md:5-6`). No other gain number was found in the README or docs (grep).
- Licence: Apache-2.0 (`vllm/LICENSE`).

### 3.2 vLLM-Omni (vllm-omni/)
- Diffusion model folders include `wan2_2/`, `ltx2/`, `hunyuan_video/`, `causvid_wan/`, `flux/`, `qwen_image/`, plus others (`vllm_omni/diffusion/models/`).
- Stage roles: `stage_config.py:236` (`StageType`), `:244` (`StageExecutionType`), `:252` (`DiffusionStageRole` with FULL, ENCODE, DENOISE, DENOISE_DECODE, DECODE). The Wan2.2 pipeline stage tuple is at `wan2_2/pipeline.py:48-68`; variants at `pipeline_registry.py:143-147`.
- LTX2: two-stage pipeline at `vllm_omni/diffusion/models/ltx2/pipeline_ltx2_two_stage.py:23-43`.
- Schedulers: `vllm_omni/diffusion/sched/__init__.py` exports `RequestScheduler` (as `Scheduler`), `StepScheduler` and `DMD2SigmaSchedule`.
- TeaCache: `docs/design/feature/teacache.md:23` (claim), backend in `vllm_omni/diffusion/cache/teacache/backend.py`.
- CFG parallel base class: `vllm_omni/diffusion/distributed/cfg_parallel.py:1-6`.
- Wan chunked MP4: `vllm_omni/diffusion/models/wan2_2/chunked_mp4.py:1-6`.
- Reuse for Wan, LTX or Hunyuan: the staging and the TeaCache hook are the parts that are model-agnostic; the per-model pipeline files are model-specific. Not measured.
- Licence: Apache-2.0 (`vllm-omni/LICENSE`).

### 3.3 SGLang (sglang/)
- Overlap loop: `python/sglang/srt/managers/scheduler.py:2143-2185` (`event_loop_overlap`). `process_batch_result` at `:5409`, `run_batch` at `:4953`.
- FutureMap: `python/sglang/srt/managers/overlap_utils.py:284-300`.
- RadixCache: `python/sglang/srt/mem_cache/radix_cache.py:282`.
- Spec decode: `speculative/eagle_worker_v2.py:1321` (`EAGLEWorkerV2`), `speculative/dflash_info_v2.py:1-2` (overlap structures) and `:115-117` (over-allocation). `speculative/base_spec_worker.py:59` (`EagleDraftWorkerBase`).
- DP attention: `managers/scheduler_components/dp_attn.py:1-20` (imports; `TboDPAttentionPreparer` is in `batch_overlap/two_batch_overlap.py:395`).
- Gains: no speedup figure was found in `README.md` or `docs/` (grep for "x faster", "speedup", "throughput" with numbers). Treated as "not stated".
- Licence: Apache-2.0 (`sglang/LICENSE`).

### 3.4 TensorRT-LLM (TensorRT-LLM/)
- PyExecutor loops: `_executor_loop` at `tensorrt_llm/_torch/pyexecutor/py_executor.py:6113`, `_executor_loop_overlap` at `:7130` (overlap stream scope at `:7136`, `previous_tensors_device` at `:7140`). Non-overlap batch prep at `:5323`. Overlap flag at `:633` and `:836`.
- KV cache: `tensorrt_llm/_torch/pyexecutor/kv_cache/` (for example `kv_cache_manager_v2.py`); `enable_block_reuse` at `tensorrt_llm/llmapi/llm_args.py:5125`.
- FP4 GEMM: `cpp/tensorrt_llm/kernels/cutlass_kernels/fp4_gemm/fp4_gemm_template.h:41-42`. The sm120 template (`nvfp4_nvfp4_gemm_template_sm120.h`) is CUTLASS source (48 "cutlass" references).
- trtllm-gen GEMM: `cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/` (`KernelRunner.cpp`, `KernelRunner.h`, `trtllmGen_gemm_export/`). The export has 256 `*.cubin*` files under `cubins/`. `GemmInterface.h:291-293` (`exportsCubin`), `:456` (load from cubin). `config.json:4-6` (`GemmFp4LowLatency`, `dtypeA: "e2m1"`).
- trtllm-gen BMM: `trtllmGenKernels/batchedGemm/trtllmGen_bmm_export/cubins/` (1,437 `*.cubin*` files under `batchedGemm/`).
- E2m1 cubin names by architecture (counted from file names across the repo): `sm100a` 80, `sm100f` 477, `sm103a` 80, `sm107a` 620. `sm120`: 0 cubins.
- FMHA: `trtllmGenKernels/fmha/fmhaKernels.h:194-202` loads modules from `kernelMeta.mCubin`. Prebuilt `fmha/lib/x86_64-linux-gnu/libTrtLlmGen.a` (7,791,474 B) and `libTrtLlmGenFmhaLib.a` (5,609,282 B); aarch64 copies also present. Context FMHA cubins: `contextFusedMultiHeadAttention/cubin/*.cubin.tar.zst`, including e4m3 sm89 and sm90 names.
- Cubin licence question: the repo `LICENSE` (Apache-2.0, `LICENSE:1-3`) covers the repository. The export headers carry SPDX Apache-2.0 (`Enums.h:2-3`). No LICENSE or NOTICE file was found inside the cubin folders, and no statement in the repo says whether the compiled cubins are covered by the Apache-2.0 grant. Result: not found in source. This needs Ahmad's decision before shipping cubins.
- Gains: `README.md:266` ("6.7x faster Llama-70B over A100", a 2023 blog link, H200); `README.md:228-229` (tok/s figures, no hardware in the lines read); `docs/source/blogs/Best_perf_practice_on_DeepSeek-R1_in_TensorRT-LLM.md:181-184` (tok/s tables; hardware not read). None is for 5090.
- Licence: Apache-2.0 (`TensorRT-LLM/LICENSE`).

### 3.5 flashinfer (flashinfer/)
- Dense FP4 and FP8 GEMM: `flashinfer/gemm/gemm_base.py`: `mm_fp8` at `:6323`, `mm_mxfp8` at `:7813`, `mm_fp4` at `:10022` (backend literal `:10032-10042`), `bmm_fp8` at `:10419`. Auto selection at `:6412-6413` via `suitable_auto_backends`.
- Other GEMM files: `gemm/gemm_bf16_fp4_blackwell.py`, `gemm/gemm_mm_fp4_cute_dsl.py` (`mm_fp4_l2_policy` at `:484`), `gemm/cake_nvfp4_svdquant_gemm_backend/`.
- Autotuner: `flashinfer/autotuner/autotuner.py:1742` (`AutoTuner`), defaults in the docstring `:1743-1751`; `profiling_cache` at `:1752-1762`.
- sm_12x paths: `nvfp4_attention_sm120.py`, `mla/_sparse_mla_sm120/`, `attn_scores/attn_scores.py`, `attention/cute_dsl/sm120_fmha.py`, `comm/pcie_ipc_ar.py` (file-level).
- Sparse top-k and DSA: `dsa_sparse_attention.py:103` (`dsa_sparse_attention`), `:266` (varlen), `:359` (nope). `topk.py:560` (`get_fast_topk_clusters`), `:573` (`topk_clusters_exact`), `:672-678` (`can_use_clusters_topk`: `cap[0] == 10`).
- Cascade: `cascade.py:42` (`merge_state`), `:170` (`merge_states`).
- Gains in docs: `docs/design_docs/flashinfer_moe_api.md:1049` (MoE, TRTLLM-gen "~15–17% faster" in 16-512 tokens; the crossover is 512-1024). B200 is named in the same doc at `:1003`. `docs/design_docs/moe_ep_runbook.md:630-638`: a 1.176x prefill cell and a 1.07x decode ratio (the decode ratio is "total tok/s"). Hardware for the runbook is GB200 at `:620` (DeepSeek-V4-Flash, 4x GB200).
- Licence: Apache-2.0 (`flashinfer/LICENSE`); `LICENSE.kda-for-kda.txt` is MIT; `flashinfer/licenses/` holds cutlass, FlashAttention-3, fmt, spdlog and cudnn-frontend MIT texts.

### 3.6 ThunderKittens (ThunderKittens/)
- DSL: `include/kittens.cuh`; `include/ops/group/` (group-level ops), `include/ops/thread/` (thread-level), `include/types/` (register, shared and global tile types). TCGEN05: `include/ops/thread/mma/tcgen05.cuh`, `include/ops/group/mma/tcgen05.cuh`, `include/types/shared/descriptor.cuh`.
- Blackwell claims: `README.md:28` (ThunderKittens 2.0 "full support for Blackwell GPUs along with MXFP8 and NVFP4 precision"); `README.md:30` (Ampere no longer actively supported). Vera Rubin note in the README at the Sept 10, 2026 entry.
- Build targets: `kernels/common.mk:84-96` (`SM120`, `SM107`, `SM103`, `SM100`, `SM90` gencode lines).
- Kernels: `kernels/gemm/` has `bf16_b200`, `fp8_b200`, `int8_b200`, `mxfp8_b200`, `nvfp4_b200`, `nvfp4_b300`, `nvfp4_vr200`, `fp8_vr200`, plus H100 and baselines. The NVFP4 kernel is `kernels/gemm/nvfp4_b200/nvfp4_b200_gemm.cu` (`ARCH := SM100` at `Makefile:1`).
- sm_120: no `kernels/` file contains an sm120 kernel. The only sm120 hits under `kernels/` are in `common.mk`.
- Gains: none for a kernel in these files; the educational Level 1 "6 TFLOPs" is a learning step, not a gain (`kernels/gemm/educational_b200/README.md:7`).
- Licence: MIT (`ThunderKittens/LICENSE`).

### 3.7 exllamav3 (exllamav3/)
- EXL3 quantiser: `README.md:268-273` (streamlined QTIP; Hessians computed on the fly; fused Viterbi kernel). Conversion options: `doc/convert.md:16` (`--bits`), `:18` (head bits), `:30` (`--hq`), `:36-38` (recipe with `target_bpw`), `:58` (codebook "mul1" default; "required by some optimized inference paths (int8 GEMV, CPU expert offload)").
- Self-calibration: `doc/optimize.md:67` (qbench, KLD and ppl vs bf16 reference), `:122-181` (per-tensor recipes at 2.00 and 2.50 bpw).
- Codebook and decode: `exllamav3/exllamav3_ext/quant/codebook.cuh:16-17, 36-38, 54-55, 66-67, 102-103`; `quant/exl3_dq.cuh:17-30` (two-word bit window, `decode_3inst`).
- GEMM and GEMV: `quant/exl3_gemm.cu`, `quant/exl3_gemm_kernel.cuh`, `quant/exl3_gemv_kernel.cuh:1-15`, `quant/exl3_gemv_int8*.cu`; Hadamard: `quant/hadamard.cu` (file-level).
- CPU MoE: `exllamav3_ext/cpu/moe_mul1.h:8-15`.
- sm_12x: `tests/kernels/gemm/test_hgemm_f16acc.py:95` ("tuned for GeForce Blackwell (sm_12x) only"); `exllamav3/modules/attention_fn/triton_paged.py:2039` (sm_120 register-spill note); `exllamav3/modules/attention_fn/xformers.py:22` (monkey-patch for sm_120).
- Measured numbers (in `doc/env_vars.md`, each with its own hardware):
  - Determinism: Qwen3.8 6198/6219 vs 6164/6178 tok/s (`:621`).
  - Pinned arena: 700 -> 1850 tok/s prefill (`:638-639`).
  - Thread spread: 240 vs 222-225 tok/s (`:818-819`).
  - Host-core reservation: decode 11-32 -> 30-36 tok/s (`:835-837`).
- Quality: figures only (`doc/qb_kld.png`, `doc/llama31_8b_instruct_kld_bpw.png`); no numeric table in the text read.
- Licence: MIT (`exllamav3/LICENSE`).

### 3.8 ktransformers (ktransformers/)
- Kernel tree: `kt-kernel/` with `operators/amx/` (`bf16-moe.hpp`, `fp8-moe.hpp`, `fp4-moe.hpp`, `awq-moe.hpp`, `k2-moe.hpp`), `operators/avx2/`, `operators/llamafile/`, `cpu_backend/`, `cuda/`, `sycl/`.
- AMX dispatch: `operators/amx/bf16-moe.hpp:59`, `fp8-moe.hpp:61`, `fp8-perchannel-moe.hpp:57` (compile-time `__AMXBF16__`).
- AVX-512 flags: `kt-kernel/CMakeLists.txt:305, 349, 477-482`.
- NUMA: `cpu_backend/worker_pool.h:14` (`numa.h`), `:28-31` (`set_to_numa`, `numa_bind`).
- Layerwise FP8 transport: `kt-kernel/fp8_layerwise_transport.hpp:1-25` (`kt::layerwise`, control bytes, TP up to 8, two host slots, four buffer kinds, per-layer stats: `writer_ms`, `slot_wait_ms`, `h2d_ms`).
- Layerwise prefill policy: `doc/en/DeepSeek-V4-Flash.md:82-84` (enabled by default for >= 2,048 prompt tokens; `KT_GPU_PREFILL_TOKEN_THRESHOLD=0` disables it); `doc/en/kt-kernel/GLM-5-Tutorial.md:138` ("Layerwise prefill requires one extra MoE layer's worth of VRAM").
- 2 x RTX 5090 run: `doc/en/kt-kernel/MiniMax-M2.1-Tutorial.md:179` (2 x RTX 5090, 32 GB, 2 x AMD EPYC 9355; input 32,768, output 512); `:183` (">4.5x prefill and 30% faster decode vs llama.cpp", chart `../../assets/MiniMax-M2_comparison.png`); `:30` (AVX-512 required).
- Other printed claims: `README.md:52` (AMX-Int8 and AMX-BF16 support, Apr 29 2025); `:59` ("up to 3~28x speedup", Feb 10 2025, no baseline on that line); `:98` (227.85 tok/s total, 87.58 output, 8 x L20 + Xeon Gold 6454S); `:117` ("6-12x training speedup" vs ZeRO-Offload, MoE SFT).
- Licence: Apache-2.0 (`ktransformers/LICENSE`).

### 3.9 LMCache (LMCache/)
- Tier implementations: `lmcache/v1/distributed/l1_manager/` (`dram.py`, `devdax.py`, `gds.py`, `factory.py`, `base.py`); `lmcache/v1/distributed/l2_adapters/` (`fs_l2_adapter.py:1-8` for the file adapter; also `fs_native_l2_adapter.py`, `bigtable_l2_adapter.py`, `dax/`, `nixl_store_*`).
- Pinned memory: `lmcache/v1/memory_management.py:469` (`PinnedAllocFree`), `:1188` (`MemoryAllocatorInterface`); CUDA pin: `lmcache/v1/platform/devices/cuda/pin_memory.py`.
- Eviction: `lmcache/v1/distributed/eviction_policy/` (`lru.py`, `arc.py`, `isolated_lru.py`, `noop.py`, `factory.py`).
- Gain claims: README.md:70 names the tiers (CPU memory, local storage, remote backends) with no figure; the docs grep found no numeric speedup for the tiers. Not stated.
- Licence: Apache-2.0 (`LMCache/LICENSE`).

### 3.10 modular (modular/)
- Licence split (exact): `modular/LICENSE:1-7` (Mojo and its contributions are Apache-2.0 with LLVM exceptions; "Portions of the MAX source code and its binary distribution are licensed under the MAX License"; the remainder is Apache-2.0 with LLVM exceptions). `Licenses/README.md:1-11` (per-file headers decide). `Licenses/MAX_LICENSE:11` (grant, 1.1), `:45-46` (1.3, forks for contribution), `:51-70` (1.4 additional requirements; `:66-70` (d): "You shall not use MAX, or any portion of it, as training data, fine-tuning data, or input to any AI system in order to produce software that reimplements or substitutes for MAX").
- Per-tree header counts (grep for the licence name in each file):
  - `max/kernels/src`: 1,931 files, all Apache-LLVM, 0 MAX.
  - `max/python`: 2,222 files, 61 MAX.
  - `max/python/max/serve`: 97 files, all Apache-LLVM, 0 MAX.
  - `max/mojo`: 286 files, 86 MAX.
  - `GraphCompiler`: 458 files, all MAX.
  - `Target`: 106 files, all MAX.
  - `MLRT`: 210 files, all MAX.
  - `Mojo`: 3,107 files, all Apache-LLVM, 1 MAX.
  - `Support`: 375 files, 8 MAX.
- Kernels: `max/kernels/src/linalg/matmul/gpu/sm100/block_scaled_matmul.mojo`, `block_scaled_dispatch.mojo`, `block_scaled_matmul_small_bn.mojo`, `testbed_block_scaled_fp4.mojo`; `max/kernels/src/linalg/fp4_utils.mojo`; FP4 files for AMD and Apple under `max/kernels/src/linalg/matmul/gpu/amd/` and `.../apple/`. Found by file name and grep; kernel bodies not read.
- Gains: release notes only (`max/docs/site/releases/v24.3.md:29`, "20% speedup" on dynamically quantised ONNX; `v24.5.md:65`, "15%-48% faster"; `v25.2.md:184-185`, compile-time and cache). None is for FP4 on a consumer Blackwell card. Not stated for this target.
- Licence summary for atlas use: the kernels and serving code carry Apache-LLVM headers. The compiler, runtime and some MAX Python files carry the MAX License, which contains clause 1.4(d). Reading is allowed; any reuse of MAX-licensed files, or any AI-assisted reimplementation, needs Ahmad's decision first.

### 3.11 dynamo (dynamo/)
- Licence: `dynamo/LICENSE:1-9` (NOTICE: test data under `lib/llm/tests/data/deepseek-v3.2/` is MIT, from DeepSeek); `:7-8` ("The rest of this codebase is licensed under the Apache License 2.0"); Apache text from `:10`.
- Single-GPU guidance: `dynamo/README.md:62` ("If you're running a single model on a single GPU, your inference engine alone is probably sufficient"); `:90` ("Most inference engines optimize a single GPU or a single node. Dynamo is the orchestration layer above them").
- KVBM: `lib/kvbm-logical/src/lib.rs:91` (KVBM manages G1, G2, G3; G4 is external), `:102`; `lib/kvbm-config/src/cache.rs:6` (G2 pinned host, G3 disk); `offload.rs:125` (G1 to G2), `:130` (G2 to G3); `onboard.rs:7` (G2 to G1).
- KV router: `lib/kv-router/` (directory); README `:103` (KV-aware routing, "2x faster TTFT").
- Other README claims (not for one PC): `:84` ("80% fewer SLA breaches", Alibaba), `:105` (ModelExpress "7x faster cold-start"), `:115` ("30% faster TTFT on image workloads").
- sm_12x references: 0 files (grep).

---

## 4. Answers to the specific questions

- Which parts of TensorRT-LLM are compiled binaries with no source? The cubins under `trtllmGenKernels/gemm/trtllmGen_gemm_export/cubins/` (256 files) and `batchedGemm/trtllmGen_bmm_export/cubins/` (1,437 files), the context FMHA cubin tarballs, and `fmha/lib/*/libTrtLlmGen.a`. The source gives the interface, the config and the launch code, not the kernel bodies. Whether Apache-2.0 covers those compiled files is not stated in the repo (see 3.4).
- E2m1 names in cubins: 1,257 cubin file names contain `e2m1` (sm100a 80, sm100f 477, sm103a 80, sm107a 620). None is sm120.
- What makes each engine fast, at the level of source (not measured here):
  - ktransformers: layerwise prefill plus CPU experts with AMX or AVX-512 (S30, S31). This is the only comparison on 2 x 5090, and it is vendor-reported.
  - exllamav3: a trellis format with a small codebook decoded by integer arithmetic, plus small-m GEMV, CPU expert kernels and a pinned arena (S25-S29).
  - sglang and vLLM: CPU work overlapped with the GPU step (S01, S08, S09), prefix caching by block hash (S02, S10), and drafters that stay on GPU (S04, S11).
  - flashinfer: runtime autotuning over several FP4 backends, plus sm_12x attention (S18-S20).
  - TensorRT-LLM: the sm120 NVFP4 GEMM is in source (S15); the cubins do not target sm120 (S14).

---

## 5. Not determined

- Gains on the two-5090 target: no run was made (reading only). The only 5090 comparison is the ktransformers MiniMax doc chart (`MiniMax-M2.1-Tutorial.md:179, 183`), which is vendor-reported with llama.cpp as baseline. Not stated for any other engine on 5090.
- sglang: no gain figure in README or docs. Not stated.
- LMCache: no gain figure. Not stated.
- dynamo: the 2x TTFT (`README.md:103`) has no baseline or hardware in source.
- flashinfer: the MoE gains are for B200 or GB200 hardware (`flashinfer_moe_api.md:1003`, `moe_ep_runbook.md:620`), not for consumer sm_12x.
- exllamav3 quality: only figures (PNG); no numeric table read.
- TensorRT-LLM cubin licence: not found in source (see 3.4).
- modular: sm120 coverage in kernels not traced beyond a grep count of 25 files; the SM100 FP4 matmul bodies were not read.
- vLLM and sglang: no sm_12x kernel body was read; the sm_120 counts are file-level grep only.
- ThunderKittens and TensorRT-LLM sm120 CUTLASS template: build time and performance not determined (no build allowed).
- ktransformers: whether the MiniMax run used AVX-512 or AMX was not stated; the doc lists EPYC CPUs and requires AVX-512 (`:30`).
- Porting feasibility of any lever to Windows: ktransformers NUMA path (S32), LMCache pinned tiers (S33) and exllamav3 pinned arena (S28) show only Linux paths in the source read here. Windows support not found in source for those.
- Ahmad's decisions needed before any reuse: (a) TensorRT-LLM cubin licence; (b) MAX License clause 1.4(d) for any modular-derived work; (c) FLy is lossy, so it is not a muscle item for an exact-output engine.

---

## 6. Files read (audit)

Read or matched by grep in this session, all under `E:\ABU\FAIE2\reference\donors\`:
- vllm: `vllm/v1/core/sched/scheduler.py`, `async_scheduler.py`, `v1/core/kv_cache_utils.py`, `v1/engine/core.py`, `v1/spec_decode/dflash.py`, `eagle.py`, `ngram_proposer_gpu.py`, `distributed/kv_transfer/kv_connector/v1/base.py`, `simple_cpu_offload_connector.py`, `config/cache.py`, `config/scheduler.py`; `docs/features/speculative_decoding/fly.md`, `docs/design/dbo.md`, `docs/design/model_runner_v2.md`, `docs/design/prefix_caching.md` (header only); LICENSE header.
- vllm-omni: `vllm_omni/config/stage_config.py`, `pipeline_registry.py`, `model_executor/models/wan2_2/pipeline.py`, `diffusion/models/wan2_2/chunked_mp4.py`, `diffusion/models/ltx2/pipeline_ltx2_two_stage.py`, `diffusion/sched/__init__.py`, `diffusion/cache/teacache/` (listing), `diffusion/distributed/cfg_parallel.py`; `docs/design/feature/teacache.md`; LICENSE header.
- sglang: `python/sglang/srt/managers/scheduler.py` (event loop), `overlap_utils.py`, `scheduler_components/dp_attn.py`, `speculative/dflash_info_v2.py`, `eagle_worker_v2.py` (class lines), `mem_cache/radix_cache.py` (class lines); `docs/` and `README.md` (grep for gains); LICENSE header.
- TensorRT-LLM: `tensorrt_llm/_torch/pyexecutor/py_executor.py` (loop lines), `tensorrt_llm/llmapi/llm_args.py` (grep), `cpp/tensorrt_llm/kernels/cutlass_kernels/fp4_gemm/` (headers), `cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/trtllmGen_gemm_export/` (`Enums.h`, `GemmInterface.h`, `config.json`, listing), `batchedGemm/trtllmGen_bmm_export/` (listing), `fmha/` (listing, `fmhaKernels.h` grep), `contextFusedMultiHeadAttention/cubin/` (listing); cubin file names (counted); `README.md`, `docs/source/blogs/` (grep); `LICENSE` head; `ATTRIBUTIONS-*.md` (grep).
- flashinfer: `flashinfer/gemm/gemm_base.py` (signatures and backend literal), `flashinfer/autotuner/autotuner.py` (class and docstring), `flashinfer/topk.py` (gate), `flashinfer/dsa_sparse_attention.py` (signatures), `flashinfer/cascade.py` (signatures), `flashinfer/nvfp4_attention_sm120.py` (header), `flashinfer/mla/` (listing); `docs/design_docs/flashinfer_moe_api.md`, `moe_ep_runbook.md` (grep and short reads); `LICENSE`, `licenses/` (listing).
- ThunderKittens: `README.md` (1-40), `kernels/common.mk` (84-96), `include/` (listing and grep), `kernels/gemm/` (listing), `kernels/gemm/nvfp4_b200/nvfp4_b200_gemm.cu` (41-55), `kernels/gemm/nvfp4_b200/Makefile` (1-20), `kernels/gemm/educational_b200/README.md` (7); `LICENSE` head.
- exllamav3: `README.md` (1-20, 170-180, 262-280), `doc/convert.md` (16-72), `doc/optimize.md` (grep and 122-181), `doc/env_vars.md` (612-640, 815-840, grep for line numbers), `exllamav3/exllamav3_ext/quant/codebook.cuh` (grep and 16-70), `exl3_dq.cuh` (1-30), `exl3_gemv_kernel.cuh` (1-15), `exllamav3_ext/cpu/moe_mul1.h` (1-25), `tests/kernels/gemm/test_hgemm_f16acc.py` (92-97), `modules/attention_fn/triton_paged.py` (grep), `modules/attention_fn/xformers.py` (grep); `LICENSE` head.
- ktransformers: `README.md` (52-60, 90-100, 117), `doc/en/kt-kernel/MiniMax-M2.1-Tutorial.md` (30, 37, 178-184), `doc/en/DeepSeek-V4-Flash.md` (82-84), `doc/en/kt-kernel/GLM-5-Tutorial.md` (138), `kt-kernel/fp8_layerwise_transport.hpp` (1-25), `kt-kernel/operators/amx/*.hpp` (grep), `kt-kernel/cpu_backend/worker_pool.h` (grep and 28-31), `kt-kernel/CMakeLists.txt` (grep); `LICENSE` head.
- LMCache: `lmcache/v1/distributed/` (listing), `l2_adapters/fs_l2_adapter.py` (1-12), `l1_manager/` and `eviction_policy/` (listing), `lmcache/v1/memory_management.py` (class grep), `README.md` (grep); `LICENSE` head.
- modular: `LICENSE` (1-7), `Licenses/README.md`, `Licenses/MAX_LICENSE` (1-25, 40-72, grep), per-tree header counts (grep), `max/kernels/src/linalg/` (listing and grep), `max/python/max/serve/` (counts), `max/docs/site/releases/` (grep for gains).
- dynamo: `LICENSE` (1-9, grep), `README.md` (grep 62, 84, 90, 103-115, 270-315), `lib/kvbm-logical/src/lib.rs` (grep), `lib/kvbm-config/src/` (grep), `lib/kv-router/` (listing).

Written by: subagent reading session, 2026-11-04. Output file: E:\ABU\FAIE2\research\engines\H_serving_dissection.md
