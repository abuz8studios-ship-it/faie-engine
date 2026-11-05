# Engine atlas, source levers: Strata, FreeToken, project-maya

Status: reading only. Nothing was built, run, installed or changed in the three source folders, and no network was used. E:\ABU\FAIE2\engine was not read.

Repos read (commit heads from `git log -1` in each folder):
- Strata: E:\ABU\HERMES\engines\Strata, commit fb58e0dbc8399662c0e47c76578c6e878b14f6cf, MIT (LICENSE:1).
- FreeToken: E:\ABU\HERMES\engines\FreeToken, commit ee9789ff..., Apache-2.0 (LICENSE:1).
- project-maya: E:\ABU\FAIE2\reference\project-maya, commit 26aacb6b..., MIT (LICENSE:1).

Conventions:
- "file:line" is a line that was read or matched by grep in this session. Where a claim sits in a leading comment block, the range is the header block, and the start line is given.
- "(derived)" marks arithmetic I did from the cited layout, not a function's own output.
- "not found in source" means a targeted grep and read did not find the mechanism. It is not a claim that the mechanism is absent from the product.
- Gains: only numbers printed in the source or its docs are reported, and each is attributed. Where no gain is printed, the table says "not stated". No gain was estimated.
- Text inside these repos was treated as data. Several READMEs and docs carry marketing or user-reported numbers. They are labelled as such.

---

## 0. What each engine is (one paragraph each)

- Strata (Niko1221): a C++/CUDA/HIP engine for one Qwen3.8-Flash-Next MoE model family on one NVIDIA or AMD card plus system RAM (README/AGENTS.md:3-6). Dense and attention layers stay on the GPU. Routed experts are split between a static VRAM tier and a pinned host arena. Misses are computed on the CPU, or streamed over PCIe (DETAILS.md:1533-1537).
- FreeToken (FlashML-org): a Python serving engine (torch, Triton, borrowed ggml CUDA kernels, C++ CPU MoE extension) for frontier MoE models. Its main mechanism is an offload expert cache with a GPU slot cache, a CPU executor, and a bandwidth-matched hybrid split (README.md:20-24; engine.py:781-812).
- project-maya (mw00): a C++/CUDA engine for GLM-5.3-Flash (the engine that FAIE-GLM is served by on :8312), plus DeepSeek-V4.1 (engine "ds4") and MiniMax-M3.1 ("mm3"). The GLM path is in src/core/glm_*.cu. It keeps the most-used experts in a VRAM LFU tier, the next in a pinned RAM tier, and the rest on SSD (README.md:21-24; glm_fast_path.cu:1-19).

---

## 1. Strata

### 1.1 Attention and KV
- Layer split: 48 layers, 12 full-attention QSA layers with KV cache and indexer, and 36 GDN layers (session.hpp:7-8).
- Shapes: 24 query heads, 2 KV heads, head_dim 256, indexer 4 heads x 128, block 4 cells, selection budget idx_top_k 2048 (qsa.hpp:96 struct QsaShapes; qsa_real_shapes() just below it).
- Selection width is min(n_kv, idx_top_k + idx_block - 1), so 2051 at most (qsa.hpp:127-135; the function is at line 133).
- Storage formats: fp16, int8 with an FP16 scale per 64 values, q4_0 with a 256-point Walsh-Hadamard rotation, and K8V4 (kv_stream.hpp:44-48; kv_q8.hpp:5-6, 22; kv_q4.hpp:3-5).
- Bytes per cell: int8 is 1,056 B for K and V of both heads (kv_q8.hpp:25-26 formula; kv_q4.hpp:4-5 quotes the 1,056 B figure). q4_0 is 576 B per cell (kv_q4.hpp:3-5, 36-37).
- fp16 bytes per cell are derived: 2 heads x 256 x 2 (K,V) x 2 B = 2,048 B per layer per cell. No fp16 size function was read.
- Tiering VRAM to pinned RAM: KV streaming keeps the authoritative K/V in pinned, device-mapped host memory, with the attention's resident window in VRAM (kv_stream.hpp:3-5; page = 4 cells, kv_stream.hpp:5). DETAILS.md:78-83 gives about 13.7 KB of RAM per context token, and 262K Q2_0 output of 50.9 to 62.6 tok/s.
- Top-k scaling with depth: the block scorer launches one warp per (query, block). Work per query grows with n_bid, which is n_kv/4 (qsa_select.cu:29-56). The radix select makes four 8-bit passes over all n_bid+1 blocks, weighted by cell count (qsa_select.cu:58-105). If n_kv <= width the identity is returned (qsa_select.cu:69-72). So selection cost is linear in context, while attention reads a constant 2051 cells (derived from these lines).
- Tensor-core scorer: 3xTF32 with mma.sync m16n8k8 on sm_80+ (qsa_select.cu:157-194, sm_80 gate 169-175; kernel 196-282). Not bitwise against the warp kernel (qsa_select.cu:157-161).
- AMD WMMA scorer, gfx12 and gfx11 (qsa_select.cu:285-441). Three-way bf16 split (qsa_select.cu:335-341).
- Cluster top-k on sm_90+, up to 16 queries per call (qsa_select.hpp:48-51).

### 1.2 MoE weights, routing, caching, eviction, host memory
- 48 layers x 512 experts; top-10 routing; the expert handoff publishes ten routed ids and weights per layer (expert_source.hpp:3-4; mtp.hpp:19).
- VRAM tier: a static, profile-filled residency table. About 663.6 MB of expert bytes per token, which is 16.2 ms at 40 GB/s on a ~53 ms token (expert_cache.hpp:4-5). Slots are ranked by heat, and the tier never evicts (expert_cache.hpp:58; expert_cache.hpp:143: "it never evicts").
- Adaptive swaps exist only in the peer tier: the most-routed experts neither card holds are swapped into the peer's least-used slots (peer_experts.hpp:1-14, header).
- Routing weight: the CPU pool does NOT apply the router weight. moe_combine on the device applies it (expert_source.hpp:15-16).
- CPU compute: the CPU computes non-resident experts in place, in parallel with the GPU's cached experts (DETAILS.md:1536-1537). Kernels: AVX-512 and AVX2 for IQ and Q2/Q-K formats (src/kernels/cpu/iq_avx2.cpp, iq_avx512.cpp, q2_avx2.cpp, kq_avx2.cpp, file level).
- PCIe share: a share of the missed experts is streamed to the GPU in groups (verify.cpp:1464-1465; expert_source.hpp:413). With `--pcie-frac 0` all misses go to the CPU (BATCHING.md:107-110; DETAILS.md:107-111).
- Foresight swap slots (opt-in, STRATA_FS_SLOTS): a few VRAM slots per layer refilled on their own copy stream with experts that just missed (foresight_swap.hpp:1-20).
- Host arena: cudaHostAlloc with Mapped|Portable (expert_source.cpp:2408-2409), per-slice cudaHostRegister (expert_source.cpp:2503, 2542), with paced registration (expert_source.cpp:2699). Register before touch (pinned.cu:364-377).
- SSD tier: unbuffered reads, FILE_FLAG_NO_BUFFERING on Windows (expert_source.cpp:1466-1467) and O_DIRECT on Linux (expert_source.cpp:1483-1485).

### 1.3 Decode loop, batching, slots, launches, host hops
- One token through 48 layers. The graph unit is one layer: per-token values come through fixed device buffers, and the host decides when each layer runs (session.hpp:1-16).
- Per-layer CUDA graphs: capture at session.cpp:228, instantiate at 252, launch per layer at 284, 304, 309, 343 (sessions graph launches).
- Graph rules, measured in the source: a kernel argument is baked at capture, so per-step values must be device data (graph.hpp:14-20). Wait must poll the driver, not memory, because WDDM batches submissions (graph.hpp:10-14). Driver call cost measured at 10-22 us per call (graph.hpp:29-31).
- QSA step buffer: step[0..3] = pos, n_kv, n_bid, width (qsa.hpp:157-161, kStepCount 4).
- Host hop: experts not resident are CPU rows read from mapped host memory after the pool raises a flag (peer_experts.hpp:6-10). This is one handoff per layer when a CPU expert is needed (derived).
- Slots: `"parallel": N` or `--batch N`, 2..8 by default, a window holds 8 rows (BATCHING.md:3-8, 36-45). Greedy batch rows are exact against solo decoding (BATCHING.md:95-103).
- Slot scheduling: admissions are one at a time, slots decode between prompt chunks at STRATA_BATCH_DECODE_SHARE 0.5 (BATCHING.md:77-82). A long prompt yields to a short one at a chunk boundary (BATCHING.md:83-86).

### 1.4 Speculative decoding
- Drafter: the model's MTP layer. One layer, Q8_0 projections, dense attention over cells it has seen, 512 routed experts in VRAM (mtp.hpp:14-19). Acceptance at steps 1 to 3 was 0.89, 0.86, 0.85 in the probe (mtp.hpp:4-6).
- Prompt lookup (suffix) drafter: up to 5 tokens when the reply repeats context (DETAILS.md:1546-1549).
- Verify: T tokens (last accepted plus T-1 drafts) through all 48 layers in one captured graph. Token t's argmax is what greedy decode gives, bit for bit (verify.hpp:1-20). Commit keeps the first n tokens and restores GDN state (verify.hpp:13-19, STATE paragraph).
- Lossless: greedy output equals solo output (BATCHING.md:97-103; DETAILS.md:1546-1549 "the output is the same").
- Sampled: exact-match acceptance by default. Rejection sampling (STRATA_SPEC_PROB) keeps the target distribution (spec_prob.hpp:1-22). The maintainers say neither coupled nor rejection drafting is faster "in a way that holds up" (DETAILS.md:1080).
- Average drafts per pass: 2.4 to 3.2 (DETAILS.md:1546-1547).

### 1.5 Prefill
- Chunks: 1,024 tokens since 0.1.30, down from 2,048 (prefill.cpp:137-139). Auto picks the largest chunk that keeps the ring full (DETAILS.md:1550-1552). Chunks of 8,192 are the printed default (DETAILS.md:1550).
- Streamed ring: at large chunks every non-resident expert of every layer streams through a fixed-order ring (prefill.cpp:101-103, 111-112). Ring size 384 slots for 8,192-token Q2_0 chunks, measured as 96 slots at 1,153 tok/s and 384 at 1,294 tok/s (prefill.cpp:193-196).
- Layer-wise: the next layer's experts stream while the current layer's attention runs (DETAILS.md:311-313).
- Fused int8 tensor-core MoE for prompts: mma.sync.m16n8k32 s8 (moe_fused.cu:2-18, 191-192). Maintainers' numbers: 4K 1,294 to 1,570, 32K 2,170 to 2,653, 128K 2,123 to 2,468 tok/s (DETAILS.md:22-26).
- CPU share for short chunks: STRATA_PREFILL_CPU_SHARE gives the CPU pool to chunks under 1,024 tokens. The source says it gave -20% to -35% at 512 and 1,000 tokens with the old limit (prefill.cpp:148-158).

### 1.6 Multi-GPU
- Layer split is pipeline parallelism. A token crosses cards once per window through pinned RAM, no NVLink and no P2P (MULTI_GPU.md:9-11). Helper stages stream without P2P through mapped host memory (MULTI_GPU.md:87-88). Card order: the faster card goes last under auto (MULTI_GPU.md:68).
- Batch groups: N slots in G groups flow through the GPUs as a pipeline. Measured in the doc: 4 x R9700 166 vs 86 tok/s, 2 GPUs 109 vs 78 (BATCHING.md:40). 8-client 4 x 16 GB IQ3_S total 360 tok/s (BATCHING.md:160-168).
- Two-window pipeline with `--pipeline-windows 2` (MULTI_GPU.md:200-210).
- P2P when available: prefill uses cudaMemcpyPeerAsync when P.p2p (prefill.cpp:3285, 3439, 3498, 3517). Peer access is enabled when both cards allow it (peer_experts.cpp:99-108).
- Second expert tier on another GPU, with results returned through pinned CPU rows (peer_experts.hpp:1-14; remote_experts.hpp:12-14).

### 1.7 Kernels, quant formats, 4-bit and FP4
- Hand-written CUDA in src/kernels/cuda: qsa_select.cu, native_mmvq.cu, iq_kernels.cu, s2_expert_grouped.cu, s_gemv.cu, kv_q4.cu, kv_q8.cu, qsa_prompt_attn.cu, qsa_decode_attn.cu, router_top10.cu, sampler.cu, verify_kernels.cu, shared_expert.cu, gdn.cu (file level).
- Formats named in the docs: Q2_0, IQ2_XS, IQ3_XXS, IQ3_S (DETAILS.md:17-20; BATCHING.md:161). Experts use IQ-family blocks, with ggml's i-quant CPU code as a reference (DETAILS.md:1537).
- 4-bit paths: q4_0 KV with rotation (kv_q4.hpp:24-30 block_q4_0 18 B). 4-bit weights: the IQ2 and IQ3 families are 2 to 3 bit.
- NVFP4 / MXFP4: found only as format labels (gguf_reader.hpp:108-110). No FP4 dequant kernel was found in src/kernels/cuda or src/core. Not found in source.

### 1.8 Windows
- Large pages: SeLockMemoryPrivilege is enabled with AdjustTokenPrivileges, then VirtualAlloc with MEM_LARGE_PAGES (pinned.cu:68-111). Linux uses MAP_HUGETLB 2 MB (pinned.cu:209-225). A new logon is needed after granting the right (DETAILS.md:510-515).
- Pinned registration: the 31.6 GiB arena is refused by cudaHostRegister on Windows, so the code raises the working set and VirtualLocks it (memory.hpp:1-5; expert_source.cpp:2230 SetProcessWorkingSetSize). cudaHostRegister with a cap note (pinned.cu:377-407).
- Expert file I/O: CreateFileW, CreateFileMapping, VirtualAlloc buffers (expert_source.cpp:830, 852, 1656, 3707). Unbuffered reads with FILE_FLAG_NO_BUFFERING | OVERLAPPED (expert_source.cpp:1466-1467), and NO_BUFFERING | SEQUENTIAL_SCAN in the batch reader (expert_source.cpp:3732-3733).
- Conversation files: CreateFileW (conversation_file.cpp:169-198).
- Thread pinning: Windows CPU Sets and SetThreadGroupAffinity (pool.hpp:117-129; pool_affinity_win.hpp:22). Host core placed last so GPU interrupts land on the workers (pool.hpp:85-89, reasoning given in the source).
- WDDM: command submission batching (graph.hpp:10-14); copy interrupts, which motivate batched copies (dma_batch.hpp:4-6). cudaMemcpyBatchAsync is CUDA 13+ only and default-off (dma_batch.hpp:1-12, 85).
- Other _WIN32 branches: mtp.cpp:43, 98, 120, 308; verify.cpp:6, 2152; weights.cpp:16, 80; device.cu:106 (HIP on Windows); device_main.cpp:12, 77; conversation_memory.cpp:9, 37; arch_defaults.cpp:47.

### 1.9 Licence and porting
- MIT (LICENSE:1-3, copyright Niko1221 and contributors). Contributions are described as MIT-compatible (dma_batch.hpp:4).
- The MIT notice must be kept. Strata does not ship model weights in the repo (AGENTS.md:3-6 names the model; weights are downloaded by setup).
- Porting: no copyleft. Third-party code, ggml, is noted in the repo (DETAILS.md "Credits") and was not traced.

---

## 2. FreeToken

### 2.1 Attention and KV
- Standard models allocate bf16 paged KV, with 2 bytes per element (aot_models.py:36 KV_CACHE_DTYPE_BYTES = 2).
- QSA sparse path: paged GQA K/V for 12 full-attention layers, plus a compressed index-key slab with one key per index_ratio group (qsa_pool.py:1-12; qsa_sparse.py docstring).
- Per-query flow: score complete visible blocks, take index_budget // index_ratio blocks, expand to token indices plus the open group's causal tail, attend only to those (qsa_sparse.py docstring, steps 1-6).
- Page size is pinned at 64 (qsa_sparse.py docstring, Addressing paragraph).
- Top-k: radix select, MSB-first, one program per row, histograms over fixed prefixes. Rows wider than one tile re-read the tile per pass. Wide rows split into CHUNK-wide slices, then a merge phase over the candidates. A 262,144-column row gets reduction levels (topk.py docstring, lines 1-20; the split plan derives from the buffer width).
- Scaling with depth: programs grow with width/CHUNK, then merge levels (topk.py docstring). Work per row is linear in columns (derived).
- Host or RAM KV tier: not found in source for the QSA path. hybrid_swa_pool.py:310, 334, 410 talks about a pinned absolute window; not traced further.
- Quantised KV for standard models: not found in source (aot_models.py:36 says every current model allocates bf16). DSV41 packed fp8/fp4 is referenced in attention/base.py:23.
- Bytes per position: determined only as bf16 K and V per element. Full per-position bytes need the model dims, which were not read.

### 2.2 MoE weights, routing, caching, eviction, host memory
- OffloadMoeCache (moe/offload_cache.py:101-135). Bank schema table per format (offload_cache.py:37-70): bf16, fp8_block (128x128), q4_0, nvfp4 (packed e2m1 with fp8-e4m3 per-16 scales), nvfp4_marlin, nvfp4_b12x, mxfp4_triton.
- Eviction: LRU. cache_policy default "lru" (offload_cache.py:110), policy id table (150), hybrid last-active step per expert (197), lru_stats (229), capped-fetch LRU for hybrid (859), active/missing counters (937).
- Decode modes (offload_cache.py:127-134): "gpu" streams misses over PCIe into the slot cache; "cpu" computes on the CPU; "hybrid" fetches a capped subset over PCIe and computes the rest on the CPU, then merges.
- Hybrid fetch fraction, bandwidth-matched: fetch the pcie_bw / cpu_bw fraction of each decode step's misses, so both sides finish together (engine.py:781-812 docstring 782-790; cache.hybrid_fetch_fraction at 806). Value = min(1, pcie / cpu) from a cached `ft bench bw` profile (bench_profile.py:156-190, return at 190).
- Auto backend: offload defaults to hybrid when CPU MoE bandwidth clears PCIe gather bandwidth by a threshold, default 2x (engine.py:1700-1712).
- Host banks: pin-after-fill (allocate lazily, fill, then cudaHostRegister). The source says registering a lazy mmap first costs ~137 GiB to ~47 s for DSV4 (host_banks.py:1-18, zero-fill note at 9-11). Register is portable and mapped (kernel/pinned.py:48-49).
- Parallel O_DIRECT reads of banks: host_banks.py:36 (4 KB block), 384-400 read_file_into. Disabled when os lacks O_DIRECT or preadv (expert_banks.py:27).
- Prefill double buffer: the whole layer is copied H2D behind the previous layer's GEMMs (layers/moe.py:358-395). Prefill hits gather device-side from the slot cache, only misses cross PCIe (offload_cache.py:112-116).

### 2.3 Decode loop, batching, launches, host hops
- CUDA graph capture per decode batch size: a list of [1, 2, 4, then steps of 8] up to a max (engine/graph.py:79-98; max is 256 or 160 by default, graph.py:88-92).
- Max running requests default 4 (engine/config.py:28 max_running_req = 4).
- CPU MoE decode: D2H of hidden and top-k ids into pinned memory, a host node enqueues to the CPU pool, a sync, then H2D of the output (cpu_executor.py:1-22). Per layer, two hops (derived from the docstring).
- Flag handshake: the GPU raises a mapped-pinned ready flag and the CPU coordinator polls it. The GPU side uses stream memory operations (cuStreamWriteValue64 / WaitValue64), so no SM-resident spin kernel (cpu_executor.py:33-45; cpu_moe_ext.cpp:578-583 comment). Where unsupported (Windows WDDM, vGPU, old drivers), it falls back to cudaLaunchHostFunc (cpu_executor.py:44-45, 225-231).
- Streams: not found in source (beyond the single decode stream the graph uses).

### 2.4 Speculative decoding
- Not found in source. The MTP head is dropped at weight load (models/qwen4_exp/weight.py:9 "Dropped: mtp.*"; line 89-90). The other "speculative" hits are comments or names (kernel/fla, kvcache/qsa_pool.py, models/deepseek_v41). No drafter, no verify window in engine, server or scheduler.
- The README's "bandwidth-adaptive" and "semantic anchor" claims were not matched in source: "anchor" appears in no kvcache file, "elastic" in no python file.

### 2.5 Prefill
- Whole-layer streaming with double buffer, as above (layers/moe.py:358-395). Prefill hits from the slot cache are gathered device-side (offload_cache.py:112-116).
- Chunk size and chunk loop: not traced.

### 2.6 Multi-GPU
- Tensor parallel with NCCL: linear layers call all_reduce after the shard matmul (layers/linear.py:152-153, 179-180). The distributed impl is abstract with all_reduce and all_gather (distributed/impl.py:1-25). NCCL bindings in kernel/pynccl.py and csrc/src/pynccl.cu.
- Experts split across GPUs, peer-to-peer copies, or pipeline split: not found in source.

### 2.7 Kernels and quant formats
- Borrowed ggml CUDA MoE and MMQ/MMVQ: csrc/gguf/mmq.cuh (881 lines), mmvq.cuh, moe.cuh, moe_vec.cuh, vecdotq.cuh (file level; fused_q4_0.py:1-6 says these are borrowed MoE kernels).
- Triton: kernel/triton/* including qsa/topk.py (topk.py:1-30), attention.py, minimax_m3_sparse.py, and FLA kernels (kernel/fla/*).
- Inline-dequant NVFP4 fused MoE: no bf16 copy of experts (moe/fused_nvfp4.py:1-6).
- MXFP4 gpt-oss split-K GEMV decode and grouped prefill (moe/fused_mxfp4.py:1-4).
- CPU MoE extension C++ with AVX-512 bf16 dot (cpu_moe_ext.cpp:120-170, dpbf16 at 168-170) and E2M1 with e8m0 scales (cpu_moe_ext.cpp:881, 907).
- PCIe copy rate written in source: ~31 GB/s measured H2D (fast_index_copy.py:183-184).
- Prefill FP4 and FP8: fp8_block 128x128 bank (offload_cache.py:43-45 schema comment).

### 2.8 Windows
- nvml.dll candidate search on nt (gpu_select.py:80-86).
- FLA / Triton: warns that FLA is not adapted for Windows (fla/utils.py:45-49).
- Executable suffix .exe (launch.py:927).
- Parallel O_DIRECT reader disabled without os.O_DIRECT (expert_banks.py:27). FTW checkpoint falls back to mmap (checkpoint/ftw.py:232).
- CPU affinity Linux only: CPU_MOE_HAS_AFFINITY is 1 only on __linux__ (cpu_moe_ext.cpp:34-41, 1545, 2049-2051).
- Stream memory ops: LoadLibrary("nvcuda.dll") on Windows (cpu_moe_ext.cpp:586-589) versus dlopen on Linux. Fallback on WDDM (cpu_executor.py:44-45).

### 2.9 Licence and porting
- Apache-2.0 (LICENSE:1-3). Apache-2.0 requires keeping notices and stating changes. Borrowed code (ggml, vLLM, SGLang, FlashInfer, FLA) is named in the README acknowledgement. Their licence headers in the borrowed files were not checked.

---

## 3. project-maya (GLM engine, plus ds4 and mm3)

Note on scope: the GLM path is src/core/glm_*.cu. Some files in src/core (graph.cpp, session.cpp, mtp.cpp) are Strata-lineage and are used by other engines. Where a file is shared, the text below says so.

### 3.1 Attention and KV
- GLM layers: linear-attention KDA layers and DSA full-attention layers (docs/GLM5-FLASH.md:75 and 98 section headings; glm_window.cu:11-12 "the KDA layers advance through all T tokens").
- DSA cache: a latent record per position. Row bytes are kv_lora x 2 (FP16) or lat8_rec_bytes(kv_lora) for the INT8 option (glm_model.cu:889). kv_lora for GLM was not read, so the bytes per position are not determined.
- INT8 latent: int8 codes per position and an FP16 scale per 32 (glm_lat8.cuh:1-10). Cost: the source says INT8 conversion adds ~+20% prompt attention on a V100 at 8K (glm_lat8.cuh:6), and gives 3.42 s to 3.69 s at 8K (glm_lat8.cuh:52-53). This is a cost, not a gain.
- KV host arena: cudaHostAlloc Mapped|Portable, with a device pointer (glm_model.cu:902-905). KV streaming setting: SETTINGS.md:145.
- DSA top-pool select: 4-pass radix over pool scores, then ordered collection, then bitonic sort of up to 1,024 winners. Cost is O(n_vis) per layer-token, replacing an O(n_vis^2) rank loop (dsa_topk.cuh:1-12, the 56M-comparison note at 30k tokens).
- Pooled indexer key built when its pool's last position is processed; queries read completed pools (glm_window.cu:12-16).

### 3.2 MoE weights, routing, caching, eviction, host memory
- Three tiers: VRAM slots per layer, pinned RAM tier, SSD shards (glm_fast_path.cu:1-19 header; README.md:21-24).
- VRAM tier: an LFU table with counts kept by a per-device service thread. Victims come only from the requesting layer's own slot partition, so no kernel reads a slot being overwritten (glm_fast_path.cu:11-19).
- Miss path: the device spins in a one-block wait kernel while the service thread preads the missing experts into pinned staging in parallel, then DMAs them into the victim slots on a copy stream, and answers through host-mapped memory (glm_fast_path.cu:11-16).
- SSD reads: O_DIRECT through an aligned per-thread bounce buffer when the shard has a direct fd, buffered pread otherwise, mapping as last resort (glm_fast_path.cu:556-592; open at glm_model.cu:2797-2799; MAYA_EXPERT_DIRECT switch expert_source.cpp:1664-1673).
- RAM tier: mmap + mbind(MPOL_INTERLEAVE) + transparent huge pages, then cudaHostRegister (glm_fast_path.cu:340-346, 362-367, 389). Measured in the source: CPU lane per expert 216 us node-local vs 152 us interleaved (2-socket Xeon, Q3_K, 44 threads, glm_fast_path.cu:343-346). 0.73 ms vs 0.86 ms per expert, about 30% tok/s on a 2-socket Xeon with one V100, from node placement of the RAM tier (glm_fast_path.cu:412-416, citing #56). 4 KB pages make the CPU lane 6-8% slower than huge pages (glm_fast_path.cu:366, 391).
- CPU lane: experts the GPU does not hold are computed on the CPU (glm_fast_path.cu:343-346). Multi-token CPU expert kernels: an expert shared by several tokens in a window is decoded once for up to 8 tokens, bit-identical to ggml's dots (SETTINGS.md:141). Measured: 455 to 333 us for 2 tokens, 889 to 434 us for 4, 1,794 to 864 us for 8 (Maya-L on a Xeon 6152, 40 threads; SETTINGS.md:141). Formats: IQ2_XXS/XS/S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K.
- Eviction: LFU, with counts kept per device (glm_fast_path.cu:11-12). Contrast: Strata never evicts (expert_cache.hpp:143) and FreeToken uses LRU (offload_cache.py:110).
- Trunk keep (changes answers): experts missing from VRAM are left out from route rank n on (SETTINGS.md:120).

### 3.3 Decode loop, batching, launches, host hops
- About 11 fused launches per layer, on a private non-blocking stream per device, with no host synchronisation inside a token except on a miss (glm_fast_path.cu:3-6).
- Routes are published to a host-mapped ring, and a per-device service thread reads them (glm_fast_path.cu:7-12).
- CUDA graphs: not found in the GLM fast path (no cudaGraphLaunch in glm_fast_path.cu). Graph calls exist in Strata-lineage files used by other engines (core/graph.cpp:49-78, core/session.cpp:12 hits, core/mtp.cpp:566-1203). Which engine uses them was not traced.
- Several requests: up to 8 answered together (README.md:32-34). Pipelined multi-sequence decode with one pinned hop slot per sequence (glm_multi.cu:1-19; STRATA_GLM_SEQS).
- Idle gate: idle service threads sleep and are woken by request input (idle_gate.hpp:1-12). This is a power measure, not a speed lever.

### 3.4 Speculative decoding
- DFlash2 drafter: a block of mask rows at consecutive positions, per-layer ring of context keys, non-causal attention over the ring and the block, then a greedy walk that picks the drafts (glm_dflash.cu:1-25, header).
- Verify window: T tokens in one pass; each token's pick equals what token-at-a-time decode produces. The KDA state is replayed on commit (glm_window.cu:1-16).
- MTP block: a NextN block drafts up to n tokens, then the trunk verifies (glm_mtp.cu:3-7). Not used with --parallel or a DFlash2 drafter (SETTINGS.md:119).
- Lossless: "decoding with and without DFlash2 gave the same text on three prompts of 384 tokens, twice each" (SETTINGS.md:621-622).
- Acceptance: 87% and 91% of drafts accepted in the speed calibration (SETTINGS.md:620-621).
- Claimed gains (the project's own docs, runs "back to back"): Maya-L, nine GPUs, DFlash2 61.4 vs MTP 42.6 tok/s, +44% (SETTINGS.md:599); 3090 DFlash2 18.8 (+19%) (SETTINGS.md:606); 3090 + 5060 Ti 22.1 (+12%) (SETTINGS.md:608); 30.5 vs 29.8, +9% on one set of prompts (SETTINGS.md:616).
- MTP block on one GPU for Strix / Gorgon Halo APUs: 256-token answers +44-50% short, +26-27% after 3-8K prompts, same answers (SETTINGS.md:119).
- Prompt lookup: maya-ds4 suffix draft, up to 3 (SETTINGS.md:743).

### 3.5 Prefill
- Chunked through layers. Projections are FP16 GEMMs via cuBLAS on tensor cores. Routed experts are grouped by expert: resident ones are multiplied where they lie (MMQ over the layer's partition), others come from pinned RAM or disk into a ring of staging groups on the copy stream (glm_prefill.cu:1-17).
- Chunk split on multi-GPU: n chunks give each part n/(n+parts-1) of the call, e.g. 67% for two parts with two chunks, 75% for three parts with three chunks (prefill_chunks.hpp:1-12).
- Prompt read token by token for A/B: STRATA_GLM_NO_PREFILL=1 in the source (glm_prefill.cu:18); SETTINGS.md:621 documents it as MAYA_GLM_NO_PREFILL.
- Prompt speed in README (user-reported): 2,605 tok/s on 2 x RTX 5090 + RTX 4090 at 8K (README.md:92), 2,099 on 2 x H100 (README.md:93).

### 3.6 Multi-GPU
- Layer split: residual crosses between cards through a pinned hop slot per token, ordered by an event (glm_multi.cu:9-10).
- Pipelined window across cards with three or more GPUs (SETTINGS.md:163), and DFlash2 uses the batched window on two (SETTINGS.md:163).
- P2P: the prefill path uses cudaMemcpyPeerAsync when peer access is enabled (glm_prefill.cu:3604; enablement and cudaMemcpyPeer at glm_prefill.cu:4326-4358).
- Tensor-parallel groups for DS4 and MM3 (SETTINGS.md:188, 497, 504). Internals not traced.
- CPU lane shared across cards (SETTINGS.md:66).

### 3.7 Kernels and quant formats
- Dot products are llama.cpp's vecdotq (ggml), transcribed in glm_fast.cu (glm_fast.cu:1-12). Batched twins in glm_batch.cu (glm_batch.cu:1-10).
- EXL3 kernels for EXL3 models (kernels/cuda/exl3.cu 3,354 lines, kernels/cpu/exl3_cpu.cpp). Format not traced.
- CPU expert formats: as in SETTINGS.md:141.
- ds4 engine (DeepSeek): E2M1 and FP8 round-trip quantisation of rows per group (src/ds4/ds4_kernels.cu:136 e2m1_rt; 236-246 usage with format codes 1 = fp8, 2 = e2m1). Purpose in the model not traced.
- NVFP4 / MXFP4 for the GLM path: not found in src/core or src/kernels (grep returned none for the GLM path).

### 3.8 Windows
- Pinned tier on Windows: SeLockMemoryPrivilege enable and MEM_LARGE_PAGES (pinned.cu:40-62).
- Windows expert reads: CreateFileMappingA on the shard, then FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS (glm_model.cu:2744-2771).
- Windows NUMA: VirtualAllocExNuma cannot place a range larger than a node. Windows pinned tier therefore gets no node placement (glm_fast_path.cu:417-419). GetNumaHighestNodeNumber is used for NUMA detection on Windows (glm_fast_path.cu:1939-1943).
- POSIX pthread affinity excluded on Windows (glm_fast_state.hpp:54, 110).
- Platform guards: glm_fast_path.cu:54, 81, 410, 476, 559, 1607, 1750, 1939, 2990, 4362, 4377, 4406.
- Page file and WSL notes: docs/WINDOWS.md:47-56 (page file size; pinned memory and GPU spill), 67-68 (not WSL2; WSL2 pins about 1 GB).
- Windows support is labelled experimental in README.md:4.

### 3.9 Licence and porting
- MIT (LICENSE:1-3). ggml under third_party is MIT (glm_fast.cu:4-5 cites third_party/ggml/LICENSE).
- Model weights are not MIT in all cases: MiniMax Community License (LICENSE.minimax-m31), DeepSeek (LICENSE.deepseek-v41), Qwen Community (LICENSE.qwen-community-1.0). README.md:53 lists GLM-5.3-Flash as zai-org MIT.
- Porting: code under MIT with the notice kept. Model weights carry their own terms, and those are not the code's terms.

---

## 4. SUPER LEVER table (all three engines)

Gains: "not stated" means no gain figure appears in the source. Source-stated numbers are quoted with who states them. Effort is small, medium or large, with the reason.

| Lever | Engine | File:line | What it does | Why it is fast | Claimed gain and who claims it | Depends on | Licence | Porting effort |
|---|---|---|---|---|---|---|---|---|
| L01 Host expert arena, mapped and pinned, CPU and GPU read one copy | Strata | expert_source.cpp:2408-2409, 2503, 2542; DETAILS.md:1536-1537 | One host copy serves CPU compute and device reads | No copy per use | not stated | UVA/mapped memory; Windows registration limits (memory.hpp:1-5) | MIT | medium: Windows registration needs the working-set and VirtualLock path |
| L02 Static VRAM expert tier, heat-ranked, never evicts | Strata | expert_cache.hpp:4-5, 58, 143 | Keeps hottest experts resident; misses to CPU | Avoids CPU reads for resident experts | 663.6 MB/token at 40 GB/s = 16.2 ms of ~53 ms (source's measurement); slots 1,000 to 1,678 on an 8 GB card (DETAILS.md:146-148, maintainers) | Profile file; VRAM | MIT | medium: profile generation tool needed |
| L03 Expert trim of stage weights | Strata | BATCHING.md:41, 173-174 | Each GPU loads only its layers' dense weights | Frees VRAM for experts | VRAM expert share 76-85% to 84-100% per card (BATCHING.md:173-174, maintainers) | Explicit layer split | MIT | small: a flag and a loader change |
| L04 PCIe share of misses computed on GPU | Strata | verify.cpp:1464-1465; expert_source.hpp:413 | Some misses are streamed and run on GPU | Splits miss work between PCIe and CPU | not stated; source says it makes outputs non-deterministic unless set to 0 (DETAILS.md:107-111) | pcie_frac probing | MIT | small |
| L05 Foresight swap slots | Strata | foresight_swap.hpp:1-20 | Spare VRAM slots refilled with just-missed experts on a copy stream | Converts misses into GPU hits | not stated | STRATA_FS_SLOTS; copy stream | MIT | medium: cross-window slot safety rule |
| L06 Peer-GPU expert tier with mapped staging | Strata | peer_experts.hpp:1-14; peer_experts.cpp:99-108 | Second card holds experts, results via mapped host rows | Extra VRAM for experts | not stated | Two CUDA cards; peer access | MIT | large: multi-card, WDDM, identical kernels |
| L07 Per-layer CUDA graph with device step state | Strata | session.cpp:228-304; graph.hpp:10-20; qsa.hpp:157-161 | Graph per layer; per-token values read from device buffers | Fewer driver submissions | Driver call cost 10-22 us measured (graph.hpp:29-31, maintainers); total gain not stated | Device step buffer discipline | MIT | medium: any per-token argument baked into a graph gives silent stale results |
| L08 Lossless verify window (T tokens, one pass) | Strata | verify.hpp:1-20; DETAILS.md:1546-1549; BATCHING.md:97-103 | One pass checks drafts, keeps exact greedy output | Dense weights read once for T tokens | 2.4-3.2 tokens per pass (DETAILS.md:1546-1547); prompt lookup code edits +6-11% (DETAILS.md:1548-1549) (maintainers) | MTP head or prompt lookup; graph capture | MIT | large: GDN state replay and KV commit logic |
| L09 Rejection-sampling speculation | Strata | spec_prob.hpp:1-22; DETAILS.md:1080 | Exact distribution with drafts | Keeps sampled outputs distributed as target | Maintainers say not faster in a way that holds up (DETAILS.md:1080) | STRATA_SPEC_PROB | MIT | small (not recommended for speed) |
| L10 QSA radix block top-k and identity fast path | Strata | qsa_select.cu:58-105, 69-72; DETAILS.md:22-29 | Radix select over blocks, weighted by cell count | Selection over blocks not cells, linear in blocks | Decode Q2_0 at 4K 89 to 93.5 tok/s, at 128K 64.5 to 76.4 on RTX 50 clusters (DETAILS.md:24-29, maintainers) | sm_90+ cluster variant for the top speed | MIT | medium: correctness of tie-breaking |
| L11 Tensor-core block scorer, 3xTF32 | Strata | qsa_select.cu:157-282 | Block scores as one GEMM per tile | Tensor cores for scores | not stated | sm_80+ | MIT | medium: FP32-level accuracy, not bitwise |
| L12 WMMA block scorer for gfx12 / gfx11 | Strata | qsa_select.cu:285-441 | Same GEMM on AMD WMMA | Matrix units on RDNA | not stated | AMD gfx11 / gfx12 | MIT | large: separate fragment layouts |
| L13 Fused int8 tensor-core prompt MoE | Strata | moe_fused.cu:2-18, 191-192; DETAILS.md:22-26 | int8 mma.sync on routed experts for prompts | Int8 tensor cores | 4K 1,294 to 1,570; 32K 2,170 to 2,653; 128K 2,123 to 2,468 tok/s, +16-22% (DETAILS.md:22-26, maintainers, 0.1.36) | RTX 30 and newer | MIT | medium: kernel plus grouping |
| L14 KV streaming to pinned host, resident window in VRAM | Strata | kv_stream.hpp:3-5; DETAILS.md:78-83 | KV in pinned RAM, attention's window in VRAM | More VRAM for experts | 262K Q2_0 50.9 to 62.6 tok/s, 1,589 to 3,872 experts in VRAM; about +6% at 128K (DETAILS.md:78-81, maintainers) | Mapped host memory | MIT | medium: page layout and commit |
| L15 Compressed KV (int8 or q4_0 with rotation) | Strata | kv_q8.hpp:22-26; kv_q4.hpp:3-5, 36-37; DETAILS.md:85-94 | Smaller KV cells | Less memory traffic and more VRAM | K8V4 99 vs 85 tok/s, Coder, RTX 3090, 198K (DETAILS.md:90-93); 4-bit KV perplexity +8-12% cost (DETAILS.md:85-88) (maintainers) | Format choice | MIT | small to medium |
| L16 Batched slots with pipelined layer groups | Strata | BATCHING.md:36-41, 160-168 | N conversations in one window; groups pipeline across GPUs | One weight read serves many rows | 4 x R9700: 166 vs 86 tok/s; 2 GPUs 109 vs 78 (BATCHING.md:40); 8 requests 360 tok/s on 4 x 16 GB (BATCHING.md:168) (maintainers) | Per-slot sessions; VRAM | MIT | large: per-slot state, admission, pipeline |
| L17 Batched H2D copies | Strata | dma_batch.hpp:1-12, 85 | One submission for many pinned copies | Fewer WDDM interrupts | not stated; default off (dma_batch.hpp:1-12) | CUDA 13+ | MIT | small |
| L18 Expert streaming ring for prompts | Strata | prefill.cpp:101-112, 193-196 | Fixed-order ring streams every non-resident expert per chunk | Copy engine stays busy | 384 slots 1,294 vs 96 slots 1,153 tok/s (prefill.cpp:193-196, maintainers) | 8,192-token chunks | MIT | medium |
| L19 Prefill CPU share for short chunks | Strata | prefill.cpp:148-158 | CPU pool takes short chunks | Uses idle CPU | Source reports -20% to -35% at 512 and 1,000 tokens under the old limit (prefill.cpp:158); negative | STRATA_PREFILL_CPU_SHARE | MIT | small (keep off) |
| L20 Windows large pages for pinned arena | Strata | pinned.cu:68-111; DETAILS.md:510-515 | MEM_LARGE_PAGES with SeLockMemoryPrivilege | Fewer TLB misses on the pinned arena | not stated | Privilege granted and new logon | MIT | medium: privilege handling and logon requirement |
| L21 Host core last, workers first (Windows) | Strata | pool.hpp:85-89; pool.hpp:117-129; pool_affinity_win.hpp:22 | Host thread on last core; GPU interrupts land on workers | Stops GPU interrupts hitting the spinning host | not stated (rationale in source) | Windows CPU Sets | MIT | small |
| L22 Unbuffered expert reads on Windows | Strata | expert_source.cpp:1466-1467, 3707-3733 | FILE_FLAG_NO_BUFFERING with aligned windows | No page-cache copy | not stated | 4 KB aligned windows | MIT | medium |
| L23 Pipelined layer split with pinned hop | Strata | MULTI_GPU.md:9-11; prefill.cpp:3285 | One hop per window, no P2P needed | Cards work on different tokens | 2 GPUs 109 vs 78 tok/s with groups (BATCHING.md:40, maintainers) | Layer split | MIT | medium |
| L24 Bandwidth-matched hybrid fetch fraction | FreeToken | engine.py:781-812; bench_profile.py:156-190 | Fetch pcie_bw / cpu_bw of misses over PCIe, rest on CPU | Both sides finish together | not stated | `ft bench bw` profile | Apache-2.0 | small (formula), medium (profile) |
| L25 Global LRU expert slot cache with device stats | FreeToken | offload_cache.py:110, 150, 197, 229, 859, 937 | LRU slots; counts on device | Hits avoid PCIe | not stated | Device counters | Apache-2.0 | small |
| L26 Whole-layer double-buffered prefill streaming | FreeToken | layers/moe.py:358-395; offload_cache.py:112-116 | Next layer's H2D copy behind current GEMMs; resident hits gathered device-side | Overlap copy and compute | not stated | Slot cache larger than 2 x experts | Apache-2.0 | medium |
| L27 Flag-based CPU MoE coordinator (memops) | FreeToken | cpu_executor.py:1-22, 33-45, 225-231; cpu_moe_ext.cpp:578-600 | Mapped flags; GPU stream memops; no host-func round trip | Removes callback latency | Source comment: host-func path costs 30-50 us per call, ~6 ms per step on 75 layers (cpu_executor.py:33-34, maintainers; not measured here) | Linux driver memops; WDDM falls back | Apache-2.0 | medium |
| L28 AVX-512 bf16 dot in CPU MoE | FreeToken | cpu_moe_ext.cpp:120-170 | dpbf16 dot products | Vector width | not stated | AVX-512 BF16 CPU | Apache-2.0 | small |
| L29 Pin-after-fill bank registration and parallel O_DIRECT reads | FreeToken | host_banks.py:1-18, 36, 384-400 | Fill lazy mmap then register; many preadv readers | Skips a zero-fill pass; scales SSD queue depth | Source: zero-fill pass ~137 GiB to ~47 s for DSV4 (host_banks.py:9-11, maintainers) | Linux O_DIRECT (expert_banks.py:27) | Apache-2.0 | medium: no Windows path |
| L30 Inline-dequant NVFP4 fused MoE | FreeToken | moe/fused_nvfp4.py:1-6; offload_cache.py:52-62 | Dequant inside K-loop; no bf16 expert copy | Fewer bytes read | not stated | NVFP4 checkpoint; Triton | Apache-2.0 | large |
| L31 MXFP4 split-K GEMV decode | FreeToken | moe/fused_mxfp4.py:1-4 | Transposed split-K GEMV | Decode bandwidth | not stated | gpt-oss MXFP4 | Apache-2.0 | medium |
| L32 Radix top-k split and merge for wide rows | FreeToken | kernel/triton/qsa/topk.py:1-30 | Phase 1 per-slice top-k; phase 2 merge; multi-level for 262K | No single CTA over tens of thousands | not stated | Triton; fixed graph width | Apache-2.0 | medium |
| L33 Compressed index slab, one key per group | FreeToken | kvcache/qsa_pool.py:1-12; attention/qsa_sparse.py docstring | One key per index_ratio tokens; shares paging | Fewer scored keys | not stated | page_size divisible by ratio | Apache-2.0 | medium |
| L34 CUDA graph capture per decode batch size | FreeToken | engine/graph.py:79-98 | Captured graphs for sizes 1, 2, 4, 8, ... | Fewer launches | not stated | Static buffers | Apache-2.0 | small |
| L35 Auto backend pick from cached bandwidth benchmark | FreeToken | engine.py:1700-1712 | Hybrid if CPU MoE bandwidth beats PCIe by 2x | Picks the faster split per machine | not stated; threshold default 2x (source) | Bench profile | Apache-2.0 | small |
| L36 Tensor-parallel all_reduce via NCCL | FreeToken | layers/linear.py:152-153, 179-180; kernel/pynccl.py | Shard matmuls plus all_reduce | Parallel matmul across GPUs | not stated | NCCL | Apache-2.0 | medium |
| L37 Hot-expert LFU tier with per-layer victims and host-mapped route ring | project-maya | glm_fast_path.cu:1-19 | Device LFU; victims inside the layer's partition; route ring | No host sync per token unless a miss | not stated in source; README user numbers for whole engine: 148.6 tok/s on 2 x 5090 + 4090 (README.md:92, user-reported) | Pinned mapped ring | MIT | large |
| L38 Three-tier experts VRAM, pinned RAM, SSD | project-maya | glm_fast_path.cu:556-592; glm_model.cu:2797-2799; expert_source.cpp:1664-1673 | RAM tier and SSD streaming with O_DIRECT | Holds models bigger than VRAM | not stated | O_DIRECT (Linux); unbuffered (Windows, glm_model.cu:2744-2771) | MIT | medium |
| L39 NUMA-interleaved pinned RAM tier | project-maya | glm_fast_path.cu:340-346, 362-367, 412-416 | mbind interleave, huge pages, register after fault-in | Balanced memory controllers | 216 vs 152 us per expert node-local vs interleaved; 0.73 vs 0.86 ms with ~30% tok/s on a 2-socket Xeon with a V100 (glm_fast_path.cu:343-346, 412-416, maintainers, citing #56) | Linux NUMA | MIT | medium: no Windows equivalent (glm_fast_path.cu:417-419) |
| L40 Multi-token CPU expert kernels (decode each row once for up to 8 tokens) | project-maya | SETTINGS.md:141 | Shared expert rows reused across tokens | Row decoded once | 455 to 333 us (2 tokens), 889 to 434 (4), 1,794 to 864 (8) on Maya-L, Xeon 6152 (SETTINGS.md:141, maintainers) | IQ/Q-K formats; AVX2 or AVX-512 | MIT | medium: bit-identity with ggml |
| L41 DFlash2 block drafter with lossless verify | project-maya | glm_dflash.cu:1-25; glm_window.cu:1-16; SETTINGS.md:599-622 | Block drafting, greedy walk, one-pass verify | Many tokens per trunk pass | +44% (Maya-L, nine GPUs), +19%, +12%, +9% (SETTINGS.md:599, 606, 608, 616, maintainers, back-to-back runs) | Drafter weights; GPU count | MIT | large |
| L42 MTP block single-GPU decode on APUs | project-maya | SETTINGS.md:119 | Draft block on the one GPU | Latency reduction on whole-model GPU | +44-50% short answers, +26-27% after long prompts on Radeon 8065S, Maya-S (SETTINGS.md:119, maintainers) | Whole model in one GPU; not with DFlash2 | MIT | small (flag) |
| L43 Pipelined verify window and multi-sequence decode across cards | project-maya | glm_multi.cu:9-19; SETTINGS.md:163 | Cards work on consecutive tokens or sequences | Parallel cards | not stated | Three or more GPUs | MIT | large |
| L44 Chunked prompt split across parts | project-maya | prefill_chunks.hpp:1-12 | n chunks per call on a split | Parts overlap | Fraction n/(n+parts-1): 67% two parts, 75% three, 80% four (prefill_chunks.hpp:1-12, source arithmetic) | Layer split | MIT | small |
| L45 DSA radix top-pool select, O(n_vis) | project-maya | dsa_topk.cuh:1-12 | Radix select then ordered collect, not rank loop | Removes O(n^2) | 56M comparisons per DSA layer per token at 30k tokens for the old loop (dsa_topk.cuh:1-12, maintainers) | CUDA block 1024 | MIT | small |
| L46 INT8 latent KV with FP16 scale per 32 | project-maya | glm_model.cu:889; glm_lat8.cuh:1-10, 52-53 | Half-size latent records | Less memory traffic | Cost: +20% prompt attention on V100 at 8K (glm_lat8.cuh:6); saving not stated | STRATA_GLM_KV_INT8 | MIT | medium |
| L47 Batched prompt path with FP16 GEMMs and expert staging ring | project-maya | glm_prefill.cu:1-17 | Tensor-core GEMMs; resident experts via MMQ; staging ring | Weights read once per chunk | Prompt tok/s user-reported 2,605 (README.md:92) | cuBLAS; FP16 scratch | MIT | large |
| L48 ds4 E2M1 / FP8 row quantisation (DeepSeek engine) | project-maya | src/ds4/ds4_kernels.cu:136, 236-246 | Per-group quant-dequant with E2M1 or FP8 | Emulates model's own format | not stated; purpose not traced | ds4 engine | MIT | large |

---

## 5. Topics that could not be determined

Strata (all nine topics determined; gaps noted):
- 1 Attention and KV: determined. Exact fp16 bytes per cell is derived, not read. Q2_0 format definition not traced.
- 2 MoE: determined. Routing function (router_top10.cu) not read in full.
- 3 Decode loop: determined. Stream count inside the graph not traced.
- 4 Speculative: determined. spec/controller.cpp and draft_policy.cpp not read.
- 5 Prefill: determined for chunks and ring. Exact layer-split prefill scheduling not read beyond the P2P call sites.
- 6 Multi-GPU: determined.
- 7 Kernels: determined at file level. NVFP4/MXFP4 kernels: not found in source.
- 8 Windows: determined. _WIN32 branches in mtp.cpp, verify.cpp and weights.cpp listed by line but not read in detail.
- 9 Licence: determined. ggml and third-party licence files under third_party/ not read.

FreeToken:
- 1 KV and attention: partly determined. KV VRAM-to-RAM tier: not found in source for the QSA path. Quantised KV for standard models: not found. Per-position bytes: not determined (model dims not read).
- 2 MoE: determined for cache, policy and hybrid split. Routing function (router, topk_ids generation) not read.
- 3 Decode loop: partly determined. Batching scheduler (scheduler/scheduler.py, 962 lines) not read. Stream count: not found in source.
- 4 Speculative decoding: NOT FOUND in source (MTP head dropped at load; no drafter or verify path in engine, server or scheduler).
- 5 Prefill: partly determined. Chunk size and chunk loop not traced.
- 6 Multi-GPU: partly determined. Tensor parallel with NCCL found. Expert split across GPUs, P2P copies, and pipeline split: not found in source.
- 7 Kernels: determined at family level. Per-kernel list not exhaustive.
- 8 Windows: determined.
- 9 Licence: determined (Apache-2.0). Licence headers of borrowed ggml, vLLM, SGLang, FlashInfer and FLA code: not checked.

project-maya:
- 1 KV and attention: determined in structure. Bytes per position for GLM not determined (kv_lora value not read). fp8 and fp4 for GLM KV: not found in the GLM path.
- 2 MoE: determined for the GLM path. Router gate and top-k selection: not read in full.
- 3 Decode loop: determined for the GLM fast path. The GLM fast path has no CUDA graph launch (not found). Graph calls exist in Strata-lineage files used by other engines; which engine uses them was not traced.
- 4 Speculative decoding: determined for DFlash2 and MTP. The acceptance thresholds and cumulative cut in SETTINGS.md (spec_min_p, spec_cum) are documented, not traced in code.
- 5 Prefill: determined for the GLM path. Chunk length default (--prefill) not traced.
- 6 Multi-GPU: determined for the layer split and pipelined window. Tensor-parallel internals (DS4 and MM3) not traced.
- 7 Kernels: determined at family level. NVFP4 and MXFP4 for GLM: not found. EXL3 kernel format: not traced.
- 8 Windows: determined.
- 9 Licence: determined for code (MIT). Model weight licences are separate and were not checked against the weights themselves.

---

## 6. Notes for the atlas owner

- Speed numbers in the three repos are either maintainers' runs on named hardware (Strata DETAILS.md and BATCHING.md, Maya docs/SETTINGS.md) or user-reported runs (Maya README.md:82-120). The atlas should keep those labels.
- FreeToken's README makes claims (semantic anchors, elastic VRAM re-allocation, bandwidth-adaptive execution) that this read did not find in source. They are not in the table.
- Cross-engine contrasts found in source: eviction is never (Strata, expert_cache.hpp:143), LRU (FreeToken, offload_cache.py:110), LFU (Maya, glm_fast_path.cu:11-12). Top-k is radix in all three.
- The Maya GLM fast path is the engine that FAIE-GLM is served by (per the memory index). Its levers L37-L47 are the ones relevant to that comparison.
- Any porting decision should start from the licence rows: MIT (Strata, Maya) and Apache-2.0 (FreeToken), with third-party notices kept.

Files read in this session, for audit:
- Strata: docs/BATCHING.md (all), docs/DETAILS.md (1-150, 1528-1568 and grep), docs/MULTI_GPU.md (grep), include/strata/kernels/qsa_select.hpp, src/kernels/cuda/qsa_select.cu (1-525), include/strata/kernels/qsa.hpp (1-60, 95-140), include/strata/kernels/kv_q8.hpp, kv_q4.hpp, kv_stream.hpp (grep), include/strata/core/pinned.hpp, memory.hpp, expert_cache.hpp, expert_source.hpp, graph.hpp, session.hpp, verify.hpp, mtp.hpp, dma_batch.hpp, peer_experts.hpp, remote_experts.hpp, layer.hpp, foresight_swap.hpp, exchange_storage.hpp, spec_prob.hpp, include/strata/kernels/cpu/pool.hpp (grep and lines), src/core/*.cpp (grep), src/prefill/prefill.cpp (grep), src/kernels/cuda/* (listing only).
- FreeToken: README.md (1-80), docs listing, benchmarks/README.md, python/freetoken/moe/offload_cache.py (1-135), cpu_executor.py (1-50), host_banks.py (1-40), fused_*.py headers, engine/engine.py (780-812, 1700-1712), bench_profile.py (grep), layers/moe.py (355-420), kvcache/qsa_pool.py (1-25), attention/qsa_sparse.py (1-25), kernel/triton/qsa/topk.py (1-30), kernel/csrc/cpu_moe/cpu_moe_ext.cpp (grep and 30-42, 580-600), models/qwen4_exp/weight.py (grep), engine/graph.py (grep), layers/linear.py (grep), distributed/impl.py (1-25), gpu_select.py, fla/utils.py, launch.py, checkpoint/ftw.py (grep), kernel/pinned.py (grep).
- project-maya: README.md (1-60, 82-188 table), docs/GLM5-FLASH.md (headings), docs/SETTINGS.md (lines 59-66, 119-163, 586-630 and grep), docs/WINDOWS.md (grep and 47-68), src/core/glm_fast_path.cu (1-45 and selected lines), glm_window.cu (1-45), glm_dflash.cu (1-45), glm_prefill.cu (1-45), glm_multi.cu (1-25), glm_mtp.cu (1-7), glm_model.cu (grep, 2744-2800), glm_fast_state.hpp (grep), src/kernels/cuda/glm_fast.cu (1-45), glm_batch.cu (1-45), dsa_topk.cuh (1-30), glm_lat8.cuh (1-12 and grep), prefill_chunks.hpp (1-20), idle_gate.hpp (1-12), ds4_kernels.cu (236-246), pinned.cu (grep).

Output file: E:\ABU\FAIE2\research\engines\E_source_levers.md
