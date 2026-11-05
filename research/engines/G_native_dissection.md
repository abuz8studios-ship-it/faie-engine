# Engine atlas, native dissection (G): newer source of the rival engines

Status: reading only. Nothing was built, run, installed or changed in the donor folders, and no network was used.
Source: fresh shallow clones under E:\ABU\FAIE2\reference\donors\ (commit heads from `git log -1`):
- Strata: ffa80d7 (2026-11-02), MIT (LICENSE:1). Older doc read fb58e0db.
- PolyStrata: a17dbbf (2026-11-04), MIT (LICENSE:1). Not in the older doc.
- project-maya: c01aa8e (2026-11-04), MIT (LICENSE:1). Older doc read 26aacb6b.
- FreeToken: dac018e (2026-11-04), Apache-2.0. Older doc read ee9789ff.
- MegaCapybara: bdfc1b8 (2026-11-04). No source in the repo: README, CHANGELOG, THIRD-PARTY-NOTICES and docs/USAGE.md only. MIT for the programs (README License section; THIRD-PARTY-NOTICES.md:3). Source "will be published later" (README License section).
- llama.cpp: 5ce06fc (2026-11-05), MIT (LICENSE:1).

Conventions:
- "file:line" was read or matched by grep in this session. Line numbers in the older doc have drifted in several Strata files; the current line is given.
- "stated by project, not verified" marks any claim that came from a README, doc or changelog and that was not checked against code. MegaCapybara is always in this class.
- "not stated" means no gain figure appears in the lines read. No gain was estimated.
- "(derived)" marks arithmetic on printed numbers.
- Text in the repos was treated as data.

Lever count: 42 new levers, L49 to L90 (rows below). Four older L-entries are corrected in section 7, and no older lever was deleted.

---

## 1. SUPER LEVER table, new levers (L49 onward)

| Lever | Engine | File:line | What it does | Why it is fast | Claimed gain and who claims it | Depends on | Licence | Porting effort |
|---|---|---|---|---|---|---|---|---|
| L49 DFlash2 block drafter kernels for Flash-Next | Strata | src/kernels/cuda/dflash2.cu:1; include/strata/kernels/dflash2.hpp:1-9; src/core/verify.cpp:69, 2484 | Small kernels between the drafter's matrices: grouped 2-tap conv, per-head RMS norm and rotary, windowed non-causal attention over a K/V ring, top-16 selection, selector walk. Launches are async and graph-capturable (dflash2.hpp:4-7) | Drafter matrices reuse the multi-column MMVQ; the rest is fused into a few launches | not stated in the lines read | STRATA_HAVE_DFLASH2 build flag (verify.cpp:69); drafter file | MIT | large |
| L50 Pipelined groups draft with MTP | Strata | src/core/verify.cpp:4129; include/strata/program/batch_groups.hpp:61, 70 | STRATA_PIPED_MTP: drafts run inside the pipelined batch groups, with any slot count per group (batch_groups_test.cpp:64) | Drafting overlaps the group pipeline | not stated in the lines read | STRATA_PIPED_MTP=1; --batch-mtp | MIT | medium |
| L51 Shared expert on its own stream | Strata | src/core/arch_defaults.cpp:88; src/core/verify.cpp:352-354 | Shared-expert fork on a second stream; on by default in the arch table | Shared expert overlaps routed experts | "decode +1.8% / +6.7% (UD-Q4_K_XL)" in the source comment (arch_defaults.cpp:88), maintainers | Arch table; Windows gfx1151 off (arch_defaults_test.cpp:75) | MIT | small |
| L52 EXPDEC: verify-window experts with activations in shared memory | Strata | src/kernels/cuda/iq_kernels.cu:2444; include/strata/kernels/iq_kernels.hpp:113-116; docs/EXPERTDEC.md:15, 100-107 | native_expert_grouped stages the group's q8_1 activations in shared memory; output bit-identical (EXPERTDEC.md "Bit for bit") | Removes 9 scattered 4-byte loads per entry (EXPERTDEC.md:12-15) | RTX 2080 Ti gate/up kernel 1.60/2.58/3.51/4.16 ms to 1.42/2.07/2.75/3.20 ms, -11/-20/-22/-23% (EXPERTDEC.md:100; maintainers); end to end +1.1% decode tok/s (EXPERTDEC.md:106; maintainers). Down projection with EXPDEC_DOWN is about 10% slower (EXPERTDEC.md:103), so it is off | Verify windows T>1; sm_120/gfx12 default on (nv_defaults, iq_kernels.hpp:116) | MIT | medium |
| L53 QSA rows: block scores with queries in registers | Strata | src/kernels/cuda/qsa_select.cu:1065, 2098; docs/QSAROWS.md:62-63; src/core/nv_defaults.cpp:38 | block_scores_rows_kernel<NQ> for up to 4 queries; scores and ids bitwise equal to the multi kernel (QSAROWS.md header) | Query slices stay in registers; no per-query LDS.128 or 5-shuffle reduction | "+3.2% and +0.1%" decode tok/s in two B arms, 131k bench (QSAROWS.md:62-63; maintainers). Source comment "-0.5, -1.2" at nv_defaults.cpp:38 | Decode window of up to 4 rows; default "1" in nv_defaults | MIT | small |
| L54 Interleaved small-batch matvec with per-card row tables | Strata | src/core/verify.cpp:183-184; src/kernels/cuda/native_mmvq.cu:2007; docs/MMVQ_IL_TABLE.md:3-9 | Dense projections at 2-8 tokens read interleaved q8_1 activations; rows per warp (1, 2, 4) come from a table per type, token count and row class | Same bits as the plain kernel; only the warp layout changes | Q5_K head at 5 tokens 899 to 491 us on RTX PRO 5000 (MMVQ_IL_TABLE.md:8-9; maintainers) | Per-card table, `--emit-table` to measure | MIT | small to use, medium to tune a new card |
| L55 KVA: approximate late-layer prompt state | Strata | include/strata/prefill/kva.hpp:20, 85; docs/KVA.md:24-40 | Exact early layers; late layers build only recurrent state, K/V pages and indexer keys; last 2,048 tokens read exactly; off by default | Skips attention and MoE for approximated layers during a cold long prompt | Prompt +11% at 14K and +18% at 30K, split 36 (KVA.md:29; maintainers). P100 +12% and +20% (KVA.md:32). R9700 prompt +28%, decode -11% (KVA.md:33-35). Answer quality cost described in KVA.md:24, 36 | STRATA_KVA=1; long cold prompts; split 24 is faster but lost records and agent loops (KVA.md:40, 112) | MIT | medium |
| L56 Prefill KV prefetch on its own stream | Strata | src/prefill/prefill.cpp:3216-3218; docs/KV_PREFETCH.md:44 | Next streamed attention layer's KV prefix uploads on a separate stream while the current layer computes; reuses the staging pool | Overlaps H2D copies with compute | Prefill time -5.3% at 32K, -4.1% at 64K (KV_PREFETCH.md:44; maintainers) | STRATA_KV_PREFETCH=1; KV in RAM | MIT | small |
| L57 Disjoint helper and primary expert promotion | Strata | src/program/generate.cpp:8432-8435; docs/DISJOINT_EXPERT_CACHE.md:5-12, 40-44 | With STRATA_DISJOINT_ADAPT=1, the primary cache does not promote an expert the helper GPU holds (RemoteExperts::holds) | Removes duplicate expert slots; about 1,900-2,000 duplicates seen (DISJOINT doc:9) | Generation 81.5 to 94.1 tok/s, request 12.997 to 11.417 s (DISJOINT_EXPERT_CACHE.md:40-44; maintainers; workload not named in the lines read) | Helper GPU; #854 holds | MIT | small |
| L58 Exchange buffer rotation, no host copy | Strata | src/core/expert_source.cpp:4253, 4570; docs/EXCHANGE_ROTATION.md:95-96 | With STRATA_EXCHANGE_ROTATE=1, the evicted expert's temporary buffer becomes resident and the old RAM slot becomes the next buffer | Removes the last host memcpy per exchange | 8K prompt, 1,500 forced tokens, decode tok/s off 163.4, 165.1, 163.1, 161.6, 162.6 and on 187.4, 188.7, 185.8, 184.9; 23 serve turns off 147.8, 159.2, 158.4 and on 175.2, 184.9, 172.8 (EXCHANGE_ROTATION.md:95-96; maintainers, interleaved) | Resident complement fully pinned and mapped (EXCHANGE_ROTATION.md:14-22) | MIT | small |
| L59 Batched expert uploads with cudaMemcpyBatchAsync | Strata | src/core/verify.cpp:3751; include/strata/core/dma_batch.hpp:9, 28; docs/BATCHED_DMA.md:4-5, 53-57 | STRATA_DMA_BATCH=1 (CUDA 13.0+) submits a group's independent uploads as one batch; 2 adds the overlap hint | Fewer submissions per group (WDDM interrupt cost, dma_batch.hpp:4-6) | Submission latency 0.0936 to 0.0162 ms (-82.7%); total transfer 2.5589 to 2.5248 ms (-1.3%) (BATCHED_DMA.md:53-57; maintainers). The doc says it is "not a demonstrated increase in model tokens per second" (BATCHED_DMA.md:4-5) | CUDA 13.0+; pinned immutable sources | MIT | small |
| L60 VRAM-elastic expert cache, runtime give-back | Strata | docs/VRAM_ELASTIC.md:5-10, 143-144 | Expert cache allocated in segments; POST /v1/vram unmaps trailing segments to free VRAM for another program, then maps them back. Only the cache moves (VRAM_ELASTIC.md:8-9) | Keeps the other program's VRAM free without a restart | RTX A6000 as 24 GB: reader-on-card 8,079 slots at 99.7-102.9 tok/s; on-demand shrinking cache 8,766 slots at 96.8-99.8 tok/s, slower in 4 of 5 pairs, median ratio 0.978 (VRAM_ELASTIC.md:143-144; maintainers). Shrinking is not the default | --vram-elastic; NVIDIA only; not with layer split | MIT | medium |
| L61 Parked conversation keeps its K/V in VRAM | Strata | src/core/conversation_snapshot.cpp:118-139; src/program/generate.cpp:9639; include/strata/core/conversation_snapshot.hpp:93-103 | STRATA_PARK_VRAM_MIB=N with STRATA_PARK_ASYNC: a park also keeps the image's K/V in a VRAM slot; the slot goes after the copy that reads it | Resume without a RAM-to-VRAM copy of K/V | not stated in the lines read | STRATA_PARK_ASYNC=1 | MIT | medium |
| L62 Message-boundary checkpoint | Strata | src/program/generate.cpp:17224; docs/MESSAGE_BOUNDARY_CACHE.md:8-17 | STRATA_CACHE_MESSAGE_BOUNDARY=1 saves a checkpoint at the previous turn boundary, so an edited last message does not reread history | Avoids rereading history from the nearest periodic checkpoint | not stated in the lines read (doc has validation setup only) | Prompt cache; prefixes of at least 8,192 tokens with a tail of at most 1,024 (MESSAGE_BOUNDARY_CACHE.md:16-17) | MIT | small |
| L63 Prompt-tail checkpoint | Strata | docs/PROMPT_CACHE_TAIL.md:1-20; src/program/generate.cpp (--prompt-cache-tail) | One extra mid-prompt checkpoint near the prompt end, at a boundary the batched prefill already reaches; evicted first | Shrinks the gap a branch rereads | not stated in the lines read | --prompt-cache-tail; single GPU serve | MIT | small |
| L64 Route tail skip, default on for CUDA | Strata | src/core/expert_source.cpp:4849-4856; src/program/generate.cpp:12168-12174; include/strata/core/expert_source.hpp:621, 680 | A missed expert that every token of the window routes only at rank >= R is skipped; default on for CUDA builds (generate.cpp:12168, owner decision 0.1.42) | Fewer CPU expert calls | not stated in the lines read; effect on output is not stated in the lines read | STRATA_ROUTE_TAIL_SKIP | MIT | small. Check output equality before reuse |
| L65 Residency-biased routing (changes output) | Strata | src/core/verify.cpp:281-282; src/kernels/cuda/route_prior.cu:1; include/strata/core/defaults_026.hpp:8; include/strata/core/sm120_series.hpp:68 | Top-10 routing gets a logit bonus for resident experts; opt-in; off by default since 2026-10-29 (defaults_026.hpp:8) | Routes toward experts already in VRAM | not stated; sm120_series.hpp:68 names 1.5 as the small-card value | STRATA_ROUTE_PRIOR=lambda | MIT | small. Changes answers |
| L66 All-cards split engine (sFNX) | Strata | docs/SPLIT_ENGINE.md:1-27; src/split/src/engine_common.cu:491; third_party/sfnx/LICENSE:1 | Every card holds a share of every layer; layer sums go between cards through page-locked host memory (SPLIT_ENGINE.md:5-7). Starts itself by rule; `--split-engine off` disables | All cards read weights at once, instead of one card waiting while the other works (SPLIT_ENGINE.md:10-12) | Two RTX A6000 48 GB, UD-Q4_K_XL, 128K, normal layer split vs all-cards split: code edit 195 vs 377-394 tok/s; prose 93 vs 139-146; agent loop 112-119 vs 165 (SPLIT_ENGINE.md:14-20; maintainers, 3 interleaved pairs, medians of 3) | Two or more identical large cards on Linux; whole model in VRAM | MIT (sFNX, John Fink, third_party/sfnx/LICENSE:1) | large |
| L67 Prefill head alias: output head VRAM lent to prompt | Strata | docs/PREFILL_HEAD_ALIAS.md:1-10, 18-27; src/program/generate.cpp:1138, 3547 | `--prefill-head-alias`: the output head's VRAM holds prompt buffers while a prompt is read, then the head is read back | Allows a larger prompt chunk, which the source shows sets prefill speed | 8 GB card: chunk 1,024 gives 442.9 tok/s with 0 MiB free; chunk 2,048 with the alias gives 667.1 tok/s with 289 MiB free (PREFILL_HEAD_ALIAS.md:23-27; maintainers) | --prefill-head-alias | MIT | small |
| L68 GDN chunked and tensor-core recurrence | Strata | src/prefill/kernels.cu:919-935; src/prefill/gdn_tc.cuh:1-7, 33; include/strata/prefill/gdn_probe.hpp:21-22 | Recurrence in chunks of tokens (WY form); tensor-core scan on sm_80+ with 125 KB shared memory | Matrix units for the scan | not stated; source says on RTX 5090 two launches cost more for short chunks (kernels.cu:931) | STRATA_GDN_CHUNKED, STRATA_GDN_TC; kTC min 128 tokens (kernels.cu:935) | MIT | medium |
| L69 4-bit gate/up codes for cached experts (experimental) | Strata | include/strata/core/expert_nibble.hpp:1-20; src/kernels/cuda/iq_kernels.cu:4619; src/core/expert_cache.cpp:85-88 | Gate and up of IQ2_S, IQ3_XXS, IQ3_S experts stored as 4-bit codes in VRAM slots; built only with STRATA_EXPERIMENTAL_SM60; a sealed cache refuses writes (expert_cache.cpp:85-88) | Fewer bytes per cached expert | not stated | STRATA_EXPERT_NIBBLE=1; build flag | MIT | large |
| L70 Persistent single-kernel hyper-connection read | Strata | src/kernels/cuda/fused_gr.cu:3296; include/strata/kernels/fused_gr.hpp:97 | STRATA_HC_PERSIST=1 runs the multi read as one persistent kernel (80 resident blocks) on CUDA and HIP | One launch instead of several | not stated | STRATA_HC_PERSIST=1 | MIT | medium |
| L71 Cost-aware MTP window | Strata | src/program/generate.cpp:13407; src/core/nv_defaults.cpp:80; include/strata/spec/draft_policy.hpp:33 | Row cost per context bucket (<6K, <24K, longer) sets the MTP window; default 1 in nv_defaults | Window follows measured round cost | not stated | STRATA_SPEC_COST | MIT | small |
| L72 Batched PLE key and value projections in verify | Strata | src/core/verify.cpp:1496-1502; src/core/arch_defaults.cpp:87 | Key and value projections of the window's rows run together; default on except CUDA 12.8 with cc 12.0 (prefill.cpp:59) | One projection pass for all rows | not stated | STRATA_PLE_BATCH | MIT | small |
| L73 Expert-swap cache that follows the answer (PolyStrata) | PolyStrata | src/poly/engine.cpp:495-556 (struct Swap); include/strata/poly/engine.hpp:76-77 (src/poly/engine.hpp); src/poly/main.cpp:1086 | While an answer is written, up to N (default 64) experts the answer keeps using are copied into slots of experts it uses less; a follower thread and own stream do the uploads | The VRAM set moves to the answer in use, instead of staying the one loaded at start | GLM 3.0BIT, one 400-token code answer: share 20% to 50%, speed 26.4 to 30.7 tok/s (docs/GLM.md:173-186; PolyStrata, one run) | Expert profile file; --expert-swaps 0 freezes (docs/GLM.md:184-186) | MIT | medium |
| L74 Guesses from draft block and repeats, paid per round (PolyStrata) | PolyStrata | src/poly/guesses.hpp:1-25; src/poly/main.cpp:1069, 1165, 352-354, 497-534 | Each round the draft block guesses (chained); repeat-lookup guesses come from earlier matches of the last N tokens (--lookup, default 3). A guess joins the window only while it is expected to pay per millisecond (guesses.hpp:4-9) | Right guesses cost less than a full token; the window verifies them in one pass | GLM 3.0BIT, earlier build, 600-token answers, 32K, RTX 5090: plain 40 to 46-47 tok/s; quotes 42 to 49-51; file edit 42 to 51-52 (docs/GLM.md table, ~line 190; PolyStrata). 87-98% of guesses right (docs/GLM.md, same section, stated) | Draft block (2.8 GB for 3.0BIT; docs/GLM.md:82); `--no-draft`, `--lookup 0` | MIT | medium (reuses Strata DraftPolicy, main.cpp:352) |
| L75 CPU experts with ggml-cpu dot traits (PolyStrata) | PolyStrata | src/poly/cpu_experts.hpp:1-8 | CPU expert dot products and activation quantizers are ggml-cpu's type traits; the worker pool is its own | Matches llama.cpp CPU bits; avoids a second dot-product set | not stated | GGUF blocks | MIT | small |
| L76 Stay-near NUMA placement for CPU experts (PolyStrata) | PolyStrata | src/poly/engine.cpp:93-101 (stay_near); docs/GLM.md:184 | Pins the CPU threads to the NUMA node that holds the file pages; `--any-node` turns it off (main.cpp:1063, 1184) | Avoids cross-node memory reads | Source comment: 29.4 ms against 22.5 ms per CPU expert (engine.cpp:93-94). docs/GLM.md:184: "from the other node the same work took 30% longer" (PolyStrata, one 2-node PC) | Linux, several NUMA nodes (engine.cpp:101) | MIT | small |
| L77 Conversation state spilled to a temp file (PolyStrata) | PolyStrata | src/poly/spill.hpp:1-12 | After a request, the state goes to a temp file and its heap memory is freed; reads map the file back | Frees process RAM between requests; the OS pages it | Source comment: a direct file mapping read each prompt 14 ms slower on the laptop; private memory released in place stayed in use on Windows (spill.hpp:4-9) | Temp directory with space | MIT | small |
| L78 DeepSeek V4 Flash small KV per context token (PolyStrata) | PolyStrata | docs/DEEPSEEK.md:75-104; src/poly/deepseek4.cpp; src/poly/kernels_dsv4.cu | Each context token costs 6,880 bytes of VRAM; layers read the last 128 positions; all 64 heads share one key row, which is also the value (DEEPSEEK.md:100-101) | Context grows cheaply: 128K takes 0.7 GB more than 32K (DEEPSEEK.md:78; PolyStrata) | Stated in docs (PolyStrata): 128K costs 0.7 GB more VRAM than 32K | GGUF UD-IQ2_XXS | MIT | medium |
| L79 DeepSeek V4 Flash n-gram table on SSD (Strata) | Strata | docs/DEEPSEEK41.md:4-17; src/dsv41 (engine strata-dsv41); third_party/project-maya | Routed experts as MXFP4 in VRAM or read in place from the model file on CPU; the 202.8 GB Engram n-gram table is read from SSD, a few rows per word (DEEPSEEK41.md:14-17) | Keeps the big table out of RAM | Speed numbers for this engine not read in the lines checked | DeepSeek V4.1 file set; NVMe | MIT | large |
| L80 Native own flash-attention, MMQ and GDN kernels (PolyStrata) | PolyStrata | src/poly/fattn.cu; src/poly/fattn_mma.cuh; src/poly/mmq.cu; src/poly/gdn_mma.hpp | The non-Strata models run on PolyStrata's own kernels (README.md:25 says the eleven other models use "an engine written for PolyStrata") | Own kernels per model | not stated in the lines read | Per model | MIT | large |
| L81 Multi-draft MTP with --parallel (Maya) | project-maya | docs/SETTINGS.md:111-114; docs/SETTINGS.md:96-108 | MAYA_GLM_MULTI_MTP=1 to 7 drafts per request and step with --parallel and batched steps; off by default. Replaces the older note that MTP is not used with --parallel (SETTINGS.md:119) | More tokens per batched pass for several requests | not stated in the lines read | MAYA_GLM_MULTI_MTP; batched steps | MIT | medium |
| L82 CUDA graphs for KDA and DSA FFN layers (Maya) | project-maya | src/core/glm_fast_path.cu:6088-6096; docs/SETTINGS.md:73 | STRATA_GLM_KDA_GRAPH (off) replays single-GPU KDA decode layers as graphs; STRATA_GLM_DSA_FFN_GRAPH is on by default (glm_fast_path.cu:6093-6096). The graph capture call is not in glm_fast_path.cu itself; not traced | Fewer launches per token | Not stated in the lines read beyond the note at SETTINGS.md:73 | Single GPU; no DSA, MTP, split, profiling, dumps (glm_fast_path.cu:6088-6090) | MIT | medium |
| L83 Device spin on doorbell for expert misses (Maya, counter-lever) | project-maya | src/core/glm_fast_path.cu:11-16; src/kernels/cuda/elementwise.cu:212-225; src/core/session.cpp:836 | Device sits in a one-block wait kernel (__nanosleep(100) on sm_70+) until the service thread answers through host-mapped memory | Answers without a host callback | not stated; FreeToken rejected a spin kernel because it pinned GPU utilization at 99% and clamped laptop CPU clocks (FreeToken python/freetoken/moe/cpu_executor.py:36-41) | Pinned ring; service thread | MIT | medium. Compare with L27 |
| L84 MTP chain steps as one CUDA graph per batch size (FreeToken) | FreeToken | python/freetoken/spec/mtp/chain_graph.py:83-121 | The k-1 MTP draft steps are captured per batch size; each step's metadata is built on the device (_TritonSteps, _QSASteps) | Fewer launches for drafting | not stated | speculative_algorithm="mtp" (engine/config.py:109-110) | Apache-2.0 | medium |
| L85 Exact rejection by prefix match (FreeToken) | FreeToken | python/freetoken/spec/rejection.py:1-30 | Target is sampled per row as decode would; drafts accepted while equal (reject(), cumprod of matches). Greedy reduces to argmax prefix match | Exact output with one pass | not stated | sample_verify (engine/sample.py:127) | Apache-2.0 | small |
| L86 Disk row store with dedup and PLE hash (FreeToken) | FreeToken | python/freetoken/kernel/row_store.py:1-21; python/freetoken/kernel/csrc/row_store/row_store_ext.cpp:1-16 | Fixed-width rows read straight from checkpoint shards (io_uring or pread pool; O_DIRECT or NO_BUFFERING on Windows); duplicate rows in one fill share one read; PleStore adds the Qwen3.8-Flash-Next PLE n-gram hash | Reads only the rows needed | not stated | Checkpoint layout; stream memops | Apache-2.0 | medium |
| L87 Draft forest: tree of DFlash2 guesses (MegaCapybara) | MegaCapybara | CHANGELOG.md:108-116, 124-130 (1.35) | Drafter's guesses form a tree; where the drafter is unsure it tries the second and third choice; trees from all agents are checked together | A wrong guess on one branch is often caught by another | Stated by project, not verified: twelve agents about 26% faster on code and 20% on prose; one agent about 5% and 10% vs release 1.17 (CHANGELOG.md:111-114). Coding with eight agents 1,890 to 2,333 for Tiny (CHANGELOG.md:126-130) | DFlash2 drafter; MegaCapybara 1.35 | MIT (programs; source not published) | large, not portable from the binary |
| L88 Queue-aware eviction (Belady-like) (MegaCapybara) | MegaCapybara | README.md:80-82 | Idle conversations move from VRAM to RAM, then disk; those no waiting request needs go first | Keeps what the queue will need | Stated by project, not verified: "20% more prompt tokens than plain LRU" in its multi-agent test (README.md:82) | Paged pool | MIT (programs) | medium (design only) |
| L89 Paged shared context pool, 512-token pages (MegaCapybara) | MegaCapybara | README.md:55-59, 74-78; docs/USAGE.md:55-58 | One pool for all agents, split into pages of 512 tokens; pages taken as a conversation grows and returned at the end; preemption by swapping youngest to RAM (README.md:84-86) | No slot reserved for idle agents | Stated by project, not verified (design claims only; no number for the pool in the lines read) | CONTEXT_MODE=pool | MIT (programs) | medium (design only) |
| L90 Shared opening, one copy in memory (MegaCapybara) | MegaCapybara | CHANGELOG.md:117-122 (1.35) | Agents with the same opening share one copy of it in memory and in RAM cache | Less pool use | Stated by project, not verified: twelve agents with a 20,000-token opening use 88% less of the context pool (CHANGELOG.md:117-119) | Identical openings | MIT (programs) | medium (design only) |

Additional MegaCapybara design facts, all "stated by project, not verified", are in section 5.

Note on the L-numbers: L01 to L48 are unchanged in the older doc. Corrections are in section 7.

---

## 2. Strata now (ffa80d7): what changed against the older doc

- The file of L02 moved to include/strata/core/expert_cache.hpp. "it never evicts" is now at line 158 (was 143), and "663.6 MB ... 16.2 ms" is still at line 4 (expert_cache.hpp:4).
- L20 Windows large pages: the code is now at src/core/pinned.cu:245-262 (SeLockMemoryPrivilege lookup and the MEM_LARGE_PAGES note). The older line range 68-111 no longer holds.
- L07 graph rules: now include/strata/core/graph.hpp:6-21 (the three baked rules; rule 2 at lines 18-21). The WDDM note moved to dma_batch.hpp, expert_cache.hpp, pinned.hpp, pin_budget.hpp and session.hpp.
- L21 CPU affinity: now include/strata/kernels/cpu/pool.hpp:152-164 and src/kernels/cpu/pool.cpp:651. The file kernels/cpu/pool.hpp is still there but the lines moved.
- L10 and L11 (qsa_select.cu): the file exists and holds the new block scorer; lines 1065 and 2098 are new.
- L13 fused int8 prompt MoE: the file is now src/prefill/moe_fused.cu (not src/kernels/cuda). Default on for NVIDIA sm_80+ and gfx12 (arch_defaults.cpp:172; nv_defaults.cpp:62; gfx12_platform_defaults.hpp:4-5). This is a change from "RTX 30 and newer, opt-in".
- Files that still exist: expert_source.cpp, verify.cpp, session.cpp, peer_experts.hpp, remote_experts.hpp, foresight_swap.hpp, spec_prob.hpp, mtp.hpp (acceptance 0.89/0.86/0.85 is in mtp.hpp:4), dma_batch.hpp, prefill.cpp, kv_stream.hpp, kv_q8.hpp, kv_q4.hpp, qsa.hpp.
- Old L-files that moved: expert_cache.hpp (now core/), memory.hpp (now platform/memory.hpp:5), pool.hpp (now kernels/cpu/pool.hpp), moe_fused.cu (now src/prefill/moe_fused.cu). Of the 16 unique paths named in L01-L23, four moved and twelve still exist.
- Strata now vendors third_party/project-maya, third_party/antirez-ds4, third_party/ggml-tq, third_party/libstrix, third_party/sfnx (directory listing). The ds4 DeepSeek engine (src/dsv41) is ported from Maya's maya-ds4 (docs/DEEPSEEK41.md:4).
- Strata's new opt-in switches (none of them in the older doc): DFlash2, KVA, KV prefetch, disjoint adapt, exchange rotate, batched DMA, VRAM elastic, parked-VRAM, message-boundary, prompt tail, PREFILL_HEAD_ALIAS, all-cards split (sFNX), expert nibble, GDN chunked, HC persist, route prior. See L49-L72.

## 3. PolyStrata (a17dbbf): what it adds on top of Strata

- Relation: the Qwen3.8 path is "Strata's, unchanged" (README.md:23). The other eleven models run on an engine written for PolyStrata, with one NVIDIA card or two on Linux (README.md:25). It is a separate tree: src/poly (59 files), src/kernels (71), src/prefill (28).
- Published numbers (README.md:65-79, RTX 5090 32 GB, Xeon Platinum 8470Q 25 vCPU, 90 to 120 GB RAM): GLM 5.3 Flash 59-66 tok/s writing, 820 reading; DeepSeek V4 Flash 56 writing, 1,040 reading. The laptop (RTX 4070 Laptop 8 GB) does not run these two (README.md:76-77).
- Quantization and file sizes: GLM 5.3 Flash 3.0BIT is the 3-bit neuralll GSQ-RCO file with Q4_K attention, 113.6 GB (docs/GLM.md:18), with a 2.8 GB draft block (GLM.md:68, 82). Other sizes: UD-IQ2_XXS (Unsloth, about 2 bits, 102 GB) and REAP50-Q3_K_M (79 GB) (docs/models/glm.md:37-48). DeepSeek V4 Flash: UD-IQ2_XXS, three files, 90.9 GB (docs/DEEPSEEK.md:17).

---

## 4. Answers to the six items

### 4.1 Strata now (done in section 1 and 2)
- New Strata levers: 25 (L49-L72 and L79; several are measured by the maintainers).
- Gone or moved: no lever is removed. Four files moved (expert_cache.hpp, memory.hpp, pool.hpp, moe_fused.cu). Line numbers drifted for most older entries.
- Default changes that matter for the atlas: fused int8 prompt MoE on sm_80+ and gfx12 (arch_defaults.cpp:172), QSA rows on (nv_defaults.cpp:38), shared-expert fork on in the arch table (arch_defaults.cpp:88), route tail skip on for CUDA (generate.cpp:12168), cost-aware MTP window on for NVIDIA tables (nv_defaults.cpp:80). Residency-biased routing is off since 2026-10-29 (defaults_026.hpp:8).

### 4.2 PolyStrata (quant, context, drafter, settings)
- GLM 5.3 Flash 59-66 tok/s on RTX 5090 is the 3.0BIT file (113.6 GB, Q4_K attention), context 32K, with its 2.8 GB draft block. Settings are the setup defaults: expert swaps 64 (engine.hpp:76-77), lookup 3 (main.cpp:1165), CPU share and NUMA placement as in L76. Measured on one 120 GB machine; the README row states 59-66 writing (README.md:76).
- DeepSeek V4 Flash 56 tok/s is UD-IQ2_XXS, three files, 90.9 GB, context 32K, no draft block mentioned in docs/DEEPSEEK.md (grep found no "draft", "MTP" or "guess" there). docs/DEEPSEEK.md:22 prints 48 to 53 tok/s writing for the same setup, against the 56 in README.md:77 and docs/models/deepseek.md; the two numbers are not reconciled in the repo.

### 4.3 project-maya now
- GLM and DeepSeek paths: src/core/glm_*.cu for GLM (fast path, window, dflash, prefill, multi, mtp, batch); src/ds4 for DeepSeek (ds4_kernels.cu, ds4_gguf.cu, ds4_iq.cu); mm3 for MiniMax (src/mm3/mm3_model.cu).
- Windows-specific code: `_WIN32` guards at glm_fast_path.cu:54, 81, 501, 567, 650, 772, 1290, 1731, 1874, 2069, 3234, 4616; Windows expert reads with CreateFileMapping and unbuffered reads at glm_model.cu:2744-2771; Windows NUMA has no node placement for the pinned tier (glm_fast_path.cu:417-419); pinned tier privilege at pinned.cu:40-62 (cited earlier). Windows is documented as supported on NVIDIA by WINDOWS.md:1-7.
- `--parallel`: 1 to 8 requests (SETTINGS.md:520). The batched steps are controlled by MAYA_GLM_SEQS (SETTINGS.md:103), MAYA_GLM_SKIP_EMPTY (:106), MAYA_GLM_GROUP_EXPERTS (:107), MAYA_GLM_ROWS_BATCH (:108) and MAYA_GLM_MULTI_MTP (:111).
- Changes since the older doc: MTP drafting with --parallel is now possible (L81); KDA and DSA FFN graph switches exist (L82); the headline number is "up to 149 tokens/s on two RTX 5090s and an RTX 4090" (README.md:28; older doc 148.6 at README:92, now at README:96).
- Naming check: the GLM fast path reads STRATA_GLM_KDA_GRAPH (glm_fast_path.cu:6088) but docs/SETTINGS.md:73 names it MAYA_GLM_KDA_GRAPH. No MAYA_GLM_KDA_GRAPH string exists in src (grep). The source reads both prefixes elsewhere (MAYA_GLM_PF_CE at glm_fast_path.cu:794; STRATA_GLM_CPU_MT at src/kernels/cpu/native_expert.cpp:106). A setting named in the docs may not be read. Verify before use.

### 4.4 FreeToken: L27 (decode flags, memops or cudaLaunchHostFunc)
Confirmed with a correction. The CPU-expert decode path uses stream memory operations by default. `_FLAG_SYNC` is on unless FREETOKEN_CPU_MOE_FLAG_SYNC=0 (python/freetoken/moe/cpu_executor.py:50). After `memops_probe` passes, the GPU raises a ready word and waits on a done word with cuStreamWriteValue64 and cuStreamWaitValue64 (cpu_executor.py:269-275; cpu_moe_ext.cpp:139 "Flag-based GPU<->CPU handshake"; gpu_sync_cuda.cpp:58-63, 139-147). If the probe fails, it falls back to cudaLaunchHostFunc (cpu_executor.py:274-279; cpu_moe_ext.cpp:389, 393). The older L27 said "Linux driver memops; WDDM falls back". The WDDM claim is not in the source. The source says "some driver models, vGPU, old drivers" (cpu_executor.py:43-45; gpu_sync_cuda.cpp:28-30). Windows does load nvcuda.dll for the memops (gpu_sync_cuda.cpp:8-12), so it is not excluded by code. The "30-50 us per callback" figure is a source comment (cpu_executor.py:31-34), not a measurement here. The host-func path it replaces costs two callbacks per MoE layer per decode step (comment at cpu_executor.py:31-32).

### 4.5 MegaCapybara
Design facts are in L87-L90 and section 5. All are "stated by project, not verified". Source is not in the repo, so nothing below was checked against code.

### 4.6 llama.cpp: CUDA hot path, MTP, batching, and why it is slower than the levers
- MUL_MAT_ID dispatch (ggml/src/ggml-cuda/ggml-cuda.cu:2351-2392): MMVQ for up to 8 tokens (MMVQ_MAX_BATCH_SIZE, mmvq.cuh:3; per-type mmid max via get_mmvq_mmid_max_batch), then MMQ (ggml_cuda_should_use_mmq), then MMF. Above 8 tokens the verify window goes to MMQ.
- CUDA graphs (ggml-cuda.cu:3006-3034, 4884-5104): graph capture is off when a MUL_MAT_ID node would sync (ggml_cuda_mul_mat_id_needs_sync, ggml-cuda.cu:2320-2332: src1 or dst not F32, or batch above the mmid limit). The comment cites the sync fallback (ggml-cuda.cu:3017-3020, PR 18958).
- Events, not host callbacks, for cross-backend waits (ggml-cuda.cu:5199-5212; the host-func wait is under `#if 0`).
- MTP: `draft-mtp` speculative type (common/speculative.cpp:78); the draft context uses the model's NextN layers (common/speculative.cpp:596-614; src/llama-model.cpp:2934 MTP context type; hparams n_layer_nextn at llama-model.cpp:1483). No speed figure is in these lines.
- Expert placement: -ncmoe / --n-cpu-moe (common/arg.cpp:2711-2718) and draft placement (arg.cpp:4117-4124) place expert tensors on CPU statically. No runtime swap or bandwidth-matched split was found in these flag definitions; not traced further.
- Why it is slower, as far as source shows: (a) static CPU placement, no swap and no bandwidth split (contrast L73, L60); (b) above 8 tokens the MoE falls to MMQ, and any sync node disables graph replay (contrast with Strata's per-layer graphs, L-old L07); (c) the speed comparison in the PolyStrata docs is PolyStrata's own run, not verified here: llama.cpp 25-28 tok/s writing against 48-53 for PolyStrata on DeepSeek (docs/DEEPSEEK.md:20-22), and 25.5-29.7 against 46-66 on GLM (docs/GLM.md:21-23). Tuned llama.cpp on GLM reached 42-53 tok/s with the draft block and 44-48 without (docs/GLM.md:40-44).

---

## 5. Section for each of the six items

### 5.1 Strata
Covered in sections 1 and 2 (new levers L49-L72, file moves, default changes). Not found in source: a Windows-only expert path for the DFlash2 drafter (not checked). Not measured here: any Strata number.

### 5.2 PolyStrata
Covered in section 3 and 4.2. What it adds: the in-answer expert swap (L73), the guess rule with repeats (L74), CPU experts on ggml-cpu traits (L75), NUMA stay-near (L76), conversation spill to a temp file (L77), DeepSeek's small KV (L78), its own kernels for the eleven other models (L80). Published numbers are PolyStrata's own runs (labelled as such in its docs).

### 5.3 project-maya
Covered in section 4.3 and L81-L83.

### 5.4 FreeToken (L27)
Covered in section 4.4. Also new: MTP speculative proposer (python/freetoken/spec/mtp/proposer.py; registry at python/freetoken/spec/__init__.py:6-7 registers "mtp" only), chain graph (L84), rejection (L85), disk row store (L86). This corrects the older "speculative: NOT FOUND in source" (section 7).

### 5.5 MegaCapybara (stated by project, not verified)
Every design fact below comes from README.md, CHANGELOG.md, docs/USAGE.md or THIRD-PARTY-NOTICES.md. Each is tagged "stated by project, not verified".

| Design fact | Where stated | Tag |
|---|---|---|
| Scheduler: continuous batching, up to 12 concurrent writers; new request joins at next step; prompt read in pieces between steps | README.md:67-71 | stated by project, not verified |
| Batched speculative decoding: each conversation drafts its own tokens, one pass checks all | README.md:72-73 | stated by project, not verified |
| Paged KV: pool of 512-token pages; pages taken and returned as a conversation grows | README.md:74-75; USAGE.md:55-58 | stated by project, not verified |
| Eviction: queue-aware, Belady-like; idle conversations VRAM to RAM to disk; 20% more prompt tokens than LRU in its test | README.md:80-82 | stated by project, not verified |
| Preemption: youngest writer swapped to RAM whole and resumed | README.md:84-86 | stated by project, not verified |
| RAM cache resume in about 3 ms; disk resume in seconds | README.md:89-90 | stated by project, not verified |
| Weights: MXFP4 and MXFP6 for Qwen3.8-27B and Flash-Next, said to be native tensor-core formats on RTX 5090 | README.md:32-34 | stated by project, not verified |
| KV cache bits: 6/6, 6/4, 8/8, 4/4 or 16/16; activations FP8 or BF16 | USAGE.md:22-24, 58-60 | stated by project, not verified |
| Drafter: DFlash2 default; MTP for Flash-Next; DFlash2 "gives the model's own answers" | README.md:233-236; CHANGELOG.md:66-75 | stated by project, not verified |
| Draft forest (tree of drafter choices) | CHANGELOG.md:108-116 | stated by project, not verified |
| Confidence scheduling, from DSpark | README.md:37-38 | stated by project, not verified |
| Shared opening deduped in memory | CHANGELOG.md:117-122 | stated by project, not verified |
| Flash-Next: experts above VRAM read from RAM; engine moves the most used into VRAM as you work | CHANGELOG.md:56-61 | stated by project, not verified |
| Flash-Next 1M context with 8, 6 or 4-bit stored context | CHANGELOG.md:78-79 | stated by project, not verified |
| Vision encoder kept in RAM | CHANGELOG.md:77 | stated by project, not verified |
| Speed conditions: greedy, thinking off, RTX 5090 with memory overclocked 20%; a stock card is slower | README.md:44-46 | stated by project, not verified |
| Accuracy: KL and top-1 vs the BF16 original; 81,880 held-out tokens | README.md:111-115, 208-210 | stated by project, not verified |
| Weights converted from turboderp EXL3 (Flash-Next) and from Qwen (27B) | README.md:219-221 | stated by project, not verified |
| Code: "the server implements the DFlash2 drafter's math as SGLang's DFlash2 code does; no code is copied" | THIRD-PARTY-NOTICES.md:26-27 | stated by project, not verified |
| Software: MIT for the programs; source "will be published later" | README.md (License section) | stated by project, not verified |

Speed claims that the README gives for 27B on the 5090 (one agent, Tiny 540 tok/s; eight agents in total 1,890) (README.md:40-43) and for Flash-Next (Tiny, DFlash2 498 for one agent, 993 for eight; MTP 440, 779) (README.md:233-236; CHANGELOG.md:70-76) are stated by project, not verified.

### 5.6 llama.cpp
Covered in section 4.6 (verified against source for the lines given, except the speed claims).

---

## 6. Gaps: what could not be determined

- Strata DFlash2: no speed or acceptance figure was found in the lines read; the drafter's Strata-side acceptance was not measured.
- PolyStrata DeepSeek: whether any drafter or guess block runs (docs say no; src/poly/deepseek4.cpp not read in full); 56 vs 48-53 tok/s is unreconciled in the repo.
- project-maya: whether the GLM KDA graph capture happens in glm_fast_path.cu itself (the file has no cudaGraphLaunch token, and the capture call is not traced).
- project-maya env names: which prefix each setting reads across the whole tree (only the two cases in 4.3 were checked).
- FreeToken memops on Windows: the code path exists (gpu_sync_cuda.cpp:8-12) but was not tested; the WDDM claim could not be found in source.
- MegaCapybara: no source, so no design fact is verified.
- llama.cpp: the batching scheduler (src/llama-batch.cpp, n_parallel) was not traced; no llama.cpp speed was measured, and the slow-versus-levers comparison rests on PolyStrata's numbers.
- Strata DISJOINT and EXCHANGE: the workload for the 81.5 to 94.1 tok/s figure is not named in the lines read.
- Nothing was built or run. All speed numbers in this file are copied from the repos and labelled by who states them.

---

## 7. Corrections to the older doc (E_source_levers.md)

- L27 (FreeToken flag handshake): confirmed; memops is the default when the probe passes (cpu_executor.py:50, 273). The "WDDM falls back" note is not in source. Cite cpu_executor.py:43-45 and gpu_sync_cuda.cpp:28-30 instead.
- FreeToken section 2.4 "Speculative decoding: NOT FOUND": wrong for the current commit. An MTP proposer, a registry, a chain graph and a rejection sampler exist (spec/__init__.py:6-7; spec/mtp/chain_graph.py; spec/rejection.py). The older doc read a different commit (ee9789ff).
- project-maya section 3.3 "CUDA graphs: not found in the GLM fast path": still true for the file's own text, but the file has KDA and DSA FFN graph switches (glm_fast_path.cu:6088-6096).
- project-maya section 3.4 "MTP block not used with --parallel" (SETTINGS.md:119): superseded by MAYA_GLM_MULTI_MTP (SETTINGS.md:111).
- Strata file paths: expert_cache.hpp, memory.hpp, pool.hpp and moe_fused.cu moved; see section 2.
- The older doc's Maya README line for the 148.6 tok/s row: now README.md:96; headline "up to 149" at README.md:28.

---

Files read in this session (for audit):
- Strata: LICENSE; docs/EXPERTDEC.md, KVA.md, KV_PREFETCH.md, DISJOINT_EXPERT_CACHE.md, EXCHANGE_ROTATION.md, BATCHED_DMA.md, VRAM_ELASTIC.md, QSAROWS.md, PREFILL_HEAD_ALIAS.md, MMVQ_IL_TABLE.md, SPLIT_ENGINE.md, DEEPSEEK41.md, MESSAGE_BOUNDARY_CACHE.md, PROMPT_CACHE_TAIL.md, GDN_CONTRACT.md (headers and grep); src/dsv41, src/split, include/strata/core/graph.hpp, expert_cache.hpp, expert_nibble.hpp, dma_batch.hpp, src/kernels/cuda/dflash2.cu (header), include/strata/kernels/dflash2.hpp, src/core/arch_defaults.cpp, nv_defaults.cpp, verify.cpp (grep), expert_source.cpp (grep), generate.cpp (grep), prefill.cpp (grep), kernels/cuda/fused_gr.cu (grep), src/kernels/cpu/pool.cpp (grep), kernel grep of all STRATA_ switches.
- PolyStrata: README.md (1-80, 120-130, 170-200, 230-240), docs/models/glm.md, deepseek.md, docs/GLM.md (10-54, 170-215), docs/DEEPSEEK.md (10-25, 75-104), docs/BACKENDS.md (grep), src/poly/guesses.hpp (1-25), glm5next.hpp (1-20), spill.hpp (1-12), cpu_experts.hpp (1-14), engine.hpp (grep 70-80), engine.cpp (grep 90-101, 495-556, 1206), main.cpp (grep 350-354, 1063-1202).
- project-maya: README.md (1-40, 90-141), docs/SETTINGS.md (lines 49-175 grep and 73, 111-127, 119), docs/WINDOWS.md (1-50, grep), src/core/glm_fast_path.cu (1-20, 6080-6096, grep), src/kernels/cuda/elementwise.cu (205-226), src/core/session.cpp (grep 836), src/ds4 (listing and grep), src/core/glm_dflash.cu (1-4).
- FreeToken: python/freetoken/moe/cpu_executor.py (28-52, 262-282), kernel/csrc/cpu_moe/gpu_sync_cuda.cpp (25-35, grep), cpu_moe_ext.cpp (grep), spec/__init__.py, spec/runner.py, spec/proposer.py (head), spec/rejection.py, spec/mtp/proposer.py (head), spec/mtp/chain_graph.py (head), engine/config.py (grep), kernel/row_store.py and csrc/row_store/row_store_ext.cpp (head).
- MegaCapybara: README.md (1-100, 196-242), CHANGELOG.md (1-130, 185-190), docs/USAGE.md (grep), THIRD-PARTY-NOTICES.md (1-30).
- llama.cpp: ggml/src/ggml-cuda/ggml-cuda.cu (grep and 2320-2392, 3006-3034, 5196-5214), mmvq.cuh (1-9), topk-moe.cuh (1-12), common/speculative.cpp (grep and 596-616), common/arg.cpp (grep 2711-2740, 4117-4124), src/llama-model.cpp (grep), file listing of ggml/src/ggml-cuda.

Output file: E:\ABU\FAIE2\research\engines\G_native_dissection.md
