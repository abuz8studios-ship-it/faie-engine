# FAIE HANDOFF (Ahmad's order of 2026-11-03: finish the engine and the brain)

## START HERE: Claude session 2026-11-04 00:30-02:30 (picked up from ChatGPT/Codex)
Live: :8310 front -> :8300 27B on GPU1 (ctx 65536, parking on) + :8311 Flash-Next on GPU0; :8320 evolve controller; :8312 GLM
down on purpose. Hermes and OpenClaw route to :8310 with no fallback. Recheck PIDs, they move.
**Done and proven this session**
- Parked sessions (`engine/faie2.dll` sha a9e11637..., `serve/faie2_server.py`, numbers in `bench/PI_LEDGER.md`): agents taking
  turns no longer re-read their prompt. 19.5K prompt 13,000 ms -> 138-402 ms, 60K repeat 66 s -> 0.37 s, decode within 1%, outputs
  12/12 identical, gate `tests/test_park.py` bit-identical. Cost: up to 12 GiB pinned RAM, 1.8 s once leaving a new 60K session.
  System blocks are parked separately so new conversations on one system prompt also skip the re-read.
- Rollback: `engine/faie2.dll.bak_20261104_prepark`, `serve/faie2_server.py.bak_20261104_park`, or `--park-gb 0`.
- Supervision: `appliance/watchdog.ps1` now revives :8300, :8311, :8320 (flags `serve/logs/brain_*.expect_up`; remove a flag or hold
  `engine/glm/GPU_EXCLUSIVE.lock` for a GPU window). Kill test: 39 s back on GPU1 with the right alias. A reboot test was not run.
- Fixed: `serve_faie2.ps1` defaulted to GPU0 and the wrong alias (would have re-created the double-booked card); engine/history desync
  after a failed prefill; oversize prompts now refused in 0.2 s; `serve/serve_sparse.ps1` is the stable Flash-Next launcher.
- Evolve: first real self-driven weight cycle ran end to end (5 min, ~2 min brain outage, `selfwsp-8bbd726ed0`): REJECTED 22/25 vs
  22/25, original restored. `test_weight_candidate.py` now stands the watchdog down during its window.
- New gate `learning/hard_eval.py`: AIME 2025 development, AIME 2026 held out (proposer never sees it), exact sign test. Old
  confirmation set was at its ceiling (58/60) and could not show a gain. Run labels resume; final score line is the done marker.
**Key finding:** on AIME 2025, 27B scored 21/30 at 16,384 tokens; 8 of 9 misses were truncation, 1 wrong. At 48,000 tokens all 8 were
correct (29/30, same weights). Agent caps are OpenClaw 8192, Hermes 16384. Changing them is Ahmad's call; a long answer also holds
the single engine lock for minutes.
Held-out AIME 2026 (one greedy run at 48,000, lower budgets read from token counts): 8192 = 14/30, 16384 = 18/30, 48000 = 24/30, 0 wrong
after finishing, 6 still truncated at 48K. 16K to 48K: 6 wins, 0 losses, sign test p = 0.016, 44.6 min, mean 193.3 tok/s. Harness gain, same
weights. `learning/runs/hard_heldout48k_aime26.json`.
Journal: `serve/episode_log.py` writes `learning/episodes/YYYY-MM-DD.jsonl` (secrets redacted, system prompts hashed, conversations linked,
`X-FAIE-No-Journal` skips). It captures turns; nothing learns from them yet. Needs a scorer, then a curated training set.
Caps raised 02:40 on Ahmad's yes: OpenClaw 8192 -> 48000, Hermes 16384 -> 48000 (`learning/raise_output_caps.py`, backups `*.before_cap48k_*`; also in
`configure_faie_agents.py`). Proof via journal: OpenClaw gateway 11,630 tokens, correct (29), 72 s. Hermes 9,298 tokens from a 35,059-token prompt, answered 153
(wrong) on that one run; Hermes above 16K is not yet proven. `hermes update` fails on a locked lease file (Errno 17); runs on previous deps.
Found by those proofs: (1) Hermes `api_mode: codex_responses` got 404 from :8310 and fell back to dead Ornith :8111 for 6 min; set to chat_completions (backup
`.before_apimode_*`). (2) FAIE returned 500 on reasoning_effort none/high/minimal/max (10 of 30 chat requests in that log, 8 from my proof); normalized in
`_template_kwargs`, `bench/effort_check.py` all 200. (3) Still pointing at dead Ornith :8111, NOT changed, needs Ahmad: Hermes `fallback_providers`, Hermes `delegation`,
OpenClaw `compaction.model`; compaction `keepRecentTokens` 90000 exceeds the 65536 context.
Context: 65,536 positions, unchanged by caps. 71,680 bytes per position, base ~25.8 GB on GPU1; 262,144 would need ~42.7 GiB on a 32 GB card. Estimates: ~77K fits today; ~107K with
a drafter ring buffer (DF_SWA = 2048, drafter K/V is allocated for all of max_ctx).
Muthallath tiny-brain idea (Ahmad 02:50): recommended as first responder/second brain, not implemented. Prior: `D:\ABU\02_PROJECTS\MUTHALLATH-1` LEDGER: M0 (0.6B) domain perplexity 128 -> 2.55,
law recall .12 -> .50, Arabic no gain, triangle geometry no proven lift.
**YASAKANI sheet (Ahmad, 2026-11-04), ours by `bench/category_speed.py`, twice, our own prompts, not comparable item for item:**
code 322.6/323.1 vs 498-532; English 144.3/143.9 vs 424; structured 248.3/248.6 vs 937; JSON 363.1/363.0 vs 1,220. NOT BEATEN.
Their sheet: rivals are published numbers from other PCs/prompts; YASAKANI is 11.7 GB fast mode; ours is 22.4 GB Q6_K.
Why: `MAXT = 8` caps a step at 8 tokens; ~19 ms/step means ~420 tok/s at perfect acceptance (the 417.1 sample sat on that wall).
Levers in order: (1) Q4_K_S kernels, engine is Q6_K/Q8_0 only, 15.6 GB file on disk, projected ~13.5 ms verify, quality must pass AIME;
(2) widen the block past 8; (3) prompt-lookup drafts for JSON/structured (FN got 386-390 on edits); (4) English needs better drafting.
**Corpus:** Claude 3,161 files 1.86 GB, Hermes 1,980 files 0.33 GB, OpenClaw 2,613 files 0.17 GB, Codex 10 files, existing `AHMAD-1/train/packet_a*.jsonl`.
Path: transformers 5.5 in `E:\ABU\venvs\sb1` has qwen3_5 (arch match unverified); need a trainable master (dequantize GGUF, or download); LoRA via
`AHMAD-1/train/train_sft.py`/`train_grpo_math.py`; both GPUs, FAIE down for hours. Open: sanitize secrets; AI-provider terms may restrict training a
model on their outputs, so decide about assistant-side text. Ahmad's own words and verified tool results are the clean default.
**Not done / not true yet:** no gradient training exists; no Qwen3.8 safetensors on disk, GGUF only. Qwen's weights have not improved.
GLM 30 / DeepSeek 50 not touched this session. Vision still text-only. Flash-Next has no parking. Embeddings still offline (:8090).

## THE PI LOOP (Ahmad, 2026-11-03 ~11:30, standing order)
Every iteration must lift FAIE by >= 3.14159% on its attribution sheet, measured by FAIE's own harness, and regress nothing
beyond run-to-run noise. Attribution lines (one row each in `bench/PI_LEDGER.md`, every iteration appends a row):
served decode tok/s | e2e tok/s | TTFT p50/p95 | prefill tok/s | aggregate tok/s @ N=1/4/8/16 | per-lane inter-token
p50/p95 @16 | VRAM expert hit % | tok/J (nvidia-smi power x time) | chain gate (must stay identical).
Iteration = measure all lines -> pick the line that is furthest from its bar -> one change -> gate -> re-measure all lines ->
accept only if the target line gains >= 3.14159% and no line falls beyond noise; else revert to the .bak and log why.
"Bare metal on Windows" levers to measure (FAIE side, no driver patching): large pages + locked memory, CPU-lane thread
pinning / NUMA / SMT, CPU-GPU overlap, pinned staging, CUDA graphs per nrows, HAGS on/off effect, WDDM no-P2P cost on the hand-off.
Power/clock/voltage changes (nvidia-smi power limits, clock locks, BIOS) are system settings: Ahmad applies them himself;
FAIE measures their effect in tok/J.

## BATON 2026-11-03 ~11:30 EST: next session starts here
State: FAIE-GLM serving on :8312 behind :8310, now with BATCHED PREFILL (8 prompt tokens per forward) and 16 CONCURRENT
LANES (continuous batching; `faie_glm2.exe --serve`, concurrent HTTP front `serve/faie_glm_server.py`). Both built one after
the other and gated (section 2d). Served (4 x 400, 1 at a time): 11.31 tok/s decode / 10.22 e2e, TTFT 1.9-5.0 s.
Aggregate at 16 lanes: 23.52 tok/s. FAIE is the ONLY engine on the box.
Bars (published claim x 1.0314159, `research/spec/SPEC_SHEET_2026-11-03.md`): decode 30.94 (closest rig) / 153.27 (best);
batching 90.33 at N=8; prefill 4126. FAIE: decode 11.3 (2.7x short), N=8 aggregate 22.3 (4.0x short), prefill 29.9 (138x short).
The wall in every line is the CPU expert lane (cold experts in RAM at ~25 GB/s): per the bench, aggregate grows only 2.3x from 1 to 16 lanes
(distinct cold experts per forward NOT yet counted; estimate: lanes rarely share them). Next levers, in order: (1) more VRAM hits (smaller cold copies / Q2 slots,
route profile from served traffic), (2) overlap the CPU lane with GPU layers, (3) MTP (blk.45). Scratch trees
`engine/glm/wt_prefill`, `wt_lanes` are unused copies (delete). Rules unchanged: back up before editing, stop serving for
GPU work (`serve\serve_glm.ps1 -Stop`), restart after, numbers only from FAIE's harness.
Numbers here come only from FAIE's own harness output. Where there is none, it says so. Private. Never post.

## 1. Accounting: what FAIE's OWN code gained since 2026-11-01 (file by file)
OUTBOX (`E:\ABU\agent-orders\*\OUTBOX`): no file newer than Oct 23. Nothing was filed there since Nov 1.
Own code (`reference/` is Maya source and excluded; `bench/runs` and `routes/*.log` are logs):

| file | date | what it is | harness output |
|---|---|---|---|
| `engine/glm/faie_glm2.cu` (77 KB) + `faie_glm2.exe` | Nov 1 06:13 | stage 1 of FAIE-GLM on FN's skeleton: mHC/Sinkhorn, router, norms, absorbed MLA on GPU; experts all on the CPU lane; ctx <= 2051 | NONE on disk (no tok/s, no gate verdict) |
| `engine/glm/faie_core.cuh` | Nov 1 03:38 | FN tiled GEMV, split-K, PDL copied by line range, Q3_K added | none |
| `engine/glm/glm_cpu.cpp/.h` | Nov 1 06:13 | CPU expert lane, job block with release/acquire counters | none (older `cpu_expert.exe` gate, Nov 1 01:04: 46 GB/s, 86 ms/token of experts) |
| `compare_dumps.py`, `probe_layer0.py`, `llama_chain.py`, `gate_chains.py`, `gate_chains_ref.json` | Nov 1 | per-layer dump comparison vs v0, llama chain | dumps `_g2_L00-44.npy` exist; no pass/fail recorded |
| `route_counts.bin`, `route_seed_v0.bin`, `corpus_route.txt`, `glm_tok.py`, `gpu_window.ps1`, `bench_A/B.txt` | Nov 1 | route stats, prompts, GPU-window script | prompts only, no results |
| `serve/packs/glm/faie_glm.cu`, `route_profile.py/.json`, `cpu_expert.cpp`, `glm_prefetch.py` | Nov 1 00:57-01:32 | FAIE-GLM v0 (1.5 tok/s, single GPU), route profile (91-94% hits at 30-40% capacity) | `GLM_REPORT_2026-11-01.md` |
| `serve/serve_glm.ps1`, `serve/fn_backends.glmfast.json` | Nov 1 | switch GLM carrier llama.cpp -> Maya | Maya's numbers: NOT FAIE progress |
| Nov 2-3 | | logs and `flashnext/bench_ctx*` only (FN context sweep 181/166/159/145 tok/s at 0.5K/4K/8K/16K) | FN, not GLM |

Verdict (07:05): since Nov 1 FAIE's own GLM engine went from v0 (1.5 tok/s) to a built stage-1 binary with NO recorded result.
Update 08:28: that binary now HAS a result, section 2.

## 2. Engine: FAIE-GLM stage 1 gated 2026-11-03 08:10-08:27 (Ahmad's order: Maya stopped for good)
Maya stopped at 08:18 (`serve_glm.ps1 -Stop`, leftover tree killed, cards 61/78 MiB). `serve_glm.ps1` now refuses to start any
outside engine (backup `serve_glm.ps1.bak_20261103_maya`); the watchdog and the `FAIE2-glm` logon task both go through it.
`Disable-ScheduledTask FAIE2-glm` was DENIED (needs admin) -> harmless now, the script refuses; Ahmad may disable it as admin.
:8312 is down; GLM is NOT served on :8310 until FAIE has a server mode (below).

Harness: `engine/glm/faie_glm2.exe` (Nov 1 06:13 build, unchanged). The binary is further along than the 07:05 note said: 2 GPUs
(layers 0-22 / 23-44), VRAM expert slots, adaptive promotion, CPU lane for cold experts.
- Load: 11.7 s weights+slots; 89.4 GB cold experts locked in 43.1 s. GPU0/GPU1 2303/2307 slots, 27.5 GB each.
- Decode: **9.70 tok/s** (15 tokens, 103.1 ms/token, graphs on, 2 GPUs, 8 CPU threads). VRAM expert hits 55.1%;
  CPU lane 23.4 GB/s, 1.84 ms/job. Log: `engine/glm/gate_glm2_run1_20261103.txt`.
- Chain gate (`gate_chains.py run`, 16 greedy tokens vs `gate_chains_ref.json`): **4 of 5 PASS 16/16** (Jordan, fibonacci,
  Arabic, water). Prompt 0 (`13041 220 16`) FAIL 4/16, deterministic across 2 runs. Log: `gate_glm2_full_20261103.txt`.
- Prompt-0 fork is a near-tie, not a math bug: at the fork FAIE's top-2 are 614 (-1.548) and 2776 (-1.655); the reference took
  FAIE's #2, gap 0.107 nats. Log: `gate_glm2_top3_p0_20261103.txt`.
- v0 chain (`13041 -> 220 16 198 ...`) is not comparable: different prompt length.

### 2b. SERVED on FAIE's path, 2026-11-03 08:35 (Ahmad: "Yes, build server")
- Engine: `faie_glm2.exe --serve` (one load, stdin requests, streamed token ids). CLI/gate path untouched.
  Backups: `faie_glm2.cu/.exe.bak_20261103_preserve`.
- Serve gate (`engine/glm/gate_serve.py`, one load, 6 requests back to back): identical to the CLI gate: 4/5 PASS 16/16,
  prompt 0 same near-tie fork, prompt 0 repeated after reset reproduces exactly. Log `gate_serve_20261103.txt`.
- HTTP: `serve/faie_glm_server.py` on :8312 (OpenAI chat, SSE stream, reasoning_content split at </think>, greedy, one at a
  time). `serve_glm.ps1` now launches it (watchdog revives FAIE, never Maya/llama). Tokenizer copied into FAIE's tree:
  `engine/glm/vendor/strata_tokenizer.py` + `MAYA_LICENSE` (MIT).
- :8310 -> glm-5.3-flash answered "The capital of Jordan is Amman." (24 prompt, 97 gen, finish stop, decode 10.62 tok/s).
- Served bench (`bench/faie_glm_served.py 400`, 4 fresh prompts EN/code/AR/business via :8310,
  log `bench/runs/faie_glm_served_20261103.txt`):

  | prompt | gen | ttft | decode | e2e |
  |---|---|---|---|---|
  | 22 | 400 | 4.2 s | 11.63 | 10.28 |
  | 30 (code) | 400 | 9.0 s | 5.85 | 5.15 |
  | 28 (Arabic) | 400 | 27.9 s | 9.73 | 5.77 |
  | 26 | 400 | 4.8 s | 11.93 | 10.37 |
  | **total** | 1600 | | **9.02** | **7.13** |
  Stream: 121 SSE chunks, first after 6.5 s.

**Against the order: 9.02 served decode < 13.6. Gap 1.51x. NOT MET.**
Limits now: 2051 positions total (indexer-free stage); prefill is token-by-token (ttft 4-28 s on ~28-token prompts); no tools;
greedy only; single stream.

### 2b'. Ahmad's bar (2026-11-03 08:55): FAIE >= best competitor x 1.0314159 (pi percent), same model, same box
Machine swept 08:55: no Ollama/SGLang/vLLM/llama.cpp/Maya/EXL/LM Studio running, in WSL (all distros stopped), as services,
tasks or startup. Only FAIE serves LLMs. Kept (not outside LLM engines): CLM System One `clm-serve` :8700 (own app, torch;
its :8090 embeddings are gone), ComfyUI keep-alive task (image/video, not running).

| engine (GLM-5.3-Flash) | tok/s | source | bar for FAIE (x1.0314159) |
|---|---|---|---|
| llama.cpp hybrid + MTP | 16.67 / 17.16 | measured on this box 2026-11-01 (serve_glm.ps1 notes) | 17.70 |
| Maya v1.1.46 | 21.95 / 21.50 | measured on this box 2026-11-01 (bench/engine_fresh.py) | 22.64 |
| EXL3 / Strata / FreeToken | ~30 | Ahmad's figure, NOT measured here | 30.94 |
| **FAIE stage 1 (served)** | **9.02** | measured 2026-11-03 (section 2b) | |
SUPERSEDED 09:40 (Ahmad: score competitors by PUBLISHED numbers, never by running them). Research swarm (17 agents, every row
source-checked by a second agent): `research/spec/SPEC_SHEET_2026-11-03.md`, 142 rows with links + quotes. Bars (claimed x1.0314159):
- Decode, best claimed: Maya 148.6 tok/s, GLM-5.3-Flash + DFlash2 drafter, 2x5090 + 4090 48GB (user report, GitHub #498) -> **153.27**.
- Decode, closest rig: Maya 30+ tok/s, GLM-5.3-Flash, 1x5090 (user report #43) -> **30.94**.
- Batching (offload class): KTransformers 87.58 tok/s at N=8 -> 90.33. Prefill: KT+SGLang ~4000 tok/s on 2x5090 -> 4126.
FAIE today: 9.02 decode (16.99x / 3.43x short), ~5.9 prefill, 1 lane. Correction: GLM-5.3-Flash Q3_K_M = 152.7 GB on disk
(~320B params), not "745B-class" as said in chat earlier.

### 2b''. Speed step 1: expert placement re-profiled (2026-11-03 09:20-09:55)
- Profile: `engine/glm/build_route_corpus.py` -> 46 chat prompts (EN, code, business, Arabic, 12 Quran-verse prompts from
  `research/quran`), none from the served bench. `G2_PROMPTS=route_corpus_20261103.txt G2_RSTAT_SAVE=1 faie_glm2.exe x 128`:
  5842 tokens, **12.23 tok/s decode, VRAM expert hits 80.2%** (adaptive cache warms over a long run). Counts added to
  `route_counts.bin` (backup `route_counts.bin.bak_20261103_pre_profile`). Log `engine/glm/route_profile_20261103.txt`.
  Correction: "12960 counts" printed at load = table size (45 x 288), not samples.
- Served bench after restart (same 4 prompts x 400, via :8310), logs `bench/runs/faie_glm_served_20261103_v2_{cold,warm}.txt`:
  | | decode tok/s | e2e tok/s | code-prompt decode |
  |---|---|---|---|
  | before (08:45) | 9.02 | 7.13 | 5.85 |
  | after, cold | **10.68** | **9.29** | 9.80 |
  | after, warm (2nd pass) | 10.24 | 8.77 | 8.75 |
  Gain +18% decode, +30% e2e. Warm pass not faster (cache churn between topics); report cold as the headline.
- Against order target 13.6: **1.27x short**. Against closest-rig bar 30.94: 2.90x short.

### 2c. Decomposition toward 13.6 and 30 (LABELLED ESTIMATE, linear model, assumes CPU lane and GPU do not overlap)
From run 1: 103 ms/token; CPU lane busy 1.38 s over 18 steps = ~77 ms/step at 44.9% VRAM misses; GPU rest ~26 ms.
So t_step ~ 26 + 171 * miss_rate ms.
- 13.6 tok/s = 73.5 ms -> miss <= 28% (VRAM hits >= 72%, now 55%). Levers: re-profile routes on a real served corpus
  (current profile = 12,960 counts); smaller expert slots (Q2 cold copies) to fit more; overlap CPU lane with GPU layers.
- 30 tok/s = 33 ms -> miss <= 4%: not reachable by caching alone at ~40% capacity. Needs MTP (blk.45 head): at ~2 accepted
  tokens/step the step budget is 66 ms -> hits ~77%. MTP acceptance is UNMEASURED.
- Prefill: batched 8 tokens a forward, BUILT 2026-11-03 (section 2d).
- 16-lane continuous batching: BUILT 2026-11-03, section 2d.

### 2d. Batched prefill, then 16 lanes (2026-11-03 10:30-11:30, built ONE AT A TIME, each gated before the next)
Backups: `engine/glm/{faie_glm2.cu,.exe,glm_cpu.cpp,.h}.bak_20261103_prefill` (before), `.bak_20261103_step1green` (after
step 1), `serve/faie_glm_server.py.bak_20261103_lanes`. FAIE2 is not under git (ignored by E:\ABU), the backups are the record.

**Step 1, batched prefill.** Shared row interface: a forward carries n rows (token, lane, position; host-mapped block copied
to each card by `k_rows`). Every GEMV takes the n rows; row kernels take a grid row each; KDA conv + recurrence scan each
lane's rows in order; MLA writes every row's latent row before any row attends (causal in the chunk); MoE router/top-k per
row, GPU experts per (row, slot), CPU lane takes ONE job per forward and reads each distinct missed expert once for all its
rows (`glm_cpu.cpp` `cpu_rows`, per-pair arithmetic = the one-row job's); logits only on the chunk's last row; CUDA graph per
row count captured on first use. `G2_CHUNK=1` = token by token. GEMV is per-row bit-identical at any row count
(`faie_core.cuh`: "All run the same per-token ops"). Wait chains lengthened (CPU 32 x 0.6 s, hop 64 x 0.6 s): a first
corpus run collapsed (slowest CPU job 1.2 s, then GPU1 hop timeout at prompt 8); the rerun did not reproduce it.
- Gate A, `G2_CHUNK=1 gate_chains.py run`: 4/5 PASS 16/16, prompt 0 the same near-tie chain as baseline, token for token.
- Gate B, chunked `gate_chains.py run`: identical to A. Corpus: 10 longest lines of `route_corpus_20261103.txt` (368..38
  tokens) + 16 generated: **10/10 identical** chunked vs `G2_CHUNK=1`. Serve gate (`gate_serve.py`): 4/6 = baseline.
  Logs `engine/glm/gate_prefill_20261103.txt`, `gate_prefill_C8b_20261103.txt`, `gate_serve_prefill_20261103.txt`.
- 368-token prompt (corpus line 0), TTFT / prefill tok/s:
  | path | CPU threads | TTFT | prefill tok/s |
  |---|---|---|---|
  | token by token (old) | 8 | 33.3 s | 11.05 |
  | chunk 8 | 8 | 16.7 s | 21.98 |
  | chunk 8 | 16 | 13.8 s | 26.64 |
  | **chunk 8 (new default)** | **24** | **12.3 s** | **29.87** |
  | chunk 8 | 32 | 11.7 s | 31.46 |
  Default CPU lane threads 8 -> 24 (per-element CPU math is thread-count independent; leaves cores for host/promoters/HTTP).
- Served (`bench/faie_glm_served.py 400`, log `bench/runs/faie_glm_served_20261103_v3_prefill.txt`): decode **12.06**
  (was 10.68), e2e **10.64** (was 9.29), TTFT 0.8 / 4.6 / 4.9 / 6.3 s (was 4.2 / 9.0 / 27.9 / 4.8 s).

**Step 2, 16 lanes.** Per-lane KDA S + conv history and MLA cache (`G2_LANES`, serve default 16, CLI 1); a forward holds up to
16 rows (GEMV launches of 8); KDA blocks take one lane's run of rows, runs of different lanes in parallel. `--serve` is a
continuous-batching scheduler: request lines `R <rid> <max> <stops> <prompt>` -> `T <rid> <id>`, `END <rid> ...` (the old
id-less form still works); each forward = one decode row per running lane, then prompt chunks (<= 8 rows a lane, oldest
first). HTTP front now concurrent (reader thread dispatches per request id). Lane state costs ~134 expert slots per card
(GPU0/1 2303/2307 -> 2169/2179).
- Solo: `gate_chains.py run` 4/5 = baseline (log `gate_chains_lanes_20261103.txt`); `gate_serve.py` 4/6 = baseline.
- `gate_lanes.py gate 32` (16 corpus prompts, solo chains, then 5 and 16 at once, 32 tokens each):
  `G2_ADAPT=0` **5/5 and 16/16 identical**; adaptive cache on (serving default) **5/5 and 16/16 identical**.
  Logs `gate_lanes_adapt0_20261103.txt`, `gate_lanes_adapt1_20261103.txt`.
- `gate_lanes.py bench 128` (log `engine/glm/bench_lanes_20261103.txt`; inter-token = per-lane gap between its tokens):
  | N | aggregate tok/s | per-lane decode median | inter-token p50 / p95 | TTFT p50 / p95 |
  |---|---|---|---|---|
  | 1 | 10.30 | 10.96 | 88 / 129 ms | 0.8 / 0.8 s |
  | 4 | 12.42 | 4.14 | 180 / 265 ms | 14.2 / 15.0 s |
  | 8 | 22.32 | 3.37 | 281 / 494 ms | 8.0 / 11.8 s |
  | 16 | 23.52 | 1.91 | 517 / 592 ms | 11.6 / 32.9 s |
- Served after restart (same 4 x 400, one at a time): run 1 8.68 decode (first request 5.08 just after load), run 2
  **11.31 decode / 10.22 e2e** (logs `bench/runs/faie_glm_served_20261103_v4_lanes{,_run2}.txt`); ~6% under step 1 =
  the slots given to lane state. HTTP smoke, 4 concurrent via :8310: 409 tokens in 23.7 s = 17.27 tok/s aggregate.
- Against the order: aggregate grows 2.3x from 1 to 16 lanes, not ~N: cold experts are read from RAM per forward and
  lanes rarely share them (CPU lane ~25 GB/s). N=4 TTFT is long because decode rows go first and two lanes' 8-row chunks
  fill the 16 rows. NOT MET: N=8 bar 90.33 (4.0x short).

## 3. Universal + multi-brain (universal session, 2026-11-03 11:40-23:15)
**Multi-brain: DONE.** `serve/brains_scan.py` -> `serve/brains.json` (24 models on E:/G:, arch/layers/experts/bytes read from
their own headers; FAIE engine + budget per arch), `serve/BRAINS.md`. :8310 (`fn_server.py`, config `fn_backends.brains.json`)
lists every registered model in `/v1/models` (`loaded` + `faie` card) and answers 503 `brain_not_loaded` for a registered
brain that is down (no silent fall-through to GLM). Proof: qwen3.8-27b-faie2 (GPU1 :8300) + qwen3.8-flash-next-faie2fn
one-card (GPU0 :8311) answered through :8310 at once (22:21, 22:32 window run by a Codex agent; re-checked 22:50: both
"Jupiter"). Now serving: those two brains; **GLM is down** (since 21:31, not by this session). GLM + a second brain at once
needs GLM started with a larger `G2_RESERVE_MB` on one card. Watchdog GLM-mode revive now uses `fn_backends.brains.json`.

**Flagship V4.1 (`engine/ds41/`, README there): tensor map + reference module + quantizer BUILT, first token PROVEN on CPU.**
- Tensor map: 95,819 / 95,819 expected tensors, 0 shape/dtype mismatches (`TENSOR_MAP_2026-11-03.md`).
- `ds41_ref.py`: FAIE's own V4.1 forward (hc 4 + Sinkhorn, Engram hashing + rows from disk, window + compressed sparse
  attention + two-level indexer, sqrtsoftplus top-6, FP4/FP8 exact, activation quant simulated). Engram layout gate: compressed
  vocab 99,092 and prime buckets = table rows exactly. "The capital of France is" -> **" Paris. In the"** (" Paris" -0.287).
  Speed: **0.0020 tok/s** (CPU, full recompute, ~470-526 s a forward, ~20 GiB experts read per forward). Not a serving path.
- `exl3q.py` (EXL3 recipe, own code): 4/4 gates; 2/3/4-bit Gaussian MSE 0.0716/0.0184/0.0047, LDLQ halves proxy loss,
  real V4.1 expert slice 0.0720/0.0185/0.0048. CPU Viterbi = reference only; the 46 G expert weights need the GPU kernel.
- **G: is USB** (Insignia NS-PACS2B25, disk 4), not NVMe; ~37 MB/s seen under two readers. The study's NVMe tier for Engram
  (188.8 GiB) and cold experts must move to internal NVMe (E: 9100 PRO, 228 GB free) before speed work: Ahmad's call.
- NOT done: the GPU path (CUDA module on faie_core + GLM slots/CPU lane/rows), route profile, calibration Hessians, the pack.
  Next: per-layer CUDA module gated against `ds41_ref.py` dumps (README "Next").
- Order step 3 (Ornith 1.5, qwen35moe): not started; registered as planned.

## 4. Brain, AHMAD-1 gate status
No brain file changed since Nov 1. Champion record conflict: the order says `soup_90_10` v4 (0.9529, 4K) stands, but
`02_PROJECTS/AHMAD-1/HANDOFF-2026-10-17.md` says `soup_80_20` (gate 0.9647) is champion and soup_90_10 tied the old champion at 0.9529.
Both are trained at 4K context. By the 2.5-point rule the bar is 0.9779 if soup_90_10 stands; no candidate on file exceeds 0.9647.
Brain work does not touch engine code.

Settled by Ahmad 2026-11-03 (re-issued order): **soup_90_10 v4 (0.9529, 4K) stands.** Bar = 0.9779 on the full gate.
soup_80_20's 0.9647 does not clear it -> recorded as not beating the champion. No brain candidate run this session.

## Asked of Ahmad
1. ~~Stop Maya?~~ Answered: stopped for good 08:18.
2. ~~Which brain?~~ Answered: soup_90_10.
3. As admin, disable the `FAIE2-glm` logon task (optional; the script already refuses).
4. DeepSeek-V4.1-Flash GSQ on `E:\ABU\MODELS\llm` is shards 1-2 of 6 only (a stalled download). Not needed: order 3 quantizes
   from the master on G:. Leave or delete, your call.


## Codex recovery 2026-11-03 (in progress; no speed win accepted)
Ahmad authorized repairing existing unfinished files and restarting the stale FAIE front. Existing non-FAIE inference processes may be stopped.
- Recovered :8312; host health verified HTTP 200 at 21:15. Only FAIE inference engine observed at 21:16.
- serve_glm.ps1: serialize lifecycle commands, adopt an existing FAIE listener, set expect_up after PID creation, clear before stop; remove unreachable competitor launch tail; allow 900s load.
- faie_glm2.cu: flush control replies before the no-inference-row continue (STATS previously buffered indefinitely); additional shutdown diagnostics. Built faie_glm2_codex.exe and installed with prior executable backed up. Source diagnostics also built separately as faie_glm2_shutdown.exe; installed executable is the control-flush build.
- pi_row.py: single-load chain gate, validate complete chain output, preserve engine-phase partial results, record settings, close power samplers; lifecycle output goes to a file rather than pipes inherited by detached Windows children.
- faie_glm_server.py: exit if engine dies, allowing watchdog recovery.
- brains_window.ps1: repaired Front replacement and Keep semantics, validate replies and health; NOT executed yet.
- codex_baseline_fixed: G2_LOCK=0, G2_PIN=0. All five chains identical to prior FAIE baseline (4/5 saved external reference); lanes 5/5 and 16/16 identical to solo. Prefill 25.812 tok/s; aggregate N1/4/8/16 9.208/8.685/18.660/13.402; served decode 7.233, e2e 6.315. This is below historical results and is NOT a claimed improvement. Complete row: bench/runs/pi_rows.jsonl; partial evidence: codex_baseline_fixed_20261103_130024.partial.json.
- 21:16 started codex_locked with G2_LOCK=1 and G2_PIN=0 to isolate locking versus the unlocked baseline. Do not overlap GPU work until this process finishes and restores serving.
- Still unfinished: accepted pi gains, CPU pinning comparison, actual two-brain :8310 proof, DeepSeek V4.1 first token. DS41 reference PID 27908 remains from Claude; this chat has not resumed it.


## Codex evening optimization update (2026-11-03; NOT DONE)
Ahmad's explicit target: fast loading, correct operation, minimum 50 tok/s. Treat this as single active request, not aggregate. Not achieved.
- Discovered watchdog interference: it could revive FAIE during GPU benchmarks after a stale health/intent check. Two engines were observed concurrently. Affected timings are invalid; the locked full run failed its served phase (502) and is not an accepted pi row.
- Fixed watchdog.ps1 to check the expect flag again in ReviveGlm and honor GPU_EXCLUSIVE.lock. Scheduled watchdog is paused only during controlled windows and restored afterward.
- Retain rotated GLM logs on startup; HTTP requests while loading now return 503 instead of dereferencing engine=None; engine-exit diagnostics include the code.
- Harness now requires actual READY before announcing startup success. Added explicit startup timing and separate-executable support. Guard against inherited Windows capture pipes remains in place.
- CPU thread probe (real blk.3 MoE tensors, 192 jobs, equal outputs): 8/12/16/24/32 threads = 1.0107/1.1377/1.1603/1.0402/1.2365 ms/job. Small single-run difference; no default thread change accepted. Evidence bench/runs/cpu_thread_probe_20261103.txt.
- Optional G2_CACHE_GUARD candidate: control 9.7298 vs guard 10.3242 decode tok/s (+6.11%), identical five baseline chains and paired 512-token outputs. Transfers essentially unchanged (8137 vs 8134), startup 34.06 vs 66.24 s. Screening only, not accepted as regression-free. Evidence bench/runs/cache_screen_20261103.json. Default remains off.
- Optional G2_LOCK_COALESCE candidate: repeated-load startup control 33.49 s vs candidate 84.97 s; short decode 14.53 vs 12.95 tok/s; both identical to five baseline chains. Rejected on startup and decode regressions; stopped the remaining repeat runs. Evidence bench/runs/startup_screen_20261103.json. Default remains off.
- Experimental source and separate executables retained. Established control-flush executable restored from faie_glm2.exe.bak_pi_codex_cache_guard for serving. Preserved the tested candidate with a dated .bak_screened copy.
- English/Arabic serving verification and final health check are the next step. Automatic recovery must be running again afterward.
- No accepted >=3.14159% no-regression pi gain yet; 50 tok/s, actual 2-brain :8310 proof, and DS V4.1 first token remain unfinished. Do not claim completion.


## FINAL LIVE BATON — Codex continuation (2026-11-03)
Read BATON_CODEX_2026-11-03.md first; it supersedes stale live-state notes above. Read FAIE-LEARNING-SYSTEM.md for the user's expanded recursive learning / authorized security / vision / cinematic and game-build objective.
User explicitly selected fast 27B as default and set required minima GLM 30 / DeepSeek 50 single-request tok/s; requested a fresh chat that continues until achieved. These large-model speed targets remain unfinished.
Default :8310 now backend faie2, verified omitted-model request returns qwen3.8-27b-faie2. Loaded brains: 27B :8300 PID18928 on GPU1; Flash-Next :8311 PID45704 on GPU0; front PID48360. Watchdog Running; GLM :8312 intentionally down; DS CPU oracle PID27908 remains suspended. Recheck all PIDs.
Major successful fix: FN_ONE_CARD overrode visibility and forced both brains onto GPU0. Correct UUID assignment and faster-link placement now use both cards. Dense 27B four-prompt decode 107.3–333.3 tok/s on GPU1 (over 50 in every tested case); sparse 20.2–36.3 on GPU0. Raw evidence in bench/runs/multibrain_link_speed_20261103.json. Do not present 27B speed as GLM/DeepSeek speed.
Fixed cross-prompt recurrent snapshot reuse without matching live attention memory in both Qwen wrappers. Reloaded and single post-fix palindrome outputs match initial uncached results. Complete A->B->A and spec/plain parity on real GPUs next. Offline suite 22 run: 21 passed, 1 skipped (optional gguf package).
Recent 40B candidate identified as Recursive Flint (official Oct18 announcement); not verified best overall, not downloaded or integrated. Current installed GLM is GLM-5.3-Flash, not flagship GLM-5.3. Official links and limitations are in baton. Harness²/RRSI verified as harness-level improvement methods; no autonomous learning or GRPO/vision pipeline implemented yet.
