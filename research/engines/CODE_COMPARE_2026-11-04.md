# FAIE against the donors: code comparison, 2026-11-04

Private. Not for posting. Ahmad's rule: compare the code, take their published numbers as the bar, test only FAIE.
No rival engine was run for this file. No GPU work was done, and the live brain was not touched.

Labels:
- **Code:** read in the source, with the file named.
- **Our log:** recorded on this PC in our own run files.
- **Published:** the other project's own claim, not measured here.
- **Derived:** arithmetic on the numbers above it.
- **Open:** not proven. It needs a test on FAIE.

## Short version

1. **GLM's speed problem is the CPU lane.** In our 9.70 tok/s run it was busy 1.38 s of 1.55 s of decode (derived, 89%). The GPU kernels are not what holds GLM back.
2. **GLM has a harder limit than speed: 2,051 tokens of context.** `MAXCTX` is capped because the GPU indexer was never built (`engine/glm/faie_glm2.cu`). Agents need 16K or more, so this comes first.
3. **Our cache looks like it is churning.** 111,849 promotions turned over about 4,610 slots 24 times in 5,842 decoded tokens (our log, derived). Hits stayed at 80.2%, against 91-94% in the older offline study.
4. **Flash-Next has no drafter.** `faie2fn.cu` has no draft code. The 27B engine already has DFlash2, and the Flash-Next MTP block is on disk.
5. **27B and Flash-Next still serve one request at a time.** GLM already has batched rows and lanes, gated identical to solo.
6. **DeepSeek has no GPU engine.** GLM's parts cover some of it, not all.
7. **This PC differs from PolyStrata's rig in both directions.** We have twice the VRAM and far less RAM speed, so copying their design alone will not reach their number. Our route is VRAM hits.

## GLM: FAIE against PolyStrata

| Part | FAIE | PolyStrata | Label |
|---|---|---|---|
| Context | 2,051 maximum, no GPU indexer | 32K tested | Code, Published |
| Single-token speed | 80-103 ms a token; served 11.67 tok/s | 19 ms a token, 59-66 tok/s with guesses | Our log, Published |
| VRAM experts | 4,610 slots on two cards, 38% of experts, 11.93 MB each | 2,470 slots on one card, about 20%, 8.35 MB each (derived from 19.2 GiB) | Our log, Published |
| Hit rate | 55.1% cold, 80.2% over 46 prompts | 50% to 59% | Our log, Published |
| CPU expert rate | 23.4 GB/s, then 12.5 GB/s over the long run | About 127 GB/s (derived: 168 experts x 8.35 MB in 11 ms) | Our log, Derived |
| CPU expert maths | Float AVX-512 row dots, `glm_cpu.cpp` | Integer dots with 8-bit activations from ggml, `cpu_experts.cpp`; llama.cpp's Q3_K path is AVX2 | Code |
| CPU workers | OpenMP, three parallel regions a job | Its own pool on atomics, `cpu_experts.hpp` | Code |
| Cache rule | LRU; promote after 2 misses; up to 8 a token per card | Count recent tokens; replace only an expert chosen less than half as often; up to 16 in flight | Code, Published |
| Swap | Victim nulled first, so both experts can miss while the copy runs; three blocking copies per victim | Asynchronous follower thread with events | Code |
| Draft | None | Draft block plus repeat lookup, gated by whether it pays | Code |
| Prompt reading | About 30 tok/s on 368 tokens, 16 rows a forward | 820 tok/s, 1,024 tokens a batch | Our log, Published |

### The hardware truth

- **Our RAM:** four 32 GB DDR5 sticks configured at 4,800 MT/s. On two channels that is 76.8 GB/s in theory (derived). Our own CPU gate reached 46 GB/s.
- **Their RAM:** a Xeon cloud machine. They state that CPU experts come at the speed the machine's memory is read.
- **What follows:** their 50% hit rate would be far too low here. Half of 336 experts at 46 GB/s is 44 ms a token on its own (derived, at our 11.93 MB).
- **What 66 tok/s needs here:** about 15 ms a token. If the GPU part fell to their 6 ms, about 90% hits at 46 GB/s would fit (derived estimate, not a promise). Our two cards hold almost twice their share of experts, so this is reachable on paper. Our best live figure is 80.2%.
- **For Ahmad to check:** the part number `KD5BGUA80-60A300I` may mean the sticks are rated above 4,800. I have not confirmed that. Four sticks often cannot hold a faster profile, so any BIOS change is his call.

### Job cost looks fixed (Open)

| Run | Experts a job | Time a job |
|---|---:|---:|
| 15 tokens | 3.6 | 1.84 ms |
| 46 prompts | 2.1 | 2.00 ms |

- Fewer experts did not make a job shorter. At 46 GB/s, 2.1 experts should take about 0.55 ms (derived).
- Codex's probe also found no gain from 8 to 32 threads (1.01-1.24 ms a job, one run each).
- Suspects: OpenMP wake-ups, serial sum loops, memory limits, or page faults. The slowest job took 2.1 s, which points at page faults in that run.
- None of these is proven. A CPU-only bench on FAIE can separate them without touching the GPUs.

## Flash-Next

| Part | FAIE | Donor | Label |
|---|---|---|---|
| Plain decode | 181, two 5090s | MegaCapybara 498 with DFlash2, 440 with MTP, one 5090, 2-bit Tiny | Our log, Published |
| Drafter | None; only edit speculation | DFlash2 or MTP | Code, Published |
| Parts already ours | 27B's DFlash2 code in `faie2.cu`; `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` on disk | | Code |
| Concurrency | One request | Batched slots in Strata; 993 total at 8 agents claimed by MegaCapybara | Our log, Code, Published |
| 262K depth | 48.8 tok/s | Strata 62.6 at Q2_0, other setup | Our log, Published |
| Depth parts | Indexer kernels and parking exist | Radix top-k, compressed KV, resident window | Code |

## 27B

| Part | FAIE | Donor | Label |
|---|---|---|---|
| Decode | Code 323 with DFlash2, Q6_K | MegaCapybara 537-540 Tiny, memory overclocked 20% | Our log, Published |
| Weight kernels | 6-bit and below K-quants; no 4-bit kernels; no FP4 code | Native FP4 and FP6 stated; TensorRT source for sm120 | Code, Published |
| Context | 65,536 | About 262K published on one 5090 at 4-bit | Our log, Published |
| Concurrency | One request | 2,782 total at 12 agents claimed | Our log, Published |

## DeepSeek

| Part | FAIE | PolyStrata | Label |
|---|---|---|---|
| Engine | CPU reference and quantizer only, 0.002 tok/s | GPU engine, 48-56 tok/s published | Our log, Published |
| Model file | V4.1 master on USB G:, about 37 MB/s seen | V4 Flash UD-IQ2_XXS GGUF, 90.9 GB | Our log, Published |
| Reusable from GLM | Row interface, expert slots, CPU lane, four-stream hyper-connections | | Code, needs porting |
| New kernels needed | Window attention, compressed rows, indexer, token-chosen experts for the first layers; Engram for V4.1 | `kernels_dsv4.cu`, MIT | Code |

PolyStrata's file and our master are not the same model version. Which one we serve is Ahmad's choice.

## Windows, all engines

- Large pages: not used in `faie2.cu`, `faie2fn.cu` or `faie_glm2.cu` (Code, zero matches). Strata has them.
- Batched copies: `cudaMemcpyBatchAsync` is not used (Code, zero matches). Strata has it.

## Where FAIE already leads or matches

- Two-card hop down to 2.8 µs with no CPU in the path (our log). PolyStrata's docs cover two cards on Linux.
- Gates: greedy chains compared token by token, lanes proven identical to solo (our log). PolyStrata says its cache swaps can change last digits.
- GLM's batched rows and 16 lanes already pass those gates (our log).
- Tiled GEMV, PDL launches and one graph per forward already exist. No gap was found in this reading, but no kernel-level timing comparison was done.

## Work order, FAIE only

Each step is a before/after on FAIE, twice, with its gate passing.

| # | Work | Why first | Needs |
|---|---|---|---|
| 1 | CPU-only bench of the GLM lane, then fix the job cost | Biggest share of the token | CPU only, no GPU window |
| 2 | GLM GPU indexer, lift 2,051 | Agents cannot use GLM without it | GPU window |
| 3 | GLM cache: replace LRU rule, keep the victim until the new expert lands | Hits are the route to speed on this RAM | GPU window |
| 4 | GLM repeat lookup, then draft block | Forward already takes several rows | GPU window |
| 5 | Flash-Next drafter from 27B code | Closes the largest Flash-Next gap | GPU window; DFlash2 licence check |
| 6 | Batched slots on Flash-Next, then 27B | One request is the wall for agents | GPU window |
| 7 | 4-bit kernels | 27B and Flash-Next speed and depth | GPU window |
| 8 | DeepSeek GPU engine | After GLM's parts settle | Ahmad's model choice |
| 9 | GLM prompt reading in large batches | 27x gap, after the above | GPU window |

Our own GPU tests still need a window, because the cards hold the live brain. That window is for FAIE only.

## Not covered

- `faie_core.cuh` was not compared line by line against donor kernels.
- MegaCapybara has no public source, so every line about it is its own claim.
- PolyStrata's `kernels.cu`, `fattn.cu` and `deepseek4.cpp` were not read in full.
- The GPU share of a FAIE token is only inferred: about 11 ms from the 9.70 run.
