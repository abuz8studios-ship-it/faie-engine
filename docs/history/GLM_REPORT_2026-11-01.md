# FAIE2 GLM — where it stands, and why 30 tok/s never happened

Date: 2026-11-01, written by Claude (Opus 5.5) from the transcript, the files on disk, and a read-only check of the live box. **Private: never post.** No new speed numbers were measured for this report. Every tok/s figure below comes from a proof file or log on disk. Anything I worked out by arithmetic is labelled as an estimate.

## 1. The short answer

- **There was never a working 30 tok/s on GLM.** The "30" comes from Claude's July FAIE engine, which ran GLM-5.2-REAM Q2_K and recorded 32.3 tok/s. To get that number, the run fed the **same token 40 times**, so every expert it needed was already in VRAM. That engine's text was garbage: "Paris" ranked about 69,775th out of 154,880 tokens. When it had to fetch experts for real, varied text, it ran **1.4–1.8 tok/s** (`reference/faie/faie_honest_proof.json`). The July handoff called 32 tok/s "throughput already proven". That wording turned a lab number into an expectation, and that's on Claude.
- **The promise made in this session was "40–80 tok/s".** Muse made it at 04:17 on 10-31, and it was wrong when it was made. GLM-5.3's experts take about 148 GB, and the two cards have 64 GB. FN gets 180 tok/s because all of its experts fit in VRAM. GLM's don't, so GLM can't take the same path.
- **What actually got built:** FAIE-GLM, a native engine that is exact against the reference. It went from 0.079 to **1.512 tok/s**. The llama.cpp carrier does 2.91 tok/s next to FN, and 4.45 with the whole box to itself.
- **Why the native engine is stuck near 1.5:** it copies about 4.1 GB of expert weights over PCIe for every token. At the measured 29 GB/s, that limits it to about **7 tok/s even with perfect kernels**. Today, 59% of each step is spent moving weights.
- **Ahmad, you were right that something was missed.** Three things in section 5 were never tried, and one is a cheap test.

## 2. The last session

| | |
|---|---|
| Agent | **Muse Code**, model `muse-spark-1.3-contributor` (reasoning: max), in the unrestricted permission profile |
| Transcript | `C:\Users\wirec\.local\share\muse\sessions\2026\10\30\01a18eb3-5a87-7252-8057-8d84963984cb\session.jsonl` (68.6 MB, 63,404 records) |
| Ran | 10-30 17:29 to 10-31 15:32 (24 user turns, 35 runs) |
| Ended | `exit_reason: incomplete` at 15:32:27, the same minute Muse auto-updated. A fresh Muse session opened at 15:32:19 and did nothing. |
| Handoff | [HANDOFF_FAIE_GLM_2026-10-31.md](../MISSION_CONTROL/ABUZ8-BRAIN/03-SESSIONS/HANDOFF_FAIE_GLM_2026-10-31.md) |
| Logs | [12_STAGE1_CUDA.md](product/12_STAGE1_CUDA.md), [SHIPLOG_APPLIANCE_2026-10-30.md](SHIPLOG_APPLIANCE_2026-10-30.md), `MISSION_CONTROL\ABUZ8-BRAIN\03-SESSIONS\PACK_2026-10-31.md` |

What it did, in order:

1. **10-30 evening: appliance v1.0.** It wrote product docs 7–10 (appliance, universal, frontier, ultra map). It built a portable, self-contained zip (152 MB; exit test PASS at 173.5 tok/s). The watchdog passed its kill test. It downloaded the MTP head (Q8_0). It added the abliteration switch: a `k_steer` kernel that leaves output bit-identical when off; a scale of 0.08 is recommended. Trajectory logging is on. It deleted the public GitHub branch.
2. **10-31 01:46–03:21: GLM.** It downloaded GLM-5.3-Flash-Uncensored Q3_K_M plus the vision projector (143 GiB, sha-pinned). It repaired the architecture name in the GGUF header (`glm5next` to `glm5-next`). It served GLM through llama.cpp b11960 on :8312 behind the :8310 front door. Vision and tool calls both work.
3. **10-31 04:10–04:17:** you asked for 70 tok/s. Muse pushed llama.cpp to its ceiling (`-ngl 16`, 4.45 tok/s) and then estimated "40–80 tok/s" for a native pack.
4. **10-31 05:46–15:23: PACK Stage 1 (FAIE-GLM).** It wrote 9 numeric gates and 11 CUDA gates, all passing against the reference. `faie_glm.exe` v0 went from 0.079 to 1.512 tok/s, and the 8-token output stayed byte-identical after every change.
5. **10-31 10:34:** you said "Claude got 30, why can't you?". Muse read the July proof files and correctly found the fixed-token and skipped-expert problems. It then redefined "30" as "aggregate across 8 users with batching".

## 3. Where the "30" came from

| Source | What it really was |
|---|---|
| July FAIE `faie_30tps_proof.json` (GLM-5.2-REAM Q2_K, 380B) | 32.3 tok/s from the same seed token repeated 40 times, so 100% of experts stayed resident. The "free rollout" run (39.2 tok/s) skipped experts that weren't in VRAM; the file itself labels it **INFLATED**, and its output looped over 8 tokens. |
| July `faie_honest_proof.json` | The same engine paging experts for real: **1.37–1.78 tok/s**. |
| July handoff (`reference/faie/FAIE_HANDOFF_TO_FABLE.md`) | The kernels were exact, but the assembled model produced garbage (rank of "Paris" about 69,775). The engine never produced correct text. |
| Muse, 10-31 04:17 | "I estimate the pack lands GLM at 40–80 tok/s". No measurement or arithmetic backed it. |
| Muse, 10-31 15:23 | "~32 aggregate at batch-8 = the honest 30". This counts 8 users together and assumes batching scales linearly. For this model, it doesn't (section 4c). |

## 4. Why it didn't happen: the arithmetic

These are measured inputs (Muse's) combined by simple division. They are **ceilings, not measurements**.

**a. The size problem.** Each token wakes 8 of 288 experts in each of 42 MoE layers, which is about **4.1 GB of expert weights per token** (Muse measured 4.1–4.3 GB). All experts together take about 148 GB, and the box has 64 GB of VRAM. When FN is running, it holds 52 GB of that, which leaves GLM about 12 GB. So nearly all expert weights live in system RAM.

**b. Where those 4.1 GB can come from:**

| Path | Bandwidth | Ceiling at 4.1 GB/token |
|---|---|---|
| Copy to GPU over PCIe (FAIE-GLM today) | 29 GB/s measured (write-combined staging 19 GB/s) | **~7 tok/s** |
| Compute on the CPU where the weights already sit | DDR5-4800, dual channel: 77 GB/s on paper | **~19 tok/s** on paper, lower in practice |
| Hot experts held in VRAM, the rest on CPU (FN stopped) | VRAM 1.8 TB/s per card for the hits | about 30–37 tok/s **if half the expert reads hit VRAM**. That hit rate has not been measured. |

FAIE-GLM's 0.66 s step today breaks down as: packing 0.24 s + copying to the GPU 0.15 s + expert math 0.11 s + the rest. **0.39 s, or 59% of the step, is spent moving weights.** Better kernels can't fix that.

**c. Why batching and MTP help much less here than on FN.** On FN and the 27B, extra tokens in one forward pass reuse weights that are already loaded. GLM loads different experts for each token. With 8 tokens and random routing, a layer touches about **58 distinct experts instead of 8**, so the step reads about 7× the weights. An MTP verify pass over 3 tokens touches about 23 experts per layer (about 2.9×). Real routing overlaps somewhat more than random, so these are upper bounds. Even so, Muse's planned climb (tensor-parallel ×2, then MTP ×2, then batch-8 ×8) assumes weights are shared across tokens, and on this model they mostly aren't.

## 5. What was missed

1. **llama.cpp can keep the experts on the CPU and everything else on the GPU.** Every GLM speed test used whole-layer `-ngl 2/4/16`. The transcript has zero uses of `--n-cpu-moe`, `--cpu-moe` or `-ot`, and b11960 supports all three (I checked `--help`). At 04:17, Muse said "llama.cpp can't do that — it parks whole layers". That statement is wrong. In July, the larger 380B GLM-5.2 ran at **about 7 tok/s** in llama.cpp with exactly this kind of split (`FAIE_HANDOFF_TO_FABLE.md` §2). So the 2.91 / 4.45 baseline is probably low, but I haven't measured it.
2. **FAIE-GLM copies weights to where the compute is; it should send the compute to where the weights are.** For each expert, the activations are a few KB and the weights are about 12 MB. The 9950X has 16 Zen 5 cores with AVX-512, and system RAM delivers more than twice what PCIe does. FN's approach (GPU kernels reading pinned RAM) works when 87% of reads hit VRAM. Here about 95% of the bytes live in RAM.
3. **Profile-ranked residency was never tried on GLM.** Muse tried an LRU cache (21% hits, reverted) and a small pin (0 of 336 hits). FN's one-card mode pre-loads the experts that a recorded route profile says are used most, and that raised hits from 55.7% to 86.8% and speed from 16.7 to 37.6 tok/s. In July, routing on GLM-5.2 was concentrated: 28% of experts covered 90% of picks (`presynth_proof.json`).

## 6. The live system right now (read-only check, 2026-11-01 00:20)

| Item | State |
|---|---|
| Front door :8310 | Up. `fn_server.py`, PID 4048, running since 10-31 04:16. `/health` reports both backends "available". |
| **FN engine** | **Not loaded in VRAM.** It holds 1.5 GB on GPU0 and 6.1 GB on GPU1, but needs about 52 GB. The process has 75.8 GB of private memory. Cause not confirmed. The leading suspect is OPC-1 reloading Ornith-35B onto GPU1 (21.3 GB) at 15:32:59 on 10-31. **I did not send a test request**, because it would fight OPC-1's live model on GPU1. |
| GLM carrier :8312 | Up. llama-server PID 24900, running since 10-31 07:29, `-ngl 2`, ctx 2048. |
| **Watchdog** | **None running.** The `FAIE2-watchdog` task is in the Ready state, not Running. Its last run ended 10-31 04:36 with exit code 0xC000013A (forced close). The watchdog banner stopped at 15:32:37, when the Muse session closed, because Muse was running the watchdog loop inside its own session. The `FAIE2-glm` task has never run; it waits for a logon. |
| OPC-1 | Running again: Ornith-35B-A3B on GPU1 (:8111) and nomic embeddings (:8121). |
| Reboot | Still pending. Last boot was 10-30 15:55, so the Defender exclusions and the new watchdog code are not active yet. |
| Hardware | Ryzen 9 9950X; 4 × 32 GB DDR5-4800; both 5090s headless (no display attached, confirmed). |

## 7. What's next (my order)

1. **Decide who owns GPU1: FN or OPC-1's Ornith.** They can't both stay resident, and right now FN is the one losing. *Ahmad's decision.*
2. **Bring a watchdog back.** Either rerun the `FAIE2-watchdog` task, or reboot, which is pending anyway and starts both FAIE2 tasks.
3. **Re-measure GLM on llama.cpp with experts on the CPU** (`-ngl 99 --n-cpu-moe <N>`, then tune N). Run it with FN up and with FN down, twice each. This is the cheapest test of the biggest missed item. If it wins, it becomes the new baseline FAIE-GLM has to beat. It needs FN stopped for the FN-down runs, so *Ahmad's OK*.
4. **Redesign the FAIE-GLM MoE path before more kernel work.** Compute cold experts on the CPU, and keep route-profiled hot experts on the GPUs. Hold off on Muse's planned tensor-parallel step: it targets the 0.11 s of GPU math, not the 0.39 s spent moving weights, and GPU1's link is PCIe 4.0 x8, half the speed of GPU0's.
5. **Agree on what "30" means.** One user at 30 tok/s with exact Q3 output is at the edge of what this box's memory can deliver. It would need FN off, about half of expert reads served from VRAM, the CPU computing the rest, and probably MTP on top. "30 across many users" needs batching, and batching gives less here than Muse's map assumes. I won't promise either until step 3 and a hit-rate measurement are done.

Not GLM, still open from the session: the MMLU/GSM8K gates for the abliteration switch, a name for the release repo, and the reboot.

## 8. Addendum (2026-11-01, later): measured on the box

**RAM bandwidth, measured twice** (my AVX-512 probe: 4 GB buffer, 16 and 32 threads):
- Sequential reads: 50.8–52.4 GB/s in round 1, 48.8–51.4 GB/s in round 2.
- Expert-shaped reads (336 random 12 MB slices = one GLM token, 4.23 GB): 51.2–53.3 GB/s in round 1, 50.3–52.8 GB/s in round 2, which is **80–84 ms per token**.
- DDR5-4800 is 77 GB/s on paper; this box delivers about 51 GB/s, which is 66% of that. So reading every expert from RAM limits GLM-5.3 Q3 to **about 12 tok/s** (section 4 said about 19; that was the paper figure).

**What 30 tok/s requires on GLM-5.3 Q3_K_M** (arithmetic using the measured 51.5 GB/s):
- 30 tok/s leaves 33 ms per token. RAM can deliver 1.72 GB in that time, so the other **2.4 GB of the 4.1 GB must come from VRAM**, meaning at least 58% of expert reads hit VRAM.
- In GLM-only mode, about 59 GB of VRAM is free for experts, which is 40% of the expert bytes. So the most-used 40% of experts would need to receive at least 58% of picks.
- Muse's own logs suggest the skew is there:
  - A 16-slot-per-layer LRU cache (5.6% of experts) caught 21% of reads, about 4× what random routing would give.
  - Back-to-back tokens shared 1.31 of their 8 experts per layer; random routing would share 0.22.
  - Muse read this as "uniform churn" and dropped the idea. But the sample was **8 tokens of one prompt**, and the numbers point the other way.
- **Still not measured:** a real route profile over hundreds of varied tokens.

**Memory fit, measured:**
- The GLM files are 152.7 GB. The box has 125.6 GiB of RAM plus 64 GiB of VRAM.
- GLM fits in fast memory only when FN is off and OPC-1's Ornith (21 GB of VRAM on GPU1) is small or off. Otherwise part of each token's experts comes from the NVMe drive.
- Right now FN's process holds 75.8 GB of private memory, but its working set is about 0 GB and the pagefile shows 41.8 GB in use. FN is paged out, so it isn't really serving.
- Windows has committed 183.4 GB of its 190.4 GB limit.

**P2P levers:**
- ReBAR is **already on** for both cards (BAR1 = 32,768 MiB each).
- The rtx-p2p registry key is undocumented on Windows WDDM. Even if it worked, it would only speed up GPU-to-GPU traffic. That traffic is 0.05% of FN's time per token, and nothing on GLM's critical path crosses between GPUs. **P2P is not a lever for 30 tok/s.**

**Rough estimates for other ~140 GB MoE models** (from published parameter counts, not measured): DeepSeek V4 Flash (284B total / 13B active) reads about 3.2 GB of experts per token at ~4 bits per weight, which puts its all-RAM ceiling around 16 tok/s and needs about 47% VRAM hits for 30. At IQ3_XXS (112 GB), that drops to about 2.5 GB per token, about 20 tok/s all-RAM, and about 31% hits. **The rule for any MoE model:** tok/s ≈ 51.5 GB/s ÷ (expert GB per token that miss VRAM).

## 9. Built and measured, 2026-11-01 night (full plan: [13_GLM_30.md](product/13_GLM_30.md))

GLM-5.3 on llama.cpp b11960, with FN and OPC-1 off. Same oracle prompt, warm decode, two runs each, correct answer every time:

| Setup | tok/s (two runs) |
|---|---|
| Old baseline (`-ngl 2`, next to FN) | 2.91 |
| Experts on CPU, everything else on GPU | 10.20 / 10.36 |
| Experts of 15 layers on the GPUs, 27 on CPU | 13.63 / 13.93 |
| Same + GLM's MTP head drafting 3 | **16.67 / 17.16 (5.8×)** |

Also fixed and built tonight:
- **Muse's sampler bug.** `fg_sample` sorted the whole 154,880-token vocabulary with a nested loop, about 20 s per sampled token. It now uses `std::stable_sort`, and the sampled path runs 1.24 tok/s instead of 0.05. The greedy chain is unchanged (gate re-run).
- **Route logging in faie_glm** (`FG_ROUTE_LOG`) and `route_profile.py`.
- **Mode law:** `appliance\mode.ps1 glm|fn`. One file, `serve\logs\mode`, decides the setup, and FAIE2.cmd, serve_glm.ps1 and the watchdog all follow it.

What stands between 17 and 30:
- llama.cpp keeps **27 ms of fixed cost** per token.
- It can only place experts a whole layer at a time.

The 30 path needs hot experts resident in VRAM for every layer, with the CPU computing the cold ones in place at the same time, and the fixed cost cut to FN class (FN does a whole Flash-Next token in 5.4 ms).

OPC-1 closed itself around 00:33; its gateway's last line is 00:33:06, before any change from this session. It is still off so GLM can have the box.

## 10. Served and proven, 2026-11-01 02:00

- **GLM mode is live.** :8310 serves `glm-5.3-flash` from the :8312 hybrid server, and the FAIE2-watchdog task is Running and follows `serve\logs\mode`.
  Switch with `appliance\mode.ps1 glm|fn|status`.
- **Honest served speed on new questions:** 11.43 / 13.24 / **13.62 tok/s** after warm-up, against 2.91 before (4.7×). An easy repeated prompt gives 16–17.
- **Route profile:** an adaptive per-expert VRAM cache serves 91–94% of expert reads at 30–40% capacity, on held-out prompts.
  This is the measured basis for 30 tok/s. The engine that uses it (no duplication, cold experts on the CPU) is the next build.
- **Muse's sampler bug is fixed**, and the CPU cold-expert kernel is built and gated at 46 GB/s.
- **llama.cpp's built-in `--moe-cache-mib` is a trap on this box** for fresh prompts (2.3–4.3 tok/s).
