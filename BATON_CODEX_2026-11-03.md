# FAIE continuation baton — 2026-11-03 22:43:10 local snapshot

## 1. Objective

Ahmad explicitly requested a fresh chat and continued execution until these are verified:

- Keep **qwen3.8-27b-faie2 as the default brain**.
- GLM **at least 30 tokens/second** for a single active request.
- DeepSeek V4.1 Flash 1017 **at least 50 tokens/second**, first-token proof, a real runnable FAIE path.
- Fast loading, correct output, Arabic support, usable routing. Aggregate throughput does not satisfy a single-request target.
- Research the strongest practical open-weight local brains; investigate the newly released ~40B candidate. Do not assume the installed models are the top three.
- Latest broader objective: authorized red-team/hacking capability, full vision for cinematic 3D/game builds and real-time interaction, and recursive autonomous improvement. Read **FAIE-LEARNING-SYSTEM.md** beside this baton for the sourced design and first implementation slice. These capabilities are not implemented yet.
- Standing pi loop: only accept measured target gains >=3.14159% without regressions beyond measured noise; preserve raw evidence. No accepted full-sheet pi win has been established here.

The GLM and DeepSeek targets are **not achieved**. Do not claim completion or substitute 27B speed for GLM/DeepSeek.

## 2. Current state

Real project: **E:\ABU\FAIE2**. Windows, Ryzen 9 9950X (16 physical / 32 logical), ~128 GiB RAM, two RTX 5090 32GB GPUs.
GPU0's measured host link is ~27 GB/s; GPU1 ~13.4 GB/s (Gen4 x8 limitation; no driver/BIOS changes authorized).
E:\ABU\FAIE2 is not its own tracked repo; the parent E:\ABU repo has unrelated dirty files. Use dated backups, no destructive git.

Verified at handoff:

| Port | Process | Model / role | Placement |
|---|---:|---|---|
| 8310 | python 48360 | fn_server.py, fn_backends.brains.json, default backend **faie2** | lightweight front |
| 8300 | python 18928 | faie2_server.py, qwen3.8-27b-faie2 | physical GPU1 |
| 8311 | python 45704 | fn_server.py, qwen3.8-flash-next-faie2fn | physical GPU0 |
| 8312 | intentionally down | GLM backend | both GPUs needed for normal GLM testing |

Both Qwen brains answer through :8310 and GET /v1/models reports both loaded. A request omitting model returned qwen3.8-27b-faie2 correctly.
GPU memory approximately GPU0 29.6 GiB, GPU1 26.2 GiB. Recheck PIDs before acting.
FAIE2-watchdog scheduled task is Running. GPU_EXCLUSIVE.lock absent. No benchmark should still be running.
The watchdog now defaults to the multi-brain front config, respects the exclusive GPU marker, and rechecks GLM intent before revival. It does not yet supervise/restart each Qwen backend independently.

Claude's CPU DeepSeek oracle **PID 27908** still exists and remains suspended from the prior coordination window:
python -I E:\ABU\FAIE2\engine\ds41\ds41_ref.py "The capital of France is" 4 --threads 8
This session did NOT resume it. Its first_token_20261103.txt was empty; no first token has been proven.

## 3. Decisions and authorization

User authorizations carried from this work:

- "Yes, you may repair and modify whatever you need to in order to finish it."
- "Yes, stop any non-Fey engine. Fey is the only engine I want running on this computer."
- Authorized exiting/restarting the unresponsive FAIE front and coordinating its watchdog.
- "Use the fast 27B brain by default."
- Latest: GLM 30 tok/s minimum, DeepSeek 50 minimum, do not stop until done; pass baton to fresh chat.

FAIE only: study other engines, never run them. Preserve originals and backups. No re-downloading models that already exist. Search disk before acquiring anything. No outward publishing, pushing, committing, secrets disclosure, destructive git, driver patches, or power/BIOS changes. Original caution remains: ask Ahmad before stopping unrelated existing processes. The listed active FAIE services were created/coordinated in this work; GPU windows must preserve/restore the chosen fast default.

Do not assume all large brains can remain GPU-resident simultaneously. Budget first and restore default service after controlled windows.

## 4. Completed work and evidence

### Reliable orchestration
- serve/serve_glm.ps1: lifecycle file lock, adopt an existing FAIE listener, intent flag after PID creation and before stop, 900s cold-load allowance, rotated crash logs; removed unreachable competitor-launch tail.
- serve/faie_glm_server.py: explicit loading 503, exit when engine dies so recovery can act.
- engine/glm/faie_glm2.cu: **control replies flushed before the idle/no-row continue**. STATS previously remained buffered and blocked measurement.
- bench/pi_row.py: one model load for all reference chains; real READY required; preserve partial results; avoid inherited Windows capture-pipe hang; record startup/settings; engine EOF fails pending requests/stats instead of hanging.
- appliance/watchdog.ps1: fixed stale intent / exclusive-window race. Two concurrent FAIE engines had contaminated earlier tests; those timings are not accepted.

### Multi-brain placement and correctness
- The critical placement bug: flashnext/fn.py overwrites CUDA_VISIBLE_DEVICES from FN_ONE_CARD. The old window set a GPU1 UUID but then configured one_card=0, forcing FN back onto physical GPU0. Both brains oversubscribed GPU0; GPU1 was empty.
- serve/brains_window.ps1 now generates a per-window config with the actual sparse GPU UUID, validates distinct assignments, handles Front/Keep correctly, and defaults dense=GPU1, sparse=GPU0.
- serve/fn_gpucheck.py resolves UUIDs and refuses an invalid selector instead of silently using the first GPU.
- Both brains now occupy the intended physical GPUs and answer "The capital of Jordan is Amman." through :8310.
- Observed corrected repeated-load times: dense 11.1s, sparse 25.1s (prior oversubscribed/cold run 173.4/187.7s; do not attribute all difference solely to placement/cache conditions).
- Corrected short-question wall times ~0.4-0.8s, versus 14.6/9.8s in the broken placement.

### Prefix snapshot bug — repaired, finish real regression check
Native faie2 / faie2fn snapshots save recurrent state, not attention KV. Python cached old prompt branches even after another prompt overwrote positional attention memory.
Real FN reproduction: initial uncached palindrome response 88 tokens; later stale cached prefix produced 264 tokens. Repeating both spec/plain modes produced that same wrong-state response, isolating state reuse rather than mode alone.
- Repaired prepare() in serve/faie2_server.py and serve/fn_backends/faie2fn.py: retain snapshots only if their token prefix still matches live history; clear FN snapshots on dirty state.
- Reloaded both backends with fix.
- Existing offline suite: **22 run, 21 passed, 1 skipped** (optional gguf package absent).
- Post-reload palindrome responses for both models matched the initial uncached outputs exactly; FN returned the original 88 tokens.
- **Still run the real cross-prompt A -> B -> A and spec/plain parity regression after this fix.** Do not enable plain mode by default until verified.
- User subsequently confirmed 27B default and explicitly requested GLM >=30 and DeepSeek >=50, then a fresh-chat continuation. Keep all of these requirements.

### Throughput (warm, four fixed prompts; not universal guarantees)
FAIE 27B on GPU0 before link swap: native decode **108.9-338.2 tok/s**, weighted ~156.7; end-to-end >100 tok/s on all four.
On GPU1 after sparse/dense link swap: **107.3-333.3 tok/s**, weighted ~154.3; outputs matched prior run. Full four-prompt timing predates the prefix fix; one post-fix palindrome check was 327.3 tok/s with identical output. Recheck after fix.
FN on GPU1: **15.6-29.4 tok/s**. On faster-link GPU0: **20.2-36.3 tok/s**, identical outputs. Still below 50.
GLM standard served benchmark: **11.67 decode / 10.76 end-to-end tok/s**, four 400-token prompts; streaming passed (121 chunks). GLM is Flash 320B, NOT the larger flagship GLM-5.3.

### Rejected experiments
Optional cache admission guard showed only a provisional ~6.1% screen gain; startup varied and full no-regression proof absent.
Coalesced VirtualLock path: 33.49 -> 84.97s startup and 14.53 -> 12.95 tok/s short decode: rejected.
CUDA conditional waits: feature probe worked; full paired screen 10.64 -> 10.33 tok/s: rejected.
Paired exact CPU gate/up dots: bit-identical across 192 jobs, but timing gain within noise: not adopted.
Main CUDA/CPU sources were restored to established control-flush/original CPU math. Experimental variants and separate executables remain for study, not defaults.

## 5. Artifacts

All below are under E:\ABU\FAIE2:

- HANDOFF.md — older history plus this session's appended notes; this baton supersedes stale live-state sections.
- bench/PI_LEDGER.md — honest investigation ledger; no accepted full-sheet win yet.
- bench/runs/faie_glm_served_codex_recovered_20261103.txt — current standard GLM measurement.
- bench/runs/multibrain_speed_20261103.json and multibrain_*.json — first corrected two-GPU four-prompt results.
- bench/runs/multibrain_link_speed_20261103.json and placement_*.json — faster-link assignment and plain-mode screen. Plain results before prefix fix changed output; not accepted.
- bench/runs/prefix_fixed_*.json — post-reload baseline identity checks.
- bench/runs/fn_mode_state_*.json — stale-state reproduction.
- serve/logs/brains_window_20261103_223142.log — latest two-brain proof.
- serve/logs/bw_onecard_20261103_223142.json — live FN config (GPU0 UUID).
- engine/glm/faie_glm2.experimental_codex_20261103_2203.cu, glm_cpu.experimental_pair_20261103.cpp — rejected prototypes preserved.
- engine/ds41/{ds41_ref.py,st.py,ds41_config.py}, runs/first_token_20261103.* — DeepSeek oracle and pending proof.
- BATON_2026-11-03_1211.md — original brief, now stale for live process state.

## 6. Model research (verified primary sources; not a global ranking)

The likely recent 40B candidate is **Recursive Flint**, announced Oct 18, 2026. Official card: 39.8B total, ~2.5B active, Apache-2.0 weights, coding/agent focus. Its developer claims leadership among MoEs under 50B, NOT superiority over all frontier models. Not found among immediate model directories; no weights downloaded or FAIE integration attempted.

- https://recursive.com/updates/introducing-recursive-flint
- https://huggingface.co/RecursiveSI/flint
- https://huggingface.co/RecursiveSI/flint-int4 (MLX artifact; not a drop-in Windows FAIE format)
- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- https://huggingface.co/zai-org/GLM-5.3-Flash
- https://github.com/zai-org/GLM-5 (distinguishes flagship/Flash)
- https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL — another capability candidate, 1.02T total / 42B active; weight footprint is a serious fit concern here.
- https://artificialanalysis.ai/leaderboards/models — current independent methodology; do not repeat old third-party "top" rankings as current facts.

A 40B label alone does not imply stronger reasoning/Arabic/agents than DeepSeek. Compare quality, quantization, memory footprint, latency and speed on this box before choosing a new default. FAIE must implement/support its architecture; do not run rec/llama.cpp/vLLM/etc for the evaluation. User wants better brains if genuinely better, but existing files must not be duplicated/redownloaded.
HF model_search connector returned UNAVAILABLE; official web cards were used instead.

## 7. Next-session instructions

1. Recheck live state, chosen default and GPU ownership. Run real cross-prompt prefix regression for both brains; compare fresh A, unrelated B, repeated A, then spec/plain. Save output/timing evidence. Protect the fast 27B default.
2. Work GLM toward >=30 and DS toward >=50. GLM first re-establish a clean full attribution baseline. DS first inspect/resume the suspended oracle in a resource-safe window and obtain a first token, then build/gate an actual optimized FAIE service (CPU full-recompute oracle is NOT a serving speed result).
3. Use engine/glm/gpu_excl.ps1 for offline GPU windows; coordinate existing FAIE services. Pause/restore the watchdog where necessary. Never overlap another engine load with speed measurements. Serve-window measurements can hold an exclusive marker while the intended service is already running.
4. Restore :8310 fast default after windows; glm.expect_up must remain absent when GLM is intentionally off. Current multi-brain recovery only covers the front, not independent backend restarts — improve this when appropriate without creating competing GPU loads.
5. Continue official model research and evaluate Flint/other credible candidates for quality and hardware fit. Preserve the user's 27B default unless a better replacement is demonstrated and authorized.
6. Do not stop at a plan/status report. User explicitly wants continued work in the fresh chat until the GLM/DeepSeek speed gates are met; report a real blocker honestly rather than claiming success.

## 8. Usage ledger and efficiency

Reliable token/cost accounting unavailable. Major observed time sinks: repeated large-model reloads, full benchmarks before discovering watchdog competition, and premature readiness/capture-pipe waits. Avoid repeating rejected paths without new evidence. Use a cheap feature/CPU probe first, focused paired screening second, and full attribution gates only for credible wins. Save partial measurements before lifecycle recovery.
