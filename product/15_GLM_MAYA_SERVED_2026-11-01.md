# 15. GLM on Project Maya: served behind :8310, measured against llama.cpp (2026-11-01)

**Private. Never post.** By Claude (Opus 5.5). Every number was measured twice on this box.

## Result
Both engines ran GLM-5.3-Flash Uncensored Q3_K_M (the same 152.7 GB files) on both 5090s with MTP drafting:
- Prompts: 12 never-seen prompts, 300 tokens each, temperature 0, split into two sets of six.
- Script: `bench/engine_fresh.py`. Raw results: `bench/runs/fresh_llamacpp_20261101_030449.json` and `fresh_maya_20261101_031925.json`.

| Engine | Run A median tok/s | Run B median tok/s | GPU W (mean) | GPU J/token (median, A / B) |
|---|---:|---:|---:|---:|
| llama.cpp b11960 hybrid (8+7 expert layers, MTP 3) | 13.79 | 14.57 | ~130 | 9.48 / 9.02 |
| **Project Maya v1.1.46** (tuned: PCIe share 0.10) | **21.95** | **21.50** | ~300 | 13.76 / 13.94 |

- **Speed:** Maya decodes **1.5–1.6×** as fast on fresh prompts.
- **Quality:** both engines open their answers with the same words (spot-checked on four prompts: Python, Arabic ×2, TypeScript).
- **Energy, honestly:** per token, the GPUs spend *more* joules under Maya, because they are busy instead of waiting.
  - CPU power was not metered.
  - llama.cpp runs 16 CPU threads on the experts; Maya's tuning found 2–8 threads all equal (21.4–21.9 tok/s).
  - So the CPU side very likely favours Maya; the whole-box J/token is still to measure.

Maya's own tuning (`START-MAYA.bat --calibrate`), tok/s:
- PCIe share 0.00 / 0.10 / 0.25 / 0.33 / 0.50 / 0.75: 19.3 / 20.5 / 20.0 / 20.5 / 19.6 / 17.6.
- CPU threads 8 / 6 / 5 / 4 / 2: 21.9 / 21.4 / 20.4 / 21.5 / 21.7.
- Kept: PCIe share 0.10 (22.3 tok/s).

**Lesson for FAIE:** computing cold experts on the CPU beats copying them over PCIe; 0.75 PCIe was the slowest. The CPU lane is also not the bottleneck: 2 threads ran as fast as 8. On this box the remaining cost is fixed per-token time, so cutting F is FAIE's lever, as `13_GLM_30.md` predicted.

## What runs now
- `serve\logs\glm_engine` = `maya`.
  - `serve_glm.ps1` reads it and starts Maya on :8312 in GLM mode: `reference\project-maya\.venv\Scripts\python.exe maya.py --config maya-uncensored-q3_k_m.json --port 8312`. The pid file and expect flag are the same as before, so the watchdog revives Maya exactly as it revived llama.cpp.
  - FN mode still uses llama.cpp's carrier, since Maya needs the whole box.
- Front door :8310 is unchanged (`fn_backends.glmfast.json` → :8312). Backups sit beside it: `.bak-20261101-llamacpp8312` (the original) and `.bak-20261101-maya8080` (the one-off test).
- **Back to llama.cpp:** write `llamacpp` into `serve\logs\glm_engine`, then `appliance\mode.ps1 glm`.
- Maya source: `reference\project-maya` (MIT, commit 3589d6f, 2026-10-31). Its pack (about 1 GB, tensor index and small weights) sits in the model folder under `Q3_K_M_fixed\pack`.
- Downloading: Maya-L (156.3 GB, IQ3_S/IQ4_XS, 99.2% of FP8 zero-shot accuracy) into `G:\Models\GLM-5.3-Flash-Maya-L`.
  - Four detached `curl -C -` processes; rerun the same command to resume.
  - It is the base model, not uncensored. Test it with `START-MAYA.bat --setup --gguf-dir G:\Models\GLM-5.3-Flash-Maya-L`, then measure it with the same bench.

## For Ahmad
- **Page file:** Windows' commit limit caps Maya's pinned RAM tier 6 GB below free RAM ("those experts are read from the SSD"). Raise the page file to at least 72 GB, then reboot.

## Toward our own engine (Ahmad's goal: FAIE, adaptive, built from the best of everyone)
Parts to study and adapt, each to be gated and measured against Maya (the bar is now about 22 tok/s):

| Source | Part |
|---|---|
| Maya | Live expert census seeding the VRAM slots; `PROMOTE_MIN` against churn; `RAM_RESIDENT` mode (1.9× on a 128 GB box per its docs); layer-split search priced by VRAM and RAM speed; KDA layer graphs (+2.35%); the KV window streamed into VRAM |
| FreeToken | Per-machine q* split; VRAM moved at runtime between the expert cache and KV |
| FAIE2-FN (ours) | Tiled GEMV; HopSync two-GPU handoff with no CPU in the path; one CUDA graph per forward pass; PDL launches |
| RRSI | The offline tuning loop: one change at a time, gated on the output, measured twice, kept only above noise |

Next measurable levers on Maya itself: `MAYA_GLM_RAM_RESIDENT=1` with `MAYA_GLM_PROMOTE_MIN=6` (after the page file is raised), DFlash2 drafter (calibrated), and Maya-L vs Q3_K_M.

## FAIE-GLM stage 1 status (2026-11-01 ~04:20, paused: usage limit)
- Code: `engine/glm/` contains:
  - `faie_core.cuh`: FN's core by line range, plus Q3_K;
  - `faie_glm2.cu`: GLM on the GPU (mHC, KDA, absorbed MLA, router, FFN, head);
  - `glm_cpu.cpp`: the AVX-512 expert lane, fed through pinned flags;
  - `build_glm2.ps1`, `probe_layer0.py`, `llama_chain.py`, `compare_dumps.py`.
- It builds, loads 5.06 GB onto GPU0 in 3 s, and runs with CUDA graphs. Speed is 3.5 tok/s with every expert on the CPU (stage 1, as planned).
- **v0 bug found:** FAIE-GLM v0's Q5_K layout is wrong in both `ggufx.deq_q5_k` and `b_dot_q5_k`. It reads qs/qh/scales at 4/132/164; the real offsets are scales 4, qh 16, qs 48. So **v0's chain 13041 -> 220 16 198 ... is not the model's output.** The reference is now llama.cpp (`llama_chain.py`).
- **Layer 0 (single position):** all 23 stages match numpy to 1e-7; attn_v and ffn_down (Q5_K) match llama.cpp's gguf-py.
- **Prompt [13041], 8 tokens:** our tokens are identical to llama.cpp's.
- **Prompt [16]:** top-3 logprobs match llama.cpp to about 0.06.
- **OPEN BUG, multi-position context:** prompt [13041,220,16]: ours 267 at -2.310, llama.cpp 267 at -1.775. The next token differs, and the pattern looks context-free (a bigram loop). Graph and direct launches give the same result, so the bug is in state carried across positions:
  - KDA (`k_kda_step` S update, `k_kda_conv` history);
  - or the MLA cache/attention.

  Next: dump positions 0–2 and check KDA with a numpy recurrence over 3 tokens (`kda_gate.py` has the reference).
