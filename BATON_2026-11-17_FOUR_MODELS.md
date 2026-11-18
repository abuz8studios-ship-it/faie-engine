# Four FAIE models running together — 2026-11-17

All four requested installed models are loaded concurrently and answer through the existing private front door at http://127.0.0.1:8310/v1. They are not switched out between requests. Studio remains http://127.0.0.1:8340/#gpu-control. In Toolbox select the exact model ID below. The controller-owned `faie-four-model-pool` profile owns all four children and their descendants as one Windows Job; stopping that group stops all four. The old duplicate-Qwen profiles are alternative throughput layouts, not four additional model copies to start alongside this pool.

| Model ID | Active context capacity | Simple-answer total latency, observed range |
|---|---:|---:|
| `qwen3.8-27b-faie2` | 2,048 | 0.42–0.52 s |
| `qwen3.8-flash-next-faie2fn` | 4,096 | 4.03–4.53 s |
| `glm-5.3-flash` | 4,096 | 16.01–20.20 s |
| `deepseek-v4.1-flash` | 65,536 | 4.58–5.50 s |

The latency ranges cover only two tiny arithmetic/root tasks repeated twice with all four answering concurrently; they are not general token-throughput benchmarks. All16 answers passed external arithmetic/root checks, and every model PID stayed unchanged across both repeats. Arabic root grading removes vowel marks/tatweel and zero-width joining characters; raw answers are retained. An earlier strict-format failure was GLM returning the correct letters separated by zero-width non-joiners, not an incorrect root. No Opus4.6 parity, broad agent quality, long-context recall or vision quality was established in this pool.

## What changed

- Replaced two duplicate eight-lane Qwen workers with one Qwen plus Flash-Next, GLM and DeepSeek. Existing model weights, bits and expert routing were preserved; no model was downloaded, deleted or substituted.
- Flash-Next uses one card, with18GB reserved outside its expert pool and remaining experts in pinned RAM. GLM uses GPU expert-cache cap5GiB and RAM expert-cache cap2GiB. DeepSeek spans both GPUs, retains every routed expert in its files, uses128-token prefill chunks,64MB transfer rings and2GiB extra mapped-page working-set retention. These are coexistence settings, not proven optimum settings.
- Reclaimed pageable loader mappings in the owned Qwen/Flash-Next processes after CUDA copies. A live observation raised available physical RAM from1.17GiB to66.88GiB with unchanged PIDs. CUDA-pinned allocations and GPU weights remain loaded. The same reclamation now runs automatically at startup. See staging_reclamation.json.
- Studio explicitly starts the owned pool from registry `startup_profiles`. A real controller restart loaded all four without manual start calls; own loader-page reclamation was observed. This is not a Windows reboot/logon test. Legacy scheduled tasks retain their previous enabled settings; earlier Windows permission restrictions were not bypassed.
- DeepSeek keeps its prior65,536-token capacity so existing8,192-output-budget agent requests can be admitted; bounded prefill controls its workspace separately. GLM and Flash-Next have4,096-token coexistence profiles; Qwen has2,048. Existing agent default model identity was not changed. Actual Hermes/OpenClaw tool workflows have not been rerun in this pool.
- GLM/DeepSeek still use the declared imported Maya/Strata core. This does not complete the independent native replacement, general learning or universal multimodal goals.

## Current resources and verification

Available physical RAM at final verification: 63.32GiB of 125.58GiB visible. Available commit: 15.83GiB. GPU snapshots and all health responses are in FINAL_STATE.json. These are finite observations, not memory bounds for arbitrary workloads or additional applications.

Updated controller HTTP boundary suite18/18 passed twice. Final live functional gate16/16 passed (eight per repeat), with all four requests concurrent for each task, stable model PIDs, and real controller automatic-start proof. Prior failed2GiB GLM pool and DeepSeek auto-prefill host-allocation attempts were safely rolled back and archived. The final model contexts and native input/output methods remain explicit rather than claiming all models run at maximum speed or maximum context together.

## Hardware and E: storage

No disk clearing or purchase was needed to make these four available. E: had approximately1.83TB used and173GB free at inspection; clearing it would remove live model/runtime paths and would not create RAM or GPU memory.

If you want a separate backup destination for the current contents of E:, choose4TB of usable external/secondary storage for headroom. Copy, verify and update dependencies before any later owner-approved cleanup. No wipe or migration was performed.

Installed RAM is4x32GB=128GB, so all four DIMM slots are occupied. The ASRock X870E Taichi and Ryzen9 9950X officially support up to256GB: a future256GB upgrade needs a compatible replacement configuration checked against the board memory list/BIOS. This could allow larger caches; it is not required for the demonstrated availability, does not add VRAM, and does not guarantee all four run at their individual maximum speed. The selected model files are hundreds of GB, including DeepSeek/Flash-Next n-gram tables; disk capacity is distinct from execution bandwidth.

Official capacity sources: [ASRock](https://www.asrock.com/MB/AMD/X870E%20Taichi/) and [AMD](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9950x.html).

## Operation and rollback

Keep Studio's controller running; closing its window does not unload the models. Reopening the launcher reconnects. Starting the controller again automatically starts its explicit pool profile. Use only Studio's owned-group stop/start for this layout; legacy shared lifecycle scripts can conflict with it. The default DeepSeek route and existing model IDs stay on the same front door, without cloud fallback.

Source: serve/faie_model_pool.py and registry/four_model_pool in E:/ABU/FAIE2. Startup was added to serve/faie_control_server.py in both owning source and the running portable package. Backups are this chat's work/four_model_pool, including original duplicate-Qwen profiles, startup-before server copies and prior cache configs. To return to the old two-Qwen layout, stop the owned pool, restore the two original profile copies without startup_profiles, and start those two profiles; restore the pre-startup server only if rolling back that feature too. Do not run both layouts together.

No commit/push/publication, paid service, model download/deletion, whole-drive clearing or unrelated process termination occurred. Full native generation, broad quality, larger simultaneous contexts and model-weight learning remain separate unfinished work.

Latest raw receipts: C:\Users\wirec\Documents\Codex\2026-11-17\files-pasted-by-the-user-faie\outputs\four_model_pool
