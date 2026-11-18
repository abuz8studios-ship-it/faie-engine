# FAIE exclusive model selection — 2026-11-17

The user's intended setup is one selected model at a time. The prior simultaneous four-model pool was based on an incorrect interpretation and is disabled. Its small coexistence context settings no longer govern the active mode.

Use the existing Studio at http://127.0.0.1:8340/#gpu-control. In Toolbox choose the model and send a request. The selector loads that fixed installed model, keeps it resident for subsequent requests, and unloads it when a request selects a different model. Requests are serialized across switches, so a model is not unloaded during an active response. Switching involves model-loading latency. The list marks one model loaded and the others available to load on request; it does not falsely claim four resident models. Existing agent default model identity and local front-door model IDs are unchanged.

| Model ID | Configured capacity | Placement |
|---|---:|---|
| qwen3.8-27b-faie2 |262,144|Existing Q6 target/Q8 drafter, one GPU plus full FP16 target/drafter KV in mapped pinned RAM|
| qwen3.8-flash-next-faie2fn |262,144|Existing IQ3_XXS model, both GPUs, no parked sessions/snapshots|
| glm-5.3-flash |1,048,576|Existing Q3_K_M pack, automatic split over both GPUs, pinned-host KV streaming|
| deepseek-v4.1-flash |1,048,576|Existing quantized pack, both GPUs, bounded prefill, GPU/RAM/file expert tiers|

Qwen27B and Flash-Next officially declare262,144 native context and an extension toward1M requiring the correct positional-scaling implementation. This update does not claim that extension. GLM/DeepSeek declare1M. Context is a combined conversation capacity, not a promise of equally large generated output or perfect recall. The capacity figures above were verified from actual loaded runtime properties and short correct answers; full-window recall, full-window generation stability, broad agent quality and optimum performance remain unverified.

## Verification completed

- All four were selected twice through the real selector API. Each returned391 for17x23, reported its configured capacity, and left the other three native serving ports closed. Timing receipts include model loading; they are not decode-throughput benchmarks.
- Qwen's existing opt-in full-attention host-KV candidate passed six complete-logit SHA256 comparisons against the stable GPU engine twice at4K capacity, and again twice with262K capacity plus the drafter loaded. Existing1.5K prefill/speculative continuation checks passed twice. The original stable faie2.dll and model weights were preserved; the exclusive Qwen profile explicitly opts into the candidate. This is text-only capacity integration; no full262K-input quality gate or image gate was run.
- Owned-child selector lifecycle/reuse/invalid-selection/cleanup checks passed twice with harmless CPU workers. On-demand model-list residency refresh passed twice. HTTP boundary checks20/20 passed twice. Inference requests now allow64MiB bodies; control mutations remain limited to1MiB. Loopback/Host/Origin/token restrictions were preserved.
- An existing long DeepSeek agent request was allowed to finish before maintenance. The gateway was updated at an owned validation-selection boundary; no unrelated processes or model files were deleted. The original front-door command was restored after the controlled switch checks.

## Limits and provenance

This corrects the resource-allocation requirement and removes the simultaneous-serving caps; it does not finish the project's independently implemented GLM/DeepSeek replacement, training, multimodal work, or Opus-level quality target. GLM/DeepSeek still depend on the declared imported Maya/Strata core. Qwen's mapped-host KV preserves the full cache without sliding-window eviction, but PCIe access can be much slower than local VRAM, particularly on long contexts. A larger advertised capacity is not a measured full-window quality result.

No spending, model download/deletion, drive clearing, commit, push or external publication occurred. No purchase was needed to activate these capacities. E: remains live model/runtime storage and must not be cleared as a way to create RAM or VRAM.

## Operation and rollback

The controller owns one faie-model-selector worker group. Native worker ports are opened only for the selected model. Do not run the legacy global switch scripts or the alternative simultaneous/duplicate-Qwen profiles alongside it. Starting Studio's controller starts the selector and its default DeepSeek model. Windows reboot/logon and legacy scheduled-task interactions remain untested; previous task-permission restrictions were not bypassed.

Owning files: serve/faie_model_selector.py, registry/exclusive_models/*.json, serve/fn_backends.brains.json, selected-model catalog handling in serve/fn_backends, and the larger inference-body limit in serve/faie_control_server.py. The portable preview still requires the installed E:/ABU/FAIE2 runtime, Python, CUDA/NVIDIA driver, browser and existing local model files.

Exact pre-change profiles/front-door/control-server copies are under this chat's work/exclusive_models_before. Rollback requires stopping the owned selector, restoring the prior registry/front-door files and restarting the controller/front door; do not combine both lifecycle owners. The stable Qwen DLL was never overwritten. The earlier simultaneous-mode ZIPs/reports are historical, not the current default.

Raw receipts: outputs/exclusive_models. Latest live model and selected-capacity status: FINAL_STATE.json. No full-window quality claim should be inferred from readiness, allocation or short-answer success.

## Observed switch checks

| Model | Repeat1 total seconds | Repeat2 total seconds |
|---|---:|---:|
| deepseek-v4.1-flash | 36.89 | 36.64 |
| glm-5.3-flash | 35.08 | 32.07 |
| qwen3.8-27b-faie2 | 29.67 | 26.84 |
| qwen3.8-flash-next-faie2fn | 54.03 | 58.80 |

Latest receipts: C:\Users\wirec\Documents\Codex\2026-11-17\files-pasted-by-the-user-faie\outputs\exclusive_models
