# BATON 2026-12-02 — Universal FAIE, step 1: Qwen family native

Read first: `LOG.md` (last 3 lines), `docs/LONG_CONTEXT_LEVERS_2026-12-02.md`, `docs/UNIVERSAL_FAIE_DESIGN_2026-12-02.md`.

## State right now (verified 2026-12-02)
- :8300 Qwen3.8-27B live, PID 588 on GPU0, parent selector :8350 PID 23892. DLL `engine/faie2_hostkv_experiment.dll`,
  `FAIE2_HOST_KV=1`, `--ctx 262144`. Measured twice: code (thinking off) 288.5 / 291.0 tok/s; thinking prose 149.4 / 149.3.
- **Benchmark trap:** `/no_think` in the prompt is ignored. Use `chat_template_kwargs: {"enable_thinking": false}`.
  Prompt + script: the parse_config code-edit prompt, max_tokens 512, temperature 0 (see LOG 2026-12-02 / memory).
- :8011 Ornith stopped with Ahmad's OK (restart command in memory `project_faie_agent_layer_2026-11-04.md`).
- **GPU1 is empty (41 MB)** -> build and test there; do not touch :8300 without saying so to Ahmad first.
- :8310 fn_server PID 40052 up. Git branch `snapshot/2026-11-17-pre-aida`, 70 dirty files belong to other sessions:
  commit only your own paths.
- 3 ABUZ8 OS edits from this session still in place, revert pending Ahmad: settings.json active_provider.model,
  runtime.json selected_brain (was DeepSeek GGUF), brain.js LOCAL_INFER_PROBES :8300 row.

## Step 1 — what done looks like
A new experiment DLL (new file next to the others; never overwrite `faie2.dll` or the host-KV DLL) in which:
1. **KV grows on demand in VRAM** at fixed addresses (CUDA VMM: `cuMemAddressReserve` for the trained context,
   `cuMemCreate`/`cuMemMap` in 4,096-row chunks as `n_past` grows; graphs stay valid). Design to copy:
   `reference/donors/PolyStrata/src/poly/engine.cpp` `Engine::kv_alloc` (~761), `Engine::cover` (~883), `trim_card_kv`.
   Replaces `kvalloc()` in `engine/faie2_hostkv_experiment.cu` (~2831). Drafter KV (dk/dv ~4047) the same way.
2. **Trained context read from the GGUF** (`qwen35.context_length`) as the ceiling; `--ctx` only lowers it.
3. **Gates, twice each:** short code prompt back to >= 386 tok/s at the 262,144 ceiling on GPU1 (bar: stable DLL
   386-390, LOG 2026-10-28; MegaCapybara published 372 Large / 537 Tiny, same model and card); greedy tokens identical
   to the current DLL on the existing output gates; a long prompt (e.g. 64K filled) runs without host KV.
4. Then 8-bit (and 6-bit) KV using our own `engine/core/src/kernels/cuda/kv_q8.cu` + a quantized multi-query split-KV
   verify kernel (design reference: FlashInfer `csrc/xqa/mha.cu`), Hadamard rotation as llama.cpp
   `src/llama-kv-cache.cpp:300-345`. Goal: 262,144 filled fits on one card.
5. Then shapes from the GGUF instead of `constexpr` so the 5 other qwen35 models on disk run native.

## NONOs
- Never run or benchmark rival engines; read them only. Rival numbers are "published".
- Never download (Ergo is not on disk; needs exact name/link + Ahmad's OK; E: has 26 GB free -> F: or G:).
- Never delete or overwrite engine DLLs/weights; archive, never delete.
- Every number twice, both shown. LOG line + commit + push after each change. Never post FAIE publicly.
