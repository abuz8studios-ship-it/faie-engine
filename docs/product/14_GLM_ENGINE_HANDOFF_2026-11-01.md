# 14. GLM-30 engine: handoff for a fresh chat (2026-11-01)

**Private. Never post.** Written by Claude (Opus 5.5) at Ahmad's request to pause and continue in a fresh chat.
Background: `13_GLM_30.md` (measurements, route profile, CPU kernel), `../GLM_REPORT_2026-11-01.md`.

## Ahmad's direction (latest, binding)
- **Use the best engine that already exists for each job.** FAIE, FAIE2 (Muse's finished Flash-Next engine), Muse's
  FAIE-GLM pack, plus what he calls "DeepSeek infra" and "Google's Harness 2". **Don't re-solve in llama.cpp what those
  already solved.** llama.cpp stays only as the current carrier (13–14 tok/s) and as a measuring stick.
- Anything repairable: go ahead. Anything unrepairable: ask him first. Begin replies with "Bismillah".

## Box state at handoff
- GLM mode: llama.cpp hybrid (8+7 expert layers on the GPUs, MTP 3, 32k ctx) restarted on :8312 after the trace, front door
  :8310 with `serve/fn_backends.glmfast.json`, FAIE2-watchdog task Running. Check: `appliance\mode.ps1 status`.
- Flash-Next and OPC-1 are off (GLM owns both GPUs). Back to FN: `appliance\mode.ps1 fn`.

## What was found today
1. **llama.cpp's 27 ms per token is not GPU math.** nsys trace (`bench/glm_trace.ps1`, `bench/profiles/glm_trace_*`): GPU0 busy
   3.10 ms, GPU1 busy 2.60 ms per token, about 7% busy. The rest is host, sync and CPU-expert time. An engine that keeps the
   GPUs fed has a small fixed cost. (llama-bench ran at 3.6 tok/s vs the server's 13–14, so read only the GPU busy numbers.)
2. **FAIE2 FN (`engine/faie2fn.cu`, Muse's finished engine) already solved most of the plumbing:**
   - tiled quantized GEMV (Q4_K, Q5_K, Q6_K, Q8_0, IQ2/IQ3/IQ4, BF16; **no Q3_K yet**);
   - routed-expert kernels `k_tmoe_gu8` / `k_tmoe_down` with a **per-layer expert pointer table**. One-card mode already keeps
     the most-used experts in VRAM and the rest in pinned host RAM;
   - GPU router `k_route`; hyper-connection kernels (4 streams, low rank 320); DSA-style indexer `k_ix_*`; split-KV attention;
     GDN linear attention;
   - **HopSync**: pinned, mapped flags so the two GPUs hand off with no CPU in the path (`k_hop_put` / `k_hop_get`);
   - CUDA graph per device, PDL launches, `place_experts`.
3. **FAIE-GLM v0 (`serve/packs/glm/faie_glm.cu`, cp1252: edit byte-preserving) has GLM's verified math** but runs at 1.5 tok/s:
   - Layout: KDA in 34 layers, MLA + DSA indexer in 11 (il % 4 == 3), dense FFN for il < 3, 4-stream mHC (24 coefficients plus
     a 20-iteration Sinkhorn), router top-8 with bias, weights × 2.5.
   - **Single GPU.** About 13 GB of fp32 weight copies (KDA oproj, MLA ao/kb/vb, shared experts, dense FFN).
   - **About 90 CPU round trips per token:** mHC (fp64 on the CPU), router top-k and indexer all run on the CPU.
   - Routed experts are memcpy'd to pinned memory and uploaded over PCIe on every step.
   - MLA cache capped at 160 tokens (FGSMAX), stored uncompressed.
   - Gate: `faie_glm.exe '13041' 8 0` → ids `13041 220 16 198 16 13 154822 54445 8607`. Per-layer dumps: `FG_DUMP_LAYERS=1` →
     `_fg_L%02d.npy`. Per-stage timing: `FG_TIMED=1`.
4. `cpu_expert.cpp` (AVX-512, Q3_K/Q4_K in registers) is gated: 46 GB/s, 86 ms for a full token of experts.
5. Route profile: an adaptive per-expert VRAM cache hits 91–94% at 30–40% capacity. 30 tok/s needs about 70%.

## Proposed design (not built yet)
GLM's math (from FAIE-GLM) on FN's skeleton (from FAIE2):
- **Weights:** every non-expert weight stays quantized in VRAM, layers split across the two GPUs, joined by FN's hop.
- **On the GPU:** mHC, the router and the indexer, so there are no CPU round trips. MLA keeps a 512-wide latent cache
  (absorbed k_b/v_b), so long context fits.
- **Routed experts:**
  - hot experts sit in VRAM slots, found through FN's pointer table;
  - **cold experts are computed by the CPU** (`cpu_expert.cpp`) through mapped pinned memory and flags (the HopSync pattern),
    while the GPU runs the hot and shared experts;
  - LRU slot refresh between tokens on a copy stream.
- **Arithmetic** at 93% hits: CPU about 6 ms + GPU about 6 ms busy per token gives roughly 30+ tok/s before MTP.

New pieces it needs:
- Q3_K in the tiled GEMV;
- a KDA kernel (FN's GDN or v0's `dd_kda_step`);
- an mHC kernel, the GLM indexer, and MLA absorbed decode;
- the CPU co-processor;
- prefill.

## First steps for the fresh chat
1. **Find "DeepSeek infra" and "Google's Harness 2" on disk before anything else** (search all drives; never download what
   exists). Candidates: FlashMLA (MLA decode), DeepEP, DeepGEMM, 3FS, and whatever Ahmad's ledger calls Harness 2. Use what
   already solves a piece.
2. Diff FN vs GLM piece by piece (hyper-connections, indexer, linear attention, attention, router) to decide what to reuse
   and what to write new.
3. Build in gated stages against the v0 chain and dumps; measure fresh prompts twice; serve only if it beats 13–14 tok/s.

Note: `ggufx.QK_ELEMS` has no entry for dt 0 (F32). Add it before scripts list every tensor.
