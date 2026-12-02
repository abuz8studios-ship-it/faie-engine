# Universal FAIE — design, 2026-12-02

Bismillah. Ahmad's order: every model that runs on SGLang, vLLM, Modular MAX and llama.cpp must run on FAIE, each at
its trained context, faster, written in whatever language each part needs, and FAIE must show *how* it forms an answer.
Companion: `docs/LONG_CONTEXT_LEVERS_2026-12-02.md`.

## 1. Where FAIE is today (measured from disk 2026-12-02)

- Rival coverage, counted from their source: llama.cpp **170** named GGUF architectures (`src/llama-arch.cpp`,
  173 graph files); vLLM **~289** model files; SGLang **~257**; MAX **120** architecture dirs.
- FAIE: **4 native engines**, each hard-wired with `constexpr` shapes for one model (Qwen3.8-27B, Flash-Next, GLM 5.3,
  DeepSeek V4.1). `serve/faie_universal.py` sends every other architecture to llama.cpp b11960 or marks it blocked.
- Trained context, read from each GGUF header: qwen35 family 262,144; Ornith (qwen35moe) 262,144; DeepSeek, GLM,
  Nemotron 1,048,576; Gemma 4 / LFM 2.5 / Muse-Glimmer 131,072.
- What FAIE shows of its thinking: only `reasoning_content`. No probabilities, alternatives, confidence or focus.

## 2. The trilateral shape of a universal engine

170 architectures are not 170 engines. They are recipes over ~20 building blocks. Same law as `serve/faie_root.py`:

| | Meaning | What it is in code |
|---|---|---|
| **Root** (جذر) | the primitive | ~20 hand-tuned CUDA blocks: embeddings; RMS/Layer/gated norm; RoPE (standard, partial, YaRN, NTK, M-RoPE); attention (MHA/GQA/MQA, MLA, sliding-window, DSA sparse); linear mixers (Gated DeltaNet, Mamba2, RWKV7, short-conv LFM2); FFN (SwiGLU/GeGLU dense, MoE with shared experts, softmax/sigmoid routers); LM head, MTP head; every GGUF quant type as a GEMV/GEMM reader |
| **Pattern** (وزن) | the recipe | per architecture, **read from the model file** (GGUF keys / config.json): layer order, which layers attend, head counts, expert counts, rope type, **trained context**. Data, not code. |
| **Form** (صيغة) | the served shape | the compiled plan for this card: fused kernels for these exact shapes and quants, CUDA graphs captured once, KV grown on demand up to the trained context, speculation chosen per model |

New architecture = new recipe (data) + any missing root. Speed comes from the form, which stays hand-tuned.

## 3. The right language for each layer

| Layer | Language | Why |
|---|---|---|
| Kernels (roots) | CUDA C++, PTX where a hot loop needs it | only way to reach memory bandwidth on the 5090s |
| Runtime: loader, recipe planner, KV manager (CUDA VMM), scheduler, speculation, graph capture | C++ behind one C ABI (as `faie2_*` today) | no interpreter in the token loop |
| Model files | read as binary directly (GGUF, safetensors mmap) | no conversion step, exact bytes |
| Control plane: OpenAI + Ollama compatible API, registry, mapper, gates, Glass Box rendering | Python | not in the hot path; fast to change |
| Arabic semantic layer (root lens, Quran atlas) | Python + data, existing `tools/quran_atlas`, `faie_root.py` | meaning work, not speed work |

No new language is added unless a measured bottleneck needs it.

## 4. Glass Box — showing how the answer is formed

Honest labels: these are **measurements of the computation**, not emotions. "How sure it is" is probability.

| Signal | Source inside FAIE | Cost |
|---|---|---|
| Thinking trace | `reasoning_content` (exists) | none |
| Chosen token + probability, top-5 alternatives | full-vocab logits already computed for greedy argmax | one small top-k kernel |
| Confidence / hesitation per token | entropy of the same logits | same kernel |
| Draft vs verify: which tokens the drafter guessed, which the model accepted or corrected | `faie2_spec_step` accept counts | none |
| Where it was looking: top context positions per attention layer | split-KV attention already computes per-chunk maxima | small extra write |
| How the answer formed across depth (logit lens) | `faie2_get_hidden` × LM head at chosen layers | on demand only |
| Arabic root of chosen/alternative words | `faie_root` / Quran atlas | host side |

Rules: off by default, on per request (`"glass": true`); a gate proves the answer is **token-identical** with the box
on and off; speed with it off must not move (measured twice).

## 5. Build order (each step gated twice, LOG + commit + push)

1. **Qwen family native**: qwen35 engine reads shape + trained context from the GGUF; KV grown on demand in VRAM; 8/6-bit
   KV from `engine/core` kv_q8. Built and tested on GPU1, live :8300 untouched. Unlocks 6 more models on disk.
2. **Glass Box v1**: top-5 + probability + entropy + accept/correct marks, in the API and the Studio.
3. **qwen35moe** (Ornith, 262K).
4. **nemotron_h_moe** (Mamba2 hybrid, 1M).
5. **gemma4, lfm2, muse-glimmer**.
6. **Recipe compiler for the dense llama-style families** (llama, qwen2/3, mistral, mixtral, phi, gemma 1-3,
   deepseek2…), which together cover most of llama.cpp's 170; then safetensors models through the same roots.
7. Every architecture not yet native stays on llama.cpp through the door, **labelled "borrowed" in every response**, so
   no number or answer is ever presented as FAIE's when it is not.
