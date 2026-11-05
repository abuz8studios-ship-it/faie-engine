# FAIE Spec + Attribution Sheet

**Date:** 2026-11-03

**Rules**
- Competitor numbers are **CLAIMED**: published by the vendor, an author or a user. They have not been re-measured on Ahmad's box.
- FAIE numbers are **MEASURED** by FAIE's own harness on Ahmad's box.
- **Bar** = best claimed x **1.0314159** (pi percent) when higher is better, or best claimed / **1.0314159** when lower is better. Recompute the bar whenever a better claim appears.
- **Gap (x)** = bar / FAIE when higher is better, and FAIE / bar when lower is better. Gap is how far FAIE is from the bar; 1.00x means the bar is met.
- Every row states its model and hardware. When the model or rig differs from FAIE's, the gap is a direction marker, not a like-for-like comparison. The "Comparability" column says so.

## FAIE measured baseline (2026-11-03)

| Field | Value |
|---|---|
| Model | GLM-5.3-Flash Q3_K_M |
| Hardware | 2x RTX 5090 32GB, 128GB RAM, NVMe, Windows |
| Served decode | 9.02 tok/s |
| Served end-to-end | 7.13 tok/s |
| CLI decode | 9.7 tok/s |
| TTFT (28-token prompt) | 4.2 to 27.9 s |
| Prefill | token-by-token, ~170 ms/token (about 5.88 tok/s, derived) |
| VRAM expert hit rate | 0.551 |
| Concurrency | 1 lane, no batching |
| Max positions | 2051 |
| Chain gate | 4 of 5 prompts exact 16/16; prompt 0 has a near-tie fork at 0.107 nats |
| Arabic chain | 16/16 exact |
| Speculative decoding | none yet |
| Bottleneck (measured) | ~75% of each decode step is the CPU lane for experts not resident in VRAM |

Measured-data note: a 28-token prompt at ~170 ms/token predicts about 4.8 s TTFT. The 27.9 s upper end is not explained by prefill alone, so a stall or cold path needs investigation.

---

## 1. Decode (single stream)

| Metric | Best claimed (engine, value, model, hardware, source, date) | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| Absolute best single-stream decode | Maya (Project Maya), **148.6 tok/s**, GLM-5.3-Flash Maya-S + DFlash2 drafter, 32K ctx; 2x RTX 5090 + RTX 4090 48GB, i7-13700K, 188 GB RAM; [github.com/mw00/project-maya](https://github.com/mw00/project-maya); 2026 (user report #498) | 153.27 tok/s | 9.02 (served) / 9.7 (CLI) | **16.99x** | Same model family. Different quant, a third GPU (+48 GB VRAM), +60 GB RAM, speculative drafting on (FAIE has none). User-reported. |
| Same model family, one 5090 (added 2026-11-04, Ahmad's target) | PolyStrata, **59-66 tok/s**, GLM 5.3 Flash, needs a 32 GB card, quant and concurrency not stated; RTX 5090; [github.com/VecSzn/PolyStrata](https://github.com/VecSzn/PolyStrata); undated page, read 2026-11-04 | 68.07 tok/s | 11.67 (FAIE served, 11-03) | **5.83x** | Self-reported, not measured here. Whether a drafter was on is not stated. Replaces target 30. |
| Same model, one 5090 | Maya, **30 tok/s**, GLM-5.3-Flash Maya-M; 1x RTX 5090, Ryzen 9 7950X, 96 GB DDR5; same source; 2026 (#43) | 30.94 tok/s | 9.02 | **3.43x** | Same model, half FAIE's GPU count, different quant. User-reported ("30+"). |
| Same model, one 5090, Windows 11 | Maya, **23.0 tok/s**, GLM-5.3-Flash Maya-S, 128K ctx; RTX 5090, i9-13900K, 64 GB, Win11; same source (v1.1.3 #139) | 23.72 tok/s | 9.02 | **2.63x** | Closest OS match. Different quant. User-reported. |
| GLM-5.3 with MTP, offloaded experts | llama.cpp patched fork, **12.2 tok/s** (9.3-12.2), GLM-5.3 NVFP4 + MTP n-max 3; 2x RTX PRO 6000 + 4x 3090 + 251 GB RAM; [HF emwesoft](https://huggingface.co/emwesoft/GLM-5.3-NVFP4-MTP-GGUF); undated 2026 | 12.58 tok/s | 9.02 | **1.39x** | GLM-5.3 (not stated as Flash), a much larger rig, MTP on. |
| Offload research engine | FreeToken, **25 tok/s** (22-25), DeepSeek-V4-Flash MXFP4 experts; 1x RTX 5090 + 192 GiB RAM; [arXiv 2608.16157](https://arxiv.org/html/2608.16157); 2026-08-17 | 25.79 tok/s | 9.02 | **2.86x** | Different model (13B active vs GLM-5.3-Flash 18B active). Not independently replicated. |
| Offload research engine, GLM family | FreeToken, **14.9 tok/s**, GLM-5.2 753B NVFP4; 1x RTX PRO 6000 96GB + 512 GiB; same paper | 15.37 tok/s | 9.02 | **1.70x** | Larger model (40B active), larger rig. |
| Mainline llama.cpp expert cache | llama.cpp PR #29887, **67.8 tok/s**, Qwen3.8-Flash-Next 125B Q4_0; 1x RTX 5090, EPYC 7742; [developersdigest](https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026); 2026-10-07 | 69.93 tok/s | 9.02 | **7.75x** | Much smaller model. 89% cache hit rate vs FAIE 55%. |
| KTransformers on 2x 5090 | KTransformers + SGLang, **33 tok/s**, MiniMax M2.1 FP8; 2x RTX 5090 + 768 GB DRAM; reddit r/LocalLLaMA 1pw7g4e; 2025-12 | 34.04 tok/s | 9.02 | **3.77x** | Same GPUs. Different model, 6x the RAM. |
| Datacenter upper bound (MTP) | llama.cpp Unsloth MTP PR, **86.5 tok/s**, GLM-5.3-Flash UD-IQ1_S, MTP n=2; 1x B200 (fully in VRAM); [unsloth docs](https://unsloth.ai/docs/models/glm-5.3-flash.md); 2026-09-04 | 89.22 tok/s | 9.02 | **9.89x** | Same model, 1-bit, no offload. Ceiling reference only. |
| Served end-to-end tok/s | no competitor e2e claim found | n/a | 7.13 | n/a | See "Not found". |

## 2. Prefill / TTFT

FAIE prefill = 1 / 0.170 s ≈ **5.88 tok/s** (derived from the measured ms/token).

| Metric | Best claimed | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| Absolute best prefill | vLLM TP2 + EXL3, **11,157 tok/s** (units unlabeled), DeepSeek-V4.1-Flash ~2.0 bpw; 2x RTX PRO 6000 96GB, GPU-only; [HF diffbot](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-2.0bpw-2x-RTX-PRO-6000); 2026-10-24 | 11,507.5 tok/s | 5.88 | **1956x** | 192 GB VRAM, no offload. Not comparable; ceiling only. |
| Offload prefill on 2x 5090 | KTransformers + SGLang (kt-kernel), **~4000 tok/s**, MiniMax M2.1 FP8; 2x RTX 5090 + 768 GB; reddit 1pw7g4e; 2025-12-26 | 4,125.7 tok/s | 5.88 | **701x** | Same GPUs. Different model, approximate number, prompt length not stated. |
| Offload prefill on one 5090 | Strata 0.1.55, **1612.3 tok/s**, DeepSeek-V4.1-Flash IQ2_XXS; 1x RTX 5090, Xeon Gold 6330, ~384 GB; [Strata #4931](https://github.com/Niko1221/Strata/issues/4931); 2026-11-01 | 1,662.9 tok/s | 5.88 | **283x** | Different model, 139K cold prompt, community report. |
| Windows, 128 GB RAM class | PolyStrata 0.1.44.1, **805.4 tok/s** (10,067 tok in 10.02 s), DeepSeek-V4-Flash IQ2_XXS; RTX 5090 D v2 24GB, 128 GB DDR5, Win10; [PolyStrata #21](https://github.com/VecSzn/PolyStrata/issues/21); 2026-10-15 | 830.7 tok/s | 5.88 | **141x** | Closest box class to FAIE. Different model. |
| Mainline llama.cpp, one 5090 | llama.cpp server b10200, **328.82 tok/s**, DeepSeek-V4-Flash-0731 UD-Q8_K_XL; 1x RTX 5090, 512 GB DDR5; [HF unsloth disc. 4](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/discussions/4); 2026-08-01 | 339.15 tok/s | 5.88 | **57.7x** | Different model, 4x FAIE's RAM. |
| GLM family on 2x 5090 | ik_llama.cpp -sm graph, **~44 tok/s**, GLM-4.7 IQ5_K; 2x RTX 5090, 2x Xeon E5-2696 v4 DDR4; [HF ubergarm disc. 5](https://huggingface.co/ubergarm/GLM-4.7-GGUF/discussions/5); 2026-01-21 | 45.38 tok/s | 5.88 | **7.72x** | Same GPUs, older GLM, provisional number. |
| TTFT per prompt token (lower is better) | PolyStrata, **0.995 ms/token** (10.02 s / 10,067 tok); same source | 0.965 ms/token | 170 ms/token (prefill); 150-996 ms/token from the TTFT range | **176x** | Normalized, so prompt lengths differ (10K vs 28). |
| Long-prompt TTFT, 128K (lower) | PolyStrata 0.1.45-poly.2, **249.2 s** for 133,467 tokens; same source; 2026-10-20 | 241.6 s | cannot run (max 2051 positions) | n/a | FAIE context cap blocks this. |
| Max prompt served | PolyStrata, **517,173 tokens** (1154.1 s); same source | 533,420 tokens | 2,051 positions | **260x** | Capability gap, not speed. |

## 3. Batching / concurrency

FAIE runs 1 lane, so its aggregate equals its single-stream rate: 9.02 tok/s. Per-lane TPOT at N=1 = 1000 / 9.02 = 110.9 ms (derived).

| Metric | Best claimed | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| Aggregate output, CPU/GPU offload class | KTransformers kt-kernel, **87.58 tok/s @ N=8**, DeepSeek-R1-0528 FP8; 8x L20 + Xeon Gold 6454S; [github kvcache-ai/ktransformers](https://github.com/kvcache-ai/kTransformers); undated, checked 2026-11-03 | 90.33 tok/s | 9.02 (N=1) | **10.0x** | Offload design like FAIE's, but 8 GPUs and a different model. |
| Aggregate output, single consumer GPU + CPU experts | KTransformers balance_serve v0.2.4, **40 tok/s** (from 17), DeepSeek-R1-Q4KM (corrected; the section heading names it); Xeon6 + MRDIMM-8800 + RTX 4090D; [balance-serve.md](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/balance-serve.md) | 41.26 tok/s | 9.02 | **4.57x** | Closest class. N not stated. |
| Aggregate output on one RTX 5090 | vLLM, **1,157 tok/s @ N=16**, Qwen3-Coder-30B-A3B AWQ; 1x RTX 5090; [riftstack](https://riftstack.ai/research/optimizing-qwen3-coder-rtx5090-pro6000); 2026-03-05 | 1,193.3 tok/s | 9.02 | **132x** | Model fits fully in VRAM, 3B active. Not comparable. |
| Per-lane TPOT @ N=16 (lower) | vLLM, **13.6 ms**, same row | 13.19 ms | 110.9 ms (N=1) | **8.41x** | N differs (16 vs 1), model differs. |
| Per-lane decode @ N=16, MLA MoE | SGLang 0.5.6, **64.6 tok/s/user**, DeepSeek-R1 NVFP4; B200 TP4/EP4; [InferenceX](https://inferencex.semianalysis.com/blog/sglang-0-5-6-b200-deepseek-r1-fp4-up-to-1-8x); 2026-05-02 (corrected from 2025-12-31) | 66.63 tok/s/user | n/a (no N=16) | n/a | Datacenter. Same architecture class. |
| Absolute aggregate | TensorRT-LLM, **43,146.2 tok/s** @ conc 7168, DeepSeek-R1-0528 FP4; 8x B200; [TRT-LLM blog](https://nvidia.github.io/TensorRT-LLM/latest/blogs/Best_perf_practice_on_DeepSeek-R1_in_TensorRT-LLM.html) | 44,501.7 tok/s | 9.02 | 4,934x | Ceiling only. Per lane this is 6.18 tok/s. |
| Max concurrent lanes | many engines run N=16+ | 16 (target) | 1 | 16x | Capability gap. |

## 4. Quantization

The FAIE Q3_K_M file size, KLD and top-1 agreement vs BF16 are **not in the measured inputs**. FAIE's chain gate (exact-token chains) is a different, stricter-per-prompt measure, not KLD.

| Metric | Best claimed | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| GLM-5.3-Flash 3-bit size (lower) | Unsloth UD-Q3_K_XL, **147.54 GB**; [unsloth docs](https://unsloth.ai/docs/models/glm-5.3-flash); 2026-08/09 | 143.05 GB | not measured | n/a | Same model. Q3_K_XL is not Q3_K_M. |
| GLM-5.3-Flash 3-bit mean KLD (lower) | Unsloth UD-Q3_K_XL, **0.159697**; same | 0.15483 | not measured | n/a | Same model. |
| GLM-5.3-Flash 3-bit top-1 agreement | Unsloth UD-Q3_K_XL, **86.25%**; same | 88.96% | not measured (chain gate 4/5 exact) | n/a | Same model, different metric. |
| GLM-5.3-Flash 4-bit top-1 agreement | Unsloth UD-Q4_K_XL, **92.22%** at 199.71 GB; same | 95.12% | n/a | n/a | Larger than FAIE's RAM+VRAM budget allows comfortably. |
| Smallest GLM-5.3-Flash (lower) | Unsloth UD-IQ1_S, **93.09 GB** (top-1 70.89%, KLD 0.67); same | 90.25 GB | n/a | n/a | Large quality loss. |
| ~3 bpw mean KLD, any MoE (lower) | ExLlamaV3 EXL3, **0.141** at 3.00 bpw, MiniMax-M2; [HF turboderp](https://huggingface.co/turboderp/MiniMax-M2-exl3); 2025-11 | 0.1367 | not measured | n/a | Different model. |
| FP4 accuracy retention | NVFP4 ModelOpt, MMLU-Pro **84.2** (FP8 ref 85), DeepSeek-R1-0528; [HF nvidia](https://huggingface.co/nvidia/DeepSeek-R1-0528-NVFP4) | 86.85 | n/a | n/a | The bar exceeds the FP8 reference, so x1.0314 is not a meaningful retention target here. |
| Equal-VRAM accuracy, dynamic expert precision | DynaExq, **77.57%** (vs static PTQ 73.09%), Qwen3-80B; [arXiv 2511.15015](https://arxiv.org/abs/2511.15015) | 80.01% | n/a | n/a | Different model. |

Inconsistency to check against disk: some technique notes describe FAIE's model as "~745B-class" and say NVMe is required. The rows here put GLM-5.3-Flash at 321B total / 18B active (Maya README) with BF16 = 641.64 GB (Unsloth). On that basis Q3_K_M would be on the order of 150 GB, which fits in 64 GB VRAM + 128 GB RAM. Check the actual GGUF size on disk before planning an NVMe tier.

## 5. Speculative decoding / MTP

FAIE today has no speculative decoding, so its speedup is 1.00x.

| Metric | Best claimed | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| Lossless MTP speedup | TensorRT-LLM MTP-Eagle nextn=3, **2.16x**, DeepSeek-R1; 8x B200 batch 1; [TRT-LLM blog02](https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog02_DeepSeek_R1_MTP_Implementation_and_Optimization.html) | 2.228x | 1.00x | **2.23x** | Datacenter, all weights in VRAM. |
| Any drafter on a large MoE | SGLang Spec V2 + DFlash, **4.3x** vs no-spec (1.5x vs native MTP), Qwen3.5-397B-A17B BF16; 8x B200; [lmsys DFlash v2](https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/); 2026-06-15 | 4.435x | 1.00x | **4.44x** | Datacenter. No GLM DFlash drafter is cited except Maya's DFlash2. |
| Same model MTP speedup | llama.cpp Unsloth MTP PR, **1.476x** (58.6 -> 86.5 tok/s at n=2), GLM-5.3-Flash UD-IQ1_S; 1x B200; [unsloth docs](https://unsloth.ai/docs/models/glm-5.3-flash.md) | 1.522x | 1.00x | **1.52x** | Same model, no offload. Ratio derived from the two published values. |
| GLM-5.3 MTP with offloaded experts | patched llama.cpp, **~1.22x** (about 10 -> 12.2 tok/s), acceptance 74.9%; emwesoft card | 1.258x | 1.00x | **1.26x** | Offload, like FAIE. Ratio derived. |
| GLM MTP accept length @ 4 steps | Zhipu GLM-5 report, **2.76** tokens/step; [arXiv 2602.15763](https://arxiv.org/html/2602.15763); 2026-02 | 2.847 | n/a | n/a | Private prompt set. |
| GLM MTP acceptance, 1 draft token | vLLM recipe, **>90%**, GLM-4.5/4.6; [vLLM GLM recipe](https://docs.vllm.ai/projects/recipes/en/latest/GLM/GLM.html) | 92.83% | n/a | n/a | Guidance, not a benchmark. |
| MoE MTP on llama.cpp | llama.cpp PR #23398 author: "For the MoE model I don't observe a speed-up" | n/a | n/a | n/a | Warning: naive MTP may not help an offloaded MoE. Pair it with expert-union-aware drafting. |

## 6. Kernels

FAIE has **no kernel-level measurement** in this snapshot. The bars are recorded so the gap can be filled once FAIE profiles with ncu.

| Metric | Best claimed | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| Decode speedup from PDL, SM120 | llama.cpp PR #22522, **1.22x** tg (191.59 -> 233.26 t/s), Qwen3.5-MoE 35B-A3B; RTX PRO 6000 Blackwell; 2026-05-20 | 1.258x | not measured | n/a | Same SM family as the 5090. Under Amdahl it acts on the ~25% GPU share of FAIE's step. |
| MoE batch-1 % of speed-of-light | Cohere megakernel, **62%** (292 of 470 tok/s), 30B-A3.3B MoE BF16; H100; [cohere.com/blog/megakernels](https://cohere.com/blog/megakernels); 2026-09-08 | 63.95% | not measured | n/a | Datacenter. |
| Batch-1 bandwidth utilization | Hazy megakernel, **78%** HBM, Llama-3.2-1B; H100; 2025-05-27 | 80.45% | not measured | n/a | Small dense model. |
| Sustained DRAM bandwidth, consumer Blackwell | worklog, **946 GB/s** (98.5% of spec); RTX 5080; 2026-07-02 | 975.7 GB/s | not measured | n/a | The bar exceeds the 5080's 960 GB/s spec. Re-derive on the 5090 as a % of spec. |
| MLA decode TFLOPS | FlashMLA, **660 TFLOPS** dense (H800); **1024 TFLOPS** sparse (B200, CUDA 13.3) | 680.7 / 1,056.2 | not measured | n/a | SM90/SM100 only. No SM120 port is cited. |
| MoE grouped GEMM bandwidth | DeepGEMM masked, **2,064 GB/s** at 4x256 tokens; H800 | 2,128.8 GB/s | not measured | n/a | HBM, not GDDR7. |
| Attention forward TFLOPS | FlashAttention-4, **1,613 TFLOPS** BF16; B200; 2026-03-05 | 1,663.7 | not measured | n/a | Datacenter. |
| Mixed-precision small-batch GEMM | Marlin, **~3.9x** vs FP16 to batch 16-32; A10 | 4.02x | not measured | n/a | INT4, not Q3_K. |
| Megakernel forward latency (lower) | Hazy, **680 µs** Llama-1B; B200 | 659.3 µs | not measured | n/a | Tiny model. |

## 7. Arabic

FAIE measured Arabic **correctness** (chain 16/16 exact), not tokenizer efficiency. No published GLM tokenizer Arabic fertility was found.

| Metric | Best claimed | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| Fertility, ATB3 MSA (lower) | ALLaM tokenizer, **1.24 tok/word**; [arXiv 2603.15773](https://arxiv.org/abs/2603.15773); LREC 2026 | 1.202 | not measured (GLM tokenizer) | n/a | Different tokenizer. FAIE must measure GLM on ATB3. |
| Tokens per 1,000 Arabic words, UN 2015 (lower) | ALLaM, **1,408**; [Bayanat-Labs index](https://github.com/Bayanat-Labs/arabic-token-tax-index); 2026-10-16 | 1,365.1 | not measured | n/a | The same harness can be run on GLM-5.3-Flash. |
| Same metric, next FAIE target tokenizer | DeepSeek V3/V4, **2,278** (worst modern tokenizer; Ar/En 1.65) | 2,208.6 | n/a | n/a | Arabic costs about 1.6x English tokens on V4.1. |
| Arabic words/s after vocab expansion | AraLLaMA-7B, **20.37 words/s** (from 4.55); [arXiv 2412.12310](https://arxiv.org/abs/2412.12310) | 21.01 words/s | not measured | n/a | 7B dense. FAIE should report Arabic words/s. |
| Arabic exact-chain correctness | no competitor publishes this | n/a | 16/16 exact | n/a | FAIE-only gate. |

## 8. Autonomous optimization harness (AlphaEvolve-class)

FAIE has a correctness gate (chain gate 4/5 exact) but **no measured autonomous-optimizer speedup** yet.

| Metric | Best claimed | FAIE bar | FAIE measured now | Gap | Comparability |
|---|---|---|---|---|---|
| Mean kernel speedup, agentic evolve | AMD GEAK-OpenEvolve, **3.42x** over unoptimized Triton refs; MI300; [rocm blog](https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html); 2025-12-23 | 3.527x | not measured | n/a | Weak baselines inflate it. |
| Mean speedup, contrastive RL | CUDA-L1, **3.12x** mean (median 1.42x); A100; [arXiv 2507.14111](https://arxiv.org/html/2507.14111v9) | 3.218x | not measured | n/a | Median is the honest number. |
| Consumer GPU transfer | CUDA-L1, **2.51x** mean (median 1.18x); RTX 3090 | 2.589x | not measured | n/a | Closest GPU class. |
| Production kernel win | AlphaEvolve, **1.325x** FlashAttention (peak), **1.23x** Gemini kernel; [DeepMind](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/); 2025-05-14 | 1.367x / 1.269x | not measured | n/a | Vendor-reported. |
| End-to-end LLM decode from an evolved kernel | OpenEvolve, **+12.5%** avg (σ 38.3%, 6/20 workloads regressed); Qwen3-0.6B, Apple GPU | 1.160x | not measured | n/a | Shows why per-workload Pareto acceptance is needed. |
| Verified-protocol reality check | KernelBench-Verified, best model **0.88x** geomean (1.43x under the standard protocol); H200; [alphaxiv 2607.16241](https://www.alphaxiv.org/abs/2607.16241.md) | 0.908x | n/a | n/a | Honest evaluation erases most claimed gains. FAIE's exact-chain gate is the right defence. |

---

## 9. Full attribution table (every kept row)

Quotes are reproduced as recorded by the research pass. A pipe inside a quote is escaped as `\|`. Rows marked [corrected] carry the verifier's correction.

### Decode (16)

| # | Engine | Value | Model | Hardware | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| D1 | FreeToken | 25 tok/s | DeepSeek-V4-Flash, MXFP4 experts | 1x RTX 5090 + 192 GiB | 2026-08-17 | https://arxiv.org/html/2608.16157 | "22–25 tok/s on DeepSeek-V4-Flash" |
| D2 | FreeToken | 14.9 tok/s | GLM-5.2 753B NVFP4 | 1x RTX PRO 6000 + 512 GiB | 2026-08-17 | https://arxiv.org/html/2608.16157 | "14.9 tok/s against llama.cpp's 7.3 (2.0×)" |
| D3 | llama.cpp | 7.3 tok/s | GLM-5.2 753B NVFP4 | 1x RTX PRO 6000 + 512 GiB | 2026-08-17 | https://arxiv.org/html/2608.16157 | "14.9 tok/s against llama.cpp's 7.3 (2.0×)" |
| D4 | llama.cpp | 10.6 tok/s | GLM-5.2 UD-IQ1_M | RTX 5090 + 3090 Ti, 186 GB DDR5 | 2026-06 | https://www.reddit.com/r/LocalLLaMA/comments/1uclt1q/glm52_udiq1_m_on_llamacpp_5090_3090_ti_speed_test/ (read through the prismix.dev mirror) | "Holds steady around 10.6 t/s through 580+ decoded tokens" |
| D5 | llama.cpp fork (glm-dsa + NVFP4) | 12.2 tok/s | GLM-5.3 NVFP4 + MTP | 2x PRO 6000 + 4x 3090 + 251 GB | undated 2026 | https://huggingface.co/emwesoft/GLM-5.3-NVFP4-MTP-GGUF | "9.3-12.2 tok/s" |
| D6 | Maya | 148.6 tok/s | GLM-5.3-Flash Maya-S + DFlash2 | 2x 5090 + 4090 48GB, 188 GB | 2026 (#498) | https://github.com/mw00/project-maya | "148.6 / 123.4 tokens/s" |
| D7 | Maya | 30 tok/s | GLM-5.3-Flash Maya-M | 1x 5090, 96 GB | 2026 (#43) | https://github.com/mw00/project-maya | "30+ tokens/s" |
| D8 | Maya | 44.1 tok/s | DeepSeek-V4.1-Flash Maya-XS | 1x 4090, 192 GB | 2026 (#503) | https://github.com/mw00/project-maya | "44.1 tokens/s" |
| D9 | Maya | 27.8 tok/s | DeepSeek-V4.1-Flash Maya-XS | 1x 3090, 125 GB DDR4 | 2026-10-25 | https://github.com/mw00/project-maya/pull/476 | "12.9 tok/s → 27.8 tok/s" (reconstructed from a table) |
| D10 | Maya | 72.3 tok/s | DeepSeek-V4.1-Flash Maya-S | 1x PRO 6000, 253 GB, Win11 | 2026 (#737) | https://github.com/mw00/project-maya | "72.3 tokens/s" |
| D11 | Strata | 25 tok/s | DeepSeekV4.1-Flash-1017 2.00 bpw | 1x Radeon AI PRO R9700, 251 GB | undated | https://github.com/Niko1221/Strata | "21 to 25" |
| D12 | llama.cpp (MoE cache) | 67.8 tok/s | Qwen3.8-Flash-Next 125B Q4_0 | 1x 5090, EPYC 7742 | 2026-10-07 | https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026 | "67.8 tokens/s (2.20x) vs 30.8 for default --fit" |
| D13 | KTransformers | 13.69 tok/s | DeepSeek-V3/R1 Q4_K_M, 6 experts | 4090D + 2x Xeon 6454S | 2025-02 | https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/DeepseekR1_V3_tutorial.md | "Decode token/s \| 13.69 \| 12.208 \| 10.303 \| 8.73 \| 4.51" |
| D14 | llama.cpp | 4.51 tok/s | DeepSeek-V3/R1 Q4_K_M | 4090D + 2x Xeon 6454S | 2025-02 | same as D13 | same as D13 |
| D15 | KTransformers + SGLang | 33 tok/s | MiniMax M2.1 FP8 | 2x 5090 + 768 GB | 2025-12 | https://reddit.com/r/LocalLLaMA/comments/1pw7g4e/ktransformers_supports_minimax_m21_2x5090_768gb/ | "Decode: 33 tokens/s" |
| D16 | llama.cpp (Unsloth MTP PR) | 86.5 tok/s | GLM-5.3-Flash UD-IQ1_S, MTP n=2 | 1x B200 | 2026-09-04 | https://unsloth.ai/docs/models/glm-5.3-flash.md | "58.6 MTP off vs 86.5 at n=2" (paraphrased from table cells) |

### Prefill (17)

| # | Engine | Value | Model | Hardware | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| P1 | KTransformers V0.3-preview | 286.55 tok/s | DeepSeek-V3, 6 of 8 experts | 2x Xeon 6454S + 4090D | 2025-02-10 | https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/DeepseekR1_V3_tutorial.md | "286.55 (selectively using 6 experts, V0.3 only)" |
| P2 | KTransformers V0.3-preview | 255.26 tok/s | DeepSeek-V3, 8 experts | same | 2025-02-10 | same | "255.26 (optimized AMX-based MoE kernel, V0.3 only)" |
| P3 | llama.cpp (KT baseline) | 10.31 tok/s | DeepSeek-V3 Q4_K_M | 2x Xeon 6454S + 4090D | 2025-02-10 | same | "10.31 tokens/s in llama.cpp with 2×32 cores" |
| P4 | KTransformers AMX v0.3+ | 347 tok/s | Qwen3-235B-A22B (not explicit) | Xeon 4th gen + 4090 | 2025 | https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/AMX.md | "up to 347 tokens/s prefill performance in the workstation scenario" |
| P5 | KTransformers + SGLang | ~4000 tok/s | MiniMax M2.1 FP8 | 2x 5090 + 768 GB | 2025-12-26 | https://reddit.com/r/LocalLLaMA/comments/1pw7g4e/ktransformers_supports_minimax_m21_2x5090_768gb/ | "2x5090 + 768GB DRAM yeilds prefill 4000 tps, decode 33 tps" |
| P6 | llama.cpp server b10200 | 328.82 tok/s | DeepSeek-V4-Flash-0731 UD-Q8_K_XL | 1x 5090, 512 GB | 2026-08-01 | https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/discussions/4 | "prompt eval time = 18s / 6184 tokens ( 328.82 tokens per second)" |
| P7 | llama.cpp server b10200 | 29 s TTFT | same | same | 2026-08-01 | same | "prompt eval time = 29s / 6282 tokens ( 215.05 tokens per second)" |
| P8 | ik_llama.cpp | 263.25 tok/s | Kimi-K2.5 Q4_X | 1x 5090 + EPYC 9355 | 2026-02-05 | https://huggingface.co/QuantPasture/Kimi-K2.5-GGUF/discussions/5 | "\| 0 \| 263.25 \| 19.99" |
| P9 | ik_llama.cpp | 148.58 tok/s | Kimi-K2.5 Q4_X | same | 2026-02-05 | same | "\| 126976 \| 148.58 \| 14.40" |
| P10 | ik_llama.cpp | 629.39 tok/s | Qwen3.5-397B IQ4_KSS | 10x 3090, TR PRO 3995WX | 2026-03-29 | https://github.com/ikawrakow/ik_llama.cpp/discussions/1544 | "\| 8192 \| 2048 \| 0 \| 13.016 \| 629.39" |
| P11 | ik_llama.cpp -sm graph | ~44 tok/s | GLM-4.7 IQ5_K | 2x 5090, 2x E5-2696 v4 | 2026-01-21 | https://huggingface.co/ubergarm/GLM-4.7-GGUF/discussions/5 | "~44 t/s" |
| P12 | ik_llama.cpp | 87.11 tok/s | MiniMax 2.5 | 1x 3090, 2x Xeon 6154 | 2026-03-26 | https://forum.level1techs.com/t/trying-hybrid-inference-gpu-cpu-again-ik-llama-cpp/247625 | "MiniMax 2.5 (~127k): 87.11 tok/s prefill, 11.62 tok/s generation" |
| P13 | Strata 0.1.55 | 1612.3 tok/s | DeepSeek-V4.1-Flash IQ2_XXS | 1x 5090, ~384 GB | 2026-11-01 | https://github.com/Niko1221/Strata/issues/4931 | "139076 read in 86260 ms (1612.3 tok/s)" |
| P14 | PolyStrata 0.1.44.1 | 10.02 s TTFT | DeepSeek-V4-Flash-0731 IQ2_XXS | 5090 D v2 24GB, 128 GB, Win10 | 2026-10-15 | https://github.com/VecSzn/PolyStrata/issues/21 | "long-8000 \| 10067 \| 10.02 \| 805.4" |
| P15 | PolyStrata 0.1.45-poly.2 | 249.2 s TTFT | same | same | 2026-10-20 | same | "535.6 (249.2)" |
| P16 | vLLM 0.13 + vllm_exl3 | 80.6 s TTFT | DeepSeek-V4.1-Flash EXL3 3.0 bpw | 1x 3090, 503 GB | 2026-10-02 | https://github.com/0xSero/dsv41-flash-offload/wiki | "65,536 \| 813.2 \| 80.6" |
| P17 | vLLM TP2 + EXL3 | 11,157 (units unlabeled) | DeepSeek-V4.1-Flash EXL3 ~2.0 bpw | 2x PRO 6000, GPU-only | 2026-10-24 | https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-2.0bpw-2x-RTX-PRO-6000 | "Fresh 40K-token prefill ... 11,157–11,467" |

### Batching (15)

| # | Engine | Value | Model | Hardware | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| B1 | vLLM | 1,157 tok/s @ N=16 | Qwen3-Coder-30B-A3B AWQ | 1x 5090 | 2026-03-05 | https://riftstack.ai/research/optimizing-qwen3-coder-rtx5090-pro6000 | "MCR=16 gives 1,157 tok/s with sub-second TTFT (956ms)" |
| B2 | vLLM | 13.6 ms TPOT @ N=16 | same | same | 2026-03-05 | same | "16 \| 1,157 \| 956 \| 13.6" |
| B3 | vLLM | 779 tok/s @ N=16 | Qwen3-Coder-Next-FP8 | 1x PRO 6000 | 2026-03-05 | same | "vLLM \| 16 \| 779 \| 2,882 \| 19.9" |
| B4 | SGLang | 733 tok/s @ N=16 | Qwen3-Coder-Next-FP8 | 1x PRO 6000 | 2026-03-05 | same | "SGLang \| 16 \| 733 \| 1,760 \| 21.6" |
| B5 | SGLang 0.5.6 | 1,500 tok/s/GPU @ N=16 | DeepSeek-R1 NVFP4 | B200 TP4/EP4 | 2026-05-02 [corrected] | https://inferencex.semianalysis.com/blog/sglang-0-5-6-b200-deepseek-r1-fp4-up-to-1-8x | "16 \| 1,471 \| 63.8 \| 1,500 \| 64.6 \| 1.02x" |
| B6 | SGLang 0.5.6 | 64.6 tok/s/user @ N=16 | DeepSeek-R1 NVFP4 | B200 TP4/EP4 | 2026-05-02 [corrected] | same | same as B5 |
| B7 | vLLM | 539.06 tok/s @ N=16 | DeepSeek V4 Flash | 4x H200 | 2026-04 | https://blog.desigeek.com/post/2026/04/benchmarking-oss-llms/ | "DeepSeek V4 Flash \| 4x H200 \| 539.06 \| 2228.17 \| 20.34" |
| B8 | vLLM | 509.93 tok/s @ N=16 | GLM-5.1-FP8 | 8x H200 | 2026-04 | same | "GLM-5.1-FP8 \| 8x H200 \| 509.93 \| 763.64 \| 27.79" |
| B9 | vLLM | 1,358.19 tok/s @ N=16 | MiniMax M2.1 | 8x H200 | 2026-04 | same | "MiniMax M2.1 \| 8x H200 \| 1358.19 \| 235.56 \| 10.51" |
| B10 | TensorRT-LLM | 274.72 tok/s/user @ N=1 | DeepSeek-R1 FP4 + MTP | 8x B200 | undated (2025) | https://nvidia.github.io/TensorRT-LLM/latest/blogs/Best_perf_practice_on_DeepSeek-R1_in_TensorRT-LLM.html | "Per User Output Throughput (tokens/sec/user): 274.7188" |
| B11 | TensorRT-LLM | 43,146.2 tok/s @ conc 7168 | DeepSeek-R1-0528 FP4 | 8x B200 | undated (2025) | same | "Total Output Throughput (tokens/sec): 43146.2042" |
| B12 | KTransformers kt-kernel | 87.58 tok/s @ N=8 | DeepSeek-R1-0528 FP8 | 8x L20 + Xeon 6454S | undated, checked 2026-11-03 | https://github.com/kvcache-ai/kTransformers | "87.58 tokens/s (8-way concurrency)" |
| B13 | KTransformers balance_serve v0.2.4 | 40 tok/s | DeepSeek-R1-Q4KM [corrected] | Xeon6 + MRDIMM-8800 + 4090D | undated | https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/balance-serve.md | "total output throughput increased from 17 tokens/s to 40 tokens/s" |
| B14 | vLLM (tt-metal) | 778 tok/s @ N=16 | gpt-oss-20b bfp8 | 8x Tenstorrent P150 | 2026-09-05 | https://huggingface.co/changh95/gpt-oss-20b-p150x8 | "16 \| 778 \| 48.7" |
| B15 | llama.cpp batched-bench | 147.27 tok/s @ B=4 | gpt-oss-120b MXFP4 | M2 Ultra 192GB | 2025-08 | https://github.com/ggml-org/llama.cpp/discussions/15396 | "gpt-oss-120b ... B=4 ... S_TG 147.27" (table cells) |

### Quantization (19)

| # | Engine | Value | Model | Hardware | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| Q1 | Unsloth UD-IQ1_S | 93.09 GB | GLM-5.3-Flash | n/a | 2026-08/09 | https://unsloth.ai/docs/models/glm-5.3-flash | "retains 71% of top-1% accuracy whilst being 85% smaller vs BF16" |
| Q2 | Unsloth UD-Q2_K_XL | 108.72 GB | GLM-5.3-Flash | n/a | 2026-08/09 | same | "Dynamic 2-bit UD-Q2_K_XL is 109GB, is 83% smaller and retains 78%" |
| Q3 | Unsloth UD-Q3_K_XL | 147.54 GB | GLM-5.3-Flash | n/a | 2026-08/09 | same | "Dynamic 3-bit is 76% smaller and retains 87% accuracy." |
| Q4 | Unsloth UD-Q4_K_XL | 199.71 GB | GLM-5.3-Flash | n/a | 2026-08/09 | same | "Dynamic 4-bit UD-Q4_K_XL is 200GB, is 69% smaller and retains 93%" |
| Q5 | Unsloth dynamic 1-bit | 192 GB | DeepSeek-V3.1 671B | n/a | 2025-09 | https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs/unsloth-dynamic-ggufs-on-aider-polyglot | "dynamic 5-bit attains 70.7% on Aider Pass-2, whilst dynamic 1-bit attains 55.7%" |
| Q6 | Unsloth Q3_K_XL | 75.6% Aider | DeepSeek-V3.1 | n/a | 2025-09-10 | https://unsloth.ai/docs/basics/deepseek-v3.1-how-to-run-locally | "Our Dynamic 3-bit DeepSeek V3.1 GGUF scores 75.6%" |
| Q7 | Unsloth TQ1_0 | 170 GB | DeepSeek-V3.1 | n/a | 2025-09-10 | same | "uses 170GB of disk space" |
| Q8 | EXL3 | KLD 0.400 @ 2.00 bpw | MiniMax-M2 | n/a | 2025-11 | https://huggingface.co/turboderp/MiniMax-M2-exl3 | "2.00 \| 0.400 \| 10.92 \| 80.5%" |
| Q9 | EXL3 | KLD 0.141 @ 3.00 bpw | MiniMax-M2 | n/a | 2025-11 | same | "3.00 \| 0.141 \| 8.99 \| 87.8%" |
| Q10 | EXL3 | KLD 0.087 @ 4.00 bpw | MiniMax-M2 | n/a | 2025-11 | same | "4.00 \| 0.087 \| 8.58 \| 89.6%" |
| Q11 | QTIP | ppl 3.70 @ 2 bpw | Llama 2 70B | n/a | 2025-06-18 | https://arxiv.org/html/2406.11235v4 | "QTIP 2.00 6.52 5.80 4.83 4.21 7.99 7.31 6.56 6.08 5.86" |
| Q12 | AQLM | ppl 3.83 @ 2 bpw | Llama 2 70B | n/a | 2025-06-18 | same | "X 2+Y 9.64 6.58 5.63 4.91 – – – – 6.14 5.33 3.83" |
| Q13 | llama.cpp IQ1_M | ppl 4.829 | LLaMA-v2-70B | n/a | 2024-03-26 | https://github.com/ggml-org/llama.cpp/pull/6302 | "PPL(LLaMA-v2-70B) = 4.8294" |
| Q14 | HQQ 2-bit | ppl 4.13 | Llama-2-70B | n/a | 2023-12 | https://huggingface.co/mobiuslabsgmbh/Llama-2-70b-hf-2bit_g16_s128-HQQ | "outperforms an fp16 LLama-2-13B (perplexity 4.13 vs. 4.63)" |
| Q15 | BitNet b1.58 | 0.4 GB non-emb | BitNet b1.58 2B4T | n/a | 2025-04-16 | https://arxiv.org/html/2504.12285 | "Memory (Non-emb) 2.6GB 0.7GB 0.7GB 0.4GB" |
| Q16 | PrismML 1-bit Bonsai | 1.15 GB | Bonsai 8B | n/a | 2026-03 | https://huggingface.co/prism-ml/Bonsai-8B-mlx-1bit | "1.125 bpw" |
| Q17 | PrismML Ternary Bonsai | 1.75 GB | Ternary Bonsai 8B | n/a | 2026-04-16 | https://prismml.com/news/prismml-introduces-ternary-bonsai-model-family | "delivers an average improvement of 5 benchmark points" |
| Q18 | TensorRT-LLM NVFP4 | MMLU-Pro 84.2 | DeepSeek-R1-0528 | Blackwell | 2025 | https://huggingface.co/nvidia/DeepSeek-R1-0528-NVFP4 | "reducing the disk size and GPU memory requirements by approximately 1.6x" |
| Q19 | DynaExq | 77.57% | Qwen3-80B | n/a | 2026-09-10 (v4) | https://arxiv.org/abs/2511.15015 | "improves accuracy over static PTQ on Qwen3-80B (73.09% to 77.57%)" |

### Speculative decoding (23)

| # | Engine | Value | Model | Hardware | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| S1 | DeepSeek MTP | 85% (85-90) acceptance | DeepSeek-V3 | H800 cluster | 2024-12-27 | https://arxiv.org/abs/2412.19437 | "acceptance rate of the second token prediction ranges between 85% and 90%" |
| S2 | DeepSeek MTP | 1.8x TPS | DeepSeek-V3 | H800 cluster | 2024-12-27 | same | "delivering 1.8 times TPS (Tokens Per Second)" |
| S3 | SGLang | 2.18 accept len | DeepSeek V3 | 16x H200 | 2025-07-17 | https://www.lmsys.org/blog/2025-07-17-mtp | "MTP, 3-token window, topk=1 ... 81.5 tokens/s ... 2.18" |
| S4 | SGLang | 1.608x | DeepSeek V3 | 16x H200 | 2025-07-17 | same | "82.0 tokens/s per rank ... +60.8% ... acceptance length 2.44" |
| S5 | TensorRT-LLM | 2.16x | DeepSeek-R1 | 8x B200 | 2025 (upd. 2026-10-26) | https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog02_DeepSeek_R1_MTP_Implementation_and_Optimization.html | "2.16x speedup compared with the baseline nextn=0" |
| S6 | TensorRT-LLM (relaxed, lossy) | 2.33x | DeepSeek-R1 | 8x B200 | same | same | "relaxed acceptance raises this to 2.33x" (summarizer wording) |
| S7 | Zhipu GLM-5 | 2.76 accept len | GLM-5 744B | not stated | 2026-02 | https://arxiv.org/html/2602.15763 | "Table 2: GLM-5 Accept Length 2.76" |
| S8 | Zhipu GLM-5 report | 2.55 accept len | DeepSeek-V3.2 | not stated | 2026-02 | same | "Table 2: DeepSeek-V3.2 Accept Length 2.55" |
| S9 | InferenceX | 2.28x per chip | GLM-5/5.1 | H200 FP8 | 2026 undated | https://inferencex.semianalysis.com/compare-spec-decode/glm-5-1-h200-fp8-mtp-vs-none | "MTP is 128% cheaper per token" |
| S10 | InferenceX | ~1.93x (1888.3 vs 977.4 tok/s/chip) [corrected] | DeepSeek R1 FP8 | H200 | undated, values change between runs | https://inferencex.semianalysis.com/compare-spec-decode/deepseek-r1-h200-fp8-mtp-vs-none | original snippet "1832 tok/s/GPU against 947 with MTP off"; the live page shows 1888.3 vs 977.4 tok/s/chip |
| S11 | vLLM | >90% acceptance | GLM-4.5/4.6 | 4-8x H200 | 2025-2026 | https://docs.vllm.ai/projects/recipes/en/latest/GLM/GLM.html | "with 1 speculative token, acceptance rates typically exceed 90%" |
| S12 | EAGLE-3 | 6.5x | LLaMA-3.1-8B etc. | not stated | 2025-03-03 | https://arxiv.org/abs/2503.01840 | "achieves a speedup ratio up to 6.5x" |
| S13 | SGLang + EAGLE-3 | 1.38x @ batch 64 | not named | not stated | 2025-04-23 | same | "1.38x throughput improvement at a batch size of 64" |
| S14 | vLLM v0.22.0 EAGLE 3.1 | 2.03x @ conc 1 | Kimi-K2.6-NVFP4 | GB200 TP4 | 2026-05-26 | https://vllm.ai/blog/2026-05-26-eagle-3-1 | "2.03x" |
| S15 | Medusa-2 | 3.6x (2.3-3.6) | Vicuna/Zephyr 7-33B | A100 | 2024-01-19 | https://arxiv.org/abs/2401.10774 | "further improves the speedup to 2.3-3.6x" |
| S16 | Lookahead decoding | 1.8x | LLaMA-2 | single GPU | 2024-02-03 | https://arxiv.org/abs/2402.02057 | "speed up autoregressive decoding by up to 1.8x on MT-bench" |
| S17 | DFlash | >6x | Qwen3 family | not stated | 2026-02-05 | https://arxiv.org/abs/2602.06036 | "over 6x lossless acceleration across a range of models and tasks" |
| S18 | SGLang Spec V2 + DFlash | 4.3x | Qwen3.5-397B-A17B | 8x B200 | 2026-06-15 | https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/ | ">4.3x the throughput of baseline and 1.5x ... native MTP" |
| S19 | llama.cpp PR #23398 | 1.97x | Gemma4-31B Q8_0 | RTX PRO 6000 | 2026-06-07 | https://github.com/ggml-org/llama.cpp/pull/23398 | "0.5765 ... 83.3 ... 1.97x" |
| S20 | llama.cpp PR #23398 | 0.6034 acceptance (~2.5x wall) | Gemma4-31B Q8_0 | RTX 5090 + RTX 4090 | 2026-06 | same | "Wall 52.52 s → 21.05 s" |
| S21 | llama.cpp draft-mtp vs ngram | 76% (ngram 32%) | Qwen3.6 | HF endpoint | 2026 undated | https://victor-mtp-on-hf-endpoints.static.hf.space/index.html | "Acceptance — 76% 32%" |
| S22 | EcoSpec | 1.62x | DeepSeek-V3.1, Qwen3-235B, GPT-OSS-120B | not stated | 2026-07-14 | https://arxiv.org/abs/2607.12696 | "up to 1.62× speedup" |
| S23 | MoE-Spec | 10-30% over EAGLE-3 | multiple MoE | not stated | 2026-02-17 | https://arxiv.org/abs/2602.16052 | "10--30% higher throughput than state-of-the-art speculative decoding baselines (EAGLE-3)" |

### Kernels (15 kept; 1 dropped upstream)

| # | Engine | Value | Model | Hardware | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| K1 | FlashMLA | 660 TFLOPS | MLA decode BF16 | H800 SXM5 | 2025-04-22 | https://github.com/deepseek-ai/FlashMLA | "up to 660 TFlops on NVIDIA H800 SXM5 GPUs" |
| K2 | FlashMLA | 1024 TFLOPS | sparse MLA decode | B200, CUDA 13.3 | 2026 | same | "It achieves up to 1024 TFlops on B200 with CUDA 13.3." |
| K3 | FlashMLA | 950 TFLOPS | fused sparse MLA decode | B200 | 2026 | same | "up to 1460 TFlops during prefill and 950 TFlops during decoding" |
| K4 | DeepGEMM | 1550 TFLOPS | FP8 GEMM | H800 | 2025-04-18 | https://github.com/deepseek-ai/DeepGEMM | "DeepGEMM now achieves up to 1550 TFLOPS on H800!" |
| K5 | DeepGEMM | 932 TFLOPS | FP8 grouped GEMM masked | H800 SXM5 | 2025 | https://github.com/AlignmentResearch/DeepGEMM | "4 \| 256 \| 4096 \| 7168 \| 932 TFLOPS \| 2064 GB/s \| 1.1x" |
| K6 | DeepGEMM | 2064 GB/s | same | H800 SXM5 | 2025 | same | "4 \| 256 \| 4096 \| 7168 \| 932 TFLOPS \| 2064 GB/s" |
| K7 | DeepGEMM | 2668 GB/s | FP8 GEMM M=64 | H800 SXM5 | 2025 | same | "64 \| 7168 \| 16384 \| 336 TFLOPS \| 2668 GB/s \| 1.4x" |
| K8 | FlashAttention-4 | 1613 TFLOPS | attention fwd BF16 | B200 | 2026-03-05 | https://arxiv.org/abs/2603.05451 | "reaching up to 1613 TFLOPs/s (71% utilization)" |
| K9 | FlashAttention-3 | 740 TFLOPS | attention fwd FP16 | H100 | 2024-07-11 | https://arxiv.org/abs/2407.08608 | "up to 740 TFLOPs/s (75% utilization)" |
| K10 | Marlin | 3.9x | FP16xINT4 GEMM | A10 | 2024-08-21 | https://arxiv.org/abs/2408.11743 | "batchsizes up to 16-32 can be supported with close to maximum" |
| K11 | Hazy megakernel | 78% HBM | Llama-3.2-1B | H100 | 2025-05-27 | https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles | "we use 78% of memory bandwidth and outperform existing systems by over 1.5x" |
| K12 | Hazy megakernel | 680 µs | Llama-3.2-1B | B200 | 2025-05-27 | same | "under 680 microseconds per forward pass" |
| K13 | Cohere megakernel | 62% SOL | North Mini Code 30B-A3.3B MoE | H100 | 2026-09-08 | https://cohere.com/blog/megakernels | "292 tok/s, or 62% of the 470 tok/s speed-of-light" (summary wording) |
| K14 | megakernel worklog | 946 GB/s | bandwidth microbench | RTX 5080 | 2026-07-02 | https://emre570.bearblog.dev/megakernel-decode/ | "946 GB/s of real DRAM bandwidth" |
| K15 | llama.cpp PDL PR #22522 | 1.22x tg | Qwen3.5-MoE 35B-A3B Q4_K_M | RTX PRO 6000 (SM120) | 2026-05-20 | https://github.com/ggml-org/llama.cpp/pull/22522 | "a token generation phase speedup of 10% is not unusual" |

### Arabic (22)

| # | Engine | Value | Model | Corpus | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| A1 | ALLaM tokenizer | 1.24 tok/word | ALLaM-7B | ATB3 | 2026-03-16 | https://arxiv.org/abs/2603.15773 | "ALLAM 1.24 364,189 39.39" |
| A2 | ALLaM tokenizer | 1.23 tok/word | ALLaM-7B | BOLT | 2026-03-16 | same | "BOLT ALLAM 1.23 158,348 57.23" |
| A3 | Fanar tokenizer | 1.91 | Fanar-1-9B | ATB3 | 2026-03-16 | same | "FANAR 1.91 561,373 34.32" |
| A4 | Qwen3 tokenizer | 2.11 | Qwen3-8B | ATB3 | 2026-03-16 | same | "QWEN3 2.11 617,279 36.02" |
| A5 | Qwen3 tokenizer | 1.96 | Qwen3-8B | BOLT | 2026-03-16 | same | "QWEN3 1.96 252,335 39.66" |
| A6 | Llama 3 tokenizer | 2.15 | Llama-3-8B | ATB3 | 2026-03-16 | same | "LLAMA3 2.15 631,730 32.85" |
| A7 | Cohere R7B tokenizer | 1.92 | c4ai-command-r7b | ATB3 | 2026-03-16 | same | "COHERE 1.92 564,098 33.30" |
| A8 | Jais tokenizer | 1.05 | Jais-13B | authors' val set | 2023-08-30 | https://arxiv.org/abs/2308.16149 | "Jais 84,992 1.010 1.050 1.006" |
| A9 | Jais tokenizer | 1.668 | jais-13b | leaderboard corpus | undated (~2024) | https://huggingface.co/spaces/MohamedRashad/arabic-tokenizers-leaderboard/raw/main/arabic_tokenizers_leaderboard.jsonl | "core42/jais-13b", "[nest emoji] Fertility Score":1.668 |
| A10 | Command-R tokenizer | 2.154 | c4ai-command-r-v01 | leaderboard | undated | same | "CohereForAI/c4ai-command-r-v01", "[nest emoji] Fertility Score":2.154 |
| A11 | Gemma v1 tokenizer | 2.199 | gemma-2b | leaderboard | undated | same | "unsloth/gemma-2b-bnb-4bit", "[nest emoji] Fertility Score":2.199 |
| A12 | ALLaM tokenizer | 1,408 / 1k words | ALLaM-7B | UN 2015 | 2026-10-16 | https://github.com/Bayanat-Labs/arabic-token-tax-index | "ALLaM ... 1,408 ... 0.93 (0.92–0.94)" |
| A13 | Qwen3 tokenizer | 2,268 | Qwen3 | UN 2015 | 2026-10-16 | same | "Qwen3 ... 2,268 ... 1.57 (1.56–1.58)" |
| A14 | Qwen3.5/3.6/3.8 tokenizer | 1,813 | Qwen3.5-3.8 | UN 2015 | 2026-10-16 | same | "Qwen3.5 / 3.6 / 3.8 ... 1,813 ... 1.26" |
| A15 | DeepSeek V3/V4 tokenizer | 2,278 | DeepSeek V3/V4 | UN 2015 | 2026-10-16 | same | "DeepSeek V3 / V4 ... 2,278 ... 1.65 (1.64–1.66)" |
| A16 | Gemma 4 / Fanar-2 tokenizer | 2,105 | Gemma 4, Fanar-2-27B | UN 2015 | 2026-10-16 | same | "Gemma 4 / Fanar-2 ... 2,105 ... 1.48 (1.47–1.49)" |
| A17 | DeepSeek-V3.2 tokenizer | 2.39 | DeepSeek-V3.2 | Arabic medical | 2026-02-05 | https://arxiv.org/abs/2602.05374 | "DeepSeek-V3.2 \| 2.39" |
| A18 | Gemma 3 tokenizer | 2.30 | Gemma-3-4B-it | Arabic medical | 2026-02-05 | same | "Gemma-3-4B-it \| 2.30" |
| A19 | Llama 3.3 tokenizer | 2.42 | Llama 3.3 70B | Arabic medical | 2026-02-05 | same | "Llama 3.3 70B \| 2.42" |
| A20 | AraLLaMA | 1.7063 | AraLLaMA-7B | 39M-word test | 2024-12 | https://arxiv.org/abs/2412.12310 | "most optimal fertility (1.7063), approximately 3 times more efficient" |
| A21 | AraLLaMA 7B chat | 20.37 words/s | AraLLaMA-7B-chat | 5 trials | 2024-12 | same | "AraLLaMA generates words 4.5× faster" |
| A22 | AraToken | 1.199 | Qwen3-0.6B + LEP | n/a | 2025-12-20 | https://arxiv.org/abs/2512.18399 | "normalized SentencePiece tokenizer achieves a fertility of 1.199 tokens per word" |

### Harness / autonomous optimization (15)

| # | Engine | Value | Model | Hardware | Date | Source | Quote |
|---|---|---|---|---|---|---|---|
| H1 | AlphaEvolve | 1.23x | Gemini training kernel | Google internal | 2025-05-14 | https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/ | "sped up this vital kernel in Gemini's architecture by 23%" |
| H2 | AlphaEvolve | 1.325x | FlashAttention kernel | GPU (unstated) | 2025-05-14 | same | "up to a 32.5% speedup for the FlashAttention kernel implementation" |
| H3 | AlphaEvolve (Klarna) | 2x | Klarna transformer | not stated | 2026-05-07 | https://deepmind.google/blog/alphaevolve-impact/ | "doubling its training speed" |
| H4 | AlphaEvolve (Schrodinger) | ~4x | MLFF | not stated | 2026-05-07 | same | "a roughly 4x speedup in both Machine Learned Force Fields (MLFF) training" |
| H5 | CUDA-L1 | 3.12x mean | KernelBench 250 | A100 | 2025-11-25 | https://arxiv.org/html/2507.14111v9 | "average speedup of ×3.12 with a median speedup of ×1.42" |
| H6 | CUDA-L1 | 2.51x mean | KernelBench transfer | RTX 3090 | 2025-11-25 | same | "×2.51 (median ×1.18) on RTX 3090" |
| H7 | Kevin-32B | 1.41x best@16 | KernelBench subset | H200 | 2025-05-06 | https://cognition.com/blog/kevin-32b | "Kevin-32B achieves a best@16 speedup of 1.41x, outperforming frontier models" |
| H8 | KernelBench-Verified | 0.88x geomean | KernelBench | H200 | 2026-06-26 | https://www.alphaxiv.org/abs/2607.16241.md | "a 0.88× geometric mean speedup" |
| H9 | EvoEngineer | 2.72x median avg | 91 CUDA kernels | not stated | 2025-10-04 | https://arxiv.org/abs/2510.03760 | "with the highest averaged median speedup of 2.72×" |
| H10 | Meta KernelAgent | 1.56x geomean | KernelBench L1 | H100 | 2026-03-06 | https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/ | "achieves 1.56x vs out-of-the box default torch.compile" |
| H11 | AMD GEAK-OpenEvolve | 3.42x avg | TritonBench-modified | MI300 | 2025-12-23 | https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html | "achieves an average speedup of 3.42x over reference kernels" |
| H12 | OpenEvolve | 1.125x decode | Qwen3-0.6B | Apple M-series | 2025-06-27 | https://huggingface.co/blog/codelion/openevolve-gpu-kernel-discovery | "+12.5% average improvement (σ = 38.3%)" |
| H13 | TritonTune | 2.24x geomean | 19 TritonBench kernels | V100 | 2026 | https://neurips.cc/virtual/2026/poster/156111 | "2.24× per-shape geometric-mean speedup" |
| H14 | KernelBrain | 1.4x over SOTA agent | Triton tasks | not stated | 2026-05-19 | https://arxiv.org/abs/2608.02611 | "up to 1.4x speedup over the state-of-the-art kernel agent" |
| H15 | DeepSeek FlashMLA (human-tuned) | 1.15x | MLA | H800 SXM5 | 2025-04-22 | https://github.com/deepseek-ai/FlashMLA | "delivers 5% ~ 15% performance improvement for compute-bound workloads" |

---

## 10. Technique backlog, ranked by (claimed gain on FAIE's measured bottleneck) / effort

**Measured bottleneck:** ~75% of each decode step is the CPU lane for non-resident experts (VRAM hit rate 55%). Prefill runs token by token at ~170 ms/token. No batching. No MTP.

**Amdahl ceiling (derived, not measured):** removing the CPU lane entirely caps decode at about 4.0x (1 / 0.25). If the CPU-lane time scales with the miss rate, raising the hit rate from 55% to 89% (llama.cpp PR #29887's hit rate) cuts misses from 45% to 11%: step = 0.25 + 0.75 x (11/45) ≈ 0.43, which is about **2.3x decode**. That is consistent with the 2.2x claimed for that technique.

Scoring: effort low = 1, medium = 2, high = 3. "FAIE-relevant gain" is the claimed gain discounted for where it acts in FAIE's step. Score = (gain - 1) / effort, with prefill and TTFT gains capped at 5x for scoring so they do not swamp decode.

| Rank | Technique | Acts on | Claimed gain (source) | FAIE-relevant gain (est.) | Effort | Score | Gate / risk |
|---|---|---|---|---|---|---|---|
| 1 | Batched prefill: large ubatch (4096) + GPU offload-batch threshold | prefill, TTFT | ~5x PP (DSV4-Flash 140 -> 700+ on 5090); multi-x per users ([gist](https://gist.github.com/DocShotgun/a02a4c0c0a57e43ff4f038b46ca66ae0)) | 5x+ (FAIE is at 1 token/step, so the real gain is likely much larger) | low | 4.0 | Exact-chain gate on outputs. The largest cheap win. |
| 2 | GPU LRU expert cache, miss-only PCIe upload (per layer/expert slots on both 5090s) | decode CPU lane | 2.2x, 30.8 -> 67.8 tok/s, 89% hit ([PR #29887](https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026)) | ~2.3x (Amdahl above) | medium | 0.65 | Lossless. Track hit rate per token. |
| 3 | Thread pinning to physical cores + decode/prefill thread auto-tune | decode CPU lane | avoids a 20x collapse (0.5 vs ~10 tok/s) ([emwesoft](https://huggingface.co/emwesoft/GLM-5.3-NVFP4-MTP-GGUF)) | 1.1-1.5x (unknown until swept) | low | 0.1-0.5 | Lossless. Sweep once at startup. |
| 4 | Prefix caching of the MLA latent KV at turn / tool boundaries | TTFT (agent loops) | TTFT shrinks to suffix only ([dsv41 wiki](https://github.com/0xSero/dsv41-flash-offload/wiki)) | up to 5x (capped) on multi-turn | low-medium (1.5) | 2.7 | Lossless when prefixes match exactly. |
| 5 | Pinned + mapped host experts (zero-copy GPU reads) | decode CPU lane | 2.15x, 12.9 -> 27.8 tok/s ([Maya PR #476](https://github.com/mw00/project-maya/pull/476)) | ~1.8-2.2x (overlaps with #2) | medium | 0.5 | Lossless. Works on WDDM. |
| 6 | MTP self-speculation, n=2-3, adaptive + utility-gated (Cascade) + expert-union-aware drafting (EcoSpec) | decode | 1.48x on B200 (Unsloth); 1.22x offload (emwesoft); llama.cpp author saw no MoE speedup | 1.2-1.5x | low (MTP) + medium (union-aware) | 0.2-0.5 | Lossless under strict acceptance. Must pair with #2 or #5, or verification passes pull more cold experts. |
| 7 | Layerwise GPU prefill (stream each MoE layer over PCIe5 x16, double-buffered across the 2 GPUs) | prefill | ~4000 tok/s on 2x 5090 ([KT kt-kernel](https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel)) | 5x (capped); real ceiling hundreds of x | medium-high (2.5) | 1.6 | Lossless. Follows #1. |
| 8 | Frequency-based hot-expert placement from routing stats | decode CPU lane | no single number ([KT](https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel)) | 1.1-1.3x on top of the static split | low-medium (1.5) | 0.13 | Lossless. Cheap first step toward #2. |
| 9 | PDL on every decode kernel | GPU share (~25%) | 1.13-1.22x tg on SM120 ([PR #22522](https://github.com/ggml-org/llama.cpp/pull/22522)) | ~1.04x end-to-end (Amdahl) | low | 0.04 | Lossless. |
| 10 | CPU expert kernel: AVX-512/VNNI repacked Q3_K, fused gate/up, work stealing | decode CPU lane | 3.03x vs 2025 llama.cpp ([KT tutorial](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/DeepseekR1_V3_tutorial.md)) | 1.3-2x on the CPU lane | medium | 0.3 | Lossless if the arithmetic order matches, otherwise re-gate the chain. |
| 11 | Expert deferral (overlap CPU experts with the next layer's GPU MLA) | decode CPU lane | up to 1.45x, <0.5% accuracy change ([lmsys KT](https://www.lmsys.org/blog/2025-10-22-KTransformers)) | ~1.3x | medium | 0.15 | **Lossy**: changes token chains. Opt-in only. |
| 12 | Bandwidth-adaptive miss split (PCIe fill vs CPU execute, q* ≈ m·B_P/B_H) | decode CPU lane | 1.5-2.3x ([FreeToken](https://arxiv.org/html/2608.16157)) | ~1.5x on top of #2 | high | 0.17 | Lossless (exact merge). |
| 13 | Continuous batching + chunked prefill + shared MLA KV pool | aggregate throughput | 17 -> 40 tok/s aggregate ([balance_serve](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/balance-serve.md)) | 2-4x aggregate; per-lane unchanged | medium | 0.5-1.5 (aggregate) | Lossless per lane. Needed for multi-user. |
| 14 | Predictive prefetch + probabilistic Belady eviction, CUDA-graph safe | decode CPU lane | 96.97% hit at 45% residency ([SeqMoE](https://arxiv.org/abs/2609.12978)) | ~2.5x (pushes hit rate past #2) | high | 0.5 | Lossless. Do it after #2. |
| 15 | Low-precision shadow expert on miss (HOBBIT) / hot-cold precision tiers (DynaExq) | decode CPU lane | up to 9.93x ([HOBBIT](https://arxiv.org/abs/2411.01433)) | up to ~4x (Amdahl cap) | medium / medium-high | 1.5 | **Lossy**: breaks the exact-chain gate. Research mode only, with a KLD + top-1 gate. |
| 16 | Masked grouped GEMM + full-step CUDA graph capture | GPU share | 932 TFLOPS on H800 ([DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)) | ~1.05-1.1x end-to-end | high | 0.03 | SM120 port needed. |
| 17 | AlphaEvolve-style evolve loop over FAIE hot kernels, with exact-chain + Pareto gating | all kernels | 1.23-1.325x (DeepMind); 0.88x under verified evaluation | unknown; must be measured | medium | n/a | Apply the KernelBench-Verified lesson: the gate is the product. |
| 18 | Arabic vocab extension (donor projection or progressive expansion) | Arabic words/s | 4.5x words/s (AraLLaMA, 7B) | unknown for GLM; first measure GLM fertility | high | n/a | Changes the model. The Arabic chain must be re-gated. |

**Order to execute:** #1 (prefill batching) -> #2 (expert cache) -> #3 (thread sweep) -> #4 (prefix cache) -> #6 (MTP, gated) -> #5 / #7 -> the rest. Re-measure after each step and update the "FAIE measured now" column and every gap.

---

## 11. Not found / unverified

1. **Decode on FAIE's exact rig:** no published GLM-5.3-Flash number on exactly 2x RTX 5090 + 128 GB with no third GPU. The closest (Maya, 148.6 tok/s) adds a 4090 48GB and uses speculative drafting.
2. **Maya rows** are all user-reported README entries and have not been independently reproduced.
3. **FreeToken** (arXiv 2608.16157) has not been independently replicated. Its agentic-reuse TTFT gains appear only in paper figures, with no extracted numbers.
4. **KTransformers on GLM-5.x:** no number found. The FreeToken paper says KTransformers had no servable path for GLM-5.2.
5. **End-to-end served tok/s** (FAIE 7.13): no competitor publishes a comparable served e2e figure.
6. **TTFT at short prompts (~28 tokens):** no competitor figure. FAIE's own 27.9 s upper bound is unexplained by its prefill rate.
7. **Batching:** no published llama.cpp `--parallel 16` MoE sweep on CUDA, and no N>1 figure for any GLM-5.3-Flash offload engine. FAIE has no N>1 measurement.
8. **Quant:** Unsloth publishes no Q3_K_M row for GLM-5.3-Flash. FAIE's own Q3_K_M file size, mean KLD and top-1 vs BF16 are not measured. The model-size inconsistency (321B vs "~745B-class" in the technique notes) is unresolved, so check on disk.
9. **Spec decoding:** no MTP number for GLM-5.3-**Flash** on a consumer offload rig. The emwesoft card is GLM-5.3 with Flash status unstated, and the speedup ratio is derived. The InferenceX pages are undated and their values change between runs.
10. **Kernels:** no published RTX 5090 (SM120) GEMV bandwidth-utilization figure and no SM120 FlashMLA or DeepGEMM numbers. FAIE has no ncu profile. One kernel row was dropped upstream as unverifiable.
11. **Arabic:** no published Arabic fertility for the GLM-5.x tokenizer. That DeepSeek-V4.1 shares the V4 tokenizer is assumed, not confirmed. The Jais 1.05 figure uses the authors' own validation set and is not comparable.
12. **Harness:** the input data has no verified source for systems named "Google Harness 2" or "DeepSeek Harness". The closest verified systems are AlphaEvolve (Google DeepMind) and DeepSeek's human-tuned FlashMLA/DeepGEMM. No AlphaEvolve successor system was found. Most harness speedups are vendor-reported, and KernelBench-Verified shows such gains often vanish under strict evaluation.
13. **Undated sources:** Strata README, the emwesoft card, the TRT-LLM best-practice blog, the KTransformers README benchmark, the Arabic leaderboard JSONL and the InferenceX compare pages. Their bars hold until a dated source replaces them.
