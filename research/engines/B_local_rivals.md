# B. Consumer and local engines, including the main rivals (research 2026-11-04)

Scope: consumer and local engines, with RTX 5090 focus for GLM 5.3 Flash, DeepSeek V4 / V4.1 Flash, Qwen3.8 Flash-Next and Qwen3.8-27B. All speed numbers are self-reported unless marked otherwise. Nothing was installed, run, posted or published. Starting point was TOP_INFERENCE_ENGINES_2026-11-04.md (Table 1.4a), which was re-checked against the primary pages and improved where the primary page allowed.

Caveat on dates: the GitHub issue lists for Project Maya and Strata show issues dated 4 to 5 November 2026. Today is 4 November 2026, so the 5 November dates are unverified and are not used.

## Part 1. Master table

| Engine | Kind (engine/orchestrator/kernels/method/hardware/hosted) | Owner | Licence | Source public? | Windows native? (yes/no/WSL only/not found) | Hardware | Core language | Latest version and date | Model coverage | Max concurrency shown | Best published speed (value, model, quant, hardware, concurrency) | Evidence (independent/vendor/community/none) | Cheat code in 12 words or fewer | Biggest weakness | Source URL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MegaCapybara | engine | perkel666 (user account; copyright "Perkel's Software Corner") | MIT for the LICENSE file; weights and bundled libraries keep their own licences | No. README says source "will be published later" | yes (Windows 11 x64; Linux glibc 2.38+ and WSL2 listed) | NVIDIA RTX 5090 only (driver R580+); 32 GB RAM, 64 GB for Flash-Next | not found | Versions 1.35 and 1.36 cited; release date not found | Qwen3.8-27B (Tiny to XXL), Qwen3.8 Flash-Next | 12 agents (Table 2) | 540 tok/s decode, 1 agent, Qwen3.8-27B Tiny, MXFP4/MXFP6 weights with FP8 activations, RTX 5090 with memory overclocked 20%, coding, DFlash2 on; publisher self-reported. Aggregate 2,782 tok/s at 12 agents (Table 2, Tiny) | vendor (self-reported; no independent test) | MXFP weights, DFlash2 drafter, 512-token paged KV, 12-agent batching | Closed source, RTX 5090 only, no multi-GPU, README numbers conflict (500 vs 540 tok/s; 2,000 vs 2,782) | https://github.com/perkel666/MegaCapybara |
| Strata (Niko1221) | engine | Niko1221 (user account) | MIT (fetched) | Repo public; engine source not audited. Issue threads cite commits | yes (Windows installers; Linux and macOS too) | RTX 20/30/40/50; AMD RX 7700 to 9070 and AI PRO R9700; Intel Arc (Linux); Apple M1+; Strix Halo; DGX Spark | not found | v0.2.9 per installer names (page); v0.2.10 referenced in issues dated 4 Nov 2026; release dates not found | DeepSeekV4.1-Flash-1017 (2.00 bpw, page); Qwen3.8-Flash-Next (issues and secondary) | not stated | 30.2 to 30.9 tok/s decode, Qwen3.8-Flash-Next Coder IQ1_M, RTX 3060 12 GB, one request (-np 1), drafting on, 4K to 32K prompts, prefill 933 to 1,094 tok/s (third-party measured, see Part 2); page only: 9 to 11 tok/s decode on DeepSeekV4.1-Flash 2.00 bpw, RTX 3060 12 GB, 46 GB RAM | community (independent third-party write-up, insiderllm, 5 Oct 2026) plus vendor page | 8K-token prefill chunks, streamed experts, drafter-driven decode | Undisclosed concurrency, many open issues (719), tool-call corruption reports on 0.2.10 | https://github.com/Niko1221/Strata |
| PolyStrata | engine (fork of Strata, per page) | simplexai-labs org; created by VecSzn; built on Strata by Niko1221 (per page) | MIT for PolyStrata; model files carry own licences (docs/HOW_IT_WORKS.md) | Repo public; not audited | yes (Windows or Linux per page) | NVIDIA RTX 20+ (8 GB+ for most models); RX cards in beta; 32 GB RAM min; not Intel Arc, Strix Halo, no-AVX2 CPUs | not found | Release tag not found (Releases empty); 0.1.45-poly.7 and Strata v0.1.10 named, undated | GLM 5.3 Flash, DeepSeek V4 Flash, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Gemma 4 26B-A4B, LFM2.5-24B-A2B, Flint 40B-A2.5B and others (12 models) | not stated | GLM 5.3 Flash 59 to 66 tok/s decode, 820 tok/s prefill, RTX 5090, quant and concurrency not stated; DeepSeek V4 Flash 56 tok/s decode, 1,040 prefill, RTX 5090 | vendor (page) | Strata fork: expert tiers across VRAM, RAM and SSD | Page says 11 of 12 models are experimental and tested on few PCs; first load can freeze PC 1 to 3 min | https://github.com/VecSzn/PolyStrata |
| Project Maya | engine | mw00 (Peasant Smith); co-maintained by needmorevram (per page) | MIT for Maya; model licences vary (MiniMax Community; MIT for DeepSeek and GLM; DFlash2 drafter CC BY-NC-ND 4.0, non-commercial) | Repo public with issue tracker; source tree not audited | yes (Windows 10/11; WSL2 not supported) | NVIDIA CC 7.0+ (V100, RTX 20 and newer), 1 to 16 GPUs; AMD RX 7900 / R9700 / Strix Halo (ROCm 7); Apple Metal experimental; 32 GB RAM min; NVMe 75 to 470 GB | not found | Release not found (Releases empty); benchmark rows cite up to v1.1.51; issues reference v1.1.52 and v1.1.53 (dates unverified) | GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, plus DSpark and EXL3 quants (per page) | 8 concurrent requests on the three models (page); --parallel 4 on the 8x RTX 5090 DeepSeek row | DeepSeek-V4.1-Flash Maya-S, 8x RTX 5090, 512K context, --parallel 4: 184.2 tok/s decode, 2,510 prefill (page); single RTX 5090 Maya-S GLM 5.3 Flash 128K: 23.0 tok/s decode, 2,173 prefill (user report, issue #139) | vendor (benchmark table) plus community (user reports in issues) | Per-model engine: VRAM, RAM and NVMe expert tiers, auto-tuned | Pins all but about 6 GB of RAM; Windows and Linux only; DFlash2 drafter non-commercial | https://github.com/mw00/project-maya |
| FreeToken | engine | FlashML-org (GitHub organisation) | Apache 2.0 (fetched) | Repo public; not audited | yes (Windows or Linux desktop app) | NVIDIA RTX 30, 40, 50 (native); AMD, Apple, CPU-only not found | not found | Release not found (Releases empty; 208 commits) | DeepSeek-V4-Flash, Qwen3.6-35B-A3B, GLM-5.2 (examples on page); MXFP4, NVFP4, FP8, BF16 | not stated | none published on the page. Secondary review only: 225.3 tok/s vs Ollama 239.6 tok/s; model and quant not confirmed | none on page; secondary review (betterstack) only | Global LRU expert cache with runtime VRAM re-allocation to KV | No published numbers; 279 open issues and 187 open PRs; MoE cache still WIP (issue #671) | https://github.com/FlashML-org/FreeToken |
| KTransformers | engine (plus kernels) | kvcache-ai | Apache-2.0 (fetched) | Yes, repo public (per GitHub page; not audited) | yes (Windows native support, per Aug 2024 update) | CPU AMX / AVX512 / AVX2 kernels; CUDA GPUs; ROCm; Intel Arc; Ascend NPU | not found | v0.7.0 release notes dated 17 Aug 2026 (not labelled latest on page); release page empty | DeepSeek-R1-0528 FP8, DeepSeek-V3/V4-Flash (Ascend), GLM-5.3-flash claim, Qwen3-30B-A3B (SFT) | 8-way (README performance table) | 87.58 tok/s output, DeepSeek-R1-0528 FP8, 8x L20 GPUs + Xeon Gold 6454S, 8-way concurrency; total 227.85 tok/s (README; context not found) | vendor (README) | Hot experts on GPU, cold experts on CPU, NUMA-aware | Server-class benchmarks only; no RTX 5090 number; context length missing | https://github.com/kvcache-ai/ktransformers |
| llama.cpp | engine | ggml-org community | MIT (per prior report; repo not re-checked this pass) | Yes (per repo; not audited) | yes (per prior report; not re-checked this pass) | CPU, CUDA, Metal, Vulkan, ROCm, SYCL; benchmark thread shows RTX 5090, 4090, 3090, H100, GTX 1060 | C/C++ (not checked this pass) | v0.9.0 labelled Latest, 04 Nov (per prior report); builds b12119 on 04 Nov (per prior report). Not re-checked this pass | Any GGUF; benchmark thread uses Llama 2 7B Q4_0 | not stated in scoreboard; test run used -np 1 | tg128 290.02 tok/s, Llama 2 7B Q4_0, RTX 5090, no flash attention, llama-bench (community thread; not a target model) | community (llama-bench thread #15013) | GGUF everywhere; tune -b and -ub for offloaded MoE | No official throughput table; decode trails specialised MoE engines on offloaded models (community tests) | https://github.com/ggml-org/llama.cpp/discussions/15013 |
| ExLlamaV3 | engine (kernels and library) | turboderp-org | MIT (per page) | Yes (repo public; not audited) | partial (Windows needs triton-windows; no formal list) | NVIDIA consumer GPUs; CUDA 12.4+ and torch 2.6+ required | not found | Release not found; v0.0.6 wheel on page; prior report listing said v1.6.1 (conflict, unresolved) | EXL3 (QTIP-based) quants; attention, cache and recurrent layers; Linear attention prefill | not stated | none on the page (chart of quant quality only) | none (no throughput numbers on page) | EXL3 QTIP quantisation with fused Viterbi kernel | No throughput numbers; Maya issues show EXL3 MoE split bugs (#857, #833) | https://github.com/turboderp-org/exllamav3 |
| Ollama | orchestrator (wraps llama.cpp; MLX preview) | Ollama Inc. | MIT (per page) | Yes (repo public) | yes (install.ps1 and OllamaSetup.exe) | macOS, Linux, Windows; Docker image | not found (page lists Go) | Latest release not confirmed on fetched page; prior report: v0.40.14 (3 Nov) | Model catalogue (llama.cpp backend) | not found | none on page | none | One-line install and model catalogue over llama.cpp | No benchmark; throughput behind raw engines (prior report, secondary) | https://github.com/ollama/ollama |
| LM Studio | orchestrator (desktop app and llmster daemon) | LM Studio (closed-source app; licence for app not stated on docs) | Free use; app licence not stated on docs | No (SDKs are open on GitHub; app not) | yes (Windows installer and install script) | macOS (MLX and llama.cpp), Windows, Linux | not found | Version not found on docs page; prior report: 0.4.20 (secondary) | GGUF (llama.cpp); MLX models on macOS (per prior report) | not mentioned | none on docs; community only: Gemma 3 1B 237 vs 149 tok/s (M3 Ultra, method not stated) | community (secondary blog) | GUI plus headless llmster daemon with three APIs | Closed app; docs say nothing on parallel requests | https://lmstudio.ai/docs/app/api |
| MLX / mlx-lm | engine (Apple) | Apple (MLX project) | MIT (per repo; not re-checked) | Yes (repo public) | no (Apple silicon only) | Apple silicon only; macOS 15+ for large-memory wiring | Python (not checked) | Release not found | Models in MLX format | batch generation supported; no number | none on repo; academic 2025 paper ranks MLX highest on tested Apple silicon (secondary summary) | academic (secondary summary of 2025 paper) | Apple-native MLX arrays on unified memory | Apple only; no published numbers on repo | https://github.com/ml-explore/mlx-lm |
| vllm-mlx | engine (MLX serving) | Wayner Barrios (author of arXiv preprint) | not found (repo URL returned 404 at the address tried) | not found | no (Apple silicon) | Apple M4 Max (per paper) | not found | arXiv 2601.19139, submitted 27 Jan 2026, revised 29 Jan 2026 | Text and multimodal LLMs (paper); Qwen3-0.6B to Nemotron-30B | 16 concurrent (4.3x aggregate) | peak 525 tok/s on text models, model and quant not named; 21% to 87% above llama.cpp across Qwen3-0.6B to Nemotron-30B (paper, M4 Max) | academic preprint (author-reported) | Continuous batching on MLX: 4.3x at 16 requests | Author preprint; model and quant for headline numbers not named; repo not located | https://arxiv.org/abs/2601.19139 |
| KoboldCpp | engine (llama.cpp fork) | LostRuins | AGPL-3.0 (fetched) | Yes (repo public; not audited) | yes (ready-to-run Windows download) | CPU; CUDA (--usecuda); Vulkan (--usevulkan); ROCm and Metal by source build | not found | Release not found on fetched page | GGUF (llama.cpp) | not found | none on page | none | Single-file llama.cpp fork with story and roleplay UI | Copyleft AGPL; no concurrency or multi-GPU shown | https://github.com/LostRuins/koboldcpp |
| Jan | orchestrator (desktop app) | Jan (menlo.ai) | Apache 2.0 (fetched) | Yes (repo public; not audited) | yes (Windows 10+) | NVIDIA, AMD, Intel Arc GPU support; macOS 13.6+; Linux x86-64 | not found | Release not found on fetched page | Models via local server (engine list not confirmed by fetch) | not found | none | none | Desktop app with local server on localhost:1337 | Engine list and benchmarks not confirmed by fetch | https://github.com/janhq/jan |
| LocalAI | orchestrator (multi-backend server) | Ettore Di Giacinto (author; MIT) | MIT (fetched) | Yes (repo public; not audited) | not found (Docker and macOS DMG shown; native Windows not found) | NVIDIA CUDA 12/13, AMD ROCm, Intel oneAPI, Apple Metal, Vulkan, Jetson, CPU | not found | v4.11.0, Oct 2026 (day not shown) | 60+ backends: llama.cpp, vLLM, SGLang, transformers, whisper.cpp, diffusers, MLX, MLX-VLM | not found | none; page has a benchmark command but no results | none | One OpenAI, Anthropic and ElevenLabs compatible server over 60+ backends | No published numbers; native Windows install not confirmed | https://github.com/mudler/LocalAI |
| GPT4All | orchestrator (desktop app over llama.cpp) | Nomic AI | MIT (fetched) | Yes (repo public; not audited) | yes (Windows x64 and ARM installers) | macOS 12.6+, Linux x86-64, Windows | not found | Last dated release V3.0.0, 2 July 2024; current maintenance not confirmed | GGUF models (llama.cpp implementations per page) | not found | none | none | Desktop llama.cpp app with local API server | No recent release date seen; no published numbers | https://github.com/nomic-ai/gpt4all |
| text-generation-webui | orchestrator (multi-backend UI) | oobabooga | AGPL-3.0 (fetched) | Yes (repo public; not audited) | yes (portable builds for Windows) | CUDA, Vulkan, ROCm, CPU (portable builds) | not found | Release not found on fetched page | llama.cpp, ik_llama.cpp, Transformers, ExLlamaV3, TensorRT-LLM backends | not found | none | none | One UI that swaps llama.cpp, ExLlamaV3 and TensorRT-LLM backends | AGPL copyleft; no published numbers | https://github.com/oobabooga/text-generation-webui |
| Lemonade | orchestrator (local server over llama.cpp, NPU, ONNX) | Lemonade SDK (AMD-sponsored community project) | Apache-2.0 (fetched) | Yes (repo public; not audited) | yes (Windows and Linux backends; macOS Metal listed) | AMD Ryzen AI NPU, Radeon via ROCm and Vulkan, Strix Halo, Apple GPU via Metal | not found | Release not found on fetched page; prior report: 11.9 (Phoronix) | llama.cpp models (cuda, metal, vulkan, rocm, cpu); FLM on XDNA2 NPU; ryzenai-llm NPU | not found | none on fetched page | review (Phoronix, prior report): Vulkan still faster than ROCm on tested llama.cpp setup; numbers not re-fetched | OpenAI, Anthropic and Ollama compatible server on AMD hardware | No numbers on repo; ROCm path slower than Vulkan in tested review | https://github.com/lemonade-sdk/lemonade |
| Exo | engine (distributed MLX) | exo-explore | Apache-2.0 (fetched) | Yes (repo public; not audited) | no (macOS app; Linux CPU only; Windows not listed) | Apple silicon Macs; Thunderbolt 5 RDMA (M4 Pro Mini, M4 Max Studio/MacBook, M3 Ultra Studio) | not found | App 1.0.71 and source 0.3.70 (page; no dates) | Qwen3-235B 8-bit, DeepSeek v3.1 671B 8-bit, Kimi K2 Thinking 4-bit (charts) | not stated | none in text (charts only). Tensor parallel 1.8x on 2 devices, 3.2x on 4 devices (setup not stated) | vendor (page) plus blog (Jeff Geerling, charts) | Topology-aware auto parallel across Macs over RDMA | Apple only; no published numbers in text; GPU Linux still in development | https://github.com/exo-explore/exo |
| GenieX (Qualcomm GENIE community version) | engine (runtime SDK) | Qualcomm (licence terms also apply) | BSD-3-Clause (page); Qualcomm Terms of Use also apply | Yes (repo public; not audited) | not found (Windows ARM64 only, per page) | Snapdragon only: Windows ARM64, Android, Linux ARM64 (QCS9075) | not found | 0.10.0 (dependency example only; no release shown) | GGUF via llama.cpp (NPU, GPU, CPU); QAIRT pre-compiled Qualcomm AI Hub bundles (NPU only) | not found | none on page | none | OpenAI-compatible server on 127.0.0.1:18181 over llama.cpp or QAIRT | Snapdragon only; no published numbers. Found at the Nexa SDK URL; Nexa's own engine not verified | https://github.com/NexaAI/nexa-sdk (URL returned GenieX content) |
| DFlash (method) | method (block-diffusion drafter for speculative decoding) | z-lab (repo); paper by Jian Chen, Yesheng Liang, Zhijian Liu | MIT (z-lab repo); paper CC BY 4.0 | Yes (repo and paper) | not found (Linux Transformers and MLX backends listed) | Any GPU stack with draft-model support | Python (not checked) | DFlash 2 cited August 2026; ICML 2026 (PMLR v306); arXiv 2602.06036 | Qwen3.6, Qwen3.5, Qwen3, Gemma 4, MiniMax M2.5/M2.7, Kimi K2.5/K2.6/K2.7-Code, GPT-OSS, Llama-3.1-8B, GLM 5.1; DFlash 2: Muse-Glimmer-30B, Qwen3.8-27B | not stated | none on repo page; paper claim: over 6x lossless on Qwen3-8B, up to 2.5x over EAGLE-3 (authors' claim) | vendor (authors' claim) | Block-diffusion drafter plus target-conditioned features | Method, not an engine; repo shows no speedup numbers | https://github.com/z-lab/dflash |
| Helix (ASPLOS 2025, Thesys-lab) | engine (research system) | Thesys-lab (academic) | Apache-2.0 (fetched) | Yes (repo with simulator and prototype) | not found (Ubuntu 24.04 prototype) | Heterogeneous GPU clusters; simulated 24-machine cluster | Python and C++ (per Zenodo summary) | No release listed; paper arXiv 2406.01566 (2024) | LLaMA-2 70B (simulated) | 61 active queries (one snapshot) | simulated only: max flow 1,289.6 tok/s; average decode 248.3 tok/s; LLaMA-2 70B, 24 machines (not measured on hardware) | academic simulation | MaxFlow scheduler on MILP-placed layers across mixed GPUs | Simulation, not hardware; prototype uses vLLM as execution engine | https://github.com/Thesys-lab/Helix-ASPLOS25 |
| mStrata | not found | not found | not found | not found | not found | not found | not found | not found | not found | not found | not found | none | No inference engine of this name found. Not guessed. Closest name: Strata (Niko1221), listed above | not found | Searched by public name twice (prior report and this pass) | not found |
| Felix | not found | not found | not found | not found | not found | not found | not found | not found | not found | not found | not found | none | No inference engine of this name found. Search results gave PowerInfer, ExLlamaV2, llama.cpp, ipex-llm, none named Felix | not found | Searched by public name; no match | not found |
| DS Flash | not found (ambiguous name) | not found | not found | not found | not found | not found | not found | not found | not found | not found | not found | none | Name resolves to DFlash (row above, the only engine-like match). DeepSeek V4 Flash is a model, not an engine; its results are in Part 3 | not found | Ambiguous; two readings checked; DFlash is the only engine match | not found |

## Part 2. How each engine works

Priority 1 sections are up to 300 words. Others are up to 200 words. A section marked "shallow source" means the page was read but the engine source was not.

### MegaCapybara (priority 1)

Request path: an OpenAI-compatible endpoint (http://127.0.0.1:8080/v1) and an Anthropic-compatible endpoint on the same port, serving tool calls, thinking and images. A GUI launcher starts the server and downloads models from Hugging Face.

Scheduler: continuous batching of up to 12 writing agents per step. New requests join at the next step; their prompts are read in pieces between steps. First-come-first-served queue. Preemption by swapping: when memory is short, the youngest writing agent moves to RAM whole and resumes later.

Memory and KV: paged KV in 512-token pages, allocated as conversations grow and freed when they finish. One shared pool for all agents (fixed per-agent slots are an option). Prefix reuse for returning agents. Three tiers: VRAM, then RAM (about 3 ms to resume), then disk (seconds). Queue-aware eviction inspired by Belady's optimal policy; the page reports 20% more prompt tokens served than plain LRU in its own multi-agent test. A 4-bit KV option is mentioned.

Kernels: MXFP4 and MXFP6 weights, which the RTX 5090 tensor cores run natively; FP8 activations.

Speculative decoding: DFlash2 drafter; batched speculative decoding (each conversation drafts its own tokens, one pass verifies all); confidence scheduling taken from DSpark caps draft length per round.

Multi-GPU: not supported.

Pros: a single-card, many-agent design with a clear scheduler; Claude-compatible endpoint. Cons: source not public; RTX 5090 only; no drafter-off numbers; context length not stated for the speed tables; the page contradicts itself. Ports: MIT is claimed but no source is available, so nothing can be ported in code. The ideas (queue-aware eviction, swap-to-RAM preemption, shared paged pool) can be re-implemented from the README description only.

### Strata (Niko1221) (priority 1)

Shallow source: the README and links only; the repo was read, the engine code was not audited.

Request path: a local OpenAI- and Anthropic-compatible API plus a chat app; one-click installer. The page says what does not fit in memory is read from SSD.

Flags seen in a third-party run (insiderllm, 5 Oct 2026, RTX 3060 12 GB): --expert-cache auto, --prefill auto, --resident-experts, --kv int8, --spec 4 with --spec-min-p 0.5, --mtp (drafting), --max-context.

Prefill: reads the prompt in 8,192-token chunks and streams the missing experts through a ring so transfers overlap compute (per the same author's analysis). Measured prefill 933 to 1,094 tok/s against 158 to 160 tok/s for stock llama.cpp at 4K to 32K prompts (one request).

Decode: drafting accounts for much of the decode gain. The shipped 30 tok/s falls to 19.7 to 21.1 tok/s with drafts disabled; llama.cpp with no drafter gave 7.9 to 9.1 tok/s.

Multi-GPU and parallel requests: a secondary source says v0.1.39 added opt-in multi-GPU offload and parallel requests. Not verified on the current version.

Pros: MIT; measured prefill lead by a third party; Windows installers. Cons: concurrency not stated; no limitations section; 719 open issues; issues #5225 and #5226 report corrupted tool-call arguments on the current build; #5251 reports Qwen3.8-Flash-Next load failures. Ports: MIT. Expert ring streaming and chunked prefill are candidates at idea level only, pending a code audit.

### PolyStrata (priority 1)

Shallow source: the README and HOW_IT_WORKS link; no code read.

A fork of Strata (per the page), adding large MoE models and a Qwen3.8-Flash-Next path. It tiers experts across VRAM, RAM and SSD, and the page says it keeps the hot experts on the GPU. Localhost OpenAI- and Anthropic-compatible API; one-click install.

Maturity: the page calls 11 of 12 models experimental, tested on few PCs. Issue #120 asks for KV streaming (--kv-resident) to free VRAM for experts on 16 GB cards. Issue #88 asks for a Volta kernel path. Issue #82 reports an illegal memory access on an RX 6700 XT.

Published RTX 5090 numbers (no concurrency, no quant stated): GLM 5.3 Flash 59 to 66 tok/s decode, 820 prefill; DeepSeek V4 Flash 56 decode, 1,040 prefill; several other models in Part 3 notes.

Pros: wide model list; MIT; localhost APIs. Cons: no releases page; version and date unclear; first model load can freeze the PC for 1 to 3 minutes. Ports: MIT engine code, model licences vary per model. Nothing beyond the Strata family ideas has been verified.

### Project Maya (priority 1)

Each model gets its own engine. Calibration with ./maya.sh --calibrate (10 to 15 minutes) measures GPUs, CPU, RAM and SSD. The page says the engine pins all but about 6 GB of RAM for its expert tier.

Expert tiering: the most-used experts for a conversation stay on GPU, the next in RAM, the rest on NVMe, moved as the chat goes. Threaded expert-cache swaps and CPU expert kernels; expert profile.

Kernels: quant formats, CPU dot products and MMQ prompt kernels come from ggml and llama.cpp. The EXL3 path follows exllamav3's format and tensor-core tile decoding.

Request path: /v1 (OpenAI), /v1/messages (Anthropic), /v1/responses (Responses API with background tasks, cancel and replay), and Ollama-style /api routes. A request for an unloaded model triggers a swap. Up to 8 requests answered together on the three models; --parallel on GLM.

Drafter: DFlash2 (optional, downloaded on choice). Its forward pass follows beellama.cpp's. DSpark is a drafting option in some rows.

Multi-GPU: up to 16 GPUs; tensor parallel over 4 or 8 GPUs; layer-split search; some rows use TP 2 or --tp 4.

Pros: the widest large-MoE coverage on consumer hardware in the sources read; many user reports in the issue tracker; Windows native. Cons: RAM pinning starves other programs; NVMe needed; Mac experimental; WSL2 unsupported; the DFlash2 drafter is non-commercial. Ports: MIT engine code can be read and reused; model licences and the drafter licence must be respected. The "fork of Strata, fork of llama.cpp" claim is unverified.

### FreeToken (priority 1)

Shallow source: the README only.

Request path: Anthropic- and OpenAI-compatible APIs in a desktop app and CLI. FTW fast weight format; graph-compatible execution.

Named mechanisms (from the page): q* bandwidth-adaptive CPU-GPU co-execution policy; full-layer double-buffered prefill streaming; global LRU expert caching; dynamic runtime VRAM re-allocation between the expert cache and KV memory without restart or weight reload; semantic anchor checkpoints for recurrent state and KV cache so agentic context edits (tool calls, thinking blocks) avoid recompute.

Scheduler, kernels and multi-GPU: not described on the page. The arXiv paper 2608.16157 is named, not read.

Pros: Apache 2.0; RTX 30, 40 and 50 native; the VRAM re-allocation and semantic checkpoints are distinctive. Cons: no numbers on the page; the only figure (225.3 vs 239.6 tok/s against Ollama) is a secondary review with unconfirmed model and quant. Ports: Apache 2.0 makes it the most permissive of the MoE group. Code audit needed first.

### KTransformers (priority 1)

Owner kvcache-ai; Apache-2.0. Architecture (README): CPU kernels for CPU-GPU heterogeneous inference; INT4 and INT8 CPU weights with AMX, AVX512 and AVX2 kernels; GPU-side GPTQ; NUMA-aware memory; hot experts on GPU and cold on CPU; multi-concurrency through balance-serve (April 2025); a 3-layer GPU-CPU-disk prefix cache (June 2025); multi-GPU (August 2024); SGLang integration.

Benchmark (README): DeepSeek-R1-0528 FP8 on 8x L20 plus Xeon Gold 6454S; 87.58 tok/s output at 8-way concurrency; 227.85 tok/s total. Context length not found.

SFT: hybrid CPU-GPU fine-tuning, LlamaFactory integration; 3.7 it/s on 4x RTX 4090 for DeepSeek-V3 and R1; 8+ it/s for Qwen3-30B-A3B on one RTX 4090 (training speed only, settings not stated).

Pros: broad hardware (CUDA, ROCm, Intel Arc, Ascend, Windows); designed for very large MoE. Cons: all benchmarks are server-class or undated; no release page; RTX 5090 consumer numbers absent. Ports: Apache 2.0; NUMA expert placement and the prefix cache tiering are candidates. Shallow source.

### llama.cpp (priority 1)

Shallow source: the CUDA benchmark thread (#15013) and secondary test write-ups; repo not audited this pass.

Request path and slots: OpenAI-compatible server with -np parallel slots; -fa flash attention; -ngl GPU layers; -ncmoe (MoE expert layers kept on CPU); -b and -ub batch and micro-batch sizes; --lazy-mode (seen in a 2026 run).

Mechanism that matters for offloaded MoE: with a 512-token micro-batch, offloaded experts cross PCIe once per slice; a 32K prompt is 64 trips. Raising -b and -ub to 4,096 cut that to 8 (insiderllm test, RTX 3060). Stock llama.cpp then gave 158 tok/s prefill and 9.1 tok/s decode at 4K on that setup, versus 399 tok/s tuned prefill.

Quants: GGUF (K-quants and others). Multi-GPU: layer and tensor splits (benchmark thread comment, Sep 2026).

Benchmark (community): tg128 290.02 tok/s on Llama 2 7B Q4_0 with RTX 5090 (not a target model). No official generation table exists.

Pros: widest hardware and format reach; the default for local models; the tuning flags are documented in the benchmark thread. Cons: no official benchmark; decode on offloaded MoE trails specialised engines (community tests); scoreboard hides concurrency. Ports: MIT; the core is the thing others fork (Maya, KoboldCpp, text-generation-webui, Lemonade and GPT4All all build on it).

### ExLlamaV3 (priority 1)

Shallow source: the README only.

Quantisation: EXL3, based on QTIP; fused Viterbi kernel; Hessians computed on the fly; 2 to 8-bit cache quantisation.

Kernels: attention, cache and recurrent kernels in Triton; linear-attention prefill kernels vendored from Flash Linear Attention.

Parallelism and offload: flexible tensor-parallel and expert-parallel inference for consumer hardware; CPU offload for large MoE with AVX2 and AVX512; continuous dynamic batching and speculative decoding listed (no internals described).

Requirements: CUDA 12.4+, torch 2.6+; Windows needs triton-windows.

Pros: quantisation quality per bit (the chart); used as the EXL3 path inside Maya. Cons: no throughput numbers on the page; no release date; Windows needs an extra package. Ports: MIT. The EXL3 format and Viterbi quantiser are the candidates.

### Ollama (orchestrator)

Shallow source: repo page only.

Wraps llama.cpp (the page names it as the backend). Go server (go.mod and main.go present); an MLX directory is in the file tree but its role is not described. Concurrency settings are not documented on the page.

Pros: one-line install on macOS, Linux, Windows (install.ps1), Docker image; large model catalogue. Cons: no benchmark on the page; behind raw engines on throughput (prior report, secondary). Ports: MIT.

### LM Studio (orchestrator)

App over llama.cpp (GGUF) and MLX on macOS (secondary). Headless llmster daemon (lms daemon up) for servers and CI. Native REST endpoints (/api/v1/chat, load, unload, download), OpenAI-compatible endpoints, an Anthropic-compatible Messages endpoint, and a Jev-compatible decisions endpoint.

Parallel requests and continuous batching: not mentioned in the docs. No benchmark in the docs.

Pros: GUI and headless in one product; several API dialects. Cons: app source and licence not stated; the only speed figure is community. Ports: none (closed app; API use only).

### MLX / mlx-lm (engine, Apple)

Shallow source: repo page only.

MLX arrays on unified memory; batch generation example for multiple prompts; mlx_lm.server exists (OpenAI compatibility not confirmed); speculative decoding and MTP not found; macOS 15+ for large-memory wiring.

Pros: Apple-native, MIT. Cons: Apple silicon only; no published numbers on the repo. Ports: MIT sample code; nothing for CUDA.

### vllm-mlx (engine, Apple)

Source: arXiv 2601.19139 only; repo not located (404 at the address tried).

Native MLX serving framework for LLM and MLLM on Apple silicon. Continuous batching; 4.3x aggregate throughput at 16 concurrent requests (paper). Content-hash prefix caching for repeated images (28x speedup on repeated image queries). Video up to 64 frames: 24.7x cache speedup.

Numbers: 21% to 87% higher throughput than llama.cpp across Qwen3-0.6B to Nemotron-30B; peak 525 tok/s on text models (model and quant not named); M4 Max.

Pros: a batching design for Apple silicon; quantified against llama.cpp. Cons: single-author preprint; headline quant not stated; repo and licence not found. Ports: do not port until the repo and licence are found.

### KoboldCpp (engine, llama.cpp fork)

AGPL-3.0. Forked from ggml-org/llama.cpp. Ready-to-run downloads for Windows, Linux, macOS. Backends: CUDA (--usecuda), Vulkan (--usevulkan), ROCm and Metal by source build. Batch size via --batchsize.

Concurrency and multi-GPU: not found on the page. No benchmark numbers.

Pros: one executable, story and roleplay UI, portable. Cons: AGPL copyleft; no serving-scale features shown. Ports: AGPL code cannot go into closed products.

### Jan (orchestrator)

Desktop app, Apache 2.0, Windows 10+, macOS 13.6+, Linux x86-64. Local server on localhost:1337. GPU support listed for NVIDIA, AMD and Intel Arc.

The fetch did not confirm which engines run underneath, so none is named here. Shallow source. Benchmarks: not found. Ports: Apache 2.0.

### LocalAI (orchestrator)

MIT. v4.11.0 (October 2026, day not shown). Wraps 60+ backends: llama.cpp, vLLM, SGLang, transformers, whisper.cpp, diffusers, MLX, MLX-VLM, and its own vllm.cpp and parakeet.cpp builds. OpenAI, Anthropic and ElevenLabs API compatibility; prompt caching claim without numbers.

Hardware: NVIDIA (CUDA 12 and 13), AMD ROCm, Intel oneAPI, Apple Metal, Vulkan, Jetson, CPU. Native Windows install not found (Docker and a macOS DMG shown). Benchmark command exists; no results published. Ports: MIT.

### GPT4All (orchestrator)

MIT. Desktop app over llama.cpp implementations (per the Python client). Windows x64 and ARM installers; macOS 12.6+; Linux x86-64 only. Local API server described at a 2023 Docker launch.

Maintenance: last dated release V3.0.0 on 2 July 2024; current status not confirmed. No benchmark. Ports: MIT.

### text-generation-webui (orchestrator)

AGPL-3.0. A UI that switches without restart between llama.cpp, ik_llama.cpp, Transformers, ExLlamaV3 and TensorRT-LLM backends. Portable builds for Linux, Windows and macOS with CUDA, Vulkan, ROCm or CPU. OpenAI- and Anthropic-compatible API with tool calling.

Benchmarks: not found. The first URL tried (without the oobabooga owner) returned 404; the correct owner page was then read. Ports: AGPL.

### Lemonade (orchestrator, AMD)

Apache-2.0. Backends: llamacpp (cuda, metal, vulkan, rocm, cpu) on Windows and Linux; flm on the XDNA2 NPU; ryzenai-llm on the NPU (Windows); onnxruntime (experimental CPU classification). APIs: OpenAI, Anthropic and Ollama compatible at localhost:13305.

Prior report: Lemonade 11.9 adds an experimental ROCm HRX backend, and a Phoronix review found Vulkan still faster than ROCm on the tested llama.cpp setup (not re-fetched this pass). No numbers on the repo. Ports: Apache 2.0.

### Exo (engine, distributed MLX)

Apache-2.0. Devices on the same network discover each other; topology-aware auto parallel weighs device resources, link latency and bandwidth. Two sharding modes: Pipeline and Tensor. Communication via MLX distributed; RDMA over Thunderbolt 5 on macOS 26.2+.

Speedups on the page: tensor parallel 1.8x on 2 devices and 3.2x on 4 devices (no model, quant or concurrency stated). Benchmark charts (4x M3 Ultra; Qwen3-235B 8-bit, DeepSeek v3.1 671B 8-bit, Kimi K2 Thinking 4-bit) carry no numbers in the text. Linux: CPU only; GPU in development. Ports: Apache 2.0; the topology-aware placement is the idea to reuse.

### GenieX (engine, Qualcomm)

Fetched at the Nexa SDK URL, which returned GenieX content. Nexa's own engine could not be verified. Licence BSD-3-Clause with Qualcomm terms. Runs only on Snapdragon: Windows ARM64, Android, Linux ARM64.

Two runtimes: llama.cpp (GGUF on NPU, GPU or CPU) and QAIRT (Qualcomm AI Engine Direct, pre-compiled bundles, NPU only). OpenAI-compatible server at 127.0.0.1:18181. No benchmark. Ports: BSD-3-Clause code; Qualcomm terms apply.

### DFlash (method)

Paper: arXiv 2602.06036; ICML 2026. Block-diffusion drafter with target-conditioned features. Authors claim over 6x lossless on Qwen3-8B and up to 2.5x over EAGLE-3.

Integrations: SGLang, vLLM, oMLX, llama.cpp; local Transformers (Linux) and MLX (Apple silicon). Repo (MIT) lists DFlash 2 checkpoints for Muse-Glimmer-30B and Qwen3.8-27B. The repo has no speedup numbers. Ports: code MIT; paper CC BY 4.0. Note Maya's DFlash2 drafter is CC BY-NC-ND, a different licence.

### Helix (ASPLOS 2025, research)

Apache-2.0. A research system for serving LLMs across heterogeneous, geo-distributed GPUs. Placement: a MILP solved with Gurobi, plus heuristics (petals, swarm, homogeneous). Scheduling: a MaxFlow scheduler (swarm, random and shortest-queue as alternatives). Prototype: ZeroMQ for messaging and vLLM as the execution engine.

Numbers are simulated, LLaMA-2 70B on 24 machines: max flow 1,289.6 tok/s; average decode 248.3 tok/s; average prompt latency 3.094 s. Not measured on hardware. Ports: Apache 2.0; placement and max-flow scheduling are ideas for multi-machine work. Helix ML (helix.ml) is a different product and was not verified.

## Part 3. RTX 5090 results for GLM 5.3 Flash, DeepSeek V4 / V4.1 Flash, Flash-Next and Qwen3.8-27B

Only RTX 5090 rows are in the table. Where a row mixes GPU types or is a laptop card, the hardware is stated in the row. Rows are not ranked against each other: each row has its own model, quant, context and concurrency.

| Engine | Version | Model | Quant | Context size | GPU count | RAM | OS | Concurrency | Drafter on or off | Decode tok/s | Prefill tok/s | Source URL | Who reported it | Date |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MegaCapybara | 1.35 | Qwen3.8-27B Tiny | MXFP4/MXFP6 weights, FP8 activations | not stated | 1 (RTX 5090, memory overclocked 20%) | not stated (32 GB min) | Windows 11 or Linux (not stated per row) | 1 agent, coding, greedy, thinking off | on (DFlash2) | 540 | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported) | not stated |
| MegaCapybara | 1.35 | Qwen3.8-27B Tiny | as above | not stated (coding answers up to 2,000 tokens) | 1 | not stated | not stated | 8 agents, aggregate | on (DFlash2) | 1,890 (Table 1) or 2,333 (Table 2) aggregate | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported; the two tables disagree) | not stated |
| MegaCapybara | 1.35 | Qwen3.8-27B Tiny | as above | not stated (up to 2,000 tokens per answer) | 1 | not stated | not stated | 1 / 8 / 12 agents (Table 2) | on (DFlash2, FP8 activations) | 537 / 2,333 / 2,782 aggregate | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported) | not stated |
| MegaCapybara | 1.35 | Qwen3.8-27B Small | as above | not stated (up to 2,000 tokens) | 1 | not stated | not stated | 1 / 8 / 12 agents (Table 2) | on (DFlash2) | 499 / 2,379 / 2,584 aggregate | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported) | not stated |
| MegaCapybara | 1.35 | Qwen3.8-27B Medium | as above | not stated (up to 2,000 tokens) | 1 | not stated | not stated | 1 / 8 / 12 agents (Table 2) | on (DFlash2) | 436 / 2,203 / 2,529 aggregate | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported) | not stated |
| MegaCapybara | 1.35 | Qwen3.8-27B Large | as above | not stated (up to 2,000 tokens) | 1 | not stated | not stated | 1 / 8 / 12 agents (Table 2) | on (DFlash2) | 372 / 1,953 / 2,269 aggregate | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported) | not stated |
| MegaCapybara | 1.35 | Qwen3.8-27B XXL | as above | not stated (up to 2,000 tokens) | 1 | not stated | not stated | 1 / 8 / 12 agents (Table 2) | on (DFlash2) | 307 / 1,645 / 1,921 aggregate | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported) | not stated |
| MegaCapybara | 1.36 | Qwen3.8 Flash-Next Tiny (2-bit experts, 28.6 GiB) | 2-bit experts | small (not stated exactly) | 1 | 64 GB min for Flash-Next (page requirement) | not stated | 1 / 8 agents | on (DFlash2) | 498 / 993 aggregate | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported; top-1 86.7%) | not stated |
| MegaCapybara | 1.36 | Qwen3.8 Flash-Next Tiny | 2-bit experts | small | 1 | 64 GB min | not stated | 1 / 8 agents | on (MTP, second path on page) | 440 / 779 | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported) | not stated |
| MegaCapybara | 1.36 | Qwen3.8 Flash-Next Small (3-bit experts, 42.6 GiB) | 3-bit experts | small | 1 | 64 GB min | not stated | 1 / 8 agents | on (MTP) | 221 / 186 | not stated | https://github.com/perkel666/MegaCapybara | perkel666 (self-reported; 8-agent figure lower than 1-agent in the source) | not stated |
| PolyStrata (Strata engine) | 0.1.45-poly.7 or Strata v0.1.10 (undated) | GLM 5.3 Flash | not stated | not stated | 1 (RTX 5090, 32 GB card required) | not stated | not stated | not stated | not stated | 59 to 66 | 820 | https://github.com/VecSzn/PolyStrata | VecSzn (vendor page) | not stated |
| PolyStrata (Strata engine) | as above | DeepSeek V4 Flash | not stated | not stated | 1 (RTX 5090, 32 GB card required) | not stated | not stated | not stated | not stated | 56 | 1,040 | https://github.com/VecSzn/PolyStrata | VecSzn (vendor page) | not stated |
| Project Maya | v1.1.3 (issue #139) | GLM-5.3-Flash Maya-S | Maya quant (not stated) | 128K | 1 (RTX 5090 32 GB) | not stated (32 GB min) | Linux or Windows (not stated per row) | not stated | none stated | 23.0 | 2,173 | https://github.com/mw00/project-maya | user report in Maya benchmark table (handle not extracted) | not stated |
| Project Maya | not stated (issue #43) | GLM-5.3-Flash Maya-M | Maya quant (not stated) | not stated | 1 (RTX 5090 32 GB) | not stated | not stated | not stated | none stated | 30+ | about 2,000 | https://github.com/mw00/project-maya | user report in Maya benchmark table (issue #43) | not stated |
| Project Maya | v1.1.26 (issue #498) | GLM-5.3-Flash Maya-S | Maya quant (not stated) | 32K | 2 RTX 5090 32 GB + 1 RTX 4090 48 GB (mixed; not 5090-only) | not stated | not stated | not stated | DFlash2 (as labelled) | 148.6 | 2,605 | https://github.com/mw00/project-maya | Maya benchmark table, issue #498 | not stated |
| Project Maya | v1.1.34 (issue #585) | DeepSeek-V4.1-Flash Maya-S | Maya quant (not stated) | 512K | 8 RTX 5090 32 GB | not stated | not stated | 4 (--parallel 4) | none stated | 184.2 | 2,510 | https://github.com/mw00/project-maya | Maya benchmark table, issue #585 | not stated |
| Project Maya | v1.0.24 (issue #63) | GLM-5.3-Flash Maya-S24 | Maya quant (not stated) | not stated (n/s on page) | 1 RTX 5090 Laptop 24 GB (laptop, not desktop) | not stated | not stated | not stated | none stated | 14.5 | 994 | https://github.com/mw00/project-maya | Maya benchmark table (issue #63) | not stated |
| Strata (vendor page, DeepSeek) | 0.2.5 / 0.2.7 | DeepSeekV4.1-Flash-1017 | 2.00 bpw | 4K prompt (decode context not stated) | 1 | 64 GB | not stated | not stated | not stated | 4 to 6 (RTX 5070, not 5090) | about 110 (RTX 5070, not 5090) | https://github.com/Niko1221/Strata | Strata page (not 5090; excluded from ranking) | not stated |
| Qwen3.8-27B on vLLM (NVFP4 checkpoint, FP8 KV) | vLLM (version not stated) | Qwen3.8-27B NVFP4 | NVFP4 | not stated | 1 RTX 5090 | not stated | not stated | 1 request: 68.5 decode; 32 concurrent: 1,361 aggregate (FP8 KV) | none stated | 68.5 (1 request); 1,361 aggregate (32 requests) | not stated | https://computingforgeeks.com/tensorrt-llm-vs-vllm/ (search snippet only; page not fetched) | ComputingForGeeks (secondary) | not stated |
| Qwen3.8-27B (Gittensor Model Hub, NVFP4 build) | not stated | Qwen3.8-27B NVFP4 build | NVFP4 | not stated | not stated (RTX 5090 not confirmed) | not stated | not stated | not stated | 155.8 with drafter; 81.6 without | not stated | not stated | https://gittensor-model-hub-readme.static.hf.space/index.html (search snippet; vendor-published) | Gittensor (vendor) | not stated |

Notes to Part 3 (not in the table):
- Flash-Next on a single RTX 5090 by Strata or Maya: not found. PolyStrata's 79 tok/s decode and 2,090 prefill for Qwen3.8-Flash-Next IQ2_XS is on an RTX 5070 12 GB, not 5090.
- Strata RTX 3060 12 GB, Qwen3.8-Flash-Next Coder IQ1_M, one request (third-party, insiderllm, 5 Oct 2026): decode 30.2 to 30.9 tok/s with drafts; prefill 933 to 1,094 tok/s at 4K to 32K. Not a 5090 row.
- DeepSeek V4 Flash on llama.cpp, KTransformers, FreeToken, Strata 5090: not found.
- The llama.cpp CUDA benchmark thread (#15013) has an RTX 5090 row (tg128 290.02, Llama 2 7B Q4_0), which is not a target model and is not in the table.
- DataCamp reports 122 tok/s on a llama.cpp MTP run on one RTX 5090 (2,000 tokens, 84.9% acceptance). The model is not named in the search snippet, so it is not in the table.

## Name lookups (no engine found unless listed in Part 1)

- mStrata: no inference engine found. Searched by public name twice (prior report and this pass). Not guessed.
- Felix: no inference engine found. Results were PowerInfer, ExLlamaV2, llama.cpp and ipex-llm, none named Felix.
- DS Flash: ambiguous. Read as DFlash, which is an engine integration and method (row in Part 1). Read as DeepSeek V4 Flash, which is a model (appears in Part 3). No separate engine by that name.
- Helix: the ASPLOS 2025 research system (Thesys-lab) is the match in Part 1. Helix ML (helix.ml) is a separate product and was not verified.
