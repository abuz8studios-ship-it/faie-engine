# Top LLM / AI Inference Engines: Research Snapshot, 2026-11-04

> **Review note, 2026-11-04 (Claude Opus 5.5).** Researched by Haiku in two passes. Spot-checked in review: vLLM release tag (corrected in 1.1), DFlash abstract claims (match), Qualcomm closing Modular on 29 July 2026 (match, secondary coverage), Cerebras figure (updated). The category 1 pick was changed to undecided. The Strata repo in 1.4 matches the origin of our local copy. Everything else, including all of Table 1.4a, is as published by each project and was not re-checked or measured here.

Scope: public engines and vendors, as seen through web search and primary-source fetches where available. Pass 1 covered the required groups. Pass 2 (follow-up, same day) added the named local-MoE engines, video and image generation, context-per-GPU evidence, the MegaCapybara repository, the release pages of llama.cpp, Ollama and SGLang, and the InferenceX and Artificial Analysis pages.

Search and fetch budget used:
- Pass 1: 30 WebSearch, 2 WebFetch.
- Pass 2: 9 WebSearch, 10 WebFetch. This is above the 12 to 15 asked for, because the named-engine and release-page checks each needed a separate primary fetch.
- Total: 39 WebSearch, 12 WebFetch. One browser pane was opened in pass 1 with no page content read.

Nothing was installed, run, posted or published.

Accuracy conventions used below:
- "Published" = a number a source states. "Claimed" = a vendor or author claim. "Self-reported" = a project's own README or page. "Community" = a forum, blog or single-user test. "Independent" = a third party with a stated method.
- Speed numbers are not ranked across rows. They differ in model, quant, hardware and concurrency, and the tables say so.
- "not found" means no usable source turned up in this research. It does not mean the thing is absent from the market.
- Versions and dates are as stated by the cited source. Where sources conflict, both are given and the primary page is preferred.
- Release pages from GitHub show month and day but not year in the fetched text. Where the year is inferred, it is marked.

---

## 1. Engine records

### 1.1 Datacenter / GPU serving

| Engine | Owner | Licence | Hardware | Latest version and date found | Best published speed numbers | One real strength | Main weakness | Source |
|---|---|---|---|---|---|---|---|---|
| vLLM | vLLM project (UC Berkeley origin; commercial backers include Red Hat, NVIDIA and others) | Apache 2.0 (per repo; not re-checked on a licence page) | NVIDIA GPUs, AMD ROCm, Intel, TPU and AWS Neuron backends (Neuron via AWS plugin) | v0.33.0 (page heading; the release tag reads v0.33.0rc3, checked 2026-11-04), "02 Nov" on the GitHub releases page (fetched; year not shown, context implies 2026). Prior: v0.32.0 (18 Oct), v0.31.0 (5 Oct) | MLPerf Inference v6.0: Red Hat published vLLM results on Qwen3-VL, Whisper and GPT-OSS-120B (vendor-reported, via aggregator; not checked on MLCommons). No single-stack tok/s figure verified | Broadest model and hardware coverage; the default serving engine most others benchmark against | Not the fastest single engine on every benchmark; performance depends on backend and configuration | https://github.com/vllm-project/vllm/releases (fetched); https://www.pulse.bot/ai/news/red-hat-ai-tops-mlperf-inference-v60-with-vllm-on-qwen3-vl-whisper-and-gpt-oss-120b-c98e8724-4c09-42e4-a4be-519ac47552ee (aggregator) |
| SGLang | LMSYS / SGLang community | Apache 2.0 (per repo; not re-checked) | NVIDIA, AMD, Ascend, Apple Silicon, Moore Threads (diffusion); NVIDIA and AMD for LLM | **v0.5.23** marked Latest, 02 Nov 22:14 (GitHub releases page, fetched; year inferred as 2026). Prior: v0.5.22 (19 Oct), v0.5.21 (02 Oct). The v0.5.14 (26 June) figure in pass 1 came from a listing and is superseded | Vendor claim (2024 build, 2024 hardware): up to 3.1x vs vLLM on Llama-70B. Second-hand 2026 single-GPU result: roughly 29% ahead of vLLM on one H100 for 8B-class models, raw data not verified. DeployBase table (March 2026, secondary): 16,215 tok/s, Llama 2 70B, batch 256, H100 | RadixAttention prefix caching; strong structured-generation and routing; also a diffusion (image and video) server | Head-to-head rankings flip with configuration; 2026 numbers found are secondary | https://github.com/sgl-project/sglang/releases (fetched); https://deploybase.ai/articles/sglang-vs-vllm (secondary) |
| TensorRT-LLM | NVIDIA | Apache 2.0 (per NVIDIA repo; not re-checked) | NVIDIA GPUs only (Hopper, Blackwell) | Latest GA cited: 1.3.0 (NGC example tag). Latest pre-release found: 1.4.0rc3 (30 Oct 2026, NGC main-branch build). PyPI mirror shows tensorrt-llm 1.2.1 (20 Apr 2026), which conflicts with NGC dates | MLPerf Inference v6.0: NVIDIA reported records on 288-GPU Blackwell Ultra systems and up to 2.77x gains on GB300 NVL72 from software (vendor-reported). No per-config tok/s verified | Best-tuned NVIDIA kernels and quantised paths (FP4/FP8) | NVIDIA-only; rebuild-heavy workflow | https://catalog.ngc.nvidia.com/orgs/nvidia/tensorrt-llm/containers/release/1.4.0rc3.dev202610300406 ; https://www.nasdaq.com/press-release/nvidia-enters-production-dynamo-broadly-adopted-inference-operating-system-ai (context) |
| Hugging Face TGI | Hugging Face | Apache 2.0 (per docs; not re-checked) | NVIDIA, AMD, Intel, Gaudi | Not found (no 2026 release located) | none found | Still used in production by some projects per the docs | Official docs say the project is in maintenance mode. One blog says the repo is archived; not confirmed from a primary source | https://huggingface.co/docs/text-generation-inference/en/index.md |
| Ray Serve LLM | Anyscale / Ray project | Apache 2.0 (per repo; not re-checked) | Multi-vendor via vLLM backend | not found | none found | Cluster-level orchestration around vLLM | No 2026 version or benchmark located | not found |
| llm-d | Red Hat, IBM Research, Google Cloud, CoreWeave, NVIDIA (founding partners per README) | Not checked | Kubernetes clusters, with vLLM or SGLang as engines | llm-d 1.0 announced 20 Oct 2026 (PyTorch Conference NA, per secondary coverage). CNCF sandbox accepted 24 Mar 2026 | none found | Kubernetes-native prefill/decode disaggregation and routing on top of vLLM or SGLang | An orchestration layer, not an engine; needs an engine underneath | https://www.cncf.io/blog/2026/03/24/welcome-llm-d-to-the-cncf-evolving-kubernetes-into-sota-ai-infrastructure/ ; https://github.com/llm-d/llm-d |
| NVIDIA NIM | NVIDIA | Proprietary containers (licence terms per NVIDIA; not checked) | NVIDIA GPUs | not found | none found | Packaged, supported model containers | Closed packaging; NVIDIA-only | not found |
| NVIDIA Dynamo | NVIDIA | Reported as Apache 2.0 by one blog; not confirmed in NVIDIA material | NVIDIA GPUs, multi-node clusters | Dynamo 1.0 press release 16 Mar 2026. A third-party page lists v1.2.1 (13 June 2026), unverified. Its docs show a video worker for Wan2.1 (see Section 2, video) | NVIDIA claim: 7x gains on Blackwell (vendor, coverage only). No independent number found | Cluster-level inference OS above vLLM, SGLang and TensorRT-LLM; disaggregated serving and KV routing | Vendor-led; benefit depends on a multi-GPU deployment | https://nvidianews.nvidia.com/news/dynamo-1-0 ; https://siliconangle.com/?p=734607 ; https://docs.nvidia.com/dynamo/backends/sg-lang/examples.md |
| LMDeploy | OpenMMLab / InternLM | Apache 2.0 (per repo; not re-checked) | NVIDIA, Ascend and others | not found | none found | Strong quantised TurboMind kernels | Not searched in depth | not found |
| DeepSpeed-MII | Microsoft DeepSpeed | Apache 2.0 (per repo; not re-checked) | NVIDIA, AMD | not found | none found | Dynamic SplitFuse batching lineage | Not searched in depth; low visibility in 2026 sources | not found |
| Triton Inference Server | NVIDIA | BSD-3-Clause (per repo; not re-checked) | NVIDIA, CPU and others | not found | none found | Generic multi-framework serving | Not an LLM-native engine; relies on backends | not found |

### 1.2 Local / desktop

| Engine | Owner | Licence | Hardware | Latest version and date found | Best published speed numbers | One real strength | Main weakness | Source |
|---|---|---|---|---|---|---|---|---|
| llama.cpp | ggml-org community | MIT (per repo; not re-checked) | CPU, CUDA, Metal, Vulkan, ROCm, SYCL, and the OpenVINO backend (preview, per OpenVINO 2026.1 coverage) | GitHub releases page (fetched): the item labelled "Latest" is **v0.9.0**, 04 Nov 13:08. The newest build tags are **b12119** (04 Nov 22:34), b12118 (22:14), b12116 (21:57), b12114 (21:33). The page does not show years. The label and the timestamps disagree, so both are reported. Mid-2026 coverage mentions merged beta multi-token prediction | No official generation benchmark found. Community/aggregator: prompt processing ~3,800 tok/s median and ~12,000 top tier for gpt-oss-20b Q8_0, Vulkan, build b8933 (OpenBenchmarking, prompt processing only, wide hardware mix). Multi-token prediction 1.5-2x claim is community, via a secondary article | Widest hardware reach and the default format (GGUF) | Official benchmark tables not found; numbers found are mostly prompt processing | https://github.com/ggml-org/llama.cpp/releases (fetched); https://mail.openbenchmarking.org/performance/test/pts/llama-cpp/a00cdd8057a6f53ca0308eff6b2883eec9cbfa8a (community) |
| Ollama | Ollama Inc. | MIT (per repo; not re-checked) | macOS (MLX preview), Linux, Windows; llama.cpp backend | GitHub releases page (fetched): **v0.40.14** marked Latest, 03 Nov 01:40; **v0.40.15** pre-release, 03 Nov 22:52. Year not shown; asset timestamps for v0.40.14 read 2026. The secondary version numbers from pass 1 (0.30.8, 0.32.0, 0.32.6) do not match the primary page and are discarded | none found (no controlled benchmark) | Easiest install and model catalogue; an MLX path on Apple Silicon (preview, March 2026, per secondary) | Behind raw engines on throughput | https://github.com/ollama/ollama/releases (fetched) |
| LM Studio | LM Studio (closed-source app) | Free for personal and work use since 8 July 2025 (per one source) | macOS (MLX), Windows, Linux; llama.cpp for GGUF | 0.4.20 (late July 2026, per one source; not checked on LM Studio's changelog). 0.4.0 (Jan 2026) added the headless llmster daemon | Community: Gemma 3 1B at 237 tok/s (LM Studio) vs 149 tok/s (Ollama) on M3 Ultra; single user, method not stated | Good GUI, headless server, Anthropic-compatible API (Jan 2026) | Closed source; numbers are community | https://www.kunalganglani.com/blog/lm-studio-vs-ollama (secondary) |
| MLX / mlx-lm | Apple | MIT (per repo; not re-checked) | Apple Silicon only | not found | Academic (2025, Hugging Face paper): MLX highest sustained generation throughput among MLX, MLC-LLM, llama.cpp, Ollama and PyTorch MPS on tested Apple Silicon. Apple research (M5): Qwen3-14B-4bit TTFT 4.06x vs M4, token generation 1.19x (secondary summary of Apple paper) | Best Apple-native throughput | Apple-only | https://huggingface.co/papers?q=MLX (index); https://arxiv.org/abs/2601.19139v1 (vllm-mlx, Jan 2026) |
| ExLlamaV3 | turboderp-org | Not re-checked | NVIDIA consumer GPUs | v1.6.1 (latest in a repository listing). Early preview notes are older | none found | EXL3 quantisation (QTIP-based) for low-bit local models; tensor and expert parallel per listing | Quantisation-first; smaller user base | https://github.com/turboderp-org/exllamav3 |
| KoboldCpp | LostRuins | AGPL-3.0 (per repo; not re-checked) | CPU, CUDA, Vulkan, Metal | not found | none found | Single-file llama.cpp-based UI for story and roleplay | Not searched in depth | not found |
| Jan | Jan (menlo.ai) | Apache 2.0 (per repo; not re-checked) | Desktop, multi-platform | not found | none found | Desktop app with local server | Not searched in depth | not found |
| LocalAI | LocalAI community | MIT (per repo; not re-checked) | CPU and GPU, Docker | not found | none found | OpenAI-compatible multi-backend server | Not searched in depth | not found |
| Lemonade | AMD-sponsored community project | Not re-checked | AMD Ryzen AI, Radeon, Strix Halo; llama.cpp backend | Lemonade 11.9 (Phoronix): experimental ROCm HRX backend | Phoronix review (Oct 2026): Vulkan backend still faster than ROCm on the tested llama.cpp setup | Local OpenAI, Anthropic and Ollama-compatible API on AMD hardware | ROCm path slower than Vulkan per the tested review | https://www.phoronix.com/news/Lemonade-11.9-ROCm-HRX ; https://www.phoronix.com/review/lemonade-vulkan-rocm/2 |

### 1.3 Compiler and runtime stacks

| Engine | Owner | Licence | Hardware | Latest version and date found | Best published speed numbers | One real strength | Main weakness | Source |
|---|---|---|---|---|---|---|---|---|
| Modular MAX / Mojo | Modular (acquired by Qualcomm, completed 29 July 2026, per secondary sources) | Mojo compiler open-sourcing reported as Apache 2.0 with LLVM exceptions at ModCon, 18 Aug 2026, per one source. Another says open-sourcing is committed for end-2026. Disputed | NVIDIA and other accelerators; claims cross-vendor | Mojo 1.0 (Modular 26.5, 11 Aug 2026, per secondary). Mojo 1.2 (22 Oct 2026, per Korean writeup) | Aggregator claim of 20-50% over vLLM and SGLang: single low-quality source, discounted. None verified | Single-language kernel and serving stack across hardware | Ownership change; licence status disputed; little independent benchmark data | https://www.modular.com/blog/modular-at-nvidia-gtc-2026-max-on-blackwell-mojo-kernel-porting-and-deepseek-v3-on-b200 (listed in search, not fetched) |
| ONNX Runtime | Microsoft | MIT (per repo; not re-checked) | CPU, CUDA, DirectML, mobile | not found | none found | Broad portability | Not searched in depth | not found |
| OpenVINO | Intel | Apache 2.0 (per repo; not re-checked) | Intel CPU, GPU, NPU | 2026.3 (release notes dated 4 Aug 2026, nightly docs page). 2026.1 (Apr 2026): llama.cpp backend preview. 2026.0 (Feb 2026): NPU LLM support | No published tok/s found. Features: EAGLE-3 tree-mask in PagedAttention, Adaptive R-KV cache, INT4/INT8 with BF16 | Intel CPU and NPU path | Intel-focused | https://docs.openvino.ai/nightly/about-openvino/release-notes-openvino.html (nightly page; final notes may differ) |
| IREE | Google / OpenXLA community | Apache 2.0 (per repo; not re-checked) | Multi-target compiler | not found | none found | Compiler-level portability | Not searched in depth | not found |
| TensorRT | NVIDIA | Proprietary SDK (per NVIDIA; not checked) | NVIDIA GPUs | See TensorRT-LLM above | see TensorRT-LLM | Vendor-tuned kernels | Closed | not found (see 1.1) |
| ExecuTorch | Meta / PyTorch | BSD-3-Clause (per repo; not re-checked) | Mobile and edge | not found | none found | On-device PyTorch export | Not an LLM-throughput engine | not found |
| MNN | Alibaba | Apache 2.0 (per repo; not re-checked) | Mobile and edge | not found | none found | Mobile inference | Not searched in depth | not found |

### 1.4 Newer and specialist engines

The four local-MoE engines below were searched by public name in pass 2. Their owner, licence, hardware and speed figures come from the project pages on GitHub (fetched). Speed numbers are in Table 1.4a.

| Engine | Owner | Licence | Hardware | Latest version and date found | Best published speed numbers | One real strength | Main weakness | Source |
|---|---|---|---|---|---|---|---|---|
| **Strata** (Niko1221/Strata) | Niko1221 (user account) | MIT (fetched) | NVIDIA RTX 20/30/40/50; AMD Radeon RX 7700/7800/7900, RX 9060/9070, AI PRO R9700; RX 6800/6900 experimental; Intel Arc (Linux); Apple Silicon M1+ (Mac DeepSeek text-only, 64 GB+); AMD Ryzen AI Max (Strix Halo); NVIDIA DGX Spark (Linux) | **v0.2.9** per download filenames on the page (tag and release date not found). Pass-1 secondary figures (v0.1.39, v0.1.44.1) are older and conflict | See 1.4a. Concurrency not stated. Qwen3.8-Flash-Next tok/s: not found on the page | Free and open source, one-click install, local OpenAI- and Anthropic-compatible API. Page says what does not fit in memory is read from SSD | No limitations section; needs a lot of free disk; RX 6000 experimental | https://github.com/Niko1221/Strata (fetched) |
| **PolyStrata** (VecSzn/PolyStrata) | Org simplexai-labs; created by VecSzn; built on Strata by Niko1221 (per page) | MIT for PolyStrata; model files carry their own licences (listed in docs/HOW_IT_WORKS.md). Open source and free per page. One secondary comparison said it is paid; the page contradicts that | Qwen3.8-Flash-Next: NVIDIA RTX 20 series or newer, or selected AMD RX cards, 12 GB VRAM or more, Windows or Linux; Apple Silicon for this model only. Other 11 models: NVIDIA RTX 20+ 8 GB+, or AMD in beta. RAM 32 GB+ (some models 64 GB+ or 96 GB). Not supported: Intel Arc, Strix Halo, CPUs without AVX2 | Latest release tag and date: not found (Releases section empty on the page). Versions named on the page: 0.1.45-poly.7 and Strata v0.1.10, undated | See 1.4a | Runs large MoE models on a normal PC; localhost OpenAI- and Anthropic-compatible API; one-click install | 11 of 12 models run on an engine the page calls experimental, tested on few PCs; large models need 32 GB+ cards or lots of RAM; first load can freeze the PC for 1-3 min | https://github.com/VecSzn/PolyStrata (fetched) |
| **FreeToken** (FlashML-org/FreeToken) | FlashML-org (GitHub organisation) | Apache 2.0 (fetched) | NVIDIA RTX 30, 40, 50 series (native); Windows or Linux desktop app. AMD, Apple, CPU-only: not found. Install requirements from a secondary review: Linux x86_64, r580+ driver, CUDA 13, Python 3.10+ | Latest release tag and date: not found (Releases section empty on the page) | none found on the page. Secondary review (betterstack, not a benchmark table): FreeToken 225.3 tok/s vs Ollama 239.6 tok/s when the model fits in VRAM; model and quant not confirmed in the snippet read. Promotional "2-4x Ollama" claims are unverified | Edge-native MoE serving with bandwidth-adaptive CPU-GPU co-execution, global LRU expert caching, and runtime VRAM reallocation between expert cache and KV memory (all as stated on page). Page reports about 16.6k stars, 1.6k forks | No limitations section on the page; 279 open issues and 187 open pull requests (page) | https://github.com/FlashML-org/FreeToken (fetched); https://betterstack.com/community/guides/ai/freetoken-moe-inference.md (secondary) |
| **Project Maya** (mw00/project-maya) | mw00 (Peasant Smith); co-maintained by needmorevram (per page) | MIT for Maya. Model files carry their own licences: MiniMax Community License (MiniMax); MIT (DeepSeek, GLM); CC BY-NC-ND 4.0 for the optional DFlash2 drafter (non-commercial) | NVIDIA compute capability 7.0+ (V100, RTX 20 and newer), 1-16 GPUs; Pascal experimental. AMD RX 7900 XT/XTX, Radeon AI PRO R9700 / RX 9070, Strix Halo, Gorgon Halo (ROCm 7). Linux x86-64 and Windows 10/11 (not WSL2). Apple Silicon Metal experimental, GLM only, untested by maintainers. Intel Arc not supported. 32 GB RAM minimum plus NVMe with roughly 75-470 GB free | Latest release tag and date: not found (Releases empty on the page). Benchmark rows cite versions up to v1.1.51, unlabelled as latest. A secondary source named v1.1.28 (26 Oct 2026); that conflicts with the page's later versions | See 1.4a | Runs very large MoE models (321B to 748B per page) privately on consumer or existing hardware, with VRAM, RAM and NVMe tiering | Engine pins most free RAM (all but about 6 GB), so other programs get little memory; speed depends on VRAM, RAM and SSD; quant trade-off (Maya quants keep 97.7-99.2% of FP8 zero-shot accuracy for GLM, per page) | https://github.com/mw00/project-maya (fetched) |
| **mStrata** | not found | not found | not found | not found | none found | not found | not found | Searched by public name in pass 2. No source for an engine by this name was found. Other "Strata" repos are listed in Section 6 and are not the same thing. Not guessed |
| **MegaCapybara** (perkel666/MegaCapybara) | perkel666 (user account); copyright line "Perkel's Software Corner" | MIT for the LICENSE file. Model weights and bundled libraries keep their own licences (THIRD-PARTY-NOTICES.md). **Source code not yet public**: the page says it is released as Windows and Linux programs "for now" | NVIDIA GeForce RTX 5090 (self-reported; driver R580 or newer). Windows 11 x64, or Linux x86-64 with glibc 2.38+ (WSL2 listed). RAM 32 GB+ (64 GB+ for Flash-Next). Disk 15-30 GB per model; 65-80 GB for Flash-Next | Release or commit dates: not found. 21 commits and a CHANGELOG.md on the page; 57 stars, 1 fork (page; pass 1 listing said 50 stars) | See 1.4a. Table 1 is greedy decoding, thinking off, RTX 5090 with memory overclocked 20%. Table 2 is MegaCapybara 1.35 with DFlash2, FP8 activations, coding answers up to 2,000 tokens | Exposes OpenAI-compatible and Anthropic-compatible endpoints on 127.0.0.1:8080 (including for Claude Code); GUI launcher and server; downloads models from Hugging Face | Self-reported speed; the page is internally inconsistent (header says up to 2,800 tok/s for twelve agents; repo About says 2,000 for many); 1M context appears only in the repo description; no independent benchmark cited | https://github.com/perkel666/MegaCapybara (fetched); https://trendshift.io/repositories/277586 (listing) |
| ThunderKittens | Stanford HazyResearch | Not re-checked (open source per repo) | NVIDIA GPUs (Hopper, Blackwell) | ThunderKittens 2.0 release post, 19 Feb 2026 | Published by HazyResearch: BF16, MXFP8 and NVFP4 GEMM kernels "surpass or match" cuBLAS on B200 (authors' claim; no table seen) | Kernel DSL for fast custom AI kernels; ICLR 2025 paper reports parity with cuBLAS and FlashAttention-3 on GEMM and attention | A kernel library, not a serving engine | https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2 |
| FlashInfer | FlashInfer project (community; AMD and others port) | Apache 2.0 (per listing; not re-checked) | NVIDIA, AMD ROCm port (partial) | flashinfer-python 0.6.9 (third-party mirror, date approximate). Blackwell support from v0.4.0 (8 Oct 2025) | none found | Attention kernels (decode, prefill, MLA, cascade) used by SGLang, vLLM and others | Kernel library, not an engine; ROCm port lacks MLA and cascade per AMD 26.02 docs | https://rocm.docs.amd.com/projects/flashinfer/en/latest/what-is-flashinfer.html |
| DFlash (method) | Jian Chen, Yesheng Liang, Zhijian Liu (paper) | Paper under CC BY 4.0 (arXiv licence line) | Method applies to any GPU serving stack with draft-model support | ICML 2026 (PMLR v306); arXiv 2602.06036 | Authors' claim: over 6x lossless acceleration; up to 2.5x over EAGLE-3 (Qwen3-8B and similar; paper is the primary source, not independently verified) | Block-diffusion drafter with target-conditioned features; speculative decoding | Method, not an engine; numbers are authors' claims | https://arxiv.org/html/2602.06036 ; https://proceedings.mlr.press/v306/chen26bv.html |

#### Table 1.4a: Speed numbers for the local-MoE engines (published by each project)

Columns: engine, model and quant as stated, hardware, concurrency as stated, decode and prefill in tok/s, labeller. Every row is self-reported by the project's own page (fetched). None is independent. Rows are not comparable with each other or with other engines unless the model, quant, hardware and concurrency match.

| Engine | Model and quant (as stated) | Hardware (as stated) | Concurrency | Decode tok/s | Prefill tok/s | Source |
|---|---|---|---|---|---|---|
| Strata 0.2.5 (Strix Halo on 0.2.7) | DeepSeekV4.1-Flash-1017, 2.00 bpw | RTX 5070 12 GB, 64 GB RAM | not stated | 4-6 | ~110 (4K prompt) | https://github.com/Niko1221/Strata |
| Strata 0.2.5 | DeepSeekV4.1-Flash-1017, 2.00 bpw | RTX 3060 12 GB, 46 GB RAM | not stated | 9-11 | ~155 (4K prompt) | https://github.com/Niko1221/Strata |
| Strata 0.2.5 | DeepSeekV4.1-Flash-1017, 2.00 bpw | 1x Radeon AI PRO R9700, 251 GB RAM | not stated | 21-25 | 320-360 (8K prompt) | https://github.com/Niko1221/Strata |
| Strata 0.2.5 | DeepSeekV4.1-Flash-1017, 2.00 bpw | 4x Radeon AI PRO R9700 | not stated | 74-77 | 400-450 (8K prompt) | https://github.com/Niko1221/Strata |
| Strata 0.2.7 | DeepSeekV4.1-Flash-1017, 2.00 bpw | Ryzen AI Max+ 395, 128 GB unified | not stated | 19-21 (code); 11 (chat) | 87 (4K); 125 (8K) | https://github.com/Niko1221/Strata |
| Strata engine (as measured by PolyStrata page, not Strata repo) | Qwen3.8-Flash-Next, IQ2_XS | RTX 5070 12 GB, 64 GB RAM | not stated | 79 | 2,090 (32K prompt) | https://github.com/VecSzn/PolyStrata |
| PolyStrata | LFM2.5-24B-A2B, quant not stated | RTX 4070 Laptop 8 GB | not stated | 70-73 | 3,590-3,620 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | LFM2.5-24B-A2B, quant not stated | RTX 5090 | not stated | 480-485 | 23,390-23,460 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | Flint 40B-A2.5B, UD-Q3_K_XL (laptop) | RTX 4070 Laptop 8 GB | not stated | 61-63 | 2,000-2,010 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | Flint 40B-A2.5B, UD-Q4_K_XL (workstation) | RTX 5090 | not stated | 251-252 | ~12,900 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | Qwen3.6-35B-A3B, quant not stated | RTX 4070 Laptop 8 GB | not stated | 94-100 | 1,690 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | Qwen3.6-35B-A3B, quant not stated | RTX 5090 | not stated | 394-395 | 7,800-7,810 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | Gemma 4 26B-A4B, quant not stated | RTX 5090 | not stated | 353-356 | 8,420-8,480 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | GLM 5.3 Flash (needs 32 GB card) | RTX 5090 | not stated | 59-66 | 820 | https://github.com/VecSzn/PolyStrata |
| PolyStrata | DeepSeek V4 Flash (needs 32 GB card) | RTX 5090 | not stated | 56 | 1,040 | https://github.com/VecSzn/PolyStrata |
| Project Maya | GLM-5.3-Flash, Maya-S / Maya-M-Derisked (DFlash2), 32K | 2x RTX 5090 + RTX 4090 | not stated | 148.6 / 123.4 | 2,605 / 2,341 | https://github.com/mw00/project-maya |
| Project Maya | GLM-5.3-Flash, Maya-L / Maya-M-Derisked, 1M context | 2x H100 80 GB | not stated | 122.4 / 123.7 | not stated | https://github.com/mw00/project-maya |
| Project Maya | GLM-5.3-Flash, Maya-S24 | 4x RTX 4090 24 GB | not stated | 118 | 4,129 | https://github.com/mw00/project-maya |
| Project Maya | GLM-5.3-Flash, Maya-M | single RTX 5090 32 GB | not stated | 30+ | ~2,000 | https://github.com/mw00/project-maya |
| Project Maya | DeepSeek-V4.1-Flash, Maya-S, 512K context, `--parallel 4` | 8x RTX 5090 | 4 (stated) | 184.2 | 2,510 | https://github.com/mw00/project-maya |
| Project Maya | DeepSeek-V4.1-Flash, EXL3 2.9 bpw, 1M context | 10x RTX 3090 | not stated | 97.0 | not stated | https://github.com/mw00/project-maya |
| Project Maya | MiniMax-M3.1-Flash, Maya-S, 256K context, DSpark | RTX PRO 6000 Blackwell 96 GB | not stated | 48.6 | 757 | https://github.com/mw00/project-maya |
| MegaCapybara | Qwen3.8-27B, Tiny, MXFP4/MXFP6 weights, greedy decoding, thinking off (table 1) | RTX 5090, memory overclocked 20% | 1 agent | 540 | not stated | https://github.com/perkel666/MegaCapybara |
| MegaCapybara | Qwen3.8-27B, Tiny, MegaCapybara 1.35 with DFlash2, FP8 activations (table 2) | RTX 5090 | 1 / 8 / 12 agents | 537 / 2,333 / 2,782 (aggregate) | not stated | https://github.com/perkel666/MegaCapybara |
| MegaCapybara | Qwen3.8-27B, Tiny, table 1 | RTX 5090 | 8 agents | 1,890 (aggregate) | not stated | https://github.com/perkel666/MegaCapybara |
| MegaCapybara | Qwen3.8-27B, XXL, MegaCapybara 1.35 with DFlash2, FP8 activations (table 2) | RTX 5090 | 1 / 8 / 12 agents | 307 / 1,645 / 1,921 (aggregate) | not stated | https://github.com/perkel666/MegaCapybara |
| MegaCapybara | Flash-Next, Tiny, DFlash2, version 1.36, small context | RTX 5090 (as stated) | 1 / 8 agents | 498 / 993 (aggregate) | not stated | https://github.com/perkel666/MegaCapybara |

Notes on Table 1.4a:
- The two MegaCapybara tables disagree on the 8-agent Tiny figure (1,890 vs 2,333), and the page does not explain why.
- Strata and PolyStrata rows do not state concurrency. Maya's only stated concurrency is the 512K DeepSeek row, and that runs on 8 GPUs, not one.
- Strata and PolyStrata both publish figures for models that are not in the same comparison as Maya or MegaCapybara.
- MegaCapybara's accuracy claim (self-reported): top-1 agreement with Qwen's BF16 weights on 81,880 held-out tokens ranges from 92.7% (Tiny) to 98.3% (XXL).

### 1.5 Hardware-native inference

| Engine / vendor | Owner | Licence | Hardware | Latest version and date found | Best published speed numbers | One real strength | Main weakness | Source |
|---|---|---|---|---|---|---|---|---|
| Groq (LPU) | Groq (technology tied to NVIDIA per one 2026 source) | Proprietary | Groq LPU, cloud | not found | Secondary comparisons: ~476 tok/s GPT-OSS-120B; 403-750 tok/s Llama 3.3 70B per a competitor page (vendor-adjacent, unverified). Community reports vary widely | Low latency, sub-100 ms TTFT per one review | Vendor numbers conflict; cloud-only | https://www.gmicloud.ai/en/blog/fastest-llm-platform-compare (secondary) |
| Cerebras (WSE) | Cerebras | Proprietary | Wafer-scale, cloud | not found | Secondary articles citing Artificial Analysis: 1,705.8 output tok/s on gpt-oss-120B (July 2026), price $0.39 blended. **Not confirmed on the AA page fetched in pass 2**, which did not show an output-speed column. Competitor pages: 2,100-2,500 tok/s Llama 3.3 70B (vendor-adjacent) | Highest measured output speed in the sources found | Price per token higher; hosted only | https://awesomeagents.ai/leaderboards/ai-speed-latency-leaderboard/ (secondary) | Review check 2026-11-04: search snippets of the Artificial Analysis Cerebras provider page show about 1,900 t/s (low) and 1,842 t/s (high) on gpt-oss-120B, with other language versions showing 1,694-1,851, so the figure moves between crawls. Page itself not opened. https://artificialanalysis.ai/providers/cerebras
| SambaNova | SambaNova | Proprietary | RDU, cloud and systems | not found | none found | not searched | not searched | not found |
| Etched (Sohu) | Etched | Proprietary | Transformer-only ASIC | Name uncertain: a July 2026 editor's note says the "Sohu" name was retired for a rack-scale system. Shipments reported for summer 2026, not confirmed | Etched claim: ~500,000 tok/s Llama 70B from an 8-chip server (vendor claim; a review says batch-32 and batch-256 numbers are not published) | Transformer-only inference throughput claim | Cannot run MoE or training per reviews; no independent benchmark found | https://www.fast.io/resources/etched-ai-review-2026.md (review; vendor claim restated) |
| AWS Neuron (Trainium / Inferentia) | AWS | Neuron SDK terms (not re-checked) | Trainium 2/3, Inferentia | vLLM Neuron v0.24.0.1.1.0 (Neuron SDK 2.32.0, per release notes). TorchNeuron public beta in SDK 2.33.0 (19 Oct 2026, per Qovery guide) | none independent; AWS-internal claims only | Native vLLM plugin and Hugging Face optimum-neuron path | Model pre-compilation step; no independent benchmark versus H200 or B200 | https://awsdocs-neuron.readthedocs-hosted.com/en/latest/_sources/release-notes/components/vllm-neuron.rst ; https://www.qovery.com/blog/self-host-ai-inference-aws-trainium2-native-pytorch |
| Google TPU JetStream / MaxText | Google | Apache 2.0 (per repo; not re-checked) | TPU v5e, v6e | Versions pinned in docs (jetstream-v0.2.2 referenced). No 2026 release found | Google April 2024 launch claim: up to 3x more inferences per dollar vs earlier Cloud TPU engines (Gemma 7B, Llama 2 on v5e-8; Google internal) | First-party TPU serving stack | No 2026 benchmark found; Google did not submit TPU results to MLPerf v6.0 per one report | https://cloud.google.com/tpu/docs/tutorials/LLM/jetstream-maxtext-inference-v6e |
| AMD ROCm (and vLLM / SGLang / Lemonade on ROCm) | AMD | Mostly open source (per repo; not re-checked) | Instinct MI300X, MI325X, MI355X; Radeon and Strix Halo via Lemonade | MI355X in MLPerf v6.0 per aggregator (AMD-reported, Llama 2 70B throughput). ROCm HRX backend in Lemonade 11.9 | AMD-reported MI355X result per aggregator (system-level, not verified) | Strong MI355X results and wide open ecosystem | Per InferenceX v2 analysis (secondary), AMD combining prefill disaggregation, WideEP and FP4 performed poorly | https://rocm.blogs.amd.com/blog/author/nico-holmberg.html (listing) |
| Huawei MindIE | Huawei | Mixed (per Huawei docs; not re-checked) | Ascend NPUs | MindIE LLM 1.0.RC3 dev guide dated 5 June 2026 (Chinese docs). Newer 2.x and 3.x lines exist in docs | Huawei claims for Ascend 950 unverified; not submitted to MLPerf per one June 2026 report | Full Ascend stack with PD-disaggregation scheduling (MindIE Motor) and vLLM adaptation via MindIE Turbo | Hardware-locked; claims mostly Huawei-reported | https://www.hiascend.com/document/detail/en/mindie/230/index/index.html |

### 1.6 Hosted inference clouds (short list only)

| Provider | Owner | Licence | Hardware | Latest version and date found | Best published speed numbers | One real strength | Main weakness | Source |
|---|---|---|---|---|---|---|---|---|
| Together AI | Together AI | Proprietary service | GPU clusters | not applicable | not found (no controlled benchmark) | Catalogue breadth | Price and speed vary by model | https://inworld.ai/resources/best-inference-providers-consumer-ai (commercial guide) |
| Fireworks AI | Fireworks AI | Proprietary service | GPU | not applicable | Fireworks reported ~184 tok/s on Kimi K2.5 (secondary, vendor claim) | Latency focus; ranked ahead overall by one July 2026 analysis | Price increase 1 USD/hr per GPU reported 1 May 2026 | https://aigazine.com/llms/fireworks-ai-achieves-184-tokens-per-second-with-kimi-k25-model--a (secondary) |
| Baseten | Baseten | Proprietary service | GPU | not applicable | not found | Dedicated enterprise deployments; $300M Series E at $5B (Jan 2026, per secondary) | Premium positioning | https://inworld.ai/resources/best-inference-providers-consumer-ai (commercial guide) |
| DeepInfra | DeepInfra | Proprietary service | GPU | not applicable | not found | Low-cost OpenAI-compatible API for 150+ open models | Price stability and support trade-offs noted | https://dev.to/rishi_kora/deepinfra-vs-together-vs-fireworks-vs-groq-inference-platform-pick-1mg6 (secondary) |

### 1.7 Video and image generation serving

| Engine | Owner | Licence | Hardware | Latest version and date found | Video models named | Speed numbers | Source |
|---|---|---|---|---|---|---|---|
| vLLM-Omni | vLLM project | Not re-checked on its repo | Per vLLM-Omni docs (not fetched in detail) | v0.22.0 is the most recent release seen (newreleases.io listing; date not shown in snippet). Earlier: v0.20.0 and v0.20.0rc1 | Wan2.1 T2V (1.3B, 14B) and Wan2.2 T2V; Wan2.2-I2V-A14B and FastGen-distilled Wan 2.1 pipelines (v0.20.0); LTX-2 (docs), LTX-2.3 and LTX-2 online FP8/INT8 quantisation (v0.22.0); HunyuanVideo-1.5 text-to-video example, with faster serving for HunyuanVideo 1.5 in v0.22.0 | none found | Serving model: one model per server, started with `vllm serve <model> --omni`. Endpoints `/v1/videos` (async jobs) and `/v1/videos/sync` (returns MP4 bytes). Sources: vLLM-Omni text-to-video docs (search snippet, docs.vllm.ai); newreleases.io v0.20.0 and v0.22.0 pages (search snippets); PyTorch Conference EU 2026 talk slides (LTX-2 serving; talk notes a custom licence for LTX) |
| SGLang Diffusion | LMSYS / SGLang community | Apache 2.0 for SGLang (per repo; not re-checked for the diffusion module) | NVIDIA, AMD, Ascend, Apple Silicon, Moore Threads (per docs) | Docs describe `sglang serve --model-path` and `sglang generate`. Version not checked on its release page | Wan-series, FastWan, Hunyuan (video); Qwen-Image and FLUX (image) per 2025 launch post | Launch post (LMSYS, 7 Nov 2025): 1.2x to 5.9x speedups over the Hugging Face Diffusers baseline (vendor claim; per-model table not read). Cache-DiT and TeaCache caching options. Benchmark tool `sglang.multimodal_gen.benchmarks.bench_serving` for t2v, i2v and ti2v | https://docs.sglang.io/docs/sglang-diffusion/index (search snippet); https://lmsys.org/blog/2025-11-07-sglang-diffusion (launch post, search snippet); https://docs.nvidia.com/dynamo/backends/sg-lang/examples.md (Dynamo video worker with Wan2.1, search snippet) |

Scope note: vLLM-Omni and SGLang Diffusion were checked by search snippets and release pages, not by reading the full docs. No video speed number from either was found. Other engines that serve Wan, LTX or Hunyuan were not searched beyond the Dynamo video worker, which runs SGLang's diffusion path.

### 1.8 Engines I found that were not on the required list

- Text Generation Inference is listed, but is in maintenance mode (see 1.1).
- OpenVINO backend in llama.cpp (preview, 2026.1): Intel-side integration, not a separate engine.
- Lemonade (AMD) and LM Studio's headless llmster daemon: both covered above.
- vllm-mlx (arXiv 2601.19139, January 2026): a native MLX serving framework for Apple Silicon. Academic preprint; no 2026 throughput table was read.
- Apple Core AI (announced at WWDC 2026, per a community benchmark repo): not verified beyond that one reference.
- Strata repos with the same name: JiuYue0820/Strata (Trendshift listing, MIT, OpenAI- and Anthropic-compatible local API), ro99/strata (a separate C++20/CUDA engine for models whose weights exceed VRAM, loads Safetensors directly). These are not the Niko1221 project in 1.4.
- sockless-coding/llm-router: a third-party router that lists Strata as a supported engine (2026.10.0 release, secondary).

---

## 2. Rankings by category

Each pick is a judgement from the sources above. The reason is given. Where the basis is weak, it is said.

1. **Fastest single-user decode on consumer GPUs:** No engine has a controlled, same-hardware consumer-GPU decode table. The new RTX 5090 decode figures (Table 1.4a: PolyStrata 394-480 tok/s on some models, Maya 30+ tok/s on GLM-5.3-Flash, MegaCapybara 540 tok/s on Qwen3.8-27B) are for different models, quants and settings, and they are self-reported. They cannot be ranked against each other or against llama.cpp. Pick: not decided by the evidence for consumer NVIDIA GPUs (changed in review: no llama.cpp decode figure appears in this report, so naming it was unsupported); MLX for Apple Silicon. Basis: weak; numbers are not comparable.
2. **Highest multi-user throughput:** vLLM and SGLang are the datacenter defaults. NVIDIA's Dynamo sits above them for cluster-scale disaggregation. Two consumer-side multi-stream figures now exist (self-reported, not comparable): MegaCapybara 2,782 tok/s aggregate at 12 agents on one RTX 5090 (Qwen3.8-27B, table 2), and Maya 184.2 tok/s at `--parallel 4` on 8x RTX 5090 (DeepSeek-V4.1-Flash, 512K). Pick: vLLM (broadest deployed base), with Dynamo or llm-d for multi-node. Basis: mostly vendor-reported.
3. **Biggest context per GPU:** Still no like-for-like table. Single RTX 5090 at 256K context has two community or secondary data points: Gemma 4 31B at 256K with a TurboQuant KV cache (about 900 tok/s prefill at 262K, about 61.5 tok/s generation), and Qwen3.5 35B MXFP4 at 256K (about 2,004 tok/s prefill, about 97 tok/s generation, Hardware Corner). Engine is not named in either. A vLLM Qwen3-Coder sweep on one RTX 5090 worked up to 122,880 tokens and ran out of memory at 131,072 (community). Maya's 512K run uses 8 GPUs and its 1M run uses 2x H100; MegaCapybara's 1M context appears only in its repo description. Pick: not decided by the evidence.
4. **Widest model support:** vLLM. Basis: its breadth of model and hardware plugins in the release notes; no model count from a primary source this session.
5. **Best CPU and RAM offload:** For MoE models, KTransformers (expert offload, hot on GPU, cold on CPU; authors' claims). Pass 2 adds three engines that tier experts or weights across GPU, RAM and SSD: Strata (weights not in memory read from SSD), PolyStrata (same family), Maya (VRAM, RAM and NVMe tiers; very large models on consumer hardware) and FreeToken (CPU-GPU co-execution with an LRU expert cache). Basis: each project's own page; none independently benchmarked. llama.cpp remains the general CPU and GGUF offload.
6. **Best control and tuning:** SGLang and TensorRT-LLM for low-level scheduling and kernels; llama.cpp for the widest per-flag control on local hardware. Basis: general knowledge plus the repos listed; no source weighs these against each other.
7. **Best vision and multimodal:** vLLM, which published Qwen3-VL results in MLPerf v6.0 via Red Hat (vendor-reported). Basis: one vendor result. Strata's and MegaCapybara's image-input claims are not evaluated.
8. **Video generation support:** Now found. **vLLM-Omni** has the broadest documented list of video models in one serving API (Wan2.1 and Wan2.2, LTX-2 and LTX-2.3, HunyuanVideo-1.5) with async and sync endpoints. **SGLang Diffusion** serves Wan-series, FastWan and Hunyuan with an OpenAI-compatible server and a caching stack, and NVIDIA Dynamo documents a Wan2.1 video worker on top of it. Basis: docs and release pages (not fetched in full); no video speed numbers found, so the pick is by model coverage only.
9. **Easiest to run:** Ollama (install and model pull) and LM Studio (GUI and headless server). Pass 2 adds Strata, PolyStrata and FreeToken, which all claim one-click install for very large MoE models. Basis: product descriptions and project pages; no usability study read.

---

## 3. Independent benchmarks: what they show

- **InferenceX (formerly InferenceMAX, SemiAnalysis).** Continuous open benchmark. Renamed with v2 on 16 Feb 2026. Covers NVIDIA H100, H200, B200, B300, GB200, GB300 and AMD MI300X, MI325X, MI355X. The official repository and dashboard are the only official results.
  - **Pass 2 check:** the live site at inferencex.semianalysis.com renders navigation, headings and cards that link to result pages, but in the fetched view it shows no tok/s or cost figures. The one entry with stated settings is "OpenAI Jalapeño, DeepSeek R1", at 8K/1K sequence lengths and FP4, with no concurrency given. Other featured entries include Huawei Ascend 950PR (microbenchmarks), TPU Kimi K3 (2.8T), Vera Rubin NVL72 GLM 5.3 (744B), MiniMax M3.1 Flash, DeepSeek V4.1 Flash 552B and Muse Spark Open 816B. Result pages were not opened, so no numbers are reported from InferenceX.
  - One secondary analysis reports AMD performs well on single optimisations but poorly when disaggregated prefill, WideEP and FP4 are combined.
  - Source: https://inferencex.semianalysis.com/ (fetched); https://github.com/SemiAnalysisAI/InferenceX (repo).
- **MLPerf Inference v6.0 (MLCommons, released 1 Apr 2026).** Added GPT-OSS 120B as a new open-weight LLM benchmark and an expanded DeepSeek-R1 benchmark with an interactive scenario that permits speculative decoding. The page fetched in pass 1 gave no throughput figures for these, and no hardware, quantisation or concurrency detail. Vendor results (NVIDIA, AMD, Red Hat, CoreWeave, Nebius, Lambda) are on the official visualizer, which was not opened. Source: https://mlcommons.org/2026/04/mlperf-inference-v6-0-results/ (fetched); https://mlcommons.org/visualizer.
- **Artificial Analysis.** Pass 2 check: https://artificialanalysis.ai/leaderboards/providers renders. It is a table of over 500 AI model endpoints, with Intelligence Index, cost per task, time per task, first-answer latency, error rate, context window and licence. **The fetched text shows no output tok/s column and no date.** Top rows by Intelligence Index in the fetched text: Google "Gemini 4 Carbon (high)" 60 (29.1 min per task); Anthropic, Amazon Bedrock, Google and Microsoft Azure rows for "Claude Opus 5.5 (max)" 59 (24.5 to 26.7 min per task). These are shown as data; no independent check was made of these model names. The Cerebras 1,705.8 tok/s figure in Section 1.5 therefore remains secondary, not confirmed on AA.
  - Source: https://artificialanalysis.ai/leaderboards/providers (fetched).

What the independent sources actually show: hosted, wafer-scale or LPU providers lead on per-request output speed for a given open model, according to secondary citations of AA. Datacenter GPU serving leads on throughput per dollar at scale. Per-engine rankings among vLLM, SGLang and TensorRT-LLM change with configuration, and the 2026 head-to-heads found are secondary and unverified. Consumer MoE engines (Strata family, Maya, FreeToken, MegaCapybara) have no independent benchmark in the sources found.

---

## 4. Techniques worth adopting

| Technique | Where it is implemented (per sources) | Engine licence | Notes |
|---|---|---|---|
| Prefill-decode disaggregation | llm-d; NVIDIA Dynamo; MindIE Motor; vLLM and SGLang variants | llm-d (licence not checked); Dynamo (reported Apache 2.0, unconfirmed); MindIE (mixed) | InferenceX v2 notes AMD underperforms when combined with WideEP and FP4 |
| Speculative decoding, EAGLE-3 | SGLang; vLLM; OpenVINO 2026.3 (tree-mask PagedAttention for EAGLE-3) | Varies by engine | EAGLE-3 is the baseline DFlash compares to |
| Block-diffusion drafter (DFlash) | Method from ICML 2026 paper. Used by MegaCapybara (DFlash2, self-reported) and Project Maya (DFlash2 drafter, CC BY-NC-ND 4.0) | Paper CC BY 4.0; Maya's drafter non-commercial | Authors' claim: over 6x lossless, up to 2.5x over EAGLE-3 |
| Multi-token prediction | llama.cpp beta (June 2026, secondary); MLX MTP | llama.cpp MIT; MLX MIT (not re-checked) | Community 1.5-2x claim; not verified |
| Expert offload for MoE (hot on GPU, cold on CPU or SSD) | KTransformers (kt-kernel); Strata and PolyStrata (SSD reads for weights beyond memory); Project Maya (VRAM, RAM, NVMe tiers); FreeToken (global LRU expert cache with runtime VRAM reallocation) | KTransformers Apache-2.0 (third-party write-up); Strata MIT; PolyStrata MIT; Maya MIT (model licences vary); FreeToken Apache 2.0 | Authors' claims: KTransformers 1.25-4.09x decode; Maya quality 97.7-99.2% of FP8 zero-shot for GLM (self-reported) |
| KV-cache tiering and adaptive compression | OpenVINO 2026.3 (Adaptive R-KV); vLLM and SGLang prefix caching (RadixAttention in SGLang); Gemma 4 256K run used TurboQuant KV (community) | OpenVINO Apache 2.0 (not re-checked) | Not compared across engines in sources found |
| Attention kernels (MLA, cascade, paged) | FlashInfer (used by SGLang, vLLM and others) | Apache 2.0 (per listing) | ROCm port lacks MLA and cascade in its 26.02 docs |
| Custom kernel DSL for FP8, FP4 and Blackwell GEMM | ThunderKittens 2.0 (HazyResearch) | Not re-checked (open source) | Authors' claim of matching or beating cuBLAS on B200 |
| Low-bit weight quantisation for local GPUs | ExLlamaV3 (EXL3, QTIP-based); llama.cpp GGUF quants; Maya quants | ExLlamaV3 not re-checked; llama.cpp MIT; Maya per model | Quality claims depend on the quant and model |
| Intel NPU LLM compile and on-device path | OpenVINO 2026.0 | Apache 2.0 (not re-checked) | |
| Compile-ahead LLM graphs on accelerators | AWS Neuron (pre-compile step); JetStream on TPU | Neuron SDK terms; JetStream Apache 2.0 (not re-checked) | Trade-off: first compile is slow |
| Diffusion caching for video (Cache-DiT, TeaCache) | SGLang Diffusion | SGLang Apache 2.0 (not re-checked for diffusion module) | Launch post claim: 1.2x to 5.9x over Diffusers baseline (vendor) |

---

## 5. Searched for but not found or not verified

- mStrata: searched by public name in pass 2; no engine of that name found. Not guessed.
- Strata repos: three different projects share the name. Only the Niko1221 project (MIT, v0.2.9 per download names) was fetched. JiuYue0820/Strata and ro99/strata were not fetched.
- Release tags and dates for Strata, PolyStrata, FreeToken, Project Maya and MegaCapybara: not found (Releases empty or undated on the pages).
- Speed numbers from FreeToken: none on the page. Its only figure (225.3 vs 239.6 tok/s) is from a secondary review, model and quant not confirmed.
- Concurrency for most Strata, PolyStrata and Maya rows: not stated.
- Context-per-GPU: a single-engine, single-RTX-5090, 256K benchmark with a stated engine: not found.
- Video speed numbers for vLLM-Omni or SGLang Diffusion: not found.
- Full vLLM-Omni and SGLang Diffusion model lists beyond those named in docs snippets: not read in full.
- InferenceX result figures: not shown on the fetched page.
- Artificial Analysis output tok/s: not on the fetched page.
- MLPerf Inference v6.0 LLM throughput values: not on the fetched page; the visualizer was not opened.
- Current status of LMDeploy, DeepSpeed-MII, Triton, Ray Serve LLM, NVIDIA NIM, KoboldCpp, Jan, LocalAI, ONNX Runtime, IREE, ExecuTorch, MNN, SambaNova: no 2026 source read.
- Independent Trainium 3 vs H200 or B200 benchmark: none found (a July 2026 comparison said none existed).
- Etched Sohu independent benchmark and shipping confirmation: not found.
- Groq and Cerebras primary pricing and speed pages: not read.
- llama.cpp official benchmark table for generation speed: not found.
- Independent benchmark of any consumer MoE engine in Section 1.4 (Strata, PolyStrata, FreeToken, Maya, MegaCapybara): not found.
- SGLang 2026 independent throughput table: not found.
- DeepSeek-R1 MLPerf interactive results: not found.

---

## 6. Searched and found to be unreliable or contradictory

- Ollama version numbers: pass 1 secondary sites gave 0.30.8, 0.32.0 and 0.32.6. The GitHub releases page shows v0.40.14 (Latest) and v0.40.15 (pre-release). The primary page is used; the secondary numbers are discarded.
- SGLang: pass 1 listing gave v0.5.14 (26 June). The GitHub page shows v0.5.23 (02 Nov). The primary page is used.
- llama.cpp: the GitHub page labels v0.9.0 as Latest (04 Nov 13:08), but later b-builds (b12119 at 22:34 the same day) exist. The label and the timestamps disagree, so both are reported.
- Strata version: secondary figures (v0.1.39, v0.1.44.1) conflict with the page's v0.2.9. The page is used.
- PolyStrata licence: one secondary comparison said paid; the page says open source and free (MIT). The page is used.
- PolyStrata version: secondary sources and the page name different versions (v0.1.45-poly.1 vs 0.1.45-poly.7, undated). Not resolved.
- Project Maya: a secondary source named v1.1.28 (26 Oct 2026); the page cites benchmark rows up to v1.1.51 without labelling a latest. Not resolved.
- Project Maya lineage: a MindStudio article says Maya is a fork of Strata, a fork of llama.cpp. The Maya page does not say this. Unverified.
- FreeToken origin: a betterstack secondary attributes the paper arXiv:2608.16157 to researchers at UC Berkeley and UT Austin. The paper was not checked. Unverified.
- MegaCapybara speed claims: self-reported. The page gives 500 vs 2,800 vs 2,000 tok/s for one versus many agents in different places, and two different 8-agent numbers for the same Tiny model. Star count: 57 on the page vs 50 in a pass-1 listing.
- MegaCapybara model name: the page's tables use Qwen3.8-27B. No primary model page for that name was read, so it stays unconfirmed.
- Dynamo v1.2.1 date: from a third-party page only.
- TensorRT-LLM: NGC and PyPI disagree on the latest version.
- MAX 20-50% over vLLM and SGLang: single aggregator, discounted.
- Etched 500,000 tok/s: vendor claim restated by a review; no batch size stated.
- Groq and Cerebras competitor-page numbers: vendor-adjacent, conflicting.
- Cerebras on gpt-oss-120B: 1,705.8 tok/s from secondary sites (July 2026); AA provider page snippets show about 1,694-1,900 t/s depending on crawl and variant. The AA leaderboard page fetched in pass 2 shows no output tok/s column.
- LM Studio Gemma 3 1B 237 vs 149 tok/s: community, method not stated.
- Hugging Face TGI "archived": blog claim, not confirmed from a primary source.
- Gemma 4 31B on one RTX 5090 at 256K: Reddit reports about 61.5 tok/s generation; Hardware Corner reports about 43 tok/s at 128K. The two are not the same context or setup and are not reconciled.

---

## 7. Notes on the sources read

- Prompt-injection check, pass 1: no fetched or searched page contained instructions aimed at this research. One fetched page (the vLLM releases page) lists a version with a "structured-decisions" endpoint in its highlights. That is product text, not an instruction, and it is not used here.
- Prompt-injection check, pass 2: no fetched page contained instructions aimed at this research. Several project pages carry marketing copy (for example "Free, open source, and yours to run" on Strata; "blistering interactive speeds" on FreeToken). These were read as data and their numbers were only used where a model, quant and setup were stated.
- A harness note attached to a read of this file referred to an AGENTS.md file. It was not acted on and is not part of the research.
- Pass 2 sources were mostly GitHub project pages (primary for each project's own claims), plus secondary blogs and directories. Each project-page claim is labelled self-reported.

---

## 8. Source list (primary first)

Primary, fetched or read directly:
- https://github.com/vllm-project/vllm/releases
- https://github.com/sgl-project/sglang/releases
- https://github.com/ggml-org/llama.cpp/releases
- https://github.com/ollama/ollama/releases
- https://github.com/Niko1221/Strata
- https://github.com/VecSzn/PolyStrata
- https://github.com/FlashML-org/FreeToken
- https://github.com/mw00/project-maya
- https://github.com/perkel666/MegaCapybara
- https://inferencex.semianalysis.com/
- https://artificialanalysis.ai/leaderboards/providers
- https://mlcommons.org/2026/04/mlperf-inference-v6-0-results/
- https://nvidianews.nvidia.com/news/dynamo-1-0
- https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2
- https://huggingface.co/docs/text-generation-inference/en/index.md
- https://github.com/SemiAnalysisAI/InferenceX
- https://arxiv.org/html/2602.06036
- https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/
- https://awsdocs-neuron.readthedocs-hosted.com/en/latest/_sources/release-notes/components/vllm-neuron.rst
- https://docs.openvino.ai/nightly/about-openvino/release-notes-openvino.html
- https://catalog.ngc.nvidia.com/orgs/nvidia/tensorrt-llm/containers/release/1.4.0rc3.dev202610300406
- https://www.cncf.io/blog/2026/03/24/welcome-llm-d-to-the-cncf-evolving-kubernetes-into-sota-ai-infrastructure/
- https://github.com/llm-d/llm-d
- https://github.com/turboderp-org/exllamav3
- https://www.phoronix.com/news/Lemonade-11.9-ROCm-HRX
- https://www.hiascend.com/document/detail/en/mindie/230/index/index.html
- https://cloud.google.com/tpu/docs/tutorials/LLM/jetstream-maxtext-inference-v6e
- https://arxiv.org/abs/2601.19139v1
- https://docs.sglang.io/docs/sglang-diffusion/index (search snippet)
- https://lmsys.org/blog/2025-11-07-sglang-diffusion (search snippet)
- https://docs.nvidia.com/dynamo/backends/sg-lang/examples.md (search snippet)
- https://newreleases.io/project/github/vllm-project/vllm-omni/release/v0.22.0 (search snippet)
- https://newreleases.io/project/github/vllm-project/vllm-omni/release/v0.20.0 (search snippet)

Secondary (used for context or for numbers flagged as secondary above): all other URLs cited in the tables.

---

## 9. Follow-up pass (2026-11-04): what was searched

Pass 2 was a correction. The earlier exclusion of Strata, PolyStrata, FreeToken and Project Maya on privacy grounds was wrong: these are public project names, and they are now searched and fetched by public name. Results are in Section 1.4 and Table 1.4a. mStrata was searched; no engine of that name was found.

Pass 2 also covered: vLLM-Omni and SGLang Diffusion (Section 1.7), context-per-GPU evidence (Section 2, item 3), the MegaCapybara repository (fetched), the llama.cpp, Ollama and SGLang release pages (fetched), and the InferenceX and Artificial Analysis pages (fetched).

Pass 2 count: 9 WebSearch and 10 WebFetch, which is above the 12 to 15 requested.

---

## 10. Top pick per category (one line each)

- Fastest single-user decode, consumer NVIDIA: not decided by the evidence (changed in review; see Section 2, item 1).
- Fastest single-user decode, Apple Silicon: MLX (academic 2025 and community tests).
- Highest multi-user throughput, deployed base: vLLM; multi-node: NVIDIA Dynamo or llm-d. Consumer multi-stream figures (MegaCapybara 2,782 aggregate at 12 agents; Maya 184.2 at parallel 4 on 8 GPUs) are self-reported and not comparable.
- Biggest context per GPU: not decided by the evidence. Single RTX 5090 at 256K has community and secondary data (Gemma 4 31B; Qwen3.5 35B) but no named-engine like-for-like table.
- Widest model support: vLLM.
- Best CPU and RAM offload for MoE: KTransformers (authors' claims); Maya, Strata and PolyStrata are the consumer-scale alternatives (self-reported).
- Best control and tuning: SGLang or TensorRT-LLM (NVIDIA-only); llama.cpp for local flags.
- Best vision and multimodal: vLLM (vendor-reported MLPerf v6.0).
- Video generation support: vLLM-Omni (broadest documented video-model list in one API: Wan, LTX-2, HunyuanVideo-1.5) and SGLang Diffusion (Wan, FastWan, Hunyuan). No video speed numbers found.
- Easiest to run: Ollama or LM Studio; Strata, PolyStrata and FreeToken also claim one-click install for MoE models.
- Fastest hosted output speed: Cerebras, about 1,700-1,900 tok/s on gpt-oss-120B (Artificial Analysis provider page snippets; varies by crawl and variant).

---

## 11. Could not verify

- mStrata: no engine found.
- Release tags and dates for Strata, PolyStrata, FreeToken, Project Maya and MegaCapybara: not found on their pages.
- Version numbers marked "secondary" or "unverified" in Section 1.
- Every speed number in Table 1.4a is self-reported by its project. None is independently benchmarked.
- Concurrency for most Table 1.4a rows: not stated by the source.
- Video speed numbers for vLLM-Omni and SGLang Diffusion: not found.
- InferenceX result figures and Artificial Analysis output tok/s: not on the pages fetched.
- MLPerf LLM throughput values: not on the page fetched.
- Licences marked "not re-checked" in the tables reflect common knowledge or a secondary listing, not a fetched licence page.
