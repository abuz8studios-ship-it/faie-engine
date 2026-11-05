# Group C: Compiler stacks, runtimes, kernel libraries and speed methods

Date: 2026-11-04. Researcher: Haiku 5.5 subagent (group C of the atlas).
Built on E:\ABU\FAIE2\research\TOP_INFERENCE_ENGINES_2026-11-04.md (read first; its Section 1.3, 1.4 and 4 overlap with this group and were re-checked where a primary page was reachable).

Search and fetch count for this file: 15 WebSearch and 18 WebFetch, 33 in total (budget about 40).

Conventions:
- "Not found" means no usable source in this pass. It does not mean the thing is absent.
- Speed numbers are as published by the named publisher. None is independently measured here. Numbers across rows are not comparable and are not ranked.
- Where the earlier report and this pass disagree, this pass's primary-page reading is used and the earlier value is named.
- Page text that addressed a reader (a "coding agents" directive on the LiteRT page) was ignored and is noted here only.

---

## Part 1: Master table

| Engine | Kind (engine/orchestrator/kernels/method/hardware/hosted) | Owner | Licence | Source public? | Windows native? (yes/no/WSL only/not found) | Hardware | Core language | Latest version and date | Model coverage | Max concurrency shown | Best published speed (value, model, quant, hardware, concurrency) | Evidence (independent/vendor/community/none) | Cheat code in 12 words or fewer | Biggest weakness | Source URL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mojo and Modular MAX | engine | Modular (Qualcomm acquisition completed 29 Jul 2026, per secondary coverage in earlier report) | Apache 2.0 with LLVM exceptions for Mojo; separate MAX license for parts of MAX (repo page) | Yes (repo public; "actively open-sourcing more") | not found | NVIDIA GPUs stated as target; other accelerators claimed, not listed | Mojo, Python, Bazel; Rust component (inferred from directories) | Repo releases empty. Mojo 1.0 and 1.2 dates from secondary sources only (not verified) | Qwen3.5-0.8B in usage example; no list | not found | not found | none (no benchmark on the page) | One language for kernels and serving across accelerators | No verified numbers; ownership change; licence split | https://github.com/modular/modular |
| ONNX Runtime | engine | Microsoft | not found on fetched page (earlier pass: MIT per repo, not re-checked) | Yes | not found on fetched page | CPU, CUDA, DirectML and others (execution providers not listed on page) | C++ core, Python and C# bindings | v1.31.1, marked Latest, "26 Oct" (year not shown) | Generative models via ONNX Runtime GenAI | batch 1 (Microsoft ISE test) | 137.6 tok/s, model not captured in read, quant not stated, Windows RAG setup, batch 1, prompt 16 tokens, Microsoft ISE (May 2025); llama.cpp 109.5 and Optimum 108.3 on same setup | vendor (Microsoft devblog) | Mature ONNX graph plus GenAI loop for portable local LLMs | Few 2026 LLM numbers; LLM path thinner than llama.cpp | https://github.com/microsoft/onnxruntime/releases |
| OpenVINO | engine | Intel | Apache 2.0 (repo page) | Yes | not found on fetched page | Intel CPU (x86, ARM), Intel integrated and discrete GPU, Intel NPU | C++ and Python | 2026.3 (release notes 4 Aug 2026, per earlier report's nightly docs source); repo page shows no release | LLMs, VLMs, Whisper; vLLM and LLMWare integrations | not found | not found (no tok/s on page) | none found | One runtime across Intel CPU, GPU and NPU | No published tok/s found; Intel-only hardware | https://github.com/openvinotoolkit/openvino |
| IREE | engine (compiler and runtime) | Google and OpenXLA community | Apache 2.0 with LLVM exceptions (repo page) | Yes | not found (nightly workflows listed for Linux arm64 and macOS arm64 only) | Multi-target; topics list cuda, rocm, spirv, vulkan | C++ and MLIR | not found (Releases empty on page) | ML models lowered via MLIR; LLM examples not read | not found | not found | none | MLIR compiler: one IR lowering to CUDA, ROCm, Vulkan | No release or Windows statement on page; LLM speed not found | https://github.com/iree-org/iree |
| TensorRT | engine (SDK) | NVIDIA | Proprietary SDK (per NVIDIA; not re-checked in this pass) | No (closed SDK) | not found in this pass | NVIDIA GPUs (Hopper, Blackwell) | C++ and Python | 11.4.0 listed as Latest in NVIDIA docs index (10.x line superseded); TensorRT-LLM handled in group A | Via TensorRT-LLM and ONNX models | not found | not found in this pass (see TensorRT-LLM row in earlier report) | vendor | Compiled NVIDIA engines with FP8 and NVFP4 fusions | Closed; NVIDIA-only; rebuild per GPU | https://docs.nvidia.com/deeplearning/tensorrt/latest/genindex.html |
| XLA (OpenXLA) | engine | Google with AMD, Intel, NVIDIA, AWS (ecosystem per 2026 draft) | not found in this pass | Yes (OpenXLA project) | not found | TPU, GPU, CPU via PJRT and LLVM backends | C++ and Python (JAX and PyTorch/XLA front ends) | not found (no 2026 release notes read) | JAX and PyTorch/XLA models | not found | not found; 2026 study is a proposal with no results | none | StableHLO plus PJRT: one compiler across many chips | No 2026 LLM inference benchmark found | not found (no primary page fetched in this pass; 2026 draft paper seen in search only) |
| ExecuTorch | engine | Meta and PyTorch | BSD-3-Clause (repo page) | Yes | yes (CPU wheel for Windows x86-64; XNNPACK and OpenVINO backends on Windows; CUDA and Vulkan desktop experimental) | CPU (XNNPACK), Core ML, Vulkan, Qualcomm, MediaTek, Arm, Intel via OpenVINO, CUDA (experimental) | C++ runtime, Python export | not found (link only) | Local LLMs with quantized text models, multimodal runners | not found | not found (no tok/s on page) | none | One PyTorch export to phones, browsers and MCUs | No published LLM tok/s found; desktop GPU path experimental | https://github.com/pytorch/executorch |
| MNN | engine | Alibaba | Apache 2.0 (repo page) | Yes | not found (Windows not named on page; x86/x64 CPU and GPU backends listed) | CPU (x86, ARMv8, ARMv9 SME2, RISC-V), OpenCL, Vulkan, Metal, CUDA, NPUs (CoreML, Hexagon, QNN) | C++ | v3.6.1 released 2026-07-22 (News section) | Qwen, Baichuan, Zhipu, Llama; Qwen3.5 and Qwen3-VL news items | not found | 350 tok/s decode, MNN-Pocket-0.3B, INT4 W4A16 QAT, iPhone 18 Pro, 32K context, "in tests" (concurrency not stated; publisher Alibaba MNN) | vendor | Mobile-first INT4 LLM runtime across CPU and NPUs | Windows not named; one tok/s figure only | https://github.com/alibaba/MNN |
| NCNN | engine | Tencent | BSD 3-Clause (repo page) | Yes | yes (Windows x64 builds for Visual Studio 2015 to 2026 and MinGW-w64) | CPU (ARM, x86, RISC-V, LoongArch), Vulkan GPU, Jetson, Raspberry Pi | C++ | not found (download tag 20261020; no release date on page) | Vision and general networks; LLM only via community ncnn_llm | not found | not found | none | Zero-dependency C++ inference with Vulkan on any OS | No official LLM support statement; LLM speed not found | https://github.com/Tencent/ncnn |
| LiteRT | engine | Google | Apache-2.0 (repo page) | Yes | yes (Windows x86_64 CPU, WebGPU, Intel NPU; nightly wheel workflow) | CPU; OpenCL, OpenGL, Metal, WebGPU GPU; Android NPUs; Intel NPU | C++ and Python | not found (6 to 8 week stable cadence stated) | Quantized LLMs via LiteRT-LM; diffusion models | not found | not found (no tok/s on page) | none | TFLite successor with WebGPU and NPU delegates | No published LLM speed on page; LLM path lives in LiteRT-LM | https://github.com/google-ai-edge/LiteRT |
| MLC-LLM | engine | MLC AI | Apache-2.0 (repo page) | Yes | yes per support table row "Linux / Win" (Vulkan, ROCm, CUDA); no separate Windows statement | CUDA, Vulkan, ROCm, Metal, WebGPU/WASM, OpenCL (Adreno and Mali) | Python and C++; compiler stack (TVM lineage, not stated outright) | not found (Releases empty) | LLMs via MLCEngine with OpenAI-compatible API | not found | not found | none | Compile once, run on CUDA, Metal, Vulkan and WebGPU | No tok/s on page; no independent numbers | https://github.com/mlc-ai/mlc-llm |
| tinygrad | engine | tiny corp | MIT (repo page) | Yes | not found | OpenCL, CPU, Metal, CUDA, AMD, NV, QCOM, WebGPU | Python | not found (Releases empty) | Generic DL models; LLM support not stated | not found | not found (only a MNIST example time, no hardware given) | none | Tiny stack: about 25 low-level ops per new accelerator | No LLM or throughput benchmark on page | https://github.com/tinygrad/tinygrad |
| ZML | engine | ZML | Apache-2.0 (repo page) | Yes | not found (install docs cover macOS and Linux only) | NVIDIA CUDA, AMD ROCm, Intel oneAPI, Google TPU, AWS Trainium and Inferentia 2, CPU | Zig, Bazel, MLIR | not found (Releases empty) | Llama 3.1 and 3.2, Qwen 3.5, LFM 2.5 (LLM example) | not found | not found (benchmark directory exists; no results) | none | Zig and Bazel compile LLMs to CUDA, TPU and Trainium | No Windows; no benchmark numbers | https://github.com/zml/zml |
| Candle | engine | Hugging Face | Apache-2.0 and MIT (repo page) | Yes | not found (Windows troubleshooting present; no support statement) | CPU (MKL, Accelerate), CUDA with NCCL, WASM; Metal kernels folder present | Rust | not found (Releases empty) | LLaMA 1 to 3, Mistral, Mixtral, Gemma, Phi, Qwen3 MoE, Yi, StarCoder, Mamba, RWKV; GGUF llama.cpp quant types | not found | not found | none | Rust ML with llama.cpp GGUF quants and CUDA | No tok/s found; Windows not stated | https://github.com/huggingface/candle |
| Burn | engine | tracel-ai | MIT or Apache-2.0 (repo page) | Yes | not found (page says most backends support all OSes) | CUDA, ROCm, Metal, Vulkan, WebGPU (CubeCL), CPU, Flex (no_std and Wasm) | Rust | 0.22 referenced; date not found | Generic DL models; no LLM claim on page | not found | not found (burn-bench referenced, no results) | none | Rust framework: one model across CUDA, WGPU and Metal | LibTorch removed in 0.22.0; no inference benchmark | https://github.com/tracel-ai/burn |
| ThunderKittens | kernels | Stanford HazyResearch | Open source per repo (not re-checked) | Yes | not found | NVIDIA Hopper and Blackwell | C++ (tile primitives) | ThunderKittens 2.0 post, 19 Feb 2026 | Kernel library, not a model engine | not found | BF16, MXFP8 and NVFP4 GEMM "surpass or match" cuBLAS on B200 (authors' claim; no table seen in read) | vendor (academic authors) | Tile primitives: custom GPU kernels that match cuBLAS | Kernel library only; claim not tabulated in read | https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2 |
| FlashInfer | kernels | FlashInfer project (community; AMD port) | Apache 2.0 (per listing; not re-checked) | Yes | not found | NVIDIA; partial AMD ROCm port (lacks MLA and cascade per AMD 26.02 docs) | CUDA, Python | flashinfer-python 0.6.9 (third-party mirror, date approximate); Blackwell from v0.4.0 (8 Oct 2025) | Attention for SGLang, vLLM and others (decode, prefill, MLA, cascade) | not found | not found | none | Attention kernels that SGLang and vLLM call | ROCm port partial; kernel not engine | https://rocm.docs.amd.com/projects/flashinfer/en/latest/what-is-flashinfer.html |
| FlashAttention (2, 3, 4) | kernels | Dao-AILab (Tri Dao) | BSD-3-Clause (repo page) | Yes | not found as supported; "might work for Windows starting v2.3.2", compile needs more testing | NVIDIA Ampere, Ada, Hopper (FA2); Hopper (FA3, beta); Hopper and Blackwell (FA4); AMD MI200 to MI355X via Composable Kernel or Triton | CUDA, Python | not found (Releases empty) | Attention for transformers generally | not found | FA2 training 3 to 5x over HF baseline, up to 225 TFLOPs/s per A100 (GPT model, dtype not stated; authors' figure, chart not read) | vendor (authors) | Exact attention by tiling; memory cut 10x at 2K tokens | Linux-first; numbers mostly in charts | https://github.com/Dao-AILab/flash-attention |
| cuBLAS (and cuBLAS kernels) | kernels | NVIDIA | Proprietary (per NVIDIA; not re-checked in this pass) | No (closed library; CUTLASS is open) | not found in this pass | NVIDIA GPUs | C and CUDA | cuBLAS 13.4.1 (April 2026) per NVIDIA archive listing; cuBLASMp v0.10.0 (13 Jul 2026) | Any GEMM via framework calls | not found | not found (no FP4 numbers retrieved) | none | The default GEMM every framework calls on NVIDIA | Closed; FP4 numbers not retrieved | https://developer.nvidia.com/cublas-archive |
| DFlash (and DFlash2) | method | Jian Chen, Yesheng Liang, Zhijian Liu (paper); z-lab (code) | Paper CC BY 4.0; code licence not re-checked | Code and Qwen3 drafter weights published (per project summary) | not found (method is hardware-agnostic) | Any GPU stack with draft-model support; SGLang serving | Python | ICML 2026 (PMLR v306); arXiv 2602.06036 (Feb 2026) | Qwen3-class targets in paper; DFlash2 named only in MegaCapybara and Project Maya pages | 1 to 12 agents (MegaCapybara, self-reported for DFlash2) | Over 6x lossless and up to 2.5x over EAGLE-3 (authors' paper, model per paper; DFlash2 not in public search) | vendor (authors); DFlash2 self-reported in two repos | Small block-diffusion drafter proposes a whole block per pass | DFlash2 has no public paper found; paper numbers not independently checked | https://arxiv.org/abs/2602.06036 |
| DSpark | method | DeepSeek with Peking University (per secondary); authors Xin Cheng and 32 co-authors | not found (repo DeepSpec: MIT per secondary) | Paper public; DeepSpec repo per secondary | not found | DeepSeek-V4 serving on production hardware (not stated in abstract) | Python (vLLM integration per secondary) | arXiv 2607.05147 submitted 6 Jul 2026 | DeepSeek-V4-Pro and V4-Flash (per secondary HF listing) | "High-concurrency serving"; number not stated | Per-user generation speed +60% to +85% vs MTP-1 at matched throughput (paper abstract; hardware and quant not stated) | vendor (authors; deployed by DeepSeek per abstract) | Parallel draft plus sequential head; verify only what survives | Baseline MTP-1, not no-speculation; hardware not stated | https://arxiv.org/abs/2607.05147 |
| EAGLE-3 | method | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (academic) | not found in this pass (repo SafeAILab/EAGLE) | Yes (code at github.com/SafeAILab/EAGLE per listing) | not found | GPU serving; SGLang throughput test | Python | NeurIPS 2025 | Several LLM families in paper | batch 64 (SGLang throughput) | Up to 6.5x (headline best case vs baseline; model and hardware per paper, not read); 1.38x throughput at batch 64 in SGLang (paper) | vendor (academic, paper) | Predict tokens directly and fuse multi-layer features | Headline 6.5x is a best case | https://neurips.cc/virtual/2025/poster/119930 |
| MTP (multi-token prediction) | method | DeepSeek (DeepSeek-V3 report) | DeepSeek model licence (not re-checked) | Report public; weights per DeepSeek model card | not found | GPU serving (DeepSeek-V3, 671B MoE) | Python | DeepSeek-V3 Technical Report, arXiv 2412.19437 (Dec 2024); llama.cpp beta (secondary) | DeepSeek-V3 family; GLM-5 reports accept length 2.55 on DeepSeek-V3.2 (private set) | not found | Second-token acceptance 85% to 90%; about 1.8x decode TPS (DeepSeek-V3 report, sec. 5.4.3, hardware not in snippet) | vendor (DeepSeek); community for llama.cpp beta | Extra head predicts next token as a free draft | Acceptance depends on topic; gains per model not comparable | https://arxiv.org/abs/2412.19437 |
| EcoSpec | method | Academic authors (arXiv 2607.12696, "Less Experts, Faster Decoding") | not found | Paper public | not found | Evaluated on large MoE (hardware not found) | Not stated | arXiv 2607.12696 (July 2026; ICML 2026 formatting) | DeepSeek-V3.1 (671B), Qwen3-235B-A22B, GPT-OSS-120B | not found | Up to 1.62x end-to-end decode (paper; baseline, hardware and concurrency not found) | vendor (academic) | Speculate with expert cost counted, not just accept odds | Baseline and hardware not read; numbers unverified | https://arxiv.org/abs/2607.12696 |
| Cluster and top-k sparse attention (UNIQUE, CSAttention, ClusterKV, ClusterAttn) | method | Academic (UNIQUE arXiv 2605.27740; CSAttention arXiv 2604.08584; ClusterKV arXiv 2412.03213; ClusterAttn ACL 2025) | not found in this pass | Papers public | not found | Hardware not found for UNIQUE; ClusterAttn stated on A100-80GB | Python and CUDA (not read) | UNIQUE May 2026; CSAttention Mar 2026 | Speech and text LLMs (UNIQUE, unnamed); not named elsewhere | not found | UNIQUE: up to 11.4x attention kernel vs FlashInfer dense; at least 5.3x end-to-end decode vs vLLM-based dense (model and hardware not found). ClusterAttn: 2.6 to 4.8x throughput, 128K context, A100-80GB (secondary summary) | vendor (academic) | Attend to top-k KV pages scored by mean and std | UNIQUE model and hardware not found; several numbers from secondary summaries | https://arxiv.org/abs/2605.27740 |
| TurboQuant (KV compression) | method | Google Research (Zandieh, Daliri, Hadian, Mirrokni) | not found; no official Google implementation (per one secondary source) | Paper public; unofficial code on PyPI (turboquant-impl) | not found | GPU serving; memory on H100 (secondary) | Python (unofficial) | arXiv 2504.19874 (28 Apr 2025); ICLR 2026 per secondary | KV cache of any transformer (data-oblivious, per abstract) | not found | Abstract: quality neutral at 3.5 bits per channel, marginal loss at 2.5 bits per channel; ~6x memory and 8x attention compute on H100 are secondary figures, not in abstract | vendor (academic); secondary summaries | Random rotation plus QJL correction for KV bits | No official code; memory and speed not in abstract | https://arxiv.org/abs/2504.19874 |
| Disaggregated prefill-decode | method | Academic and industry (DistServe: UCSD and Duke, 2024; Splitwise: Microsoft, 2023) | DistServe licence not re-checked | Papers public | not found | GPU clusters | Not stated | Papers 2023 and 2024; deployed in llm-d, NVIDIA Dynamo and MindIE (earlier report) | Any LLM served across GPU pools | not found | DistServe: up to 4.48x goodput or 10.2x tighter SLO vs SOTA (project blog; hardware in paper) | vendor (academic) | Run prefill and decode on separate GPU pools | KV cache transfer cost between pools | https://hao-ai-lab.github.io/summary/distserve |
| Dynamic SplitFuse | method | Microsoft DeepSpeed (DeepSpeed-FastGen, arXiv 2401.08671) | Apache 2.0 for DeepSpeed-MII (per earlier report, not re-checked) | Paper public | not found | Llama 2 70B, 4 x A100-80GB, TP (per one secondary summary; not confirmed in primary) | Python and CUDA | arXiv 2401.08671 (Jan 2024) | Llama-family and other models in DeepSpeed-MII | many clients (scaling curve in paper) | Up to 2.3x effective throughput, about 2x lower average latency, up to 3.7x lower tail latency vs vLLM (authors' benchmarks) | vendor (authors) | Chunk long prompts; fill each pass to a token budget | Authors' benchmarks; vLLM comparison dated | https://arxiv.org/abs/2401.08671 |
| Expert LRU caching (MoE) | method | Academic (ExpertFlow arXiv 2410.17954; SPICE arXiv 2608.21240; CPU-GPU arXiv 2512.16473; MoEpic; DALI arXiv 2602.03495) | not found in this pass | Papers public | not found | GPU plus CPU or SSD offload | Python and CUDA (not read) | ExpertFlow latest version cited (DAC 26); SPICE Aug 2026 | Qwen1.5-MoE and other large MoE (per paper) | not found | ExpertFlow: 91.96% cache hit, up to 61.15% above LRU (latest version); v1 15.35% to 35.67% over LRU. SPICE: expert loading 73% to 88% of per-layer latency. LRU is the baseline in these papers | vendor (academic) | Track which experts are hot; LRU is the baseline | LRU is a baseline, not the win; numbers differ between versions | https://arxiv.org/abs/2410.17954 |
| Layerwise prefill (closest published work) | method | Academic (LayerKV arXiv 2410.00428; HeadInfer arXiv 2502.12574 ICML; MOM arXiv 2504.12526) | not found | Papers public | not found | RTX 4090 (HeadInfer); GPU and CPU offload | Python and CUDA (not read) | LayerKV Oct 2024 (v3 read); HeadInfer ICML; MOM Apr 2025 | Llama-3-8B (HeadInfer, MOM) | not found | HeadInfer on RTX 4090, Llama-3-8B: 4096K tokens vs 25K standard, 45K layer-wise offload (authors). MOM: Llama-3-8B peak memory 72 GB to 35 GB at 155K tokens | vendor (academic) | Offload KV layer by layer to fit long prefill | The exact phrase "layerwise prefill" not found as a paper title | https://arxiv.org/abs/2410.00428 |

---

## Part 2: Entry sections

### 1. Mojo and Modular MAX

How it works: Mojo is a systems language for kernels; MAX is Modular's serving stack that runs on top of it. The fetched repo shows the code split (Mojo, Python, Bazel) and a MAX licence for parts of the binary distribution.

Super levers:
- Mojo kernels
- MAX serving

Pros: one language for kernels and serving; repo is public and open-sourcing is stated as ongoing.
Cons: no verified benchmark on the page; Windows not found; ownership change to Qualcomm (secondary) and split licence.
Ported or licence: Mojo is Apache 2.0 with LLVM exceptions. Parts of MAX fall under a separate MAX licence, so check each file before reuse.

### 2. ONNX Runtime

How it works: a graph runtime with pluggable execution providers. Its GenAI library adds a token loop for LLMs.

Super levers:
- execution providers
- ONNX Runtime GenAI

Pros: portable graph runtime; Microsoft's May 2025 test gave 137.6 tok/s at batch 1 on a Windows RAG setup, ahead of llama.cpp (109.5) on the same setup.
Cons: that test is one vendor setup, not a model and quant on named hardware in the snippet read; no 2026 LLM figures found.
Ported or licence: MIT per the earlier pass, not re-checked here. Check the LICENSE file before reuse.

### 3. OpenVINO

How it works: Intel's runtime and compiler for CPU, GPU and NPU. The repo says it supports LLMs and VLMs through a GenAI API.

Super levers:
- CPU, GPU and NPU from one API
- GenAI API

Pros: Apache 2.0; NPU path is unique among this group's runtimes.
Cons: no tok/s on the page; hardware is Intel-only.
Ported or licence: Apache 2.0, reusable with notice.

### 4. IREE

How it works: an MLIR-based compiler and runtime that lowers ML models into one IR and targets several backends.

Super levers:
- MLIR lowering
- multi-target codegen

Pros: Apache 2.0 with LLVM exceptions; clean compiler separation.
Cons: no release or Windows statement on the fetched page; no LLM speed found.
Ported or licence: Apache 2.0 with LLVM exceptions. Compiler passes could be studied for kernel fusion.

### 5. TensorRT

How it works: NVIDIA compiles a network into a serialized engine with fused kernels. The 10.x line added LLM build speedups and NVFP4 fusions per NVIDIA docs.

Super levers:
- engine serialization
- NVFP4 fusions (10.13 per docs)

Pros: best-tuned NVIDIA path.
Cons: closed SDK; rebuild per GPU; Windows not verified in this pass.
Ported or licence: proprietary. Do not copy code. Concepts only.

### 6. XLA (OpenXLA)

How it works: a compiler that takes StableHLO into hardware code via PJRT. A 2026 draft study describes an OpenXLA path for LLM inference, but it is a proposal with no results.

Super levers:
- StableHLO
- PJRT

Pros: one compiler path for TPU, GPU and CPU.
Cons: no 2026 LLM benchmark found; licence not checked here.
Ported or licence: Apache 2.0 for OpenXLA per common knowledge, not verified in this pass. Check before reuse.

### 7. ExecuTorch

How it works: PyTorch models are exported and run through backend delegates (XNNPACK, Core ML, Vulkan, Qualcomm, OpenVINO and others).

Super levers:
- delegate backends
- local LLM runners

Pros: BSD-3-Clause; Windows CPU wheel published; LLM building blocks include speculative decoding and an experimental local server.
Cons: no LLM tok/s on the page; desktop GPU paths are experimental.
Ported or licence: BSD-3-Clause, reusable with notice.

### 8. MNN

How it works: a C++ inference engine with CPU, GPU and NPU backends, plus an LLM runtime (MNN-LLM).

Super levers:
- INT4 W4A16 QAT
- Hexagon and QNN NPU backends

Pros: Apache 2.0; mobile and NPU reach; 3.6.1 released 22 Jul 2026.
Cons: Windows not named on the page; one tok/s figure, self-reported.
Ported or licence: Apache 2.0, reusable with notice.

### 9. NCNN

How it works: a dependency-free C++ inference framework with a Vulkan GPU path. LLMs run through community projects, not an official runtime.

Super levers:
- Vulkan GPU
- zero third-party dependencies

Pros: BSD 3-Clause; Windows x64 builds for Visual Studio 2015 to 2026 and MinGW.
Cons: no official LLM statement; no LLM speed found.
Ported or licence: BSD 3-Clause, reusable with notice.

### 10. LiteRT

How it works: the successor to TensorFlow Lite. Accelerator delegates cover CPU, GPU (OpenCL, Metal, WebGPU) and NPUs. LLMs run through LiteRT-LM.

Super levers:
- WebGPU delegate
- LiteRT-LM

Pros: Apache-2.0; Windows CPU, WebGPU and Intel NPU listed.
Cons: no published LLM speed on the page; latest release not found.
Ported or licence: Apache-2.0. Note: the page carried an "AI Coding Directives" block addressed to coding agents. It was ignored and is not part of this research.

### 11. MLC-LLM

How it works: a machine learning compiler and MLCEngine runtime. It compiles models to CUDA, Vulkan, ROCm, Metal, WebGPU and OpenCL, with an OpenAI-compatible API.

Super levers:
- compile-once backends
- WebGPU and WASM

Pros: Apache-2.0; broadest one-code path to browsers and phones.
Cons: no tok/s on the page; Windows support is a table row only.
Ported or licence: Apache-2.0, reusable with notice.

### 12. tinygrad

How it works: a small tensor library with an IR and compiler that fuses kernels. Adding a new accelerator needs about 25 low-level ops.

Super levers:
- about 25 ops per backend
- JIT graph fusion

Pros: MIT; very small codebase to study.
Cons: no LLM or throughput benchmark on the page; Windows not found.
Ported or licence: MIT, reusable with notice.

### 13. ZML

How it works: a Zig framework built with Bazel and MLIR. It compiles LLMs (Llama 3, Qwen 3.5, LFM 2.5 examples) to CUDA, ROCm, oneAPI, TPU and Trainium.

Super levers:
- Zig and Bazel
- one build flag per accelerator

Pros: Apache-2.0; widest accelerator list in this group.
Cons: no Windows install path; no benchmark numbers on the page.
Ported or licence: Apache-2.0, reusable with notice.

### 14. Candle

How it works: a Rust tensor and model library from Hugging Face. It loads GGUF models with llama.cpp quant types and runs on CPU (MKL, Accelerate), CUDA and WASM.

Super levers:
- GGUF quant types in Rust
- NCCL multi-GPU

Pros: Apache-2.0 and MIT; many LLM examples.
Cons: no tok/s found; no Windows support statement.
Ported or licence: Apache-2.0 or MIT, reusable with notice.

### 15. Burn

How it works: a Rust deep learning framework with a CubeCL backend (CUDA, ROCm, Metal, Vulkan, WebGPU). LibTorch was removed in 0.22.0.

Super levers:
- CubeCL multi-backend
- Flex no_std and Wasm

Pros: MIT or Apache-2.0; one model across many GPUs.
Cons: no inference benchmark; no LLM claim; version 0.22 date not found.
Ported or licence: MIT or Apache-2.0, reusable with notice.

### 16. ThunderKittens

How it works: a tile-based DSL that lets engineers write custom GPU kernels (GEMM, attention) with primitives that map onto Hopper and Blackwell hardware.

Super levers:
- tile primitives
- FP4 and FP8 GEMM

Pros: authors claim parity or better than cuBLAS on B200 for BF16, MXFP8 and NVFP4 GEMM (no table read).
Cons: a kernel library, not a serving engine; the claim is not tabulated in the read.
Ported or licence: open source per repo; re-check licence before reuse.

### 17. FlashInfer

How it works: a kernel library for attention (decode, prefill, MLA, cascade) that SGLang and vLLM call.

Super levers:
- MLA kernels
- cascade attention

Pros: Apache 2.0 per listing; used by major engines.
Cons: ROCm port lacks MLA and cascade per AMD docs; no independent speed found.
Ported or licence: Apache 2.0 per listing (not re-checked). Check LICENSE before reuse.

### 18. FlashAttention (2, 3, 4)

How it works: exact attention computed by tiling in on-chip SRAM, so the full score matrix is never written to global memory. Each generation targets newer GPUs.

Super levers:
- tiled exact attention
- FA3 Hopper and FA4 Blackwell

Pros: BSD-3-Clause; memory cut about 10x at 2K tokens (authors).
Cons: Linux-first; Windows needs more testing; speed numbers mostly in charts not read.
Ported or licence: BSD-3-Clause, reusable with notice. The algorithm is public.

### 19. cuBLAS (and cuBLAS kernels)

How it works: NVIDIA's closed GEMM library, the default matrix multiply for frameworks on NVIDIA GPUs. CUTLASS is the open template library for similar kernels.

Super levers:
- default GEMM path
- FP4 and FP8 kernels in CUTLASS (open)

Pros: fastest default on NVIDIA in most frameworks; cuBLAS 13.4.1 (April 2026) per NVIDIA archive.
Cons: closed; FP4 numbers not retrieved in this pass.
Ported or licence: proprietary. Use CUTLASS (open) for concepts and code under its own licence.

### 20. DFlash (and DFlash2)

How it works: a small block-diffusion drafter reads the target model's hidden features and proposes a whole block of tokens in one parallel pass. The target verifies them. The drafter shares the target's embeddings and LM head, so only its inner layers are trained.

Super levers:
- block diffusion drafting
- target-conditioned features

Pros: lossless verification; code and Qwen3 drafters published; SGLang serving.
Cons: the >6x and 2.5x claims are the authors' paper; not independently checked. DFlash2 has no public paper found; MegaCapybara and Project Maya name it with self-reported numbers.
Ported or licence: paper CC BY 4.0. Project Maya's DFlash2 drafter is CC BY-NC-ND 4.0 per its page (non-commercial); do not port that weight for commercial use.

### 21. DSpark

How it works: a parallel draft backbone plus a light sequential module models dependencies between drafted tokens. A confidence schedule decides how many drafted tokens to verify per request, based on survival estimates and engine throughput.

Super levers:
- confidence-scheduled verification
- semi-autoregressive draft head

Pros: deployed in DeepSeek-V4 serving per the abstract; per-user speed up 60% to 85% vs MTP-1.
Cons: baseline is MTP-1, not no speculation; model, quant and hardware not stated in the abstract; date conflict between sources.
Ported or licence: paper public; DeepSpec repo reported MIT by a secondary source (not verified).

### 22. EAGLE-3

How it works: a draft head that predicts tokens directly rather than features, and fuses features from several target layers. It is trained with a training-time test step.

Super levers:
- direct token prediction
- multi-layer feature fusion

Pros: NeurIPS 2025; 1.38x throughput at batch 64 in SGLang (paper).
Cons: headline 6.5x is a best-case figure; model and hardware for it not read.
Ported or licence: repo SafeAILab/EAGLE; licence not checked in this pass.

### 23. MTP (multi-token prediction)

How it works: extra prediction modules, trained alongside the main model, predict the next tokens. At inference, those predictions serve as free drafts for verification.

Super levers:
- built-in draft heads
- acceptance of the second token

Pros: DeepSeek-V3 report: second-token acceptance 85% to 90%, about 1.8x decode TPS.
Cons: gains depend on topic and model; llama.cpp support is beta (secondary report).
Ported or licence: method is in a public paper; DeepSeek weights carry their own licence.

### 24. EcoSpec

How it works: when picking draft tokens, EcoSpec adds the predicted cost of activating new MoE experts. A lightweight expert predictor and a buffer favour drafts that reuse experts already active. Verification is unchanged, so output stays lossless.

Super levers:
- expert-cost-aware draft selection
- dynamic expert buffer

Pros: targets the MoE cost that standard speculation ignores; up to 1.62x end-to-end decode reported.
Cons: baseline, hardware and concurrency not read; numbers unverified here.
Ported or licence: paper public; no code link read.

### 25. Cluster and top-k sparse attention

How it works: UNIQUE scores KV pages by the mean and standard deviation of their keys, then attends only to top-k pages, with soft-mask training. CSAttention clusters queries into centroids and scores keys against them. ClusterKV and ClusterAttn group keys or attention patterns by clustering.

Super levers:
- page top-k scoring (UNIQUE)
- centroid scoring (CSAttention)

Pros: UNIQUE claims 11.4x attention-kernel speedup vs FlashInfer dense and at least 5.3x end-to-end decode vs a vLLM dense model.
Cons: UNIQUE model and hardware not found; several numbers from secondary summaries.
Ported or licence: papers public; no code licence checked.

### 26. TurboQuant (KV compression)

How it works: a data-oblivious vector quantizer. It randomly rotates vectors, quantizes them, and corrects the residual with a 1-bit projection (QJL) to keep inner products accurate.

Super levers:
- random rotation
- QJL residual correction

Pros: no retraining; abstract reports quality neutral at 3.5 bits per channel and marginal loss at 2.5.
Cons: no official Google code found; memory and speed multipliers are secondary, not in the abstract.
Ported or licence: paper public; unofficial code (turboquant-impl) on PyPI, licence not checked.

### 27. Disaggregated prefill-decode

How it works: prefill and decode run on separate GPU pools so they stop interfering. The KV cache from prefill is moved to the decode pool.

Super levers:
- separate prefill pool
- decode pool with KV transfer

Pros: DistServe reports up to 4.48x goodput or 10.2x tighter SLO vs SOTA (project blog).
Cons: KV transfer cost; ratio of pools depends on prompt and output length.
Ported or licence: papers public; code licences not re-checked.

### 28. Dynamic SplitFuse

How it works: long prompts are split into chunks that run over several forward passes. Short prompts are packed together to fill a fixed token budget per pass, so each pass has a steady size.

Super levers:
- chunked long prompts
- token-budget packing

Pros: authors report up to 2.3x effective throughput and 3.7x lower tail latency vs vLLM.
Cons: authors' own benchmarks; vLLM comparison is from 2024.
Ported or licence: DeepSpeed-MII (Apache 2.0 per earlier report, not re-checked). Paper public.

### 29. Expert LRU caching (MoE)

How it works: GPU keeps a cache of recently used experts; misses are fetched from CPU or SSD. LRU is the baseline eviction rule. Newer papers add routing-aware or segment-level policies.

Super levers:
- LRU expert cache (baseline)
- routing-aware eviction (ExpertFlow)

Pros: simple; widely used in MoE offload work; FreeToken uses a global LRU expert cache (its page).
Cons: LRU is beaten in several papers (ExpertFlow up to 61% higher hit rate in latest version); numbers differ by version.
Ported or licence: papers public; no code licence checked here.

### 30. Layerwise prefill (closest published work)

How it works: the KV cache is offloaded and managed layer by layer during prefill, so GPU memory holds only part of the cache at a time. HeadInfer offloads per attention head; MOM splits the prompt into mini-sequences.

Super levers:
- layer-wise KV management (LayerKV)
- head-wise offload (HeadInfer)

Pros: lets long contexts fit on a single consumer GPU (HeadInfer: 4096K tokens on RTX 4090 with Llama-3-8B, authors).
Cons: the exact phrase "layerwise prefill" is not a paper title in this search; PCIe bandwidth limits speed.
Ported or licence: papers public; code licences not checked.

---

## Gaps and notes

- Not found: Windows support for ONNX Runtime, OpenVINO, IREE, Mojo/MAX, XLA, cuBLAS, TensorRT, tinygrad, ZML, MLC-LLM (table row only), Burn and Candle (no explicit statement).
- Not found: a current release for XLA, IREE, Candle, Burn, MLC-LLM, ZML, tinygrad, ExecuTorch and LiteRT (repo release pages empty).
- Not found: a DFlash2 paper in public search; DFlash2 appears only in MegaCapybara and Project Maya pages.
- Not found: a paper titled "layerwise prefill"; closest work is listed in row 30.
- Not verified: DSpark's date (sources conflict: 27 Jun and 6 Jul 2026) and the DeepSpec licence.
- Not verified: TurboQuant memory (6x) and speed (8x) multipliers; they come from secondary coverage.
- Not verified: UNIQUE model and hardware.
- Not read: the full DeepSeek-V3 MTP table, EAGLE-3 model table, DistServe paper hardware, and the FlashAttention charts.
- Nothing was installed, run, posted or published. No local paths were used in any query.
