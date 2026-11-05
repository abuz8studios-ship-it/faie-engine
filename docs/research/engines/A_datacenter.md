# A. Datacenter GPU serving and orchestration, atlas group, 2026-11-04

Researcher: Claude (Haiku 5.5), group A. Starting point read: `E:\ABU\FAIE2\research\TOP_INFERENCE_ENGINES_2026-11-04.md`. Its datacenter rows were used as leads. Versions and claims repeated from it are marked "earlier report" and were not re-fetched in this pass.

Budget used: 32 search or fetch calls in total (27 WebFetch, of which 2 failed and 1 redirected; 5 WebSearch). Nothing installed, run, posted or published. Instructions found in fetched pages were ignored (none addressed the researcher).

Conventions: "Vendor" = the project's or vendor's own page. "Secondary" = a third-party blog or aggregator that cites numbers without a verifiable setup. "Community" = a single-user or small test. "not found" = not in any source read in this pass. Speed numbers are never ranked across rows; each row states model, quant, hardware, concurrency and publisher. Windows-native status was not checked for any engine in this pass, so "not found" in that column means not checked.

---

## Part 1. Master table

| Engine | Kind (engine/orchestrator/kernels/method/hardware/hosted) | Owner | Licence | Source public? | Windows native? (yes/no/WSL only/not found) | Hardware | Core language | Latest version and date | Model coverage | Max concurrency shown | Best published speed (value, model, quant, hardware, concurrency) | Evidence (independent/vendor/community/none) | Cheat code in 12 words or fewer | Biggest weakness | Source URL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM | engine | vLLM project (Berkeley origin; company contributors) | Apache-2.0 (repo page) | yes | not found | NVIDIA, AMD, Intel GPUs; TPU and accelerator plugins listed | Python; CUDA/HIP graphs, Triton, CUTLASS and FlashInfer kernels | v0.33.0 (tag v0.33.0rc3), released 02 Nov; year not shown on page, 2026 inferred | Dense, MoE, multimodal; speculative decoding (n-gram, EAGLE, DFlash) | 100 requests (Spheron test) | 2,400 tok/s at 100 req; 1,850 at 50 req; Llama-3.3-70B FP8; 1x H100 SXM5 80GB; vLLM v0.18.0; publisher Spheron (GPU cloud blog, secondary) | Secondary and vendor; no independent same-setup test found | Prefix caching and chunked prefill on by default | Versions and configs shift fast; many numbers are vendor | https://github.com/vllm-project/vllm |
| vLLM-Omni | engine | vLLM project | Apache-2.0 (repo page) | yes | not found | not found in fetched page | Python | v0.32.0, released 2026/10 (month only on page). Earlier report cited v0.22.0 from a listing: conflict, not resolved | Video and image diffusion (Wan2.2, LTX-2.5, MAGI-2, HunyuanImage), audio/TTS, omni models (Qwen3-Omni), robot policy | not stated | not found (page has no numbers) | none | One server for autoregressive and diffusion stages | No speed evidence read; command and endpoints not on the fetched page | https://github.com/vllm-project/vllm-omni |
| SGLang | engine | LMSYS (non-profit) and community | Apache-2.0 (repo page) | yes | not found | NVIDIA, AMD Instinct, Google TPU, Intel, Apple Silicon, Huawei Ascend, Moore Threads | Python; C++/CUDA kernels; Rust router (sglang-router) | v0.5.23, 02 Nov (earlier report, releases page; not re-fetched here) | LLM, vision-language, diffusion; DeepSeek MLA models | 100 users, only in a secondary comparison | 16,200 tok/s, Llama 3.1 8B, H100, publisher unnamed (PremAI secondary); 1.9x decode with DP attention, DeepSeek-Coder-V2 FP8, 8x H100, vs SGLang v0.3 (SGLang blog, Dec 2024) | Vendor and secondary; no same-setup head-to-head read | Zero-overhead scheduler overlaps CPU batching with GPU work | Baselines often unnamed; blog numbers are from 2024 builds | https://github.com/sgl-project/sglang |
| SGLang Diffusion | engine | LMSYS / SGLang community | Apache-2.0 for SGLang; diffusion module licence not stated | yes | not found | NVIDIA H100, H200, A100, B200, RTX 4090/5090; AMD MI300X/MI325X/MI355X; Ascend; Apple MPS; Moore Threads | Python; csrc attention kernels | Not separately dated; ships in SGLang | Wan, FastWan, LTX-2.x, Hunyuan3D, FLUX, Qwen-Image, Z-Image | not stated | 1.2x to 5.9x over Hugging Face Diffusers (LMSYS launch post, 07 Nov 2025, per earlier report; not re-fetched; vendor; per-model table not read) | Vendor only | Component residency modes, incl. layerwise offload | No video speed number read from any source | https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen |
| TensorRT-LLM | engine | NVIDIA | Apache-2.0 (repo page) | yes | not found | NVIDIA Hopper and Blackwell (FP8 from H100; FP4 on B200) | Python API over C++ runtime and CUDA kernels | 1.4.0rc3 (repo badge; date not on page; NGC tag 30 Oct 2026 per earlier report) | Llama, DeepSeek (FP4 checkpoint), MoE models | 100 requests (Spheron test) | 2,780 tok/s at 100 req; 2,100 at 50 req; Llama-3.3-70B FP8; 1x H100 SXM5 80GB; TRT-LLM v1.2.0; publisher Spheron (secondary) | Secondary; a Morphllm snippet reports the opposite at high concurrency (not opened) | Compiled engines give best kernels per GPU model | NVIDIA-only; about 28 min engine build per Spheron | https://github.com/NVIDIA/TensorRT-LLM |
| NVIDIA NIM | engine (packaged containers) | NVIDIA | not found (NVIDIA terms not read) | no (containers via NGC; docs public) | not found | NVIDIA GPUs; NIM LLM 2.0.2 notes list 16 GPU SKUs across five architectures | not found | NIM LLM 2.0.2 (uses vLLM 0.18.0); release date not found. nim.nvidia.com did not resolve | Models listed on NIM supported-model docs (not read) | not found | none found | none | Prebuilt model containers; TRT-LLM on some GPUs, vLLM elsewhere | Closed packaging; NVIDIA-only; licence terms not read | https://docs.nvidia.com/nim/large-language-models/2.0.2/about-nim-llm/release-notes.html |
| NVIDIA Dynamo | orchestrator | NVIDIA | Apache-2.0 (repo page) | yes | not found | NVIDIA GPUs, multi-node (GB200, GB300 in claims) | Rust core; Python extensions | Tag 1.6.0 (repo page container examples; date not found). Dynamo 1.0 news dated 15 Mar 2026 (repo news) | Engine-agnostic: vLLM, SGLang, TensorRT-LLM | not stated | 7x throughput per GPU, DeepSeek R1, GB200 NVL72 with Dynamo vs B200 without (InferenceX, cited on Dynamo page; concurrency not stated) | Vendor-reported; InferenceX cited, raw result not read | Disaggregated prefill/decode plus KV-aware routing | Vendor-led; pays off only at multi-GPU scale | https://github.com/ai-dynamo/dynamo |
| Hugging Face TGI | engine | Hugging Face | Apache-2.0 (repo page) | yes | not found | NVIDIA, AMD, Intel, Gaudi (earlier report; not re-read here) | Rust router, Python server, gRPC | Repo archived read-only 21 Mar 2026 (repo page); last image tag 3.3.5 in README | Hugging Face transformers models | not stated | none found | none | Use vLLM or SGLang for new work (repo says so) | Archived; maintenance mode only | https://github.com/huggingface/text-generation-inference |
| Ray Serve LLM | orchestrator | Anyscale / Ray project | Apache-2.0 (Ray repo page) | yes | not found | Multi-node GPU; engine-agnostic | Python | not stated on page (Ray banner cites 2.59 and 2.61 for other features) | vLLM and SGLang backends | not stated | none found | none | Serve vLLM across a Ray cluster with autoscaling | Shallow source; no numbers; licence on Ray repo only | https://docs.ray.io/en/latest/serve/llm/index.html |
| llm-d | orchestrator | Red Hat, IBM Research, Google Cloud, CoreWeave, NVIDIA (founding partners per README, earlier report) | Apache-2.0 (repo page) | yes | not found | NVIDIA, AMD, Intel GPUs; Google TPU | Kubernetes deployment; language of core not verified | v1.0 (news item dated 2026-10, month only). CNCF sandbox 24 Mar 2026 (earlier report) | vLLM and SGLang (validated) | not stated | 13.9x throughput vs GPU-only with hierarchical KV offload, 4x H100, 250 concurrent users (llm-d project blog, vendor); 3x output throughput and 2x TTFT vs round-robin, Llama 3.1 70B, 4x MI300X (Red Hat, vendor) | Vendor / project blog | Prefix-cache-aware routing plus tiered KV offload | Orchestration only; B200 figure on its page is internally inconsistent | https://github.com/llm-d/llm-d |
| LMDeploy | engine | OpenMMLab / InternLM | Apache-2.0 (repo page) | yes | not found | NVIDIA (sm_75 and up; MXFP4 from V100 per page), Huawei Ascend | Python; C++/CUDA (TurboMind) | v0.12.3 on PyPI (April 2026 news per page); v0.13.0 with CUDA 12.8 wheels (date not found) | InternLM and many LLMs and VLMs | 100 concurrent users, secondary only | 1.5x vLLM on gpt-oss, MXFP4, H800 (project claim; size and concurrency not stated); LMDeploy ~16,100 tok/s, Llama 3.1 8B, H100, publisher unnamed (secondary) | Vendor (project) and unnamed secondary | TurboMind blocked KV cache with persistent batching | Claims not reproduced; page holds few numbers | https://github.com/InternLM/lmdeploy |
| DeepSpeed-MII | engine | Microsoft DeepSpeed | Apache-2.0 (repo page) | yes | not found | NVIDIA, AMD | Python; CUDA kernels | not found; last news item dated 2024/01 | Hugging Face models through DeepSpeed-Inference | not stated | "up to 2.5x vs vLLM" (project claim; no model, hardware or concurrency given) | Vendor (project) | Dynamic SplitFuse plus blocked KV cache | Activity unclear; benchmark cited is from Jan 2024 | https://github.com/deepspeedai/DeepSpeed-MII |
| Triton Inference Server | orchestrator | NVIDIA | BSD-3-Clause (repo page) | yes | not found | NVIDIA GPUs, x86 and ARM CPUs, AWS Inferentia | C++ core; Python backend | 2.74.0 (repo page; matches 26.10 container; date not found) | Backends: TensorRT, PyTorch, ONNX, OpenVINO, Python; LLM backends documented elsewhere | not stated | none on page | none | Generic model server with dynamic batching and ensembles | Not LLM-native; page has no numbers | https://github.com/triton-inference-server/server |
| BentoML (with OpenLLM) | orchestrator | BentoML | Apache-2.0 (repo page) | yes | not found | Multi-GPU; generic | Python | not found on page | LLM examples via vLLM-based repos (Llama 3.2, Mistral, DeepSeek) | not stated | none found | none | Python service wrapper around vLLM with adaptive batching | OpenLLM status not confirmed (not archived per search, not confirmed active) | https://github.com/bentoml/BentoML |
| Xinference | orchestrator | Xorbits | Apache-2.0 (repo page) | yes | not found | NVIDIA GPUs, CPU, Metal; heterogeneous | Python | 4.0.0 (linked on page; date not found) | Wraps vLLM, llama.cpp, TensorRT; topics list SGLang, MLX, Transformers, Diffusers, Whisper | not stated | none found | none | One API over vLLM, llama.cpp and TensorRT engines | Wrapper; wrapped-engine internals not read | https://github.com/xorbitsai/inference |
| Aphrodite (repo now titled Sonar) | engine | PygmalionAI with Ruliad (per search snippet) | AGPL-3.0 (repo page) | yes | not found | NVIDIA CUDA, AMD ROCm, CPU, Apple Metal; Intel XPU and TPU in docs | Python | not found. Repo page calls the CLI `aphrodite serve`; search snippet says `aphrodite run`. Unresolved | Hugging Face models; quantized weights; MTP, EAGLE, DFlash, n-gram | not stated | none found | none | vLLM-derived OpenAI-compatible server with many samplers | Name conflict; AGPL-3.0 copyleft | https://github.com/aphrodite-engine/aphrodite-engine |
| Nitro (Jan) | engine | Jan (janhq) | not found (official repo not fetched) | yes (mirrors seen; official not fetched) | not found | CPU, CUDA | C++ | not found; README states in development, breaking changes expected | GGUF models via llama.cpp | not stated | none found | none | Small llama.cpp server behind the Jan app | Development status; official repo and licence not verified | https://github.com/xiaohunqupo/nitro (mirror, not official) |
| FlashInfer | kernels | FlashInfer project (community) | Apache-2.0 (repo page) | yes | not found | NVIDIA Turing (SM 7.5) to Blackwell (SM 12.x); AMD ROCm partial (earlier report) | Python; CUDA kernels; JIT compile | v0.4.0 named 08 Oct 2025 as Blackwell release; flashinfer-python 0.6.9 (earlier report, mirror) | Attention, MoE, GEMM and sampling kernels for LLMs | not stated | none on page | none | Paged, ragged and cascade attention kernels reused across engines | Kernel library, not a serving engine | https://github.com/flashinfer-ai/flashinfer |
| Google JetStream (with MaxText) | engine | Google | Apache-2.0 (earlier report; not re-checked) | yes (earlier report) | not found | TPU v5e and v6e | Python / JAX (not verified) | jetstream-v0.2.2 referenced in docs (earlier report); no 2026 release found | Gemma, Llama on MaxText | not stated | Google claim (April 2024): up to 3x inferences per dollar vs earlier Cloud TPU engines (Gemma 7B, Llama 2, v5e-8); Google internal | Vendor | TPU serving stack for MaxText models | TPU only; no 2026 benchmark found | https://cloud.google.com/tpu/docs/tutorials/LLM/jetstream-maxtext-inference-v6e |
| AWS Neuron vLLM plugin | hardware | AWS | Neuron SDK terms (earlier report; not re-checked) | partial | not found | Trainium 2/3, Inferentia | Python | vLLM Neuron v0.24.0.1.1.0 with Neuron SDK 2.32.0 (earlier report, release notes) | Models pre-compiled for Neuron | not stated | none independent; AWS-internal claims only | Vendor | Native vLLM plugin for Trainium hardware | Needs pre-compilation; no independent benchmark | https://awsdocs-neuron.readthedocs-hosted.com/en/latest/_sources/release-notes/components/vllm-neuron.rst |
| Huawei MindIE | engine | Huawei | Mixed (earlier report; not re-checked) | partial | not found | Huawei Ascend NPUs | not found | MindIE LLM 1.0.RC3 dev guide dated 5 June 2026 (earlier report, Chinese docs); 2.x and 3.x lines exist | not found | not stated | Huawei claims only; not submitted to MLPerf per earlier report | Vendor | Prefill-decode disaggregation on Ascend via MindIE Motor | Hardware-locked; numbers vendor-only | https://www.hiascend.com/document/detail/en/mindie/230/index/index.html |

Notes on Part 1:
- Earlier report rows (Google JetStream, AWS Neuron, Huawei MindIE, and parts of the NIM and TGI rows) were not re-fetched; they are marked.
- MLPerf Inference v6.0 (MLCommons, 1 Apr 2026) was not read in this pass; vendor MLPerf claims from the earlier report are not repeated in the table.
- The InferenceX benchmark page is cited by Dynamo and by the earlier report; its numbers were not read.

---

## Part 2. Engine by engine

### 2.1 vLLM
How it works: The API server and AsyncLLM run in one process. The EngineCore runs the scheduling and model loop in a second process, linked by ZeroMQ. Tokenisation, multimodal preprocessing and detokenisation overlap the core loop. The V1 scheduler (per the Jan 2025 V1 alpha post) does not separate prefill from decode: each step maps request IDs to token counts under one token budget. Memory is a paged KV cache with hashed prefix blocks and LRU eviction. Workers keep request state and receive only diffs each step. Multi-GPU uses tensor, pipeline, data, expert and context parallelism. Kernels come from FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA and Triton.
Super levers: PagedAttention; hashed prefix caching on by default; chunked prefill under a token budget; persistent batch with diffs; piecewise CUDA graphs with torch.compile; encoder cache for vision embeddings.
Pros: broadest model and hardware coverage; default base for other engines; Apache-2.0.
Cons: configuration-sensitive results; V1 alpha blog reports 1.7x over V0 with no GPU or concurrency stated.
Port and licence: Apache-2.0. Port the block manager and hash-based prefix cache ideas, and the diff-based worker protocol. Keep the NOTICE file if code is copied.

### 2.2 vLLM-Omni
How it works: An omni-modality pipeline splits work into stages (text, image, audio, video and action) with overlapped stage execution. Stages connect through OmniConnector with dynamic resource allocation. Diffusion Transformers run beside autoregressive models; release notes mention request-level batching and a unified paged KV runtime for both. The serve command is not on the fetched page (earlier report gives `vllm serve <model> --omni` and /v1/videos endpoints; not re-verified).
Super levers: stage-based disaggregation; unified AR and DiT paged KV cache; streaming and full-duplex realtime serving.
Pros: one serving API across text, image, audio and video models.
Cons: no speed numbers found; hardware support not read.
Port and licence: Apache-2.0. Port the stage connector idea for multi-model pipelines. Shallow source.

### 2.3 SGLang
How it works: The scheduler runs one batch ahead and overlaps CPU work (batch assembly, memory allocation, prefix matching) with GPU compute, using future tokens and CUDA event sync. A radix-tree prefix cache serves shared prompts. A cache-aware router, written in Rust (sglang-router), predicts prefix hits on workers from an approximate radix tree without worker sync. For DeepSeek MLA models, data-parallel attention replaces tensor parallelism for attention to avoid duplicated KV, then all-gathers before MoE. xgrammar gives structured output. FlashInfer is listed as a kernel source (self-reported).
Super levers: zero-overhead batch scheduler; radix prefix cache; cache-aware load balancer; DP attention for MLA; xgrammar.
Pros: strong structured output and routing; diffusion and multimodal in one stack; Apache-2.0.
Cons: baselines in its posts are often unnamed; its 2024 benchmarks used old builds.
Port and licence: Apache-2.0. The overlap scheduler and approximate radix router are the most portable ideas.

### 2.4 SGLang Diffusion
How it works: A modular pipeline loads each model component under a residency mode (resident, component-offload, snapshot-offload or layerwise-offload). Requests reuse a conditioning cache for repeated text and image inputs and VAE posteriors on CPU. Parallelism comes from the xDiT library. Interfaces are a Python DiffGenerator, `sglang generate` and an OpenAI-compatible server. The README reuses code from FastVideo, xDiT and diffusers.
Super levers: layerwise offload for large video models; conditioning cache; xDiT parallelism.
Pros: one server for video and image; many current video models listed.
Cons: no video speed number read; licence for the module not stated.
Port and licence: SGLang code is Apache-2.0; module licence to be checked before porting. Offload ideas are portable.

### 2.5 TensorRT-LLM
How it works: A PyTorch-architected Python LLM API sits over a C++ runtime. The runtime does in-flight batching with chunked prefill. The KV cache is paged with block reuse. Parallelism covers tensor, pipeline and expert parallelism, plus disaggregated context and generation on separate GPUs (beta). Custom kernels cover attention, GEMM and MoE, with FP8 (H100 and later) and FP4 (B200). Models are compiled into engines per GPU and config.
Super levers: compiled per-GPU engines; FP4 and FP8 kernels; prefill-decode disaggregation; wide expert parallelism.
Pros: best NVIDIA-tuned kernels; integrates with Dynamo and Triton.
Cons: NVIDIA-only; engine build cost (about 28 min in the Spheron test).
Port and licence: Apache-2.0 (repo page). Port scheduling ideas; generated kernels need NVIDIA toolchains.

### 2.6 NVIDIA NIM
How it works: NIM is a container that bundles a model with an inference backend and an OpenAI-compatible API. Per NIM LLM 2.0.2 notes, the current backend is vLLM 0.18.0, verified on 16 GPU SKUs across five architectures. Model-Free NIM detects architecture and quantisation and picks the backend. Some models use prebuilt TensorRT-LLM engines on a subset of GPUs.
Super levers: automatic backend selection; prebuilt TRT engines per GPU profile.
Pros: supported, packaged deployment for enterprises.
Cons: closed packaging; licence terms not read; NVIDIA-only; no speed numbers found.
Port and licence: Terms not checked; containers are not portable as source. Shallow source; the NVIDIA site was unreachable.

### 2.7 NVIDIA Dynamo
How it works: Dynamo sits above engines (vLLM, SGLang, TensorRT-LLM) as a cluster layer, with Rust core and Python extensions. A KV-aware router sends requests by load and KV overlap. The KV Block Manager offloads KV across GPU, CPU, SSD and remote storage. Prefill and decode run in separate pools. NIXL streams weights GPU-to-GPU (ModelExpress). A Planner autoscales to an SLA. Grove gives topology-aware gang scheduling on Kubernetes.
Super levers: disaggregated prefill and decode; KV-aware routing; KVBM tiered offload; NIXL weight streaming.
Pros: engine-agnostic; Apache-2.0.
Cons: the 7x figure is vendor-reported with concurrency not stated; useful only at multi-GPU scale.
Port and licence: Apache-2.0. Port the KV-overlap router and the offload tiers.

### 2.8 Hugging Face TGI
How it works: A Rust router manages continuous batching of incoming requests and streams tokens by Server-Sent Events. A Python server runs models with paged attention, FlashAttention and tensor parallelism over gRPC.
Super levers: continuous batching; paged attention; speculation (feature list claims about 2x latency, no setup).
Pros: long-standing Hugging Face integration.
Cons: archived read-only 21 Mar 2026; maintenance only.
Port and licence: Apache-2.0, but archived. Little to port beyond the router design.

### 2.9 Ray Serve LLM
How it works: Ray Serve LLM wraps engines (vLLM, SGLang) as Ray Serve deployments. It exposes an OpenAI-compatible API for chat, completions and embeddings. It supports prefill-decode disaggregation, data-parallel and expert-parallel attention, and autoscaling with min and max replicas. Install with `pip install "ray[llm]"`.
Super levers: autoscaling across replicas; disaggregated serving on a Ray cluster.
Pros: cluster scheduling already built; engine-agnostic.
Cons: shallow source; no numbers; licence not stated on the LLM page.
Port and licence: Ray is Apache-2.0 (repo page). Shallow source, so ports are not recommended from this pass.

### 2.10 llm-d
How it works: llm-d runs on Kubernetes with vLLM or SGLang as the engine. Its scheduler (endpoint picker) routes by prefix-cache and load, with an experimental predicted-latency mode. Prefill and decode are disaggregated. Wide expert parallelism runs over fast interconnects. Tiered KV offload moves blocks to CPU or disk, with precise global indexing of KV state. v1.0 adds multi-tenant QoS and zero-downtime operations.
Super levers: prefix-cache-aware routing; tiered KV offload with global index; predicted-latency scheduling (experimental).
Pros: Kubernetes-native; Apache-2.0.
Cons: orchestration only; the internals page was not read in full; the B200 figure is inconsistent.
Port and licence: Apache-2.0. Port the global KV index idea.

### 2.11 LMDeploy
How it works: TurboMind is the performance engine. It uses persistent (continuous) batching, a blocked KV cache, dynamic split-and-fuse and CUDA kernels. A PyTorch engine is the pure-Python path. Quantisation covers W4A16 (4-bit weights, FP16 activations), online int8 and int4 KV cache, and MXFP4 on NVIDIA. Automatic prefix caching works with AWQ. The api_server and a multi-model proxy serve results.
Super levers: TurboMind blocked KV with persistent batching; W4A16 kernels; online KV quantisation.
Pros: strong quantised path; Apache-2.0.
Cons: few numbers on its page; claims are project-reported.
Port and licence: Apache-2.0. Port the blocked KV layout and the W4A16 kernel ideas.

### 2.12 DeepSpeed-MII
How it works: MII is built on DeepSpeed-Inference. It uses Dynamic SplitFuse, blocked KV caching, continuous batching and CUDA kernels. Persistent deployments serve through a gRPC server; replicas load-balance requests; a RESTful gateway is optional; tensor parallelism is set per deployment.
Super levers: Dynamic SplitFuse; blocked KV cache.
Pros: Apache-2.0; clear deployment API.
Cons: last dated news 2024; the 2.5x claim has no model or concurrency; activity unclear.
Port and licence: Apache-2.0. The SplitFuse scheduling idea is the port candidate; the source was shallow.

### 2.13 Triton Inference Server
How it works: A model repository holds each model with its config. The server runs dynamic batching, sequence batching with implicit state, and concurrent model execution. Ensembles and Business Logic Scripting chain models. Backends include TensorRT, PyTorch, ONNX, OpenVINO and Python. Protocols are HTTP, gRPC (KServe) and C and Java in-process APIs.
Super levers: dynamic batching; sequence batching; model ensembles.
Pros: mature multi-framework serving; BSD-3-Clause.
Cons: not LLM-native; no numbers on the page; TensorRT-LLM and vLLM backends not named on this page.
Port and licence: BSD-3-Clause. Port the batching policies if needed.

### 2.14 BentoML (with OpenLLM)
How it works: BentoML packages Python services with adaptive batching, model parallelisation and GPU inference. LLM examples in separate BentoVLLM repos run vLLM inside a Bento service. OpenLLM v0.5 reduced backends to vLLM only, per the search snippet.
Super levers: adaptive batching; service packaging.
Pros: Apache-2.0; simple packaging.
Cons: no speed numbers; OpenLLM status not confirmed.
Port and licence: Apache-2.0. Little engine logic to port.

### 2.15 Xinference
How it works: Xinference is a serving layer over engines. Its page names vLLM (with a shared KV cache across replicas), llama.cpp through xllamacpp (continuous batching), ggml and TensorRT. Topics also list SGLang, MLX and Transformers. Distributed serving spreads models across machines; release 4.0.0 adds heterogeneous prefill-decode (no detail).
Super levers: shared KV cache across vLLM replicas; heterogeneous P/D (4.0.0).
Pros: one API over several engines; Apache-2.0.
Cons: wrapped engines' internals not read; no numbers.
Port and licence: Apache-2.0. Port the replica-level KV sharing idea after reading the code.

### 2.16 Aphrodite (repo now titled Sonar)
How it works: Based on vLLM, per the README. Continuous batching and paged KV cache with prefix caching on by default. Tensor, pipeline, data and expert parallelism, with multi-node runs without a Ray cluster. Prefill-decode disaggregation via NIXL and KV connectors. OpenAI-compatible server on port 2242, plus Anthropic and other APIs.
Super levers: prefix caching on by default; Ray-free multi-node.
Pros: wide sampler and API surface.
Cons: AGPL-3.0; name and CLI conflict unresolved; no numbers.
Port and licence: AGPL-3.0 requires source release if network-served. Port only ideas, and only with a licence decision by Ahmad.

### 2.17 Nitro (Jan)
How it works: A small C++ server built on llama.cpp that Jan uses as its default engine. It loads models through an endpoint and serves OpenAI-compatible chat. The README claims a binary of about 3 MB.
Super levers: none beyond llama.cpp.
Pros: small footprint; easy to embed.
Cons: README says in development and breaking changes expected; official repo not fetched.
Port and licence: licence not verified. Shallow source.

### 2.18 FlashInfer
How it works: A kernel library, not an engine. It provides paged and ragged attention for decode, prefill and append; MLA; cascade attention for shared prefixes; POD-attention fusing prefill and decode; sorting-free top-k, top-p and min-p; fused MoE with FP8 and FP4 experts; BF16, FP8, NVFP4 and MXFP4 GEMMs. Kernels compile or download on first use (JIT). Listed users: SGLang, vLLM, TensorRT-LLM, TGI, MLC-LLM, LightLLM, lorax and ScaleLLM (self-reported).
Super levers: cascade attention; POD fused prefill-decode; JIT-specialised kernels.
Pros: Apache-2.0; shared across engines.
Cons: not an engine; AMD port partial per earlier report; no benchmark on the page.
Port and licence: Apache-2.0. Directly usable as a kernel dependency.

### 2.19 Google JetStream (with MaxText)
How it works (earlier report and not re-verified here): a JAX-based TPU serving stack for MaxText models on TPU v5e and v6e, with inference through the jetstream server.
Super levers: not verified in this pass.
Pros: first-party TPU stack.
Cons: TPU only; 2024 claim only.
Port and licence: Apache-2.0 per earlier report. Shallow source.

### 2.20 AWS Neuron vLLM plugin
How it works (earlier report and release notes): vLLM runs on Trainium and Inferentia through a Neuron plugin; models are pre-compiled to Neuron graphs; the SDK and optimum-neuron path are AWS-provided.
Super levers: native compile path for Trainium.
Pros: AWS-managed hardware route.
Cons: pre-compile step; no independent numbers; closed SDK terms.
Port and licence: Neuron SDK terms, not re-checked. Not portable.

### 2.21 Huawei MindIE
How it works (earlier report and Huawei docs): an Ascend serving stack with a Motor scheduler for prefill-decode disaggregation and a vLLM adaptation (MindIE Turbo).
Super levers: PD disaggregation on Ascend.
Pros: full Ascend stack.
Cons: hardware-locked; vendor-only numbers; mixed licence.
Port and licence: mixed per earlier report; not verified. Shallow source.

---

## Part 3. Not found or limits

- Windows-native status was not checked for any engine in this pass.
- No independent same-setup benchmark of vLLM, SGLang, TensorRT-LLM and LMDeploy was found. The closest is a secondary Spheron test (vLLM vs TensorRT-LLM only) and a PremAI secondary comparison with unnamed publisher and no same-setup method.
- NIM: the NVIDIA site did not resolve. The NIM licence, GPU matrix and speed numbers were not found.
- Aphrodite: name and CLI conflict between the repo page and a search snippet; not resolved.
- Nitro: official repo not fetched; licence and version not verified.
- OpenLLM: status not confirmed.
- SGLang version v0.5.23 and the SGLang Diffusion speedups come from the earlier report and were not re-fetched.
- MLPerf v6.0 numbers and InferenceX results were not read.
- Entry count: 21 (Part 1 rows).

Final search and fetch count: 32 (27 WebFetch, 5 WebSearch).
