# Group D: Hardware-native inference and hosted providers, 2026-11-04

Scope: 25 entries (16 hardware vendors, 7 hosted providers and routers, 2 2026 orchestration/engine entries). Built from the earlier report (TOP_INFERENCE_ENGINES_2026-11-04.md), re-checked where possible against vendor, MLCommons-adjacent and InferenceX pages. Nothing was installed, run, posted or published.

Conventions: "Published" = a number a source states. "Vendor" = the company's own claim. "Secondary" = a blog, aggregator or news item citing another source. "Not found" = no usable source in this pass. Speed numbers are never ranked across rows; each one states model, quant, hardware, concurrency and publisher.

Budget used this pass: 22 WebSearch, 3 WebFetch (AMD MLPerf repro page, InferenceX compare page, Artificial Analysis Cerebras provider page).

---

## Part 1: Master table

| Engine | Kind (engine/orchestrator/kernels/method/hardware/hosted) | Owner | Licence | Source public? | Windows native? (yes/no/WSL only/not found) | Hardware | Core language | Latest version and date | Model coverage | Max concurrency shown | Best published speed (value, model, quant, hardware, concurrency) | Evidence (independent/vendor/community/none) | Cheat code in 12 words or fewer | Biggest weakness | Source URL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Groq | hosted | Groq (tied to NVIDIA by licence deal, per secondary) | Proprietary | no | no (cloud API only) | Groq LPU, GroqCloud | not found | not found | Curated GroqCloud list; models must be compiled first (secondary) | not found | No primary number opened. Secondary: Llama 3.3 70B 280-394 tok/s (one source) and ~1,200 tok/s (outlier); GroqCloud, quant and concurrency not stated | none (secondary only) | Compile models ahead for SRAM-resident LPU dataflow inference | Numbers conflict across secondary sources; cloud-only, curated models | https://www.voiceflow.com/blog/groq (secondary) |
| Cerebras | hosted | Cerebras Systems | Proprietary | no | no (cloud and systems only) | WSE-3 wafer-scale, CS-3; CS-4 named by secondary | not found | CS-4 named in secondary; software version not found | gpt-oss-120B and other open models (per vendor) | not stated (per-user metric only) | gpt-oss-120B: 3,000 tok/s "up to" (vendor, Aug 2025 launch, hardware CS-3 cloud, concurrency not stated). Output speed 2,700 tok/s cited by Cerebras as Artificial Analysis (2025). CS-4 claim: >4,400 tok/s per user on gpt-oss-120B (vendor). Artificial Analysis provider page fetched 2026-11-04 shows "No data available" for output speed | vendor (AA citation not visible today) | Wafer-scale chip keeps weights on-die for very fast decode | Current independent (AA) output-speed figure not visible; earlier 1,705.8 figure is not confirmed | https://www.cerebras.ai/blog/openai-gpt-oss-120b-runs-fastest-on-cerebras ; https://artificialanalysis.ai/providers/cerebras |
| SambaNova | hardware / hosted | SambaNova Systems | Proprietary | no | no (cloud and systems) | SN40L (2023); SN50 (released Feb 2026, shipping H2 2026 per secondary) | not found | SN50 Feb 2026 (secondary); no software release found | not found | not found | none found | none found | Dataflow RDU chips for fast cloud inference, now SN50 | No 2026 speed number found; coverage is news-heavy (funding, JPMorgan) | https://www.storagenewsletter.com/2026/07/09/raise-summit-2026-sambanova-completes-first-close-of-1b-financing-at-11b-valuation/ (secondary) |
| Etched (Sohu) | hardware | Etched | Proprietary | no | not found | Sohu transformer-only ASIC; name reportedly retired for a rack system (earlier report, not confirmed) | not found | not found; "exited stealth" 30 Jun 2026 per one blog (weak) | Transformer models only (per reviews); MoE not supported (earlier report) | not stated; headline is batch-1 implied | ~500,000 tok/s, Llama 3 70B FP8, 8-chip Sohu server, 2048 in / 128 out, no sparsity, 8-way model parallel (vendor, June 2024; H100 baseline ~23,000 extrapolated from MLPerf, not measured) | vendor | Transformer-only ASIC: claimed 500k tok/s on Llama 70B | No independent benchmark; shipping status disputed; batch 32/256 not published | https://fast.io/resources/etched-ai-review-2026/ (secondary review restating vendor claim) |
| AWS Neuron (Trainium 2/3, Inferentia) | hardware | Amazon Web Services | Neuron SDK terms (not re-checked) | partly (docs public; SDK terms) | not found | Trainium2, Trainium3, Inferentia | not found | vLLM Neuron v0.24.0.1.1.0 with Neuron SDK 2.32.0 (earlier report, release notes); beta vLLM Neuron plugin supports vLLM 0.24.0 on Trn2 and Trn3 (AWS docs, search snippet) | vLLM NxD Inference path (recommended) and beta plugin | not stated | Trainium3: ~1,800 tok/s at batch 32 (AWS-internal claim, unverified, per secondary). Secondary comparator: ~1,500 tok/s per H200, Llama 3 70B FP8, batch 8 (different test, not comparable) | vendor | Compile graphs once for Trainium; vLLM Neuron plugin | No independent Trn3 benchmark; compile step adds cost | https://awsdocs-neuron.readthedocs-hosted.com/en/latest/_sources/libraries/vllm-neuron/neuron-inference-overview.rst |
| Google TPU JetStream / MaxText | engine (serving stack on hardware) | Google | Apache 2.0 (per repo; not re-checked) | yes (per earlier report; not re-checked) | no (Google Cloud TPU VMs) | TPU v5e, v6e (Trillium); Ironwood (TPU v7) announced, no JetStream figure found | Python with JAX (MaxText) | jetstream-v0.2.2 pinned in docs (earlier report); no 2026 release found | Llama 2 70B, Mixtral 8x7B, Gemma, Llama 3.1 405B (Google docs and blog) | not stated | v5e-8: up to 4,783 tok/s on open models incl. Gemma in MaxText and Llama 2 (Google). Trillium: 1,703 tok/s Llama 3.1 405B multi-host (Google, via secondary); 2.9x throughput vs v5e on Llama 2 70B (relative, Google). Concurrency and quant not stated | vendor | JAX-compiled serving on TPU meshes, tuned for cost per token | No 2026 TPU throughput or MLPerf v6.0 result found; figures are 2024-era | https://cloud.google.com/tpu/docs/tutorials/LLM/jetstream-maxtext-inference-v6e ; https://cloud.google.com/blog/products/compute/ai-hypercomputer-inference-updates-for-google-cloud-tpu-and-gpu |
| AMD ROCm (MI355X, with vLLM and SGLang backends; ATOM and Lemonade variants) | kernels (stack on hardware) | AMD | Mostly open source (per repo; not re-checked) | mostly yes (not re-checked) | not found | Instinct MI300X, MI325X, MI355X; Radeon and Strix Halo via Lemonade | C++ and HIP (not re-checked) | ROCm 7.1.0 or later (AMD MLPerf repro doc, fetched 2026-11-04); MLPerf v6.0 submission; Lemonade 11.9 (ROCm HRX experimental) | Llama 2 70B, GPT-OSS-120B, Wan2.2-T2V-A14B (AMD MLPerf reproduction images) | MLPerf Server 8-GPU: 354.41 samples/s; Interactive 260.10 samples/s; concurrency in tokens not stated | AMD reproduction run, not an official MLCommons result (fetched page, AMD). Llama 2 70B, WMXFP4 weights with FP8 KV, 8x MI355X, ROCm 7.1: Server 100,282.36 tok/s; Offline 103,480 tok/s; Interactive 73,608.25 tok/s (page also prints 74,638.54 "completed tok/s" in a separate block, unexplained). GPT-OSS-120B WMXFP4, 8x MI355X: Offline 95,004 tok/s; Server 82,136.08 tok/s. Multi-node Llama 2 70B, 87 GPUs, offline 1,042,110 tok/s (AMD-reported, 11 or 12 systems) | vendor (AMD) | FP4 weights, FP8 KV cache, ROCm 7.1 on MI355X | Per InferenceX v2 (secondary), AMD underperforms when disaggregation, WideEP and FP4 combine | https://rocm.blogs.amd.com/artificial-intelligence/mlperf-inf_v6.0-repro/README.html |
| Intel Gaudi 3 | hardware | Intel | Proprietary hardware; vLLM Gaudi plugin is community (per docs) | partly (docs and plugin) | not found | Gaudi 3 accelerator | not found | not found for 2026; vLLM Hardware Plugin for Intel Gaudi (docs.vllm.ai) | Granite-3.1-8B (IBM Cloud test); Mistral 7B v0.3 (vLLM dashboard, 3/2025, secondary); Llama 7B and 70B (Intel claim) | not stated | Granite-3.1-8B on IBM Cloud: up to 43% more tok/s than NVIDIA H200 (Intel-commissioned, Signal65 reviewed, vLLM not confirmed). Mistral 7B v0.3: 27.7 req/s vs H200 22.67 req/s (requests, not tokens; third-party presentation citing vLLM dashboard, 3/2025). No MLPerf Inference v6.0 DC LLM submission (secondary) | vendor and third party (dated) | Gaudi 3 favours tokens per dollar over peak tok/s | No 2026 independent tok/s; absent from MLPerf v6.0 LLM | https://cdrdv2-public.intel.com/854746/gaudi-3-ai-accelerator-performance-and-positioning.pdf ; https://docs.vllm.ai/projects/gaudi/ |
| Huawei MindIE (Ascend 950) | engine + hardware | Huawei | Mixed (per Huawei docs; not re-checked) | partly (Chinese and English docs) | not found | Ascend 950 / 950DT, Ascend 800I A2, CloudMatrix 384 | not found | MindIE LLM 1.0.RC3 dev guide dated 5 Jun 2026 (earlier report, Chinese docs); newer lines named in earlier report, not verified here | DeepSeek V3, R1 (CloudMatrix and 800I A2 numbers); DeepSeek V4 (plan per reports) | not stated | DeepSeek V3/R1 on CloudMatrix 384: >1,920 tok/s per card at 50 ms latency target; 808 tok/s per card on Atlas 800I A2 at 100 ms (Chinese-language source via secondary; Huawei-reported, per-card). Atlas 950: no measured MindIE number found | vendor | Ascend NPU plus MindIE Motor prefill-decode disaggregation | Hardware-locked; Ascend 950 absent from MLPerf; independent data scarce | https://www.hiascend.com/document/detail/en/mindie/230/index/index.html (earlier report) |
| Tenstorrent (Blackhole, Galaxy, TT-QuietBox 2) | hardware (+ TT-Metal) | Tenstorrent | not found (TT-Metal licence not checked) | not found | not found | Blackhole chips; Galaxy Blackhole (16 Galaxy, 512 chips); TT-QuietBox 2 (announced Mar 2026, per secondary) | not found (TT-Metal not checked) | TT-QuietBox 2 (Mar 2026, secondary); software version not found | DeepSeek-R1-0528 671B; Llama 3.1 70B | batch 8 to 64 (DeepSeek claim); batch 32 for the 350 figure | DeepSeek-R1-0528 671B: up to 350+ tok/s per user, Blitz Mode, batch 8 to 64, up to 128k context, 16 Galaxy (512 chips) (vendor). Independent reporting at launch: ~308 tok/s per user (secondary, roadmap to 500). TT-QuietBox 2: 476.5 tok/s Llama 3.1 70B (vendor, unverified) | vendor | RISC-V Blackhole mesh: 671B model at 350 tok/s per user | Company numbers; reviewers say independent reproduction unclear | https://tenstorrent.com/newsroom/tenstorrent-enables-ai-at-scale-with-industry-leading-performance |
| d-Matrix (Corsair, Raptor) | hardware | d-Matrix | Proprietary | no | not found | Corsair (in-memory compute, shipping); Raptor (3D-DRAM, 2027 launch per CEO) | not found | Corsair launched 2024/2025; Raptor shown at Hot Chips 2026 (simulated) | Llama3 8B and 70B (Corsair claims); Kimi K3 2.8T (Raptor simulation, 1M context) | Raptor simulation: 988 tok/s per user at batch 8, 785 at batch 32 | Corsair: 60,000 tok/s Llama3 8B single server, 1 ms/token; 30,000 tok/s Llama3 70B single rack (vendor, 2024 launch). Raptor: 988 tok/s per user, Kimi K3 2.8T, batch 8 (simulation, Hot Chips 2026). GLM 5.2 Raptor claims conflict (~2,121 vs ~3,000 tok/s per user, secondary) | vendor and simulation | Memory-centric in-memory compute; Corsair SRAM-based inference | Raptor is modelled, not measured; no third-party test | https://www.nextplatform.com/compute/2026/09/10/startup-d-matrix-will-pair-its-raptor-memory-based-xpu-to-nvidia-rackscale-iron/5295601 (secondary) |
| Positron AI (Atlas, Asimov) | hardware | Positron AI | Proprietary | no | not found | Atlas (shipping); Asimov (tape-out planned Oct 2026, production early 2027 per company) | not found | Atlas shipping; Series B $230M (Feb 2026, press release) | Llama 3.1 8B (only model in claim) | not stated (per-user metric) | Atlas: 280 tok/s per user, Llama 3.1 8B, BF16, 2000 W (vendor). Same vendor page lists DGX H200 at 182 tok/s per user, 5900 W; other reports put H200 near 180 | vendor | Memory-first inference chip claims 2000 W beats H200 | Company numbers, one small model, no independent test | https://www.tomshardware.com/tech-industry/artificial-intelligence/positron-ai-says-its-atlas-accelerator-beats-nvidia-h200-on-inference-in-just-33-percent-of-the-power-delivers-280-tokens-per-second-per-user-with-llama-3-1-8b-in-2000w-envelope |
| FuriosaAI (RNGD) | hardware | FuriosaAI | Proprietary (SDK licence not checked) | no | not found | RNGD: 180 W air-cooled PCIe card | not found | RNGD mass production Jan 2026 (secondary); SDK version not found | EXAONE 3.5 32B (LG test); Qwen3-32B FP8 (vendor comparison); Llama 3.1 8B (vendor) | batch 1 (LG single-user); aggregate concurrency not stated (vendor) | LG AI Research test: EXAONE 3.5 32B, 4-card server, batch 1: 60 tok/s at 4K context, 50 tok/s at 32K context (LG-reported; LG also reports 2.25x energy efficiency vs GPUs). Furiosa vendor: 3,200 to 3,300 tok/s aggregate, Llama 3.1 8B (concurrency not stated) | customer-validated vendor | 180 W air-cooled card; judge by tokens per kilowatt | Single-user numbers modest; aggregate numbers are not comparable | https://furiosa.ai/blog/lg-ai-research-taps-furiosaai-to-achieve-2-25x-better-llm-inference-in-production-vs-gpus |
| Rebellions (ATOM, ATOM-Max) | hardware | Rebellions | Proprietary | no | not found | ATOM-Max RBLN-CA25: 128 TFLOPS FP16, 1024 TOPS INT4, 350 W, 64 GB GDDR6, 1024 GB/s (vendor brochure and whitepaper) | not found | Whitepaper v.05 (2026 file path, not fetched); software version not found | not found | up to 8 cards per server (vendor) | none absolute. Vendor: ATOM-Max beats L40S on tokens per second per watt in "real-world scenarios" (no model named). Server "thousands of tokens per second" aggregate (vendor, no model) | vendor | GDDR6 PCIe card; claims per-watt beats L40S | No model-specific tok/s found | https://rebellions.ai/wp-content/uploads/2025/08/RebellionsATOM-Max-server_brochure_v1.4_EN.pdf (search listing, not fetched) |
| Qualcomm Cloud AI 100 / AI200 / AI250 | hardware | Qualcomm | Proprietary | no | not found | Cloud AI 100 Ultra (64 AI cores, 576 MB on-die SRAM per vendor); AI200 (768 GB LPDDR per card, 160 kW rack); AI250 (133 TB/s effective bandwidth per card) | not found | AI200 commercial 2026; AI250 2027 (vendor plan) | Academic study: 15 open LLMs, 117M to 90B params (Cloud AI 100 Ultra) | not stated | UCSD study (2025, arXiv 2507.00418, secondary summary only): Llama-2-70B 11.2 tok/s on QAic vs 7.1 tok/s on comparable GPUs; 36 W vs 1,246 W for 4x A100 config. Qualcomm gives no tok/s for AI200/AI250 | independent academic (2025, partial) plus vendor | Per-card LPDDR and rack density, not tokens per second | Few 2026 public numbers; AI200/AI250 not shipped | https://arxiv.org/html/2507.00418v3 (search listing) ; https://www.qualcomm.com/data-center/products/qualcomm-dragonfly-ai250 |
| Hailo (Hailo-10H) | hardware (edge) | Hailo | Proprietary | no | not found | Hailo-10H: 2.5 W, 40 TOPS INT4 / 20 TOPS INT8 (secondary) | not found | Commercial availability 22 Jul 2025; automotive qualification reported 2026 (secondary) | 2B-class LLMs and VLMs; Qwen2-1.5B-Instruct in whitepaper | single user | Qwen2-1.5B-Instruct on Hailo-10H: 9.45 tok/s, 289 ms TTFT at 96 input tokens, 1.2 GB memory, 2.1 W average (Hailo whitepaper, vendor). Vendor: "above 10 tok/s" on 2B models | vendor | 2.5 W edge chip: about 10 tok/s on 2B | Slow; 2B-class only; no independent 2026 benchmark | https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/ |
| Together AI | hosted | Together AI | Proprietary service | no | no (cloud API) | GPU clusters (not disclosed) | not found | ATLAS adaptive speculator (launch date not found); Dec 2025 claim of up to 2x serverless speedup (secondary) | Open models: DeepSeek-V3.1, Kimi-K2 (ATLAS coverage) | not stated | ATLAS: ~500 tok/s DeepSeek-V3.1 when fully adapted (Together claim per coverage); one secondary puts the baseline at 105 tok/s (about 4x); Kimi-K2 460 tok/s (secondary). Sources conflict ("up to 4x" vs "~400%"). Concurrency, quant and hardware not stated | vendor | Adaptive speculator learns live traffic, no fixed draft | Figures conflict; primary Turbo product page not found | https://together.ai/blog/customized-speculative-decoding (search listing, not fetched) |
| Fireworks AI | hosted | Fireworks AI | Proprietary service | no | no (cloud API) | GPU (not disclosed) | not found (FireAttention named; CUDA per interview guide) | not found | DeepSeek V4 Pro; Kimi K2.5 Turbo; open models | not stated | DeepSeek V4 Pro ~167 to 174 tok/s vs 40 to 80 on stock vLLM (secondary; model/hardware/concurrency not confirmed). Kimi K2.5 Turbo ~250 tok/s (initial user testing, news). Homepage: 1000 tok/s with speculative decoding (vendor, model not stated) | vendor and secondary | FireAttention plus speculative decoding: claims 15x vLLM | Vendor claims; no independent benchmark; price rise reported (secondary) | https://fireworks.ai/ (homepage, search listing) |
| Baseten | hosted | Baseten | Proprietary service | no | no (cloud) | GPU dedicated deployments (H100 at $6.50/hr per minute billing, secondary) | not found | Series E $300M at $5B (Jan 2026, secondary) | Open models; gpt-oss-120B | not stated | gpt-oss-120B: ~198 tok/s (DeepInfra blog, a competitor, vendor-authored) and 485 tok/s (April 2026 aggregator; conflicting). Quant, hardware and concurrency not stated | none independent | Dedicated deployments with serving performance as product | Throughput sources conflict; premium price | https://www.morphllm.com/comparisons/baseten-vs-deepinfra (secondary) |
| DeepInfra | hosted | DeepInfra | Proprietary service | no | no (cloud API) | not disclosed | not found | $107M Series B (date not found) | 150+ open models (secondary) | not stated | Throughput not found. Price: gpt-oss-120B $0.037 input / $0.17 output per 1M tokens (infrabase, Jul 2026; lowest of six checked) | none for speed | Cheapest per token on a fixed model menu | No throughput number found; support trade-offs noted | https://infrabase.ai/blog/cheapest-inference-providers (secondary) |
| Novita AI | hosted | Novita AI | Proprietary service | no | no (cloud API) | not disclosed | not found | not found | not found | not stated | Throughput not found. Price: gpt-oss-120B $0.05 / $0.25 per 1M (DeepInfra blog, competitor); GLM-5.3 $0.42 / $1.32 (undated comparison) | none | Low-price GPU API; test latency yourself | No speed data found | https://computeprices.com/compare/hyperbolic-vs-novita (secondary, undated) |
| Hyperbolic | hosted | Hyperbolic Labs | Proprietary service | no | no (cloud API) | not disclosed | not found | not found | not found | not stated | ~400 tok/s (April 2026 aggregator; model and conditions not stated). Price $0.30 / $0.30 per 1M (same page) | none (aggregator) | Low-cost managed API, second-tier per reviews | Thin primary data; aggregator numbers only | https://aitoolsatlas.ai/compare/hyperbolic-ai-vs-deepinfra (secondary) |
| OpenRouter | orchestrator (router) | OpenRouter | Proprietary service | no | no (hosted API; any client) | none (routes to 80+ providers, secondary) | not found | not found | 500+ models across 80+ providers (secondary) | not found | No speed published by OpenRouter found. Third-party: routing on latency, throughput and reliability; Auto Exacto re-scores providers about every 5 minutes (secondary) | none | One OpenAI-compatible endpoint routes to 80+ providers | Routing varies per request; third-party criticism of latency swings | https://openrouter.ai (not fetched; secondary descriptions only) |
| llm-d | orchestrator | Red Hat, IBM Research, Google Cloud, CoreWeave, NVIDIA (founding partners per README, earlier report) | not checked (earlier report) | yes (per earlier report) | no (Kubernetes) | GPU Kubernetes clusters | not found | llm-d 1.0 announced 20 Oct 2026 (secondary, earlier report); CNCF sandbox 24 Mar 2026 (CNCF blog, earlier report) | Runs over vLLM or SGLang engines | not found | none found | none | Kubernetes prefill/decode split and KV-aware routing over vLLM | Orchestrator only; needs an engine beneath; no speed numbers | https://github.com/llm-d/llm-d (earlier report; not re-fetched) |
| TokenSpeed (lightseek) | engine | Lightseek (name from page title) | not found | not found (only a mirror page seen) | not found | not found | not found | not found | not found | not found | none found | none | Speed-of-light engine aimed at agentic workloads (title only) | Shallow source: title and mirror only; no details verified | https://hn.jakechampion.name/reader/https://lightseek.org/blog/lightseek-tokenspeed.html (mirror) |

---

## Part 2: Entry details

Each section under 150 words. Where the source is shallow, the section says so.

### 1. Groq

How it works: Groq sells inference on its LPU through GroqCloud. Models are compiled ahead for the chip, so decode runs as a fixed dataflow. Secondary sources say Nvidia licensed Groq's inference technology in a deal reported at $20B, and that a "Groq 3 LPU" is a coprocessor to Rubin GPUs (GTC 2026, secondary only).

Super levers: Ahead-of-time compiled dataflow; SRAM-resident weights; curated model catalogue.

Pros: Very low latency per request on the models it hosts; simple API.

Cons: No primary speed or pricing page read. Numbers conflict by 3x across secondary sources. Cloud-only.

Carry over to consumer NVIDIA: Ahead-of-time compilation of decode graphs can carry over. The SRAM-only LPU design cannot.

Shallow source: yes.

### 2. Cerebras

How it works: A whole wafer is one chip. Weights and KV stay on-die, so decode avoids the off-chip memory hops that GPUs make. Cerebras serves its own cloud and on-premises systems.

Super levers: Wafer-scale on-die memory; compile-once model mapping; speculative decoding (not verified for their stack).

Pros: Highest measured output speed in sources found (2025 gpt-oss-120B); strong latency.

Cons: The Artificial Analysis provider page shows "No data available" for gpt-oss-120B output speed today, so the 2026 independent number is missing. Price per token is higher. Hosted only.

Carry over to consumer NVIDIA: Keeping the whole working set near the compute carries over as a principle. The wafer hardware cannot.

Shallow source: partly; the 3,000 and 4,400 figures are vendor claims.

### 3. SambaNova

How it works: Reconfigurable dataflow units (RDU) run models on SN40L and newer SN50 systems. Its 2026 coverage is mostly funding (a $1B first close at $11B valuation, July 2026) and a JPMorgan inference partnership (secondary).

Super levers: Reconfigurable dataflow; on-premises systems for banks.

Pros: Enterprise deployment focus.

Cons: No speed number found for any 2026 model. Coverage is funding news.

Carry over to consumer NVIDIA: Not applicable in practice.

Shallow source: yes.

### 4. Etched (Sohu)

How it works: A chip that hard-wires the transformer block, so almost all silicon serves matrix multiply and attention. Etched claims an 8-chip server does over 500,000 tok/s on Llama 3 70B FP8.

Super levers: Transformer-only ASIC; FP8 hard-wired datapath.

Pros: Very high claimed throughput per server.

Cons: The headline number is from a June 2024 launch and is a vendor claim. Batch 32 and 256 numbers are not published, and the H100 baseline was extrapolated. Shipping status is disputed. Reviews say MoE is not supported.

Carry over to consumer NVIDIA: Fixed-function attention kernels carry over in principle. The ASIC does not.

Shallow source: yes.

### 5. AWS Neuron (Trainium and Inferentia)

How it works: The Neuron SDK compiles models for NeuronCores. vLLM runs through the NxD Inference path (recommended) or a beta vLLM Neuron plugin for Trn2 and Trn3.

Super levers: Ahead-of-time graph compilation; the vLLM Neuron plugin; optimum-neuron path for Hugging Face.

Pros: Native vLLM support; price-performance claims from AWS.

Cons: Compile step is slow. The only Trn3 throughput figure is an AWS-internal claim. No independent benchmark against H200 or B200.

Carry over to consumer NVIDIA: Compile-ahead graphs carry over as a technique. The Neuron hardware does not.

Shallow source: partly (docs fetched via search listing).

### 6. Google TPU JetStream and MaxText

How it works: JetStream is a JAX-based serving engine that runs MaxText models on TPU meshes. Google published v5e and Trillium throughput numbers in 2024 and 2025 blog and tutorial pages.

Super levers: JAX and XLA compilation; mesh-sharded serving; Trillium generation gains.

Pros: First-party stack; open Apache 2.0 repo (per repo, not re-checked here).

Cons: No 2026 throughput number found. Google did not submit TPU results to MLPerf v6.0 (one report).

Carry over to consumer NVIDIA: Sharding and continuous batching ideas carry over. TPU hardware does not.

Shallow source: partly.

### 7. AMD ROCm (MI355X)

How it works: ROCm is AMD's GPU software stack. AMD's MLPerf reproduction doc runs Llama 2 70B and GPT-OSS-120B on 8x MI355X with WMXFP4 weights and FP8 KV cache, using ROCm 7.1 and AMD's docker images. The multi-node path references a vLLM backend, but no version is stated.

Super levers: FP4 weights (WMXFP4); FP8 KV cache; ROCm 7.1 docker.

Pros: Measured reproduction outputs on 8 GPUs; open ecosystem.

Cons: The page is a reproduction, not an official MLCommons result. It prints 74,638.54 and 100,282.36 tok/s for the same server run, unexplained. Secondary InferenceX notes say disaggregation and FP4 combined underperform.

Carry over to consumer NVIDIA: FP4 weights with FP8 KV apply to Blackwell consumer cards in principle. The MI355X system cannot.

Shallow source: no (primary AMD page), but the stack version of vLLM is not stated.

### 8. Intel Gaudi 3

How it works: Gaudi 3 runs PyTorch through Intel's SynapseAI stack. The community vLLM Gaudi plugin serves models. Intel's IBM Cloud tests are Intel-commissioned.

Super levers: Tokens per dollar; vLLM hardware plugin.

Pros: Competitive value claims; open plugin.

Cons: No 2026 independent tokens-per-second figure. Not in MLPerf v6.0 LLM (secondary). The 27.7 req/s figure is requests, not tokens.

Carry over to consumer NVIDIA: Little. The hardware is data-centre.

Shallow source: yes.

### 9. Huawei MindIE (Ascend 950)

How it works: MindIE is Huawei's inference stack for Ascend NPUs. MindIE Motor schedules prefill and decode across nodes. Reports say DeepSeek plans a large Ascend 950DT cluster; this is unconfirmed.

Super levers: Prefill-decode disaggregation (MindIE Motor); Ascend NPU kernels; vLLM adaptation via MindIE Turbo (earlier report).

Pros: Full stack on domestic hardware; per-card figures for DeepSeek on older Ascend systems.

Cons: Numbers are Huawei-reported or from Chinese-language secondary sources. Ascend 950 has no measured MindIE result. Not in MLPerf.

Carry over to consumer NVIDIA: Disaggregated prefill and decode scheduling carries over. The hardware does not.

Shallow source: yes; docs read only via earlier report.

### 10. Tenstorrent

How it works: Blackhole chips use a RISC-V and Tensix mesh programmed through TT-Metal. Galaxy systems link 512 chips. Tenstorrent says a 16-Galaxy system decodes DeepSeek-R1-0528 671B at 350+ tok/s per user in Blitz Mode.

Super levers: Tensix mesh; Blitz Mode; RISC-V control cores.

Pros: Public large-model per-user claim with batch range stated.

Cons: Company numbers. Launch-time independent reporting says about 308 tok/s per user. Reviewers say independent reproduction is unclear.

Carry over to consumer NVIDIA: Batch-range disclosure is a good habit to copy. The mesh hardware does not carry over.

Shallow source: partly.

### 11. d-Matrix (Corsair and Raptor)

How it works: Corsair uses in-memory compute with SRAM, claimed at 60,000 tok/s on Llama3 8B in one server (2024). Raptor stacks 3D DRAM on the compute die. Its Hot Chips 2026 numbers are simulated.

Super levers: In-memory compute; 3D-DRAM stacking; batch-indexed simulation.

Pros: Clear memory-bandwidth thesis.

Cons: Raptor is modelled and not shipped (launch planned 2027 per CEO). Two GLM 5.2 claims conflict (2,121 vs 3,000 tok/s per user).

Carry over to consumer NVIDIA: Memory-first thinking carries over. Silicon does not.

Shallow source: partly.

### 12. Positron AI (Atlas, Asimov)

How it works: Atlas is a memory-first inference accelerator. The company claims 280 tok/s per user on Llama 3.1 8B BF16 at 2000 W, against a DGX H200 at 182 tok/s per user and 5900 W.

Super levers: Memory-first design; power-per-user metric.

Pros: Clear power comparison; shipping product.

Cons: One small model, company numbers only, no concurrency. Baseline varies (180 to 182).

Carry over to consumer NVIDIA: Reporting tokens per watt carries over. The chip does not.

Shallow source: partly.

### 13. FuriosaAI (RNGD)

How it works: RNGD is a 180 W PCIe accelerator. LG AI Research ran EXAONE 3.5 32B on a four-card server at batch 1 and reported 60 tok/s at 4K context and 50 tok/s at 32K context.

Super levers: Tokens per kilowatt; air-cooled PCIe form factor; customer-run test.

Pros: Customer-run single-user numbers on a 32B model. Low power.

Cons: Single-user speed is modest. Aggregate 3,200 to 3,300 tok/s (Llama 3.1 8B) is not comparable. No independent test found.

Carry over to consumer NVIDIA: Batch-1 reporting carries over. The chip does not.

Shallow source: partly.

### 14. Rebellions (ATOM, ATOM-Max)

How it works: ATOM-Max is a 350 W PCIe card with 64 GB GDDR6. Rebellions claims better tokens per second per watt than L40S. Servers hold up to eight cards.

Super levers: GDDR6 capacity; per-watt framing.

Pros: Low-power PCIe card; clear specs.

Cons: No model-specific tok/s found. Vendor-only claims.

Carry over to consumer NVIDIA: Per-watt benchmarking carries over. Hardware does not.

Shallow source: yes.

### 15. Qualcomm Cloud AI 100, AI200, AI250

How it works: Cloud AI 100 Ultra is a PCIe inference card with on-die SRAM. AI200 offers 768 GB LPDDR per card in a liquid-cooled rack (2026). AI250 claims 133 TB/s effective bandwidth per card (2027).

Super levers: LPDDR per card; rack density; memory bandwidth per card.

Pros: Academic study (2025) found lower power and some tok/s advantage on 70B-class models.

Cons: The 11.2 vs 7.1 tok/s figure is a secondary summary. AI200 and AI250 have no tok/s claims.

Carry over to consumer NVIDIA: Memory-per-card thinking carries over. The rack does not.

Shallow source: partly.

### 16. Hailo (Hailo-10H)

How it works: A 2.5 W edge accelerator for on-device generative AI. Hailo's whitepaper gives 9.45 tok/s for Qwen2-1.5B-Instruct with 289 ms TTFT.

Super levers: Low-power edge NPU; 2B-class model scope.

Pros: Clear power and memory figures.

Cons: Slow. Vendor-only speed. No 2026 independent test.

Carry over to consumer NVIDIA: Small-model edge serving can carry over. The NPU does not.

Shallow source: partly.

### 17. Together AI

How it works: Together serves open models on its GPU clusters. Its ATLAS adaptive speculator retrains a draft model on live traffic, claiming up to 4x on DeepSeek-V3.1.

Super levers: ATLAS adaptive speculator; serverless and dedicated endpoints.

Pros: Adaptive draft learns from live traffic.

Cons: Speedup sources conflict (4x vs 400%). Primary ATLAS blog and any Turbo product not found.

Carry over to consumer NVIDIA: Adaptive speculative decoding can run on a 5090 in principle. The hosted service cannot.

Shallow source: partly.

### 18. Fireworks AI

How it works: Fireworks hosts open models on GPUs with FireAttention and speculative decoding. Its homepage claims 1000 tok/s with speculative decoding and 15x FireAttention over vLLM.

Super levers: FireAttention; speculative decoding; per-token pricing.

Pros: Strong speed claims; Cursor case study (secondary) reports halved generation latency.

Cons: Vendor and secondary numbers only; model and concurrency unclear.

Carry over to consumer NVIDIA: Speculative decoding carries over. The hosted kernels do not.

Shallow source: yes.

### 19. Baseten

How it works: Baseten runs dedicated model deployments with per-minute billing and invests in serving performance.

Super levers: Dedicated deployments; per-minute billing.

Pros: Enterprise focus.

Cons: Throughput sources conflict (198 vs 485 tok/s). Premium price.

Carry over to consumer NVIDIA: Not applicable.

Shallow source: yes.

### 20. DeepInfra

How it works: DeepInfra serves 150+ open models through a low-cost API on a fixed menu.

Super levers: Low per-token price; fixed model menu.

Pros: Cheapest per token in July 2026 comparison.

Cons: No throughput number found.

Carry over to consumer NVIDIA: Not applicable.

Shallow source: yes.

### 21. Novita AI

How it works: Novita offers a GPU-backed API for open models with low per-token prices.

Super levers: Low per-token price.

Pros: Low price in comparisons.

Cons: No speed data found. Comparison pages undated.

Carry over to consumer NVIDIA: Not applicable.

Shallow source: yes.

### 22. Hyperbolic

How it works: Hyperbolic offers a managed inference API on GPU capacity.

Super levers: Low flat price.

Pros: Competitive price.

Cons: One aggregator gives about 400 tok/s with no model or conditions stated.

Carry over to consumer NVIDIA: Not applicable.

Shallow source: yes.

### 23. OpenRouter

How it works: OpenRouter is a router, not an engine. It sends one OpenAI-compatible request to one of 80+ providers, choosing on latency, throughput and reliability.

Super levers: Single OpenAI-compatible endpoint; per-request provider choice.

Pros: One integration for many models; failover.

Cons: Routing varies per request and critics report latency swings. Source text is third-party; openrouter.ai not fetched.

Carry over to consumer NVIDIA: Routing logic carries over to local servers. The hosted network does not.

Shallow source: yes.

### 24. llm-d

How it works: llm-d is a Kubernetes layer for disaggregated prefill and decode, with KV-aware routing over vLLM or SGLang. Its details come from the earlier report, not re-fetched here.

Super levers: Prefill-decode disaggregation on Kubernetes; KV-aware routing.

Pros: CNCF sandbox; multi-vendor founders (per README).

Cons: Orchestrator only; no speed numbers found.

Carry over to consumer NVIDIA: KV-aware routing carries over to multi-GPU workstations. Kubernetes scale does not.

Shallow source: yes (earlier report).

### 25. TokenSpeed (lightseek)

How it works: Only the title of a Lightseek blog post was seen, through a mirror: "A Speed-of-Light LLM Inference Engine for Agentic Workloads."

Super levers: Not found.

Pros: Name suggests agentic focus.

Cons: No design, numbers, licence or date verified.

Carry over to consumer NVIDIA: Not assessed.

Shallow source: yes; title only.
