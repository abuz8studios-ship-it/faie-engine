# Windows bare-metal GPU inference on two RTX 5090s (no Linux, no WSL)

Date: 2026-11-04. Hardware in scope: 2x GeForce RTX 5090 (32 GB GDDR7, PCIe 5.0 x16, 575 W), 125.6 GB system RAM, Windows 11 Pro 10.0.26300.

Evidence labels used below:
- DOC = primary vendor documentation (Microsoft Learn, NVIDIA docs, engine repo docs), fetched and read.
- SNIPPET = text seen only in a search-result snippet (page itself not fetched or fetch failed).
- FORUM = NVIDIA developer forum or community post, anecdotal.
- SELF = vendor or author self-reported benchmark, not independently checked.
- NOT FOUND = searched, no usable source; or not searched at all (stated as such).

Search and fetch count for this report: 23 web searches and 10 page fetches (33 total). Several fetches failed (Microsoft Learn HAGS page, NVML docs page, TechPowerUp PCIe page returned 404/403), so those claims are snippet-level.

---

## Summary of findings

1. No public, same-hardware Windows versus Linux inference benchmark on RTX 5090 was found. The closest data is on RTX 5080 and mixed setups, and it ranges from a 15-25% Linux lead (single community run) to near parity (MoE model).
2. Two RTX 5090s cannot do GPU-to-GPU peer-to-peer on Windows according to an NVIDIA forum reply. The cards have no NVLink. Multi-GPU therefore means either one model per GPU (data parallel, no shared weights) or splitting across GPUs through host memory.
3. WDDM stays the driver model for these cards. No source found says MCDM works on GeForce. TCC is not available on GeForce.
4. The biggest documented Windows limits are: WDDM scheduling and launch overhead (anecdotal), the TDR watchdog (2 s default, documented), and Windows-side limits on pinned host memory (about 50% of RAM per NVIDIA forum staff reply, not in official docs).
5. Of the engines named, Strata, MegaCapybara and PolyStrata have native Windows installers or builds per their own READMEs. llama.cpp runs natively on Windows (documented build paths). vLLM and SGLang have no official native Windows support found in their docs; community workarounds exist for vLLM only.
6. Honest limit: a user-mode program on Windows can use CUDA normally. It cannot change the WDDM scheduler, lift the pinned-memory cap, or enable P2P on GeForce. Those need a driver or OS change that is outside a consumer setup.

---

## Ranked table of Windows levers

Ranking is by expected impact on single-stream and multi-stream decode for these two cards, based on the evidence above. "Measured gain" is what was actually found, not an estimate.

| Rank | Lever | What it does | Measured gain and source (or "not measured") | Admin or reboot needed | Risk and how to undo | Applies to two RTX 5090s? |
|---|---|---|---|---|---|---|
| 1 | Pick a native-Windows engine that matches the model (Strata, MegaCapybara, PolyStrata, llama.cpp CUDA build) | Runs CUDA inference without WSL or Linux. Engine-specific kernels and speculative decoding. | MegaCapybara README (SELF, GitHub): over 500 tok/s one coding agent on Qwen3.8-27B, RTX 5090 with memory overclocked 20%, "somewhat slower" at stock. PolyStrata release note (SELF, search snippet): 388 tok/s output vs llama.cpp 369 on RTX 5090. Not independently measured. | Install only. Usually no admin. | Unverified vendor claims. Undo: uninstall the engine folder. Keep model files outside the engine folder. | Yes, per-card. Each engine lists single-GPU RTX 5090 support; multi-GPU not documented in the pages read. |
| 2 | Run one full model replica per GPU (data parallel), not one model split across both | Avoids cross-GPU traffic, which Windows cannot do P2P for on GeForce. | Not measured for 5090. Structural fact: no P2P on GeForce (see lever 9). | No | Needs enough VRAM per card for the model. Undo: stop one server. | Yes. This is the only sane two-card pattern on Windows. |
| 3 | Keep GPU0 for display and GPU1 headless (or assign display to iGPU) | Frees GPU1 from desktop compositing and WDDM display work. NVML doc (SNIPPET): a GPU with an attached display must run in WDDM; a headless GPU prefers MCDM where supported. | Not measured. | Display setting change: user-level in Windows Settings, may need reboot. | Changing display routing can break a monitor setup. Undo: restore the display setting. | Yes. |
| 4 | Clock and power limits with nvidia-smi (-lgc, -pl) | Caps clock variation and board power. Can reduce thermal throttling. | Not measured. Community guide says commands need an elevated prompt. NVIDIA support for GeForce on Windows is unclear (forum sources conflict). | Yes, elevated prompt. Driver/card dependent. | Lower power limit lowers throughput. Undo: reset the clock lock and the power limit (exact reset flags not verified here; check nvidia-smi help). | Maybe. Check with nvidia-smi -q -d SUPPORTED_CLOCKS and -q -d POWER on the cards. |
| 5 | Hardware-Accelerated GPU Scheduling (HAGS) on | Moves part of GPU scheduling from the CPU to the GPU (WDDM 2.7+). | Not measured for compute inference. Microsoft Learn HAGS page fetch failed (404). Secondary sources only. | Yes, Windows Settings, reboot likely (not verified). | Little known compute risk. Undo: toggle off in Settings. | Yes, if the driver supports WDDM 2.7+ (RTX 5090 does on current drivers, not verified). |
| 6 | Pinned host memory via cudaHostAlloc, sized under the Windows cap | Faster host-to-device copies for KV offload and weight staging. | FORUM: on Windows 10/11 cudaHostAlloc appears capped near 50% of RAM. Staff reply says Windows sets the limit and the driver cannot override it. Derived: about 62.8 GB on 125.6 GB RAM. Not measured. | No | Over-allocation fails. Undo: free the buffers. | Yes. Cap applies per system, not per card. |
| 7 | Large pages (SeLockMemoryPrivilege + MEM_LARGE_PAGES) | Bigger TLB reach for host-side buffers. | DOC (Microsoft Learn, fetched): needs SeLockMemoryPrivilege via AdjustTokenPrivileges, size is a multiple of GetLargePageMinimum, memory is nonpageable, allocate once at startup. Applies to VirtualAlloc only. Not applicable to cudaHostAlloc per the sources found. Not measured. | Yes: the account must be granted the privilege by an admin. | Nonpageable memory reduces RAM for other apps. Undo: remove the privilege from the account. | Only for engine-owned host buffers, if the engine uses VirtualAlloc. Not for CUDA pinned memory. |
| 8 | Process priority, timer resolution, avoid EcoQoS on the engine process | Keeps the engine out of background efficiency classes. | DOC (Learn SetProcessInformation, search snippet): EcoQoS is for background work and should be avoided for performance-critical tasks. timeBeginPeriod behavior since Windows 10 2004 comes from a secondary source. Not measured for LLM decode. | Usually none for own process. | Higher timer resolution can raise idle power. Undo: timeEndPeriod / restore default. | Yes. |
| 9 | Peer-to-peer between the two cards | Direct GPU-to-GPU copies, which would speed split-model inference. | FORUM (NVIDIA forum thread 326776, staff-style reply dated 2025-03-13, search and fetch): "p2p is not supported for GPU<->GPU P2P" for RTX 50-series. Not supported on this hardware per that reply. | Not applicable | Not applicable | No. |
| 10 | Driver model change to TCC or MCDM | Lower launch overhead (forum anecdote, see Q2). | NOT FOUND for GeForce. NVML doc (SNIPPET): MCDM is preferred only when no display is attached and only where the architecture supports it. Attempts to set an unsupported model return NOT_SUPPORTED. | Yes, admin | Would break display; likely unsupported. Undo: nvidia-smi -dm 0 (per Dell KB). | No for GeForce, not confirmed. |
| 11 | Resizable BAR / BAR1 check | Lets the CPU map more VRAM, which helps host-to-device copy patterns. | NOT FOUND for 5090 numbers. Only general mechanism and forum notes. Check with nvidia-smi -q for BAR1. | BIOS change: admin-level | BIOS change risk. Undo: disable in BIOS. | Yes if the board supports it. |
| 12 | Unbuffered file IO (FILE_FLAG_NO_BUFFERING) for model loading | Avoids double caching when reading multi-GB weights. | DOC (Learn File buffering, fetched via search snippet): transfers must be multiples of the sector size; buffers should be sector-aligned. Not measured for model load time. | No | Misaligned reads fail. Undo: remove the flag. | Yes. |
| 13 | IoRing (Windows file IO ring) | Batched async file IO. | DOC (Learn ioringapi, snippet): API exists with CreateIoRing and friends. OS availability: community sources say Windows 11 and Server 2022 (SECONDARY). Not measured. | No | Newer API, fewer examples. | Yes, for loader code only. |
| 14 | Windows power plan (High performance or Ultimate) and core parking | Stops the CPU from parking cores during feeding threads. | NOT SEARCHED. Not measured. | Admin for some plan changes | Higher idle power. Undo: switch back. | Yes. |
| 15 | Processor groups and thread affinity (SetThreadGroupAffinity) | Keeps worker threads on one NUMA-like group. | DOC (Learn snippet): on systems with more than 64 processors, Windows 11 and Server 2022 span affinity across all groups by default. Not measured. | No | Wrong pinning can slow things. Undo: reset affinity. | Yes, only for CPU threads. |
| 16 | Defender exclusions for model folder and engine folder | Stops real-time scanning of multi-GB files. | NOT SEARCHED. Not measured. | Admin | Security cost: excluded paths are not scanned. Only exclude folders you control. Undo: remove the exclusion. | Yes. |
| 17 | Shut down background services that use GPU or CPU | Reduces interference with decode latency. | NOT SEARCHED. Not measured. | Admin for services | Can break apps you need. Undo: restart services. | Yes. |
| 18 | Linux or WSL2 | Engines where Linux is the only tested path. | Excluded by the brief. | n/a | n/a | n/a |

Note on levers 4 and 10: the commands and flags are documented in nvidia-smi help and the NVML docs. The full NVML page fetch failed (404), so NVML statements here are from search snippets.

---

## 1. What Linux gives inference engines that Windows does not, and the measured gap

Documented facts found:
- The Windows GPU driver model for compute on GeForce is WDDM. TCC is not available on GeForce (forum, 2010s era, and Dell KB summary). MCDM for GeForce: not confirmed (see Q2).
- Engines in the native-Windows list above run fine on WDDM, so the gap is not a blocker for single-user inference.

Measured gaps found (none on RTX 5090 with two cards):
- llama.cpp, Llama 3.1 70B Q4_K_M, RTX 5080, Windows 11 vs Lubuntu 26.04 (COMMUNITY, LocalLLaMA post, reported by a secondary site, one run per OS): Linux averaged 128 tok/s (low 112); Windows averaged 108 tok/s (low 89). That is about 15-25% in Linux's favor. Source: https://ai-radar.it/article/llm-on-premise-windows-11-e-linux-parita-di-performance-con-llama-cpp-per-i-modelli-moe?lang=en (Italian article, English page) and the Phoronix note in the same search.
- Qwen 3.5 122B MoE on RTX 5080 plus two RTX 5060 Ti, Windows vs Linux: near parity (Windows 300 PP / 28 TG; Linux 290 PP / 28.5 TG). Same ai-radar source. WSL showed a drop in that source.
- Phoronix (Radeon RX 9070 XT, Vulkan, 2025): Linux generally ahead; full numbers not retrieved. https://www.phoronix.com/review/llama-cpp-windows-linux
- Measured gap for RTX 5090: NOT FOUND.

Other Linux-specific features that matter for inference: NVLink (absent on 5090, see Q4), P2P (not supported on GeForce on Windows per NVIDIA forum, see Q4), and host-side tuning that Linux exposes more directly (huge pages, io_uring, NUMA tools). Those are not measured in the sources found.

## 2. WDDM versus Linux driver

Documented (Microsoft Learn, fetched):
- TDR (Timeout Detection and Recovery). TdrDelay default 2 s: "Specifies the number of seconds that the GPU can delay the preempt request from the GPU scheduler. TdrDelay is effectively the timeout threshold." TdrDdiDelay default 5 s. TdrLimitTime 60 s, TdrLimitCount 5. TdrLevel default 3 (recover). Source: https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys
- Microsoft says these keys are "for testing or debugging purposes only during the driver development process" and "End users shouldn't manipulate these registry keys."
- Undo for any change: delete the value. Cost of raising TdrDelay: a truly hung GPU takes longer to recover. Third-party sources recommend about 60 s; they are not Microsoft guidance.

Documented via search snippet (NVML, page fetch failed):
- A GPU can run in WDDM, MCDM or WDM (TCC). A display attached forces WDDM. MCDM is preferred without a display. TCC is deprecated. Unsupported model switches return NOT_SUPPORTED. Source: docs.nvidia.com NVML device queries (snippet only).

Secondary (search snippet):
- HAGS requires a GPU and driver supporting WDDM 2.7 or higher, introduced with Windows 10 version 2004. Driver version numbers in the sources conflict (NVIDIA 450.12 vs 451.48), so no version is given here.

Forum and community (anecdotal):
- Per-launch cost: a null kernel on Linux or TCC about 5 us; with synchronize about 20 us (forum reply). On WDDM, users report 5-25 us per launch with more spikes, and some launches near 50 us. One NVIDIA-side comment calls about 25 us average "perfectly normal" under WDDM. Source: https://forums.developer.nvidia.com/t/assessing-the-impact-of-high-launch-latency-in-cuda-applications/359452 and https://forums.developer.nvidia.com/t/very-slow-kernel-launches/37345 (search snippets). Not a controlled benchmark.
- CUDA graphs: the CUDA graphs option for llama.cpp is GGML_CUDA_GRAPHS (community build script). The upstream build docs fetched do not list it, so the default is NOT FOUND. CUDA graphs reduce per-launch overhead by replaying a captured launch sequence; the WDDM-specific effect on graph replay was NOT FOUND in sources.
- Compute-only driver mode for consumer RTX: NOT FOUND. Search results show TCC is a data-center or workstation feature and MCDM support on GeForce is unconfirmed.
- ECC: consumer GeForce does not expose ECC (netdata guide, forums). Notebookcheck reports the RTX 5090 dropped the soft-ECC toggle that the 3090 Ti and 4090 had. Secondary.
- Power and clock locking: nvidia-smi -lgc, -lmc, -pl exist. GeForce support is mixed in the sources (forum: "Supported on Maxwell-based GeForce" vs a guide saying Volta and later may return Not Supported). Power limit range is given per card (-q -d POWER). Not verified against NVIDIA docs.

## 3. Memory: large pages, AWE, VirtualLock, pinned memory, BAR1, NUMA

Documented (Microsoft Learn Large-Page Support, fetched):
- Obtain SeLockMemoryPrivilege via AdjustTokenPrivileges, get minimum size with GetLargePageMinimum, allocate with MEM_LARGE_PAGES in VirtualAlloc. Size and alignment must be multiples of the large-page minimum.
- Memory is nonpageable and always resident. Not part of the working set. Not subject to job limits. Reserve and commit in one operation. Allocate once at startup because fragmentation can make later allocations hard.
- These rules are for VirtualAlloc. They do not describe CUDA's pinned allocator.

Search snippets:
- AWE, VirtualLock: not searched. NOT FOUND in this report.

Forum and community:
- cudaHostAlloc on Windows 10/11 appears capped around 50% of system RAM, regardless of allocation shape. NVIDIA staff reply in the thread: the limit is managed by Windows, the driver cannot override it, and the figure is not always 50%. Source: https://forums.developer.nvidia.com/t/change-limit-of-50-for-cudahostalloc-pinned-memory-on-windows-10-11/228235 (snippet). Derived for this machine: about 62.8 GB of the 125.6 GB could be pinned. That is arithmetic on an anecdotal cap, not a verified number.
- SeLockMemoryPrivilege does not appear in any source as a way to raise the CUDA pinned limit. Not found.
- cudaHostRegister on Windows: a single user reports out-of-memory once pinned memory is about half of physical RAM. The API page (mirrored in a Rust crate doc, snippet) says it is supported only on devices with cudaDevAttrHostRegisterSupported. cuMemHostRegister: same behavior per the driver API cross-reference (snippet). Not fetched from NVIDIA docs.
- Write-combined memory: NOT SEARCHED. NOT FOUND.
- BAR1 and Resizable BAR: ReBAR is enabled by driver for RTX 30 series and newer (TechPowerUp snippet). The RTX 5090's BAR1 size was NOT FOUND. Check with nvidia-smi -q.
- NUMA: NOT SEARCHED for this report. Single-socket vs dual-socket layout of the 125.6 GB is unknown. NOT FOUND.

## 4. Multi-GPU on Windows: P2P, NVLink, GPUDirect, cuMemcpyPeer, PCIe lanes

- NVLink: RTX 5090 retail listings mark NVLink or multi-GPU technology as unavailable (Puget Systems and ASUS listings, snippets). A Level1Techs forum thread says the 4090 and 5090 have no NVLink, and the 3090 was the last consumer card with it (forum). Documented as absent.
- P2P on GeForce Windows: NVIDIA forum thread 326776 (fetched): the only reply on RTX 5090 P2P, dated 2025-03-13, says "p2p is not supported for GPU<->GPU P2P" and calls RTX 50-series "Geforce GPU series." Recommends simpleP2P to check. Page does not label the author's role.
- A longtime NVIDIA forum contributor says TCC on Windows was the only route to peering and GeForce was always restricted on Windows (forum, old). Linux P2P on some consumer setups is reported by users; that is not supported by this report for Windows.
- cudaDeviceEnablePeerAccess: the return code is the arbiter (forum). Test with cuda-samples simpleP2P or p2pBandwidthLatencyTest on your own machine. Do not run it on production without a plan. (This is a test, not a setting change.)
- cuMemcpyPeer behavior: when P2P is off, the copy routes through host memory. Not separately measured in sources found.
- GPUDirect (RDMA or storage): NOT FOUND for GeForce on Windows.
- PCIe lanes: RTX 5090 is PCIe 5.0 x16 (retailer and TechPowerUp snippets). It is backward compatible. Lane count per slot depends on the motherboard, which was NOT SEARCHED. TechPowerUp gaming PCIe scaling page fetch failed (403), so no measured scaling was retrieved.

## 5. Storage: IoRing, DirectStorage, unbuffered IO, mapped files versus io_uring

- IoRing: Microsoft Learn ioringapi reference exists with CreateIoRing, SubmitIoRing, GetIoRingInfo, QueryIoRingCapabilities, BuildIoRingReadFile (snippet). OS availability (Windows 11 and Server 2022) comes from a third-party Rust crate doc (SECONDARY). Not measured for model loading.
- FILE_FLAG_NO_BUFFERING: Microsoft File buffering doc (snippet): sizes must be multiples of the volume sector size; buffers should be sector-aligned; logical sector size from GetDiskFreeSpace; physical from IOCTL_STORAGE_QUERY_PROPERTY. VirtualAlloc gives page-aligned buffers. Not measured.
- DirectStorage: NOT SEARCHED for this report. Not measured.
- Mapped files versus io_uring: io_uring is Linux-only. Windows equivalent is IoRing (file IO only, per secondary source) and mapped file IO (CreateFileMapping). No measured comparison found.

## 6. CPU: pinning, processor groups, MMCSS, timer, power plan, core parking, EcoQoS, Defender, services

Documented (search snippets from Learn):
- SetThreadGroupAffinity restricts a thread to one processor group, which becomes its primary group. On systems with more than 64 processors, Windows 11 and Server 2022 span process and thread affinity across all groups by default.
- EcoQoS: opting in classifies a process as EcoQoS, which lowers frequency or moves work to efficiency cores. Microsoft says to avoid it for performance-critical foreground work. IGNORE_TIMER_RESOLUTION lets the OS ignore timer requests.
- timeBeginPeriod since Windows 10 2004: the OS applies the highest resolution requested by any process, not a global change (secondary source quoting MSDN).

Not searched for this report (stated, not claimed): MMCSS (Multimedia Class Scheduler Service) tuning, core parking settings, Windows power plan details, Efficiency mode in Task Manager beyond EcoQoS, Defender exclusion rules, and which background services hurt latency. All are NOT FOUND in this report, not "not applicable."

Security and stability costs to state:
- Defender exclusions reduce scanning of excluded paths. Only exclude folders you control, and undo after use.
- TdrDelay increases mean slower recovery from a hung GPU.
- Large pages make memory nonpageable, which reduces what other apps can use.
- Disabling services can break apps. Stop only what you have checked.

## 7. Which public engines run natively on Windows, and how others get around Linux

| Engine | Native Windows? | Evidence | Notes |
|---|---|---|---|
| llama.cpp | Yes (build path documented) | DOC: docs/build.md covers Windows CPU (Visual Studio 2022), Vulkan, HIP. CUDA build is "cmake -B build -DGGML_CUDA=ON" with CUDA toolkit installed. Upstream Windows CUDA binary availability not confirmed (one community source says upstream does not ship them; verify). | Native builds are common. No documented Windows-vs-Linux performance page. |
| Strata (Niko1221/Strata) | Yes | Fetched README: Windows installer (Strata-0.2.9-windows-x64-setup.exe), no WSL mention. Listed GPUs include RTX 20/30/40/50. Engine downloaded at first start. | Benchmarks on the page are for DeepSeek V4.1 Flash on other GPUs and Strix Halo, not Qwen3.8 Flash-Next on 5090. Engine backend version not named. |
| PolyStrata (VecSzn/PolyStrata) | Yes | Search snippet: runs on Windows or Linux, Windows zip build, RTX 5090 release notes (SELF): 388 tok/s vs llama.cpp 369; 30K prompt read at 23,400 tok/s. | Built on Strata per its description. Not fetched. |
| FreeToken (FlashML-org/FreeToken) | Yes (desktop app for Windows and Linux, per search snippet) | SELF: 77-83 tok/s Qwen3.6-35B-A3B; 22-25 tok/s DeepSeek-V4-Flash on RTX 5090. Apache-2.0 per snippet. One review calls the PyPI package beta. | Not fetched. Not linked to PolyStrata by any source. |
| MegaCapybara (perkel666/MegaCapybara) | Yes | Fetched README: Windows 11 x64 native, Linux and WSL2 also listed. Requires RTX 5090 and driver R580 or newer. MIT. Source to be published later. | Speed claims are SELF and depend on setup (memory overclock). Two numbers for 8-agent Tiny differ within the README. |
| Project Maya | NOT FOUND | Public search returned no result for "Project Maya" as an inference engine. | Not searched further. |
| vLLM | No official native Windows in docs | DOC: docs.vllm.ai install page lists hardware platforms (NVIDIA CUDA, AMD ROCm, Intel XPU, Apple Silicon, CPU) and does not mention Windows. Community build: aivrar/vllm-windows-build (unofficial, author-maintained). Release notes cited say NCCL unavailable on Windows, so multi-GPU is not supported in that build. | Workaround without Linux exists only as an unofficial build. Missing FlashInfer, FlashAttention 3/4 and others (per author post). |
| SGLang | No official native Windows support found | SECONDARY: guides and Mini-SGLang docs say Linux or WSL2. Official SGLang install page fetch was not retrieved. | Not verified against official docs. Treat as Linux/WSL only until checked. |

Answer to "how others get around that": for vLLM, an unofficial Windows wheel build exists. For SGLang, no non-Linux route was found except WSL2, which is excluded here.

## 8. How far "bare metal on Windows" can honestly go

What user-mode code can do on Windows, with documented APIs:
- Allocate device memory, launch kernels, and copy host-device through CUDA (driver and runtime API).
- Allocate pinned host memory with cudaHostAlloc, subject to the Windows cap (about 50% of RAM per forum, not a documented number).
- Set thread affinity and priority, use large pages if the account holds SeLockMemoryPrivilege, use unbuffered file IO, and use IoRing for file reads.
- Run nvidia-smi for clocks and power limits if the card and driver allow it, from an elevated shell.

What needs a driver or kernel-mode component:
- Changing the GPU scheduler or TDR behavior: TdrDelay and related keys are registry keys read by the WDDM kernel stack. They are documented as development-only.
- Changing the driver model (WDDM, MCDM, TCC): set through the driver and nvidia-smi, only where the architecture supports it.
- Lifting the cudaHostAlloc cap: controlled by Windows memory management, not by the CUDA driver (NVIDIA staff reply, forum). Not an app-level setting.

What is impossible or unavailable on these consumer cards, per sources found:
- GPU-to-GPU P2P across the two 5090s on Windows (NVIDIA forum, 2025). No NVLink.
- TCC mode on GeForce (not available). MCDM on GeForce (not confirmed).
- ECC on the 5090 (no exposed ECC toggle, per Notebookcheck snippet).
- GPUDirect RDMA on GeForce on Windows: NOT FOUND, treat as unavailable.

Honest limit of "bypass Linux": the Windows gap is real in some measurements (community 15-25% on a 5080, near parity on MoE) but not measured on 5090. The remaining gaps that matter for two 5090s, P2P and driver scheduling, cannot be removed from user mode. The practical path is one replica per GPU, native-Windows engine, and careful host memory sizing.

Cost notes for any setting above:
- TdrDelay: longer GPU hang recovery.
- Defender exclusions: unscanned folders.
- Large pages: reduced pageable memory for the whole system.
- Clock or power limits: lower peak throughput.
- HAGS: no security cost found; a stability issue on some drivers is possible (not verified).

---

## What could not be found

- Any Windows vs Linux inference benchmark on two RTX 5090s, or on one RTX 5090.
- A Microsoft Learn or NVIDIA doc statement that MCDM applies to GeForce RTX 50-series.
- The official Microsoft Learn HAGS page (fetch returned 404). Driver version numbers for HAGS conflict across sources.
- NVML documentation text (fetch returned 404). NVML statements here are from snippets.
- RTX 5090 BAR1 size and any ReBAR measurement for llama.cpp or CUDA.
- cudaHostAlloc cap in an official NVIDIA or Microsoft document. Only forum staff replies found.
- cuMemHostRegister behavior on Windows in NVIDIA's own docs (only mirrored snippets).
- NUMA, write-combined memory, AWE, VirtualLock, DirectStorage, MMCSS, core parking, Defender rules, service tuning: NOT SEARCHED in this report.
- PCIe lane allocation for two x16 slots on a given motherboard.
- PCIe scaling measurements for RTX 5090 (TechPowerUp page returned 403; gaming results only anyway).
- Official SGLang and vLLM Windows status pages (vLLM docs fetched: no Windows mention; SGLang not retrieved).
- Project Maya: no public source found.
- Upstream llama.cpp GGML_CUDA_GRAPHS default and whether upstream publishes Windows CUDA binaries.
- Independent verification of MegaCapybara, PolyStrata or FreeToken speed claims. All are self-reported.

## Notes on sources and handling

- No search or fetched page addressed the assistant directly with instructions. Search results carried a generic "REMINDER" line about citing sources; that was treated as formatting only.
- No local paths or private details were put into search queries. Public names only (Strata, MegaCapybara, PolyStrata, FreeToken, vLLM, SGLang, llama.cpp). Project Maya was searched by its public name only.
- No Windows settings were changed, nothing was installed or run, and nothing was posted or published.
- Per the no-public-posting rule for the FAIE engine, this file stays local.

## Sources (primary first)

- Microsoft Learn, TDR registry keys (fetched): https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys
- Microsoft Learn, Large-Page Support (fetched): https://learn.microsoft.com/en-us/windows/win32/memory/large-page-support
- Microsoft Learn, File buffering (snippet): https://learn.microsoft.com/en-us/windows/win32/fileio/file-buffering
- Microsoft Learn, ioringapi (snippet): https://learn.microsoft.com/en-us/windows/win32/api/ioringapi/
- Microsoft Learn, SetThreadGroupAffinity (snippet): https://learn.microsoft.com/en-us/windows/win32/api/processtopologyapi/nf-processtopologyapi-setthreadgroupaffinity
- Microsoft Learn, SetProcessInformation (snippet): https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation
- llama.cpp docs/build.md (fetched): https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- vLLM installation docs (fetched, no Windows mention): https://docs.vllm.ai/en/latest/getting_started/installation/
- NVIDIA NVML device queries (snippet; fetch 404): https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html
- NVIDIA forum, P2P issue with two RTX 5090s (fetched): https://forums.developer.nvidia.com/t/p2p-issue-using-two-rtx-5090-gpus/326776
- NVIDIA forum, cudaHostAlloc 50% cap (snippet): https://forums.developer.nvidia.com/t/change-limit-of-50-for-cudahostalloc-pinned-memory-on-windows-10-11/228235
- NVIDIA forum, MCDM vs TCC (snippet): https://forums.developer.nvidia.com/t/will-microsoft-windows-mcdm-improve-the-wddm-vs-tcc-situation/310058
- NVIDIA forum, kernel launch latency (snippet): https://forums.developer.nvidia.com/t/assessing-the-impact-of-high-launch-latency-in-cuda-applications/359452
- Dell KB on nvidia-smi driver model (snippet): https://www.dell.com/support/kbdoc/en-ca/000195702/nvidia-control-panel-missing-options-in-windows-server
- ai-radar.it, Windows vs Linux llama.cpp (secondary, snippet): https://ai-radar.it/article/llm-on-premise-windows-11-e-linux-parita-di-performance-con-llama-cpp-per-i-modelli-moe?lang=en
- Phoronix, llama.cpp Windows vs Linux (snippet): https://www.phoronix.com/review/llama-cpp-windows-linux
- Strata README (fetched): https://github.com/Niko1221/Strata
- PolyStrata release note (snippet): https://github.com/VecSzn/PolyStrata/releases/tag/v0.1.44.1-poly.3
- FreeToken, secondary reports (snippets): https://wavect.io/blog/freetoken-ai-inference-engine-review/ and https://runtimewire.com/article/freetoken-284b-model-rtx-5090-system-memory
- MegaCapybara README (fetched): https://github.com/perkel666/MegaCapybara
- aivrar/vllm-windows-build wiki (snippet, unofficial): https://github.com/aivrar/vllm-windows-build/wiki
- Level1Techs forum, RTX 5090 NVLink (snippet): https://forum.level1techs.com/t/rtx-5090-nvlink/226161
- Notebookcheck, RTX 5090 drops VRAM ECC (snippet): https://www.notebookcheck.net/Nvidia-GeForce-RTX-5090-departs-from-RTX-3090-Ti-and-RTX-4090-flagship-tradition-drops-VRAM-ECC-for-pro-workloads.958141.0.html
