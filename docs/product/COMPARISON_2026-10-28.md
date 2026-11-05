# FAIE2 against the field — 2026-10-28

Private, local only. Nothing here is posted or published.

**Read this first.** Our numbers were measured on this machine (RTX 5090 × 2, Windows 11). Most rival numbers
below are published by other people, on other models, quantizations and prompts. One head-to-head has been run here:
FAIE2 against llama.cpp, on the same files, twice (§0). Each other rival is marked with where its number came from.

## Bottom line

- **Single-user speed on this box: FAIE2 is ahead** of llama.cpp on the same model files (27B: **1.58× under thinking
  load, measured twice on 2026-10-28**; 1.44× mean on the 2026-10-26 speculative runs, 1.2–1.75× by category), and its
  output is bit-identical with and without speculation.
- **Serving many users: FAIE2 is well behind.** It runs one request at a time: with 8 simultaneous requests the last
  one waits 11.1 s (§0). vLLM and SGLang are built for
  continuous batching across many users, and that alone decides any multi-user comparison. Batching is not built
  (HANDOFF open item 2).
- **Breadth: FAIE2 is far behind.** It runs two Qwen3.8 models on two RTX 5090s, on Windows, and nothing else.
  llama.cpp, LM Studio, vLLM and SGLang run a huge range of models.
- **Rival speed numbers cannot rank the engines yet.** Quantization differs (NVFP4 is about 4-bit, our 27B is Q6_K
  at 20.9 GB), and so do prompt length, thinking mode and whether a drafter was used. See §4.

## 0. Measured here: FAIE2 vs llama.cpp, 2026-10-28 15:29–15:48

Same files (Qwen3.8-27B Q6_K + Q8_0 DFlash2 drafter), GPU0 alone, greedy, thinking on, 8 real tasks of up to
2,048 tokens. Each engine ran the full suite twice. llama.cpp: DFlash2 build b10510, KV q8_0, ubatch 256, one slot.
Script `tests\load_test.py`; results `tests\load_result_*_h2h_r1.json` / `_r2.json`; report `tests\h2h_report.py`.

| Task | llama.cpp r1 / r2 | FAIE2 r1 / r2 | FAIE2 ÷ llama.cpp |
|---|---:|---:|---:|
| code | 155.4 / 158.2 | 187.9 / 195.5 | 1.22× |
| math | 176.4 / 177.7 | 308.5 / 316.6 | 1.77× |
| logic | 137.2 / 138.9 | 204.1 / 210.0 | 1.50× |
| structured | 126.2 / 130.5 | 217.1 / 222.5 | 1.71× |
| Arabic | 85.8 / 84.8 | 171.9 / 175.8 | **2.04×** |
| debug | 108.0 / 105.6 | 162.5 / 166.9 | 1.54× |
| science | 111.2 / 111.3 | 184.7 / 189.1 | 1.68× |
| plan | 97.4 / 98.9 | 140.9 / 144.4 | 1.45× |
| **all, tok/s** | **114.3 / 114.6** | **177.7 / 183.9** | **1.58×** |

- **Lossless:** FAIE2's speculative output equalled its plain greedy output for all 2,048 tokens on code and Arabic,
  in both rounds. Both rounds produced exactly 26,864 tokens; llama.cpp produced 25,884 both times. The engines
  differ at near-ties, and on 2026-10-26 float64 sided with FAIE2 (DESIGN.md §5e).
- **GPU0:** llama.cpp at the 574–575 W power limit, 2,550–2,617 MHz; FAIE2 at 483–491 W, 2,782–2,805 MHz,
  99% busy. FAIE2 is faster while drawing ~85 W less.
- **Reproduces 2026-10-26:** 178.6 vs 116.3 then; 180.8 vs 114.4 (means) now.

**Concurrency** (`tests\concurrency_h2h.py`): N requests sent together, 256 tokens each, two runs. Both servers
are in their one-slot setup. llama.cpp's multi-slot mode (`--parallel N`) was not tested.

| N at once | FAIE2 total time (r1 / r2) | FAIE2 last reply | llama.cpp total time | llama.cpp last reply |
|---:|---:|---:|---:|---:|
| 1 | 1.93 / 1.75 s | — | 2.48 / 2.31 s | — |
| 4 | 4.36 / 4.34 s | 4.36 / 4.34 s | 8.58 / 8.59 s | 8.58 / 8.59 s |
| 8 | 11.08 / 11.14 s | 11.07 / 11.14 s | 19.30 / 19.11 s | 19.30 / 19.11 s |

The last reply arrives at the very end of the run for both engines: each serves one request at a time. FAIE2's lead
here is its per-request speed, not batching. vLLM and SGLang would process these requests together; that is the gap.

## 1. What FAIE2 measured here (our record)

| Setup | Engine | Result | Measured | Source |
|---|---|---|---|---|
| Qwen3.8-27B Q6_K, GPU0, greedy, 4 categories | FAIE2 spec | **242.3 tok/s mean** (code 296, structured 301, translation 255, prose 117) | 2026-10-26, lossless vs plain greedy | DESIGN.md §5d |
| Same files | llama.cpp DFlash2 | 168.7 mean (code 213, structured 221, translation 146, prose 95) | same | DESIGN.md §5d |
| Same files, thinking on, 8 real tasks, 2 rounds, GPU0 full load | FAIE2 now | **178.6 tok/s** | 2026-10-26 | DESIGN.md §5e |
| Same files, thinking on, 8 real tasks, 2 rounds, GPU0 full load | llama.cpp DFlash2 | 116.3 tok/s (at the 574 W power limit) | 2026-10-26 | DESIGN.md §5e |
| Qwen3.8-27B Q6_K, plain decode | FAIE2 / llama.cpp | 52–55 / 57.2 tok/s | 2026-10-26 | DESIGN.md §5d, oracle bench |
| Qwen3.8-Flash-Next (MoE), both cards, serving now, edit rename, 559 tokens | FAIE2 plain | **179.8 / 179.8** tok/s | 2026-10-28 13:23 (twice) | Benchmark tab |
| Same | FAIE2 speculative | **381.1 / 390.7** tok/s, hash identical to plain | 2026-10-28 13:23 (twice) | Benchmark tab |
| Flash-Next prompt reading | FAIE2 | 890–935 tok/s | 2026-10-27/28 | FN_REPORT, gate proofs |
| Tool calling, 8 cases | FAIE2 / llama.cpp | 8/8 each, identical calls | 2026-10-26 | DESIGN.md §7 |

Honest notes on our own numbers:
- Plain decode on the 27B differs by harness (52.9 in the spec table, 54.6 in the Phase 3 table). Both are real;
  the 57.2 llama.cpp figure is the oracle bench.
- Flash-Next plain (~180) matches the community's Flash-Next figure on a 5090 (Strata, 179/176/165 tok/s at
  4K/32K/128K, DESIGN.md §7). The 390 speculative figure has no published comparison.
- Thinking-on load tests use 2,048-token budgets; the spec table uses 512.

## 2. Published numbers for the others (Qwen3.8-27B, RTX 5090 unless noted)

These are not measured here. Quantization and workload are listed so the gaps stay visible.

| Engine | Plain tok/s | With drafter / MTP | Quant | Workload | Source |
|---|---|---|---|---|---|
| vLLM (NVFP4 checkpoint, tuned for 5090) | 81.6 | 155.8 | NVFP4 (~4-bit) | not stated on the card | [Gittensor model card](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4) |
| vLLM | 86.8 | – | NVFP4 | 256-token answers, thinking off | DESIGN.md §7 (web, 2026-10-26) |
| SGLang 0.5.18 | 85.8 | 161.7 | NVFP4 | 256-token answers, thinking off | DESIGN.md §7 (web, 2026-10-26) |
| SparkInfer 0.5.5 | 97.1 | 264.8 (DSpark) | NVFP4 | 256-token answers, thinking off | DESIGN.md §7 (web, 2026-10-26) |
| llama.cpp + MTP | – | ~142 avg (bursts ~170) | not stated | not stated | [DataCamp](https://www.datacamp.com/tutorial/how-to-run-qwen3-8-27b-locally) |
| llama.cpp + MTP, Win11, Core Ultra 9 285K | – | 131 | not stated | not stated | [GameGPU](https://en.gamegpu.com/news/zhelezo/nvidia-uskorila-lokalnyj-ii-na-rtx-5090-do-200-tokenov-v-sekundu) |
| Community, 4K context (low confidence) | ~75 | – | not stated | unclear whether MTP was on | [Hardware Corner](https://www.hardware-corner.net/qwen3-8-27b-hardware-tests/) |
| LM Studio | no reliable figure | no reliable figure | — | — | Only a vendor-style guide ("35+ tok/s on a 4090", no method) |

Our own FAIE2 27B row, for comparison: plain ~53–57 on Q6_K, spec 242 mean on 512-token answers.
Plain decode is limited by how many bytes the GPU reads per token. The NVFP4 checkpoint is about 15–16 GB and our
Q6_K is 20.9 GB, roughly 30% less data. That explains part of the gap (82–97 vs 53–57 tok/s), but not all of it.
We have not measured what share of the rest is kernel efficiency. Do not read the plain gap as either a kernel
win or a loss.

## 3. The tools, one by one

**vLLM** — serving engine: PagedAttention, continuous batching, OpenAI-compatible API. Linux-first.
- Windows: no official build. A third-party guide from May 2026 says there is no roadmap for one and recommends WSL2
  ([dasroot](https://dasroot.net/posts/2026/05/run-vllm-natively-windows-without-wsl/)). A community fork ships
  native Windows wheels, labelled experimental, for Blackwell cards
  ([SystemPanic](https://github.com/SystemPanic/vllm-windows/releases)).
- Against FAIE2: vLLM wins anything with more than one user, and runs far more models. FAIE2 is faster per stream on
  our own files. We have not measured vLLM on this machine.
- Not installed here. The `vllm` module is not importable from our Python.

**SGLang** — serving engine with a radix prefix cache and continuous batching. Linux-first.
- Windows: not verified. The searches found no native Windows install guide.
- Against FAIE2: same class of tool as vLLM. Its published 27B numbers (85.8 / 161.7) are the closest like-for-like
  to our spec column, but the quantization and workload differ.

**Modular MAX / Mojo** — MAX is Modular's serving stack, Mojo its language. Mojo 1.0 entered beta in May 2026
([Modular 26.3](https://www.modular.com/blog/modular-26-3-mojo-1-0-beta-max-video-gen-and-more)). MAX 26.4 added
Apple GPU support ([Modular 26.4](https://www.modular.com/blog/modular-26-4-sota-moe-serving-model-bringup-via-agent-skills-mojo-beta-2-and-more)).
- Windows NVIDIA support: none found. Published 5090 numbers: none found.
- Against FAIE2: no comparison is possible yet. We only learned the graph-fusion ideas from it (DESIGN.md §6); no code is copied.

**llama.cpp** — the GGUF runtime, C++, with an OpenAI-compatible server. Runs on Windows, Linux, Mac and CPU.
- The reference for correctness: our oracle gates compare against it.
- Against FAIE2: FAIE2 is about 1.5× faster on the same 27B files under load. llama.cpp is far broader: models,
  quantizations, platforms and community. Its batched kernels round differently from its single-token kernel, so
  greedy output can flip on near-ties (DESIGN.md §4, issue #27407). FAIE2 is bit-identical across batch sizes.

**LM Studio** — desktop GUI for running local models; on Windows it runs llama.cpp underneath.
- Installed folder exists at `C:\Users\wirec\AppData\Local\Programs\LM Studio`. I could not read its version this session.
- Against FAIE2: it is a front end. Its speed is its backend's, so for the same GGUF it should land near llama.cpp,
  which FAIE2 beats here. It wins on ease: model browser, one-click downloads, no command line. We have not run it.

**AnythingLLM** — RAG and agent workspace app, not an inference engine. Installed here, version 1.15.0.0, not running.
- Against FAIE2: not a competitor. It is a client that sits on top of a backend. Whether it accepts FAIE2's endpoint
  as a custom OpenAI-compatible server is untested.

**Unsloth** — fine-tuning and training library, with GGUF export. The `unsloth` package imports here.
- Against FAIE2: different job. FAIE2 does not train. Unsloth's speed claims are about training.
- Unsloth Studio (desktop) is not installed. The search found nothing on it.

## 4. Why the numbers can't rank the engines yet

1. **Quantization.** NVFP4 (~4-bit) vs Q6_K (6-bit) changes bytes per token by about 30%, which shifts plain speed by a similar amount.
2. **Workload.** Answer length (256 vs 512 vs 2,048 tokens), thinking on or off, and prompt category all move
   speculative throughput a lot. Our prose result is 117 and our code result is 296 on the same engine.
3. **Drafter.** DFlash2, MTP and DSpark are different drafters with different acceptance rates.
4. **Concurrency.** One user vs many users is not comparable at all.

A fair test needs all four held constant. §6 sets out how.

## 5. Where FAIE2 is behind

- **Concurrency.** One request at a time as far as the record shows. Continuous batching is not built.
- **Models.** Two Qwen3.8 models. No vision, no other families, no other quantizations beyond the ones our kernels
  implement (IQ2/IQ3/Q6/Q8 and the drafter formats).
- **Context.** The Flash-Next server runs at `--ctx 16384`. vLLM and SGLang handle 128K–256K.
- **Hardware.** Two RTX 5090s on Windows. No AMD, Apple or CPU path in the engine itself.
- **API.** OpenAI-compatible only. Anthropic `/v1/messages` is Phase D, not built.
- **Security.** Loopback only, no authentication. Fine on this box, wrong for a network.
- **Ecosystem.** No model hub integration, no download UI, no GUI for end users beyond Studio.
- **Prose on 27B.** 117 tok/s speculative. The drafter limits it (2.7 tokens per step).

## 6. Where FAIE2 is ahead (on this box, measured)

- **Single-stream speed on the same files:** 1.54× llama.cpp under thinking load (27B); 1.44× mean across the
  four speculative categories (1.2× prose to 1.75× translation).
- **Lossless and batch-invariant:** speculative output equals plain greedy, and an 8-token forward equals eight
  single steps bit for bit. llama.cpp does not have this property.
- **Windows native without WSL:** CUDA graphs remove the launch overhead that WDDM adds (DESIGN.md §7).
- **Prompt reading:** 1,530 tok/s on the 27B server vs llama.cpp's 1,155 on the same tool suite.
- **Tool calls:** 8/8, identical to llama.cpp's.

## 7. Head-to-head: done and not done

**Done 2026-10-28** (approved): steps 1, 3, 4 and 5 for FAIE2 and llama.cpp, see §0.
**Not done:** LM Studio (GUI only, not scriptable from here); vLLM and SGLang (need WSL2, which was not approved,
and an NVFP4 download).

The plan as written before the run:

1. **Same weights.** Q6_K 27B GGUF plus the Q8_0 DFlash2 drafter. Our files are already on disk, so no download.
2. **Engines:** FAIE2, llama.cpp DFlash2 (the local build), LM Studio loading the same GGUF, and — if Ahmad
   approves WSL2 — vLLM and SGLang on Linux. vLLM and SGLang need an NVFP4 checkpoint for a fair match, which
   means a download (about 15–16 GB; disk check first per the rule).
3. **Same prompts, same length, thinking on and off**, using the existing `tests/load_prompts.json` set.
4. **Measure twice** and report both runs (the measured-twice rule). Record GPU clock and power.
5. **Report concurrency separately:** 1, 4 and 8 simultaneous requests. FAIE2 is expected to fail at 4 and 8.

The honest claim now: "On this box, on these Qwen files, FAIE2 is 1.58× llama.cpp for one user, measured twice. It
still serves one request at a time. vLLM, SGLang and LM Studio have not been measured here."

## Sources

- [DataCamp: how to run Qwen3.8 27B locally](https://www.datacamp.com/tutorial/how-to-run-qwen3-8-27b-locally)
- [GameGPU: RTX 5090 Qwen3.8-27B 131 tok/s](https://en.gamegpu.com/news/zhelezo/nvidia-uskorila-lokalnyj-ii-na-rtx-5090-do-200-tokenov-v-sekundu)
- [Gittensor model card: Qwen3.8-27B NVFP4](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4)
- [Hardware Corner: Qwen3.8-27B hardware tests](https://www.hardware-corner.net/qwen3-8-27b-hardware-tests/)
- [dasroot: run vLLM natively on Windows without WSL](https://dasroot.net/posts/2026/05/run-vllm-natively-windows-without-wsl/)
- [SystemPanic/vllm-windows releases](https://github.com/SystemPanic/vllm-windows/releases)
- [Modular 26.3: Mojo 1.0 beta](https://www.modular.com/blog/modular-26-3-mojo-1-0-beta-max-video-gen-and-more)
- [Modular 26.4](https://www.modular.com/blog/modular-26-4-sota-moe-serving-model-bringup-via-agent-skills-mojo-beta-2-and-more)
- [PromptQuorum: run Qwen locally, 2026](https://www.promptquorum.com/local-llms/run-qwen-locally-guide-2026) (LM Studio claim; vendor-style, unmeasured)
- Local: `E:\ABU\FAIE2\DESIGN.md` §§4–7, `FN_REPORT_2026-10-27.md`, `FN_REPORT_2026-10-28.md`,
  `E:\ABU\factory\staging\faie2-finish\proofs\decode.txt`, `…\studio` Benchmark tab (2026-10-28 13:23)
