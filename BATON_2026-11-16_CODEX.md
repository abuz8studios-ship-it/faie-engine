# FAIE continuation baton — 2026-11-16

## 1. Objective and user decisions

Continue Ahmad's private FAIE project at `E:\ABU\FAIE2`. Latest user requirements supersede the earlier narrow concurrency milestone:

- Support **128K generated output in a response**, with separately measured input/context capacity, per-response generation speed, aggregate concurrent generation, TTFT, total task time, correctness and memory. The original 64,000-token request was clarified toward Opus-style production capability and then raised to 128K.
- Work toward **Opus 4.6-quality local results**, established through held-out production tasks, not model naming, token capacity or a confidence score. No parity is established. Opus 4.6 weights are not installed or available as an open local checkpoint here.
- Keep active memory bounded: reuse/reconfigure existing state, retain useful long-term information, avoid simply allocating an ever-larger K/V cache. The brain analogy is an engineering objective, not proof of unlimited lossless memory.
- Add independent verification and actual **GRPO**, plus evidence-gated recursive harness/learning evolution. A retry loop, retrieval database or self-critique is not GRPO and does not establish weight learning. Preserve a champion, hold out tests, prevent evaluator edits/reward gaming, and reject/regress/roll back candidates that fail.
- The user explicitly asked to do the best possible work and **pass the baton now because context is long**. This is a handoff request; do not interpret it as completing these objectives.

Prior single-stream goals remain unachieved: GLM 100 generated tok/s, Flash-Next 500, dense 27B 1,500. Earlier ~728 tok/s is aggregate across eight streams, not one-response speed.

## 2. Current verified state

Git `main`, heavily dirty before this work. Preserve existing changes, weights and live configuration. Read `E:\ABU\AGENTS.md`, `E:\ABU\FAIE2\CLAUDE.md`, latest `LOG.md` (new continuation lines were appended at the bottom), README and `BATON_2026-11-12_1040.md` before engine changes. Do not commit, push or publish. Temporary GPU outages are authorized, but announce them, verify ownership/flags, and restore GLM in `finally`.

At the handoff check:

- GLM :8312 and front door :8310 returned `status: ok`; GLM max context 262144. GLM is using imported core `engine/core/build/maya.exe` through `maya.py`. Its CLI naming is not an independent-engine claim.
- Actual GLM engine PID was 5940 under server PID 26376; launcher PID file 31588 is valid: 31588 → 9052 → 37200 → 26376 → 5940. Do not mistake different launcher/engine PIDs for a stale PID file. Recheck live.
- GPU0 30,981 MiB / 32,607, GPU1 30,776 MiB / 32,607, both 0% utilization. GLM occupies both; this is not free experiment capacity.
- `engine/glm/GPU_EXCLUSIVE.lock` absent; no new GPU experiment was started in this final handoff phase.
- Front-door health still reports `faie2.available=true` from cached registry state. A direct :8300 check failed to connect, so do not infer a live 27B from that cached field. Flash-Next, DeepSeek and generic GGUF backends report offline.
- Live config SHA256 `ED2C9383510FA9301FFE77147541DB4A28EE4B155A64CB365F12EBBD18AE0AE3`.
- Stable `engine/faie2.dll` SHA256 `3D9B13AFF8F01BBD73F9C3BD5D94E3864D1B578EFFFB3C280F6ECF422B2E7238`.

## 3. Completed, verified serving work

The earlier continuation implemented opt-in real 27B HTTP microbatching, with stable eight-lane native kernels and unchanged model weights:

- New `serve/faie2_lanes_worker.py`; integration into the existing dirty `serve/faie2_server.py`, preserving its prior bytes in the workspace backup.
- One native worker, per-request bounded output queues, FIFO admission, queue limits/expiration, cancellation/compaction, invalid-token isolation, socket timeout, explicit text-only/zero-prefix-cache semantics.
- HTTP listen backlog increased 5→128 after observing a six-plus-two burst split.
- `faie.ps1`, `serve/switch_brain.ps1`, `serve/serve_faie2.ps1` expose `-Lanes 8`; healthy launches persist lane/context/window settings for watchdog restarts. Launcher no longer falsely reports READY after health timeout. README and `docs/CONCURRENT_SERVING.md` updated.
- Existing high-level switch also starts Flash-Next and repoints agents. Its new parameter wiring was inspected/parsed; that entire multi-brain switch was NOT run. The actual 27B launcher, normal :8310 route, and saved-profile restart were run and passed.

Measured one RTX 5090/GPU1, Q6_K target + Q8 drafter, 2048 context/lane, eight distinct coding prompts, 512 generated tokens each, 4096 total:

| Mode | Aggregate end-to-end output tok/s twice | Aggregate decode tok/s twice |
|---|---:|---:|
| Eight sequential HTTP requests | 262.2 / 261.7 | Raw per-request timings retained |
| Final backlog-fixed eight-lane server | 725.1 / 723.5 | 1024.2 / 1024.1 |
| Final server via packaged launcher | 728.7 / 727.3 | 1028.2 / 1026.7 |

Every generated token ID matched isolated single-stream references twice. About 2.78× aggregate end-to-end gain for this workload. This does not establish single-stream speed or 128K generation. Mixed limits/compaction, SSE versus nonstream text, stops, disconnect recovery, tools and invalid-token HTTP400 passed twice. Eight installed CPU scheduler tests passed twice. Explicit and saved-profile launcher checks passed and front-door model routing returned 391 for 17×23. GLM restored afterward; test profile/PID/log state restored.

Current serving lane mode deliberately rejects contexts above 4096, starts fresh, and rejects vision. Do not remove those gates merely to advertise 128K. The native long-memory experiment below has not passed the gates needed to change this policy.

Earlier capability checks: original GLM and isolated FAIE-named imported-core candidate each passed six checks twice (two contrast images, Arabic root, Python arithmetic, 38,951-token needle recall, structured tool round-trip); all 12 corresponding answer/tool comparisons matched. Existing CPU core routing/logprob/stop tests passed 47 tests with four POSIX-signal skips, twice.

The π/ratio experiment did not establish a useful gain: 24 requests over six per-request PCIe fractions; only 8/24 matched initial answer text. Untuned controls also differed 3/4, so tuning causation is unresolved. No setting or GLM backend promoted. Investigate GLM repeatability before using small rate differences as evidence.

## 4. New bounded-memory native candidate — build only

Created separate unpromoted files, leaving original native source/live DLL untouched:

- `E:\ABU\FAIE2\engine\faie2_bounded_experiment.cu`
- `E:\ABU\FAIE2\engine\faie2_bounded_experiment.dll` (+ normal build .lib/.exp)

Source SHA256 `8A93D7C5E85FE1CB8EA23B33FAA67CE43BC7BCE31FD9F7DA12AB53DCA43A6314`.
DLL SHA256 `AB2E722610D892171FCD8E873E0EB2CE9F0603AAE1916847486733194C351EAA`.

Build command: workspace `work/build_bounded.cmd`; CUDA13.1 nvcc, VS2022 BuildTools, `-O3 -std=c++17 -arch=sm_120 -lineinfo -shared`. Build log ended `BOUNDED_BUILD_OK`, exit0. Export smoke loaded the DLL and called the three memory diagnostics; each returned -1 because no model was loaded. This is linking evidence only. **No GPU forward, recall test, output-identity gate, throughput test, 128K generation or measured memory plateau was performed.**

Candidate design:

- Existing 48 recurrent DeltaNet layers retain their learned fixed-size state across absolute positions.
- Optional target attention uses 64 retained initial/sink positions plus a recent window; attention entries are reused via ring storage. This changes the pretrained full-attention computation after eviction; it is an explicitly approximate/experimental path, not lossless compression of arbitrary past facts.
- Drafter already uses native sliding attention (`DF_SWA=2048`), but old storage allocated the full configured sequence. Candidate ring-buffers that native window with padding for block/speculative writes.
- `FAIE2_MEMORY_WINDOW=2048` enables bounded mode. Zero/unset uses full target attention/storage. `FAIE2_MEMORY_LINEAR=1` is a debugging control: use the SAME bounded attention mask with full linear storage, for testing ring addressing independently of attention approximation. Unset that variable entirely for ring mode; the presence of any value enables linear control.
- Absolute token/RoPE positions remain absolute. Target cache slots with window2048: 2184 (2048 recent +64 sink +64 MAXP +8 pad). Drafter slots: 2120 (2048 +64 +8). Target and draft allocations/strides, lane copies and attention reads/writes were adapted. Snapshots/parking are rejected when enabled in bounded mode; use zero snapshots and zero park allocation.
- Exports: `faie2_memory_window`, `faie2_memory_kv_slots`, `faie2_memory_draft_slots`.

Source-derived allocation calculation, NOT a measured result: unbounded target+drafter caches cost **86,016 bytes per token per lane**, so eight sequences at 131072 tokens need **84 GiB for K/V alone**. The candidate's window2048 caches would allocate about **1.3899 GiB total for eight lanes**, excluding weights, recurrent states, scratch, graphs, position tables and driver allocations. Older notes/`PARK_POS_BYTES=71680` disagree with actual `16*4*256` target plus `5*1024` drafter dimensions; calculate from source and audit parking accounting separately.

Native audit items before any promotion:

1. Review all ring-boundary/speculative write and lane-copy cases, compare against linear-storage masked control beyond multiple wraps.
2. Force split-KV attention version2 throughout bounded mode. Load checks the initial version, but the candidate has NOT yet added a guard against subsequently calling `faie2_set_attn_version(1)`; legacy attention uses absolute addressing and must be rejected in ring mode.
3. Explicitly reject image injection and unsupported snapshot/park restore operations in bounded mode. The benchmark should be text-only with no snapshots/parking. No production server integration exists for this DLL.
4. Long generation is not quality proof. Test old facts, recent facts, conflicting updates, coding invariants and useful task completion. Sink+recent attention may forget facts beyond the window even though recurrent state continues.

## 5. GRPO / recursive evolution status

Read `E:\ABU\FAIE2\FAIE-LEARNING-SYSTEM.md` for the existing proposed design and links. It remains a design, not an implemented complete learning system. The old `learning/learning_pilot.py` is a bounded scalar-expression harness pilot; its earlier experiment was rejected for no validation gain. Do not rebrand it as new GRPO or an intelligence improvement.

Found a real trainable local pilot checkpoint:

`E:\ABU\MODELS\llm\qwen3-1.7b-base`

Contains config, tokenizer vocab/merges, tokenizer_config, generation_config, safetensors index, and both shards (3,441,185,608 and 622,329,984 bytes). Config: Qwen3ForCausalLM, 28 layers, hidden2048, 16 query/8 KV heads, head dim128, BF16, vocabulary151936, max positions40960. This is a potential training pilot, NOT the serving 27B and not proof of improved production quality. The 27B directory has GGUFs and projector, without a ready differentiable HF checkpoint.

Python311 installed package versions from metadata:

- torch 2.10.0+cu128
- transformers 5.20.1
- trl 0.24.0
- peft 0.21.2
- accelerate 1.6.0

Actual import `from trl import GRPOTrainer,GRPOConfig; from peft import LoraConfig` **failed** with `No module named 'mergekit'`. Full traceback: workspace `work/grpo_import_check.log`. Presence in package metadata does not prove a compatible training environment. Resolve dependencies in an isolated project/work environment; avoid blindly upgrading global packages. No dataset, optimizer update, adapter/checkpoint training run or held-out promotion was performed in this handoff phase.

Useful actual training gate: independently verified reward groups → group-relative advantages → clipped policy-gradient/KL objective → optimizer update → saved/reloadable adapter → held-out correctness/forgetting tests → promotion only on evidence. Tests/verifiers and evaluation secrets stay outside candidate-edit scope. Inference self-critique, harness evolution and policy-weight training must remain separately labeled. Autonomous code/task execution needs scoped filesystem/process limits and reproducible receipts, not unrestricted model-written programs.

## 6. Primary research used

- [DeepSeek-V2 / MLA](https://arxiv.org/abs/2405.04434): learned latent K/V compression; smaller per-token storage is not a constant-size unlimited exact history.
- [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969): cross-layer cache reuse/CSA2 and FP4 caching. Learn architectural principles; do not assume those trained projections can simply be transplanted into Qwen weights.
- [Google Infini-attention](https://arxiv.org/abs/2404.07143): bounded compressive memory/local attention, requiring appropriate learned architecture and validation.
- [Google Titans](https://research.google/pubs/titans-learning-to-memorize-at-test-time/) and [TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/): distinguish learned memory from training-free but approximate cache quantization. Neither was integrated here.
- [Microsoft Phi-4-mini-flash-reasoning / SambaY](https://azure.microsoft.com/en-us/blog/reasoning-reimagined-introducing-phi-4-mini-flash-reasoning/): hybrid/reused representations. This is a relevant fixed-state design example; not all Phi-4 variants have the same architecture.
- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300), [Google AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), plus Google Research Harness²/RRSI links in the existing design. Evolutionary harness selection is not itself GRPO.
- [Opus 4.6](https://www.anthropic.com/news/claude-opus-4-6) / [model specifications](https://platform.claude.com/docs/en/models/overview): distinguish 128K output from input context and benchmark quality. User adopted 128K output as the target; no FAIE proof of it yet.

## 7. Exact next-session sequence and artifacts

Workspace: `C:\Users\wirec\Documents\Codex\2026-11-15\files-pasted-by-the-user-faie`.

1. Recheck live state, newest project log, Git dirt and candidate hashes. Read/audit the candidate source and fix unsupported-mode guards before GPU tests.
2. Prepare a NEW lifecycle script with unique receipt paths. Prior `work/*window.ps1` scripts demonstrate `CreateNew` GPU_EXCLUSIVE lock ownership, `serve_glm.ps1 -Stop`, GPU guard, PID-scoped test cleanup, environment restoration, and GLM restoration in `finally`. Do not blindly reuse their output names: several probes refuse overwrite, while old mixed probes used overwrite within a newly created receipt. Verify each script before use.
3. First compare short-prefix baseline/full candidate outputs twice. Then masked linear versus ring storage across several wraps (e.g. window256/512 with 4K–8K absolute positions), including multi-lane compaction and speculative rejection. This separates storage bugs from expected mask changes.
4. Compare full-attention versus bounded-memory task quality, including old/recent needle recall and coding assertions. Reject promotion if quality regressions are not resolved.
5. Only then run sustained 128K-output capacity tests with input room (128000 and 131072 are different; record the exact count). Measure actual generated tokens, EOS/truncation, windowed speed across the run and GPU allocation plateau. A synthetic ignore-EOS stress test must be labeled; it does not prove useful production output or Opus-class task quality.
6. Independently repair the GRPO training environment and build the verified rollout/training/held-out gate. Use the existing 1.7B checkpoint for an honest bounded pilot if appropriate, with original weights immutable and separate adapters. A successful small-model training step does not upgrade the serving 27B or complete RSI.

Key workspace artifacts:

- `outputs/FAIE_BATON_2026-11-16.md` — this handoff.
- `outputs/CONCURRENT_SERVING.md`, `CONTINUATION_REPORT.md`, `SHIPLOG.md` — prior measured serving and capability work.
- `outputs/http_reference.jsonl`, `http_backlog_lanes.jsonl`, `http_backlog_mixed.json`, `http_launcher_lanes.jsonl`, `launcher_explicit.json`, `launcher_saved.json`, and restoration receipts — real HTTP gates.
- `outputs/bounded_source_provenance.json`; `work/bounded_build.log`; `work/build_bounded.cmd`; `work/make_bounded_candidate.py` — candidate provenance and build. Generator uses exclusive creation and will intentionally refuse to overwrite the now-existing source; edit/rebuild the experimental file carefully instead of rerunning it blindly.
- `work/LONG_MEMORY_FINISH.md` — locked research/verification target.
- `work/grpo_import_check.log` — actual trainer dependency failure.
- `outputs/serving_sources/` and `work/*before*` backups — prior measured source snapshots. Some new artifacts from this final phase are under `outputs/bounded_memory/`.

No human credential, purchase or decision is currently required for the next bounded tests or environment work. Network/filesystem escalation must use normal approval; do not bypass a rejected check. The previous usage-limit block is historical, not a current safety finding.

## 8. Usage and efficiency

Reliable model-token/cost accounting is unavailable. Reuse named receipts and source hashes instead of repeating the completed short HTTP benchmark. Read targeted CUDA sections and current logs; do not crawl model weights, private assessment data or Claude JSONL images. Keep independent read-only checks batched, GPU lifecycle changes sequential, and deliver capability claims only with the matching receipts.
