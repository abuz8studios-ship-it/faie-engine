# 8. UNIVERSAL — FAIE3: the datacenter-grade evolution (2026-10-30)

**Private. Not for GitHub or any public host.** This is the strategy layer
above `7_APPLIANCE.md`: how the two-engine FAIE2 becomes a universal,
pluggable, energy-led inference system — the home server first, anyone's
hardware second, acquisition-grade proof throughout.

## 0. The thesis (one paragraph)

Generic engines (llama.cpp, vLLM, SGLang, TensorRT-LLM, MAX) win breadth by
stacking layers: Python schedulers, torch, Triton, framework graphs. Every
layer costs watts and microseconds. FAIE wins by the opposite bet:
**hand-written kernels per architecture + a thin ctypes host + zero
framework**, proven bit-exact, served through a boring OpenAI API. The
evidence already exists: FAIE2 beats llama.cpp 1.58x on the same files
while drawing ~85 W LESS (`COMPARISON_2026-10-28.md`). FAIE3 scales that
from "two models on one box" to "any model, any box, fewest joules per
token on earth" — measured twice, or it isn't claimed.

## 1. The layers, costed honestly (minimize only what costs)

| Layer | Measured cost today | FAIE3 move |
|---|---|---|
| HTTP + JSON (OpenAI API) | ~0 (localhost, ms-scale tokens) | keep; it's the universal plug |
| ctypes host | ~0 (pointer passing) | keep |
| Python scheduler | ~0 today (single queue) | continuous batching in v1.1 — the ONE framework layer worth adding, because it amortizes static GPU power across N users |
| torch / Triton / framework graphs | n/a — never adopted | never adopt; this absence IS the moat |
| Cross-GPU hand-off | 2.75 us / 5,420 us (0.05%) | done; P2P would buy ~0.04% — not a lever |
| Kernel math (fp32, 0.6/1.8 TB/s) | 5.4 of 5.42 ms/token | tensor-core decode (bit-change decision), autotuned GEMV plans |
| Driver + WDDM scheduling | unmeasured black box | §4: profile with ETW + dmon, RE only if a tax is found |

Rule: no layer is removed or bypassed on theory. ETW + `nvidia-smi dmon`
+ per-token splits first; the numbers name the victim.

## 2. The energy plane (the differentiator that gets bought)

Headline metric: **tokens per joule** (tok/s per watt), per task, measured
twice — nobody else publishes this honestly. Program:

1. **Power-curve mapping:** sweep `nvidia-smi -pl` (e.g. 350→575 W) ×
   clock offsets on the bench suite; find the knee where tok/s-per-watt
   peaks. Ship two profiles: `Efficiency` (the knee, default) and `Burst`
   (max tok/s, 10-minute budget). The live rig map already streams power.
2. **Batching = efficiency:** one 8-token forward costs 16.6 ms vs 5.5 ms
   for 1 (measured) — 8 streams share ~480 tok/s on nearly the same watts
   as 180 tok/s single-stream. v1.1 batching is an energy feature first,
   a throughput feature second.
3. **Speculation = fewer forwards = fewer joules:** prompt lookup already
   gives ~2x on edits for ~1.3x the energy; MTP drafter (weights landed
   2026-10-30) extends that to fresh text. Per-request energy lands in
   the `timings` block next to tok/s.
4. **Right-sizing router:** small-model triage (27B / 9B-class) answers the
   easy, big model only the hard — like a hybrid engine. The backends
   registry (`fn_backends/`) is already the plug point.
5. **Idle discipline (standing philosophy):** never lock clocks for a
   one-time 0.3 s ramp (GO_STATUS P5 verdict stands); governors on the map
   page; cards sip at idle, burst on demand.
6. **Per-request energy accounting:** joules per completion in every
   response and the Studio Bench tab. What gets measured gets bought.

Target that matters: **best published tok/J on a 2x-consumer-GPU box.**
That single chart is the acquisition conversation.

## 3. The universal plug (fusion, without the bloat)

- **Model plane:** GGUF-first loader + per-architecture kernel packs and
  oracle gates. Order by Ahmad's list: Qwen3.8 family (done) → GLM →
  DeepSeek-class MLA → MiniMax → SUPERBRAIN Arabic line. Each pack: loader
  mapping + kernels + gate + spec sheet. The 27B pack took ~1 day once the
  method existed — that velocity is the plan.
- **Serving plane:** OpenAI API (done) + llama-server shapes (done) +
  remaining compat: `/v1/embeddings`? no — stay a chat/completion engine;
  breadth comes from backends, not from the core.
- **Backend fusion (already architected):** `fn_backends/` races FAIE2 vs
  llama.cpp vs MAX vs vLLM vs cloud — keep it. SGLang/vLLM join as
  *measured rivals*, not dependencies: the Studio model picker is the
  honest arena. Steal their good ideas (RadixAttention prefix cache,
  disaggregated prefill) as clean-room re-implementations behind our gates.
- **Harness adapters:** Hermes, OPC-1, Muse, OpenCode, harness2-class
  runners — all consume base-URL + model-id + tools. No custom harness
  code in FAIE; one documented page per harness (config values only).

## 4. The RE program (REA/Ghidra/Frida — disciplined, reversible)

Doctrine (`/asred`): own hardware, interop, measure-first. No bricking
rule: one card always held spare (one-card mode), image backup before any
driver/firmware experiment, every change delete-to-revert.

1. **ETW + dmon profiling first:** WDDM scheduling overhead, power-state
   transitions, PCIe transfer overlap — find the tax before touching tools.
2. **Target list, ranked by measured cost only:** (a) driver power/clock
   policy for compute-only 5090s; (b) WDDM batch submission overhead vs
   TCC-class behavior; (c) NCCL-less multi-GPU collectives over the pinned
   mailbox (already invented here — productize it).
3. **The rtx-p2p precedent is the model:** GSP firmware RE published as
   observations + a reversible key, verified by probe, honest about risk.
   Any FAIE finding ships the same way: notes + revert + measurement.
4. **Never:** patched `nvlddmkm.sys`, disabled signature enforcement,
   redistributed firmware/blobs, or any "bypass" whose gain is unmeasured.

## 5. MaxUX — Apple-simple front, honest back (Steve's bar)

- **One window, three states:** Start / Stop / Chat. Everything else
  (bench, telemetry, registry, logs) is one click deeper, never in the way.
- **Numbers are measured or absent:** tok/s, tok/J, VRAM, queue — all live
  counters from the engine. No marketing figures anywhere in the UI, ever.
- **No terminal, no jargon:** errors say what happened + the one fix
  ("Weights missing → Fetch (47 GB)"). Wizard scans disks first, fetches
  second, verifies always.
- **Light, calm, fast:** the ABUZ8 palette; 60 fps meters; keyboard-first
  chat. The frontend gets the same "measured twice" bar: every Studio
  release passes a click-through + no-console-errors gate.

## 6. Why this gets purchased (the acquisition logic)

Companies buy: (a) a **measured, reproducible lead** (tok/J chart +
  gates anyone can re-run), (b) a **moat** (per-arch kernels + oracle
  discipline + energy data nobody else has), (c) a **product** (one-click
  appliance, not a repo). Public posture: engine PRIVATE, measurements
  PUBLIC (the COMPARISON.md genre), shell MIT. Attention without giving
  away the kernels. The demo that closes: same prompt, same box, FAIE2 vs
  the rival, tok/s AND watts on one screen.

## 7b. WATER — universal fusion + expert residency (Ahmad's doctrine, engineered)

Be like water: take the shape of any model. The mechanism is not magic,
it is factoring. Every transformer is ~80% shared machinery (RMSNorm,
GEMV/GEMM, SiLU/GEGLU, sampling, static KV, residual plumbing) that FAIE
already owns as hand kernels — plus a small per-family delta (attention
core: GQA/MLA/DSA/KDA/sliding; MoE router/top-k; loader tensor map).
Each new family = one plugin pack (loader map + attention core + router +
oracle gate), fused onto the shared core. GGUF is already the universal
binary map; the engine reads the arch field and loads the matching pack,
and anything unmapped fails LOUD with the exact missing piece (never
silent wrong math).

The PCIe wall (GPU<->RAM ~50 GB/s) is physics, not a guard. The answer is
expert residency, not bandwidth denial: a 320B/18B-active MoE wakes ~5 GB
per token — hold hot experts resident, prefetch the predicted next set
(router-logit prediction), stream the cold tail. v1.1 batching amortizes
the static power; expert caching amortizes the bus. MTP + prefix cache +
static KV (no realloc, already true) + residency = the "solid state"
engine: no framework, no Python in the hot path, no WSL, Windows-native.

Honesty anchors: Q2 on giant MoEs degrades gracefully, but "best" means
Q3_K_M or better whenever it fits the box (it does: 64 VRAM + 126 RAM).
No frequency/harmonic tuning outruns the bus; power curves pick the
watts-per-token knee, residency picks the bytes-per-token floor. Both get
measured twice.

## 7. Build order (after v1.0 appliance proofs)

1. v1.0 proofs (kill-proof + exit test) → tag → release kit.
2. Power-curve map + Efficiency/Burst profiles + tok/J in timings.
3. v1.1: continuous batching → MTP-drafter speculation → GLM pack.
4. Rival backends wired for the arena (MAX, vLLM) + published chart.
5. FAIE3 Universal: arch-pack pipeline + harness pages + signed builds.
