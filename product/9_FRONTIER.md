# 9. FRONTIER — abliteration switch, RRSi micro-brain, host mode (2026-10-30)

**Private. Not for GitHub or any public host.** Ahmad's vision, recorded
verbatim in intent, engineered in tiers. Nothing here is claimed built;
everything here has a first brick with a proof.

## 0. The three horizons (read before building anything)

- **v1.1 (engineering):** batching, MTP speculation, GLM pack, power
  profiles. Beating FreeToken/Ollama/vLLM/SGLang/MAX on this box, on our
  models, measured twice. Straight road.
- **v2 (systems):** abliteration switch, universal HF loader packs, host
  mode (multi-agent serving like OpenCode: chat + tools + providers).
  Needs v1.1 batching first — hosting many agents without batching is a
  queue, not a platform.
- **Research (RRSi micro-brain):** a small model that learns continually
  from every trajectory this engine serves — every tool call, failure,
  success — via distillation + recursive GRPO, until it reasons at
  frontier level in math and geometry. The DATA pipeline starts now
  (section 3); the training loop is research with honest gates.

## 1. Abliteration as an engine switch (user's choice, runtime)

Today: abliteration arrives baked into weights (we run abliterated
quants). FAIE3 adds it as a **runtime switch**: activation steering
inside the forward pass.

- **Mechanism:** refusal-direction vectors per model/layer (mean
  difference of residual activations on contrastive prompt pairs,
  extracted with the engine's own debug capture). The switch subtracts
  `scale × direction` from the residual stream in a fused kernel op.
- **API:** `"abliterate": true | false | 0.0–1.0` per request (default:
  model as-shipped). Logged in timings. Works on ANY loaded model —
  stock weights become user-steerable without re-quantizing.
- **First brick (this session):** `appliance/refusal_probe.py` — collects
  contrastive activations via the gated debug path, saves `.npy`
  directions. Runs on the GPU slot; the fused kernel op follows.
- **Honesty:** steering changes output bits by design — it is exempt from
  the bit-exact rule, but gated its own way: refusal benchmarks before/
  after + capability benchmarks must not regress (MMLU/GSM8K deltas).

## 2. Where FAIE beats datacenters (and where it doesn't)

- **Wins:** single-user latency, joules-per-token on consumer hardware,
  privacy (nothing leaves the box), per-model kernel supremacy.
- **Loses today:** many-users throughput (no batching), model breadth,
  raw VRAM (datacenters stack H100s; we have 2×32 GB).
- **How the gap closes:** v1.1 batching (throughput) → v2 host mode
  (many agents, one engine) → arch packs (breadth). Never by out-spending
  NVIDIA datacenters; always by fewer joules per token.

## 3. RRSi micro-brain — the learning loop (data now, training next)

The thesis: 10B tokens of REAL agentic trajectories (prompts, tool calls,
failures, recoveries, successes, energy) from 15+ model families is data
nobody else has — because nobody else serves + records this way.

- **v0 (this session):** `flashnext/traj_log.py` — append-only JSONL
  trajectories: request, tools called (+args schema, latency, ok/fail),
  tokens, tok/s, mode, outcome, joules. Dormant behind `FAIE2_TRAJ=1`,
  wired at the next restart. Privacy: local disk only, per-user dir,
  retention policy in the wizard (default 90 days, user-owned delete).
- **v1:** nightly consolidation — dedupe, cluster failure modes, distill
  (prompt, reasoning, tools) triples into SFT data for the micro-brain.
- **v2:** micro-brain (1–9B class) trained on v1 data, then recursive
  GRPO against verifiable rewards (math proofs, tool-task success,
  energy-per-answer). "Horizontal + vertical solid state" = episodic
  memory (per-task trajectories) + consolidated semantic weights,
  hot-loaded as the router + critic inside the engine loop.
- **Honesty gates:** the micro-brain earns every adjective: math benches
  (GSM8K/MATH), geometry reasoning suites, tool-task success rate — all
  measured twice vs its teacher. "Frontier" is a scoreboard, not a vibe.

## 4. Host mode — the OpenCode play (v2, after batching)

- One engine, many agents: batching + per-agent contexts + usage metering
  (tokens AND joules per agent key).
- Chat + tools + providers: OpenAI API (done) + MCP bridge (exists:
  `serve/fn_mcp.py`) + the backends arena (done) = agents bring their
  tools, FAIE brings the fastest cheapest tokens.
- Why agents come: lower latency + lower cost-per-answer than cloud, with
  proofs. Why we win: every hosted trajectory (opt-in, compensated)
  feeds section 3. The flywheel: faster tokens → more agents → more
  trajectories → smarter micro-brain → faster tokens.

## 5. Build order (frontier track, parallel to v1.0 proofs)

1. `traj_log.py` v0 + wire-in patch (dormant) — this session.
2. `refusal_probe.py` v0 — this session; runs on the GPU slot.
3. Next restart: enable `FAIE2_TRAJ=1`, verify trajectories land.
4. GLM carried by llama.cpp TODAY (2026-10-31: :8312 behind the front
   door, oracle gate 2.91 tok/s warm — see
   `oracle/glm_5_3_flash_q3km.md`); v1.1 batching → steering kernel
   op → FAIE-GLM pack chases the gate.
5. v2 host mode → v1 consolidation → micro-brain v1.
