# 1. START — why FAIE2 exists

**Private. Not for GitHub or any public host.**

## The problem

Running a frontier-class model today means one of two things:

- **Renting it.** Every token goes to someone else's datacenter, is billed per token, and leaves your building.
- **Running it locally with generic tools** (llama.cpp, Ollama, LM Studio). They are general by design: one code path
  for every model, tuned for the common case, mostly on Linux. On a Windows workstation with two consumer GPUs they
  leave a lot of speed unused, and multi-GPU support is weakest there.

## The bet

A small team can beat generic engines on the models it cares about by writing the kernels for *that* model, on *this*
hardware, and proving every step. Three rules make that safe:

1. **Correct before fast.** Every engine is gated against a float64 reference built from the model's official code:
   same top-1 token, log-probs within 5e-5, residual stream within 1e-5 at every layer. An earlier engine (FAIE, the
   "REAM engine") reached 32 tok/s and never produced correct text; that is why this rule exists.
2. **Measured, twice.** No number is reported that was not measured, and every speed figure is measured in two
   independent runs (`feedback_measured_twice`).
3. **Bit-exact refactors.** Optimizations must not change a single output bit unless that is the stated goal; each
   change is checked logit-for-logit and layer-for-layer against the previous build.

## Where it stands (2026-10-28)

- Qwen3.8-Flash-Next (180B MoE, Artificial Analysis index 40 vs 34 for the 27B dense model) runs on two RTX 5090s
  under Windows at about 180 tok/s plain decode, and up to about 380 tok/s on code edits with lossless speculation.
  Figures and conditions: `4_SPEC.md`.
- The cross-GPU hand-off that Windows was supposed to make expensive costs about 3 µs per token, without P2P.
- An OpenAI-compatible server and FAIE2 Studio (chat, live benchmark, telemetry) run on top.

## What it is for

- **ABUZ8's own agents** (Hermes, OPC-1, the ABUZ8 OS operator): a fast, private brain on the local network.
- **A product** for developers and companies that want a frontier model on their own hardware: one install, an
  OpenAI endpoint, a studio, and a spec sheet whose numbers anyone can re-run.

## What it is not (yet)

A universal engine. FAIE2's speed comes from kernels written per architecture; a new model family needs its own
loader mapping, kernels and oracle gate (the 27B dense engine took about a day once the method existed). See
`2_SCOPE.md` for the path from "two engines" to "any model".
