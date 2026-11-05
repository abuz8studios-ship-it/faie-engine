# 3. PRD — product requirements

**Private. Not for GitHub or any public host.**

## Users

| User | Needs | Today |
|---|---|---|
| ABUZ8 agents (Hermes, OPC-1, ABUZ8 OS) | an OpenAI endpoint with tools and streaming, fast enough that an agent loop is not waiting on tokens | endpoint live; wiring each agent is its owner's change |
| A developer on a Windows workstation | one command to start, a browser studio, a base URL for their tools, numbers they can re-run | done for Flash-Next on 2× RTX 5090 |
| A company that cannot send data out | the same, on its own machines, with a spec sheet and reproducible gates | needs batching, LAN auth and an installer (`6_SHIP.md`) |

## Requirements and how they are measured

| # | Requirement | Acceptance | Status |
|---|---|---|---|
| R1 | Correct output | float64 oracle gate: 21/21 top-1, max log-prob diff < 5e-5; quant gate: 13 formats dequantize with 0 error | PASS 2026-10-28 |
| R2 | Optimizations never change output | bit-identical logits and residual stream vs the previous build; speculative and plain decode give identical tokens | PASS (`gates_20261028/`) |
| R3 | Plain decode speed | ≥ 180 tok/s on the bench prompt, two runs | see `4_SPEC.md` |
| R4 | Speed on code edits | ≥ 300 tok/s on the edit prompts, two runs, identical text to plain | see `4_SPEC.md` |
| R5 | Cross-GPU overhead | < 1% of a token | ~3 µs of ~5,420 µs (0.05%) |
| R6 | OpenAI compatibility | chat + completions, streaming, tools as `tool_calls`, reasoning split; tool suite 8/8 | 8/8 on 2026-10-27 build |
| R7 | Studio | chat, live benchmark with run-to-run hash check, telemetry, no console errors | done, checked in the browser 2026-10-28 |
| R8 | Survives app updates | server runs outside the Claude app's process tree | Task Scheduler launch (`detach.ps1`) |
| R9 | Private | loopback only; never posted publicly | enforced in `fn_server.py`; standing rule |
| R10 | Many concurrent users | N streams decoded in one forward, aggregate tok/s measured | **not built** (`2_SCOPE.md` #1) |

## Success measures

- Agents: median tokens/s seen by Hermes and OPC-1 on their real traffic (the server logs per-request timings).
- Product: a developer goes from install to first token in under 5 minutes and reproduces `4_SPEC.md` within 5%.
- Engine: every release passes R1, R2 and is measured twice.
