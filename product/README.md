# FAIE2 — Fused Arabic Inference Engine, generation 2

**Private. Not for GitHub or any public host (Ahmad, 2026-10-28).**

FAIE2 is ABUZ8's own inference engine: hand-written CUDA kernels for one model family at a time, proven bit-exact
against a float64 reference before any speed claim, served through an OpenAI-compatible server with a built-in
studio (chat, live benchmark, engine telemetry). It runs on Windows, on consumer GPUs, with nothing leaving the machine.

Two engines share this tree:

| Engine | Model | Hardware | Status |
|---|---|---|---|
| **FAIE2-FN** (`engine/faie2fn.cu`) | Qwen3.8-Flash-Next, 180B total / 6B active MoE, abliterated IQ3_XXS (47 GB) + 51B n-gram table in RAM | two RTX 5090 (or one, with experts in RAM) | **serving**, gated 2026-10-28 |
| FAIE2 (`engine/faie2.cu`) | Qwen3.8-27B dense, Q6_K + DFlash2 drafter | one RTX 5090 | built 2026-10-26, see `DESIGN.md` |

Everything below is FAIE2-FN unless it says otherwise.

## What it does, measured (two runs each, 2026-10-28)

| | Run 1 | Run 2 |
|---|---:|---:|
| Plain greedy decode, on the cards (was 172.8 / 173.1) | 183.6 tok/s | 184.9 tok/s |
| Code edit that repeats a file, lossless speculation (same text as plain) | 386.4 tok/s | 390.3 tok/s |
| Cross-GPU hand-off, both directions, per token (was ~233 µs) | 2.78 µs | 2.75 µs |

Full numbers, what each one includes, and how to reproduce them: **[4_SPEC.md](4_SPEC.md)**. The engineering account
of how decode went from 172.9 to these numbers: **[../FN_REPORT_2026-10-28.md](../FN_REPORT_2026-10-28.md)**.

## Run it

```powershell
# start (both GPUs, ~25 s to load 47 GB), detached from the Claude app so updates cannot kill it
powershell -NoProfile -File E:\ABU\02_PROJECTS\AHMAD-1\train\detach.ps1 -Name faie2fn -Cmd E:\ABU\FAIE2\serve\fn_server_detached.cmd
# stop
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1 -Stop
```

After a stop, wait about 5 seconds before starting again: a start right after a stop failed silently twice on
2026-10-28 (the old launcher still held the log file), and the second attempt worked both times.

Then open **http://127.0.0.1:8310/** — FAIE2 Studio:

- **Chat** — streaming, markdown and code highlighting, thinking on/off, conversations kept in the browser, stop button,
  per-message tok/s; a live canvas gauge and the GPU0 → hand-off → GPU1 token path.
- **Bench** — the five benchmark prompts (two code edits, a JSON update, fresh code, prose), plain vs speculative,
  any number of runs, output hashes compared run to run, bar and per-run charts, JSON export. A model picker races any
  backend the server has configured.
- **Engine** — live GPU telemetry (VRAM, temperature, power, clocks, layers per card) and the measured engine figures.

## Plug any client in

The server speaks the OpenAI API on the loopback interface only (no authentication, so it never listens elsewhere).

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8310/v1` |
| API key | any non-empty string |
| Model id | `qwen3.8-flash-next-faie2fn` |
| Endpoints | `/v1/chat/completions` (stream, tools → OpenAI `tool_calls`, `reasoning_content`), `/v1/completions`, `/completion` (llama-server shape), `/tokenize`, `/detokenize`, `/health`, `/props` |
| Extension | `"fn_decode": "spec" \| "plain" \| "host"` picks the decode path (identical tokens) |

Hermes, OpenClaw (OPC-1), OpenCode, Open WebUI, LM Studio's client side, Continue, and anything else that takes an
OpenAI base URL connect with the three values above. Wiring them is a config change in *their* workspaces, which this
project does not touch on its own (agent isolation rule, `E:\ABU\AGENTS.md`).

Other backends — your llama.cpp models, Modular MAX, vLLM, or cloud APIs with your own key — are added in a backends
JSON (`serve/fn_backends.example.json`) and appear in `/v1/models` and the Studio's model picker.

## Layout

| Path | What |
|---|---|
| `engine/faie2fn.cu`, `engine/build_fn.ps1` | the engine (one CUDA file, ~3,600 lines) and its build (nvcc 13.1 + MSVC 2022, sm_120) |
| `flashnext/fn.py` | ctypes wrapper: load, forward, prefill, decode, snapshots, timestamps |
| `flashnext/spec_fn.py` | lossless prompt-lookup speculative decoding |
| `serve/fn_server.py`, `serve/fn_backends/` | OpenAI-compatible server and backends |
| `serve/studio.html` | FAIE2 Studio |
| `flashnext/gates_*`, `flashnext/hop_20261028/` | gate outputs and benchmark JSON, by date |
| `product/` | this folder: START, SCOPE, PRD, SPEC, BUILD, SHIP |

## Product documents

1. [START](1_START.md) — why this exists and what it is worth
2. [SCOPE](2_SCOPE.md) — what is in, what is out, what is next
3. [PRD](3_PRD.md) — users, requirements, success measures
4. [SPEC](4_SPEC.md) — architecture and the measured spec sheet
5. [BUILD](5_BUILD.md) — build, gate, benchmark, reproduce
6. [SHIP](6_SHIP.md) — release checklist and status
7. [APPLIANCE](7_APPLIANCE.md) — one-click Windows appliance: installer, lifecycle, model manager, console
8. [UNIVERSAL](8_UNIVERSAL.md) — FAIE3: energy-led universal engine, RE program, MaxUX
9. [FRONTIER](9_FRONTIER.md) — abliteration switch, RRSi micro-brain, host mode
