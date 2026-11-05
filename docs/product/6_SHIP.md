# 6. SHIP — release checklist and status (2026-10-28)

**Private. Not for GitHub or any public host.**

## Shipped on this machine

| Item | Status |
|---|---|
| Engine DLL gated (PDL, quant, bit-identical, batch invariance, oracle, prefill) | see `../flashnext/gates_20261028/final_*` |
| Benchmarks measured twice and saved as JSON | `../flashnext/hop_20261028/*_ship.json` |
| Server on 127.0.0.1:8310, launched outside the Claude app | running; PID in `serve/logs/fn_server.pid` |
| FAIE2 Studio at `http://127.0.0.1:8310/` | chat, bench and engine views checked in a browser, no console errors |
| Product documents | this folder |
| Snapshot of the previous build | `F:\archive\FAIE2_snapshots\fn_pre_zero_copy_hop_20261028_044550` |

## Not shipped (blockers for selling it)

| Item | Why it matters | Size |
|---|---|---|
| Continuous batching | one request decodes at a time; other users queue | engine work in the attention, DeltaNet and n-gram kernels (days) |
| LAN access with authentication | the server refuses any interface but loopback because it has no auth | small: token check + bind option |
| Installer | today: CUDA toolkit, VS build tools, Python, manual paths | medium: prebuilt DLL + embedded Python + model download step |
| Agents wired (Hermes, OPC-1) | they still point at their own brains | a config change in each agent's workspace, by its owner |
| Cloud comparison (Grok, OpenAI, Gemini, DeepSeek, Claude) | the Studio can race any configured backend, but each needs its API key and spend | keys in the backends JSON; no paid API budget today |
| Public cloud branch `claude/bold-babbage-lrtqax` | an old FAIE2-FN branch is still on GitHub | delete needs Ahmad's OK |

## Before each release

1. Stop the server; build; run `run_final.sh`; every gate must pass.
2. Run `bench_decode_fn.py` and `bench_spec_fn.py` twice; update `4_SPEC.md` with both runs.
3. Snapshot the previous DLL and source to `F:\archive\FAIE2_snapshots\`.
4. Start the server detached; open the Studio; run the full suite once from the browser.
