# FAIE

Ahmad's inference engine for two RTX 5090s on Windows. Private.

## Use it

```
.\faie.ps1 status
.\faie.ps1 list
.\faie.ps1 run flashnext
.\faie.ps1 run 27b
.\faie.ps1 run 27b -Lanes 8   # opt-in concurrent text serving, 2048 context per lane
.\faie.ps1 run glm
.\faie.ps1 run deepseek     # FAIE core :8315; selects local agent defaults
.\faie.ps1 build
```

Agents connect to `http://127.0.0.1:8310/v1`.

## What is where

| Path | What |
|---|---|
| `engine/core/` | Trunk: GLM, DeepSeek V4.1 and MiniMax engines, one CMake build. Imported from project-maya (MIT), licence kept |
| `engine/faie2.cu` | 27B engine |
| `engine/faie2fn.cu` | Flash-Next engine |
| `engine/glm/` | Older GLM rewrite, kept as a record |
| `engine/ds41/` | DeepSeek reference and quantizer |
| `serve/` | Front door on :8310, brain launchers, registry |
| `flashnext/`, `tests/`, `bench/` | Gates and benches |
| `reference/` | Older FAIE and donor source, not in git |
| `docs/` | Papers, reports, proofs, batons for every version |
| `LOG.md` | What changed, newest first |
| `SESSION_LOG.md` | Every past session that changed FAIE files |

## One engine

There is one engine, one folder and one repo: `faie-engine`. New work goes here, on `main`. Old versions are tags, not folders or repos.

| Tag | What |
|---|---|
| `v0-faie`, `v0-faie-hf` | First FAIE, GitHub and Hugging Face versions |
| `v0-faie-proofs-hf` | FAIE-proofs page |
| `v1-faie2-27b`, `v1-faie2-27b-hf` | 27B engine as published 2026-10-27 |
| `v1-faie2-flashnext`, `v1-faie2-flashnext-hf` | Flash-Next engine as published 2026-10-27 |

Paperwork for every version is in `docs/`.

## State

Each brain still runs as its own process. One binary and shared kernels are not done yet.

Concurrent text serving: see docs/CONCURRENT_SERVING.md for measured aggregate rates, limits, and rollback.


## GPU control Studio preview

See docs/GPU_CONTROL.md for the independently owned-worker control service, admission limits and safe commissioning. This opt-in sidecar does not replace the existing inference front door. Product milestone: docs/GPU_CONTROL_FINISH.md; remaining work: docs/GPU_CONTROL_NEXT.md.

## Current selected-model mode

Use Studio8340 or the existing8310 API with a model ID. The exclusive selector loads one requested model at a time with native-capacity profiles. See docs/EXCLUSIVE_MODEL_SELECTION.md. Legacy switch scripts and the simultaneous pool are alternative layouts, not concurrent lifecycle owners. Full-window quality is not established by capacity checks.
