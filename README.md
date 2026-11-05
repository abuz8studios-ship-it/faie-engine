# FAIE

Ahmad's inference engine for two RTX 5090s on Windows. Private.

## Use it

```
.\faie.ps1 status
.\faie.ps1 list
.\faie.ps1 run flashnext
.\faie.ps1 run 27b
.\faie.ps1 run glm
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
| `LOG.md` | What changed, newest first |
| `SESSION_LOG.md` | Every past session that changed FAIE files |

## State

Each brain still runs as its own process. One binary and shared kernels are not done yet.
