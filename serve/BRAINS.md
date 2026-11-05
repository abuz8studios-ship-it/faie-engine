# FAIE brains: the registry and the multi-brain front door (2026-11-03)
Private. Never post. FAIE is the only engine on this box; every brain below is served by FAIE's own engine or not at all.

## How it works
- **Registry** `serve/brains.json`, written by `python -I serve/brains_scan.py`. It scans `E:\ABU\MODELS\llm` and `G:\Models`,
  reads each model's own header (GGUF key/values of shard 1, or `config.json` + safetensors bytes) and records arch,
  layers, experts, files, bytes on disk, completeness. What FAIE can do with an architecture comes from one table in the
  scanner (`ENGINES`): engine, server, port, measured budget. Nothing in the registry is typed by hand except that table.
- **Front door** `serve/fn_server.py` on :8310 (`--config fn_backends.brains.json`). Each brain is its own FAIE engine
  process on its own port; :8310 routes by the request's `model`.
  - `GET /v1/models`: loaded brains first (`loaded: true`), then every other registered model (`loaded: false`), each with a
    `faie` card (status, arch, engine, port, budget, files).
  - A request for a registered brain that is not loaded gets **503 `brain_not_loaded`** with the reason and the engine it
    needs. It never falls through to another brain (before the registry, an unknown id silently went to the default).
  - A brain loaded after :8310 started answers without restarting :8310: down local backends are probed again on
    `/v1/models` and on each request for them.
- **Multi-brain = several FAIE engine processes at once**, each pinned to its GPU(s) and RAM budget, behind one door.
  GLM fills both cards with expert slots by default (`G2_RESERVE_MB`, 1.5 GB left per card), so a second brain on the
  cards needs GLM started with a larger reserve or the cards handed over in a GPU window. RAM: GLM locks 89.4 GB.

## Status words
| status | meaning |
|---|---|
| served | FAIE engine built, gated, wired behind :8310 (answers whenever its process is up) |
| engine-built | FAIE engine built and gated; wired in `fn_backends.brains.json`, process started on demand |
| building | FAIE engine work in progress (`engine/ds41/` for V4.1) |
| planned | next in the order (Ornith 1.5, order step 3) |
| arch-known | same architecture as a FAIE engine, but the engine is wired to one file set (dims/quant types); not gated on this file |
| component | drafter / MTP head of another brain |
| no-engine | on disk, no FAIE engine for this architecture |
| incomplete-download | shards missing (the V4.1 GSQ pack: 2 of 6, not needed; V4.1 is built from the master) |

## The brains (from `brains.json`, 24 models; budgets measured where cited)
| id | arch | status | on disk | engine / port | budget |
|---|---|---|---|---|---|
| glm-5.3-flash | glm5-next (46 L, 288 exp / 8) | **served** | 152.7 GB Q3_K_M (4 shards, `glm-5.3-flash-uncensored\Q3_K_M_fixed`) | `engine/glm/faie_glm2.exe --serve`, `faie_glm_server.py` :8312 | 2 GPUs x ~30.5 GB (2303/2307 expert slots), 89.4 GB RAM locked (HANDOFF 2) |
| qwen3.8-flash-next-faie2fn | qwen4exp (48 L, 512 exp / 10, mHC, PLE n-gram, indexer) | engine-built | 76.1 GB IQ3_XXS + 4.1 GB MTP | `engine/faie2fn.dll` in a `fn_server.py` instance :8311 | 2 GPUs 47.5 GB + KV, or one card + routed experts from pinned RAM (`fn_backends.onecard.json`) |
| qwen3.8-27b-faie2 | qwen35 dense (65 L) | engine-built | 22.4 GB Q6_K + 2.1 GB DFlash2 drafter | `engine/faie2.dll`, `faie2_server.py` :8300 (`serve_faie2.ps1 -Gpu N`) | one GPU: weights 24.5 GB + KV (file sizes, not a gate) |
| deepseek-v4.1-flash-1017 | deepseek_v41 (40 L, 384 exp / 6, hc 4, Engram L1/L14, CSA + indexer, 3 MTP) | **building** | 510.3 GB master on G: (475.2 GiB, FP4 experts + FP8 dense + FP8 Engram) | `engine/ds41/` | plan: dense ~11 GiB resident, hot experts VRAM, warm RAM, cold + Engram NVMe (`research/v41`) |
| ornith-1.5-35b-a3b | qwen35moe (41 L, 256 exp / 8) | planned | 21.9 GB Q4_K_M | FN family minus mHC/PLE/indexer | one card |
| nvidia-nemotron-3.5-lightning-30b-a3b | nemotron_h_moe (53 L, 128 / 6) | no-engine | 21.2 GB | | |
| muse-glimmer-30b (GGUF Q5, and HF on G:) | muse-glimmer | no-engine | 19.8 / 50.0 GB | | |
| gemma-4 E2B / E4B | gemma4 | no-engine | 3.1 / 5.0 GB | | |
| qwen3.6-27b-fable-fusion, huihui-qwen3.8-27b Q4_K_S, bonsai-27b x2, Qwen3.5-4B | qwen35 | arch-known | 2.7 - 18.5 GB | faie2.dll family | |
| glm-5.3-flash-maya-l IQ3_S (G:), glm-5.3-flash-uncensored (unfixed copy) | glm5-next | arch-known | 156.3 / 152.7 GB | faie_glm2 family (Q3_K/Q4_K slots only) | |
| lfm2.5-2.6b, minimax-video-prompt-enhancer-2.6b | lfm2 | no-engine | 1.7 GB each | | |
| qwen3-1.7b-base, nomic-embed | qwen3 / nomic-bert | no-engine | 4.1 / 0.3 GB | | |
| dflash-qwen3.8-27b, mtp-qwen3.8-flash-next | components | component | 2.1 / 4.1 GB | drafter / MTP head | |
"MiniMax" on disk is the 2.6B video-prompt enhancer (lfm2), not a MiniMax-M LLM. No DeepSeek other than V4.1 and no
MiniMax-M are on disk.

## Adding a brain
1. Its architecture gets a FAIE engine (built, gated against FAIE's own reference: for V4.1 that is `engine/ds41/ds41_ref.py`).
2. One row in `ENGINES` (serve/brains_scan.py): status, public id, backend name, engine, server, port, measured budget.
3. One backend in `fn_backends.brains.json` (`type: openai`, its port). Rescan: `python -I serve/brains_scan.py`.
4. Gate: its process up -> `GET :8310/v1/models` shows `loaded: true` -> a chat request through :8310 answers.

## Proof log
- 2026-11-03 11:48: registry + front door tested on a scratch port (:8319, same code, `fn_backends.brains.json`):
  24 models listed, GLM `loaded: true`; `ornith-1.5-35b-a3b` -> 503 brain_not_loaded (planned); `qwen3.8-27b-faie2` -> 503
  brain_not_loaded (:8300 refused). serve/tests: 22 tests OK.
- 2026-11-03 22:21 and 22:32 (GPU window run by a Codex agent with `brains_window.ps1 -Front -Keep`, GLM already down since
  21:31; its fixes: FN_ONE_CARD is a physical GPU selector, :8310 pidfile hand-over; backups `brains_window.ps1.bak_codex_*`):
  qwen3.8-27b-faie2 on GPU1 :8300 + qwen3.8-flash-next-faie2fn one-card on GPU0 :8311, cards 29.5 / 26.2 GB, :8310 restarted
  with `fn_backends.brains.json`. Both answered THROUGH :8310: "The capital of Jordan is Amman." (8 tok, 0.4 s / 0.7 s).
  Logs `serve/logs/brains_window_20261103_2{22058,23142}.log`.
- 2026-11-03 22:50 re-checked by the universal session: `/v1/models` 24 listed, loaded = the two brains; "Name the largest
  planet" -> both "Jupiter" through :8310; glm-5.3-flash -> 503 brain_not_loaded (:8312 down), not rerouted.
  **Two FAIE brains at once through :8310: PROVEN.** GLM + a second brain at once still needs GLM started with a larger
  `G2_RESERVE_MB` on one card (GLM owner's call).
- `appliance/watchdog.ps1`: GLM-mode revive config `fn_backends.glmfast.json` -> `fn_backends.brains.json` (one line, backup
  `.bak_20261103_brains`), so a revived :8310 keeps the registry.
