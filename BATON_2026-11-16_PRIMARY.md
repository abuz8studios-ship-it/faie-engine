# FAIE continuation baton — primary local model, 2026-11-16

## 1. Objective

Continue **one private FAIE project at `E:\ABU\FAIE2`**. The user's immediate
priority is the strongest practically useful downloadable model this home server
can run, working with Hermes, OpenClaw and other clients without new paid model
services. Broader scope explicitly includes **all model types: language, vision,
speech, image and video generation**. Every model should eventually run at its
supported trained capabilities/context, with measured stability and quality.

The user wants scientific evidence, reproducible experiments, a strict engine
foundation, adaptable model-specific implementations, Arabic-inspired techniques
tested against controls, and eventually verified self-improvement. Do not promise
universal intelligence gains, frontier parity, perfect execution or lossless
unlimited memory. The immediate primary-model road took precedence over breadth.

No new spending, model download or deletion was needed. **Do not delete everything.**
Any later cleanup needs an exact approved list and link/dependency/reclaimable-byte
checks. Never expose credentials. No subscription was cancelled or external
message sent by this session's integration gates.

## 2. Current state — rechecked for this baton

- Git: `main`, heavily dirty before this chat. Preserve existing work. Full status:
  `outputs/BATON_LIVE_STATE_2026-11-16.json` in the workspace below. No commit/push.
- FAIE front door **:8310 healthy**; primary **DeepSeek :8315 healthy**, model ID
  `deepseek-v4.1-flash`, configured context **65,536**, images enabled, version
  `1.1.53`, loaded. GLM :8312 is intentionally offline.
- Executable selected by `serve/ds4_core.json`:
  `engine/core/build-faie/faie-ds4.exe`; pack:
  `E:\ABU\MODELS\llm\deepseek-v4.1-flash-1017-gsq\maya-ds4`.
  This is **imported Maya/Strata code under MIT, compiled/served inside FAIE**,
  not evidence of an independently invented core.
- **Health label is misleading:** it says `DeepSeek V4.1 · EXL3 2.9 bpw`, while
  the configured pack/tensor map references the installed GSQ-RCO IQ2_XXS GGUF
  set. Verify actual files/configuration rather than trusting that label; correct
  the provenance/label next without inventing a quantization claim.
- Hermes default: `deepseek-v4.1-flash`, provider `faie-local`, configured
  fallback chain empty. OpenClaw default: `faie-local/deepseek-v4.1-flash`, no
  fallbacks. Existing session-specific choices can persist; no histories were
  reset. The already-running Hermes gateway was not restarted.
- `FAIE2-watchdog` task is running (state 4); it now supervises DeepSeek.
  `engine/glm/GPU_EXCLUSIVE.lock` is absent.
- Hardware: Ryzen 9 9950X, 16 cores/32 threads; about **125.6 GiB OS-visible RAM**;
  two RTX 5090s, **32,607 MiB each**. Baton GPU snapshot: **32,093 / 31,052 MiB**
  used. These are occupied, not spare experiment GPUs; not peak measurements.
- The active service is shared with background agent requests. A healthy HTTP
  endpoint does not establish low TTFT or an idle inference worker.

Workspace and deliverables:
`C:\Users\wirec\Documents\Codex\2026-11-16\faie-27b-concurrent-serving-an-opt`

Useful commands from the project:

```powershell
.\faie.ps1 status
.\faie.ps1 run deepseek
.\faie.ps1 run glm       # manual rollback; also selects local agent defaults
```

These are whole-GPU switches. Announce downtime, verify ownership/watchdog flags,
and use tested cleanup/rollback paths. Do not kill by executable-name sweeps.

## 3. Decisions and boundaries

- **DeepSeek is a provisional practical primary**, not a proven global
  intelligence winner. GLM remains on disk as the working rollback.
- Current official online cards were checked. Kimi K3.1 Pro is downloadable,
  2.8T parameters in MXFP4; a simple 4-bit calculation is about 1.4 TB before
  overhead, far beyond resident RAM+VRAM. SSD offload is a separate unmeasured
  project. Qwen4-Max's November 16 announcement offers cloud access and promises
  smaller open-weight Qwen4 models later; it does not supply a Max download.
  MiniMax M3.1 Flash has potentially fitting quants, but no local evidence yet
  justifies replacing the installed primary with a new download.
- Vendor scores do not transfer to this quantized checkpoint. No Fable/Astra/
  Opus parity, official HLE score, intelligence gain or weight learning was proven.
- Keep model-declared context, configured context, verified prompt length,
  generated output count, task quality and throughput separate.
- No Arabic/religious/ratio hypothesis has a newly established speed or
  intelligence gain in this continuation. Use testable hypotheses, not numerology.
- Main local model defaults changed; this does not prove every auxiliary speech,
  search or plugin service is offline/free, or that old sessions stopped using
  their previously chosen provider.

## 4. Completed work and evidence

### Primary model and actual agents

- Same authored coding/data tasks passed **twice on GLM and twice on DeepSeek**.
  Code repair: 46 external pure-function cases. Data report: independent Decimal
  calculation and unchanged CSV input. External checks reran after final answers.
  These small samples do **not** establish a quality ranking.
- DeepSeek capability gate: **12/12 checks**, six twice: contrasted synthetic
  image labels, Arabic root, arithmetic, structured weather-tool round trip, and
  **36,833-token** archive recall. Weather output was synthetic tool data, not a
  live weather lookup.
- Actual Hermes and actual OpenClaw ran tools and produced checked artifacts
  **twice each on GLM, then twice each on DeepSeek**. Hermes used the configured
  default on the second GLM run and on DeepSeek runs. OpenClaw used isolated
  configs matching the local endpoint/model, with file/exec tools and no delivery.
- Forced shutdown of the owned DeepSeek server tree recovered through watchdog
  **twice: 60.81 s and 59.33 s**, with new PIDs. DeepSeek remained selected after
  all activation gates passed.

### Core integration

- `faie.ps1`: accepts `run deepseek`, includes :8315 in status. Model-list curl
  timeout increased 5→15 s after observing **8.22 s** discovery of offline
  backends; the old status call silently omitted the loaded model row.
- `serve/switch_brain.ps1`: DeepSeek now uses `serve_ds4.ps1` / FAIE core :8315;
  it previously launched the older external generic server path. Stops the owned
  DeepSeek tree when switching away and repoints agents.
- `appliance/watchdog.ps1`: DeepSeek supervisor row and :8315 readiness check.
  Its scheduled task was found stopped and started. Recovery exercised it twice.
- `learning/point_agents.py`: scoped changes instead of global replacements;
  provider/API transport updates together, backups, concurrent-write detection,
  rollback of owned writes. `--make-default` explicitly replaces an unrelated
  Hermes default and disables fallback chains. DeepSeek operational context is
  currently guarded at 65,536. OpenClaw's stale model label and 48K output setting
  were corrected; it now has an **8192-token operational output cap**, not a
  proven trained output maximum.
- `registry/runtime_profiles.json`, `tools/faie_catalog.py`: two validated runtime
  profiles (GLM/DeepSeek), actual binary/config identity, context reconciliation,
  direct health, provenance and hashes. Full inventory retained separately.
  Missing/invalid/mismatched live context fails closed. This supplements the old
  serving registry; it does not magically add every architecture.
- Scoped route tests **7/7 twice**. Final catalog regression tests **9/9 twice**.
  PowerShell parsing passed. Focused Git whitespace check passed with the existing
  Windows CRLF recognized.

### Agent runtime from the preceding phase

`tools/faie_agent.py`, `tools/faie_swarm.py`, `tests/test_agent_runtime.py`:
structured tools, hash-checked edits, fixed external check commands, verification
feedback, bounds, audit checkpoints and disjoint independent jobs. **24 CPU gates
passed twice.** GLM also passed exact **128,000-token input + tool** gates twice
(127.313 / 118.578 s). This is not 128K output. The coordinator is not continuous
batching, autonomous delegation or a model-weight upgrade. It is not an OS sandbox;
checkpoints do not implement automatic crash replay.

### Unsuccessful local code-evolution trial — do not rebrand as success

- Local DeepSeek through Hermes proposed context checks in an isolated catalog
  copy, but the high-reasoning trial exceeded its requested soft run budget under
  shared traffic. Only that owned test CLI tree was stopped.
- One retry with an external **240 s hard deadline** timed out at **240.14 s**.
- The partial proposal failed opener-construction error handling. The host moved
  opener creation into the exception boundary, then passed **10 external cases
  twice**, checked code outside `health()` unchanged and frozen evaluator/baseline
  hashes unchanged, and installed the completed source.
- **Local candidate was not autonomously accepted.** No GRPO, optimizer update,
  checkpoint training or intelligence improvement resulted.

### Native experiments and operational failure

- Separate `engine/faie2_hostkv_experiment.cu/.dll` compiled successfully. Optional
  `FAIE2_HOST_KV=1` places full target/draft caches in mapped pinned RAM, retaining
  full attention/dtype. Single lane only; snapshots/parking/images guarded off.
  **No GPU correctness, memory-capacity, throughput or quality gate; unpromoted.**
  Builder/build log: `work/make_hostkv_candidate.py`, `work/build_hostkv.cmd`,
  `work/build_hostkv.log`. Stable native source/DLL were not replaced.
- Earlier `faie2_bounded_experiment.*` remains separate/unpromoted; its eviction
  changes attention and may forget facts. Do not confuse it with full host KV.
- First temporary DeepSeek comparison cleanup hit PowerShell's empty-byte-array
  → null trap restoring a log file, skipping the GLM restart. GLM was immediately
  manually restored, then the cleanup finally path was corrected. Do not blindly
  rerun old lifecycle scripts. `work/compare_deepseek_window.ps1` is corrected;
  the later activation/recovery script actually passed.

## 5. Artifacts

All paths below are relative to the current workspace unless stated otherwise.

- `outputs/PRIMARY_MODEL_REPORT.md` — model choice, observed results, sources,
  limitations, commands and rollback. Read this first after the baton.
- `outputs/ENGINE_FOUNDATION.md` — actual foundation, provenance, registry and
  scientific gate; unfinished modality/context work.
- `outputs/MODEL_STORAGE_REVIEW.md`, `.csv` — **1135 entries / 2533.4 GB logical**,
  five drives, 54 unreadable folders. Not a complete disk-usage audit. Duplicate
  hints are names/size-based, not hashes or reclaimable-byte proof.
- `outputs/model_inventory_all_drives/models.json` — raw full model inventory;
  some role classifications include components/test fixtures. Legacy registry
  support labels are not fresh evidence of actual engine support.
- `outputs/ENGINE_CATALOG_FINAL.json` — direct healthy DeepSeek, unavailable GLM,
  runtime/inventory hashes and complete profile linkage.
- `outputs/PRIMARY_FINAL_RECEIPT.json` — final native/config hashes and local
  agent default summaries; `BATON_LIVE_STATE_2026-11-16.json` is the fresher health/
  Git/default check for this baton. `BATON_WATCHDOG_2026-11-16.json` records task state.
- `outputs/model_comparison_{glm,deepseek}_{1,2}/receipts/` — actual task events,
  checks, usage and results. `deepseek_capabilities.jsonl` — all 12 capability cases.
- `outputs/hermes_{local_gate,deepseek}_{1,2}.*`,
  `outputs/openclaw_{local_gate,deepseek}_{1,2}.*` — actual agent receipts.
- `outputs/deepseek_recovery_{1,2}.json`; `work/activate_deepseek.ps1` and `.log` —
  accepted high-level activation and recovery lifecycle.
- `outputs/local_evolution_host_receipt.json`, `local_evolution_review.diff`,
  `local_model_catalog_proposal.py`, `faie_catalog_final.py` — separate model
  proposal and host correction. Raw trial/retry receipts retained.
- `outputs/FAIE_PRIMARY_RUNTIME_CHANGES.zip`, `primary_source_hashes.json` —
  current source/registry/docs, no weights or credentials. Native binaries already
  reside in the project; this bundle does not package them.
- `work/routes_before/` — byte-exact originals of edited route/helper/watchdog
  source. Agent configuration backups are beside their original private files,
  **not** in the deliverable ZIP. Do not print/copy credential-bearing configs.

Large-file dependency: the sixth DeepSeek GGUF shard is a symbolic link to
`D:\ABU\MODELS\deepseek-v4.1-engram\DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`
(110.6 GB). **Keep it.** The pack's small `engram.bin` is hash metadata, not that
table. Original DeepSeek safetensors on G: are ~510.3 GB; no deletion approved.

Prior broader native/GRPO work:
`E:\ABU\FAIE2\BATON_2026-11-16_CODEX.md` and
`C:\Users\wirec\Documents\Codex\2026-11-15\files-pasted-by-the-user-faie\outputs\FAIE_BATON_2026-11-16.md`.
Their **GLM-active** state is superseded by this baton; their unfinished research
notes still matter.

## 6. Open items, in priority order

1. **Shared-engine scheduling and real code work:** background requests queued
   the local coding trial for long periods. A sampled `/status` showed a 55,751-
   token prompt still reading after ~241 s, with another request queued. Do not
   infer intelligence or speed differences from those trials. Diagnose client
   budgets, prompt reuse, queue admission, cancellation and active workload.
   Hermes' soft run budget was not a hard wall deadline in this trial; preserve
   an external hard deadline for bounded experiments. Do not cancel unowned jobs.
2. Correct stale labels/provenance and reconcile the old serving registry with
   actual packages and the new profile catalog. Current active DeepSeek's label
   and historical registry entries are misleading.
3. Run a larger held-out multi-file coding/debugging and tool-dependency suite on
   the actual quantized primary and fallback, with immutable external evaluators,
   controlled workload/order, explicit budgets and failure receipts.
4. **Full trained context remains unverified:** DeepSeek declares 1,048,576 but
   serves 65,536, longest present recall gate 36,833. GLM declares 1,048,576,
   configured 262,144, verified input/tool 128,000. No 128K generated-output gate.
   Use cloned configs and staged capacity/quality/memory gates; do not simply
   lift helper guards or advertise 1M. Distinguish 128000 from 131072.
5. Map and implement universal modality/architecture adapters. Existing speech,
   image/video assets must not be discarded because a language model is selected.
   Inventory presence, API compatibility and a backend adapter are different.
6. Native host-KV and prior bounded-memory experiments need independent GPU
   correctness and quality controls before any promotion. Follow original weights
   and full-attention references. Do not call eviction lossless memory compression.
7. Actual GRPO/weight learning remains unfinished. Prior handoff found local
   `qwen3-1.7b-base` HF weights but `GRPOTrainer` import failed missing `mergekit`.
   That small pilot is not the primary DeepSeek model. Do not randomly edit model
   vectors, loosen evaluator gates or call retries/SQLite memory weight learning.

## 7. Next-session instructions

1. Read this baton and `PRIMARY_MODEL_REPORT.md`; recheck live :8310/:8315,
   `/status`, watchdog, GPU holders, flags, Git dirt and actual agent defaults.
   Consult `E:\ABU\AGENTS.md`, project `CLAUDE.md` and latest `LOG.md`.
2. **First useful action:** inspect the stale DeepSeek label and actual pack
   identity, then investigate the shared queue/budget behavior before launching
   another long coding or context experiment. Use existing receipts; no rescan
   of every drive is needed just to rediscover the models.
3. Keep the current primary available. For unavoidable GPU windows, announce
   downtime, acquire the exclusive lock with `CreateNew`, verify actual PID trees,
   restore the chosen primary in an outer `finally` independent of log restoration,
   and remove only locks owned by the experiment. Do not revive GLM and DeepSeek
   against each other. The working rollback is `.\faie.ps1 run glm`.
4. Do not commit/push/publish, delete model assets, download a large replacement,
   spend, send external messages or change unrelated services without applicable
   authorization. User authorized continued local improvement and controlled model
   switching; authorization is not a blank check for the listed actions.

Catalog command (use a **new** output path; it refuses overwrite):

```powershell
python .\tools\faie_catalog.py --manifest .\registry\runtime_profiles.json `
  --inventory C:\Users\wirec\Documents\Codex\2026-11-16\faie-27b-concurrent-serving-an-opt\outputs\model_inventory_all_drives\models.json `
  --out C:\path\to\new-catalog.json --probe
```

## 8. Usage ledger and efficiency

Reliable total Codex token/cost accounting was unavailable. Some model-call usage
is retained in event receipts; do not infer a complete ledger from text length.
No new paid provider or download was used. Evidenced time sinks: the full scan
took ~192 s; shared native queue/prefill delays; an overrun of the first Hermes
coding trial (>800 s observed) and the 240.14 s hard-deadline retry.

Reduce repeat work: use the named inventory and receipts; inspect targeted
functions; keep independent metadata reads batched; avoid raw giant transcripts
and checkpoint hashing unless the decision needs them; use explicit hard deadlines
and an announced quiet test window for comparative benchmarks.

### Pickup prompt

> Continue FAIE from `E:\ABU\FAIE2\BATON_2026-11-16_PRIMARY.md`. DeepSeek V4.1
> Flash is the healthy primary at :8315 behind :8310; Hermes/OpenClaw defaults are
> local DeepSeek, watchdog recovery passed twice, GLM is retained offline for
> rollback. Preserve the dirty checkout. First audit stale package labels and
> shared queue/budget behavior; then run representative held-out agent tasks and
> staged context gates. Full 1M context, universal modalities and autonomous
> weight improvement remain unfinished. Read the baton before changing runtime.
