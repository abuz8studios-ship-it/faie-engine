# FAIE continuation — exclusive model selection — 2026-11-17

## 1. Objective

Make the four installed main models usable at their declared native capacities,
with safe model selection, measured resource use and independently checked quality.
**User correction: one selected model at a time, not four concurrently resident.**
The earlier simultaneous pool and its2K/4K limits are superseded. The main project's
independent native engine, Arabic-first learning and broader quality goals remain
unfinished; preserve E:/ABU/FAIE2/FINISH.md.

## 2. Current state

- Project E:/ABU/FAIE2; main, HEAD beccd5c651202d814c6c82d3cc750ef3ce34f68f;
  **204 dirty entries before this handoff**. Preserve all prior work; no commit/push.
- Workspace C:\Users\wirec\Documents\Codex\2026-11-17\files-pasted-by-the-user-faie; PowerShell; Python C:/Program Files/Python311/python.exe.
  E: writes/local sockets/process inspection often need sandbox escalation.
- Live recheck 2026-11-17T23:22:51Z: Studio8340 PID41224, front8310 PID25296,
  selector8350 PID47556; DeepSeek native wrapper8315 PID28376. Only DeepSeek's
  native model port is listening;8300/8311/8312 are closed by design. PIDs are
  snapshots: recheck ownership before lifecycle actions.
- Selector mode exclusive-on-demand, active DeepSeek, ready. Native status
  busy=False, queued=0.
  Last prompt_tokens=69251 is activity metadata,
  **not an independently graded recall result**; phase text can remain stale after busy clears.
- GPU snapshots:0=24373MiB used,1=22936MiB,32607MiB total each, utilization0%.
  Hardware:2xRTX5090,128GB installed RAM (~125.58GiB visible), Ryzen9950X,
  ASRock X870E Taichi. No shared64GB allocation or measured transfer bandwidth claim.
- Runtime control/UI comes from
  C:/Users/wirec/Documents/Codex/2026-11-16/re/outputs/FAIE-Studio,
  **not directly from E: for controller files**. The selector/native serving
  dependencies are at E:/ABU/FAIE2. Keep both owning/package copies aligned.
- Current package42 manifest entries verified; ZIP entry allowlist/hashes verified.
  Source hashes and sanitized live metadata are in the handoff JSON.

## 3. Decisions and authorization

- Selecting a model in Toolbox and sending a request loads that model on demand.
  A serialized request lock preserves the current response before switching;
  repeated requests reuse the resident model. One active + up to4 waiting slots;
  queue deadline900s, upstream timeout1800s, model startup deadline600s.
- Only faie-model-selector is enabled for controller startup. Old duplicate-Qwen
  profiles and faie-four-model-pool are disabled alternative layouts. Do not
  restore simultaneous serving as the default or use legacy global switch scripts
  alongside this lifecycle owner. One Windows Job contains selector descendants.
- User explicitly chose **let the existing long agent request finish**. It did;
  later agent requests also ran. An owned validation-selection boundary was used
  for maintenance. Recheck busy state and preserve current work; do not treat old
  shutdown authorization given while cards were unused as permission to kill a
  newly busy request. Ask only if cancellation genuinely becomes necessary.
- Keep existing model files, quantizations and notices. No download/deletion,
  drive clearing, spending, external publication or communication authorized by
  this handoff; no commit/push occurred. No credentials needed for these local
  endpoints. Never print/store the Studio csrf_token.
- Model capability is distinct from runtime working memory. A model file does
  not contain a preallocated conversation cache; additional memory is architecture-
  dependent, not automatically another model-sized450–500GB.
- No purchase was required for this setup. E: held ~1.83TB data/~173GB free at
  inspection; clearing it breaks live paths and does not add RAM/VRAM.4TB is a
  backup-capacity suggestion only. Board/CPU officially support up to256GB RAM;
  all4 slots currently hold32GB DIMMs. No kit purchased or upgrade compatibility
  beyond published maximum validated. Qwen4-Max hosted release was checked;
  no Qwen4 weights downloaded or local support established.

## 4. Completed work and proof

| Model ID | Configured capacity | Active placement |
|---|---:|---|
| qwen3.8-27b-faie2 |262144|Q6 target/Q8 drafter, GPU0 + full FP16 host-mapped KV|
| qwen3.8-flash-next-faie2fn |262144|existing IQ3_XXS, both GPUs|
| glm-5.3-flash |1048576|existing Q3_K_M pack, both GPUs, host KV streaming|
| deepseek-v4.1-flash |1048576|existing IQ pack, both GPUs + RAM/file expert tiers|

- Real exclusive switch/capacity/391-answer gate passed twice for all4 models
  (8 requests). Each native capacity was read back; other3 native ports closed.
  Timings include model loading, not a matched decode throughput benchmark.
  These are **allocation/capacity + short-answer checks, not full-window quality**.
- Qwen host-KV candidate is the prior engine/faie2_hostkv_experiment.cu/.dll,
  opt-in FAIE2_HOST_KV=1. Stable engine/faie2.dll was not overwritten. Six full-
  logit hashes matched stable references twice at4K, and twice at262K with drafter
  allocated. Existing1537-token prefill/speculative continuation checks passed twice.
  Candidate is single-lane/text-only with snapshots=0/park=0; no sliding eviction.
  Long-context PCIe access can be slow. Qwen does **not** use both GPUs for target
  computation in this profile. Its cache is21GiB at262K including drafter.
- Selector lifecycle/reuse/unknown-model/owned cleanup gate passed twice with
  harmless CPU children; on-demand catalog refresh passed twice; HTTP20/20 twice.
  Inference body limit64MiB, lifecycle/control body limit1MiB. Host/Origin/token
  protections retained. Both source and running package control files updated.
- Fixed final Studio model-discovery timeout: unused GGUF proxy is disabled.
  Guarded POST /api/studio/refresh-proxy-discovery on front8310 applies only
  owner-configured removal of unavailable local proxies, with same-origin/Host
  checks, empty body and X-FAIE-Refresh-Config:1. It cannot remove loaded backends
  or add/change providers. Tests and actual front/Studio lists passed twice;
  no model restart occurred for that refresh. studio_api.py deliberately reloads
  per request. Do not re-enable unused GGUF probing casually.
- Model lists distinguish one loaded model from3 available on demand. Top-level
  loaded/context_length fields are current. Nested .faie metadata from old
  serve/brains.json can still cite obsolete engines/speeds; do not trust those
  legacy cards over current configs/native health.
- GLM/DeepSeek still use the declared imported Maya/Strata core. This is not the
  completed independently authored replacement or an intelligence/GRPO improvement.
- Earlier work retained as historical: admission backlog5->128; duplicate-Qwen
  761–767 aggregate output tok/s; a four-model co-resident smoke run; loader-page
  reclamation freed1.17->66.88GiB available RAM without unloading. Those throughput
  figures/configurations do not describe the current exclusive profile.

## 5. Artifacts

Current outputs root: C:\Users\wirec\Documents\Codex\2026-11-17\files-pasted-by-the-user-faie\outputs

- FAIE_HANDOFF_2026-11-17_EXCLUSIVE.md: this continuation brief.
- HANDOFF_LIVE_VERIFICATION_2026-11-17_EXCLUSIVE.json: sanitized live snapshot,
  owning source/DLL hashes and package/ZIP validation; no tokens or prompt content.
- EXCLUSIVE_MODELS_RUNNING.md and FAIE-Studio-0.1.0-exclusive-models-Windows.zip:
  current report/local host-specific unsigned preview. ZIP SHA256
  321e9d0d0141807e38493e6c706c2e38a3505ba6d1dd003464bf4ce413b9b89f.
- exclusive_models/: functional_gate.json, stable_1/2.json, host_1/2.json,
  host_full_capacity_1/2.json, prefill_host_1/2.txt, host_kv_verification.json,
  selector_lifecycle_gate.json, catalog_gate.json, discovery_refresh_gate.json,
  http_1/2.txt, live_discovery.json, FINAL_STATE.json and operational logs.
- Context/memory audit: outputs/context_audit/CONTEXT_LIMIT_AUDIT.md. Qwen and
  Flash-Next declare262144 native, optional1M extension requiring proper scaling.
  Do not label their current profiles1M. Official cards were checked this session.

Owning source: serve/faie_model_selector.py, serve/faie_model_pool.py (loader
helper), serve/faie_control_server.py, serve/faie_gpu_control.py,
serve/fn_backends/{__init__,openai_compat}.py, serve/studio_api.py,
serve/fn_backends.brains.json, registry/gpu_profiles.json,
registry/exclusive_models/*.json, registry/runtime_profiles.json.
Current docs: docs/EXCLUSIVE_MODEL_SELECTION.md; main FINISH.md remains incomplete.

Scripts: this chat work/prepare_exclusive_models.py, activate_exclusive_updates.py,
exclusive_live_gate.py, finalize_exclusive_models.py, kv_equivalence_probe.py,
run_kv_validation.py, selector_lifecycle_gate.py, selector_catalog_gate.py,
extend_context_body_limits.py, fix_exclusive_discovery.py, discovery_refresh_gate.py.
Do not rerun activation/finalization blindly: they change runtime/configs and some
historical receipt paths. work/exclusive_models_before holds exact rollback copies;
work/four_model_pool holds prior layout/cache/startup backups.

## 6. Open items, in order

1. Real long-input quality/retention, output stability, memory plateau, performance
   and cancellation gates at progressively larger windows on the selected model.
   No full262K/1M input quality test completed. An agent prompt being accepted/read
   or a capacity allocation passing is not such a test.
2. Audit agent-side context/output metadata and actual Hermes/OpenClaw tool
   workflows in exclusive mode. Defaults were not repointed to different weights;
   do not assume every client now exploits the server's full window.
3. Exercise abnormal worker failure, restoration, queued cancellation/slow clients
   and safe busy-model switching beyond the simple lifecycle checks. Windows
   reboot/logon, signing, clean-machine install and updater remain unverified.
   Legacy scheduled tasks kept prior enabled settings after Windows denied changes;
   no permission bypass was attempted.
4. Qwen/Flash-Next1M positional extension is not implemented/verified here. Qwen
   mapped-KV speed, dual-GPU target execution and broader vision paths remain open.
   GLM/DeepSeek core origins stay declared; new independent model generation,
   oversized-MoE path, Arabic-first training, general learning,128K generated
   output and modalities remain unfinished under the original FINISH.md.

No present blocker requires user input for safe read-only profiling. User input
is needed only if an active job must be cancelled, or a purchase/destructive or
external action is genuinely proposed.

## 7. Next-session instructions

Read this brief, main FINISH.md, applicable instructions and current config. Recheck
Git,8350 /health, selected native /status and8340 /v1/models without prompting or
switching. Read the handoff JSON and frozen receipts before repeating tests.

First useful new action: design one bounded selected-model long-input gate with
frozen seeded facts, explicit expected answers/negative controls and measured
memory/latency; start at a tractable window (e.g. Qwen8K/32K), preserve the current
job and record limitations. Keep extended quality claims separate from capacity.
Do not perform another broad model discovery/download or recreate the old pool.

Existing CPU checks, when relevant to new changes:
FAIE_CONTROL_TEST_MODULE=E:/ABU/FAIE2/serve/faie_gpu_control.py;
python E:/ABU/FAIE2/tests/test_gpu_control_http.py (20checks).
Model switches occur by POST /v1/chat/completions to8310 with the explicit model
ID; this is a real load/unload action and can wait behind long inference. Studio
requests require its per-process token; never print it. Health/model-list GETs do
not trigger a model switch.

## 8. Usage ledger and efficiency

Reliable session-wide assistant input/output tokens, cost and exact total model
calls are unavailable. The exclusive functional receipt contains8 short generation
requests; it is not a session ledger. Numerical probes/prefill and earlier serving
experiments are separate receipts; do not invent totals across them.

Evidence-backed sinks: an initial mistaken simultaneous-serving requirement,
several safe allocation/rollback attempts, repeated packaging, Windows formatting
corrections and waiting for existing long agent work. Reduce repetition by:
1. Preserve the one-selected-model requirement and native-vs-extended windows.
2. Use frozen hashes/final receipts and current owning sources; test affected
   behavior only, with new output directories rather than overwriting baselines.
3. Inspect busy/queue state before maintenance; use controlled lifecycle ownership
   and an owned selection boundary instead of repeated stop/reload experiments.
