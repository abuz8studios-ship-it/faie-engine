# FAIE continuation — GPU Studio and engine comparison — 2026-11-17

## 1. Objective

Build one private, independently implemented FAIE engine and usable app. User wants
independent control of both GPUs, efficient cooperation when supported, universal
model/agent integration, Arabic-first root/pattern/sense memory and evidence-led
continuous improvement. Study others' methods without copying their implementation
or relabeling imported code. The current local GPU-control milestone is verified;
the full native engine, general learning, multimodal and superiority goals are not.

Latest user request was a handoff after comparing FAIE with FreeToken, Strata,
M-Strata, other local engines, edge systems and small-model/compression claims.

## 2. Current state

- Project `E:\ABU\FAIE2`; branch `main`, HEAD `beccd5c`; **192 dirty entries** at
  this handoff recheck, before adding this new baton. Preserve all existing work.
- Workspace `C:\Users\wirec\Documents\Codex\2026-11-16\re`; Windows PowerShell;
  Python `C:\Program Files\Python311\python.exe`. E: writes, process inspection
  and local sockets often need sandbox escalation. No credentials needed for
  verified local endpoints. Never print the controller request token.
- **Live-probed:** Studio `http://127.0.0.1:8340`, service `faie-gpu-control`0.1.0;
  native worker GPU0 on8331, PID44804; GPU1 on8332, PID2860. Both healthok,
  eight text lanes each, queue_depth0. PID42208 is stopped history, not active.
- Both RTX5090s report32607MiB total; current used28661/27426MiB, utilization0%.
  These are snapshots. Peer read/write topology reports unsupported; CUDA transfer
  bandwidth is unmeasured. No software can assume a shared64GB allocation.
- **Runtime code is served from the portable package**, not directly from E:
  `outputs\FAIE-Studio\serve`, with assets under `studio\dist`. E: holds integrated
  source. Changes to E: alone will not update the running package process.
-17 installed source files reverified by SHA256. Portable23-file manifest and ZIP
  were verified at packaging; latest handoff script rechecks that manifest too.

## 3. Decisions and authorization

- User explicitly authorized a swarm and later said: **"You are allowed to close
  and turn off whatever is alive right now because I'm not using the cards."**
  This allowed GPU commissioning; do not re-ask routine permission already granted.
- Original DeepSeek wrapper27692/native31028 and watchdog31864 were stopped.
  `serve\logs\brain_ds4.expect_up` was backed up/removed. Windows denied disabling
  scheduled tasks: FAIE2-watchdog, FAIE2-glm and AishaSub13FAIE2 retain prior enabled
  settings. Reboot/logon behavior is untested. No bypass of Windows permissions.
- Existing front door8310 and evolution service8320 were preserved. **8320 is not
  Studio**; initial port collision was corrected to8340. CLM34320/Kinect18084 were
  left running because enough VRAM was available. Recheck PIDs before acting.
- Existing Hermes/OpenClaw DeepSeek defaults were not silently redirected to
  different weights; those DeepSeek-dependent routes are currently paused.
- Stop only controller-owned workers through Studio. Do not use legacy shared
  lifecycle scripts alongside these workers. Controller reservations are estimates,
  not hard hardware quotas; UUID masking is not hostile-code isolation.
- No commit/push/publication/spending/model download or deletion was performed.
  Handoff authorizes no new external action. New controller/adapter/launcher code
  is original; existing platform/UI/model dependencies and notices remain.

## 4. Completed work and evidence

**Studio:** integrated GPU ownership/admission/lifecycle, fixed owner profiles,
Windows Job containment, bounded logs, loopback Host/Origin/token checks, streamed
chat routing to immutable owned endpoints, explicit worker selection without
silent fallback, live readiness header, read-only semantic-memory view and native
windowless Windows launcher opening an Edge/Chrome app window.

- Final20controller +18HTTP +5memory checks passed **twice** against installed
  source. Includes real harmless Windows child lifecycle, admission races,
  endpoint reservations, routing/CSRF/path checks, SSE and actual demo recall.
- Final hardware runs**3/4** passed13checks each on the same controller source:
  selected-card allocation, concurrent generation/reference token equality,
  independent stop/reload and surviving worker PID/output. Each worker added
 27327MiB in the measured workload; configured reserve30000MiB.
- Hardware run1 was earlier passing source; run2 safely failed before child start
  due Windows connect-timeout on an unused port. Final code uses exclusive bind
  availability probing. External bind-after-probe races remain possible.
- Actual packaged UI: start both workers, chat GPU0=>42/GPU1=>seven, stopGPU0,
  continue GPU1=>42, reloadGPU0 with newPID, both ready. Learned query `source of
  water`=>spring; `عين`=>ambiguous_root abstention. Edge app window observed;
  actual interactions used its same local app through the in-app browser after a
  native-window inspection approval timed out. No approval rejection bypassed.
- Strict TypeScript/Vite build passed; final asset `index-C7dGbSAq.js`. Native EXE
  compiled. Local unsigned, prerequisite-dependent preview; no clean-machine
  install/signing/updater/public-release claim.

**Comparison:**32 verified-source research targets, zero rival engines executed.
Published claims are explicitly separate from local measurements. Names 'InGen'
and 'little giant' unresolved; Edge0 is a plausible 'Edge'; Youtu vsYOLO tentative.
One Strata post's1500tok/s is input prefill, about50tok/s output.4-bit weights
are distinct from32/64-bit OS architecture. Small-model wins are task-specific.

**New FAIE throughput baseline**, identical335-token rendered prompt,512 outputs
per request,48-token warmups for each profile, two repetitions through Studio:

| Profile | Aggregate end-to-end output tok/s, runs1/2 |
| --- | --- |
| GPU0 C1 |106.25 /106.25|
| GPU0 C2 |199.55 /199.56|
| GPU0 C4 |318.66 /317.61|
| GPU0 C8 |393.39 /392.84|
| GPU1 C1 |101.94 /101.51|
| Both cards C8each,16requests |633.78 /611.84|

All64 measured outputs were512tokens and byte-identical on this single prompt.
Single-request server decode-only about128tok/s. No broad quality or rival parity
claim. Dual-card median TTFT3.893/6.254s; observed batch sizes3/5 and2/4/6 rather
than sustained8/8. Request admission/batch formation needs investigation; cause is
not proven. Do not compare directly with historical1000+aggregate receipts with
different DLLs, workloads, contexts and timing definitions.

## 5. Artifacts

All following output paths are beneath
`C:\Users\wirec\Documents\Codex\2026-11-16\re\outputs`:

- `FAIE-Studio\FAIE Studio.exe`, package README, THIRD_PARTY_NOTICES.txt,
  MANIFEST.sha256.json; `FAIE-Studio-0.1.0-Windows.zip`.
- `FAIE_GPU_CONTROL_REPORT.md`; `gpu-control\gates.json`, six suite text receipts,
  FINAL_VERIFICATION.json, SOURCE_VERIFICATION.json, PACKAGE_VERIFICATION.json,
  FAIE_GPU_CHAT.png and FAIE_GPU_CONTROL.png.
- `gpu_hardware_gate_3\result.json`, `_4\result.json` final; `_1`historical and
  `_2`safe-failure retained.
- `inference_comparison_2026-11-17\COMPARISON.md`, RESEARCH_ROSTER.csv,
  FAIE_MEASURED_SCORECARD.csv, faie_baseline.json, compare_baseline.py,
  COMPARISON_VERIFICATION.json and FINAL_STATE.json.
- `HANDOFF_LIVE_VERIFICATION_2026-11-17.json` current snapshot, no request token.

Owning E: source: `serve\faie_gpu_control.py`, `faie_control_server.py`,
`faie_studio_memory.py`; `serve\studio\src\sections\GpuControl.tsx` and `GpuControl.css`,
`SemanticMemory.tsx`, `Chat.tsx`, `App.tsx`, `lib\api.ts`;
`registry\gpu_profiles.json`, `gpu_control_provenance.json`;
`appliance\StudioLauncher.cs`; `tests\test_gpu_control.py`,
`test_gpu_control_http.py`, `test_studio_memory.py`; GPU_CONTROL docs.

Staging/build/backup scripts under `work\gpu-control`. Takeover snapshots under
`takeover`; exact source/RESUME/flag backups under `backup`. **Do not run historical
package_preview.py blindly: it regenerates disabled profiles.** Preserve the live
enabled registry and use the final pipeline/receipts deliberately.

## 6. Open items

1. Profile current concurrent request arrival, HTTP listener admission and native
   batch formation. The sidecar inherits the default HTTP listen backlog unless
   changed; inspect before proposing a controlled backlog/queue experiment. This
   is a hypothesis, not demonstrated causation. Preserve source and output gates.
2. Build a complete original oversized-MoE path spanning VRAM/RAM/SSD, asynchronous
   loading, exact expert prefetch, CPU/GPU execution and bounded cache/KV. Changing
   routing/model weights is a distinct training/quality experiment.
3. Add independently validated different models and contexts. Current product
   profiles are the same27B model on each card,8lanes/2048 context, text-only.
4. Owner-reviewed learning UI, validated Arabic morphology/unseen concepts and
   continual-learning interference. Current memory UI read-only; twelve-concept
   encoder demo is not general understanding. Existing explicit owner CLI learns;
   primary LLM weights were not trained.
5. Original DeepSeek execution still ends at experimental layer0. Preserve prior
   numerical/memory/semantic batons; new27B serving does not finish that path.
6. Mobile/CPU portability, vision/speech/video, transfer bandwidth, signed installer
   and updater remain open. No evidence supports global superiority or1500single-
   stream outputtok/s. No blocker needs user input for safe profiling/research.

## 7. Next-session instructions

Read this baton, applicable instructions, LOG/README, then the specific current
receipt. Recheck Git and live services. Preserve the dirty checkout and original
DLL/model hashes. Do not rerun discovery, downloads or all old gates unnecessarily.

First useful action: inspect `faie_baseline.json` per-request queue_ms, batch_size,
prefill and decode timings alongside current sidecar listener settings; design one
bounded, matched experiment with unchanged quality/reference checks. Never claim
benchmark improvement from changed timing definitions or early EOS.

Existing reproducible benchmark, only when both owned workers are idle:

```powershell
python C:\Users\wirec\Documents\Codex\2026-11-16\re\outputs\inference_comparison_2026-11-17\compare_baseline.py
```

**That script writes the existing comparison directory**; copy/edit it to a new
receipt directory before rerunning. Do not overwrite the frozen baseline.
Controller tests accept FAIE_CONTROL_TEST_MODULE and memory tests accept
FAIE_STUDIO_MEMORY_MODULE; set these to the installed owning sources when rerunning.
Hardware gate requires explicit `--execute-owner-authorized-gpu-gate`, free8331/2,
new output path; it owns/cleans its own children, so don't run against occupied
production worker ports. User authorization permits necessary GPU downtime, but
state what is being changed and preserve rollback.

Read prior `BATON_2026-11-17_HANDOFF_SEMANTIC.md` and GPU_CONTROL_REPORT.md for exact
memory scope and operational rollback. Old primary restoration requires stopping
Studio workers first; don't blindly restore the expect-up flag while VRAM is full.

## 8. Usage ledger and efficiency

Reliable assistant/swarm input/output tokens, total cost and exact total model
calls are unavailable. One QA agent later reported an account usage limit; root
completed remaining hardware/scripts. Do not infer cloud usage from the transcript.

The comparison receipt reliably records64 measured local generation requests,
32768 outputtokens, plus32 warmup requests; this is **not** a session-wide ledger.
Evidence-backed sinks: broad name disambiguation, repeated frontend packaging and
port conflict/Windows endpoint-check corrections, plus final repeat hardware gates.

Reduce repeat work: use frozen source hashes and final gates3/4; separate published
claims from measured baselines; batch focused source reads; keep candidate builds
and receipts separate; check ports by bind/ownership before launch, and keep tokens
and prompts out of health/ownership logs. Do not update generated memory files.
