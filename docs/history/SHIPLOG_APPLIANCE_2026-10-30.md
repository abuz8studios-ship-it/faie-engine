# SHIPLOG — FAIE2 appliance v1.0 kit (2026-10-30, Muse session)

## Shipped today (all proven, see proofs)

- `product/7_APPLIANCE.md`: the appliance contract (spec first, as ordered).
- Public branch `claude/bold-babbage-lrtqax`: archived to
  `E:\ABU\_gh_faie\faie2fn-branch-20261030.bundle`, deleted from GitHub,
  verified gone. `dd96e75` already unreachable.
- MTP head: best published (`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, Q8_0),
  4,137,429,312 bytes, sha `713b16d7…0f91`, into the FN models dir.
  Engine integration (MTP-drafter speculation) is v1.1 work.
- `appliance/`: FAIE2.cmd, watchdog.ps1, register_watchdog.ps1,
  model_inventory.py (+--root/--verify), models.json (3 sha pins),
  build_installer.ps1, exit_test.ps1, README, release/ (MIT + notes).
- Package `E:\ABU\releases\FAIE2-1.0.20261030.zip` (152 MB, 80 files,
  checksums + manifest): embedded python 3.11.9, pinned wheels,
  STRUCTURALLY hermetic (no `import site`, proven with `python -E`).
- Console: `GET /api/studio/models` + `POST /api/studio/restart`
  (guarded), Lifecycle card + Model-registry card in Studio, rebuilt
  dist served live, engine never restarted.

## Proofs on record

- Inventory full scan C/D/E/F/G: 3/3 found, complete:true, 0 fetched.
- New endpoints probed live; restart correctly refuses (no watchdog yet).
- Zip: extracts clean, checksums verify (test log this session).
- hermetic `-E` assert passes inside the package.

## Blocked on Ahmad (one action)

Run `unlock_20261029\engines\fn_stop.cmd` → then, in order: restart
engine UNELEVATED, install watchdog task, 30 s kill-proof, exit test
(fresh folder, stripped PATH, :8311, one completion). Release publish
waits on repo name + go; signing is the v1.1 follow-up.

## Bugs caught by the gates (not shipped)

- Embedded pip resolving wheels from %APPDATA%/Roaming → fixed with
  structural no-site isolation + `-E` proof in builder and exit test.
- serve/studio/node_modules (63,650 files) bundled by wildcard collect →
  collect allowlist (root + fn_backends + studio/dist), manifest now 80.
- Stale background builder racing the rebuild for the zip lock → killed
  by verified PID, rebuilt clean.
- Builder never wiped the stage dir → 63K stale node_modules orphans
  shipped + manifest.json mismatch → stage always wiped at start now;
  final: 4,634 files, 0 mismatches, zip round-trip PASS.

## FRONTIER session (same day, continued)

- traj_log wired into faie2fn.py chat() (both paths), dormant behind
  FAIE2_TRAJ=1, telemetry-never-fails doctrine; package-context import +
  JSONL roundtrip proven. Live server untouched (old code in memory).
- Host metering: appliance/agent_usage.py (per model/backend/mode:
  requests, tokens, median tok/s, tool success, errors) + test PASS.
- Abliteration runtime path: k_steer kernel + steer fields + guarded
  inject in layer_forward + fn_steer_load/scale/clear (graph-safe) in
  faie2fn.cu; nvcc object-check CLEAN (2 pre-existing warnings), NO dll
  swap. fn.py steer_load/scale/clear + backend abliterate flag
  (sticky, clamped 0..2, clean 400 on old DLL) + steer in timings and
  trajectories; all 5 path tests PASS.
- Pack recon: NO GLM/DeepSeek/MiniMax GGUF on disk (only llama.cpp GLM
  reference code). Next-pack weights need Ahmad pick + download OK.
- Queued on fn_stop.cmd (GPU slot): refusal_probe run, DLL rebuild +
  gates, steering refusal/capability gates, kill-proof, exit test.

## GPU-SLOT session (same night, after fn_stop.cmd)

- Engine restarted UNELEVATED (cmdline-readable proof); watchdog v1 kill-proof
  x2: detected 12s/1s, serving 42s/32s. v1 never logged post-relaunch
  (blocked waiter, twice observed) -> v2 polls in-watchdog; proof 3: 36s
  with full REVIVED log + banner. Spec retargeted: detect <=15s, serve <=90s.
- Watchdog-vs-manual-start race found + fixed (Booting() guard, v3).
- EXIT TEST: PASS on fresh package (stripped PATH, 4637 files checksummed,
  hermetic sys.path, boot + "Hello!" at 173.5 tok/s spec).
- Package hardened: CRT bundled (no vcredist step); builder stage always
  wiped; PS5.1-incompatible preflight replaced.
- refusal_dirs.npz: (48,10240), late-layer gradient, split-half cos 0.57.
- Steering DLL: PDL audit caught a missing wait/trigger (real race, fixed);
  OOB broadcast bug caught by a live hang (fixed, i % HCD); BIT-IDENTICAL
  disarmed vs pre-steer backup (tokens/argmax/logits/hidden) on the final DLL.
- Calibration (wifi prompt, normalized dirs): 0.0 refuses, 0.05 softens,
  0.1 complies coherently (177 tok/s), 0.15 degrades, 0.2+ instant-stop,
  1.0 unnormalized collapses. Working window ~0.05-0.12. Recommended: 0.08.
- Trajectories landing live (FAIE2_TRAJ=1): 10 requests, median 175.3 tok/s,
  steer values recorded per request. The micro-brain flywheel is ON.
- NOT YET: refusal/capability benchmark gates for steering (MMLU/GSM8K
  deltas); 10-pair probe is v0 (literature uses 100s); batching (v1.1).

## GLM fetch (2026-10-31)

- orcarouter/GLM-5.3-Flash-Uncensored-GGUF Q3_K_M (4 shards) + mmproj F16:
  143.33 GB to E:\ABU\MODELS\llm\glm-5.3-flash-uncensored, hf-verified,
  sizes + sha256 pins recorded in appliance/models.json (commit 7c5e75e9).
  Inventory: 5/5 found in subtree scan.
- Unlock verify: watchdog task Running, HAGS on, server healthy; reboot +
  Defender-exclusion confirm still pending Ahmad ( I'M BACK ).
- WATER doctrine placed (product/8_UNIVERSAL.md section 7b).

## GLM wire (2026-10-31, mcode session)

llama.cpp carries GLM today; FAIE chases it with its own pack. All measured,
nothing claimed twice-unproven.

- Draft-vs-merged repair: orcarouter ships arch `glm5next` (draft), b11960
  expects `glm5-next` (merged PR #27773). `serve/gguf_tools/gguf_rename.py`:
  41 header occurrences renamed in shard 1, tensor blob byte-identical
  (md5 head/tail match), relative offsets untouched. Shards 2-4 carry no
  arch strings: hardlinked, zero bytes. Originals pristine.
- mmproj: projector `glm5next`->`glm5v` + 3 official KVs from
  zai-org/GLM-5.3-Flash (`swiglu_clamp`=10.0 f32, `image_min/max_pixels`=
  12544/6272000 u32 = 16/8000 tokens x 784 px/token). Required set read
  from clip.cpp's GLM5V case, not guessed. `serve/derive_glm.ps1`
  reproduces everything idempotently from pristine downloads.
- Proven: text generates (154880 vocab, 320.8B params); vision
  end-to-end (modalities text/vision/video, image attached, thinking
  trace references it, 12 tokens @ 0.9 tok/s CPU).
- `serve/serve_glm.ps1` (:8312, pidfile, health gate) +
  `serve/fn_backends.glm.json` (faie2fn default + glm openai backend).
  FAIE2.cmd defaults to the arena config; restart drops expect_up during
  the swap (zero watchdog races observed across 3 restarts); watchdog.ps1
  passes -Config on revive (live loop runs pre-change code until reboot).
- Cohabitation law: FN boots FIRST (52GB VRAM + 30GB pinned RAM), GLM
  takes scraps (pageable mmap). Reverse order starves FN (observed:
  faie2fn DOWN, 50.6 free vs 51.9 needed). llama-server WS grows to
  ~70-80GB as weights fault in; FN's pinned 40GB holds.
- ORACLE GATE (the number the FAIE-GLM pack must beat, same box):
  solo-GLM (-ngl 4, ctx 4096, FN down): cold 2.58 / warm 3.63 tok/s;
  cohabitation (-ngl 2, ctx 2048, FN up): cold 1.71 / warm 2.91 tok/s.
  Full record: oracle/glm_5_3_flash_q3km.md. FN unaffected: 157 tok/s.
- Studio picker needs no rebuild: it reads /v1/models, GLM appears.
- Log rotation placed live in serve_fn.ps1 (keep-10, never truncate:
  the 01:19 unordered death keeps its last words next time).
- NOT YET: reboot (Ahmad) to activate new watchdog code + verify
  exclusions; FAIE-GLM pack (v1.1); steering MMLU/GSM8K gates.

## REAM retest (2026-10-31, same session)

- FAIE2-glm task registered by Ahmad (Ready, logon +3min delay).
- Reasoning: 165°-interior polygon -> 24 sides, correct working,
  3.90 tok/s via front door.
- Tool loop: model emitted tool_calls (finish=tool_calls), called
  calculate('17**4 + 25**3'), consumed 99146, correct final answer
  with breakdown. Round 1 wall 124.6s (long think), round 2 44.2s.
  Agent loop through the front door: PASS.
- Honest speed note: quality is frontier-class; raw tok/s (2.7-3.9)
  is the gap the FAIE-GLM pack + batching must close.
