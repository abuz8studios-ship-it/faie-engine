# 7. APPLIANCE — FAIE2-FN as a one-click Windows appliance (2026-10-30)

**Private. Not for GitHub or any public host.** Shell/installer code ships MIT
only in the public release kit (section 7); the engine stays private until
Ahmad says otherwise.

## 0. Goal and exit test

One installer. The user double-clicks, answers the model wizard, and gets a
live local brain: OpenAI endpoint + console + Studio, no terminal, no CUDA
toolkit, no Python install, no conda.

**Exit test (must pass before any release tag):** fresh folder on a machine
with no Python/CUDA/conda on PATH, stripped PATH, double-click install,
double-click start → `/health` ok and one chat completion answers within
120 s of start on 2x RTX 5090 hardware (one-card mode allowed with longer
load budget). Proven by script, not by hand: `appliance/exit_test.ps1`.

## 1. Lessons baked in (non-negotiable)

1. **conda-DLL lesson (2026-09-30, Qadir appliance):** a shipped appliance
   depended on `C:\Miniconda3`, which no longer existed → dead on arrival.
   Rule: the appliance is **hermetic**. Embedded python.org build only
   (currently 3.11.x to match the gated server), every DLL beside the
   binaries that load it, **no conda, no activation, no absolute external
   paths, no PATH dependence**. The launcher sets PATH itself (install
   dirs first, system dirs only) and the server asserts at boot that
   `cudart`/`faie2fn` resolved from inside the install dir
   (`fn_gpucheck.py --strict-dlls`), refusing to serve on violation.
2. **Bundled-paths lesson (same incident):** allowed roots collapsed into
   the bundle so the app could not touch user files. Rule: install dir is
   read-mostly; user data (models, logs, snapshots, config) lives under
   `%LOCALAPPDATA%\FAIE2` or a wizard-chosen data dir, never inside the
   install folder. The installer never writes models into Program Files.
3. **E: archive-bit lesson:** `os.replace`/`os.rename` on E: can throw
   WinError 5 → installer/updater writes temp + direct-write fallback,
   verifies bytes, then swaps. Every file move in install/update is
   copy-verify-delete, never blind rename.
4. **Server-console lesson (2026-10-28):** closing the server console kills
   the engine with no traceback; editing the launcher cmd mid-run can
   double-start. Rule: lifecycle owns consoles (hidden by default, `-Visible`
   only for debug); start is singleton-guarded by pidfile + port probe.

## 2. Layout (installed)

```
FAIE2\
  FAIE2.exe            launcher (start/stop/restart/console/tray)
  python\              embedded Python 3.11 + pip-installed wheels (vendored)
  engine\faie2fn.dll   prebuilt, gated, version-stamped (no nvcc needed)
  engine\cudart64_13.dll ...   exact CUDA 13.1 runtime DLLs, beside the engine
  serve\               fn_server.py, backends, Studio, tools (as today)
  bin\watchdog.exe     supervisor (section 4)
  models.json          model registry (section 5; weights NOT shipped)
  VERSION, LICENSE, checksums.sha256
%LOCALAPPDATA%\FAIE2\
  models\              wizard-managed weights (inventoried, never re-fetched)
  logs\, snapshots\, config.json
```

## 3. Packaging

- Built by ONE script: `appliance/build_installer.ps1` (version-stamp →
  collect → checksum → zip + Inno Setup exe). No hand assembly, ever.
- Embedded Python: python.org `python-3.11.x-embed-amd64.zip` + `get-pip`
  once at build time; wheels vendored (`numpy`, `tokenizers`, `jinja2`,
  `gguf`, stdlib http only — no new network deps in the server path).
- CUDA: ship the exact `cudart64_13.dll` (+ any sibling the gated DLL
  imports — enumerated with `dumpbin /dependents` at build time and
  asserted in the exit test). Driver still comes from NVIDIA; the
  installer checks `nvidia-smi` ≥ minimum and refuses with a clear
  message otherwise.
- Inno Setup exe for install UX; portable zip published alongside.
  Signed in v1.1 (Azure Trusted Signing, identity verified); v1.0 ships
  unsigned with "More info → Run anyway" instructions.

## 4. Lifecycle (on the existing serve machinery)

- `FAIE2 start|stop|restart|status` wraps `serve_fn.ps1` semantics (same
  ports, same pidfile `serve\logs\fn_server.pid`, same health gate).
  Start waits for `/health` ok (load budget 120 s two-card); stop is
  graceful (SIG → drain → kill after 15 s); restart = stop + start.
- **Watchdog:** `appliance\watchdog.ps1` (scheduled task at boot; user
  loop until the task is registered elevated) probes `/health` every
  10 s. Measured 2026-10-30, three kill proofs: DOWN detected in 12/1/12 s
  (target: ≤15 s), serving again in 42/32/36 s — the ~24-30 s after
  detection is weight loading, so the serving target is **≤90 s**,
  detection **≤15 s**. Restart logged + console banner. No silent deaths.
- Boot-to-appliance: scheduled-task autostart (delayed, after driver),
  boot self-test posts PASS/FAIL to the console log.

## 5. Model manager (first-run wizard; the LM Studio move)

- **Inventory first:** on first run the wizard scans all fixed disks for
  known GGUFs (by filename + size + sha256-of-head) before any network.
  Anything already on disk is registered, never re-downloaded.
- **Fetch only what's missing:** `hf download` with resume + full sha256
  verify against `models.json` pins. Progress + cancel + retry in the
  console. Default set: IQ3_XXS shards (47.3 + 28.8 GB) + MTP Q8_0
  (3.85 GiB); one-card note shown when VRAM < 51.9 GB free.
- **Why no weights in the release:** Qwen's weights are Qwen's license
  (Apache-2.0, theirs). Users fetch on first run, exactly like LM Studio.
  The installer ships zero model bytes.

## 6. Console (live appliance surface)

Single window (Studio-rooted web UI served by the engine server):

- GPUs: name, driver, VRAM used/free per card, temp, power, clocks.
- Engine: loaded model, decode mode (spec/plain/host), measured tok/s
  (last + session median), context use, queue depth.
- Controls: Load / Unload, Start / Stop / Restart, test chat box,
  model-manager button, log tail, update button.
- Numbers shown are measured on this box (same counters as `4_SPEC.md`);
  no marketing figures anywhere in the UI.

## 7. Public release kit (v1.0)

- GitHub Release on a NEW public repo (engine excluded): installer exe +
  portable zip + `checksums.sha256` + README ("More info → Run anyway").
- Shell code (launcher, wizard, console glue, installer scripts) MIT, per
  the transparency policy. Engine DLL + serve internals stay private.
- Follow-ups (do not block v1.0): Azure Trusted Signing; auto-updater
  (v1.0 updates by re-running the installer, config/models preserved).

## 8. Explicitly v1.1 (does not block v1.0)

Continuous batching (the honest vLLM/SGLang multi-user gap), MTP-drafter
speculative path in the engine (weights land first, section 9), LAN +
auth, signed builds, auto-updater.

## 9. MTP head record (2026-10-30)

Inventory: no Flash-Next MTP anywhere on disk (27B/nemotron/ornith MTPs
are other models). Base ISTA repo has no MTP files. Best available:
`mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (SC117, Q8_0 — highest precision
published), 4,137,429,312 bytes, LFS oid `713b16d7…`, into
`E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated\MTP\`, sha-verified by
`hf download`. Engine integration (MTP-drafter speculation) is v1.1 work.

## 10. Build order (this file is the contract)

1. Lifecycle scripts on `serve_fn.ps1` + watchdog (30 s proof).
2. Model-manager inventory + fetch (this box is the test: everything
   found, nothing re-fetched except MTP).
3. `build_installer.ps1` + `exit_test.ps1` (fresh folder, stripped PATH).
4. Console surface on the server root.
5. Release kit + SHIPLOG. Then v1.1 batching design.
