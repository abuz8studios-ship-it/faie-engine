# FAIE2 appliance kit (private; shell ships MIT only in the public release)

Contract: `product/7_APPLIANCE.md`. Every script here is proven, not described.

| File | What | Proven |
|---|---|---|
| `FAIE2.cmd` | `start/stop/restart/status` on `serve_fn.ps1` + expect_up flag + bundled-python detection with `PYTHONNOUSERSITE` isolation | status live 2026-10-30 (health ok, pid shown) |
| `watchdog.ps1` | /health every 10 s; revives dead engine, banner + log; `-Once` for tests | probe-vs-live 2026-10-30 (healthy → no action) |
| `register_watchdog.ps1` | user-logon scheduled task, no admin | — (install after unelevated restart) |
| `model_inventory.py` | all-fixed-disks GGUF inventory, name+size (+`--verify` sha256, `--root` subtree) | full C/D/E/F/G scan 2026-10-30: 3/3 found, complete |
| `models.json` | registry: IQ3_XXS shards + MTP Q8_0, sizes + sha256 pins, Apache-2.0 note | pins from HF .metadata + LFS oid cross-check |
| `build_installer.ps1` | ONE-script package: dumpbin dep-gate → embedded python → pinned wheels → copy-verify collect → checksums + manifest + zip | — (running) |
| `exit_test.ps1` | fresh dir + stripped PATH + checksum verify + preflight + boot + 1 completion | — (needs GPU slot: after fn_stop.cmd) |

Kill-proof (30 s revive) + exit test both queue behind ONE Ahmad action:
run `C:\Users\wirec\unlock_20261029\engines\fn_stop.cmd`, then the engine
restarts UNELEVATED and both proofs run without touching the live server.
