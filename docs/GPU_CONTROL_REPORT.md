# FAIE Studio: independent GPU control — 2026-11-17

The local control milestone is built and running. The broader independent engine,
general Arabic semantic learning, multimodal production and public desktop release
remain unfinished.

## Open it

- App: `FAIE-Studio/FAIE Studio.exe` beside this report.
- Local interface: http://127.0.0.1:8340/#gpu-control
- GPUs controls each owned worker; Toolbox selects its inference worker; Memory
  queries the packaged learned demonstration.
- The unsigned portable launcher needs the installed Python 3.11 and Edge/Chrome.
  It is not a self-contained, signed installer or an automatic-update release.

## Verified behavior

| Gate | Evidence |
| --- | --- |
| Final controller, HTTP and memory suites | 20 + 18 + 5 =43 checks, passed twice against installed source |
| Final real two-GPU gates |13 checks passed twice, runs3/4, same final controller hash |
| Placement | Each native FAIE27B worker added27,327MiB on its selected RTX5090; first-card loads added0MiB to the other card |
| Concurrent generation | Short42/seven canaries correct; concurrent output token IDs matched sequential references |
| Independent stop/reload | GPU0 stopped/reloaded with new PID; GPU1 retained its PID and reference outputs |
| Packaged UI | Both workers started via actual buttons; explicit GPU0/GPU1 chat answered42/seven; GPU1 answered42 while GPU0 was stopped; GPU0 reloaded and both returned ready |
| Learned recall UI | `source of water` returned `spring`; ambiguous `عين` abstained with `ambiguous_root` |
| Production frontend | Strict TypeScript and Vite build passed; final served asset index-C7dGbSAq.js |
| Native launcher | Compiled Windows GUI executable; own service health verified; Edge app window FAIE2 observed |

These are functional/isolation checks, not a throughput benchmark, long-running
stability result, general language-quality score or superiority claim.

The tested configuration is the existing original FAIE27B runtime, Q6 target,
Q8 drafter, eight text-serving lanes and2,048-token context per lane. Both cards
currently run the same model independently; different models can be owner-profiled
but require their own compatibility and resource gates. The30,000MiB per-card
reservation is admission headroom, not an enforced quota or a universal peak bound.

## Product changes

New original standard-library control and HTTP sidecar code provides serialized
VRAM admission, UUID affinity, fixed owner profiles, owned-process lifecycle,
Windows Job containment, bounded worker logs, same-origin request tokens and
immutable worker-to-port chat routing. Missing/stopped model routes fail without
silent fallback. GPU and Memory screens extend the existing React Studio.
All platform and UI dependencies remain declared;165 dependency notice files were
collected in the package's THIRD_PARTY_NOTICES.txt.

State/logs live in `%LOCALAPPDATA%/FAIE/GPUControl`. The controller and workers
continue running when the app window closes. Reopen the launcher to reconnect.
Only its owned workers are stopped by its buttons. Other GPU allocations remain
visible in total capacity but are not adopted. Models must cooperate with device
masking; this is not hostile-code isolation or two separate operating systems.

## Operational change authorized by the owner

After the owner explicitly allowed closing current GPU work, the prior DeepSeek
primary wrapper/native process and running FAIE watchdog were stopped. The
DeepSeek expect-up flag was backed up and removed. Windows refused scheduled-task
disable operations; task enabled settings were not changed. Reboot/logon behavior
has not been tested. The old front door and evolution service remain separate,
and CLM/Kinect were left running because enough capacity was available.

Existing Hermes/OpenClaw defaults were not silently redirected from DeepSeek to
different model weights. Those DeepSeek-dependent routes are paused. Do not start
the old two-card primary while these workers hold VRAM; first stop Studio workers.
Original task/flag/process snapshots and source backups are in the build workspace
under `work/gpu-control/takeover` and `work/gpu-control/backup`.

## Failures preserved and corrected

- Port8320 was already used by the existing evolution service. Studio moved to
  bind-verified free port8340; the other service was preserved.
- Hardware run1 passed before final endpoint hardening. Run2 then failed safely
  before starting a worker because Windows timed out connecting to an unused port.
  An exclusive-bind availability check replaced that probe. Runs3/4 passed on the
  corrected final source. Earlier receipts are historical, not final gates.
- An initial native-window inspection approval timed out. Actual UI checks used
  the built application through its local browser interface; the native Edge
  window's existence was independently observed. No approval rejection was bypassed.

## Remaining work

Direct peer reads/writes are reported unsupported by the current driver topology
check; actual CUDA transfer bandwidth and host-staged cooperation are unmeasured.
Automatic model placement, migration, per-agent scheduling, hard resource
partitions and cross-card model splitting are not implemented here.

The semantic screen is read-only and uses twelve self-authored concepts. Encoder
training remains available through the existing explicit owner CLI, with roots
and relations supplied as annotations. Automatic morphology, broad unseen-concept
generalization, owner-reviewed learning UI and multimodal integration remain next
work. The experimental independent DeepSeek path still ends at layer0; the working
27B path does not complete that separate model implementation.

No existing native DLL, model weights, primary model configuration or prior agent
source was changed. No model download, spending, commit, push or publication was
performed. No reliable total swarm-token/cost ledger is available.

Evidence: gpu-control/gates.json, gpu-control/FINAL_VERIFICATION.json and
gpu_hardware_gate_{3,4}/result.json. Packaged hashes: FAIE-Studio/MANIFEST.sha256.json.
