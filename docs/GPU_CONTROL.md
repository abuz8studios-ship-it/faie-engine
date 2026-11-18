# FAIE GPU control backend 0.1

This independently authored Python standard-library sidecar serves the existing
Studio build and forwards permitted inference requests to the existing loopback
front door. It never replaces, restarts, adopts or stops an existing GPU process.

## Run

```
python faie_control_server.py --port 8340 --dist <Studio-dist> --registry gpu_profiles.json
```

Default upstream is http://127.0.0.1:8310. Optional --upstream accepts a fixed HTTP
loopback origin only. Default state/log location is %LOCALAPPDATA%/FAIE/GPUControl;
--data-dir supplies an explicit alternative. To expose the separately installed
read-only semantic component, pass --memory-cli <faie_memory.py> and
--memory-checkpoint <checkpoint-directory> together.

GET /health returns service faie-gpu-control and version 0.1.0. GET
/api/studio/gpu-control returns current telemetry, public profile descriptions,
owned-worker history, limitations and csrf_token. Every POST requires
Content-Type: application/json and X-FAIE-Control-Token from that GET. Tokens
change when this sidecar restarts. HTTP Host and browser Origin are validated.

POST /api/studio/gpu-control/start accepts only {"profile_id":"owner-profile"}.
POST /api/studio/gpu-control/stop accepts only {"worker_id":"returned-worker-id"}.
Extra fields, arbitrary commands, environments and PIDs are refused. Mutation
proxying is restricted to /v1/chat/completions, /v1/completions and /v1/embeddings.
Legacy global restart/cache-control routes are intentionally unavailable.

## Owner profile registry

The generic template is empty; registry/gpu_profiles.json now contains two enabled, independently commissioned original FAIE27B workers. See GPU_CONTROL_REPORT.md for the tested configuration and receipts. Shared project PowerShell launchers currently
modify global flags/PIDs and are not safe independent-worker profiles. A model
profile must be validated with its own endpoint, cache/state/log paths and fixed
direct executable arguments before enabling it. There is no inference preset
claim in this milestone.

Each profile has id, label, enabled, argv, cwd, gpu_uuids and reserve_mib. Optional
env is a string mapping; CUDA affinity and dangerous process-loader environment
overrides cannot be supplied there. Example specification:

```json
{
  "version": 1,
  "profiles": [{
    "id": "independent-model",
    "label": "Owner-validated independent model",
    "enabled": false,
    "disabled_reason": "Validate direct worker and independent endpoint first",
    "argv": ["E:/absolute/path/worker.exe", "--port", "8331"],
    "cwd": "E:/absolute/path",
    "gpu_uuids": ["GPU-REPLACE-WITH-OBSERVED-UUID"],
    "reserve_mib": 12000
  }]
}
```

Optional endpoint_port (1024..65535) and model_id must be supplied together to
expose an owned inference worker in Studio chat. Start refuses a preexisting
listener at that endpoint. GET /v1/models merges the current front-door list with
live owned worker route IDs faie:<profile_id>. It reports name, gpu_uuids and
readiness from a small /health probe; telemetry polling does not probe models.
Model-list probing has a four-second soft deadline, after which remaining
workers are marked unverified. Selecting an owned route sends text completions
only to its launch-time fixed loopback port and rewrites model to the launch-time
model_id. Missing/stopped owned routes fail explicitly with no upstream fallback.
For the existing original FAIE27B direct Python worker, explicitly pin FAIE2_DLL
to the stable original DLL and use separate ports, model aliases and journal
directories. Do not use the shared PowerShell launcher.

reserve_mib applies to EACH selected GPU. Admission counts live VRAM use plus
active owned reservations plus the new reservation plus 512 MiB headroom. This is
deliberately conservative: managed allocations may be counted both as live use
and as reservations. It is not a hardware memory quota, and unrelated workloads
can allocate after admission. UUID affinity is passed as CUDA_VISIBLE_DEVICES;
visible devices are renumbered locally from zero inside cooperating runtimes.
Affinity is not a hostile-code security boundary.

Workers use shell=False and fixed owner-registry argv. Shell executables and
batch launchers are rejected. On Windows a Job object owns the direct child and
descendants after assignment; because assignment follows Popen, this is trusted
worker lifecycle containment, not an adversarial process sandbox. Stop uses the
original process handle rather than reopening a possibly recycled PID. Children
from a previous controller instance are never adopted from diagnostic files.
Closing this controller stops only its own workers. "running" means the child
process is alive, not that model loading or an inference readiness gate passed.

Direct device transfer capability is reported from nvidia-smi; actual CUDA
bandwidth, split-model support and scheduler policies remain separate work.
Independent agents may share one model process; each agent does not require a
second copy of model weights. This backend does not claim automatic scheduling,
model migration, hard compute partitions, continual model learning or hardware
isolation equivalent to separate computers.

## Validation seams

GPUController(profiles_path, data_dir, telemetry=None, popen_factory=None) supports
deterministic injected telemetry and test processes. state/start/stop are guarded
by one reentrant lock so concurrent admission is serialized. All starts refresh
telemetry; UI polling caches telemetry for two seconds. The session history is
capped at 256 workers and the profile file at 256 KiB / 64 entries.
Each worker output log is capped at one MiB, retaining the latest segment. The
session history bound implies at most 256 such logs per controller session;
old session log files remain operator-owned and are not automatically deleted.

make_server(controller, host='127.0.0.1', port=8340, dist=None,
upstream='http://127.0.0.1:8310', memory=None) supports ephemeral-port protocol
tests. memory is the read-only adapter status()/query(payload), with ValueError
mapped to an HTTP 400 response. No memory write endpoint is exposed.
