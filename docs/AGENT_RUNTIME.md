# FAIE task execution — 2026-11-16

This continuation adds an opt-in local agent loop to FAIE. It uses the existing
OpenAI-compatible front door and leaves native kernels, weights, launchers and
running services unchanged. It is an execution foundation, not an Opus-parity
claim or a model-weight upgrade.

Rollback is simply to stop invoking these optional tools. No server launch
defaults or native binaries were changed, so no service rollback is required.

## Run a task

From `E:\ABU\FAIE2`, with a backend already loaded:

```powershell
python .\tools\faie_agent.py --model glm-5.3-flash `
  --workspace C:\path\to\task --task "Inspect the files and complete the task" `
  --receipts C:\path\outside-task\new-run
```

Reads are enabled by default. Add `--allow-write` for edits. Edits require the
current SHA256 or an empty hash for a new file; parents must already exist. Tools
provide directory listing, UTF-8 line slices, file writes, and fixed checks. No
model-selected shell command or model-selected process argument is exposed.

Checks are a trusted JSON object mapping names to fixed argument arrays. Example:

```json
{"correctness": ["C:\\Program Files\\Python311\\python.exe", "-I", "C:\\trusted\\verify.py"]}
```

Pass `--checks C:\trusted\checks.json --require-check correctness`. Keep the
configuration and verifier outside the model's workspace. The model may run a
check during its work; the runtime runs every required check again after its
final answer. Failure feeds back into the loop until budgets expire. A passing
status means these configured checks passed, not that every possible behavior
is correct. A task without required checks ends `completed_unverified`.

Reasoning is requested by default through FAIE's `enable_thinking` extension.
`--no-thinking` disables it. Responses retain the backend's reasoning fields in
private receipts, without treating them as a quality score. Model selection is
explicit; a mismatched response model is rejected. Models must already be
loaded and support structured function calls. Offline models are not loaded by
this runtime, and untested architectures are not certified compatible.

## Parallel independent jobs

```powershell
python .\tools\faie_swarm.py --manifest C:\trusted\jobs.json `
  --receipts C:\receipts\new-swarm --workers 2
```

The owner-authored manifest contains `jobs`, each with `model`, `workspace`,
`task`, optional `allow_write`, `checks`, `required_checks`, and `base_url`.
Top-level options include `max_steps`, `max_tokens`, `timeout`, `thinking` and
`max_request_bytes`. Up to eight independent jobs and eight worker threads are
accepted. All job workspaces and the receipt directory must be disjoint.
Results retain manifest order. Failed jobs cannot make the overall result
verified. There is no automatic merge, model-authored delegation tree, task
dependency graph, shared writable memory or automatic model switching.
Concurrency in the client does not make a serial inference backend parallel.

## Reproduce the sample gates

```powershell
python -m unittest discover -s tests -p test_agent_runtime.py -q
python .\bench\live_agent_gate.py --root C:\receipts\new-mixed-run --workers 2 --thinking --mixed
python .\bench\long_agent_gate.py --root C:\receipts\new-long-run --seed 16262
```

The mixed sample repairs a small Python function and creates an exact CSV report
in different workspaces. The long sample uses GLM's tokenizer on :8312 to build
exactly 128,000 rendered input tokens, then asks the agent to write three archive
facts, including a later update, and runs an external verifier. Both live probes
currently select `glm-5.3-flash`. They do not certify other models, extended coding
quality, or 128K generated output. New run directories are required each time.

## Bounds and recovery

- Defaults: 12 model turns, 2048 output tokens per turn, 300 seconds per task,
  100,000 serialized request bytes. Request bytes are **not token capacity**.
  Native context admission remains authoritative. No history is silently dropped.
- Tool argument types, required fields, extra keys and configured enum values
  are validated. Unknown tools return errors to the model. Duplicate call IDs,
  malformed call envelopes, inconsistent finish reasons and incomplete output
  terminate without executing the affected turn's tool calls.
- Files are capped at 1 MB. Read slices and subprocess output are capped at
  12,000 characters/bytes respectively. Checks run for at most 30 seconds or
  the remaining task budget; noisy checks are terminated and fail.
- Each run creates a new directory with `events.jsonl`, `checkpoint.json` and
  `result.json`. Request hashes, raw model responses, tool calls/results,
  server-reported token usage, verifier results and wall time are retained.
  Fixed check arguments and hashes of small absolute file arguments are recorded;
  changes to those files after run start reject the check. This does not hash
  every imported dependency or constitute full environment reproducibility.
  Receipts can contain private workspace data; do not publish them.
- Checkpoints are audit records. Automatic resume/replay after a crash is not
  implemented: an in-flight operation may already have executed.
- Path resolution rejects escapes, NTFS stream syntax and runtime/VCS metadata.
  This is **not an operating-system sandbox**. Trusted checks execute with the
  current user's permissions and may import model-edited code. Use an isolated
  OS/container for untrusted coding tasks. Checks must not launch descendants;
  direct-child timeout is not process-tree containment. Concurrent external file
  edits are not transactionally locked; use exclusive task workspaces.

## What remains toward the requested capability

The 128K-output goal and 128K input quality need separate sustained gates. The
current eight-lane native context limit remains 4096; its validated GPU setting
is 2048. The previous bounded-memory DLL remains unpromoted and unvalidated on
GPU. None of these runtime byte or step budgets changes model context capacity.

Next useful gates are multi-file coding/debugging tasks, verifier failure and
repair on live models, tool dependency tasks, long-session fact retention,
crash recovery, and the same held-out suite on each loaded backend. Opus parity
requires a matched reference evaluation. No such comparison was run here.
Swarm orchestration is not GRPO, weight learning, or evidence that a model became
smarter. The earlier GRPO environment and native ring-buffer experiments remain
separate unfinished work.

Design sources: [Anthropic's composable agent patterns](https://www.anthropic.com/research/building-effective-agents)
and [context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents).
The implementation is local FAIE code; those sources do not establish local
model equivalence to Claude.
