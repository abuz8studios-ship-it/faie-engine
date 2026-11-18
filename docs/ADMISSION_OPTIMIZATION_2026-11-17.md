# FAIE admission optimization — 2026-11-17

Implemented and activated Studio socket backlog 128 (previously Python default 5). A subsequent live check required raising the two owner profiles' batch collection window from 20 to 50 ms. Native queue capacity, kernels, weights, context and eight-lane capacity are unchanged.

## Matched experiment

Temporary sidecars used the installed HTTP handler with lifecycle disabled and fixed worker routes. Only listen backlog changed. Order: 5/128 then 128/5; 16 concurrent requests, eight per GPU; exact frozen 335-token prompt, 512 output tokens per request, 48-token warmups. Timing definitions and parser were reused from the frozen benchmark.

| Backlog | Run 1 aggregate output tok/s | Run 2 aggregate output tok/s |
|---|---:|---:|
| 5 | 616.90 | 610.81 |
| 128 | 782.49 | 781.32 |

Mean gain: 27.38%. Handler arrival spread shrank from approximately 510 ms to under 7 ms. All 64 measured outputs were 512 tokens and matched the frozen output SHA256. This supports delayed socket admission as a throughput constraint on this burst workload. It does not prove every split batch has that cause. Median TTFT varied across control repeats; no uniform TTFT improvement is claimed.

## Activated result

Backlog-only live validation after worker reload produced 576.87 / 575.45 tok/s: GPU1 repeatedly split into seven requests plus one waiting request. This regression is preserved in `backlog_only_live_verification.json`. The second candidate changes only the two owner profiles to a 50 ms collection window, allowing up to 30 ms extra collection latency when a batch is not full. This is a second tuning factor; its final throughput must not be attributed to backlog alone.

Actual Studio :8340 dual-card output throughput: 767.21 / 761.14 tok/s. GPU0 single request: 106.03 / 105.67 tok/s. All 34 final measured outputs matched the same reference, prompt count and output length. Both workers and Studio returned healthy after verification. HTTP boundary suite: 18/18 passed twice on the updated source. Portable manifest: all 23 file hashes verified. Updated ZIP is a local unsigned preview with existing prerequisites.

## Changes and rollback

Owning source: `E:\ABU\FAIE2\serve\faie_control_server.py`; running package: `C:\Users\wirec\Documents\Codex\2026-11-16\re\outputs\FAIE-Studio\serve\faie_control_server.py`. Both copies of `registry/gpu_profiles.json` now specify `--batch-wait-ms 50`. Package manifest updated; previous comparison, original ZIP and unrelated dirty changes preserved. Controller and owned workers were restarted using controller lifecycle and the exact prior controller command. See `activation.json` for initial old/new PIDs and `window_activation.json` for the subsequent profile reload. Exact original source, package source, manifest and LOG are preserved in this chat's `work/backlog_backup`; exact 20 ms profile copies are in `work/window20_backup`. Full rollback requires stopping owned workers through Studio, restoring the two server copies, original profile copies and original manifest, then restarting controller and the same two profiles. Do not restore the entire old LOG over later work.

No commit, push, downloads, weight training or external publication. This is a serving/admission improvement, not a model intelligence gain, full original-engine completion or broad quality benchmark. The existing native queue limits still govern admitted work; backlog 128 is not a hardware reservation or active-thread limit.

Next bounded work: profile prefill and native batch formation on additional workloads; keep the original oversized-MoE path and semantic-learning validation as separate unfinished objectives. No user action required for this completed admission change.

## Closeout validation

Mixed English, Arabic, structured-output and code prompts passed isolated-reference equivalence on both GPUs, twice. Rendered prompt lengths were 296, 364, 490, 681, 939, 1259, 1603, 1848 tokens; each reserved the full 128-token output cap plus eight-token native safety margin inside the configured 2,048 context. All 32 concurrent responses matched their per-GPU isolated reference's output SHA256, token count, prompt count and finish reason. This is 64 measured generations total: 32 isolated references and 32 concurrent responses. Throughput was 44.80/44.11 tok/s on this mostly short-output, longer-prefill workload; it is not comparable to the original 512-output throughput prompt. No task-quality score is claimed. The first attempt safely rejected a 2,107-token prompt; that failure receipt is retained, and final preflight checks run before inference.

The initial ZIP included three unmanifested Python cache files. The final `FAIE-Studio-0.1.0-verified-Windows.zip` is built only from the explicit manifest list plus the manifest itself, excluding cache files. Every archive entry and digest is checked; there are no undeclared files. Prior ZIPs remain historical artifacts. The package README, continuation list and release notes now describe the activated 128-backlog/50ms settings and the underfilled-batch latency tradeoff.

The local admission milestone is complete. The main project's original native generation, Arabic-first training, general semantic learning, new modalities and signed clean-machine distribution remain unfinished; its original FINISH.md is preserved. No commit, push or external publication is authorized by this closeout.
