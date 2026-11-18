# FAIE 27B concurrent serving

An opt-in scheduler now connects the existing eight-lane CUDA path to real HTTP serving. One worker owns native operations; each request has its own token queue. This improves serving throughput, not model weights or intelligence.

## Measured result

One RTX 5090 (GPU1), original Q6_K 27B and Q8 DFlash drafter, stable DLL, 2,048 context tokens per lane, eight distinct existing coding prompts, greedy decoding, 512 generated tokens per prompt, warmed process:

| Serving path | Generated tokens | Aggregate end-to-end output tok/s, twice | Aggregate decode tok/s, twice |
|---|---:|---:|---:|
| Eight sequential HTTP requests | 4,096 | 262.2 / 261.7 | Raw per-request timings retained |
| Eight concurrent HTTP requests, final backlog fix | 4,096 | 725.1 / 723.5 | 1,024.2 / 1,024.1 |
| Same final server via packaged launcher | 4,096 | 728.7 / 727.3 | 1,028.2 / 1,026.7 |

Both final bursts formed one batch. Every generated token ID matched its isolated single-stream reference. End-to-end throughput improved about **2.76×** on this workload. These are aggregate rates across eight responses, not one-response speed. No fastest-second rate was measured.

An earlier burst split into six and two requests and fell to 570.0 end-to-end tok/s. Increasing the HTTP listen backlog from five to 128 resolved that observed admission problem in the repeated final tests. Earlier receipts are retained. A post-gate snapshot reported 27,424 MiB on GPU1; this is not a sampled peak.

## Use

From `E:\ABU\FAIE2`:

```powershell
.\faie.ps1 run 27b -Lanes 8
```

The existing switch flow stops GLM, starts the 27B on GPU1 and Flash-Next on GPU0, selects the 27B at the front door and repoints agents. The high-level parameter wiring was parsed and inspected. Runtime gates passed for the 27B launcher, front door and profile restart without starting Flash-Next or repointing agents: both explicit and saved-profile launches exposed eight lanes and 2,048 context, and the front door returned 391 for 17×23.

For direct launch after releasing conflicting GPU holders:

```powershell
.\serve\serve_faie2.ps1 -Lanes 8 -Ctx 2048 -BatchWaitMs 20
```

The launcher refuses conflicting GPU owners. Lane choices: 1, 2, 4, 8. Lane mode defaults to 2,048 context tokens per lane; maximum accepted is 4,096, with the GPU gate performed at 2,048. Other hardware/model configurations need their own memory and output gates.

Successful launches save lane count, context and collection window in `serve/logs/faie2_profile.json`. A watchdog launch without explicit lane arguments reads that profile. Failed startup does not report READY or save new settings. Explicit `-Lanes 1` selects the original path. Restore the existing GLM layout with `.\faie.ps1 run glm`.

## Behavior and limits

- FIFO microbatches collect for up to 20 ms, with eight active requests and at most 64 waiting jobs. New arrivals wait for the next batch; this is not continuous batching.
- Overflow returns HTTP 503 before streaming or a structured SSE error after streaming begins. Expired jobs are rejected before native execution.
- Bounded token queues cancel slow consumers without blocking the worker. Lane sockets have a 30-second I/O timeout.
- EOS, stop strings, mixed limits and disconnects release/compact lanes. Invalid token IDs are rejected before admission.
- Lane mode is explicitly text-only and starts fresh, reporting zero prefix-cache reuse. The original single-stream image, snapshot and parked-session paths remain available.
- Health reports lane count and queue depth. Responses retain queue, prompt and decode timings plus batch provenance.

## Verification

Final token-identity and throughput gates passed twice. Mixed output limits/compaction, SSE versus nonstream text, stop strings, disconnect recovery, tool calls and invalid-token HTTP 400 checks passed twice. Eight installed CPU scheduler tests passed twice, including queue overflow, slow-consumer cancellation, expiration and native-error recovery. GLM restoration receipts retain config-hash checks.

Receipts: `http_reference.jsonl`, `http_backlog_lanes.jsonl`, `http_backlog_mixed.json`, plus the launcher/profile/front-door receipts. End-to-end image concurrency, longer realistic contexts, continuous batching, 12/16-lane promotion, broad quality evaluation and a demonstrated intelligence gain remain unfinished. The single-stream speed targets remain unmet.
