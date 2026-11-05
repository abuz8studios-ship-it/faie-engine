# FAIE pi ledger

Minimum single-request target: 50 tokens/second. Not achieved.

## Accepted iterations

None yet. A screening improvement is not an accepted iteration: complete correctness, startup, latency, throughput, and energy evidence is required, with >=3.14159% target gain and no regression beyond measured noise.

## 27B agent traffic (separate from the GLM/DeepSeek sheet above)

Accepted 2026-11-04: parked sessions, engine `faie2.dll` sha256 a9e11637928465a21ea4b0a29a4189e45c6d815e217dfe8bab4562d99eaf641f, server 8 slots, `--park-gb 12`. Bench `bench/agent_traffic_bench.py`, two runs each.

| Line | Before | After | Change |
|---|---|---|---|
| Agent switch, 19.5K prompt, prompt_ms | 12,992 / 13,043 / 13,073 / 13,127 | 402 / 184 / 385 / 138 | 32x to 95x faster |
| Agent switch, 9.7K prompt, prompt_ms | 5,933 / 5,970 / 5,980 / 6,014 | 121 / 121 / 121 / 68 | 49x to 88x faster |
| Repeat of a 60K prompt, prompt_ms | 66,275 (full re-read) | 373 | 178x faster |
| Decode tok/s at depth 0.9K/4.5K/16K/33K/60K | 320.0/310.1/290.9/250.3/189.6, 320.1/310.4/290.4/250.9/189.3 | 320.9/310.5/290.5/249.9/188.9, 319.1/309.1/288.9/249.5/188.4 | within 1%, no regression |
| Cold prefill, 16K prompt, prompt_ms | 10,639 / 10,693 | 10,604 | unchanged |
| Outputs vs before | | 12/12 identical | |
| Gate `tests/test_park.py` | | logits bit-identical on restore, grown and full restore; speculative tokens identical | PASS |
| Cost | | 1.8 s once, switching away from a new 60K session (4.3 GB copy); host RAM up to 12 GiB pinned | |

Category decode tok/s, two runs, `bench/category_speed.py`: code 322.6/323.1, English 144.3/143.9, structured 248.3/248.6, JSON 363.1/363.0.
Quality gate, held-out AIME 2026, same weights: 8192 tokens 14/30, 16384 tokens 18/30, 48000 tokens 24/30 (p = 0.016 for 16K to 48K).

Rollback: `engine/faie2.dll.bak_20261104_prepark`, `serve/faie2_server.py.bak_20261104_park`, or `--park-gb 0`.

## Investigation evidence (not accepted gains)

| Experiment | Finding | Decision |
|---|---|---|
| Memory locking | Engine prefill and single-lane improved; full served phase failed during watchdog interference | Incomplete/affected timings; not accepted |
| Cache admission guard | Screening decode 9.7298 -> 10.3242 tok/s, outputs identical; startup varied 34.06 -> 66.24 s | Provisional only; default off |
| Coalesced page locks | Startup 33.49 -> 84.97 s; short decode 14.53 -> 12.95 tok/s | Rejected; default off |
| CPU thread count | 8 threads 1.0107 vs 24 threads 1.0402 ms/job in one focused pass | Insufficient evidence; keep 24 |

Raw evidence is in bench/runs; full recovery details and unfinished work are in HANDOFF.md.
