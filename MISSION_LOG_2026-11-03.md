# Mission log 2026-11-03
- Read the order and the constitution. Scouted the FAIE2 tree: own-code changes since Nov 1 are in HANDOFF.md section 1.
- Measured the V4.1 master's tensor groups with `research/v41/size_groups.py` (475.24 GiB; Engram 189 GiB, experts 276 GiB).
- Wrote the residency study note and HANDOFF.md. No GPU test, no download, no quantization, no process stopped.
- 08:18 Ahmad: "Stop Maya, only ours." Maya stopped; `serve_glm.ps1` now refuses outside engines (backup kept). Logon task
  disable denied (admin). :8312 down.
- 08:10-08:27 FAIE-GLM stage 1 (`faie_glm2.exe`, Nov 1 build) gated for the first time: 9.70 tok/s decode, 2 GPUs;
  chains 4/5 PASS 16/16, prompt 0 forks on a 0.107-nat near-tie (top-3 log). Numbers in HANDOFF.md section 2.
- Brain: soup_90_10 v4 confirmed champion by Ahmad. No candidate run.
- 08:30-08:45 Ahmad: "Yes, build server". Added `--serve` to faie_glm2 (rebuilt, serve gate = CLI gate), wrote
  `serve/faie_glm_server.py`, `serve_glm.ps1` launches it. GLM on :8310 now runs on FAIE. Served bench: 9.02 tok/s decode,
  7.13 e2e (4 prompts x 400). Order target 13.6 NOT met (1.51x short); decomposition in HANDOFF 2c.
- Next: VRAM hit rate (re-profile routes on served traffic) + batched prefill, then MTP. Aisha has not probed yet.
- 08:50 Ahmad: "Stop it". CLM embedding encoder (llama.cpp, Qwen3-8B, :8090) killed; `services\clm\clm-encoder.ps1`
  now refuses to start (backup `.bak_20261103_faie`), so CloudHub self-heal cannot revive it. Verified down after 45 s.
  No llama-server, no Maya on the box. CLM embeddings are offline until FAIE serves an embedding model.
- 08:55 Machine swept: FAIE the only LLM engine. Bar = best published claim x 1.0314159 (Ahmad).
- 09:20 Full Quran fetched (Quran.com API, 6236 verses x 3 scripts) -> `research/quran/`.
- 09:25-09:37 Research swarm (17 agents, verified) -> `research/spec/SPEC_SHEET_2026-11-03.md`, 142 sourced rows.
- 09:20-09:55 Route re-profile (46 prompts incl. Quran) -> served 10.68 tok/s decode / 9.29 e2e (+18% / +30%).
  Concurrency design written: `engine/glm/CONCURRENCY_DESIGN_2026-11-03.md`.
- Next: batched prefill (kernels already take 8 tokens), then multi-lane batching. Aisha has not probed yet.
- ~10:05 Ahmad: "Both. Swarm team builds it, you fuse." FAIE-GLM serving STOPPED for the build window (expect_up cleared).
  Swarm wf_53df43f3-446: builder A batched prefill in `engine/glm/wt_prefill`, builder B multi-lane in `engine/glm/wt_lanes`,
  shared row interface (nrows/row_lane/row_pos), independent verifier per tree; GPU sharing via `engine/glm/gpu_excl.ps1`.
- ~10:30 Swarm replaced by one builder, ONE AT A TIME (Ahmad). Serving stopped for GPU work, restarted after each step.
- 10:30-11:00 Step 1, batched prefill in `faie_glm2.cu` + grouped multi-row CPU lane. Gates: G2_CHUNK=1 = baseline (4/5,
  prompt-0 near-tie identical); chunked = same tokens on gate_chains and 10/10 longest corpus lines. 368-token prompt TTFT
  33.3 s -> 12.3 s (11.05 -> 29.87 tok/s prefill, CPU lane 24 threads). Served: 12.06 decode / 10.64 e2e.
- 11:00-11:30 Step 2, 16 lanes + continuous-batching `--serve` + concurrent HTTP front. Gates: solo chains = baseline;
  5 and 16 concurrent = their solo chains (16/16, adaptive cache off and on). Aggregate 10.30 / 12.42 / 22.32 / 23.52 tok/s
  at N = 1 / 4 / 8 / 16 (p50/p95 in HANDOFF 2d). Served 11.31 decode / 10.22 e2e. FAIE-GLM serving again on :8312.
- Bars still NOT met (decode 2.7x, N=8 batching 4.0x short). Wall = CPU expert lane. Next: VRAM hits, CPU/GPU overlap, MTP.
- 11:40-23:15 UNIVERSAL session (Ahmad's universal + multi-brain order). Registry `serve/brains.json` + `BRAINS.md`, :8310
  `/v1/models` lists all 24 models, 503 brain_not_loaded for down brains (fn_server + fn_backends backups `.bak_20261103_brains`).
  Two FAIE brains at once through :8310 PROVEN (27B GPU1 + FN one-card GPU0; window run 22:21/22:32 by a Codex agent with
  `brains_window.ps1`; re-checked 22:50). GLM down since 21:31 (not by this session).
- V4.1 `engine/ds41/`: tensor map 0 mismatches; reference forward first token " Paris" (-0.287), greedy " Paris. In the";
  0.0020 tok/s CPU reference (paused ~10.5 h at faie-prefill-lanes' request so its CPU-lane rows stayed clean); EXL3-recipe
  quantizer 4/4 gates. G: found to be USB, not NVMe. GPU module, route profile, pack: NOT done.
