# FAIE log (newest first)

One line per change. Date, what changed, proof.

- 2026-11-05 03:40: GLM now serves 256K context, vision and tool calls with no speed loss. Vision: built maya-vision locally (engine/build_vision.cmd, tools/vision/glm5v_alias_patch.py for the community mmproj's `glm5v` name and swiglu_clamp key; serve/make_vocab_gguf.py writes the vocab-only GGUF as arch glm-dsa); proof: image of red circle, blue square and text "FAIE 336" described exactly. Speed (fresh prompts, two runs): 256K + vision 19.65 / 18.35 tok/s (baseline 19.10 / 18.85); 1M + vision 15.50 / 14.80, because the latent KV cache for 1M positions takes 6.44 GB of pinned RAM per card (12.9 GB) out of the expert tier. Long context: 39,265-token prompt, needle found (7316-AMMAN-FAIE), 36 s first read (prefill ~1,000-1,400 tok/s), 2.6 s second ask (39,264 tokens cached). point_agents.py guard fixed (Hermes default is Muse, so only the faie-local provider is changed); agents on glm-5.3-flash at 262144. Next: lazy host KV so 1M costs nothing until used; pageable resident cold tier; own route profile; video path.
- 2026-11-05: GLM context lifted 32K to 128K (glm_core.json, switch_brain.ps1); speed unchanged within noise (18.55 / 18.70 vs 19.10 / 18.85 tok/s), VRAM hit 66% to 62% because the pool gave up 0.6 GB per card. Tool calls proven (get_weather returned finish=tool_calls). Energy map (bench/map): each 5090 ~146 W of ~575 W, SM 80% but memory 7%, PCIe ~3 GB/s of 60: latency-bound, not power- or bandwidth-bound. Critical path = CPU cold-expert lane: ~129 experts/token x 11.9 MB = 1.5 GB at 52 GB/s = 30 ms floor, measured 55 ms. Pinned RAM tier capped at ~65 GB by the WDDM non-local budget (not by RAM); cold reads are unbuffered one-at-a-time SSD reads (13-18 ms/token). Vision encoder (maya-vision) building via engine/build_vision.cmd. Next: pageable resident cold tier, our own expert profile, then vision on.
- 2026-11-05: `faie.ps1 run glm` works on the merged engine (engine/core). Fixed a corrupted venv path in serve_glm.ps1 (a `
` had become a carriage return). GLM up on :8312 in 45 s, both cards; fresh-prompt decode median 19.10 and 18.85 tok/s, 15.1 J/tok (bench/runs/fresh_faie_core_merged_20261105_024324.json); Maya on 11-01 was 21.95 / 21.50, so about 12% slower, cause not yet found. Flash-Next restored. DeepSeek and concurrency untested.
- 2026-11-05: Old GitHub and Hugging Face repos made private, GitHub ones archived. Report: docs/FAIE_REPORT_2026-11-05.html. Baton: BATON_2026-11-05_0035.md.
- 2026-11-05: All old repos merged into `faie-engine` as tags; all paperwork moved to `docs/`.
- 2026-11-05: Public repos checked from fresh clones: both engines compile, but 25 of 40 and 21 of 27 scripts have hard-coded E: paths and there are no install steps. Nothing changed on them.
- 2026-11-05: Merge started. Maya tree imported to `engine/core`; `faie.ps1`, `build_all.cmd`, `run glm` added. All five binaries build (GLM, DeepSeek, 27B, Flash-Next; 167 of 167 steps). Not yet tested on the cards.
- 2026-11-05: Local git and private `faie-engine` on GitHub. Restore point 8e0c83e.
- 2026-11-04: Flash-Next parked sessions live; decode unchanged, gates bit-identical. Flash-Next back on two GPUs.
- 2026-11-03: GLM lanes and batched prefill, 11.67 tok/s served. Maya stopped. Multi-brain front door.
- 2026-11-02: Flash-Next 262K sweep, 181.2 at 512 tokens to 48.8 at 262K.
- 2026-11-01: GLM served by Maya, 21.95 / 21.50 tok/s. FAIE-GLM stage 1 built.
- 2026-10-28: Hop 233 to 2.8 µs; plain 184 tok/s; speculation 386-390 on edits; studio.
- 2026-10-27: Flash-Next served on two GPUs.
- 2026-10-26: 27B engine: code 296, structured 301, prose 117.
- 2026-10-25: FAIE2 started from the REAM engine lessons.
- 2026-07: First FAIE: custom CUDA kernels, expert paging. 32 tok/s with all experts resident, 1.4-1.8 with paging.
