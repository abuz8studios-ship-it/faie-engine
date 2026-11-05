# FAIE log (newest first)

One line per change. Date, what changed, proof.

- 2026-11-05: `faie.ps1 run glm` works on the merged engine (engine/core). Fixed a corrupted venv path in serve_glm.ps1 (a `` had become a carriage return). GLM up on :8312 in 45 s, both cards; fresh-prompt decode median 19.10 and 18.85 tok/s, 15.1 J/tok (bench/runs/fresh_faie_core_merged_20261105_024324.json); Maya on 11-01 was 21.95 / 21.50, so about 12% slower, cause not yet found. Flash-Next restored. DeepSeek and concurrency untested.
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
