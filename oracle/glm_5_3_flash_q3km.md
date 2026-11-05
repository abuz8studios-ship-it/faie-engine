# Oracle — GLM-5.3-Flash Q3_K_M via llama.cpp b11960 (2026-10-31)

The honest number the FAIE-GLM pack has to beat. Same box (2× RTX 5090
32GB, 125.6GB RAM), same weights
(`orcarouter/GLM-5.3-Flash-Uncensored-GGUF`, commit `7c5e75e9`,
Q3_K_M 143.33GB + mmproj F16, repaired arch `glm5-next`).
Method: `/v1/chat/completions`, prompt 26 tokens
("Say the numbers one to five..."), max_tokens 150, temp 0.0,
llama-server `timings.predicted_per_second`. Correctness verified
(reasoning + "one..five", one per line) on every run.

| config                              | FN state | cold dec tok/s | warm dec tok/s | prefill tok/s |
| ----------------------------------- | -------- | -------------: | -------------: | ------------: |
| -ngl 4, ctx 4096 (direct :8312)     | down     |           2.58 |           3.63 | 2.48 / 8.13   |
| -ngl 2, ctx 2048 (via front :8310)  | up       |           1.71 |           2.91 | 1.68 / 2.05   |
| -ngl 0, CPU only (llama-cli)        | up       |           1.70 |              — |             — |
| vision 12 tokens, CPU only          | up       |           0.90 |              — |             — |
| MAX CARRIER -ngl 16, ctx 2048       | down     |           3.10 |           4.45 | 4.57 / 7.71   |

CARRIER CEILING (proven 2026-10-31): -ngl 17 OOMs at every ctx
(failing alloc ~1.4GB compute on dev0; GPU0 31.2GB / GPU1 21.9GB at
-ngl 16). 4× the GPU layers bought only +23% decode: the 30
CPU-resident MoE layers dominate. 70 tok/s via llama.cpp carrying is
impossible on this box — it needs the FAIE-GLM pack (expert residency
in VRAM like FN's 0.05%-cost handoff, fused glm5-next kernels, MTP
speculation).

GATE: the FAIE-GLM pack must beat **2.91 tok/s warm decode** in the
cohabitation row (or restate the config it beats). FN alongside is
unaffected (157 tok/s spec decode, bit-exact paths untouched).
