# DeepSeek-V4.1-Flash-1017: residency study (study note, 2026-11-03)
Private. Never post. Inputs are measured from the master on G: (`size_groups.py`, output `size_groups_2026-11-03.txt`);
everything labelled MODEL is arithmetic on stated assumptions, not a measurement.

## 1. What the master is (measured, safetensors headers, 48 shards, 475.24 GiB)
| group | GiB | dtype |
|---|---|---|
| routed experts (384/layer x 40 layers = 15,360) | 275.67 | FP4 packed in I8 + E8M0 scales |
| Engram tables (layers 1 and 14) | 189.13 | FP8 E4M3 + E8M0 |
| attention 4.87 + shared experts 1.42 + embed/head 1.30 + other 1.59 + MTP/dspark 0.50 + vision 0.77 | 10.45 | FP8 / BF16 |

Per routed expert: 3 x 5120 x 2304 = 35.39 M weights = 18.4 MiB in the master, 12.8 MB (12.2 MiB) at EXL3 2.9 bpw.
EXL3 2.9 bpw experts = 15,360 x 12.8 MB = 183 GiB; plus ~10 GiB dense = the published ~196 GiB pack. Consistent.
Engram: 768 M rows in 2 tables, ~264 B/row. The packs omit it; our master has it.

## 2. Tiers, 2 x 32 GB VRAM + 128 GB RAM + NVMe (MODEL)
| tier | usable | holds | experts (of 15,360) |
|---|---|---|---|
| VRAM | 65.2 GB - 2x5 GB (KV, graphs, activations) = ~55 GB; dense core ~11 GiB resident, vision off | hot experts | ~3,500 (22.8%) |
| RAM | 128 GB - ~24 GB (OS, pinned, buffers) = ~100 GB | warm experts, computed by the CPU lane in place | ~7,800 (50.8%) |
| NVMe (G: 264 GB free, E: 298, F: 639) | rest | cold experts 52 GB + Engram 189 GiB | ~4,060 (26.4%) |

VRAM + RAM hold 73.6% of the experts. Engram never needs RAM or VRAM (section 3).

## 3. Engram on NVMe is cheap (MODEL, structural)
Rows are chosen by hashing the last n input tokens (n = 2..4, 8 heads): ~24 rows x ~264 B per layer, 2 layers = ~12.7 KB and
~48 random reads per token. Row ids depend only on token ids, so a token's rows can be prefetched before its layers run.
A measurement of G: random-read latency is still owed.

## 4. Decode bound per token (MODEL; hit rates NOT measured for V4.1)
Active routed bytes/token: 6 experts x 40 layers x 12.8 MB = 3.08 GB.
- Uniform routing (worst case): 26.4% from NVMe = 0.81 GB at an assumed 7 GB/s = 116 ms; 50.8% RAM = 1.57 GB at the measured
  46 GB/s CPU-lane rate (`cpu_expert.exe` gate, GLM) = 34 ms. About 150 ms/token, ~6 tok/s.
- Skewed routing, assumed 70% VRAM / 25% RAM / 5% NVMe (GLM's profile hit 91-94% at 30-40% capacity; V4.1 may differ):
  17 ms CPU + 22 ms NVMe + ~6 ms GPU, partly overlapped = ~22 tok/s. The number rests on that assumption.
What decides it: a V4.1 route profile (hit rate vs capacity), which needs a V4.1 forward pass, i.e. the architecture module.
Order: architecture module -> route profile -> pick tiers -> quantize.

## 5. Quantize locally, do not download
- Source experts are FP4, so calibration works from per-expert dequantized BF16. EXL3 needs per-layer Hessians from calibration
  activations, which means running the model layer by layer: the quantizer depends on the same V4.1 forward.
- Maya's `reference/project-maya/tools/maya_quant/` and `src/ds4/ds4_cpu_exl3.hpp` are study material for the recipe
  (not read in detail yet; verify before relying on them).
- Output ~196 GiB goes to F: (639 GB free). The master on G: stays untouched; Engram is read from it in place.
- Nothing downloaded. Nothing quantized yet.

## 6. V4.1 architecture module checklist (FAIE tree, none built)
hyper-connections (hc_mult 4, Sinkhorn 20 iters; FN/GLM mHC kernels are the starting point), Engram lookup + gate (layers 1, 14),
FP8 block-32 dense path (E8M0 scales), FP4 routed experts, sqrtsoftplus router top-6 with bias and 1.5 scale, 1 shared expert,
attention with head_dim 512, o_lora 1024 / 8 groups, sliding window 128, compress ratios 0/2/1 per layer, index top-k 512 with
source layers, MTP (3 layers) and dspark. Reference code: `inference/model.py`, `kernel.py`, `engram.py` in the master folder.
