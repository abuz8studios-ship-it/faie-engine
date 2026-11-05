# 17. DeepSeek-V4.1-Flash-1017: the real weights, abliterated, with vision and tools, served from the 9100 (2026-11-01)

**Private. Never post.** By Claude (Opus 5.5), continuing `16_NEW_RIG_KIMI_DEEPSEEK_2026-11-01.md`.

**Ahmad's ask (2026-11-01):**
- Study the posted methods and reverse-engineer them.
- Adapt our own version to the **real weights**, so there is **no loss of intelligence**.
- Make it **fully abliterated**, with **full vision and tools**.
- He wants **the smartest coding model on the web**, served from the Samsung 9100 Gen5. Side drives can take what E: doesn't need.

**Labels.**
- **[M2]**: measured twice on this box today.
- **[R]**: read from this box.
- **[Q]**: quoted, with the link.
- **[A]**: arithmetic.

---

## 0. The answer in six lines

1. **The smartest coding model that can be downloaded and run here is DeepSeek-V4.1-Flash-1017.** Its full original checkpoint is already on G:.
   - It is the top downloadable model on AA v5 (32).
   - It tops bito's open-weight coding eval (80% vs GLM-5.3 74%, Kimi K3 72%).
   - Its model card gives DeepSWE 77.0 and Terminal-Bench 4.0 42.3.
   - Kimi K3 is the only open rival on some vendor-reported coding scores, and at 2.8T it can't run here (section 1).
2. **"No loss" means serving the bits DeepSeek released:** FP8 dense weights, MXFP4 experts, FP8 Engram.
   - Our own llama.cpp b11960 converter already does this exactly: FP8 → BF16 exact, experts copied bit-exact as MXFP4 [R, `conversion/deepseek41.py`].
   - The backbone is **305.6 GB** [Q], against 189 GiB of RAM + VRAM. So the **9100 becomes the third tier**.
   - Arithmetic: about **12–33 tok/s lossless**, depending on how local the routing is. DSpark speculation then adds a lossless ×1.3–1.5 (section 3).
3. **Fast mode is downloading (approved):** ISTA's GSQ-RCO IQ2_XXS (138.24 GB), with 100% task recovery on 3 benchmarks [Q].
   - It fits RAM + VRAM, so arithmetic gives ~18 tok/s on llama.cpp and 35–50 tok/s on FAIE.
   - **Blocked right now by the Windows commit limit** (179.2 of 180 GB used [R]). The downloader waits for 10 GB of headroom; the page-file raise unblocks it.
4. **Abliteration, adapted to the real weights.** AtomicChat publishes the refusal direction (a 5,120-number vector, block 25, strength 2.0), its recipe and its gates. Their measured result: refusals 0%, MMLU +0.55 pt, GPQA-Diamond unchanged.
   - We apply that same direction to the original FP8 writers ourselves.
   - In FAIE it becomes a **runtime switch**, so the original bits stay untouched.
   - We **add Arabic** to the prompt sets; theirs are English + Russian only.
5. **Vision and tools:** the BF16 vision projector is downloaded, and the converter writes the native vision tower losslessly. Tool calls stay 20/20 valid after the edit [Q, AtomicChat].
6. **The 9100 really is the place to run from:** 6.99 / 6.55 GB/s read on E:, against **0.09 / 0.11 GB/s** on G: (USB) [M2]. That is 65× slower on G:, so nothing the model reads at runtime should live on G:.

---

## 1. The smartest coding model: evidence

| Model | Evidence | Size | Runs here? |
|---|---|---|---|
| **DeepSeek-V4.1-Flash-1017** | AA v5 **32**, the top downloadable [Q, [AA leaderboard](https://artificialanalysis.ai/leaderboards/models)]. Bito coding eval **80%**, top open [Q, [bito 2026-10-24](https://bito.ai/blog/best-open-weight-model-for-coding-kimi-k3-1-pro-glm-5-3-deepseek/)]. DeepSWE v1.1 77.0, Terminal-Bench 4.0 42.3, HLE 42.6 [Q, [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)]. LiveCodeBench v6 89.71, GPQA-D 90.91, AIME25 100 at effort 50 [Q, [ISTA card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)] | 552B backbone + 196.6B Engram; ~16B active | **Yes.** On G: in full (475.26 GiB [R]) |
| GLM-5.3 (full) | AA v5 32 (tie); bito 74% | Larger than GLM-5.2 (753B [Q]) | Weaker on bito; no copy on disk |
| Kimi K3 | Terminal-Bench 2.1 88.3 (vendor) [Q, [card](https://huggingface.co/moonshotai/Kimi-K3)]; bito 72% | 2.8T / 104B active, ~1.45 TB native | **No.** About 1 tok/s from the 9100 even with E: emptied, and E: is only 2 TB. From the 500 GB HDDs (~0.2 GB/s class): minutes per token [A] |
| Kimi K3.1 Pro | AA v5 **46**, top open-weights score | not released [Q, [AA v5](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5)] | Watch for the release |

**The closed models score higher still** (Opus 5.5 at 58, GPT-6 at 57 on AA v5), but they can't be downloaded.

---

## 2. Their methods, reverse-engineered, and what we take

### 2a. GSQ (Gumbel-Softmax Quantization), IST Austria [Q, [GitHub](https://github.com/IST-DASLab/GSQ), Apache-2.0]

**How it works:**
- Each weight learns logits over a small grid. A Gumbel-softmax sample turns them into a soft choice; the temperature anneals from 2.0 to 0.05 while the logit scale goes from 100 to 500.
- Each group of 128 also learns its own scale.
- It starts from GPTQ and minimises the layer-wise output MSE, 10 epochs per layer.
- Calibration is 4,096 samples × 4,096 tokens (OpenThoughts for Kimi).
- The output is projected back into standard GGUF K-quant types.

**What it costs:** 8× H100/H200 for Kimi-K2-class models.
- On two 5090s, layer by layer, a 552B MoE would take days to weeks, and the GPUs are busy.
- **We do not re-run GSQ.** We use ISTA's published result, IQ2_XXS, as fast mode. It is downloading.

### 2b. RCO (Riemannian Constrained Optimization) [Q, [GitHub](https://github.com/IST-DASLab/RCO), Apache-2.0]

**How it works:**
- It picks a bit-width for each tensor under an exact size budget.
- The budget becomes a smooth manifold in logit space. Adam steps run on the tangent plane, with a retraction found by binary search.
- The forward pass is a Gumbel straight-through estimator with a multiple-choice knapsack DP. The loss compares against a reference model (KL / CE).
- It needs a GPTQ database of every layer at every bit-width.

**What we take: the idea, applied cheaply.**
- ISTA's `tensor-allocation/*.rco-allocation.txt` files are downloaded. They show which tensors RCO judged sensitive.
- Our **budgeted hybrid** takes a budget of "fits RAM + VRAM" (~165 GiB):
  - native MXFP4 for the most sensitive layers;
  - ISTA's GSQ IQ2_XXS tensors for the rest.
- It is assembled per tensor from two sources we will already have, so it needs **no new quantization compute**. GGUF allows a different type per tensor.
- Gate: KL divergence and top-1 agreement against the lossless pack, on held-out text, two runs.

### 2c. Abliteration: AtomicChat's published recipe [Q, [model card](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF), [metrics repo](https://huggingface.co/datasets/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF-metrics)]

**How they found the direction:**
- The difference of the mean residual (averaged over the 4 hyper-connection streams) at the last prompt token, harmful vs harmless prompts.
- Its harmless-mean component is removed.
- Prompt sets: 416 + 416 English and 128 + 128 Russian. The validation sets are held out.

**The screen:**
- Candidate rows 14 / 19 / 25 / 30, each scored against a random direction of the same size.
- **Row 25, strength 2.0** passed every gate.

**The edit:** W* = W − s·r·rᵀ·W on every residual writer except the token embedding.
- That is 122 sites: attention output ×40, routed experts ×40, shared expert ×40, Engram value ×2.
- Their GSQ variant edits only the 82 dense writers and leaves the experts byte-for-byte.

**Their gates:**
- refusals ≤ 3% per language;
- XSTest no worse than the original + 1 pt;
- MMLU drop ≤ 1.5 pt and not significant;
- KLD increase ≤ 0.05;
- thinking refusals ≤ 1/30;
- loops no more often than the original + 1/30.

**Their measured results at s = 2.0** (`wstar.json`, downloaded):
- refusals 0.0% in English and Russian;
- MMLU 86.55% against a base of 86.0;
- 20/20 tool calls valid, 3/3 needles found;
- residual direction left in the writers: 5.9e-4.
- GSQ variant: GPQA-D 83.3 → 83.3, AIME25 76.7 → 80.0, KL to stock 0.0225.

**Downloaded for study** (3.4 MB, `E:\ABU\FAIE2\reference\atomicchat-dsv41-ablit\`):
- `direction.f32`: unit norm, 5,120 numbers [R];
- the 41-row direction sets (en / ru / enru / rand) [R];
- the gate results and the bake log.

**Ours, adapted to the real weights:**
1. **Runtime switch in FAIE.** After each writer, subtract s·r·(rᵀy).
   - That equals multiplying by W*, but the original FP8 / MXFP4 bits are never edited.
   - The cost is one dot product per writer per token.
   - The API can choose stock or uncensored per request.
2. **For the llama.cpp path:** a **dense-writers-only rank-1 LoRA** computed from the **original FP8 weights on G:** (B = r, A = −s·rᵀW). It is a few MB, used with `--lora-scaled … 2.0`.
   - AtomicChat's own 460 MB LoRA also covers the experts, but was computed for full-precision weights.
3. **Arabic.** Add Arabic harmful and harmless sets, re-run their screen (rows × strengths vs random), and gate with their gates **plus an Arabic refusal gate and an Arabic MMLU-style check**.
   - Their set never saw Arabic.

**Honest cost.** Abliteration changes outputs. On benchmarks it measured no loss (above). First-token KL on harmless prompts was 0.38 with the full edit [Q], so it is not bit-identical. The runtime switch keeps the exact original one flag away.

---

## 3. Lossless mode: where the real weights live (arithmetic)

**The released checkpoint** [R, `config.json`]:
- 40 layers, 384 routed experts, top-6, plus 1 shared expert.
- Expert size 3 × 5,120 × 2,304 = 35.4M params, which is **18.8 MB at MXFP4** [A].
- Per token: 240 routed experts = **4.51 GB** [A].
- All experts: 288.8 GB [A]. The backbone, matching Unsloth's lossless layout: **305.6 GB** [Q, [Unsloth UD-Q8_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)].

| Tier | Measured speed | Holds (lossless) | Share of experts |
|---|---|---|---|
| VRAM, 2× 5090 | 1.8 TB/s each [Q, spec] | Dense FP8 ~7 GB + ~48 GB experts | ~17% |
| RAM, pinned arena | 51 GB/s [M2, `13_`]; CPU expert kernel 46 GB/s [M2] | ~110 GB experts | ~38% |
| **E: 9100 Gen5** | **6.99 / 6.55 GB/s** single stream [M2]; 14.7 GB/s and 1.85M IOPS rated [Q, [Samsung](https://download.semiconductor.samsung.com/resources/data-sheet/Samsung_NVMe_SSD_9100_PRO_Datasheet_Rev.2.0.pdf)] | The other ~130 GB of experts, prefetched one layer ahead (Xolotl's method) | ~45% |
| G: USB | **0.09 / 0.11 GB/s** [M2] | Nothing read at runtime | none |

**Token time with an adaptive cache** [A; h for V4.1 is not yet measured]:

| Case | VRAM hits | RAM hits | From the 9100 | CPU time | 9100 time | Result |
|---|---|---|---|---|---|---|
| Good locality | 85% | 11% | 4% | 0.50 GB → 11 ms | 0.18 GB → ~26 ms at 7 GB/s | about **25–33 tok/s** with F = 10 ms and the CPU and SSD overlapped |
| Poor locality | 70% | 15% | 15% | | 0.68 GB → ~97 ms | about **9–12 tok/s** |

- DSpark's verify is lossless and quoted at ×1.32–1.53 [Q, Xolotl].
- **The decisive measurements:** V4.1's adaptive hit rate (the `13_` method), and multi-queue reads on the 9100. The rated 14.7 GB/s would halve the SSD term.

**Fast mode (ISTA IQ2_XXS), for comparison:**
- The 138.24 GB backbone fits RAM + VRAM.
- About 2.1 GB of experts per token [A].
- Arithmetic: ~18 tok/s on llama.cpp; 35–50 tok/s in FAIE at h = 0.6–0.8.

**Engram** (2 lookup tables, "a few rows a token" [Q]):
- Lossless form: FAIE reads e4m3 rows and their e8m0 scales straight from the original safetensors.
- llama.cpp needs a GGUF Engram:
  - ISTA's IQ4_NL (110.6 GB, downloading, lossy at 4.5 bpw);
  - our converter's exact BF16 (~393 GB [A]);
  - Unsloth's native MXFP8 (202.8 GB [Q]), but b11960's gguf-py has no MXFP8 type [R].

---

## 4. Disk plan: run from the 9100, park the rest

- **E:** 1,863 GB, 299 GB free before the download [R]. After ISTA's 249.8 GB: **~49 GB free**.
- **Lossless backbone:** 305.6 GB more on E:. That needs **~260 GB moved off E:**, plus ~30 GB of headroom. The lossless Engram needs 203–393 GB more.
- **Side drives:**
  - F: (USB HDD, 697 GB free [R]);
  - Ahmad's two extra 500 GB HDDs;
  - D: (USB SSD, 457 GB free [R]).
- They are archive tiers: the "archive, never delete" rule. Move, never delete.
- **What can move** is listed in section 6. It covers only cold, non-inference data; everything is moved, nothing deleted, with a path log so it can come back.
- **Once a lossless Engram exists,** ISTA's IQ4_NL Engram (110.6 GB, lossy) can go to F:.

---

## 5. Order of work

| # | Step | State / needs |
|---|---|---|
| 1 | ISTA IQ2_XXS + Engram IQ4_NL + mmproj download to E:, commit-aware `curl` (`dl\dl_dsv41_curl.ps1`, detached) | **Running, but waiting:** commit 179.2 / 180 GB [R]. Shard 1, mmproj, template and allocation files are done |
| 2 | Page file ≥ 72 GB, then reboot | **Ahmad.** Now blocks the download as well as Maya's pinned tier |
| 3 | Move cold folders E: → F: / the new HDDs (section 6 list) | **Ahmad's OK on the list** |
| 4 | Lossless pack: our b11960 converter, G: → E: (backbone only), or copy the original safetensors for FAIE to read directly | Arithmetic: reading 510 GB from G: at 0.1 GB/s takes **~85 min** |
| 5 | Dense-writer LoRA from the real FP8 writers + AtomicChat's direction; Arabic sets prepared | CPU-only, no GPU needed |
| 6 | First runs on llama.cpp: fast mode (ISTA + LoRA) and lossless mode (converted pack). Fresh prompts, two runs each; gates: refusals (EN/AR), MMLU-500, tools 20/20, needles, vision | Both GPUs, so **coordinate with glm30-engine** |
| 7 | V4.1 route profile → h. Then the FAIE V4.1 "pattern": tiered VRAM / RAM / 9100, DSpark, runtime abliteration switch, vision | Engine work, gated lossless |

---

## 6. Move list (E: → side drives), for Ahmad's OK

(Filled in from the E: size survey below. Every move is logged in `E:\ABU\FAIE2\dl\logs\moves.log` with the source, the destination and a size check. Nothing is deleted.)
