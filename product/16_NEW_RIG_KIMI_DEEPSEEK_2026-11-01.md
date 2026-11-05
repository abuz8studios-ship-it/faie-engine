# 16. "The new one": the helper-card rig, Kimi, DeepSeek V4.1, and what FAIE adapts (2026-11-01)

**Private. Never post.** By Claude (Opus 5.5), research only: nothing was built, downloaded, started or stopped.
GPUs and servers were not touched (:8310 / :8312 untouched; Hermes' `engines\*` read only).

**Labels on every number.**
- **[M2]**: measured twice on this box, from earlier reports, with the report named.
- **[R]**: read from this box today (`nvidia-smi`, WMI, `config.json`, file sizes). A state reading, not a speed.
- **[Q]**: quoted from a source, with the link.
- **[A]**: arithmetic from the numbers beside it.

No new speed was measured today, so nothing here is labelled [M2] unless an earlier report measured it.

---

## 0. The answer in five lines

1. **The 8 GB card he saw is almost certainly the NVIDIA CMP 170HX.** It is a GA100 mining card, and "one-seventy HX" is what he heard as "XT 700H".
   - The unlock that turns it into 64 GB is real: it re-enables HBM2e that is fused off on the board.
   - It is not shared or offloaded memory.
   - It works only on Linux, and the card's PCIe link is crippled (section 1, 2).
2. **The rigs that match his description:**
   - FreeToken forks serving DeepSeek-V4.1-Flash on a 4090 (48 GB) + 4080 SUPER + two unlocked CMPs.
   - Strata's helper-card mode on a CMP + 3090.
   - club-170hx's GLM/DeepSeek rigs.

   I found no single page with exactly 3090 + 4090 + CMP running GLM, Kimi and DeepSeek together. **If Ahmad has the link, one look settles it.**
3. **The smartest model you can download today is already on our disk, and it beats what we serve now.**
   - DeepSeek-V4.1-Flash-1017 is complete on G: (475.26 GiB, 48/48 shards).
   - It scores AA v5 32, against 28 for GLM-5.3-Flash.
   - Its 2-bit build (IQ2_XXS) needs about half of GLM Q3_K_M's expert bytes per token.
   - Our llama.cpp b11960 already supports it (b11870+ does).
4. **Kimi K3 (2.8T) cannot run usefully on this box.** It reaches about 1 tok/s at best, from SSD.
   - The best Kimi on AA (K3.1 Pro, 46) has no released weights.
   - No downloadable model scores "56" on the current AA scale (section 4).
5. **The lever is still F, the fixed cost per token, not more VRAM.** A third card, or a CMP, pays only after FAIE's F drops below about 10 ms (section 2, 6).

---

## 1. The tree and the map: before (today) vs after (proposed)

### The tree

| | **Before: the box today** | **After: proposed** |
|---|---|---|
| GPUs | 2× RTX 5090 32 GB [R]. GPU0: PCIe **Gen5 x8**, GPU1: **Gen4 x8** max (host max = 4) [R]. WDDM, ReBAR on (BAR1 32 GiB) [R], HAGS on [R], P2P not supported (GNS) [R] | Same two cards. Check the BIOS link speed of slot 2 (Gen5?). Measure power limits for J/token. **No third card yet** |
| CPU / RAM | Ryzen 9 9950X 16C/32T [R]. **4×32 GB DDR5 at 4800** (2 per channel) [R]: 76.8 GB/s theoretical [A], 51 GB/s measured [M2, `13_GLM_30.md`] | Same. Later: 2×64 GB DDR5-6000 (96 GB/s theoretical, about +25%) [A], Ahmad's call |
| Page file | 52,991 MB, auto-managed, on C: [R] | ≥ 72 GB (pending Ahmad) |
| Lock-pages privilege | Not granted (`whoami /priv`) [R] | Granted, so large-page expert arenas are possible (Ahmad's call) |
| Fast disks | E: Samsung 9100 PRO 2 TB, NVMe Gen5, **299 GB free** [R]. C: Kingston NV3 1 TB, NVMe, 67 GB free [R] | E: holds the DeepSeek V4.1 backbone (138 GB) |
| Slow disks | G: **USB** Insignia SSD, 311 GB free. D: USB SanDisk. F: USB WD HDD (archive) [R] | G: holds the Engram table (sparse, per-token row reads) and the source checkpoint |
| Engines | Maya v1.1.46 serving GLM on :8312 behind :8310. llama.cpp b11960. FAIE2-FN. FAIE-GLM stage 1 (`engine\glm`). Strata fb58e0d and FreeToken ee9789f (Hermes, read only) | **FAIE adaptive**: one engine and one root, with the model as its "pattern". GLM first, then DeepSeek V4.1 |
| Models | GLM-5.3-Flash Q3_K_M 152.7 GB (E:). Maya-L 145.6 of 156.3 GB downloaded (G:) [R]. **DeepSeek-V4.1-Flash-1017 full FP8/FP4, 475.26 GiB, complete (G:)** [R] | + DeepSeek-V4.1-Flash-1017 **GSQ-RCO IQ2_XXS** (138.24 GB) [Q], or our own convert of the G: checkpoint |

### The map: how a token flows

```
BEFORE (GLM mode, Maya ~22 tok/s [M2, 15_])            AFTER (FAIE adaptive, any MoE "pattern")
-------------------------------------------            -----------------------------------------------
client -> :8310 front door -> :8312 Maya               client -> :8310 -> FAIE engine (one process)
  GPU0: layers 0..k  + hot experts (census)              GPU0 | GPU1: every non-expert weight quantized,
  GPU1: layers k..n  + hot experts                         one CUDA graph per step, HopSync handoff 2.8 us [M2, README]
  CPU : cold experts computed in place                   VRAM slots: hot experts of EVERY layer, LRU + census
  PCIe: 10% share of misses copied                         (route profile says ~93% of reads hit at 36% capacity) [M2, 13_]
  F (fixed per token) ~ 27-45 ms                         CPU: cold experts in place (AVX-512 kernel, 46 GB/s [M2, 13_])
                                                         SSD: Engram rows (DeepSeek) / overflow, prefetched a layer ahead
                                                         Spec: model's own MTP / DSpark heads, verify lossless
                                                         F target < 10 ms (FN spends 5.4 ms per Flash-Next token [M2, 13_])
```

---

## 2. What he saw, identified

### 2a. "Some card that has 8 gigabytes, XT 700H something" = NVIDIA CMP 170HX

- **What it is:** the GA100 die (A100 silicon) with 8 GB of HBM2e enabled and throttled FMA, sold for mining. It has no display outputs. Used cards sell for $250–800 [Q, [Tokios](https://docs.tokios.com/guides/cmp-170hx-unlock)].
- **"Unlock an older 8 GB GPU to serve 64 GB"** is `cmpunlocker`.
  - It writes memory-geometry registers from the driver at runtime. Nothing is flashed, and `remove.sh` restores stock.
  - It brings the 8 GB card (PCI id 10de:20c2) to 65,536 MiB, reported stable, and the 10 GB card to 40 GB.
  - The extra 56 GB is **real on-package HBM2e that was fused off**, not host memory.
  - Sources: [Q, [Consensus-Protocol wiki: Hardware](https://github.com/Consensus-Protocol/cmp170hx/wiki/Hardware-Board-And-Variants), [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-crypto-mining-gpus-hacked-to-restore-locked-away-vram-in-order-to-feed-ai-boom-software-mod-unlocks-64gb-of-vram-on-usd250-cmp-170hx), [LTT Labs](https://www.lttlabs.com/articles/2026/09/12/cmp-170hx-cmpunlocker)].
- **What unlocked cards measure** [Q, [wiki: Operations-Performance](https://github.com/Consensus-Protocol/cmp170hx/wiki/Operations-Performance)]:
  - **HBM bandwidth:** 1,306–1,600 GB/s.
  - **Compute:** FP32 0.39 → 12.2 TFLOPS; BF16 tensor 6.4 → 164–193 TFLOPS.
  - **PCIe (stock):** Gen1 x4, **0.80–0.85 GB/s**.
  - **PCIe (Gen2 x4, software):** 1.7 GB/s.
  - **PCIe (Gen2 x16):** 6.6 GB/s, but only after soldering 24 capacitors.
  - **Power:** about 250 W.
  - **Platform:** Linux, nvidia-open 580.x or later.
  - **The 80 GB geometry** (10 GB card) is unstable.

### 2b. "Running GLM and Kimi and DeepSeek off a 3090 and a 4090 and that card": closest matches found

| Source | Hardware | Model / engine | Result |
|---|---|---|---|
| [Enigmatic331/deepseek4.1-flash-freetoken, dual-CMP topology](https://github.com/Enigmatic331/deepseek4.1-flash-freetoken/tree/main/topologies/dual-cmp-512k-residentr3-final) (frozen 2026-10-30) | RTX 4090 48 GiB (modified) + RTX 4080 SUPER 32 GiB + **2× CMP 170HX 64 GiB** | DeepSeek-V4.1-Flash-1017, FreeToken fork, experts fully resident on the CMPs, 512K context | **21.38 tok/s** decode, 1,204 tok/s prefill at 40K [Q] |
| [Same repo, 1M profile](https://github.com/Enigmatic331/deepseek4.1-flash-freetoken) (2026-10-21) | 2× RTX 5090 + 4090 48 GiB + 4080S 32 GiB | Same model, packed FP4 KV, 1M context | **40.2 tok/s**, prefill up to 2,880 tok/s [Q] |
| [llamaperf CMP 170HX page](https://llamaperf.com/gpu/cmp-170hx-64gb) (Oct 9 report) | 1 CMP 170HX + **1 RTX 3090**, RAM offload | Qwen3.8 Flash-Next on **Strata** | 100 tok/s [Q] |
| [PixelML/club-170hx](https://github.com/PixelML/club-170hx) | "traded out three RTX 3090s", now 4× CMP | GLM-5.3-Flash AWQ, vLLM PP4 + MTP; DeepSeek-V4-Flash FP8 | 87.6 tok/s c=1 (GLM); 83.3 tok/s aggregate (DSv4, 3 cards) [Q] |
| [llamaperf](https://llamaperf.com/gpu/cmp-170hx-64gb) (Oct 5 report) | 8× CMP | DeepSeek V4.1 Flash, vLLM + DSpark | 117 tok/s at 128K context [Q] |

- **Kimi:** I found no CMP-based or consumer-rig Kimi run worth the name. The one Kimi K3 number on this class of hardware is ro99/strata's **38.6 s per step** on a 64 GiB-VRAM / 251 GiB-RAM workstation [Q, [ro99/strata](https://github.com/ro99/strata)].
- **My best reading:** he saw a FreeToken-family DeepSeek-V4.1 rig with unlocked CMPs beside an Ada card (the 4080 SUPER, remembered as a "3090"), or a Strata helper-card video. The "Kimi" probably came from a comparison card or thumbnail.
- I could not open a video to confirm this. **One question to Ahmad: the link or the channel name.**

### 2c. The other candidates, read

- **Strata (Niko1221), on disk** at `E:\ABU\HERMES\engines\Strata`, commit fb58e0d.
  - On-disk version: **Qwen3.8-Flash-Next only**; no GLM, DeepSeek or Kimi in its docs [R].
  - The ISTA-DASLab DeepSeek-V4.1 GGUFs say they run "on a single 12 GB GPU with Strata" [Q], so upstream Strata has moved on since this commit.
  - **Helper-card mode** (`docs/SECOND_GPU.md`):
    - CUDA0 keeps every layer. CUDA1–3 hold extra experts, sized by `--expert-cache-device1 auto`, and compute them in place.
    - Results return through pinned host memory, with no P2P.
    - `--remote-expert-opt` reduces the expert outputs to one weighted vector per token on the helper.
  - Measured by its PR author [Q, `SECOND_GPU.md`]:
    - +63% mixed and +132% code decode on dual RTX 4090, over the plain helper path.
    - +28% and +63% on a 5090 + 4090.
  - Community runs [Q, `bench/results/2026-10-07-*`]:
    - RTX 5090 + PRO 4000 helper: 92–103 tok/s at 4K–128K (UD-Q4_K_XL).
    - V100 + P100 helper: about 73 tok/s.
    - 2× RX 6900 XT: 40 → 66 tok/s after #854 kept the helper's experts out of the PCIe share.
  - Mixed vendors (HIP/SYCL) work, but **in one process each engine is a single backend**.
- **ro99/strata** (Apache-2.0): an exact-mode C++/CUDA engine.
  - Supports `gemma4|deepseek|glm|glm53|laguna|inkling|kimi-k3` and `--devices 0,1`.
  - Measured: GLM-5.3-Flash **3.88 tok/s** (MXFP4); Kimi-K3 **38.6 s/step** [Q, [README](https://github.com/ro99/strata)].
  - Useful as a reference for Kimi-K3's layout (93 layers, 896 experts). It is not a speed reference.
- **Indras-Mirror Strata-GLM**, now folded into **[Xolotl](https://github.com/Indras-Mirror/Xolotl)** (MIT, a Strata fork). On one RTX 4090 + 90 GB DDR4 [Q, [Xolotl DEEPSEEK_V41.md](https://github.com/Indras-Mirror/Xolotl/blob/main/docs/DEEPSEEK_V41.md)]:
  - DeepSeek-V4.1-Flash 25.5–26.3 tok/s.
  - GLM-5.3-Flash 25.3 tok/s.
  - **Caveat:** the DeepSeek speed leans on **route bias**, which swaps 26–37% of expert picks to cached experts. On a 3090, exact routing gave **9.7 tok/s**, against 21.7 with bias. API top-1 agreement fell from 86.2% to 72.1% at the default bias [Q, same page].
  - **FAIE stays lossless by default.** Route bias can only be an opt-in mode, and only with a measured quality gate.
- **FreeToken** (FlashML / UT Austin + Berkeley, Apache-2.0), **on disk** at `E:\ABU\HERMES\engines\FreeToken`, commit ee9789f.
  - Loads HF safetensors directly, including DeepSeek-V4.1-Flash and GLM-5.3-Flash NVFP4 [R, `docs/models.md`].
  - Its `hybrid` MoE strategy splits each step's misses between PCIe copies and CPU compute, calibrated per machine by `ft bench bw` [R].
  - There is a Windows build with a GUI [Q, README].
  - **Its "8 GB laptop GPU, 35B at 39.3 tok/s"** [Q, [Level1Techs thread](https://forum.level1techs.com/t/freetoken-an-llm-engine-to-max-the-bandwidth-of-all-the-things/254396)] is plain offload, a different thing from the CMP unlock.
- **[sybil-solutions/dsv41-flash-offload](https://github.com/sybil-solutions/dsv41-flash-offload)**:
  - DeepSeek-V4.1-Flash as EXL3 3.0 bpw on one 24 GB RTX 3090, plus DDR4 and NVMe.
  - Components: vLLM + exllamav3, staged-DMA prefill, an AVX2 CPU expert tier, an elastic VRAM expert cache, Engram on disk.
  - 18.5 tok/s, Linux [Q, [Sybil page](https://local.sybilsolutions.ai/gpu/rtx-3090-24gb/deepseek-v4.1-flash.vllm.256k/)].
- **KTransformers:** CPU/GPU hybrid kernels (AMX / AVX-512) for MoE experts. I did not re-read it today.
  - Third-party claims for it conflict, e.g. 12–18 tok/s for R1 671B against its own table's 0.85–1.4 [Q, [cyberpulstech](https://cyberpulstech.com/ktransformers-rtx-4090-deepseek-moe-cpu-offloading-2026/)].
  - Treat it as a parts bin (CPU expert kernels), not a measuring stick, until measured here.

### 2d. Who is right about GLM routing: Strata-GLM's "near-flat" or our 87–94% adaptive hits?

What each side measured:

| Measurement | Strata-GLM [Q, [blog](https://indrasmirror.au/blog-strata-glm-320b-4090)] | Ours (`serve/packs/glm/route_profile.json`) |
|---|---|---|
| Tokens | 512 | 1,272 ranking + 529 held-out, decode only, 42 layers [M2-era data, `13_GLM_30.md`] |
| Busiest 10% of experts take | **18%** of routes | **54%** in-sample (mean over 42 layers, range 37–78%), recomputed today from the saved counts [A]. 46% when ranked on set A and **scored on held-out set B** [`13_GLM_30.md`] |
| Frequency-ranked cache hit | "about 10%" | 45.7% at 10% capacity; 60.9% at 20% (static, held-out) |
| Consecutive tokens share | "less than one expert in eight beyond chance" | **2.08 of 8**, against **0.22** for random routing: 1.86 beyond chance, 9.4× random |
| Adaptive LRU, seeded | not reported | 87.1% / 91.4% / 94.0% at 20 / 30 / 40% capacity, held-out |

**Verdict: on decode tokens, routing is skewed and strongly local, and our larger, held-out measurement says so.**

- **Noise can't explain 54%.** If routing were truly flat, 10,176 routes per layer over 288 experts is about 35 per expert, and noise alone would give the busiest 10% only about 13–15% of routes [A, Poisson]. We see 54%.
- **Three likely reasons Strata-GLM saw "flat":**
  - their 512 tokens include a 12.7K-token prompt turn, and prompt tokens are far more varied than decode tokens;
  - they ran a different build (Maya-S-v2, REAP-pruned, with an abliteration LoRA);
  - their tier mixes RAM and VRAM residency.
- **What does hold from their side:** a **static, global** ranking is much flatter than an adaptive one. That is why FAIE must cache adaptively per conversation, as Maya's live census does.
- **Maya backs this up:** it beats llama.cpp here (21.95 / 21.50 vs 13.79 / 14.57 tok/s [M2, `15_`]), and a census-seeded cache can only win if locality exists.
- **The decisive check, Inshallah next:** run our adaptive replay on a long-prompt agent turn (their workload), and their statistic on our logs (done above, 54%).

---

## 3. The honest physics of "8 GB serving 64 GB"

The root, from `13_GLM_30.md`:

> tok/s ≈ 1 / (F + bytes read from RAM ÷ RAM bandwidth), when GPU work overlaps CPU work.

Constants on this box:
- RAM: 51 GB/s [M2].
- CPU expert kernel: 46 GB/s [M2].
- VRAM: 1,792 GB/s per 5090 (spec) [Q].
- F: about 27 ms for llama.cpp [M2]; 5.4 ms for FN on Flash-Next [M2].

Three different things get called "unlocking more VRAM". Only the first is what he saw:

| What | Where the bytes live | Bandwidth a token sees | Verdict |
|---|---|---|---|
| **CMP 170HX unlock** | Real HBM2e on the card | 1.3–1.6 TB/s for experts held there [Q]; only activations cross PCIe | Real VRAM-class memory, but it can't be refilled at speed: the link is 0.85 GB/s, so 64 GB takes 75 s to load [A] |
| UMA / GTT / "shared GPU memory" (Windows shared memory, AMD GTT, Strix Halo) | System RAM | RAM speed: 51 GB/s here | No gain over the CPU computing in place; it only renames RAM |
| Offload (llama.cpp `--cpu-moe`, FreeToken `offload`) | RAM, copied over PCIe when needed | PCIe: Gen5 x8 = 31.5 GB/s per direction theoretical [A], below RAM speed | Slower than computing on the CPU in place. Maya's 0.75 PCIe share was its slowest setting [M2, `15_`] |

**What a CMP helper buys in our root (arithmetic only):**
- **Its experts count at VRAM speed.** It reads HBM at about 0.72× a 5090 (1.3 vs 1.8 TB/s).
- **Its cost is latency, not bandwidth.** Each layer sends the hidden state out and gets one vector back: about 20 KB each way at fp32 for DeepSeek V4.1 (hidden 5,120) [A]. Over Gen1 x4 (0.85 GB/s) that is about 24 µs per transfer plus latency, roughly **2–3 ms per token for 40 layers** [A]. Gen2 x4 roughly halves it.
- **GLM Q3_K_M today:**
  - 64 GB holds about 5,380 more 11.9 MB experts, 44% of all 12,096 [A]. Capacity goes from 36% to about 80%.
  - The CPU's share falls from about 6 ms (at 93% hits) toward about 1–2 ms. The link adds 2–3 ms back.
  - **Net: 0–4 ms per token.** Not worth it while F is 27–45 ms.
- **DeepSeek V4.1 IQ2_XXS (138 GB backbone):** 55 GB on the 5090s plus 64 GB on a CMP holds about 90% of the experts [A].
  - Speed would then be set by F + link latency: about 1 / (10 ms + 2.5 ms) ≈ **80 tok/s ceiling, if F reaches 10 ms** [A].
  - That is the only scenario where a CMP is a big win, and it needs F to be small first.
- **On this box the CMP is blocked today:**
  - The unlock is Linux-only; on Windows it stays an 8 GB, 0.4 TFLOPS card.
  - The only free slot is chipset PCIe 4.0 x4, and it drops to x2 if the chipset Gen4 M.2 is used [Q, [TechPowerUp review](https://techpowerup.com/review/asrock-x870e-taichi)].
  - That slot very likely sits under GPU1's cooler, so the card would need a riser and an open mount (inferred, not checked by eye).
  - The PSU is unknown. 2×575 W + 250 W + about 200 W CPU is roughly 1.6–1.7 kW [A].

---

## 4. Models: what each costs per token, and whether it fits here

Fast memory here:
- 125.6 GiB RAM [R] + 64 GiB VRAM [R].
- About **170 GiB usable** after the OS, KV and buffers [A].

| Model | Size / active (source) | Bytes per token (routed experts) | Fits 64 GB VRAM + 125 GB RAM? | Physically possible tok/s here | Best existing engine | What FAIE adapts |
|---|---|---|---|---|---|---|
| **GLM-5.3-Flash** Q3_K_M (served now) | 320B / 18B [Q, [llamaperf](https://llamaperf.com/gpu/cmp-170hx-64gb)]; AA v5 **28** [Q, [AA](https://artificialanalysis.ai/models/glm-5-3-flash)] | 4.01 GB + ~4 GB shared [M2, `13_`] | Yes, 152.7 GB | Measured: Maya **21.95 / 21.50** [M2]. Ceiling at 93% hits: 30+ before MTP [A, `13_`] | Maya (on disk) | Census + `PROMOTE_MIN`, CPU in place, MTP |
| **DeepSeek-V4.1-Flash-1017** (on G:, complete) | **552B backbone + 196.6B Engram = 763B** [Q, [ISTA card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)]; ~16B active [Q, llamaperf]. AA v5 **32**, the top downloadable open model [Q, [AA leaderboard](https://artificialanalysis.ai/leaderboards/models)] | Native FP4: **4.51 GB**. IQ2_XXS (2.00 bpw): **~2.1 GB**. Non-expert weights add ~7.1B params read per token from VRAM [A, from `config.json`] | Native 510 GB: **no**. IQ2_XXS backbone **138.24 GB: yes**, with ~30 GiB to spare. Engram 110.6 GB on SSD, one row per token [Q] | llama.cpp-style whole-layer placement: ~16 expert layers on GPU → **~18 tok/s** plain [A]. Adaptive cache: **35–50 tok/s at h = 0.6–0.8** with F = 10 ms [A]; h for V4.1 not yet measured | llama.cpp b11960 (installed; V4.1 needs b11870+ [Q]); Xolotl; FreeToken; Strata upstream | DSpark (3 MTP layers, block 5 [R]); Engram as an SSD-row tier; exclusive residency; layer-ahead prefetch |
| DeepSeek-V4-Flash-0731 | **284B** / 13B [Q, llamaperf] (HF count 304.2B [Q]); not on disk | ~1.5–2 GB at 2–3 bpw [A] | Yes, easily (Q2 is 80.8 GiB [Q, Xolotl]) | Higher than V4.1, but the model is older and weaker | Xolotl 23.3–24.0 on a 4090 [Q] | Same as V4.1 |
| **Kimi K3** | **2.8T / 104B**, 93 layers (69 KDA + 24 gated MLA), 896 experts top-16 + 2 shared, native MXFP4, 1M context [Q, [model card](https://huggingface.co/moonshotai/Kimi-K3)]; ~1.45 TB [Q, ro99] | Native: **~55 GB**. 2-bit: ~30 GB [A] | **No.** About 0.8 TB at 2 bits, against 170 GiB fast memory and 299 GB free on E: | ~0.5–1.5 tok/s from NVMe even with 80% cache hits [A]. ro99 measured 38.6 s/step [Q] | ro99/strata (exact); llama.cpp has K3 since 2026-08-15 [Q, [geotoolbox](https://geotoolbox.ai/blog/how-to-run-kimi-k3-locally)] | KDA kernels, which FAIE-GLM is already writing (KDA in GLM) |
| Kimi K2.6 / K2.7-Code | 1.03T (HF count) [Q, [HF](https://hf.co/moonshotai/Kimi-K2.6)], K2.5 architecture | ~9–17 GB [A, assuming ~32B active as in the K2 family; not checked for K2.6] | No: ~0.58 TB at INT4, ~290 GB at 2 bits [A] | ~2–6 tok/s, SSD-bound [A] | llama.cpp | none now |
| **Kimi K3.1 Pro** | AA v5 **46**, the top open-weights score, **weights not released** [Q, [AA v5](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5)] | n/a | n/a | n/a | n/a | Watch for release (section 9) |

**"Flash Super 56 intelligence brain":**
- No model by that name exists in any source I searched.
- AA re-based its index on 2026-10-28 (v5, mostly private data). Open-weights scores dropped sharply on the new scale.
  - On v5, the best **downloadable** models are DeepSeek V4.1 Flash 1017 (max) and GLM-5.3 (max) at **32**.
  - On the old v4.x scale, Kimi K2.6 stood at **54** [Q, [AA DeepSeek V4 article](https://artificialanalysis.ai/articles/deepseek-is-back-among-the-leading-open-weights-models-with-v4-pro-and-v4-flash)].
- So "56" is very likely an **old-scale** number, either a Kimi-class model (1T+, can't run fast here) or Muse Wonder 56 (closed, per memory).
- **The highest-scoring brain that this box can physically run fast is DeepSeek-V4.1-Flash-1017, and its full checkpoint is already on G:.**

Correction to the brief: **V4.1 Flash is not 284B.** 284B is V4 Flash (0731). V4.1 Flash has a 552B backbone plus 196.6B of Engram tables. Its config, read today, has 40 layers, 384 routed experts top-6, 1 shared expert, expert width 2,304, hidden 5,120, FP4 experts with ue8m0 scales per 32, and 3 DSpark layers [R].

### 4a. Placement for DeepSeek V4.1 on this box (arithmetic)

**Backbone, IQ2_XXS, 138.24 GB** [Q]:
- About 133 GB of it is routed experts, about 3.3 GB per layer [A].
- **VRAM:** about 55 GB after the non-expert weights, KV and buffers. That is about 40% of the experts [A].
- **RAM:** the rest, about 80 GB, in the file cache.
- **The overlap with GLM's 140 GB file-cache trap is gone.** `13_GLM_30.md` found the built-in cache overflowing the ~105 GB file cache; this backbone leaves about 30 GiB of slack [A].

**Engram (110.60 GB, IQ4_NL)** [Q]:
- Read sparsely, one row per token [Q], so it can live on G: (USB) without costing speed. I have not measured USB latency.
- Alternatively, convert it locally from the G: checkpoint and skip that part of the download. This needs ISTA's `convert_ds41_upstream.py` or llama.cpp's converter. Both are untested here.

**E: space binds:**
- E: has 299 GB free [R].
- The backbone (138.24 GB) plus the vision projector (0.97 GB) fits. The Engram file as well would leave only about 50 GB.
- Keep Engram on G: and the backbone on E:.

---

## 5. Our NVIDIA stack: what can be tuned, safely and reversibly

**Driver or kernel modification on Windows is drastic and is not proposed without Ahmad's OK.**

| # | Lever | State today | Expected gain | Risk and how to undo |
|---|---|---|---|---|
| 1 | **Page file ≥ 72 GB** | 52,991 MB, auto, on C: [R] | Maya's pinned tier grows by the ~6 GB the commit limit now cuts off. Those experts stop coming from SSD [M2-era finding, `15_`] | Low. Reboot. C: keeps ~48 GB free [A]. **Ahmad** |
| 2 | **Lock Pages in Memory** (`SeLockMemoryPrivilege`) | Not granted [R] | 2 MB large pages for the CPU expert arena: fewer TLB misses, and the arena can't be trimmed. Gain unmeasured (guess: low single-digit %) | Security-policy change (`secpol`), logoff needed, reversible. **Ahmad** |
| 3 | `PrefetchVirtualMemory` from inside the engine | Not done | Removes the slow first fresh prompt (5.4 tok/s, then 11–13) [M2, `13_`] | None (code) |
| 4 | `cudaHostRegister` on mapped GGUF ranges | Strata caps it at 8 GiB under WDDM [R, `SECOND_GPU.md`] | Matters only for PCIe-copy paths; CPU compute in place beats copying here [M2, `15_`] | Pins RAM. Ties to lever 1 |
| 5 | **Slot 2 link speed**: GPU1 trains at Gen4 x8 max while GPU0 is at Gen5 x8; both on CPU root ports [R] | Gen4 x8 = 15.75 GB/s per direction [A] | 2× on GPU1's host copies (expert refresh, prefill). Small for decode | BIOS "PCIE2 link speed" Auto/Gen5. Reversible. Measure H2D twice before and after |
| 6 | HAGS | On (HwSchMode = 2) [R] | Unknown, ± a few %. One A/B worth running once | Registry or Settings, reboot, reversible |
| 7 | WDDM → TCC / MCDM | WDDM [R] | **Not available on GeForce.** TCC and MCDM are datacenter/pro features. CUDA graphs (FN) already hide most launch cost | n/a |
| 8 | P2P between the 5090s | **GNS**, not supported on Windows GeForce [R] | ~0 for decode: HopSync already hands off in 2.78 / 2.75 µs [M2, README]. Matters for tensor parallel and prefill | tinygrad's patched open kernel modules enable P2P on 4090/5090 **only under Linux**, with ReBAR and the IOMMU off. Drastic (dual boot). **Ahmad** |
| 9 | **RAM speed**, the denominator | 4×32 GB at 4800, 2 per channel [R]; 51 GB/s [M2] | EXPO 5200–5600 on 4 DIMMs: +8–17% theoretical [A], needs a stability test. 2×64 GB DDR5-6000: 96 GB/s theoretical, about +25% at the same efficiency [A] | BIOS (reversible), or a purchase. **Ahmad** |
| 10 | GPU power limits (`nvidia-smi -pl`) | 575 W each [R] | Decode is bandwidth-bound, so ~400–450 W probably costs little tok/s and saves J/token. Unmeasured | Reversible at once. Measure twice |
| 11 | DirectStorage (NVMe → VRAM) | Not used | Faster loads from E: (Gen5); a cleaner SSD tier for Kimi-class models | Code only |
| 12 | **Third "helper" card** | Free slot: chipset PCIe 4.0 x4 (x2 if the Gen4 M.2 is used) [Q]; probably under GPU1; PSU unknown | An activations-only link is fine at x4. Pays only once F < 10 ms (section 3) | Purchase, riser, PSU. **Ahmad**. CMP 170HX also needs Linux |

---

## 6. Levels of consideration (where each part of the gain comes from)

```
1 PHYSICS      B (bytes/token) . W (VRAM 1.8 TB/s | HBM-helper 1.3-1.6 | RAM 51 | NVMe Gen5 | USB) . F (fixed)
     |         tok/s ~ 1/(F + B_ram/51GB/s)   -> pick models with small B; RAM speed is the denominator
2 PLACEMENT    which bytes live where: hot experts of every layer in VRAM (adaptive), cold on CPU in place,
     |         Engram rows on SSD, no duplicates (exclusive residency, Strata DISJOINT, Xolotl)
3 KERNELS      FN tiled GEMV (Q3_K..IQ2/IQ1), AVX-512 cold-expert kernel (46 GB/s), KDA / MLA / DSA / mHC,
     |         helper-side partial-sum reduction (Strata --remote-expert-opt)
4 SCHEDULING   one CUDA graph per step, PDL, HopSync (2.8 us), CPU overlapped with GPU per layer,
     |         prefetch one layer ahead, LRU refresh on a copy stream, bandwidth-calibrated split (FreeToken)
5 MODEL/QUANT  GSQ-RCO non-uniform per-tensor bits (V4.1 IQ2_XXS = 100% task recovery on 3 benchmarks [Q]),
     |         REAP pruning out of hot tiers (Strata-GLM), Q6/Q8 for the dense half
6 SPECULATIVE  the model's own heads: GLM MTP (86.5% accept [M2, 13_]), DeepSeek DSpark (x1.32-1.53 [Q, Xolotl]),
     |         lossless verify only; route bias = opt-in, quality-gated
7 SERVING      :8310 front door, mode law (one big brain at a time), watchdog, fresh-prompt bench x2,
               J/token beside tok/s
```

---

## 7. Ranked plan (nothing below starts without the OK it names)

| # | Step | What it should buy | Needs |
|---|---|---|---|
| 1 | Page file ≥ 72 GB, then reboot | Maya +6 GB pinned tier now. Also a prerequisite for every pinning engine | **Ahmad**, 5 minutes |
| 2 | **Download** `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`, IQ2_XXS shards 1–5 (**138.24 GB**) + `mmproj-…-BF16.gguf` (**0.97 GB**) to E:. Engram: either convert from the G: checkpoint (0 GB) or download `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (**110.60 GB**) to G:. Source: huggingface.co, MIT. Disks checked: no V4.1 GGUF on C/D/E/F/G; only the 475 GiB original on G: [R] | The smartest downloadable model (AA v5 32 vs 28), at about half GLM's expert bytes per token | **Ahmad's OK** (139.2 GB, or 249.8 GB with Engram) |
| 3 | Run V4.1 on the installed llama.cpp b11960 with the GLM recipe: expert layers split across both cards with `-ot`, then MTP/DSpark if exposed. Fresh-prompt bench, two runs. Spot-check Arabic and code | A first real number. Arithmetic says ~18 tok/s plain | Both GPUs, so **coordinate with glm30-engine** (mode switch) |
| 4 | Route profile V4.1: adaptive hit rate at 30–40% capacity, held-out prompts, same method as `13_` | **h**, which decides whether 35–50 tok/s is physically there | Step 3 |
| 5 | Bake-off on V4.1, two runs each, exact routing and route-bias separately: llama.cpp, Xolotl (claims a native Windows build), FreeToken (on disk; native FP4 doesn't fit RAM, so only if it loads the GGUF) | The bar for FAIE-V4.1, like Maya's ~22 for GLM | Clones (small; per the rule, just clone) |
| 6 | FAIE adaptive engine, generalized: GLM first (in progress in `engine\glm`), then V4.1 as a second "pattern". Parts: Maya census, Strata/Xolotl exclusive residency + byte-sized slots, FreeToken's calibrated split, FN kernels + HopSync + graphs, DSpark/MTP, RRSI's tuning loop | GLM toward 30+; V4.1 toward 35–50 [A], each gated lossless | Engine work |
| 7 | BIOS: slot-2 link speed check; EXPO A/B on RAM (stability-tested); power-limit A/B for J/token | Up to 2× GPU1 host copies; +8–17% RAM; lower J/token | **Ahmad** for BIOS |
| 8 | Hardware, only after F < 10 ms is measured: RAM 2×64 GB DDR5-6000 (about +25% denominator); then a helper card (a Linux box with unlocked CMPs, or a third NVIDIA card on the x4 slot) | Section 3: up to ~80 tok/s ceiling for V4.1 [A] | **Ahmad** (purchase / Linux) |

Not recommended:
- **Kimi K3:** about 1 tok/s and a 1.45 TB download.
- **V4-Flash 0731:** older and weaker than the V4.1 already on disk.
- **Any Windows driver patching.**

---

## 8. Open questions for Ahmad

1. The link or channel for the video. That confirms 2b.
2. OK to raise the page file to ≥ 72 GB (step 1).
3. OK for the V4.1 download: 139.2 GB, or 249.8 GB with Engram (step 2).
4. The PSU model, before any third-card thinking.

---

## 9. How to stay ahead of the curve

**Watch daily** (release tags, new result folders, new model repos):

- **Engines:**
  - [Niko1221/Strata](https://github.com/Niko1221/Strata): releases plus `bench/results/COMMUNITY.md`.
  - [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl).
  - [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken) and forks such as [Enigmatic331](https://github.com/Enigmatic331/deepseek4.1-flash-freetoken).
  - [ro99/strata](https://github.com/ro99/strata).
  - Project Maya.
  - [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases): PRs touching `deepseek_v41`, `glm5_next`, `kimi_k3`, `moe-cache`.
  - ik_llama.cpp, exllamav3, vLLM, KTransformers.
- **Models:**
  - HF orgs `deepseek-ai`, `moonshotai` (the K3.1 Pro weights), `zai-org`.
  - Quantizers `ISTA-DASLab`, `unsloth`, `IndrasMirror`, `AtomicChat`.
- **Scores:**
  - [AA leaderboard](https://artificialanalysis.ai/leaderboards/models), open-weights view, v5 scale.
  - [llamaperf](https://llamaperf.com): per-GPU community results, including 5090 and CMP 170HX.
- **Hardware hacks:**
  - [club-170hx](https://github.com/PixelML/club-170hx) and [Consensus-Protocol wiki](https://github.com/Consensus-Protocol/cmp170hx/wiki).
  - The Level1Techs AI forum.
  - r/LocalLLaMA.
- **Papers:** arXiv cs.DC / cs.LG, searching "MoE offload", "expert cache", "speculative decoding", "Engram".

**What a daily scout checks** (it reads only; it never downloads, starts or posts):

1. **New tags or result folders since yesterday.**
   - Pull the claimed tok/s, hardware, model and quant.
   - Flag any claim on comparable hardware (5090-class, 2 GPUs, ~128 GB RAM) that beats our measured number.
2. **New weights from the watched orgs.**
   - Record size, active params, AA score if any, and whether it fits 170 GiB fast memory and our free disk.
3. **Each flagged item becomes a one-line "reproduce?" entry,** with the download size, for Ahmad's yes or no.
4. **Write a dated digest** to `E:\ABU\FAIE2\product\scout\YYYY-MM-DD.md`. It stays local and private.

Turning this into a scheduled task is a standing configuration, so it waits for Ahmad's OK.

---

*Inshallah, the next measured number is DeepSeek-V4.1-Flash-1017 on this box, run twice on fresh prompts, after Ahmad's OK
for the download and once glm30-engine releases the GPUs.*
