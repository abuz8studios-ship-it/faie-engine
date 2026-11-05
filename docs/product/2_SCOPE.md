# 2. SCOPE

**Private. Not for GitHub or any public host.**

## In, and done (2026-10-28)

| Area | What exists | Evidence |
|---|---|---|
| Engine, two GPUs | Flash-Next split by layer (0–25 on GPU0, 26–47 + head on GPU1), CUDA graphs, PDL on every kernel, tiled GEMV for 13 quant formats, fused kernels (1,071 per token) | gates in `flashnext/gates_20261028/` |
| Card-to-card hand-off | kernels write and read pinned host memory directly, no copy engines or driver events; ~3 µs per token both ways | `FN_REPORT_2026-10-28.md` §2 |
| On-device decode loop | GPU0 reads the previous token from GPU1's output itself (`fn_decode`); the host only collects tokens | same, §3 |
| Lossless speculation | prompt lookup + exact-width verify kernels + state snapshots; output identical to plain greedy | §4, `bitcmp_nt_fn.py` |
| Engine, one GPU | experts that do not fit in VRAM read over PCIe, placement learned from routing statistics | `FN_REPORT_2026-10-27.md` |
| Server | OpenAI API (chat, completions, tools, streaming, reasoning split), prefix cache by snapshots, other backends by config | `serve/` |
| Studio | chat, live benchmark, telemetry at `http://127.0.0.1:8310/` | `serve/studio.html` |

## In, next (ranked by what they move)

1. **Many users at once (continuous batching).** Today one request decodes at a time. The forward already takes up
   to 8 tokens; letting those 8 tokens belong to 8 different conversations needs per-sequence positions, KV regions
   and recurrent state in the attention, DeltaNet and n-gram kernels. Measured basis: an 8-token forward costs
   16.6 ms against 5.5 ms for 1, so 8 streams would share about 480 tok/s instead of 180 (an estimate from measured
   forward costs, not a measured serving result).
2. **A draft head for fresh text.** Prompt lookup only helps when the answer repeats its context. Flash-Next ships an
   MTP (multi-token prediction) head that would guess fresh text too; it is not downloaded (needs Ahmad's OK).
3. **Faster kernels per token.** GPU time is 5.4 of 5.42 ms per token. The routed-expert kernels run at about
   0.6 TB/s of the card's 1.8 TB/s; tensor-core decode of the IQ2/IQ3 experts is the largest lever and changes output
   bits, so it needs an explicit decision.
4. **More model families.** Each needs a loader mapping, kernels for its layer types and an oracle gate. Candidates
   by Ahmad's list: GLM, MiniMax, DeepSeek-class MLA models, the Arabic/Quran SUPERBRAIN line.
5. **Self-tuning.** The engine already learns one thing from use: in one-card mode it places the experts it sees used
   most in VRAM (55.7% → 86.8% VRAM hits, 16.7 → 37.6 tok/s, measured 2026-10-27). Next: an autotuner that sweeps
   GEMV launch plans per weight shape and GPU and caches the winners, and speculation statistics kept per user/task.

## Out

- Training or fine-tuning (SUPERBRAIN-1 is its own project).
- Hosting for the public, accounts, billing. The server binds to loopback only and has no authentication.
- Any public release, repository or mirror of this code.
- Patching NVIDIA's Windows kernel driver or turning off driver-signature enforcement to force P2P (see the report:
  it would buy at most ~2 µs per token, and WDDM still sits under it).
