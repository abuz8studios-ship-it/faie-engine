# engine/ds41: FAIE-DS41, DeepSeek-V4.1-Flash-1017 on FAIE (started 2026-11-03)
Private. Never post. Built from the master on G: (never downloaded, never written). No other engine runs: the master's
`inference/*.py`, exllamav3 and Maya's `src/ds4` were studied for the architecture and the EXL3 format, never run.

| file | what | gate (2026-11-03) |
|---|---|---|
| `st.py` | FAIE's safetensors reader: headers of the 48 shards, raw bytes, exact dequant (FP8 E4M3 x E8M0 32x32, FP4 E2M1 packed I8 x E8M0 per 32, BF16), single-row reads for Engram | used by every gate below |
| `ds41_config.py` | the config as FAIE reads it + every tensor shape/dtype it implies | tensor map |
| `tensor_map.py` -> `tensor_map.json`, `TENSOR_MAP_2026-11-03.md` | every tensor: role, layer, dtype, shape, bytes, shard, offset | **95,819 / 95,819 expected tensors present, 0 shape/dtype mismatches, 0 unexpected, 0 missing** (+266 vision tensors, not checked) |
| `ds41_ref.py` | FAIE-DS41 reference forward (CPU, fp32 + simulated FP8/FP4 activation quantization): hyper-connections + Sinkhorn, Engram hashing + rows from disk, sliding-window + compressed sparse attention with the two-level indexer and shared KV/index sources, sqrtsoftplus router, FP4 routed + FP8 shared experts, head | Engram layout: compressed vocab = 99,092 (config) and the prime buckets sum to exactly the table rows of both layers (384,006,168 / 384,016,682). First token: `runs/first_token_20261103.txt` |
| `exl3q.py`, `test_exl3q.py` | FAIE's quantizer for the published EXL3 recipe: random signs + Hadamard-128 both sides, per-output scales with a searched global factor, tail-biting 16-bit trellis (Viterbi, two passes, exact ring closure), codebooks 0/1/2 bit-exact to the published decoder, LDLQ Hessian feedback, packed in the decoder's tile/bit order | 4/4 PASS: format round trip; Gaussian rel. MSE K=2/3/4: 0.0716/0.0184/0.0047 (cb 2; the trellis-coding literature's ~0.069-0.071 at 2 bits); LDLQ proxy 0.0368 vs 0.0692 plain; real V4.1 expert slice K=2/3/4: 0.0720/0.0185/0.0048 |
| `engram_io_probe.py` | random-row read latency of the Engram tables on G: | see MISSION_LOG |

## Measured facts that change the plan
- **G: is not NVMe.** It is disk 4, `Insignia NS-PACS2B25`, on **USB** (1 TB). The residency study assumed NVMe at ~7 GB/s
  for cold experts and Engram. Sequential reads seen during the reference run: ~37 MB/s while two readers competed.
  The Engram tables (188.8 GiB) and any NVMe-tier experts must move to the internal NVMe before speed work
  (E: Samsung 9100 PRO 2 TB has 228 GB free; F: is the 5 TB USB HDD and is worse). That is a 189-475 GB copy:
  Ahmad's call (disk space), not done.
- The CPU reference is the oracle, not the serving path: it re-reads weights from G: on every forward.

## Next (in order)
1. GPU path, reusing FAIE-GLM's pieces: row interface (n rows a forward, CUDA graph per row count), expert slots + CPU
   lane for cold experts (FP4 or EXL3 slots), `faie_core.cuh` GEMV for FP8 (new: E4M3 x E8M0 32x32 tile decode) and
   FP4 (E2M1 x E8M0 per 32). New kernels: hc_mixes + Sinkhorn (GLM's mHC kernels are 4-wide too), Engram gather +
   gate, window/compressed sparse attention with sink, indexer top-k (only every 4th-6th layer runs it).
   Gate: per-layer dumps vs `ds41_ref.py` (the GLM `compare_dumps.py` pattern), then greedy chains.
2. Route profile from the reference/GPU path -> hit-rate vs capacity -> tier sizes.
3. Calibration Hessians from the GPU forward -> `exl3q.py` on the GPU (one CUDA Viterbi kernel; CPU is ~3-9 s per
   65k weights, the 46 G expert weights need the GPU) -> pack to F:/E: (not G:).
