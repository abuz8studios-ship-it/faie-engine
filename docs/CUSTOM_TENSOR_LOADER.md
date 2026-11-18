# FAIE improvement cycle: original bounded tensor loader

2026-11-16. Component gate passed; full independently implemented FAIE model runtime
and Arabic-first trained architecture remain unfinished. No live service switch.

## Result

Added engine/ds41/faie_tensor_store.py within the existing FAIE project. Its
production path uses Python's standard library and the newly authored FAIE CUDA
numeric decoder. No Torch, NumPy, safetensors library or imported inference engine
implementation is required by the new loader. The evaluator uses NumPy/Torch as
independent controls. Platform/model dependencies remain declared.

The path now runs checkpoint index -> checked shard header -> bounded selected
rows -> original-row scale lookup -> FAIE numeric decoder -> host float32 output.
This is a loader component, not full model execution or a resident GPU tensor graph.

The numerical interface handles BF16/F16/F32 and E4M3/E8M0, plus explicitly marked
packed E2M1 weights in I8 storage. Plain integer storage is never silently treated
as FP4. Tile scaling and row scaling remain explicit. Arbitrary/repeated row order
and crossings of 32-row scale-tile boundaries are checked against an independent
reader and CPU dtype conversions.

## Constraint and improvement

Start with bounded correctness, then reduce repeated file reads without caching
whole weights. The initial new loader reread every selected duplicate row. The
refined version reuses duplicates within that call and combines adjacent selected
rows into contiguous reads. It preserves the requested output order.

For the same five real-weight sample cases, both versions passed twice:

| Measurement | Initial loader | Refined loader |
|---|---:|---:|
| Returned payload bytes | 676,792 | 676,792 |
| File payload bytes requested | 676,792 | 459,568 |
| Bytes reused within calls | 0 | 217,224 |
| Decoded values match external controls | Yes, twice | Yes, twice |

**32.0961% fewer payload bytes requested** on this workload. This counts application
file reads, not physical SSD traffic; OS caching is separate. No wall-time,
whole-model decode speed, energy, context capacity or intelligence gain is claimed.
Header reads are excluded from the payload comparison and remain separately recorded.

The installed checkpoint index has 48 shard paths. Constructing the new loader
opens zero shard headers; the five sample cases opened five headers in total,
with a two-entry cache. That is lazy discovery, not an audit of all unused shards.

## Resource and failure behavior

Defaults: 16 MiB header, 32 MiB index, 8 MiB requested tensor bytes per read,
16 MiB decoded output per call, 65,536 selected rows, two cached headers.
These limits bound specified buffers/cache count, **not total Python process RSS**.
Python metadata, temporary copies, CUDA context and runtime overhead are additional.

Rejects duplicate JSON keys, invalid shapes/offsets, overlapping/unindexed data,
checkpoint path traversal, mismatched index/header entries, out-of-range rows,
oversized requests and changed shard identity. File identity includes size/mtime
and filesystem identifiers; it is not a cryptographic authenticity guarantee or
an OS security sandbox. Source files are opened read-only.

## Verification

- 20 CPU correctness/failure checks passed twice after read optimization.
- Five real checkpoint cases passed twice after optimization: BF16, F32,
  tiled E4M3, row-scaled Engram E4M3 and packed E2M1.
- Decoded floats match independent controls bit-for-bit for non-NaN values,
  including signed zero; NaN classification matches.
- Real output-budget rejection happens before any tensor payload read.
- The evaluator's expected values do not call the new decoder or loader.
- Weights, active primary, stable champion binaries, license notices and agent
  defaults were not changed; no model inference was run for this gate.

Evidence in this Codex output directory: loader_cpu_optimized_1.txt,
loader_cpu_optimized_2.txt, loader_real_optimized_1.json,
loader_real_optimized_2.json. Initial controls: loader_real_1.json and
loader_real_2.json. Exact source/binary hashes are in the receipts.

## Use and next gate

From E:\ABU\FAIE2:

```powershell
python tests/test_tensor_store.py
python bench/tensor_loader_gate.py --source engine/ds41/faie_tensor_store.py --master G:\Models\DeepSeek-V4.1-Flash-1017 --dll engine/ds41/faie_format_decode.dll --out NEW_RECEIPT.json
```

Library use: import TensorStore and CudaDecoder from engine/ds41/faie_tensor_store.py;
call decode_rows(name, row_ids, decoder), with quantization='fp4-e2m1' explicitly
for packed FP4. Returned values are host F32; the current small correctness ABI
allocates/transfers per CUDA call. Do not call it a high-performance GEMM path.

Next native gate: independently implement quantized linear operations with bounded
device buffers, verify them against CPU arithmetic, then progress through actual
DeepSeek architecture operations and layer/sequence gates. The Arabic learned
root/pattern/sense architecture track remains in docs/IMPLEMENTATION_POLICY.md;
this loader neither trains that representation nor substitutes for its quality gate.

No user action, credential, spending, download, deletion, commit or push is needed
for the next local engineering step.
