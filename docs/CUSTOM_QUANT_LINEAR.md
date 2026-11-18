# FAIE original quantized linear operations — 2026-11-16

Component gate passed. The full independently implemented model runtime and
Arabic-first learned architecture remain unfinished; the active primary was not
changed, renamed or restarted.

## Delivered

New files within the existing E:\ABU\FAIE2 project:

- engine/ds41/faie_quant_linear.cu/.dll: newly authored E4M3/packed-E2M1 dot-product
  kernels, E8M0 row/tile scaling and bounded persistent CUDA workspace.
- engine/ds41/faie_quant_linear.py: standard-library adapter with explicit
  ownership, upload/run/close, a lock, failed-upload protection and loader linkage.
- engine/ds41/build_linear.cmd: source build using installed CUDA/MSVC. It includes
  the existing independently authored faie_format_decode.cu from the same folder.
- bench/quant_linear_gate.py: independent CPU arithmetic evaluator and native
  admission/concurrency/resource/reuse checks.
- docs/CUSTOM_QUANT_LINEAR.md: this report with commands and limitations.

No copied competitor kernels/tables or BLAS implementation are used in the new
operation. CUDA and MSVC are declared platform dependencies; the Python runtime
uses the standard library. NumPy/Torch and the existing independent st.py reader
are evaluator dependencies, not inference-runtime dependencies of this component.
This is a targeted authorship record, not a whole-repository originality audit.

## Operation contract

Upload a row-major quantized matrix once; compute W*x for one to eight F32 vectors
per call. Outputs are vector-major F32 on the host. The kernel decodes each weight
into the dot product without allocating an expanded F32 weight matrix. Native
weights, scales, input/output buffers and an owned CUDA stream persist until close.
No GPU reset or device-wide synchronization is used.

The workspace admits at most 8 MiB of unexpanded weight capacity and 16 MiB total
explicit device buffers. Four native buffer allocations occur during create;
upload/run allocate no device buffers. CUDA context/runtime overhead and host
buffers are additional. The largest gated workspace was 6,835,200 bytes.

The native ABI rejects malformed dimensions, byte lengths and scale geometry;
an invalid upload invalidates the prior upload. Python validates before staging
buffers and prevents use after close. Each workspace serializes calls. Closing
another workspace leaves it usable. Native handle users must honor the documented
lifetime contract; this is not an OS security sandbox.

## Verification

**74 checks passed in each of two final runs.** They include:

- E4M3 and packed E2M1, unscaled/row-scaled/tile-scaled where admitted, partial
  tile/block edges, wide cancellation, zero vectors, NaN propagation, 1–8 vectors.
- Wrong capacities, shapes, byte lengths, absent upload, invalid scale geometry,
  bad input type/count, failed-upload invalidation and use after close.
- Repeated identical calls, fixed buffer byte counts, concurrent adapter calls
  preserving request identity and independence of separate workspaces.
- Real selected attention, Engram and expert rows, including arbitrary/repeated
  row IDs and crossings of 32-row scale tile boundaries.
- One complete real attention projection: layers.2.attn.wq_a.weight,
  shape 1280 x 5120, three input vectors, both runs.

CPU expectations independently read the checkpoint and use Torch CPU dtype
conversion/fixed mathematical E2M1 levels, followed by NumPy FP64 dot products.
They do not call the new FAIE loader/decoder/kernel to produce expected values.

The decoder was bit-exact, but this **dot product is a finite-precision numerical
check, not a bit-identity claim**. It uses explicit rounded F32 multiply/add and a
fixed reduction tree. The prespecified acceptance bound is:

```
n = 2 * ceil(K / 256) + 10
u = 2^-24
gamma = n*u / (1 - n*u)
tolerance = max(1e-6, 2*gamma*sum(abs(w*x)) + eps32*abs(FP64 reference))
```

NaN/Inf classification is checked separately. The largest observed error used
5.87% of that bound. Full real projection max absolute error was
7.16257627431105e-7. The largest absolute error anywhere was 0.002798754619107058
on a synthetic wide/large-valued input; it remained within the same bound.

## Memory result and limits

The complete 1280 x 5120 projection would require 26,214,400 bytes for an expanded
F32 weight matrix. The fused path does not allocate that matrix; its explicit
reusable device buffers total 6,835,200 bytes for the tested three-vector capacity,
including quantized weight capacity, scales, inputs and outputs.

This comparison does not include platform overhead and is not a whole-model
memory/compression measurement. There is no controlled throughput/energy result.
Background inference was active on the shared GPUs, so no timing comparison was
attempted. The actual application payload I/O improvements remain documented
separately in CUSTOM_TENSOR_LOADER.md.

This operation does **not** yet implement the checkpoint's FP8 activation
quantization, BF16 output rounding, bias, full model attention/MoE/Engram blocks,
KV/cache state, or end-to-end generation. Computing a real stored matrix product
does not establish a complete model layer or model quality equivalence.
Arabic root/pattern/sense training remains a separate required architecture track.

## Commands

From the project:

```powershell
cmd /c engine\ds41\build_linear.cmd
python bench/quant_linear_gate.py --module engine/ds41/faie_quant_linear.py --dll engine/ds41/faie_quant_linear.dll --master G:\Models\DeepSeek-V4.1-Flash-1017 --out NEW_RECEIPT.json
```

Python use:

```python
from array import array
from faie_tensor_store import TensorStore
from faie_quant_linear import QuantizedLinear

store = TensorStore(r"G:\Models\DeepSeek-V4.1-Flash-1017")
with QuantizedLinear(5, 5120, max_vectors=1, device=1) as operation:
    operation.load_rows(store, "layers.2.attn.wq_a.weight", [34, 0, 31, 32, 34])
    result = operation.run(array("f", [1.0]) * 5120)
```

Import with engine/ds41 on the Python module path. Explicitly pass
quantization='fp4-e2m1' for packed FP4 weights. No serving config is changed.

Evidence: linear_final_gate_1.json and linear_final_gate_2.json in the current
Codex outputs. Earlier pre-cleanup/full-matrix gates remain as linear_gate_1.json
and linear_gate_2.json. Exact module/native source/DLL hashes are recorded.

Next gate: implement checkpoint-compatible activation quantization and output
rounding, then validate complete projection behavior before moving to model
architecture blocks. No human action is needed for that local step.
