# FAIE expert arithmetic checkpoint — 2026-11-16

Original CUDA expert activation and down-projection primitives passed 31 checks
twice. These are components of the planned native FFN/MoE, not complete MoE or
model inference. No competitor implementation was copied into this code.

The activation primitive applies clipped SwiGLU, optional per-token routing
weight, then BF16 rounding in the required order. Its dedicated reusable device
workspace holds two activation arrays and routing weights, rather than unused
matrix storage. At width 2,304 and three tokens, explicit device bytes decreased
from 5,529,600 in the first measured implementation to 55,308: about 99% less for
this helper. This excludes CUDA context and host memory; it is not whole-model
compression or a speed/energy result. Capacity is bounded to 8,192 columns and
eight vectors.

The down-projection quantizes activations in groups of 32 with the existing
original FAIE arithmetic, then returns F32 dot products without a premature
BF16 store. Independent CPU checks cover selected real routed FP4 and shared
FP8 expert rows, with maximum absolute differences of zero and 3.2783e-7 from
FP64 references on the recorded fixtures. All 15 outputs in each fixture would
change under the rejected early-BF16 alternative. Those are small row samples,
not complete expert outputs or a routing-quality result.

The gate includes clipping/routing controls, deterministic repeat outputs,
fixed buffer accounting, admission errors, native invalid shape/count/limit
checks and closed-workspace behavior. NVIDIA Compute Sanitizer reported zero
memory errors and zero race hazards for isolated attention and expert workloads.
The expert smoke includes a partial final CUDA block (73 columns, three tokens).
These small workloads do not establish memory safety for every possible shape.
An earlier sandboxed attention sanitizer launch could not attach and was
cancelled; the successful authorized isolated run is attention_memcheck_2.txt.

Evidence: expert_ops_final_{1,2}.json, expert_memcheck_1.txt,
expert_racecheck_1.txt, attention_memcheck_2.txt and attention_racecheck_1.txt.
The initial expert_ops_gate_1.json describes the larger pre-optimization helper
and is superseded by the two final gate receipts for the current source.

Runtime dependencies remain declared: original FAIE components, Python standard
library, CUDA and MSVC runtimes. NumPy/Torch and the existing independent CPU
reader are evaluation dependencies only. Existing platform/model terms and
third-party notices have not been removed. The live health endpoint responded
status=ok after testing; no runtime, weights, service configuration or primary
engine was switched, restarted or renamed.

Next concrete work: independently implement BF16 router matmul (without
activation quantization or BF16 output), softplus/sqrt scores, top-six selection,
correct routing weights, streamed expert scheduling and F32 accumulation. Then
gate FFN on identical inputs and the whole first layer against the independent
CPU forward. Attention BF16 differences may affect route selection; do not
assume those component tolerances imply identical generated tokens.

Compressed attention, Engram, persistent KV cache, full generation, Arabic-first
root/pattern/sense training, 128K outputs, long-run bounded memory and matched
competitor quality/speed/energy evaluation remain incomplete. No universal or
world-leading performance claim is supported by these component results.
