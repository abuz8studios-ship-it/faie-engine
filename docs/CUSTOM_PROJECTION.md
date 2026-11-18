# FAIE projection completion and fusion — 2026-11-16

Checkpoint-compatible projection component added to the original FAIE path.
The full original model runtime is still unfinished. The live primary, its
configuration, weights and original notices were not changed or restarted.

New source: engine/ds41/faie_projection.cu/.py/.dll, build_projection.cmd and
bench/projection_gate.py. Runtime uses FAIE's own preceding numeric/linear
implementation, Python standard library and declared CUDA/MSVC dependencies.
NumPy/Torch and existing FAIE st.py are independent evaluator dependencies only.

## Completed behavior

- Per-32 activation E4M3 quantization/dequantization, with power-of-two scale
  2^ceil(log2(max(amax,1e-4)/448)), finite saturation and nearest-even conversion.
- Explicit propagation of nonfinite activation block scales.
- Quantized E4M3/E2M1 weight dot product followed by nearest-even BF16 output
  rounding, returned as F32 values exactly representing BF16 results.
- Uses the existing bounded persistent linear workspace; no extra device buffers.
- Input width must be divisible by 32; no silent padding or format substitution.

These match the local CPU reference's quantizer/projection contract. They do not
establish an entire attention/MoE layer, model-generation equivalence or quality.

## Verified controls and optimization

The initial three-kernel implementation passed 27 checks twice. Then BF16 output
rounding was fused into the dot-product kernel. The retained initial source and
DLL are isolated under this chat's work/ directory as the comparison control.

The fused version passed **30 checks twice**, including:

- All finite E4M3 encodings and their rounding midpoint/neighbour controls.
- Power-of-two scale boundary neighbours, signed zero, tiny inputs, nonfinite
  block behavior and random inputs over several magnitude ranges.
- BF16 conversion on 327,680 F32 bit patterns: every upper-16-bit encoding with
  five lower-bit boundary choices; finite results bit-exact, NaN class matching.
- Selected real FP8 attention/FP4 expert rows and one complete 1280 x 5120 real
  attention projection with three input vectors.
- Real projection outputs matched the independent CPU FP32/BF16 control exactly
  on these inputs, and matched the unfused FAIE control byte-for-byte, both runs.

The dot-product acceptance remains the prespecified FP32 accumulation interval
around an independent FP64 dot, followed by BF16 rounding. This is necessary
because different valid FP32 reduction orders can cross a BF16 rounding boundary;
observed exact agreement on these inputs is not universal bit-identity proof.

Projection launch count is reduced from three to two (activation quantization +
fused dot/output rounding), removing the separate output-rounding pass. This is
a structural implementation improvement, not a measured inference-speed or
energy gain. Shared background model traffic was active; no timing claim made.

The complete real matrix case retains 6,835,200 bytes of explicit device buffers
and avoids a 26,214,400-byte expanded F32 weight matrix. CUDA context/host/runtime
overhead is additional. No whole-model memory/compression result is claimed.

## Evidence and next gate

Current outputs: projection_gate_1.json and projection_gate_2.json (initial),
projection_fused_1.json and projection_fused_2.json (fused vs CPU and initial).
Native/module/DLL/evaluator/control hashes are retained in the receipts.

From E:\ABU\FAIE2:

```powershell
cmd /c engine\ds41\build_projection.cmd
python bench/projection_gate.py --module engine/ds41/faie_projection.py --dll engine/ds41/faie_projection.dll --master G:\Models\DeepSeek-V4.1-Flash-1017 --out NEW_RECEIPT.json
```

The optional --control-dll argument accepts the retained isolated unfused FAIE
control. It is not required to run the independent CPU controls.

Next: original RMS normalization and four-stream hyper-connection operations,
tested with actual checkpoint parameters and independent CPU math, then assembly
of a complete model-specific block. Arabic learned root/pattern/sense structure
still requires its separate training/quality gates. No global-best claim is made.
