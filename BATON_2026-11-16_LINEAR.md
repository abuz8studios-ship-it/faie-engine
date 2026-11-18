# FAIE original linear continuation — 2026-11-16

Controlling requirement: BATON_2026-11-16_ORIGINAL.md and docs/IMPLEMENTATION_POLICY.md.
User wants independently implemented FAIE, Arabic-first learned root/pattern/sense
architecture and measured improvement, without copying competing engine source.
Retain notices/platform/model dependencies for existing borrowed components.

New gated component: engine/ds41/faie_quant_linear.cu/.dll/.py with build_linear.cmd.
Native fused quantized matrix-vector operations; weights/scales/x/y buffers persist
until close. Runtime uses our numeric functions + CUDA/MSVC + Python standardlib;
NumPy/Torch only in evaluator. No whole-model serving switch.

74 final checks passed twice. Complete real1280x5120 projection,3 input vectors,
max abs error7.162576e-7 vs CPU FP64 dot, within declared FP32 error bound. Explicit
workspace6835200 bytes, no26214400-byte expanded F32 matrix. Not a model speed,
energy, intelligence or exact full-layer result. Commands/evidence/limits:
docs/CUSTOM_QUANT_LINEAR.md; this Codex output FAIE_LINEAR_ITERATION.md.

NEXT EXACT GATE: independently implement checkpoint-compatible FP8 activation
quantization (per32 scale from published/model spec) and BF16 output rounding;
verify complete projection behavior against an external CPU oracle twice. Then
proceed through real model-specific blocks, layer dumps, sequences and task gates.
Keep the Arabic learned-representation track: normalization token savings and this
CUDA math component are not semantic learning or universal model compression.

Recheck primary :8315/door :8310 health, GPU holders, watchdog and dirty Git state.
Current primary remains imported-core DeepSeek; preserve it until a full FAIE
replacement passes. No restart/model changes, download/deletion, paid API,
outward messages, notices removal, commit/push in this cycle. Announce/own any
future unavoidable GPU-exclusive window and restore the selected primary.
