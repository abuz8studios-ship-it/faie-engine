# FAIE native attention checkpoint — 2026-11-16

The independently authored FAIE attention sub-block now runs from selected real
token embeddings through attention output projections and the HC residual write.
This is experimental component integration, not a complete inference engine.

- Attention/RoPE/KV quantization: 47 checks passed twice, including causal and
  window controls, analytic sink controls, BF16 quantization and arithmetic
  positions. Large arithmetic positions do not establish long model context.
- Token-to-latent integration: four checks passed twice against an independent
  CPU whole-forward boundary. Worst relative L2 difference: 8.274e-6.
- Complete first attention sub-block: four checks passed twice. Worst residual
  relative L2 difference: 1.932e-4; BF16 agreement on that fixture: 97.8304%.
  The corresponding attention branch differed by relative L2 0.001321 and had
  87.96875% exact BF16 agreement. These results are approximate, not lossless.
- Explicit native device buffers: 33,031,488 bytes at three tokens. This excludes
  CUDA context, host arrays, file caches, reference evaluation and model storage.

The runtime uses original FAIE kernels and Python standard-library adapters.
CUDA/MSVC remain platform dependencies; checkpoint/model terms remain separate.
Reference implementations were read for architecture and used as independent
evaluation oracles; their implementation was not copied into these modules.

The corrected carried-pre/attention-normalization contract is required; earlier
v1 query-boundary claims remain superseded by MODEL_BOUNDARY_CORRECTION.md.
Only uncompressed attention layers are admitted. There is no compressed
attention, FFN/MoE, Engram integration, persistent KV cache, complete layer,
generation loop, Arabic-trained model or production API in this new path yet.
The active serving process has not been switched or restarted. There is no
matched end-to-end speed, quality, energy or superiority result.

Evidence in this output directory: attention_final_gate_{1,2}.json,
attention_latent_final_{1,2}.json and attention_block_gate_{1,2}.json.

Next: complete the FFN/MoE contract with independent routing and expert gates;
then compare full layer outputs before cache/generation integration. MoE routing
is sensitive to the existing BF16 differences, so passing attention tolerances
does not establish equal model answers. Arabic root/pattern/sense learning needs
its own data, ambiguity controls and quality/compression measurements.
