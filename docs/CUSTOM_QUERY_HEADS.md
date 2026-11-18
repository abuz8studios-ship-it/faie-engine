# FAIE bounded query-head expansion — 2026-11-16

Added original row-streamed projections and linked query-head expansion before
positional encoding/attention. The full custom inference runtime remains unfinished;
no live model/service/weights/defaults or notices were changed.

New runtime modules: engine/ds41/faie_projection_stream.py and faie_query_heads.py.
They use Python's standard library and the original FAIE tensor loader, projection,
normalization/HC components. CUDA/MSVC remain platform dependencies; NumPy/Torch
are used only by the independent evaluator.

The 32768 x 1280 query-head matrix contains41,943,040 encoded bytes and exceeds the
8 MiB native weight-capacity limit for one workspace. It is now processed in eight
4096-row chunks using a single persistent workspace. The loader admits each chunk,
preserves vector-major output order, handles a partial final chunk and bounds
assembled output bytes. No whole F32 matrix expansion is allocated by the runtime.

Per-call cancellation is checked before reads, between chunks and after the current
GPU chunk. It does not interrupt an already running kernel or implement a complete
server deadline/scheduler. Weight I/O repeats on subsequent calls, so this is a
capacity mechanism, not a demonstrated throughput/energy improvement.

The linked path now runs original HC/pre -> Wq_a -> query RMS -> streamed Wq_b,
returning BF16-valued F32 queries shaped(tokens,64,512). Positions, attention/KV,
compressed attention and MoE are still absent from this stage.

## Verified twice

- Pre-cancelled projection rejected before any weight payload read.
- A real1280-row matrix split into333-row chunks, including a partial final chunk,
  preserved output bytes exactly against the unchunked original FAIE operation
  for three vectors.
- Complete real query-head paths for layers0 and2, three input tokens each, compared
  against an independent CPU path starting from the original four-stream input.
- Maximum final relative L2 difference5.618507198256761e-9; fixed acceptance was
  relative L2<=0.005 and cosine>=0.9999. Exact CPU BF16 agreement is recorded per case.

Four checks passed in each run. Evidence: query_heads_gate_1.json and
query_heads_gate_2.json, with module/evaluator hashes and buffer/chunk measurements.
The output is an arithmetic/component result, not a language-task score or speed
comparison. The CPU oracle's existing read-only NumPy warning remains evaluator-only.

Command from E:\ABU\FAIE2:

```powershell
python bench/query_heads_gate.py --module engine/ds41/faie_query_heads.py --dll-directory engine/ds41 --master G:\Models\DeepSeek-V4.1-Flash-1017 --out NEW_RECEIPT.json
```

Next: original positional encoding and causal/sliding-window attention primitives,
then the complete attention block and sequence/quality/performance gates. Keep
the Arabic learned root/pattern/sense representation track distinct from these
checkpoint-math compatibility tests. No universal or global-best claim is established.


## Model-boundary correction (2026-11-16)
The v1 query stage was an arithmetic subgraph using current HC pre gates and omitted attention normalization; it was not the actual model attention boundary. Corrected carried-state pooling and attention RMS now precede Wq_a. Noninitial layers require carried pre gates. See docs/MODEL_BOUNDARY_CORRECTION.md and current Codex FAIE_MODEL_BOUNDARY_CORRECTION.md; prior v1 query-stage/head receipts are superseded for model-boundary claims. Active primary never used these experimental modules.
