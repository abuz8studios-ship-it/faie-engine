# FAIE implementation direction — 2026-11-16

User requirement: FAIE-owned implementations, learning from published architecture,
papers, interface specifications and measured behavior rather than copying other
engines' implementation source. Prefer a simpler or better approach where tests
support it. Retain respectful research acknowledgments separately from the actual
code/dependency notices. Replacing a name is not replacing an implementation.

## Finish line

FAIE serves the selected primary model on independently implemented native execution
and FAIE serving/agent code; imported inference engine code is absent from that
active path. End-to-end client, correctness, quality, cancellation, streaming,
concurrency, context and recovery gates pass twice before promotion. Maintain a
dependency/provenance record; do not claim every existing file has been audited.

Platform/compiler SDKs, standard libraries and model weights remain explicit
dependencies with their own terms. This requirement is interpreted as independently
implemented product/runtime logic, not replacement of Windows, CUDA or the compiler.
No assertion that independently written code eliminates all intellectual-property
or dependency obligations. No existing notices are removed from borrowed code.

## Architecture target

### Arabic-first representation and learning

The user's central requirement is a root/pattern/sense/relationship representation
that informs learned model layers, not merely Arabic UI text or a prompt wrapper.
Represent morphology, contextual sense, grammatical operators and semantic links
explicitly; measure learned cross-layer structure. A three-consonant root alone
does not preserve tense, negation, proper names, all word senses or exact code.
Keep an exact surface/byte path and ambiguity alternatives until an experiment
demonstrates they can be compressed safely. Non-Arabic input and other modalities
need learned alignment rather than forced replacement with an Arabic word.

Separate two research tracks: linguistic root/pattern/sense representations and
algebraic shared-basis/coefficients in model weights. A linguistic root is not
automatically a matrix basis, and ternary weights are not linguistic triliteral
roots. Connections between them are hypotheses to test through training and
held-out tasks. Changes to embeddings or every learned layer need compatible
training/distillation and regression gates; changing token IDs in existing
checkpoints is not sufficient.

Memory target: a bounded, reusable state with measured consolidation, retention,
interference and recall. Remapping fixed storage can improve usefulness, but does
not establish unlimited exact memory. Geometry, fractals, frequency and Arabic
mathematical/religious inspiration may motivate named hypotheses; each needs an
ablation, quality metric and measured hardware effect before a gain is claimed.

### Research and prior-work reconciliation

Read sources on 2026-11-16:

- Project docs/v0-faie/ROOT_CALCULUS.md and THE_BRAIN_SPEC.md record unsuccessful
  post-hoc expert factorization on the older GLM checkpoint, then propose a model
  trained with factored structure from the start. Their historical claims do not
  prove failure or success on the current DeepSeek weights or all models.
- Desktop ABUZ8 Catalogue/2026-10-11_235_الجذر والوزن — The Full Record.html reports
  **3.34x token reduction** from 7.65 tokens/word with diacritics to 2.29 after
  stripping/normalization. This is the closest located match for the user's 3x
  result. Raw receipt has not been located; this is a historical report, not a
  reproduced result. Removing diacritics/normalizing may lose distinctions.
- Desktop ABUZ8 Catalogue/_Not ours (downloaded or third-party)/2026-10-11_159_Arabic
  Compression Bridge — The Thesis Proven.html reports 1.65x prompt shortening on
  five workloads, and a 3390x storage comparison using different dimensions and
  precision for root vectors and word2vec. It is not a controlled measurement of
  equal-quality whole-model compression. Its architecture-level gains are projections.
- Desktop SUPERBRAIN 1/04_PRD_AND_DOCS/LEDGER.md records a NULL result for one older
  triangle-adapter experiment. It belongs to the separate AHMAD-1 history; do not
  merge that codebase or assert that it rules out all Arabic-first designs.
- [Salhi's root-pattern embedding manuscript](https://www.academia.edu/165361691/Tokenization_Induced_Morphological_Degradation_in_Arabic_Language_Models_and_a_Structured_Embedding_Alternative_Root_Pattern_Tensor_Subspaces)
  reports tokenizer overhead and embedding-level results on small controlled
  evaluations, not a universal whole-engine speed/memory/accuracy guarantee.
- [Morphemes without Borders](https://aclanthology.org/2026.lrec-1.923/) reports
  that morphological token alignment alone is neither necessary nor sufficient
  for the tested morphological generation behavior. Use downstream quality gates.

Next Arabic experiment: locate the raw 7.65/2.29 tokenizer receipt and exact
corpus/tokenizer/normalization; reproduce the ratio with original vs transformed
text and held-out ambiguity-sensitive quality checks. In parallel, specify and
train a bounded root-pattern representation pilot with frozen splits/evaluators,
parameter/storage accounting and matched controls before full-model conversion.

One project and one core, with versioned interfaces and capability negotiation:

- Model plugins: weight format, tokenizer/template, tensor graph and architecture
  operations, supported numerical types, modality and context capabilities.
- Hardware plugins: allocation, transfer, kernel dispatch, synchronization and
  telemetry; CUDA first, other backends separately implemented and gated.
- Scheduler: admission, request ownership, budgets, cancellation, prefix/cache
  lifecycle, continuous batching and backpressure.
- Client protocols: explicit compatibility adapters for OpenAI-style APIs and
  other documented protocols, preserving tools, streaming and errors.
- Agent/tool plugins: schema validation, bounded execution, verification and audit.
- Modality plugins: speech, image understanding/generation and video, each with
  actual end-to-end tests. Inventory presence does not imply support.

Ollama, AnythingLLM, LM Studio and Modular MAX/Mojo are research/compatibility
targets, not copied engines or automatically installed dependencies. User's
"Onslaught Desktop Studio" reference is not yet positively identified; do not
silently substitute another product. Unknown X announcements need exact primary
sources before extracting technical or performance claims.

Universal means an extensible contract and tested adapters; it does not mean all
architectures or hardware work without implementation. Fastest/most powerful is
an objective requiring independent evidence, not a current claim. Track single
stream decode, aggregate decode, prefill, end-to-end throughput, TTFT, tail latency,
quality, context, memory, energy, quantization and concurrency separately.

## Confirmed replacement backlog

1. Current DeepSeek/GLM native serving uses imported engine/core. Preserve its
   notices and stable service until a passing FAIE replacement exists.
2. engine/ds41 is an existing FAIE CPU reference and format/shape work. Its old
   first-token receipt is extremely slow and is not a production GPU runtime.
3. engine/faie2fn.cu explicitly documents copied ggml quantization tables, and
   engine/fn_tables.cuh explicitly records their source. Those implementations
   need replacement or must remain declared dependencies. Merely deleting
   comments/notices is not replacement.
4. The old 27B/Flash-Next paths and agent code require broader provenance review;
   no blanket originality certification is made from filenames or authorship notes.
5. Existing independently authored routines can be preserved after provenance and
   correctness review; avoid rewriting working original code just for a new name.

## First new component

faie_format_decode.cu implements arithmetic E4M3, packed E2M1 and E8M0 decoding,
plus explicit row/tile scale layout. Newly authored in this chat; includes CUDA
headers/runtime only, no copied third-party engine tables. This is a small loader
primitive, not a complete engine, a replacement for IQ-format tables, a model
quality improvement, or a speed result. Its exact result belongs in the test receipt.

Research specification: NVIDIA CUDA numeric format documentation, notably
[E4M3](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/struct____nv__fp8__e4m3.html).
The installed model's existing tensor map/layout guides format admission.

## Promotion sequence

New numeric decoders -> checked model loader -> dense/sparse linear operations ->
hyper-connections and Engram -> model-specific attention/compression/indexing ->
MoE routing/residency -> full-layer comparisons -> greedy chains -> tool/vision
and held-out task quality -> controlled performance -> service/agent/recovery
gates -> deliberate switch. The primary stays available until the final gate.

No model deletion/download, spending, external publication, commit/push or
unrelated service changes are part of this work.


## New evidence from this continuation

Current tokenizer ablation: 128 Quran imlaei verses, seed 314159, two reversed-order
runs. Verbatim 9452 tokens; marks/tatweel removed 4040; plus explicit letter folding
4033. Ratios 2.3396x/2.3437x, same twice. Counts only, no semantic/quality/energy/
model-compression result. Source left unchanged; no prompt normalizer deployed.
Command: python bench/arabic_token_probe.py --corpus docs/research/quran/data/qurancom_imlaei_full.json --out NEW_RECEIPT.json

Newer AHMAD-1 evidence supersedes old draft statements that root reasoning was
unbuilt: proof/verdict_run8_weakroots-q5_k_m.json (October 15) reports held-out root
and morphology improvements. This was read, not rerun/rescored in this continuation;
candidate baseline only, not a full custom runtime or general intelligence proof.
Keep that separate owning project intact. Read the current Codex output report
FAIE_CUSTOM_PROGRESS.md for exact paths, limitations and next gates.
