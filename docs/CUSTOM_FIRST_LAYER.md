# Original FAIE first-layer checkpoint — 2026-11-16

The independently authored experimental path now executes the complete first
transformer layer from selected real token embeddings: corrected HC attention
boundary, uncompressed attention, grouped output projections, attention residual,
FFN HC/normalization, router, streamed routed/shared experts, F32 accumulation,
FFN residual and carried pre gates for the next layer. It is not a complete
model, inference server or generated-answer result.

## Evidence

- Router: 23 checks passed twice. Full real 384-by-5,120 BF16 matrix tested on
  synthetic inputs and the actual first FFN boundary. Selected expert IDs agreed
  strictly with independent CPU float32 matmul/top-k on those fixtures. Minimum
  boundary gap on the first real fixture was 0.00426483; this does not guarantee
  every near-tie case. Explicit tie policy chooses lower expert IDs.
- Complete MoE on identical real FFN inputs: three checks passed twice (one
  precancellation plus two fixtures). Worst relative L2 difference: 9.25227e-6.
  Each fixture also repeated byte-identically inside each run. All selected
  expert IDs agreed. Explicit device buffers: 12,134,412 bytes at three tokens.
- Complete first layer: three checks passed twice, using the independent CPU
  whole-forward path through its second residual as the oracle. No native
  intermediate was substituted into expected values. Worst relative L2:
  0.000200306; worst cosine: 0.99999997994. Expert selections agreed strictly.
  Carried-pre maximum absolute difference: 9.53674e-5.
- First-layer exact BF16 agreement was 80.0895% on tokens [0,1,270] and 99.9886%
  on [123,456,789]; maximum absolute difference was 0.001953125. Passing the
  declared approximate gate does not mean lossless arithmetic or identical
  generated answers. The hard fixture must remain in future regression gates.
- First-layer explicit device buffers: 48,136,196 bytes at three tokens. This
  excludes CUDA context, host buffers/caches, model storage and reference tests.
- Isolated router NVIDIA memory/race checks reported zero errors/hazards. Earlier
  attention and expert tiny workloads likewise passed; these are not exhaustive
  safety proofs for every model shape.

Receipts: router_gate_{1,2}.json, moe_gate_{1,2}.json,
first_layer_gate_{1,2}.json, router_memcheck_1.txt, router_racecheck_1.txt.
Earlier expert-helper optimization remains: 5,529,600 to 55,308 explicit device
bytes (~99% less for that helper). No whole-model compression or speed claim.

## Boundaries and continuation

Runtime logic is independently authored FAIE code with Python standard library,
CUDA and MSVC platform dependencies. Existing independent CPU implementations
and checkpoint architecture were used for study/evaluation, not copied into
the new runtime. Model/platform terms and existing notices remain intact.

The live primary was not restarted, switched, renamed or reconfigured. No
weights were modified and no commit/push was made. There is no matched speed,
energy or task-quality comparison against competing engines, and no verified
global-superiority claim. The installed path is experimental and unpromoted.

Next: resolve first-layer numerical differences on the hard fixture and expand
fixtures before later-layer integration. Then implement/gate layer-one Engram,
compressed attention for later layers, persistent bounded KV/cache, final head,
generation and complete-model quality/recall tests. The streamed expert schedule
prioritizes bounded buffers; repeated disk/host/device transfers are not a
production-speed solution. Optimize with matched timing after correctness gates.

Arabic-first root/pattern/sense/relations learning, trained geometry/bounded
semantic memory, 128K generated outputs, GRPO/weight learning and universal
production interoperability remain unfinished. Token-normalization savings do
not establish equal-quality model compression. No research claims were promoted
from these first-layer fixtures.
