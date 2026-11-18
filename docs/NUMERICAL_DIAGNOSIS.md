# FAIE numerical diagnosis — 2026-11-16

The first-layer trace identifies quantization sensitivity rather than a missing
layer operation. Attention input, Wq_a and query norm match the independent CPU
path exactly on [0,1,270]. Four attention-latent BF16 disagreements grow through
activation quantization and output projections. Full first-layer agreement of
80.0895% does not alone say which arithmetic path is closer to the underlying
real-valued attention equation.

A diagnostic F64 calculation on each path's actual queries and KV shows the
largest prefix discrepancy favors native FAIE: at token2/head41/column335,
the F64 value is approximately 0.0666503899783, rounding to BF16 0.06640625;
the CPU path produced 0.06689453125. This is a rounding-boundary diagnostic,
not proof of equal generated answers or global numerical superiority. Three
other baseline prefix values favor the F64-rounded result over native output.

An original candidate replaced separate multiply/add in the final weighted
attention-value accumulation with explicit fused multiply-add. On the hard
fixture its prefix disagreements against F64 fell from three to one, without
changing full-layer outputs on that fixture. It passed the existing47-case
attention gate once and the expanded eight-fixture first-layer gate twice.
No speed was measured.

The broader paired F64 gate rejected it twice. Across eight real attention-input
fixtures and four synthetic shapes, aggregate squared error fell to 0.9621392
of baseline (about3.79% lower), but BF16 rounding disagreements increased32->33.
The predeclared criterion prohibited that increase. The candidate was not
installed as the active experimental attention DLL. Its source/binary are kept
as rejected research artifacts; staged and installed baseline DLLs retain their
original hashes. The live production engine was never changed.

The retained baseline is now checked on eight first-layer fixtures with the
original relative-L2/cosine, strict expert-ID and carried-pre criteria unchanged.
See first_layer_baseline_expanded_{1,2}.json. Earlier two-fixture receipts remain
valid in their original scope; the new cases expand evidence, not model coverage.
Across the eight retained-baseline fixtures the worst relative L2 difference is
0.00115984323; the original hard fixture still has the lowest exact BF16 agreement
of80.0895%. Expert IDs and carried-pre gates pass the unchanged criteria.

Receipts: first_layer_trace_1/2.json, first_layer_trace_fma.json,
attention_accuracy_decision_{1,2}.json, first_layer_fma_expanded_{1,2}.json,
attention_fma_gate_1.json. The first accuracy-gate attempt raised before writing
a receipt; its logger was then fixed and two complete rejection receipts saved.
No acceptance threshold was loosened.

Reproducible paired gate arguments: --baseline-dll <retained DLL>
--candidate-dll <rejected DLL> --out <new receipt>. The candidate .cu sits beside
its DLL for hashing. The final CLI exposes both paths explicitly so restoring
the staged baseline cannot accidentally turn a candidate comparison into a
baseline-versus-itself comparison.
The final explicit-path CLI also reproduced the rejection twice in
attention_accuracy_repro_{1,2}.json, after the staged baseline was restored.

Next inference work: preserve the hard rounding fixture and independent F64
reference, then gate layer-one Engram before extending later layers. In parallel,
the user's brain/egg memory direction is recorded as a bounded-memory experiment
with primary sources in FAIE_BRAIN_GEOMETRY_RESEARCH.md. No unlimited-memory,
brain-equivalence, inference-speed or intelligence gain is established here.
