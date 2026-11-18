# Correction: actual model boundary for native query stages

2026-11-16. Experimental source corrected; active primary was never switched to it.

## What was wrong

The initial native query-stage experiment pooled the current attention HC pre
coefficients and fed that result directly to Wq_a. Its evaluator checked the same
arithmetic subgraph. Those passing receipts did **not** validate the model's true
attention input boundary.

Whole-forward inspection of the independent FAIE CPU reference and the supplied
checkpoint's inference/model.py confirmed a different contract:

- Attention consumes carried pre-gates from the prior FFN (initially one-hot on
  stream0), followed by the layer's attention RMS normalization.
- Current attention pre-gates belong to the FFN input; FFN pre-gates are carried
  into the next block. Current attention post/comb coefficients still write the
  attention residual correctly.

The supplied model implementation was read for architecture; it was not executed,
copied into FAIE's production implementation or stripped of its notices.

## Fixed original implementation

CoreOps now accepts explicit carried-gate pooling with read-ticket ownership. A
mix-only read avoids computing/copying an unused current-gate pool. Scratch storage
is reused, preserving the current pre/post/comb coefficients and buffer footprint.

QueryStage now performs carried pooling -> attention RMS -> Wq_a -> query RMS.
Only initial layer0 defaults to the one-hot gate; noninitial layers require explicit
carried state. QueryHeads propagates that state to the stage before Wq_b expansion.

## New verification

- Expanded core gate: **88 checks twice**, including explicit carried pooling,
  mix-only reads, numerical controls, buffer and stale-ticket behavior.
- Corrected real query stage: four cases twice on layers0/2, random/zero states;
  worst normalized-query relative L2 about1.51e-9 on this fixture.
- Corrected real query-head path: four checks twice, including chunk controls;
  worst relative L2 about5.60e-9.
- New boundary gate: five checks twice. It inspects the supplied model's carried
  contract and runs the actual independent CPU whole-forward function on a tiny
  deterministic two-layer fixture, with stand-ins for expensive attention/MoE
  bodies. Captured input boundaries are compared with the original native stage.
  The prior missing-normalization/current-gate graph is a failing negative control.

The fixture is a control-flow regression, not a trained-model quality test. These
remain floating-point component gates, not universal bit-identity or generation
proof. Gate source and supplied-reference hashes are retained.

Evidence: core_model_boundary_{1,2}.json, query_stage_model_boundary_{1,2}.json,
query_heads_model_boundary_{1,2}.json and model_boundary_gate_{1,2}.json in the
current Codex outputs.

## Superseded evidence

The original core arithmetic receipts remain valid for their standalone operation
contract. Original query_stage_gate_{1,2}.json and query_heads_gate_{1,2}.json are
v1 subgraph results and must not be cited as true model-boundary validation.
Earlier progress documents receive this erratum instead of being silently erased.
Byte-exact original source/tests are preserved under work/model_boundary_before.

The corrected stage still lacks a complete attention block, Engram/MoE execution,
KV state and model generation. The Arabic learned-representation track is also
unfinished. No model intelligence, speed/energy or competitor-superiority claim.
