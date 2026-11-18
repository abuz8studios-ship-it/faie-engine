# Original FAIE normalization, hyper-connections and linked query-input stage

2026-11-16. This follows the projection-completion/fusion cycle, whose receipt is
FAIE_PROJECTION_ITERATION.md. The original full model runtime is still unfinished.
No inference server/model/defaults were changed or restarted.

## New native operations

engine/ds41/faie_core_ops.cu/.dll/.py and build_core_ops.cmd provide original
four-stream HC normalization, learned mixing, sigmoid pre/post gates, row-softmax
and iterative Sinkhorn mixing, BF16 pooled input/residual writing, and RMSNorm.

The operations use one reusable device buffer and an owned stream; no allocations
occur per read/post/norm call. Actual checkpoint settings were read rather than
assumed: hidden size5120, four streams,20 Sinkhorn iterations, hc_epsilon1e-6,
normalization epsilon **1e-20**. Width/tokens/configuration admission is explicit.
This profile implements four streams; it is not arbitrary architecture support.

HC reads issue generation tickets. A post/write with a ticket superseded by a
newer read is rejected. Python also rejects state from another workspace, bad
array lengths, missing parameters and use after close. This is state ownership
within these components, not a complete request scheduler or OS sandbox.

74 independent numerical/admission/ownership checks passed twice. Cases include
synthetic dimensions/tails, up to8 tokens, zero/tiny inputs, actual attention/FFN
HC parameters, actual query normalization weights and invalid/stale state.

The largest recorded coefficient/unrounded-normalization error was
4.76837158203125e-7 against independent CPU calculations. HC BF16 pooled/residual
values are **not universally bit-identical**: sampled actual attention HC pooling
had99.98046875% exact agreement, with maximum BF16 difference0.00390625; other
sampled HC cases also contain rare rounding differences. The predeclared numerical
gates account for coefficient error, accumulation and BF16 rounding intervals.
These component results require later sequence/task-quality gates before promotion.

## Linked partial model stage

engine/ds41/faie_query_stage.py links:

```
four-stream state -> HC mixing/pooling -> quantized Wq_a projection
                  -> BF16 query RMS normalization
```

Runtime imports Python standard library and FAIE's own loader/projection/core
components. CUDA/MSVC remain declared platform dependencies. NumPy/Torch and
the existing separate CPU reference reader/arithmetic are evaluator-only inputs.

Four complete cases (layers0 and2; each with three-token random and zero state)
passed in each of two runs. Expected values were computed from original input
through the independent CPU reference, without substituting native intermediates.
Normalized outputs matched CPU bytes exactly on these samples, relative L2=0,
cosine=1. Native repeats were deterministic, stale stage results rejected and
explicit device buffer totals remained10,548,592 bytes.

The stage is the query-input portion of attention. It does not yet include the
larger Wq_b query-head expansion, RoPE, attention/KV state, MoE or generated tokens.
Host transfers remain between native components. There is no speed, energy,
intelligence, Arabic-semantic-learning or global-best claim.

## Evidence and commands

Current Codex outputs: core_ops_gate_1.json and core_ops_gate_2.json;
query_stage_gate_1.json and query_stage_gate_2.json. Numeric tolerances, independent
controls, exact-agreement rates and source/DLL/configuration hashes are retained.

```powershell
cmd /c engine\ds41\build_core_ops.cmd
python bench/core_ops_gate.py --module engine/ds41/faie_core_ops.py --dll engine/ds41/faie_core_ops.dll --master G:\Models\DeepSeek-V4.1-Flash-1017 --out NEW_CORE_RECEIPT.json
python bench/query_stage_gate.py --module engine/ds41/faie_query_stage.py --dll-directory engine/ds41 --master G:\Models\DeepSeek-V4.1-Flash-1017 --out NEW_STAGE_RECEIPT.json
```

The independent existing CPU reader emits a read-only NumPy-view warning on
FP8 conversion; the evaluator only reads it and converts into a separate float
tensor. The production FAIE loader does not import that reader/Torch/NumPy.

Next native step: stream query-head expansion in bounded row chunks, verify
against unchunked/independent controls, then progress through positional encoding
and actual attention. Preserve the Arabic learned-representation training track
and full-model quality/performance gates. Current live primary remains the
existing imported-core service until an original replacement passes those gates.


## Model-boundary correction (2026-11-16)
The v1 query stage was an arithmetic subgraph using current HC pre gates and omitted attention normalization; it was not the actual model attention boundary. Corrected carried-state pooling and attention RMS now precede Wq_a. Noninitial layers require carried pre gates. See docs/MODEL_BOUNDARY_CORRECTION.md and current Codex FAIE_MODEL_BOUNDARY_CORRECTION.md; prior v1 query-stage/head receipts are superseded for model-boundary claims. Active primary never used these experimental modules.
