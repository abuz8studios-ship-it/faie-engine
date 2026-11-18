# FAIE custom implementation and Arabic-first work — 2026-11-16

## Requirement now controlling continuation

Write FAIE's inference, scheduling, representation and agent implementations
ourselves, learning from research and measured behavior without copying competing
engines' implementation code. Arabic root/pattern/sense relationships are central
to the intended learned architecture. Universal plugins/client interoperability,
bounded reusable learned state, correctness, task quality, speed and energy are
measured objectives. Global fastest, unlimited exact memory and automatic semantic
or intelligence improvements are not established facts.

The full engine is **not complete**. The healthy primary still runs the existing
imported core. It was not renamed into a claim of independent implementation,
stopped or replaced. Existing license notices, weights and stable native binaries
were preserved. New components do not remove platform/model dependency terms.

## Actual code delivered into the existing FAIE project

- engine/ds41/faie_format_decode.cu and .dll: newly authored arithmetic decoding
  of E4M3, packed E2M1 and E8M0; optional row/tile scaling, input admission,
  owned CUDA stream and cleanup. No copied inference-engine lookup tables.
- engine/ds41/build_format.cmd: build from source using installed CUDA/MSVC.
- tests/test_format_decode.py: independent Torch CPU dtype oracle, all encoding
  patterns, signed zeros/subnormals/NaNs, scale geometry and invalid lengths,
  plus read-only real installed checkpoint slices. **18 checks passed twice**.
- docs/IMPLEMENTATION_POLICY.md, registry/source_provenance.json, FINISH.md:
  replacement requirements, targeted dependency audit, architecture gates and
  explicit incomplete status. The provenance audit is not exhaustive.

This decoder is an isolated loader primitive, not the full native model runtime,
not a replacement for the existing IQ-format tables, not integrated in the active
DeepSeek process, and not evidence of higher speed/quality or lower model memory.
Its production implementation depends on CUDA and the Microsoft C/C++ runtime;
NumPy/Torch are used by the external evaluator. The first compiler attempt failed
on its sandbox temporary path; a task-local compiler temp directory fixed it.

Evidence: format_real_gate_1.json, format_real_gate_2.json,
CUSTOM_COMPONENT_INSTALL.json in this output directory. Synthetic-only gates are
also retained separately as format_gate_1.json and format_gate_2.json.

## Located the desktop history requested by the user

1. Desktop ABUZ8 Catalogue/2026-10-11_235_الجذر والوزن — The Full Record.html:
   reports 7.65 -> 2.29 tokens/word after Arabic mark stripping/normalization,
   or 3.34x fewer tokens, on the older tokenizer. Also records failed post-hoc
   expert-factorization experiments. No raw historical tokenizer receipt was
   located in this targeted search; do not present it as freshly reproduced.
2. Desktop ABUZ8 Catalogue/_Not ours (downloaded or third-party)/2026-10-11_159_Arabic
   Compression Bridge — The Thesis Proven.html: reports 1.65x prompt shortening
   on five workloads. Its 3390x vector storage comparison changes dimensionality
   and precision and is not equal-quality whole-model compression evidence.
3. docs/v0-faie/ROOT_CALCULUS.md and THE_BRAIN_SPEC.md describe training a model
   with shared basis/pattern structure, following unsuccessful post-hoc trials
   on an older GLM checkpoint. Those results do not settle all possible models.
4. Desktop SUPERBRAIN 1 contains AHMAD-1's separate research/history. Its old
   triangle-adapter trial had a recorded NULL result; do not conflate this with
   all geometry or root research failing. Do not merge that project into FAIE.
5. More recent owning-source evidence exists at
   E:\ABU\02_PROJECTS\AHMAD-1\proof\verdict_run8_weakroots-q5_k_m.json
   (saved October 15). It reports root/bare 0.7934 vs base 0.5945, morphological
   accuracy 0.9556, and gate v3 overall 0.9412. These saved results were read,
   not freshly rerun or independently rescored here. They are a candidate
   specialist baseline, not proof of universal semantics or full-model compression.

The desktop draft worldview's statement that root reasoning was not built is
older than these owning-source results. Preserve that chronology in future claims.

## Fresh Arabic tokenizer ablation

Read-only sample: 128 existing Quran imlaei verses, seed 314159, joined by newlines;
source file left byte-for-byte untouched. Current local DeepSeek tokenizer through
:8315/tokenize. Hypotheses and variants recorded before sending requests; two
runs with reversed variant order; no generation, model load or weight changes.

| Variant | Tokens, run 1 | Tokens, run 2 | Original / transformed |
|---|---:|---:|---:|
| Verbatim | 9452 | 9452 | 1.0000 |
| Marks/tatweel removed | 4040 | 4040 | 2.3396 |
| Above + specified letter folding | 4033 | 4033 | 2.3437 |

This supports a sample/tokenizer-specific token-count reduction. It does not
reproduce the historical 3.34x result, which used a different tokenizer/corpus,
and does not establish 2.34x speed, memory, energy or accuracy gains. Mark removal
merges readings such as عِلْم and عَلَم; letter folding merges على and علي.
Therefore no global normalizer was installed into user prompts. Root/pattern/sense
representations need to retain these distinctions or demonstrate task-safe handling.

Full settings, IDs, text/corpus hashes and counts: ARABIC_TOKEN_ABLATION.json.
The original script is installed as bench/arabic_token_probe.py, with no copied
competitor implementation code and no corpus text embedded in the script.

## Next implementation gate

1. Use the existing native tensor map and new format decoder to build a bounded
   loader/linear-operation path, with external numerical controls, then complete
   the actual model architecture. No imported runtime promotion as "custom."
2. Verify the existing AHMAD-1 specialist results/evaluation splits before using
   them as the Arabic root baseline. Keep codebases distinct and preserve source.
3. Specify root+pattern+sense+grammatical/relation operators and an exact surface
   fallback, then train/test a bounded representation pilot against a matched
   ordinary representation. Inspect held-out compositional generalization,
   negation/numbers/entities/code and ambiguity, not just root clustering.
4. Measure per-layer behavior, whole-task quality, parameter/storage bytes,
   retention/forgetting, wall latency and energy. Geometry/frequency/fractal
   alternatives need ablations. Arabic linguistic roots, low-rank matrix bases
   and ternary weights are distinct objects; useful links require evidence.
5. Full-model training/distillation and promotion only after these gates. No
   universal/1M context/128K output/recursive intelligence claim is complete.

The earlier proxy-cancellation and registry-label changes remain staged under
this chat's work/ directory; their eight HTTP tests passed twice, but they were
not installed or deployed. This is not a live queue-fix claim.

No commit, push, model download/deletion, paid service or outward message occurred.
