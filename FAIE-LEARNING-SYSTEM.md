# FAIE autonomous learning system — proposed implementation scope

Status: design and continuation brief, not an implemented learning capability.

## Outcome

Keep the fast 27B default and complete GLM >=30 / DeepSeek >=50 single-request tok/s. Build an auditable improvement loop for authorized security work, software/game development, visual scene understanding, and cinematic 3D production. Measure improvements on unseen tasks; do not promise unbounded recursive intelligence.

## Three distinct improvement mechanisms

1. **Experience memory:** store verified episodes, failures, task procedures, and reusable skills in a local versioned journal/retrieval index. This changes future context, not model weights.
2. **Harness evolution:** propose and evaluate changes to prompts, tool routing, planning, memory retrieval, and recovery procedures while keeping the backbone fixed. [Harness²](https://github.com/google-research/harness2) retains adopted harnesses and supported lessons between tasks. [RRSI](https://github.com/google-research/rrsi) constrains edits and selection to reduce overfitting, with history, criticism and pruning. They are not evidence of continuous weight training.
3. **Weight updates:** create curated, scored rollouts and run explicit training jobs. GRPO compares multiple sampled responses using rewards and applies optimizer updates; it is not enabled by a chat instruction. [DeepSeekMath paper](https://arxiv.org/abs/2402.03300), [TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer). Start with profiled adapter experiments, not full training of the enormous GLM/DeepSeek checkpoints on this machine.

## Proposed control loop

Task -> multiple attempts -> tools/environment -> independent scoring -> verified episode store -> candidate skill/harness/adapter -> hidden regression evaluation -> versioned promotion or rejection -> next curriculum.

The outer controller may improve its candidate proposal strategy using prior evidence. The acceptance tests and authorization rules remain outside its editable search space. A model's confident self-rating is not sufficient reward.

### Concrete components

- FAIE :8310 remains the inference gateway; use FAIE rollouts, not another serving engine.
- Local episode storage starts with JSONL/SQLite and lexical retrieval, avoiding dependence on the retired embedding service.
- Version every model/checkpoint, harness, task set, patch, score, latency, cost, and output artifact.
- Maintain separate training/evolution, validation, and held-out task pools, including deliberately unfamiliar tasks.
- Keep a baseline champion and challenger. Promote only on measured improvement with regressions checked; otherwise preserve the champion and record the falsified hypothesis.
- Retain failed attempts as negative evidence, deduplicate episodes, and test for catastrophic forgetting.
- Training runs use scheduled resource windows. No online weight update is considered finished until a new checkpoint is saved, gated, reloadable and reproducible.
- Algorithm/engine changes follow an [AlphaEvolve-style proposal-and-verifier loop](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/). The external controller builds candidate versions; the running FAIE binary never rewrites itself.

## Domain evaluators

| Domain | Useful evidence |
|---|---|
| Authorized security labs | Reproduced finding, lab objective/flag, correct root cause, patch and exploit regression, false-positive rate |
| Coding | Compilation, unit/integration tests, hidden tests, reproducible patch, runtime and memory |
| 3D / cinematics | Scene/asset validity, render completion, visual comparison plus human preference, geometry/lighting constraints |
| Games | Packaged playable build, scripted play tests, physics/interaction assertions, crashes, frame time and memory |
| Vision | Grounded image/video questions, localization and temporal consistency, evaluated on held-out scenes |
| FAIE performance | Exact output checks, startup, TTFT, single-request decode, concurrent throughput, memory, energy |

Security actions are scoped to explicitly authorized repositories, machines and lab targets. Public attack automation is not part of this design. Keep assessment artifacts and target scope in each episode.

## Vision and real-time behavior

The current measured FAIE wrappers are text-serving paths. A multimodal model name does not establish working vision. Implement and gate image/video preprocessing, encoder/projector execution, visual tokens/embeddings and frame/context handling in FAIE.

A vision-capable planner can inspect rendered frames and drive scene/game tools; rendering, simulation and asset creation need their own tool interfaces and checks. A renderer's 30/60 FPS loop should run independently from the model's asynchronous planning and selected-frame perception.

Use explicit resource modes: interactive rendering (reserve a GPU for graphics), heavy reasoning/benchmark windows, and offline learning windows. The present two full model allocations leave little room for a demanding renderer, so simultaneous residency must be budgeted and tested.

Flint's official card specifies text input/output. It can be evaluated as a coding worker, not assumed to supply vision. [Official card](https://huggingface.co/RecursiveSI/flint).

## First implementation slice for the new chat

1. Finish the live cross-prompt prefix-state regression and keep 27B default functioning.
2. Preserve the GLM 30 / DeepSeek 50 speed work as required finish lines.
3. Add a small local episode journal and one reproducible coding/performance task family with an independent scorer.
4. Run a bounded frozen-model harness-evolution pilot with held-out tasks, replayable versions, automatic rollback and a measured acceptance report.
5. Expand evaluators to security labs and 3D/game tools. Implement actual vision support before claiming it.
6. Only then profile an adapter-training/GRPO pilot from verified trajectories, with serving/training resource scheduling.

## Research terms

Verified: Google Research [Harness²](https://github.com/google-research/harness2), [RRSI](https://github.com/google-research/rrsi), DeepSeek's GRPO origin in DeepSeekMath, and AlphaEvolve's evaluator-driven code optimization.

The specific project called “DeepSeek Infras engine” was not identified from official sources. Do not silently equate it with GRPO, an inference kernel library, or another recursive system; resolve the exact project.

No recursive controller, GRPO training run, full vision pipeline, cinematic/game tooling, or autonomous security capability has been implemented by this session. These are explicit continuation requirements.
