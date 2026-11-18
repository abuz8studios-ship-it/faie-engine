# FAIE learned semantic-memory component — 2026-11-17

Implemented an independently authored bounded semantic retriever that updates its
encoder parameters from explicit supervised feedback. It combines exact facts,
learned paraphrase retrieval, conservative abstention, typed relations,
correction/eviction handling, and a restart checkpoint. An opt-in adapter connects
read-only recall and relation lookup to FAIE's existing agent runtime.

This completes the implemented component's feedback/retrieval/persistence
lifecycle. It does not finish general Arabic semantic understanding, the custom
LLM inference engine, autonomous truth learning or unlimited memory. The examples
and quality results below cover twelve controlled concepts, not open-domain use.

## What learns and what remains exact

The original encoder hashes word, character and ordered word-pair features into
a shared float32 projection. Contrastive triplet feedback changes those weights
with an independently implemented clipped gradient update. Arabic root, pattern,
sense and namespace annotations participate as features when supplied. English
affix features and observed-feature filtering are explicit implementation choices.
No external embedding model, training framework or rival implementation is used.
Runtime dependencies are Python's standard library and the existing original
FAIE exact-memory module.

Facts retain their exact typed keys and byte values. Supervised feedback requires
current positive and negative records; the module does not store an unbounded
training history. It does not infer Arabic roots or guarantee morphological
analysis. Diacritics and operator distinctions stay intact on the exact path.
Cosine scores are similarities, not calibrated probabilities of truth.

Typed relations are explicit owner annotations. The supplied demonstration has
twelve directed links, including distinct senses of a shared root, contrasts and
inverse operations. They were not inferred automatically. Record generations
invalidate relations on correction, deletion or slot reuse; pruning reclaims
stale links. Returning an updated value does not replay an obsolete payload.

## Measured learning and limits

Two deterministic training/evaluation runs passed the frozen criteria. Each used
60 training paraphrases, 12 development queries, and 24 test queries over twelve
known concepts. Development data selected the configuration and admission
thresholds; held-out queries were not passed to gradient updates. Original test
failures informed general admission-rule bug fixes, so this is engineering
regression evidence rather than a blind benchmark. A separate 24-query
confirmation split was frozen before the development refinements and was also
evaluated without gradient updates. Both datasets are self-authored.

| Evaluation | Top-choice accuracy | Correct among accepted | Coverage |
| --- | ---: | ---: | ---: |
| Original controlled test | 23/24 (95.8%) | 16/16 (100%) | 16/24 (66.7%) |
| Separate confirmation | 21/24 (87.5%) | 19/19 (100%) | 19/24 (79.2%) |

Unknown/ambiguous controls were rejected. Hard negation cases either returned
the expected fact or abstained. A bare shared Arabic root does not select an
arbitrary annotated sense. Missing distinguishing feedback evidence causes
abstention. Clausal negation and exceptive constraints require evidence of the
same operator class for the selected fact; multiple operators are conservatively
unsupported. This is a limited guard, not a full parser or proof of logical
equivalence. Wider negation, morphology and out-of-domain behavior need testing.

A causal control kept the same facts, feature-exposure state, operator evidence
and explicit byte budget but froze the initial encoder weights. It scored 9/24
(37.5%); lexical feature matching scored 12/24 (50%); learned weights scored
23/24. This attributes a measured gain to parameter updates within this fixture,
not to a larger memory budget or a hidden pretrained model. The ordinary
untrained encoder scored 8/24 (33.3%).

Earlier trials are preserved. The first encoder reached 17/24 and failed the
acceptance criteria. A later model passed ranking/precision but failed
underspecification and negation guards. Criteria were not lowered to accept
them. Later development-only variants reduced feature collisions and excluded
unobserved feature noise; general admission rules fixed the identified failures.
No global model-quality, intelligence, competitor, speed or energy claim follows.

## Correctness and bounded state

The final component passed 30 core checks twice, including independent central
finite-difference gradient validation, exact fallback, ambiguity, typed links,
corrections/deletion/eviction, concurrent updates, checkpoint corruption, and a
concurrent-writer regression proving ranking/admission/returned facts form one
consistent locked read. Semantic query/ranking calls do not update stored-fact
recency; owner writes and explicit recall_exact touches control that metadata.
Ten FAIE agent-interface checks passed twice with a scripted client, covering
recall, current corrected values, relations, malformed arguments, abstention and
the complete existing agent tool loop. The tools cannot create facts, train the
encoder, or grant workspace write permission. Owner APIs perform those operations.
This does not establish that every language model will use the tools correctly.

At the selected 4,096-feature / 64-dimension configuration with 16 fact slots and
32 relation slots, explicit persistent buffers total 2,141,953 bytes. That counts
weights, gradient scratch, exact arenas and indexes, record generations, feature
exposure, distinguishing-evidence bits and operator evidence. It is not process
RSS, caller-owned records, transient Python objects or total disk usage.

Two finite budget trials each performed 5,000 feedback cycles after warm-up and
2,000 new-record/link eviction cycles. Buffers retained their identities and
sizes. Traced retained growth was 601 bytes; measured private growth in the final
release runs was 147,456 and 90,112 bytes. These trials do not prove arbitrary lifelong retention, absence
of interference on other tasks, or bounded LLM/KV-cache memory. Exact capacity is
still finite. The constructor caps combined explicit buffers at 64 MiB.

Checkpoints preserve encoder weights, observation/evidence state, generations,
exact facts and typed links. Framing, byte budgets, checksums and state validation
reject corruption and mismatched files. Saving refuses existing destinations.
Checksums are not authentication. Forget removes a retrievable fact and invalidates
its links; it does not mathematically untrain all prior influence on encoder weights.

## Integration and continuation

New opt-in entry point: tools/faie_semantic_agent.py. It uses the existing FAIE
agent with recall_memory and related_memory tools. No existing agent or server
entry point was modified. The demonstration checkpoint is explicitly controlled
test data, not personal user memory or a production knowledge base. The first
actual local-model smoke test timed out before any response at60 seconds. Numeric
server status showed active large-context work and a queued request. A later
status still showed active work (2,075 generated of60,159 maximum tokens), so
another inference was not submitted. Real LLM-driven tool use remains unverified;
the memory component and scripted existing-agent tool loop passed independently.

The owner CLI tools/faie_memory.py supplies a real-process learning path without
requiring an idle LLM server. It supports querying a checkpoint and applying a
bounded owner-asserted feedback file to a new checkpoint. A source description and
owner approval assertion are required; those declarations are not an external
truth verifier. Agent-facing tools cannot invoke the mutation API. Five CLI checks
passed twice, including actual encoder-weight changes, updated exact facts,
independent process restart, no-overwrite behavior and rejection of unapproved
feedback. New snapshots consume additional disk space. The original checkpoint
is preserved if feedback processing fails.

The primary LLM, its weights, service configuration and serving process have not
been changed or restarted. The original native first-layer checkpoint is retained.
No commit/push, external message, paid API or model download occurred. Brain/egg
geometry is still a separately unproven placement hypothesis.

Next quality work: independently authored/domain-validated larger training and
evaluation data, unseen-concept and compositional tests, stronger Arabic analysis,
verified feedback provenance, and continual-learning interference evaluations.
Native inference still needs layer-one Engram, compressed attention, bounded
KV/cache, later layers, final head and generation before its production gate.

Final-source evidence: semantic_learning_release_{1,2}.json,
semantic_confirmation_release_{1,2}.json, semantic_ablation_release_{1,2}.json,
semantic_core_release_{1,2}.json, semantic_agent_release_{1,2}.json,
semantic_budget_release_{1,2}.json and semantic_cli_release_{1,2}.json.
Earlier receipts remain historical records of the prior source iterations.
Live LLM request receipt: semantic_live_agent_1/result.json (timeout, not a pass).
