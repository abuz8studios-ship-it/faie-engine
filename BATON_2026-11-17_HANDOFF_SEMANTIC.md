# FAIE continuation — 2026-11-17

## 1. Objective

Continue the user's independently implemented FAIE engine and learned semantic
memory. Learn from methods without copying rival implementation code or merely
renaming imported engines. Arabic root/pattern/sense/relations and bounded reusable
state are central goals. Preserve exact bytes and ambiguity; qualify compression,
quality and speed claims with evidence. General Arabic understanding, complete
native inference, 128K generation and superiority over rivals remain unfinished.

## 2. Current state

- Project: `E:\ABU\FAIE2`; branch `main`, HEAD `beccd5c`; **179 dirty entries** on
  handoff inspection. Preserve all existing changes. No commit/push was made.
- Working artifacts: `C:\Users\wirec\Documents\Codex\2026-11-16\re` (`work` staging,
  `outputs` deliverables/receipts). Windows PowerShell, Python 3.11. Project writes
  outside the writable roots require sandbox escalation; prior approvals succeeded.
- Live `http://127.0.0.1:8315/health`: `ok`, `deepseek-v4.1-flash`, context 65,536.
  Latest numeric `/status`: busy=true, queued=1, prompt_tokens=7,403, generated=0,
  max_tokens=58,125, elapsed_s=21.9. This is a snapshot, not a liveness guarantee.
- The primary serving process/backend was not replaced or restarted. The custom
  native path still ends at experimental layer0. Learned memory is a separate
  **opt-in FAIE component**, not default live-agent memory.
- No credentials are needed for the verified local APIs; do not expose secrets.

## 3. Decisions

- Keep primary serving and existing jobs intact. Do not stop an unknown job or
  cancel an unidentified queue entry. Queue identity is unverified.
- Memory learns a shared sparse-feature encoder with original supervised
  contrastive gradients. Exact facts stay authoritative; model guesses cannot
  become labels automatically. Root/pattern/sense annotations are supplied,
  **not inferred**. Relations are explicitly labeled, not discovered automatically.
- Default semantic-agent tools are read-only. Owner APIs/CLI supply feedback.
  Owner approval/source fields are declarations, not independent truth verification.
- Preserve platform/model notices and declared dependencies. No external
  publication, communication, spending, downloads of model weights or deployment
  is authorized by this handoff. No subagents were used; do not spawn without
  applicable authorization.

## 4. Completed work and evidence

**Learned semantic component:** `engine\ds41\faie_semantic_memory.py` includes
supervised encoder updates, observed-feature filtering, exact fallback, admission
guards, bounded typed links, generation-safe correction/eviction/forget, pruning
and version4 checkpoints. Recall is one locked operation; concurrent updates
cannot interleave ranking and admission. Standard-library runtime only.

Final-source gates passed **twice**:

| Gate | Result |
| --- | --- |
| Core correctness | 30 checks, including independent finite-difference gradients and concurrent read/write regression |
| FAIE agent interface | 10 scripted-client checks, including current values/links and forbidden model-side mutations |
| Owner CLI | 5 real-child-process checks, including parameter updates and independent-process checkpoint restore |
| Original controlled retrieval | 23/24 top1; 16/16 accepted correct at 16/24 coverage |
| Separate confirmation | 21/24 top1; 19/19 accepted correct at 19/24 coverage |
| Same-budget controls | Frozen weights with same exposure state 9/24; lexical features 12/24; learned weights 23/24 |
| Finite learning/eviction stress | 5,000 feedback cycles after warm-up + 2,000 eviction/link cycles; fixed 2,141,953 explicit bytes; traced retained growth601B; private growth147,456/90,112B |

All quality data are **self-authored, twelve known concepts**. Held-out phrases
were not used in gradients, but original test failures informed general guard
fixes. These are engineering controls, not a blind/public/general-Arabic benchmark.
Initial failed trials are preserved; acceptance criteria were not lowered.
Semantic scores are cosine similarities, not probabilities. Forget does not
undo every influence on learned weights. Geometry/egg benefits remain unproven.

Earlier verified foundations remain installed: exact bounded arena/persistence,
original numeric/quantized projections and complete experimental first layer.
Layer0 passed eight fixtures twice; worst relative L2 0.00115984323, lowest BF16
agreement80.0895%. The FMA candidate remains **rejected**: paired squared error
improved about3.79%, but BF16 disagreements increased32->33. Do not promote it.

## 5. Artifacts

Project files:

- `E:\ABU\FAIE2\engine\ds41\faie_memory_arena.py` — exact baseline.
- `E:\ABU\FAIE2\engine\ds41\faie_semantic_memory.py` — learned component.
- `E:\ABU\FAIE2\tools\faie_memory.py` — owner query/feedback CLI.
- `E:\ABU\FAIE2\tools\faie_semantic_tools.py` and `faie_semantic_agent.py` — opt-in
  tools/entry point using the unchanged `tools\faie_agent.py`.
- `E:\ABU\FAIE2\registry\semantic_memory\controlled_2026-11-17` — **demo-only**
  `facts.bin`, `edges.bin`, `encoder.bin`; twelve directed owner-labeled links.
- `E:\ABU\FAIE2\registry\source_provenance.json` — component hashes/dependencies.
- `E:\ABU\FAIE2\docs\LEARNED_SEMANTIC_MEMORY.md`, `CUSTOM_BOUNDED_MEMORY.md`,
  `NUMERICAL_DIAGNOSIS.md`, `BRAIN_GEOMETRY_RESEARCH.md`,
  `MODEL_BOUNDARY_CORRECTION.md`, `IMPLEMENTATION_POLICY.md` — scope and contracts.

In `C:\Users\wirec\Documents\Codex\2026-11-16\re\outputs`:

- `FAIE_LEARNED_SEMANTIC_MEMORY.md` — full results/limitations.
- `SEMANTIC_CHECKPOINT_INSTALL.json` — 18 current component files and current
  `evidence`; use `historical_evidence` only for prior iterations.
- `SEMANTIC_FINAL_VERIFICATION.json` — previous verification of66 installed files.
- `semantic_{core,learning,confirmation,ablation,budget,agent,cli}_release_1.json`
  and `_2.json` — **final-source receipts**. Matching scripts/fixtures are in
  `E:\ABU\FAIE2\bench`.
- `semantic_live_agent_1\result.json` and `events.jsonl` — actual live LLM attempt
  timed out at60.031s before a response; **not a successful model-tool test**.
- `FAIE_BOUNDED_MEMORY_PROGRESS.md`, `FAIE_FIRST_LAYER_PROGRESS.md` — older
  component details. Backups/rejected sources are under the task's `work` folder.

## 6. Open items, in order

1. Verify actual LLM-driven memory tool use once serving is idle. Scripted agent
   integration and real owner CLI learning passed; actual model tool use did not.
2. Expand domain-validated data, unseen concepts/composition, Arabic morphology,
   feedback provenance, OOD behavior and continual-learning interference tests.
   Current twelve-concept demo cannot establish general semantic understanding.
3. Native inference: layer-one Engram, compressed attention, bounded KV/cache,
   later layers, output head/generation and full-model quality/context gates.
4. Only then consider default integration, matched performance/energy comparisons,
   learned geometry and Arabic-first model architecture. No broad promotion yet.

The current external blocker is shared serving work; no user decision is needed
to continue safe CPU-side evaluation. Do not fabricate a completed live test.

## 7. Next-session instructions

Read this brief, project instructions, current `RESUME.md` and `LOG.md`. Check
Git/live state before writes. Verify current hashes from install receipts if
sources drifted. Preserve existing services, notices and the dirty checkout.

Quick CPU-only installed check (already passed; no LLM request):

```powershell
python E:\ABU\FAIE2\tools\faie_memory.py --checkpoint E:\ABU\FAIE2\registry\semantic_memory\controlled_2026-11-17 --query "source of water"
```

Expected: found=true, reason=learned, value=spring. Encoder weights are unchanged
by queries. Semantic ranking/query calls do not touch storage recency; owner
writes and explicit recall_exact calls control that metadata.

First useful integration action: inspect numeric `/status` fields only. If still
busy/queued, continue CPU-side work rather than enqueueing another model request.
When idle, rerun the opt-in agent with a **new receipts directory**:

```powershell
python E:\ABU\FAIE2\tools\faie_semantic_agent.py --model deepseek-v4.1-flash --workspace C:\Users\wirec\Documents\Codex\2026-11-16\re\work\semantic_live_workspace --memory-checkpoint E:\ABU\FAIE2\registry\semantic_memory\controlled_2026-11-17 --task "Call recall_memory with query source of water. Then output only fact.value from its result." --receipts C:\Users\wirec\Documents\Codex\2026-11-16\re\outputs\semantic_live_agent_2 --base-url http://127.0.0.1:8315/v1 --max-steps 3 --max-tokens 256 --timeout 60 --no-thinking
```

Verify an actual `recall_memory` tool-result event plus final answer `spring`;
a correct guessed answer without a tool call is insufficient. `completed_unverified`
is the existing agent status when no project verifier commands were supplied;
judge the tool flow separately. Do not restart the primary just to pass this test.

## 8. Usage ledger and efficiency

Reliable total model-call input/output/total tokens and cost are unavailable.
One recorded live smoke HTTP attempt timed out with no returned usage; this does
not establish zero generation or zero compute. Do not infer totals from chat size.

Evidenced repetition came from iterative source fixes, development variants and
repeated gates/handoff rewrites. Reduce repeat work by:

1. Use current receipt hashes and `semantic_*_release` results; do not rerun old
   discovery, failed models or every earlier benchmark without source drift.
2. Check queue state before inference; keep real probes small and isolated.
3. Keep development tuning separate from confirmation; batch independent reads,
   avoid giant tensor-map dumps, and write UTF8/normalized line endings explicitly.
