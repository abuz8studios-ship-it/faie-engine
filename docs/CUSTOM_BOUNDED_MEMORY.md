# Original FAIE bounded-memory baseline — 2026-11-16

Implemented an original exact-record memory arena and an experimental two-tier
retention policy. The module uses Python's standard library, fixed byte buffers,
bounded hash indexing, reusable slots, and explicit save/restore. It does not
import another engine, alter model weights or run in the active serving path.

## Verified behavior

The final source passed 49 correctness checks twice: 27 arena/state-machine checks
and 22 persistence checks. The arena check includes 6,000 operations against an
independent OrderedDict LRU oracle, forced full hash collisions, concurrent
updates, capacity admission, exact empty values/deletion, correction handling,
lease expiry and clock exhaustion. Persistence checks include independent
framing/integrity inspection, corruption and invalid-state rejection, no-overwrite
publication, and 1,000 post-reload operations per policy with identical decisions.

Typed keys store namespace, Arabic root, pattern, sense and exact surface as
separate exact UTF8 fields. The module preserves caller-supplied distinctions
including diacritics and code operators. It does not infer roots, translate,
understand senses, learn embeddings or merge synonymous records. Unknown exact
keys return no entry. All linguistic fixtures are hand-authored controls.

At capacity 64 with 128 key bytes and 128 value bytes per slot, total explicit
buffers are 20,264 bytes for either policy. This includes record headers/padding,
two bounded index tables and one replacement scratch slot. Keys and values must
fit the configured per-record limits; oversized writes are rejected before
storage mutation. No unbounded internal dictionary or replay log is retained.
Python object/lock overhead, caller-owned input/output records and process RSS
are separate. RSS was recorded in benchmark receipts. The constructor caps
explicit buffers at 64 MiB; the stress evidence below covers one fixed workload.

## Retention result, including the cost

Three fixed-seed equal-budget workload pairs were run twice under a predeclared
protocol. Sixteen old facts were each confirmed three times, then 256 new facts
arrived. Queries covered the old 16 plus the latest 64 new facts:

| Policy | Old facts retained | Latest 64 retained | Total query recall | Weighted recall* |
| --- | ---: | ---: | ---: | ---: |
| LRU | 0/16 | 64/64 | 80% | 50% |
| Two-tier | 16/16 | 48/64 | 80% | 87.5% |

*The protocol gives old facts weight 4 and new facts weight 1. This constructed
priority-weighted improvement is not increased exact capacity, intelligence or
compression. It trades recent-fact recall for reinforced old-fact recall. The
default remains LRU; the two-tier policy is experimental and not promoted into
an agent or inference loop.

Changed values immediately replace old values, increment revision, and reset
confirmation/protection. Protection requires repeated identical writes; reads
alone never confer it. A quota leaves an adaptation region. Leases eventually
expire: after 1,024 new updates, both policies retained all latest 64 facts and no
old anchors. Logical time advances on writes and successful touching reads;
it is not wall-clock time. Confirmation of a value is not verification of truth.

## Restart persistence

save_new(path) writes a same-directory temporary, flushes it, then publishes
without replacing an existing destination. Windows uses no-replace rename;
POSIX uses hard-link publication and fails if unsupported. load(path) bounds
metadata and buffers, verifies file length and digest, validates typed keys and
record state, and rebuilds the index. A checksum detects corruption; snapshots
are not authenticated or encrypted. Each file is bounded by its arena size;
creating multiple files consumes additional disk space. There is no automatic
snapshot history, external replay memory or persistent background process.

An initial snapshot check hit Windows sandbox hard-link denial. Publication
was changed to Windows no-replace rename, then all final gates passed twice.
Earlier receipts identify earlier source hashes; final receipts supersede them.

Final evidence: memory_arena_final_{1,2}.json,
memory_snapshot_final_{1,2}.json, memory_retention_final_{1,2}.json.

The measurement helper was subsequently corrected to cache Windows ctypes
counter types/API handles, avoiding new observer types at each sample. Final
retention receipts with that helper are memory_retention_meter_fixed_{1,2}.json;
the retention decisions are unchanged. The source arena itself did not change.

## Sustained-update evidence

Both policies underwent 50,000 update cycles after a 1,000-cycle warm-up, including
repeated confirmations and retrievals, twice. The same four underlying buffers
remained allocated at 20,264 bytes, with 64 live records. Each run stayed within
the predeclared retained-allocation and private-memory growth bounds. See
memory_budget_final_{1,2}.json for measured values and intermediate samples.
This is a finite exact-record workload; it does not establish bounded memory
for model inference, KV caches, snapshots retained by callers, or arbitrary runs.
Tracing overhead means its wall times are not production-speed measurements.

## Continuation

Next memory work: compare learned representations and typed sparse relations
against this exact baseline at equal total bytes, including correction and
recent/old recall controls. Sphere/egg geometry remains a separately ablated
placement hypothesis; no geometry or brain-equivalence gain is implemented.
No infinite-memory, Arabic-model compression, task-quality, speed or energy
improvement is established by these exact-record tests.

Inference continuation remains layer-one Engram, compressed attention, bounded
KV/cache, later layers, head/generation and whole-model gates. The original
first-layer path and rejected-FMA decision remain unchanged. No primary restart,
switch, weights/config/notices changes, commit or push occurred in this pass.
