# FAIE2-FN SHIPLOG

Dated blocks, ready to paste into the session ledger. Built in a cloud session with no GPU and no access to Pegasus:
everything below marked **measured on Pegasus: no** still has to run there (run sheet at the end). No speed in this
file was measured on GPUs unless it says so.

## 2026-10-27 · Step 1 · Batched prefill: pipelined across the two cards (`engine/faie2fn.cu`)

- **What:** `fn_prefill(tokens, n, argmax_all, logits_last)` queues every 8-token block of a prompt at once. GPU0 runs
  block k+1 while GPU1 runs block k (until now `forward()` waited for GPU1 after every block, so each card idled while
  the other worked). Two pinned mailboxes and token boxes alternate by block; GPU0 overwrites mailbox b only after
  GPU1 finished block k-2, the host refills token box b only after GPU0 finished block k-2. Blocks whose outputs
  nobody asked for skip the final mixer + LM head (437 MB read per block; writes no state).
- **Why this and not 64-token forwards:** it changes no kernel. The 8-token kernels, their FMA order and the 1/8-token
  batch invariance stay as they are, so the pipelined prefill must give `forward()`'s bits by construction.
- **Also:** `fn_snapshot_alloc/save/load` (recurrent state per layer: DeltaNet conv + S, n-gram conv history; K/V and
  indexer keys are positional) for the server's prefix cache; `fn_max_tokens`, `fn_max_ctx`.
- **Verified here:** compiles with nvcc 13.1.115 for sm_120 (same toolkit as `build_fn.ps1`; Windows API stubbed for
  the check). **Device code unchanged:** cubin md5 `aa8393aed1f6d5b6b094c413424e222a` before and after (no
  `-lineinfo`); with `-lineinfo` all 92 `.text` (SASS) sections are byte-identical, only `.debug_line` moved. So no
  kernel changed and `pdl_audit_fn.py` must report what it reported before.
- **Gate written:** `flashnext/prefill_gate_fn.py`: token-by-token reference vs 8-token forwards vs `fn_prefill`
  (all outputs / last logits only / n-1 + first decode) vs snapshot load, all bit for bit, plus 32 greedy tokens of
  continuation; then the median tok/s of 8-token forwards vs `fn_prefill` in the same process, against 480. Its
  control flow was checked against a stub engine: PASS on a correct engine, FAIL with the first differing position
  when a block hand-off or a snapshot is broken.
- **Measured on Pegasus: no.** Expectation, not a measurement: up to ~2x when the two cards' halves take similar
  time (GPU0 26 layers, GPU1 22 layers + head).

## 2026-10-27 · Step 2 · OpenAI-compatible server on 127.0.0.1:8310 (`serve/fn_server.py`)

- `/v1/models`, `/v1/chat/completions` (stream + tool calls + reasoning split), `/v1/completions`, `/completion`,
  `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/props`: the shape of `serve/faie2_server.py` (27B line),
  same `Stream` split and tool-call parsing (now both Qwen formats: `<function=..><parameter=..>` and JSON).
- Prefix cache as in the 27B server: live state, or snapshots at the end of the system block and the start of the
  generation prompt. Prompts are read with `fn_prefill` when the DLL has it, else 8-token forwards: **the server also
  runs on the current DLL**, without pipelining and snapshots (live-state reuse only).
- Greedy by default (`system_fingerprint: faie2fn-greedy`); `--sampling honor` samples on the host from the logits.
- Loopback only: any `--host` other than 127.0.0.1/localhost is refused. `serve_fn.ps1` stops only the PID it wrote,
  and only if that process is python running `fn_server.py`.
- Fixed on the way (also present in the 27B `Stream`): a UTF-8 character held back at the very end of generation
  was dropped; `Stream.flush()` now takes it.
- **Verified here:** 22 offline tests (`serve/tests`, fake engine with the real backend code, tiny GGUF tokenizer):
  pass, and fail when the snapshot lookup or the XML tool parser is broken on purpose. The real `fn_server.py`
  process on port 8310: `curl /v1/models`, chat, streaming chat, and `serve/test_tools.py` 8/8 through it with a
  scripted upstream (wire format only, not the model).
- **Measured on Pegasus: no** (curl + 8-tool suite against the real engine: run sheet).

## 2026-10-27 · Step 3 · One front door, backends as plugins (`serve/fn_backends/`)

- Registry + two plugin types: `faie2fn` (this engine) and `openai` (llama.cpp `llama-server`, Modular MAX
  `max serve`, vLLM, or a cloud API with the user's own key). Config: `serve/fn_backends.example.json`.
- Routing by `model`; unknown ids go to the default; a down backend falls back to the first available local
  backend marked `fallback`; header `X-FN-Backend` names who answered.
- **Cloud is never automatic:** a cloud backend cannot be the default, is never a fallback, needs its key in an
  environment variable, makes no network call at start, and with `free_only` (default) refuses upstream ids without
  `:free`. Nothing installs, starts or pays for anything.
- **MAX license:** not bundled, not shipped; the plugin only talks to a `max serve` the user installs. modular.com is
  outside this session's network allowlist, so the license text itself was not read. Search results: the 2025 terms
  made self-hosted commercial use on NVIDIA GPUs and CPUs free; a 2026 "MAX License" reportedly forbids commercial
  hosted-inference services built around MAX and redistributing modified source. README tells users to read it.
- The default config does not point at 58380 / 49012 / 44404.

## 2026-10-27 · Step 4 · Usable by others

- `serve/fn_gpucheck.py`: Windows, two compute-12.x GPUs, free VRAM (estimated from the measured footprint:
  47.5 GB + KV + snapshots + reserve), free RAM for the pinned n-gram table, both shards (sizes compared with the
  verified 47,342,144,896 / 28,800,138,432 bytes), the DLL. Every problem comes with what to do. The server runs it
  first and marks the engine down with that message (then falls back, or exits with code 2 if nothing can serve).
- `fn.py`: `FN_DLL` / `FN_MODEL` / `CUDA_PATH` instead of fixed paths (defaults unchanged for Pegasus).
  `build_fn.ps1`: finds any VS 2022 C++ install via vswhere and CUDA via `CUDA_PATH_V13_1` when the Pegasus paths
  do not exist (Pegasus takes the same path as before).
- `serve/fn_tok.py`: the 27B tokenizer, with a 60-line GGUF metadata reader instead of gguf-py (no llama.cpp checkout
  needed; never parses the tensor types). Checked against gguf-py's writer.
- README: exact install and run steps; model link (SC117 IQ3_XXS, Apache-2.0, downloaded by the user); fallback
  table. License stays MIT. `requirements.txt`: numpy, tokenizers, jinja2.

## 2026-10-27 · Step 5 · Pointing OPC-1 and Hermes at 8310 (steps only; their configs untouched)

1. Start the server and check it: `serve\serve_fn.ps1`, then `curl.exe http://127.0.0.1:8310/v1/models` and
   `py -3.11 serve\test_tools.py --url http://127.0.0.1:8310 --label fn` (expect 8/8; the 27B server's last run:
   8/8).
2. Write down each client's current endpoint, model and key (to roll back).
3. In each client's OpenAI-compatible provider settings: base URL `http://127.0.0.1:8310/v1`, model
   `qwen3.8-flash-next-faie2fn`, API key any non-empty string. (The exact file and field names depend on each
   client's config format, which this session could not see.)
4. Context: the server starts at 16,384 tokens. If a client's system prompt + tools + history can exceed that, start
   with `-Ctx 32768`. Over-long prompts get HTTP 400 `context_length_exceeded`, not a silent cut.
5. Concurrency: one request at a time; a client that fires parallel calls will see them queue.
6. Reasoning comes back in `reasoning_content`. A client that wants no thinking sends
   `chat_template_kwargs: {"enable_thinking": false}`.
7. Temperature is ignored (greedy) unless the server runs with `--sampling honor`.
8. Roll back: restore the values from step 2.

## Run sheet for Pegasus (in order)

```powershell
# 0. snapshot first (rule: before big edits)
$s = "F:\archive\FAIE2_snapshots\fn_pre_serving_$(Get-Date -Format yyyyMMdd_HHmmss)"
robocopy E:\ABU\FAIE2\engine "$s\engine" /E; robocopy E:\ABU\FAIE2\flashnext "$s\flashnext" /E; robocopy E:\ABU\FAIE2\serve "$s\serve" /E

# 1. is the live engine source the one this change was made on? (the 2026-10-27 00:12 build Aisha verified)
(Get-FileHash E:\ABU\FAIE2\engine\faie2fn.cu).Hash   # BF324FBAF23A7203F23AD34258B58F1FDE119AF98541EDBFD4C90325C6B5CB42 = yes
#    yes: copy engine\faie2fn.cu from this branch over it. no (edited since): merge the diff of engine/faie2fn.cu
#    (git diff 1a9c8d8 claude/bold-babbage-lrtqax -- engine/faie2fn.cu): two struct fields, enqueue_dev0/1 + capture
#    gain a mailbox index, fn_use_graphs drops the new graphs, new functions after fn_forward. No kernel is touched.
#    Copy flashnext\fn.py, flashnext\prefill_gate_fn.py and serve\ (fn_server.py, fn_backends\, fn_tok.py,
#    fn_gpucheck.py, serve_fn.ps1, tests\) next to the existing files; nothing of the 27B line is overwritten.

# 2. build, audit, gates
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\engine\build_fn.ps1
& 'C:\Program Files\Python311\python.exe' E:\ABU\FAIE2\flashnext\pdl_audit_fn.py      # expect the same list as before
$py = 'C:\Program Files\Python311\python.exe'; $bc = 'E:\ABU\FAIE2\flashnext\bitcmp_fn.py'
& $py $bc record "$s\old.npz" "$s\engine\faie2fn.dll"; & $py $bc record "$s\new.npz" E:\ABU\FAIE2\engine\faie2fn.dll
& $py $bc compare "$s\old.npz" "$s\new.npz"                                            # expect bit-identical
& 'C:\Program Files\Python311\python.exe' E:\ABU\FAIE2\flashnext\test_fn_quants.py
& 'C:\Program Files\Python311\python.exe' E:\ABU\FAIE2\flashnext\gate_fn_ref.py
& 'C:\Program Files\Python311\python.exe' E:\ABU\FAIE2\flashnext\bench_fn.py 160      # decode must stay 161-173
& 'C:\Program Files\Python311\python.exe' E:\ABU\FAIE2\flashnext\prefill_gate_fn.py 1024 5   # PREFILL GATE + median tok/s vs 480

# 3. server + proof
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1
curl.exe http://127.0.0.1:8310/v1/models
cd E:\ABU\FAIE2\serve; & 'C:\Program Files\Python311\python.exe' test_tools.py --url http://127.0.0.1:8310 --label fn
& 'C:\Program Files\Python311\python.exe' -m unittest discover -s E:\ABU\FAIE2\serve\tests
```

Check before step 3: the server loads ~48 GB across both cards. If Aisha's GPU jobs or the llama-servers hold VRAM,
`fn_gpucheck` reports it and the server does not load. It never stops anything to make room.
