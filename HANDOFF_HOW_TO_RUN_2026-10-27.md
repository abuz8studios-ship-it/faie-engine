# HANDOFF — how to run Qwen3.8-27B and Qwen3.8-Flash-Next on Pegasus (2026-10-27, 22:50 ET)

## 1. What is running right now (checked 22:49)

| What | State | Where |
|---|---|---|
| **Flash-Next server** (FAIE2-FN) | **RUNNING**, both GPUs, detached (survives Claude app updates) | `http://127.0.0.1:8310/v1`, PID in `E:\ABU\FAIE2\serve\logs\fn_server.pid` |
| GPU0 / GPU1 | 26.2 GB / 24.9 GB used (by the Flash-Next server, plus the desktop on GPU0) | |
| RAM | 58.9 GB available (Flash-Next pins its 28.8 GB n-gram table) | |
| 27B server (FAIE2) | **not running** (needs a free GPU) | port 8300 when started |
| OPC-1 (OPENCLAW-1 + its Ornith-35B / embed servers) | **not running** | restart: `C:\ABUZ8-Agents\ABUZ8-OPC-1\LAUNCH-OPTIMIZED.bat` |
| llama-server PID 44404 | running, CPU only (clm-encoder, Qwen3-8B embeddings, port 8090) | not touched |

## 2. The two models

| | **Qwen3.8-27B** (FAIE2) | **Qwen3.8-Flash-Next** (FAIE2-FN) |
|---|---|---|
| Engine | `engine\faie2.dll` | `engine\faie2fn.dll` |
| Weights | Q6_K 22.4 GB + DFlash2 drafter 2.1 GB | IQ3_XXS 47.3 GB + 28.8 GB n-gram table (RAM) |
| GPUs | **one** | **two** (or one, slower) |
| Port / model id | 8300 / `qwen3.8-27b-abliterated-faie2` | 8310 / `qwen3.8-flash-next-faie2fn` |
| Writing speed (one request) | **296 code / 301 structured** / 255 translation / 117 prose; 261–264 through the server; 178.6 under heavy thinking load | **168** on two cards; **37.6** on one card (with routing profile) |
| Prompt reading | 1,530–1,676 tok/s | 890 tok/s |
| 8-tool agent suite | 8/8 in 5.7 s | 8/8 in 7.4 s |
| Intelligence (Artificial Analysis index) | 34 | **40** |
| Last verified | 2026-10-26 (gates + server) | 2026-10-27 tonight (gates + server) |

Where "300" comes from: the 27B uses lossless speculative decoding (DFlash2 drafter in the engine), which pays off most on
code and structured text; prose is ~117. Flash-Next has no speculation yet (its MTP head is not downloaded), so 168 is
plain decoding. Both are greedy (temperature ignored) and serve one request at a time (others queue).

Rule of thumb: **27B = fastest, fits one card. Flash-Next = smartest, needs both cards for speed.**

## 3. Three ways to run them (pick one; run the commands in your own PowerShell window)

Commands started from your own terminal are not killed by Claude app updates. If Claude starts a long-lived server, it
uses `detach.ps1` (Task Scheduler) for the same reason:
`detach.ps1 -Name faie2fn -Cmd E:\ABU\FAIE2\serve\fn_server_detached.cmd`. Since 2026-10-28 it runs jobs with no window
(`-Hidden` is still accepted and changes nothing; `-Visible` brings a window back). A visible window titled
`C:\WINDOWS\system32\cmd.exe` is the server's console: closing it kills the server with no traceback (that is how :8310
died 2026-10-28 13:12). Never edit `fn_server_detached.cmd` while a server it started is running:
cmd.exe re-reads the edited file at its old byte offset when python exits and can start a second server.

### Mode A — Smartest: Flash-Next on both GPUs (current)
```
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1          # start (~30 s)
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1 -Stop    # stop
```
Uses both GPUs and ~29 GB of pinned RAM; nothing else fits on the GPUs.

### Mode B — Fastest: 27B on one GPU, the other GPU free (e.g. OPC-1 back)
```
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1 -Stop
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_faie2.ps1 -Gpu 0   # 27B on GPU0, port 8300 (~10 s)
C:\ABUZ8-Agents\ABUZ8-OPC-1\LAUNCH-OPTIMIZED.bat                                    # OPC-1 (its Ornith-35B uses GPU1)
```

### Mode C — Both models at once: 27B on GPU1 + Flash-Next one-card on GPU0
```
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1 -Stop
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_faie2.ps1 -Gpu 1
powershell -ExecutionPolicy Bypass -File E:\ABU\FAIE2\serve\serve_fn.ps1 -Config E:\ABU\FAIE2\serve\fn_backends.onecard.json
```
27B at full speed on 8300 and Flash-Next at ~37 tok/s on 8310 (one card, ~19 GB pinned RAM). Flash-Next goes on GPU0
because GPU0's slot is PCIe 5.0 x8 and GPU1's is 4.0 x8 (one-card mode streams experts over PCIe). **Not yet run as a
pair**: each half was measured alone; the `-Gpu` option of `serve_faie2.ps1` is new tonight.

## 4. Using them (any OpenAI-compatible client)

Base URL `http://127.0.0.1:8300/v1` (27B) or `http://127.0.0.1:8310/v1` (Flash-Next); API key: any non-empty string.
```
curl.exe http://127.0.0.1:8310/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"qwen3.8-flash-next-faie2fn\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":200}"
```
```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8310/v1", api_key="local")
r = c.chat.completions.create(model="qwen3.8-flash-next-faie2fn", messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)
```
- Tools: send OpenAI `tools`; calls come back as `tool_calls` (8/8 suite on both).
- Thinking is on by default; its text comes back in `reasoning_content`. To turn it off send
  `"chat_template_kwargs": {"enable_thinking": false}`.
- Streaming: `"stream": true` (SSE). Context: 16,384 tokens by default (`-Ctx 32768` to raise it).
- Health: `curl.exe http://127.0.0.1:8310/health` → `{"status": "ok", ...}`.

## 5. OPC-1 and Hermes
Not pointed at either server yet (their configs were not touched). In each one's OpenAI-compatible provider settings: base
URL as above, the model id from section 2, any API key. Write down the old values first so you can roll back. Details:
`E:\ABU\FAIE2\SHIPLOG_FN_SERVING_2026-10-27.md`, Step 5.

## 6. Proof files
- Flash-Next gates and benches: `E:\ABU\FAIE2\flashnext\gates_20261027\` (bit-identical, oracle, quant, prefill, bench,
  one-card runs, routing profile). Full report: `E:\ABU\FAIE2\FN_REPORT_2026-10-27.md`.
- Aisha's server proofs: `E:\ABU\factory\staging\fn-server\` (+ `DONE.md`).
- 27B: `DESIGN.md` §5 (phases 2–5, Phase A/B), `serve\tools_faie2_pf64.json`, memory ledger `project_faie2_qwen38_engine`.

## 7. Changed tonight (besides the report)
`serve\serve_faie2.ps1`: new `-Gpu` option, health probe via curl.exe. `serve\serve_fn.ps1`: `-OneCard`, curl.exe probe.
New: `serve\fn_backends.onecard.json`, `serve\fn_server_detached.cmd`, `serve\fn_proofs.ps1`, `flashnext\one_card_fn.py`.

## 8. Open items
1. Public GitHub branch `claude/bold-babbage-lrtqax` (faie2-flashnext) still exists; delete needs your OK.
2. Mode C has not been run as a pair yet.
3. Faster one-card Flash-Next (miss-gather over PCIe, est. 85–95 tok/s) and Flash-Next speculation (MTP head, 4.14 GB
   download needs your OK).
4. Pointing OPC-1 / Hermes at 8300 or 8310.
