import { useEffect, useRef, useState } from "react";
import { Button } from "@fluentui/react-components";
import { Add24Regular, ArrowSync24Regular, Send24Regular, Stop24Regular } from "@fluentui/react-icons";
import { streamChat, type StreamResult, type ToolCall } from "../lib/api";
import { decideShell, execTool } from "../lib/desk";
import { endStream, live, setMeasuredSplit, startStream, subscribe, tick, type SplitSource } from "../lib/live";
import { useStored } from "../lib/hooks";
import { useSettings } from "../lib/settings";
import { Markdown } from "../components/Markdown";
import { GaugePipe } from "../components/Gauge";
import { Card, KV } from "../components/ui";

interface ToolTrace {
  id: string;
  name: string;
  arguments: string;
  result?: string;
  pending?: boolean;
  denied?: boolean;
}
interface Msg {
  role: "user" | "assistant" | "tool";
  content: string;
  reasoning?: string;
  model?: string;
  tools?: ToolTrace[];
  stats?: { tokens: number; tps: number; tokenCountKnown?: boolean; ttft: number; mode: string; spec?: { guesses: number; guesses_kept: number; rollbacks: number } };
}
interface Conv {
  id: string;
  title: string;
  msgs: Msg[];
}
interface ModelOption {
  id: string;
  name?: string;
  display_name?: string;
  description?: string;
  readiness?: string;
}
const readyModel = (option: ModelOption) => !option.id.startsWith("faie:") || !option.readiness || option.readiness === "ready";

const SAMPLES = [
  "Explain how speculative decoding stays lossless",
  "Write a Rust function that merges two sorted vectors",
  "Summarize the trade-offs of tensor vs pipeline parallelism",
  "Draft a cold email for a local-AI consulting offer",
];

export function Chat() {
  const { settings } = useSettings();
  const [convs, setConvs] = useStored<Conv[]>("f2.convs", []);
  const [cur, setCur] = useStored<string | null>("f2.cur", null);
  const [model, setModel] = useStored<string>("f2.chat.selected-model", "");
  const [models, setModels] = useState<ModelOption[]>([]);
  const [modelsError, setModelsError] = useState("");
  const [modelsLoading, setModelsLoading] = useState(true);
  const [refreshModels, setRefreshModels] = useState(0);
  const [inp, setInp] = useState("");
  const [thinking, setThinking] = useState(settings.thinking);
  const [maxTokens, setMaxTokens] = useState(settings.maxTokens);
  const [toolsOn, setToolsOn] = useState(false);
  const [shellWait, setShellWait] = useState<{ id: string; command: string; cwd?: string } | null>(null);
  const shellResolve = useRef<((approve: boolean) => void) | null>(null);
  const [busy, setBusy] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [, setPaint] = useState(0);
  const [, setHud] = useState(0);
  const ctrl = useRef<AbortController | null>(null);
  const sending = useRef(false);
  const pending = useRef(false);
  const boxRef = useRef<HTMLDivElement>(null);
  const conv = convs.find((c) => c.id === cur) || null;
  const selectedModel = models.find((option) => option.id === model);
  const modelReady = Boolean(selectedModel && readyModel(selectedModel) && !modelsError);
  const modelLabel = selectedModel?.display_name || selectedModel?.name || model;

  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    let request: AbortController | null = null;
    const load = async () => {
      request = new AbortController();
      const timeout = setTimeout(() => request?.abort(), 10000);
      try {
        const response = await fetch("/v1/models", { cache: "no-store", signal: request.signal });
        if (!response.ok) throw new Error(`Model discovery failed (${response.status}).`);
        const body = await response.json();
        if (!Array.isArray(body?.data) || body.data.some((value: unknown) => !value || typeof (value as ModelOption).id !== "string")) throw new Error("The server returned an invalid model list.");
        const next: ModelOption[] = body.data.map((value: ModelOption) => ({
          id: value.id,
          name: typeof value.name === "string" ? value.name : undefined,
          display_name: typeof value.display_name === "string" ? value.display_name : undefined,
          description: typeof value.description === "string" ? value.description : undefined,
          readiness: typeof value.readiness === "string" ? value.readiness : undefined,
        }));
        if (!alive) return;
        setModels(next);
        setModelsError("");
        setModel((current) => current || next.find((option) => option.id.startsWith("faie:") && option.readiness === "ready")?.id || next.find(readyModel)?.id || next[0]?.id || "");
      } catch (e) {
        if (alive) setModelsError(e instanceof Error && e.name !== "AbortError" ? e.message : "Model discovery timed out. Check the selected worker and refresh.");
      } finally {
        clearTimeout(timeout);
        if (alive) { setModelsLoading(false); timer = setTimeout(load, 5000); }
      }
    };
    void load();
    return () => { alive = false; clearTimeout(timer); request?.abort(); };
  }, [refreshModels, setModel]);
  useEffect(() => () => { ctrl.current?.abort(); }, []);
  useEffect(() => subscribe(() => setHud((n) => n + 1)), []);

  const paint = () => {
    pending.current = false;
    setPaint((n) => n + 1);
    const box = boxRef.current;
    if (box && box.scrollHeight - box.scrollTop - box.clientHeight < 400) box.scrollTop = box.scrollHeight;
  };
  const schedule = () => {
    if (!pending.current) {
      pending.current = true;
      requestAnimationFrame(paint);
    }
  };

  const newConv = () => {
    if (busy) return;
    const c: Conv = { id: Date.now().toString(36), title: "New chat", msgs: [] };
    setConvs((p) => [c, ...p].slice(0, 50));
    setCur(c.id);
  };


  const waitForShell = (item: { id: string; command: string; cwd?: string }) =>
    new Promise<boolean>((resolve) => {
      shellResolve.current = resolve;
      setShellWait(item);
    });

  const send = async (text?: string) => {
    if (sending.current || busy) {
      ctrl.current?.abort();
      if (shellResolve.current) {
        shellResolve.current(false);
        shellResolve.current = null;
        setShellWait(null);
      }
      return;
    }
    const content = (text ?? inp).trim();
    if (!content || !modelReady) return;
    sending.current = true;
    let list = convs;
    let active = conv;
    if (!active) {
      active = { id: Date.now().toString(36), title: content.slice(0, 48), msgs: [] };
      list = [active, ...list].slice(0, 50);
    } else if (active.title === "New chat") {
      active = { ...active, title: content.slice(0, 48) };
      list = list.map((c) => (c.id === active!.id ? active! : c));
    }
    const user: Msg = { role: "user", content };
    const asst: Msg = { role: "assistant", content: "", reasoning: "", model, tools: [] };
    active = { ...active, msgs: [...active.msgs, user, asst] };
    list = list.map((c) => (c.id === active!.id ? active! : c));
    setConvs(list);
    setCur(active.id);
    setInp("");
    setBusy(true);
    setStreaming(true);
    startStream();
    ctrl.current = new AbortController();
    const persist = (next: Msg) => {
      setConvs((p) => p.map((c) => (c.id === active!.id ? { ...c, msgs: [...active!.msgs.slice(0, -1), { ...next }] } : c)));
    };
    try {
      const builtin = [
        { type: "function", function: { name: "fs_list", description: "List files and folders inside an allow-listed filesystem root.", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
        { type: "function", function: { name: "fs_read", description: "Read a text file inside an allow-listed filesystem root.", parameters: { type: "object", properties: { path: { type: "string" }, max_bytes: { type: "integer" } }, required: ["path"] } } },
        { type: "function", function: { name: "fs_write", description: "Write a text file inside an allow-listed filesystem root.", parameters: { type: "object", properties: { path: { type: "string" }, content: { type: "string" } }, required: ["path", "content"] } } },
        { type: "function", function: { name: "web_fetch", description: "Fetch a public http or https URL. Does not send cookies or credentials.", parameters: { type: "object", properties: { url: { type: "string" } }, required: ["url"] } } },
        { type: "function", function: { name: "shell", description: "Request a local shell command. It is not run until the operator approves it in Studio.", parameters: { type: "object", properties: { command: { type: "string" }, cwd: { type: "string" } }, required: ["command"] } } },
      ];
      const wireAll = (msgs: Msg[]) => {
        const out: any[] = [];
        for (const m of msgs) {
          if (m.role === "tool") continue;
          if (m.role === "assistant" && m.tools && m.tools.length) {
            out.push({
              role: "assistant",
              content: m.content || "",
              tool_calls: m.tools.map((t) => ({ id: t.id, type: "function", function: { name: t.name, arguments: t.arguments } })),
            });
            for (const t of m.tools) {
              if (t.result != null) out.push({ role: "tool", tool_call_id: t.id, content: t.result });
            }
          } else {
            out.push({ role: m.role, content: m.content });
          }
        }
        return out;
      };
      let guard = 0;
      while (guard < 8) {
        guard += 1;
        asst.content = asst.content || "";
        const r: StreamResult = await streamChat(
          {
            model,
            max_tokens: maxTokens,
            fn_decode: settings.decode,
            chat_template_kwargs: { enable_thinking: thinking },
            messages: wireAll(active.msgs.slice(0, -1)),
            ...(toolsOn ? { tools: builtin, tool_choice: "auto" } : {}),
          },
          (e) => {
            asst.content += e.content;
            asst.reasoning = (asst.reasoning || "") + e.reasoning;
            tick(performance.now());
            schedule();
          },
          ctrl.current.signal,
        );
        const calls: ToolCall[] = r.toolCalls || [];
        const sp = r.timings.token_split_us;
        asst.stats = {
          tokens: (asst.stats?.tokens || 0) + r.tokens,
          tps: r.clientTps,
          tokenCountKnown: r.tokenCountKnown,
          ttft: asst.stats?.ttft || r.ttftMs,
          mode: model.startsWith("faie:") ? "greedy" : r.timings.decode_mode || settings.decode,
          spec: sp?.speculation,
        };
        if (!calls.length || r.aborted || !toolsOn) {
          endStream(r.clientTps, asst.stats.mode, sp, r.tokenCountKnown);
          persist(asst);
          break;
        }
        const traces: ToolTrace[] = calls.map((c, i) => ({
          id: c.id || `call_${i}`,
          name: c.name,
          arguments: c.arguments || "{}",
          pending: true,
        }));
        asst.tools = [...(asst.tools || []), ...traces];
        persist(asst);
        for (const tr of traces) {
          let args: Record<string, unknown> = {};
          try { args = JSON.parse(tr.arguments || "{}"); } catch { args = { raw: tr.arguments }; }
          if (tr.name === "shell") {
            const req = await execTool("shell", args);
            if (!req?.ok || !req.id) {
              tr.result = JSON.stringify(req);
              tr.pending = false;
              persist(asst);
              continue;
            }
            const approved = await waitForShell({ id: req.id, command: req.command || String(args.command || ""), cwd: req.cwd });
            setShellWait(null);
            shellResolve.current = null;
            if (!approved) {
              await decideShell(req.id, false).catch(() => {});
              tr.denied = true;
              tr.pending = false;
              tr.result = "Denied by the operator. The command was not run.";
              persist(asst);
              continue;
            }
            const decided = await decideShell(req.id, true);
            tr.pending = false;
            tr.result = JSON.stringify(decided.item || decided, null, 2);
            persist(asst);
          } else {
            const result = await execTool(tr.name, args);
            tr.pending = false;
            tr.result = JSON.stringify(result, null, 2);
            persist(asst);
          }
        }
        // Continue the loop so the model can see tool results.
        persist(asst);
      }
    } catch (e: any) {
      if (e?.name !== "AbortError") {
        asst.content += `\n\n**Error:** ${e?.message || e}`;
        endStream(0, "error");
        persist(asst);
      } else {
        endStream(0, "stopped");
        persist(asst);
      }
    } finally {
      sending.current = false;
      setBusy(false);
      setStreaming(false);
      setShellWait(null);
      setPaint((n) => n + 1);
    }
  };

  const last = live.last;
  const split: SplitSource | null = live.split;
  return (
    <div className="chatwrap">
      <div className="convscol">
        <Button appearance="secondary" icon={<Add24Regular />} onClick={newConv}>
          New chat
        </Button>
        {convs.map((c) => (
          <button key={c.id} className={"conv" + (c.id === cur ? " on" : "")} onClick={() => !busy && setCur(c.id)}>
            {c.title}
          </button>
        ))}
      </div>
      <div className="thread">
        <div className="card" style={{ marginBottom: 14 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <label htmlFor="chat-model" style={{ fontWeight: 600 }}>Inference worker</label>
            <select id="chat-model" value={model} disabled={busy || models.length === 0} onChange={(event) => setModel(event.target.value)} style={{ flex: 1, minWidth: 180, maxWidth: "100%" }}>
              {!model && <option value="">{modelsLoading ? "Discovering models…" : "No models available"}</option>}
              {model && !selectedModel && <option value={model}>Unavailable: {model}</option>}
              {models.map((option) => <option key={option.id} value={option.id}>{option.display_name || option.name || option.id}{readyModel(option) ? "" : ` (${option.readiness || "loading"})`}</option>)}
            </select>
            <Button size="small" appearance="subtle" icon={<ArrowSync24Regular />} disabled={busy} onClick={() => setRefreshModels((value) => value + 1)} aria-label="Refresh inference workers">Refresh</Button>
          </div>
          <p className="dim" style={{ margin: "7px 0 0", fontSize: 12 }} dir="auto">{selectedModel?.description || (selectedModel ? `Requests are routed to ${model}. Selection never silently falls back to another worker.` : "Start a configured worker in GPU control, then select its model here.")}</p>
          {modelsError && <p className="warn" role="alert" style={{ margin: "7px 0 0" }}>{modelsError}</p>}
          {!modelsError && model && !selectedModel && <p className="warn" role="status" style={{ margin: "7px 0 0" }}>The selected worker is unavailable. Restart it or choose another model before sending.</p>}
          {!modelsError && selectedModel && !readyModel(selectedModel) && <p className="warn" role="status" style={{ margin: "7px 0 0" }}>The selected worker is {selectedModel.readiness}. Sending is paused until model readiness is verified.</p>}
        </div>
        <div className="msgs" ref={boxRef}>
          {!conv || conv.msgs.length === 0 ? (
            <div className="empty">
              <div>
                <h2>{modelLabel || "Choose an inference worker"}</h2>
                <div>{modelReady ? "Send a message to your selected model." : "Model availability is reported by the server."}</div>
                <div className="chips">
                  {SAMPLES.map((s) => (
                    <button key={s} className="chip" disabled={!modelReady || busy} onClick={() => send(s)}>
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            conv.msgs.map((m, i) =>
              m.role === "user" ? (
                <div key={i} className="msg user">
                  <div className="body" dir="auto">{m.content}</div>
                </div>
              ) : (
                <div key={i} className="msg assistant">
                  {m.reasoning ? (
                    <details className="think">
                      <summary>Thinking</summary>
                      <div>{m.reasoning}</div>
                    </details>
                  ) : null}
                  <Markdown text={m.content || ""} streaming={streaming && i === conv.msgs.length - 1} />
                  {(m.tools || []).map((tr) => (
                    <div key={tr.id} className="tool-card">
                      <div className="tool-name">{tr.name}{tr.pending ? " · running" : tr.denied ? " · denied" : ""}</div>
                      <div className="mono dim" style={{ whiteSpace: "pre-wrap", maxHeight: 160, overflow: "auto" }}>{tr.arguments}</div>
                      {tr.result && <div className="mono" style={{ whiteSpace: "pre-wrap", maxHeight: 200, overflow: "auto", marginTop: 6 }}>{tr.result}</div>}
                    </div>
                  ))}
                  {m.model && <div className="meta"><span>Worker: {m.model}</span></div>}
                  {m.stats && (
                    <div className="meta">
                      <span>{m.stats.tokenCountKnown ? `${m.stats.tokens} server-reported tokens` : "Token count unavailable or unverified"}</span>
                      {m.stats.tokenCountKnown && <span>{m.stats.tps.toFixed(1)} output tok/s end-to-end</span>}
                      <span>first token {m.stats.ttft} ms</span>
                      <span>{m.stats.mode}</span>
                      {m.stats.spec && (
                        <span>
                          kept {m.stats.spec.guesses_kept}/{m.stats.spec.guesses} guesses
                        </span>
                      )}
                    </div>
                  )}
                </div>
              ),
            )
          )}
        </div>
        {shellWait && (
          <div className="approve-bar" role="alertdialog">
            <div style={{ flex: 1 }}>
              <b>Approve shell command?</b>
              <div className="mono" style={{ marginTop: 4 }}>{shellWait.command}</div>
              {shellWait.cwd && <div className="dim">cwd {shellWait.cwd}</div>}
            </div>
            <Button appearance="secondary" onClick={() => shellResolve.current?.(false)}>Deny</Button>
            <Button appearance="primary" onClick={() => shellResolve.current?.(true)}>Approve and run</Button>
          </div>
        )}
        <div className="composer">
          <div className="box">
            <textarea
              rows={1}
              dir="auto"
              value={inp}
              placeholder={modelReady ? `Message ${modelLabel}` : "Select an available model to send"}
              onChange={(e) => setInp(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <div className="bar">
              <span className="dim" style={{ fontSize: 12 }}>
                {model.startsWith("faie:") ? "Independent FAIE worker" : settings.decode === "spec" ? "Speculative" : settings.decode === "plain" ? "Plain" : "Host loop"} · worker settings apply
              </span>
              <label className="tog">
                <input type="checkbox" checked={thinking} onChange={(e) => setThinking(e.target.checked)} /> Thinking
              </label>
              <label className="tog">
                <input type="checkbox" checked={toolsOn} onChange={(e) => setToolsOn(e.target.checked)} /> Tools
              </label>
              <label className="tog">
                Max <input type="number" value={maxTokens} min={16} max={15000} onChange={(e) => setMaxTokens(parseInt(e.target.value, 10) || settings.maxTokens)} style={{ width: 76 }} />
              </label>
              <span className="grow" />
              <Button appearance="primary" disabled={!busy && (!modelReady || !inp.trim())} icon={busy ? <Stop24Regular /> : <Send24Regular />} onClick={() => send()}>
                {busy ? "Stop" : "Send"}
              </Button>
            </div>
          </div>
        </div>
      </div>
      <aside className="hud">
        <Card title="Live speed">
          <GaugePipe />
        </Card>
        <Card title="Token path">
          {split ? (
            <KV
              rows={[
                [<span key="g0" style={{ color: "var(--gpu0)" }}>GPU0</span>, `${split.split.gpu0_us} µs`],
                [<span key="h" style={{ color: "var(--hop)" }}>Both hand-offs</span>, `${split.split.handoffs_us} µs`],
                [<span key="g1" style={{ color: "var(--gpu1)" }}>GPU1</span>, `${split.split.gpu1_us} µs`],
                ["Source", <span key="s" className="dim">{split.source}</span>],
              ]}
            />
          ) : (
            <span className="dim">Stream a response to measure the live split.</span>
          )}
        </Card>
        <Card title="Last response">
          {!last ? (
            <span className="dim">–</span>
          ) : (
            <KV
              rows={[
                ["End-to-end speed", last.tokenCountKnown ? `${last.tps.toFixed(1)} output tok/s` : "unavailable"],
                ["Mode", last.mode],
              ]}
            />
          )}
        </Card>
      </aside>
    </div>
  );
}

export function useMeasuredSplit() {
  useEffect(() => {
    fetch("/studio/measurements", { cache: "no-store" })
      .then((r) => r.json())
      .then((m) => {
        const runs = (m?.decode?.runs || []).filter((x: any) => x.mode === "chain" && x.split_us?.gpu1_us);
        if (runs.length) {
          const r = runs[runs.length - 1];
          setMeasuredSplit({ split: r.split_us, source: `decode benchmark, run ${r.run} (${r.tok_s} tok/s)` });
        }
      })
      .catch(() => {});
  }, []);
}
