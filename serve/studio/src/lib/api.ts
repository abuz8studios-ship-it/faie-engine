// Every value the app shows comes from the FAIE2-FN server at request time: its OpenAI-compatible API, its studio
// pages (/bench/*, /studio/measurements) and the app's own read-only endpoints (/api/studio/*, serve/studio_api.py).

export class HttpError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function errorText(res: Response): Promise<string> {
  try {
    const j = await res.json();
    return (typeof j?.error === "string" ? j.error : j?.error?.message) || j?.message || res.statusText;
  } catch {
    return res.statusText || `HTTP ${res.status}`;
  }
}

export async function getJSON<T = any>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal, cache: "no-store" });
  if (!res.ok) throw new HttpError(res.status, await errorText(res));
  return res.json();
}

/** GET that also accepts a non-2xx JSON body (/health answers 503 with a body when no backend is up). */
export async function getJSONAny<T = any>(url: string, signal?: AbortSignal): Promise<{ status: number; body: T }> {
  const res = await fetch(url, { signal, cache: "no-store" });
  return { status: res.status, body: await res.json() };
}

// The control sidecar requires a same-origin token for all mutations.
// The legacy Studio server has no control endpoint and continues to work directly.
async function mutationHeaders(signal?: AbortSignal): Promise<Record<string, string>> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const response = await fetch("/api/studio/gpu-control", { cache: "no-store", signal });
  if (response.status === 404) return headers;
  if (!response.ok) throw new HttpError(response.status, "GPU controller is unavailable; request was not submitted");
  const state = await response.json();
  if (typeof state.csrf_token !== "string" || !state.csrf_token) throw new Error("GPU controller did not provide a request token");
  headers["X-FAIE-Control-Token"] = state.csrf_token;
  return headers;
}

export async function postJSON<T = any>(url: string, body: unknown = {}, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { method: "POST", headers: await mutationHeaders(signal), body: JSON.stringify(body), signal });
  const j = await res.json().catch(() => ({}));
  if (!res.ok) throw new HttpError(res.status, (typeof j?.error === "string" ? j.error : j?.error?.message) || j?.message || res.statusText);
  return j;
}

export interface TokenSplit {
  token_us?: number;
  gpu0_us?: number;
  gpu1_us?: number;
  handoffs_us?: number;
  forwards?: number;
  speculation?: { forwards_with_guesses: number; guesses: number; guesses_kept: number; rollbacks: number; plain_decoded: number };
}

export interface Timings {
  prompt_n?: number;
  cached_n?: number;
  prompt_ms?: number;
  prefilled_n?: number;
  prompt_per_second?: number;
  predicted_n?: number;
  predicted_ms?: number;
  predicted_per_second?: number;
  decode_mode?: string;
  token_split_us?: TokenSplit;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: string;
}

export interface StreamResult {
  tokens: number;
  clientTps: number;
  tokenCountKnown: boolean;
  ttftMs: number;
  totalMs: number;
  timings: Timings;
  usage?: { prompt_tokens: number; completion_tokens: number };
  text: string;
  reasoning: string;
  aborted: boolean;
  backend?: string | null;
  toolCalls: ToolCall[];
  finishReason?: string;
}

export interface StreamEvent {
  content: string;
  reasoning: string;
  n: number; // streamed deltas so far
  tMs: number; // since the request was sent
}

function mergeToolCall(acc: Map<number, ToolCall>, item: any, fallbackIndex: number) {
  const index = typeof item?.index === "number" ? item.index : fallbackIndex;
  const cur = acc.get(index) || { id: "", name: "", arguments: "" };
  if (item?.id) cur.id = String(item.id);
  const fn = item?.function || item;
  if (fn?.name) cur.name += fn.name;
  if (typeof fn?.arguments === "string") cur.arguments += fn.arguments;
  acc.set(index, cur);
}

/** Browser throughput uses server-reported completion tokens divided by total request time, including prefill. */
export async function streamChat(body: Record<string, unknown>, onDelta: (e: StreamEvent) => void, signal?: AbortSignal): Promise<StreamResult> {
  const t0 = performance.now();
  let tFirst: number | null = null;

  let n = 0;
  let final: any = null;
  let text = "";
  let reasoning = "";
  let aborted = false;
  let finishReason = "";
  const toolAcc = new Map<number, ToolCall>();
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: await mutationHeaders(signal),
    body: JSON.stringify({ ...body, stream: true }),
    signal,
  });
  if (!res.ok || !res.body) throw new HttpError(res.status, await errorText(res));
  const backend = res.headers.get("X-FN-Backend");
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i: number;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const ev = buf.slice(0, i);
        buf = buf.slice(i + 2);
        if (!ev.startsWith("data: ") || ev === "data: [DONE]") continue;
        const j = JSON.parse(ev.slice(6));
        if (j.error) throw new Error(j.error.message);
        if (j.timings || j.usage) final = { ...final, ...j, timings: j.timings ?? final?.timings, usage: j.usage ?? final?.usage };
        const choice = j.choices?.[0];
        if (choice?.finish_reason) finishReason = choice.finish_reason;
        const msgCalls = choice?.message?.tool_calls;
        if (Array.isArray(msgCalls)) msgCalls.forEach((item: any, idx: number) => mergeToolCall(toolAcc, item, idx));
        const dl = choice?.delta;
        if (!dl) continue;
        if (Array.isArray(dl.tool_calls)) dl.tool_calls.forEach((item: any, idx: number) => mergeToolCall(toolAcc, item, idx));
        const c: string = dl.content || "";
        const r: string = dl.reasoning_content || "";
        if (c || r) {
          const now = performance.now();
          if (tFirst === null) tFirst = now;

          n++;
          text += c;
          reasoning += r;
          onDelta({ content: c, reasoning: r, n, tMs: now - t0 });
        }
      }
    }
  } catch (e: any) {
    if (e?.name === "AbortError") aborted = true;
    else throw e;
  }
  const count = final?.usage?.completion_tokens;
  const tokenCountKnown = typeof count === "number" && Number.isFinite(count) && count >= 0;
  const tokens = tokenCountKnown ? count : 0;
  const totalMs = Math.round(performance.now() - t0);
  return {
    tokens,
    clientTps: tokenCountKnown && totalMs > 0 ? tokens / (totalMs / 1000) : 0,
    tokenCountKnown,
    ttftMs: tFirst !== null ? Math.round(tFirst - t0) : 0,
    totalMs,
    timings: final?.timings || {},
    usage: final?.usage,
    text,
    reasoning,
    aborted,
    backend,
    toolCalls: [...toolAcc.values()].filter((t) => t.name),
    finishReason,
  };
}
