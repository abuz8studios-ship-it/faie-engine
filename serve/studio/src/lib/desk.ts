import { getJSON, postJSON } from "./api";

export interface DeskKey {
  id: string;
  name: string;
  prefix: string;
  created?: string;
  last_used?: string | null;
  revoked?: boolean;
  requests?: number;
  secret?: string;
  warning?: string;
}

export interface DeskEndpoint {
  base_url: string;
  chat_completions: string;
  models: string;
  auth_header: string;
  require_key: boolean;
  note: string;
  cursor_example?: Record<string, string>;
}

export interface DeskClient {
  id: string;
  label: string;
  key_id?: string | null;
  key_prefix?: string | null;
  client?: string;
  ua?: string;
  requests: number;
  errors: number;
  avg_ms: number;
  last_t?: string;
  last_path?: string;
  last_status?: number;
  last_ms?: number;
  paths?: Record<string, number>;
  active?: boolean;
}

export interface DeskConfig {
  roots: string[];
  mcp: { id: string; name: string; command: string; args: string[]; enabled: boolean }[];
  require_key: boolean;
  builtin_tools: string[];
  data_dir: string;
  shell_timeout_s: number;
}


export async function deskInfo() {
  return getJSON<{ ok: boolean; endpoint: DeskEndpoint; config: DeskConfig; tools: unknown[]; probe: { installed: boolean } }>("/api/studio/desk/info");
}

export async function deskKeys() {
  return getJSON<{ ok: boolean; keys: DeskKey[]; endpoint: DeskEndpoint }>("/api/studio/desk/keys");
}

export async function createDeskKey(name: string) {
  return postJSON<{ ok: boolean; key: DeskKey; endpoint: DeskEndpoint }>("/api/studio/desk/keys", { name });
}

export async function revokeDeskKey(id: string) {
  return postJSON<{ ok: boolean; key?: DeskKey; error?: string }>(`/api/studio/desk/keys/${id}/revoke`, {});
}

export async function deskClients() {
  return getJSON<{ ok: boolean; clients: DeskClient[]; recent: any[]; probe: any; since_events: number; note: string }>("/api/studio/desk/clients");
}

export async function deskConfig() {
  return getJSON<{ ok: boolean; config: DeskConfig; tools: unknown[] }>("/api/studio/desk/tools/config");
}

export async function saveDeskConfig(body: Partial<DeskConfig>) {
  return postJSON<{ ok: boolean; config: DeskConfig }>("/api/studio/desk/tools/config", body);
}

export async function execTool(name: string, args: Record<string, unknown>) {
  return postJSON<any>("/api/studio/desk/tools/exec", { name, arguments: args });
}

export async function shellPending() {
  return getJSON<{ ok: boolean; items: any[] }>("/api/studio/desk/tools/shell/pending");
}

export async function decideShell(id: string, approve: boolean) {
  return postJSON<{ ok: boolean; status?: string; item?: any; error?: string }>("/api/studio/desk/tools/shell/decide", { id, approve });
}

export async function mcpTools(id: string) {
  return postJSON<{ ok: boolean; tools?: any[]; error?: string }>(`/api/studio/desk/mcp/${id}/tools`, {});
}
