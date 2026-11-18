import { useEffect, useState } from "react";
import { Button, Input } from "@fluentui/react-components";
import { Card, KV, Sec } from "../components/ui";
import { createDeskKey, deskConfig, deskKeys, revokeDeskKey, saveDeskConfig, type DeskConfig, type DeskEndpoint, type DeskKey } from "../lib/desk";

async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export function Endpoints() {
  const [keys, setKeys] = useState<DeskKey[]>([]);
  const [endpoint, setEndpoint] = useState<DeskEndpoint | null>(null);
  const [config, setConfig] = useState<DeskConfig | null>(null);
  const [name, setName] = useState("Cursor / OpenCode");
  const [fresh, setFresh] = useState<DeskKey | null>(null);
  const [rootDraft, setRootDraft] = useState("");
  const [mcpName, setMcpName] = useState("");
  const [mcpCmd, setMcpCmd] = useState("");
  const [mcpArgs, setMcpArgs] = useState("");
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const reload = async () => {
    const [k, c] = await Promise.all([deskKeys(), deskConfig()]);
    setKeys(k.keys || []);
    setEndpoint(k.endpoint);
    setConfig(c.config);
  };

  useEffect(() => {
    reload().catch((e) => setMsg(e?.message || String(e)));
  }, []);

  const create = async () => {
    setBusy(true);
    setMsg("");
    try {
      const r = await createDeskKey(name);
      setFresh(r.key);
      setKeys((p) => [r.key, ...p.filter((k) => k.id !== r.key.id)]);
      setEndpoint(r.endpoint);
    } catch (e: any) {
      setMsg(e?.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const revoke = async (id: string) => {
    if (!confirm("Revoke this key? Clients using it will still work until key enforcement is turned on, but it will stop identifying them.")) return;
    await revokeDeskKey(id);
    setFresh((f) => (f?.id === id ? null : f));
    await reload();
  };

  const addRoot = async () => {
    if (!config || !rootDraft.trim()) return;
    await saveDeskConfig({ roots: [...config.roots, rootDraft.trim()] });
    setRootDraft("");
    await reload();
  };

  const dropRoot = async (path: string) => {
    if (!config) return;
    await saveDeskConfig({ roots: config.roots.filter((r) => r !== path) });
    await reload();
  };

  const addMcp = async () => {
    if (!config || !mcpName.trim() || !mcpCmd.trim()) return;
    const args = mcpArgs.trim() ? mcpArgs.trim().split(/\s+/) : [];
    await saveDeskConfig({ mcp: [...config.mcp, { id: "", name: mcpName.trim(), command: mcpCmd.trim(), args, enabled: true }] });
    setMcpName("");
    setMcpCmd("");
    setMcpArgs("");
    await reload();
  };

  const dropMcp = async (id: string) => {
    if (!config) return;
    await saveDeskConfig({ mcp: config.mcp.filter((s) => s.id !== id) });
    await reload();
  };

  const base = endpoint?.base_url || "http://127.0.0.1:8310/v1";
  return (
    <Sec title="Endpoints" sub="OpenAI-compatible /v1 on the front door. Create a local API key and paste the base URL into Cursor, OpenCode, AnythingLLM or any other client.">
      <div className="grid">
        <Card title="Base URL" wide>
          <KV
            rows={[
              ["Base URL", <span key="u" className="mono">{base}</span>],
              ["Chat", <span key="c" className="mono">{endpoint?.chat_completions || `${base}/chat/completions`}</span>],
              ["Models", <span key="m" className="mono">{endpoint?.models || `${base}/models`}</span>],
              ["Auth header", <span key="a" className="mono">{endpoint?.auth_header || "Authorization: Bearer <your-key>"}</span>],
            ]}
          />
          <div style={{ height: 10 }} />
          <Button appearance="primary" onClick={async () => setMsg((await copyText(base)) ? "Base URL copied." : "Could not copy.")}>Copy base URL</Button>
          <p className="dim" style={{ margin: "10px 0 0" }}>{endpoint?.note}</p>
        </Card>
        <Card title="New local key">
          <div className="setrow">
            <div className="lab">Name<div className="d">A label for the app that will use this key. The secret is shown only once.</div></div>
            <Input value={name} onChange={(_, d) => setName(d.value)} style={{ minWidth: 200 }} />
          </div>
          <Button appearance="primary" disabled={busy} onClick={create}>{busy ? "Creating…" : "Create API key"}</Button>
          {fresh?.secret && (
            <div className="tool-secret">
              <div className="dim">{fresh.warning}</div>
              <div className="mono" style={{ margin: "8px 0", wordBreak: "break-all" }}>{fresh.secret}</div>
              <Button onClick={async () => setMsg((await copyText(fresh.secret || "")) ? "Key copied." : "Could not copy.")}>Copy key</Button>
            </div>
          )}
        </Card>
        <Card title="Keys">
          {keys.length === 0 ? <span className="dim">No keys yet.</span> : keys.map((k) => (
            <div key={k.id} className="setrow">
              <div className="lab">
                <b>{k.name}</b> {k.revoked ? <span className="no">revoked</span> : <span className="ok">active</span>}
                <div className="d mono">{k.prefix} · created {k.created || "–"} · {k.requests || 0} requests</div>
              </div>
              {!k.revoked && <Button size="small" appearance="secondary" onClick={() => revoke(k.id)}>Revoke</Button>}
            </div>
          ))}
        </Card>
        <Card title="Filesystem allow-list" wide>
          <p className="dim">Chat tools can only list, read or write inside these folders. Start empty; add a folder before enabling tools.</p>
          {(config?.roots || []).map((r) => (
            <div key={r} className="setrow">
              <div className="lab mono">{r}</div>
              <Button size="small" appearance="secondary" onClick={() => dropRoot(r)}>Remove</Button>
            </div>
          ))}
          <div className="setrow">
            <Input value={rootDraft} onChange={(_, d) => setRootDraft(d.value)} placeholder="C:\Users\wirec\Documents" style={{ flex: 1 }} />
            <Button onClick={addRoot}>Add folder</Button>
          </div>
        </Card>
        <Card title="MCP servers" wide>
          <p className="dim">Optional stdio MCP servers. Studio can list their tools. They are not started until you ask. Do not paste secrets into the command line.</p>
          {(config?.mcp || []).map((s) => (
            <div key={s.id} className="setrow">
              <div className="lab">
                <b>{s.name}</b>
                <div className="d mono">{s.command} {(s.args || []).join(" ")}</div>
              </div>
              <Button size="small" appearance="secondary" onClick={() => dropMcp(s.id)}>Remove</Button>
            </div>
          ))}
          <div className="setrow" style={{ flexWrap: "wrap", gap: 8 }}>
            <Input value={mcpName} onChange={(_, d) => setMcpName(d.value)} placeholder="Name" style={{ width: 140 }} />
            <Input value={mcpCmd} onChange={(_, d) => setMcpCmd(d.value)} placeholder="Command (for example npx)" style={{ minWidth: 160, flex: 1 }} />
            <Input value={mcpArgs} onChange={(_, d) => setMcpArgs(d.value)} placeholder="Args" style={{ minWidth: 160, flex: 1 }} />
            <Button onClick={addMcp}>Add server</Button>
          </div>
        </Card>
      </div>
      {msg && <p style={{ marginTop: 12 }}>{msg}</p>}
    </Sec>
  );
}
