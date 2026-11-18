import { Badge } from "@fluentui/react-components";
import { usePoll } from "../lib/hooks";
import { Card, KV, Live, Refresh, Sec } from "../components/ui";

export function Clients() {
  const poll = usePoll<any>("/api/studio/desk/clients", 4000);
  return (
    <Sec title="Who's using my engine" sub="Live front-door clients: requests, status and duration, grouped by API key or User-Agent." updated={poll.updated}>
      <div className="grid">
        <Card title="Probe" action={<Refresh onClick={poll.refresh} />}>
          <Live poll={poll}>
            {(d) => (
              <KV
                rows={[
                  ["Probe", d.probe?.installed ? "watching /v1" : d.probe?.error || "not installed"],
                  ["Events since install", String(d.since_events ?? 0)],
                  ["Note", d.note || ""],
                ]}
              />
            )}
          </Live>
        </Card>
        <Live poll={poll}>
          {(d) => (
            <>
              {(d.clients || []).length === 0 ? (
                <Card title="Clients" wide>
                  <span className="dim">No /v1 traffic has been observed since the usage probe was installed. Send a chat request or call the base URL from Cursor to see a row here.</span>
                </Card>
              ) : (
                (d.clients as any[]).map((c) => (
                  <Card key={c.id} title={c.label || "Client"}>
                    <div style={{ marginBottom: 8 }}>
                      {c.active ? <Badge appearance="filled" color="success">active</Badge> : <Badge appearance="outline">idle</Badge>}
                    </div>
                    <KV
                      rows={[
                        ["Requests", String(c.requests)],
                        ["Errors", String(c.errors)],
                        ["Avg duration", `${c.avg_ms} ms`],
                        ["Last", `${c.last_path || "–"} · ${c.last_status ?? "–"} · ${c.last_ms ?? "–"} ms`],
                        ["When", c.last_t || "–"],
                        ["Key", c.key_prefix || "none (anonymous loopback)"],
                        ["From", c.client || "–"],
                        ["User-Agent", c.ua || "–"],
                      ]}
                    />
                  </Card>
                ))
              )}
              <Card title="Recent requests" wide>
                <div className="mono" style={{ fontSize: 12, maxHeight: 320, overflow: "auto" }}>
                  {(d.recent || []).slice(0, 40).map((ev: any, i: number) => (
                    <div key={i} style={{ padding: "3px 0", borderBottom: "1px solid var(--line)" }}>
                      {ev.t} · {ev.method} {ev.path} · {ev.status ?? "–"} · {ev.ms} ms · {ev.key_name || "no-key"}
                    </div>
                  ))}
                </div>
              </Card>
            </>
          )}
        </Live>
      </div>
    </Sec>
  );
}
