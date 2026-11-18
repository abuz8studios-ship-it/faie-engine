import { useEffect, useState } from "react";
import {
  Apps24Regular,
  Beaker24Regular,
  Chat24Regular,
  Delete24Regular,
  HardDrive24Regular,
  HeartPulse24Regular,
  History24Regular,
  People24Regular,
  Play24Regular,
  Rocket24Regular,
  Settings24Regular,
  Shield24Regular,
  TasksApp24Regular,
  Key24Regular,
  Pulse24Regular,
} from "@fluentui/react-icons";
import logoUrl from "../../../docs/brand/faie-icon.svg"; // Ahmad's official FAIE logo, one file for every surface
import { useSettings } from "./lib/settings";
import { live, subscribe } from "./lib/live";
import { Health } from "./sections/Health";
import { GpuControl } from "./sections/GpuControl";
import { SemanticMemory } from "./sections/SemanticMemory";
import { Process } from "./sections/Process";
import { Startup } from "./sections/Startup";
import { Clean } from "./sections/Clean";
import { Boost } from "./sections/Boost";
import { Protection } from "./sections/Protection";
import { Storage } from "./sections/Storage";
import { Apps } from "./sections/Apps";
import { Toolbox } from "./sections/Toolbox";
import { Restore } from "./sections/Restore";
import { Agents } from "./sections/Agents";
import { SettingsView } from "./sections/SettingsView";
import { Lab } from "./sections/Lab";
import { Endpoints } from "./sections/Endpoints";
import { Clients } from "./sections/Clients";

const SECTIONS = [
  { id: "gpu-control", label: "GPUs", icon: HardDrive24Regular, el: <GpuControl /> },
  { id: "lab", label: "Lab", icon: Beaker24Regular, el: <Lab /> },
  { id: "memory", label: "Memory", icon: History24Regular, el: <SemanticMemory /> },
  { id: "health", label: "Health", icon: HeartPulse24Regular, el: <Health /> },
  { id: "process", label: "Process", icon: TasksApp24Regular, el: <Process /> },
  { id: "startup", label: "Startup", icon: Play24Regular, el: <Startup /> },
  { id: "clean", label: "Clean", icon: Delete24Regular, el: <Clean /> },
  { id: "boost", label: "Boost", icon: Rocket24Regular, el: <Boost /> },
  { id: "protection", label: "Protect", icon: Shield24Regular, el: <Protection /> },
  { id: "storage", label: "Storage", icon: HardDrive24Regular, el: <Storage /> },
  { id: "apps", label: "Apps", icon: Apps24Regular, el: <Apps /> },
  { id: "endpoints", label: "Endpoints", icon: Key24Regular, el: <Endpoints /> },
  { id: "clients", label: "Clients", icon: Pulse24Regular, el: <Clients /> },
  { id: "toolbox", label: "Toolbox", icon: Chat24Regular, el: <Toolbox /> },
  { id: "restore", label: "Restore", icon: History24Regular, el: <Restore /> },
  { id: "agents", label: "Agents", icon: People24Regular, el: <Agents /> },
  { id: "settings", label: "Settings", icon: Settings24Regular, el: <SettingsView /> },
];

const valid = (v: string) => (SECTIONS.some((s) => s.id === v) ? v : "gpu-control");

export function App() {
  const { settings } = useSettings();
  const [sec, setSec] = useState(() => valid((location.hash || "#gpu-control").slice(1)));
  const [model, setModel] = useState("connecting");
  const [online, setOnline] = useState(true);
  const [, setHud] = useState(0);

  useEffect(() => {
    const on = () => setSec(valid(location.hash.slice(1)));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    let request: AbortController | null = null;
    const refresh = async () => {
      request = new AbortController();
      const timeout = setTimeout(() => request?.abort(), 10000);
      try {
        const response = await fetch("/v1/models", { cache: "no-store", signal: request.signal });
        if (!response.ok) throw new Error("Model discovery unavailable");
        const result = await response.json();
        if (!Array.isArray(result?.data)) throw new Error("Invalid model list");
        const ready = result.data.filter((item: { id?: string; readiness?: string }) => item.id?.startsWith("faie:") && item.readiness === "ready");
        const legacy = result.data.find((item: { id?: string }) => typeof item.id === "string" && !item.id.startsWith("faie:"));
        if (alive) {
          setModel(ready.length ? `${ready.length} ready ${ready.length === 1 ? "worker" : "workers"}` : legacy?.id || "No ready workers");
          setOnline(Boolean(ready.length || legacy));
        }
      } catch {
        if (alive) { setModel("Workers unavailable"); setOnline(false); }
      } finally {
        clearTimeout(timeout);
        if (alive) timer = setTimeout(refresh, 5000);
      }
    };
    void refresh();
    return () => { alive = false; clearTimeout(timer); request?.abort(); };
  }, []);
  useEffect(() => subscribe(() => setHud((n) => n + 1)), []);

  const go = (id: string) => {
    location.hash = id;
    setSec(id);
  };
  return (
    <div className="shell">
      <nav className="rail" aria-label="Sections">
        <div className="logo" title="FAIE">
          <img src={logoUrl} alt="FAIE" />
        </div>
        {SECTIONS.map((s) => (
          <button key={s.id} className={sec === s.id ? "on" : ""} onClick={() => go(s.id)} title={s.label}>
            <s.icon />
            <span>{s.label}</span>
          </button>
        ))}
      </nav>
      <div className="main">
        <div className="top">
          <h1 className="brand">
            <img src={logoUrl} alt="" aria-hidden="true" />
            FAIE2
          </h1>
          <span className="pill">
            <span className={"dot" + (online ? "" : " off")} />
            <span>{model}</span>
          </span>
          <span className="pill">{model.includes("ready worker") ? "Independent GPU workers" : settings.decode === "spec" ? "speculative" : settings.decode === "plain" ? "plain" : "host loop"}</span>
          <span className="grow" />
          <span className="speed">{live.last?.tokenCountKnown ? `${live.last.tps.toFixed(1)} output tok/s end-to-end` : ""}</span>
        </div>
        {SECTIONS.find((s) => s.id === sec)?.el}
      </div>
    </div>
  );
}
