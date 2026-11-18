// Lab: the FAIE Lab page (lab\lab_server.py, :8366): scoreboard, tests, merges, Hugging Face search.
// Shown in a frame so the Lab keeps working when Studio is rebuilt; nothing here talks to the GPUs.
import { useEffect, useState } from "react";
import { Sec } from "../components/ui";

const LAB = "http://127.0.0.1:8366/";

export function Lab() {
  const [up, setUp] = useState<boolean | null>(null);
  useEffect(() => {
    let alive = true;
    const check = () =>
      fetch(LAB + "health", { cache: "no-store", mode: "no-cors" })
        .then(() => alive && setUp(true))  // opaque cross-origin reply: reaching it is enough
        .catch(() => alive && setUp(false));
    check();
    const t = setInterval(check, 10000);
    return () => { alive = false; clearInterval(t); };
  }, []);
  return (
    <Sec title="Lab" sub="Test models, mix new ones from Hugging Face, and keep one scoreboard. Every number is measured here.">
      {up === false ? (
        <div className="card" style={{ padding: 16 }}>
          The Lab is not running. Start it with: <code>python E:\ABU\FAIE2\lab\lab_server.py</code>
        </div>
      ) : (
        <iframe title="FAIE Lab" src={LAB} style={{ width: "100%", height: "calc(100vh - 150px)", border: 0, borderRadius: 12 }} />
      )}
    </Sec>
  );
}
