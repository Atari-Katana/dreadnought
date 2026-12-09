import { useEffect, useState } from "react";
import { api } from "../api";

export function LogsPage() {
  const [logs, setLogs] = useState<{ seq: number; stream: string; line: string }[]>([]);
  const [events, setEvents] = useState<{ seq: number; t: number; kind: string; message: string }[]>([]);
  const [tab, setTab] = useState<"server" | "events">("server");

  useEffect(() => {
    const load = () => {
      api.logs(0).then((r) => setLogs(r.lines)).catch(() => {});
      api.events(0).then((r) => setEvents(r.entries)).catch(() => {});
    };
    load();
    const t = setInterval(load, 2500);
    return () => clearInterval(t);
  }, []);

  return (
    <div>
      <div className="row between" style={{ marginBottom: 16 }}>
        <h1 style={{ margin: 0 }}>Logs & Events</h1>
        <div className="row">
          <button className={tab === "server" ? "primary" : "secondary"} onClick={() => setTab("server")}>Server Logs</button>
          <button className={tab === "events" ? "primary" : "secondary"} onClick={() => setTab("events")}>Event Log</button>
        </div>
      </div>

      {tab === "server" ? (
        <pre className="logbox">
          {logs.length ? logs.map((l) => `[${l.stream}] ${l.line}`).join("\n") : "No server stdout/stderr captured yet."}
        </pre>
      ) : (
        <pre className="logbox">
          {events.length
            ? events.map((e) => `${new Date(e.t).toISOString()} [${e.kind}] ${e.message}`).join("\n")
            : "No launcher events recorded yet."}
        </pre>
      )}
    </div>
  );
}
