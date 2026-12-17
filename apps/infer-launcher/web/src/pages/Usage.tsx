import { useEffect, useState } from "react";
import type { UsageTotals } from "../api";
import { api } from "../api";

export function UsagePage() {
  const [usage, setUsage] = useState<UsageTotals | null>(null);

  useEffect(() => {
    api.usage().then(setUsage).catch(() => {});
  }, []);

  if (!usage) return <div className="muted">Loading usage metrics...</div>;
  const rows = Object.entries(usage.by_model);

  return (
    <div>
      <h1>Token Usage</h1>
      <div className="grid">
        <div className="card"><div className="muted">Requests</div><div style={{ fontSize: 24, fontWeight: 700 }}>{usage.total_requests}</div></div>
        <div className="card"><div className="muted">Prompt Tokens</div><div style={{ fontSize: 24, fontWeight: 700 }}>{usage.total_prompt_tokens}</div></div>
        <div className="card"><div className="muted">Completion Tokens</div><div style={{ fontSize: 24, fontWeight: 700 }}>{usage.total_completion_tokens}</div></div>
      </div>
      <div className="card">
        <h2>By Model</h2>
        {rows.length === 0 ? (
          <p className="muted">No token usage recorded yet.</p>
        ) : (
          <table>
            <thead><tr><th>Model</th><th>Requests</th><th>Prompt</th><th>Completion</th></tr></thead>
            <tbody>
              {rows.map(([m, u]) => (
                <tr key={m}>
                  <td className="mono">{m}</td>
                  <td>{u.requests}</td>
                  <td>{u.prompt_tokens}</td>
                  <td>{u.completion_tokens}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
