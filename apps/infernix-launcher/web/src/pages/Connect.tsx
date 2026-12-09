import { useState } from "react";
import type { LauncherState } from "../api";
import { api } from "../api";

export function ConnectPage({ state, onRefresh }: { state: LauncherState; onRefresh: () => void }) {
  const [name, setName] = useState("coding-agent");
  const [scope, setScope] = useState<"api" | "admin">("api");
  const [createdSecret, setCreatedSecret] = useState<string | null>(null);
  const keys = (state.settings.api_keys as { id: string; name: string; prefix: string; scope: string }[] | undefined) ?? [];
  const baseUrl = window.location.origin;

  async function create() {
    const res = await api.createKey(name, scope);
    setCreatedSecret(res.key);
    onRefresh();
  }

  return (
    <div>
      <h1>Connect & API Keys</h1>
      <div className="card">
        <h2>Endpoints</h2>
        <div className="mono muted">OpenAI Base URL: {baseUrl}/v1</div>
        <div className="mono muted">Anthropic Base URL: {baseUrl}</div>
        <pre className="logbox" style={{ marginTop: 10 }}>{`# Claude Code
export ANTHROPIC_BASE_URL=${baseUrl}
export ANTHROPIC_API_KEY=${createdSecret ?? "inx-..."}

# OpenAI / Codex CLI
export OPENAI_BASE_URL=${baseUrl}/v1
export OPENAI_API_KEY=${createdSecret ?? "inx-..."}`}</pre>
      </div>

      <div className="card">
        <h2>Create API Key</h2>
        <div className="row" style={{ marginBottom: 12 }}>
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Key label" />
          <select value={scope} onChange={(e) => setScope(e.target.value as "api" | "admin")}>
            <option value="api">api (OpenAI/Anthropic only)</option>
            <option value="admin">admin (full management)</option>
          </select>
          <button className="primary" onClick={create}>Generate Key</button>
        </div>
        {createdSecret && (
          <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-alt)", marginBottom: 12 }}>
            Copy now (stored as SHA-256 only): <code className="mono">{createdSecret}</code>
          </div>
        )}
        <table>
          <thead><tr><th>Name</th><th>Prefix</th><th>Scope</th><th>Action</th></tr></thead>
          <tbody>
            {keys.map((k) => (
              <tr key={k.id}>
                <td>{k.name}</td>
                <td className="mono">{k.prefix}</td>
                <td>{k.scope}</td>
                <td><button className="danger" onClick={() => api.deleteKey(k.id).then(onRefresh)}>Revoke</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
