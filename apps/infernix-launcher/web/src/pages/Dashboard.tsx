import type { LauncherState } from "../api";
import { api, fmtBytes } from "../api";

export function DashboardPage({
  state,
  onRefresh,
  onSelectModel,
}: {
  state: LauncherState;
  onRefresh: () => void;
  onSelectModel: (id: string) => void;
}) {
  const inst = state.instance;
  const tel = state.telemetry;
  const badgeClass =
    inst.status === "ready" ? "ok" : inst.status === "error" ? "err" : inst.status === "starting" ? "warn" : "";

  return (
    <div>
      <div className="row between" style={{ marginBottom: 16 }}>
        <h1 style={{ margin: 0 }}>Dashboard</h1>
        <button className="secondary" onClick={onRefresh}>Refresh</button>
      </div>

      <div className="grid">
        <div className="card">
          <h2>Active Instance</h2>
          <div className="row" style={{ marginBottom: 8 }}>
            <span className={`badge ${badgeClass}`}>{inst.status.toUpperCase()}</span>
            {inst.model_name && <strong>{inst.model_name}</strong>}
          </div>
          <div className="muted mono">
            {inst.pid ? `pid=${inst.pid} port=${inst.port}` : "No infernix-serve process running"}
          </div>
          {inst.last_error && <p style={{ color: "#fca5a5", fontSize: 13 }}>{inst.last_error}</p>}
          {inst.status === "ready" || inst.status === "starting" ? (
            <div style={{ marginTop: 12 }}>
              <button className="danger" onClick={() => api.unload().then(onRefresh)}>Unload Model</button>
            </div>
          ) : null}
        </div>

        <div className="card">
          <h2>Hardware Telemetry</h2>
          {tel ? (
            <div className="muted">
              <div>GPU: <strong style={{ color: "var(--text)" }}>{tel.gpu_name ?? "None detected"}</strong></div>
              <div>
                VRAM: {fmtBytes(tel.vram_used_bytes)} / {fmtBytes(tel.vram_total_bytes)}
                {tel.gpu_temp_c !== null ? ` (${tel.gpu_temp_c}°C)` : ""}
              </div>
              <div>RAM: {fmtBytes(tel.ram_used_bytes)} / {fmtBytes(tel.ram_total_bytes)}</div>
              <div>CPU: {tel.cpu_percent.toFixed(1)}%</div>
            </div>
          ) : (
            <div className="muted">Sampling hardware...</div>
          )}
        </div>

        <div className="card">
          <h2>Library Summary</h2>
          <div className="muted">
            <div>Artifacts: <strong style={{ color: "var(--text)" }}>{state.library.artifacts.length}</strong></div>
            <div>Configurations: <strong style={{ color: "var(--text)" }}>{state.library.configs.length}</strong></div>
            <div>Active Downloads: {state.downloads.filter((d) => d.status === "downloading").length}</div>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Quick Launch</h2>
        {state.library.configs.length === 0 ? (
          <p className="muted">No models scanned yet. Add a model directory on the Models page.</p>
        ) : (
          <table>
            <thead>
              <tr><th>Name</th><th>ID</th><th>Args</th><th>Actions</th></tr>
            </thead>
            <tbody>
              {state.library.configs.map((c) => (
                <tr key={c.id}>
                  <td>{c.name}</td>
                  <td className="mono muted">{c.id.slice(0, 14)}</td>
                  <td className="mono">{c.args.join(" ") || "(default)"}</td>
                  <td>
                    <div className="row">
                      <button className="primary" onClick={() => api.loadModel(c.id).then(onRefresh)}>Load</button>
                      <button className="secondary" onClick={() => onSelectModel(c.id)}>Configure</button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        <h2>Recent Proxy Requests</h2>
        {state.activity.length === 0 ? (
          <p className="muted">No proxied requests yet.</p>
        ) : (
          <table>
            <thead><tr><th>Method</th><th>Path</th><th>Model</th><th>Status</th><th>Time</th></tr></thead>
            <tbody>
              {[...state.activity].reverse().slice(0, 10).map((a) => (
                <tr key={a.id}>
                  <td className="mono">{a.method}</td>
                  <td className="mono">{a.path}</td>
                  <td>{a.model ?? "-"}</td>
                  <td>{a.status}</td>
                  <td>{a.duration_ms} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
