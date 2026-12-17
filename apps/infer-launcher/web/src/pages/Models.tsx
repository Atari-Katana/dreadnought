import { useState } from "react";
import type { LauncherState } from "../api";
import { api, fmtBytes } from "../api";

export function ModelsPage({
  state,
  onRefresh,
  onSelectModel,
}: {
  state: LauncherState;
  onRefresh: () => void;
  onSelectModel: (id: string) => void;
}) {
  const [newDir, setNewDir] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const dirs = (state.settings.model_dirs as string[] | undefined) ?? [];

  async function addFolder() {
    if (!newDir.trim()) return;
    setErr(null);
    try {
      await api.addDir(newDir.trim());
      setNewDir("");
      onRefresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div>
      <div className="row between" style={{ marginBottom: 16 }}>
        <h1 style={{ margin: 0 }}>Models & Directories</h1>
        <button className="secondary" onClick={() => api.rescan().then(onRefresh)}>Rescan</button>
      </div>

      <div className="card">
        <h2>Scanned Directories</h2>
        <div className="row" style={{ marginBottom: 12 }}>
          <input
            style={{ flex: 1 }}
            placeholder="/path/to/models"
            value={newDir}
            onChange={(e) => setNewDir(e.target.value)}
          />
          <button className="primary" onClick={addFolder}>Add Folder</button>
        </div>
        {err && <div style={{ color: "#fca5a5", marginBottom: 8 }}>{err}</div>}
        {dirs.map((d) => (
          <div key={d} className="row between" style={{ padding: "6px 0", borderBottom: "1px solid var(--border)" }}>
            <span className="mono">{d}</span>
            <button className="danger" onClick={() => api.removeDir(d).then(onRefresh)}>Remove</button>
          </div>
        ))}
      </div>

      <div className="card">
        <h2>Discovered Artifacts</h2>
        <table>
          <thead><tr><th>Name</th><th>Kind</th><th>Arch</th><th>Size</th><th>Path</th></tr></thead>
          <tbody>
            {state.library.artifacts.map((a) => (
              <tr key={a.key}>
                <td>{a.name}</td>
                <td>{a.kind}</td>
                <td className="mono">{a.arch ?? "-"}</td>
                <td>{fmtBytes(a.size_bytes)}</td>
                <td className="mono muted">{a.path}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h2>Launch Configurations</h2>
        <table>
          <thead><tr><th>Name</th><th>Alias</th><th>Args</th><th>Actions</th></tr></thead>
          <tbody>
            {state.library.configs.map((c) => (
              <tr key={c.id}>
                <td>{c.name}</td>
                <td>{c.alias ?? "-"}</td>
                <td className="mono">{c.args.join(" ") || "(default)"}</td>
                <td>
                  <div className="row">
                    <button className="primary" onClick={() => api.loadModel(c.id).then(onRefresh)}>Load</button>
                    <button className="secondary" onClick={() => onSelectModel(c.id)}>Edit</button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
