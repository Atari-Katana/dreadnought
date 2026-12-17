import { useEffect, useState } from "react";
import type { LauncherState } from "../api";
import { api, fmtBytes } from "../api";

export function DiscoverPage({ state, onRefresh }: { state: LauncherState; onRefresh: () => void }) {
  const [catalog, setCatalog] = useState<{ id: string; title: string; repo: string; summary: string }[]>([]);
  const [repo, setRepo] = useState("");
  const [files, setFiles] = useState<{ path: string; size: number }[]>([]);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.catalog().then((r) => setCatalog(r.models)).catch(() => {});
  }, []);

  async function inspect(r: string) {
    setRepo(r);
    setErr(null);
    try {
      const res = await api.hfFiles(r);
      setFiles(res.files);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div>
      <h1>Discover & Download</h1>
      <div className="grid">
        {catalog.map((m) => (
          <div className="card" key={m.id}>
            <h2>{m.title}</h2>
            <div className="mono muted" style={{ marginBottom: 6 }}>{m.repo}</div>
            <p className="muted">{m.summary}</p>
            <button className="secondary" onClick={() => inspect(m.repo)}>Inspect HF Files</button>
          </div>
        ))}
      </div>

      <div className="card">
        <h2>Hugging Face Repository</h2>
        <div className="row" style={{ marginBottom: 12 }}>
          <input style={{ flex: 1 }} placeholder="owner/repo" value={repo} onChange={(e) => setRepo(e.target.value)} />
          <button className="primary" onClick={() => inspect(repo)}>List Files</button>
        </div>
        {err && <div style={{ color: "#fca5a5" }}>{err}</div>}
        {files.length > 0 && (
          <table>
            <thead><tr><th>Path</th><th>Size</th><th>Action</th></tr></thead>
            <tbody>
              {files.map((f) => (
                <tr key={f.path}>
                  <td className="mono">{f.path}</td>
                  <td>{fmtBytes(f.size)}</td>
                  <td>
                    <button
                      className="primary"
                      onClick={() => api.enqueueDownload(repo, [f.path]).then(onRefresh)}
                    >
                      Download
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        <h2>Active & Recent Downloads</h2>
        {state.downloads.length === 0 ? (
          <p className="muted">No downloads queued.</p>
        ) : (
          <table>
            <thead><tr><th>File</th><th>Status</th><th>Progress</th><th>Actions</th></tr></thead>
            <tbody>
              {state.downloads.map((d) => (
                <tr key={d.id}>
                  <td className="mono">{d.file}</td>
                  <td>{d.status}{d.error ? ` (${d.error})` : ""}</td>
                  <td>{fmtBytes(d.downloaded_bytes)} / {d.total_bytes ? fmtBytes(d.total_bytes) : "?"}</td>
                  <td>
                    <div className="row">
                      <button className="secondary" onClick={() => api.downloadAction(d.id, "pause").then(onRefresh)}>Pause</button>
                      <button className="secondary" onClick={() => api.downloadAction(d.id, "resume").then(onRefresh)}>Resume</button>
                      <button className="danger" onClick={() => api.downloadAction(d.id, "cancel").then(onRefresh)}>Cancel</button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
