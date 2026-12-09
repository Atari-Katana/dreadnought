import { useState } from "react";
import type { LauncherState } from "../api";
import { api } from "../api";

export function AblationPage({ state, onRefresh }: { state: LauncherState; onRefresh: () => void }) {
  const ab = state.ablation;
  const [runName, setRunName] = useState("ablate-run");
  const [argsText, setArgsText] = useState("--help");
  const [err, setErr] = useState<string | null>(null);

  async function start() {
    setErr(null);
    try {
      await api.startAblation(runName, argsText.trim() ? argsText.trim().split(/\s+/) : []);
      onRefresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div>
      <h1>Ablation Sidecar Tooling</h1>
      <div className="card">
        <div className="row between" style={{ marginBottom: 10 }}>
          <div>
            <div>Python: <span className="mono">{ab.python_path ?? "not found"}</span> ({ab.python_version ?? "-"})</div>
            <div className="muted">Tool Dir: <span className="mono">{ab.ablate_dir ?? "not configured (--ablate-tool)"}</span></div>
          </div>
          <button className="secondary" onClick={() => api.detectPython().then(onRefresh)}>Redetect Python</button>
        </div>
        <div className="row" style={{ marginBottom: 10 }}>
          <input value={runName} onChange={(e) => setRunName(e.target.value)} placeholder="Run name" />
          <input style={{ flex: 1 }} value={argsText} onChange={(e) => setArgsText(e.target.value)} placeholder="ablate.py arguments" />
          <button className="primary" onClick={start} disabled={ab.running}>Run</button>
          {ab.running && <button className="danger" onClick={() => api.stopAblation().then(onRefresh)}>Stop</button>}
        </div>
        {err && <div style={{ color: "#fca5a5" }}>{err}</div>}
        {ab.last_error && <div style={{ color: "#fca5a5" }}>{ab.last_error}</div>}
        <pre className="logbox">{ab.output_lines.join("\n") || "No ablation output yet."}</pre>
      </div>
    </div>
  );
}
