import { useEffect, useState } from "react";
import { api } from "../api";

export function ModelConfigurePage({
  configId,
  onBack,
  onRefresh,
}: {
  configId: string;
  onBack: () => void;
  onRefresh: () => void;
}) {
  const [name, setName] = useState("");
  const [alias, setAlias] = useState("");
  const [argsText, setArgsText] = useState("");
  const [planJson, setPlanJson] = useState<string>("");
  const [scriptText, setScriptText] = useState<string>("");
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    api.getConfig(configId).then((c) => {
      setName(c.name);
      setAlias(c.alias ?? "");
      setArgsText(c.args.join(" "));
    });
    api.scriptModel(configId).then((s) => setScriptText(s.sh)).catch(() => {});
  }, [configId]);

  async function save() {
    const args = argsText.trim() ? argsText.trim().split(/\s+/) : [];
    await api.saveConfig(configId, { name, alias: alias.trim() || null, args });
    setMsg("Saved configuration.");
    onRefresh();
    const s = await api.scriptModel(configId);
    setScriptText(s.sh);
  }

  async function runPlan() {
    setMsg("Running infernix-serve --plan...");
    const p = await api.planModel(configId);
    setPlanJson(JSON.stringify(p, null, 2));
    setMsg(null);
  }

  return (
    <div>
      <div className="row between" style={{ marginBottom: 16 }}>
        <h1 style={{ margin: 0 }}>Configure Model</h1>
        <button className="secondary" onClick={onBack}>Back to Models</button>
      </div>
      <div className="card">
        <div className="muted mono" style={{ marginBottom: 12 }}>Config ID: {configId}</div>
        <div style={{ display: "grid", gap: 10 }}>
          <label>Name <input style={{ width: "100%" }} value={name} onChange={(e) => setName(e.target.value)} /></label>
          <label>API Alias <input style={{ width: "100%" }} value={alias} onChange={(e) => setAlias(e.target.value)} /></label>
          <label>
            Arguments (e.g. <code>--kv-capacity 8192 --kv-dtype fp8</code>)
            <input style={{ width: "100%" }} value={argsText} onChange={(e) => setArgsText(e.target.value)} />
          </label>
          <div className="row">
            <button className="primary" onClick={save}>Save</button>
            <button className="secondary" onClick={runPlan}>Run Hardware Plan</button>
            <button className="primary" onClick={() => api.loadModel(configId).then(onRefresh)}>Load Now</button>
          </div>
          {msg && <div className="muted">{msg}</div>}
        </div>
      </div>
      {scriptText && (
        <div className="card">
          <h2>Launch Script</h2>
          <pre className="logbox">{scriptText}</pre>
        </div>
      )}
      {planJson && (
        <div className="card">
          <h2>Engine Plan Result</h2>
          <pre className="logbox">{planJson}</pre>
        </div>
      )}
    </div>
  );
}
