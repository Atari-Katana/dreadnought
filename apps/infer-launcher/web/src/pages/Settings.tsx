import { useState } from "react";
import type { LauncherState } from "../api";
import { api } from "../api";

export function SettingsPage({ state, onRefresh }: { state: LauncherState; onRefresh: () => void }) {
  const s = state.settings;
  const [host, setHost] = useState(String(s.host ?? "127.0.0.1"));
  const [port, setPort] = useState(String(s.port ?? 1234));
  const [idleMin, setIdleMin] = useState(String(s.idle_unload_min ?? 0));
  const [pinLoaded, setPinLoaded] = useState(Boolean(s.pin_loaded));
  const [watchdog, setWatchdog] = useState(Boolean(s.watchdog));
  const [defaultModel, setDefaultModel] = useState(
    typeof s.default_model === "string" ? s.default_model : "",
  );
  const [autoload, setAutoload] = useState(Boolean(s.autoload));
  const [hfToken, setHfToken] = useState("");
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  async function save() {
    const patch: Record<string, unknown> = {
      host,
      port: Number(port) || 1234,
      idle_unload_min: Number(idleMin) || 0,
      pin_loaded: pinLoaded,
      watchdog,
      default_model: defaultModel.trim() ? defaultModel.trim() : null,
      autoload,
    };
    if (hfToken.trim()) patch.hf_token = hfToken.trim();
    await api.saveSettings(patch);
    setSavedMsg("Settings saved.");
    onRefresh();
  }

  return (
    <div>
      <h1>Settings & Updates</h1>
      <div className="card" style={{ display: "grid", gap: 12 }}>
        <label>Listen Host <input style={{ width: "100%" }} value={host} onChange={(e) => setHost(e.target.value)} /></label>
        <label>Listen Port <input style={{ width: "100%" }} value={port} onChange={(e) => setPort(e.target.value)} /></label>
        <label>Idle Unload Minutes (0 = never) <input style={{ width: "100%" }} value={idleMin} onChange={(e) => setIdleMin(e.target.value)} /></label>
        <label className="row"><input type="checkbox" checked={pinLoaded} onChange={(e) => setPinLoaded(e.target.checked)} /> Pin all requests to loaded model</label>
        <label className="row"><input type="checkbox" checked={watchdog} onChange={(e) => setWatchdog(e.target.checked)} /> Enable process watchdog</label>
        <label>
          Default Model
          <select style={{ width: "100%" }} value={defaultModel} onChange={(e) => setDefaultModel(e.target.value)}>
            <option value="">(None)</option>
            {state.library.configs.map((c) => {
              const label = c.alias ? `${c.alias} (${c.name})` : c.name;
              const val = c.alias || c.id;
              return <option key={c.id} value={val}>{label}</option>;
            })}
          </select>
        </label>
        <label className="row"><input type="checkbox" checked={autoload} onChange={(e) => setAutoload(e.target.checked)} /> Auto-load default model on startup</label>
        <label>
          Hugging Face Token ({s.hf_token_set ? "configured" : "unset"})
          <input style={{ width: "100%" }} type="password" placeholder="Leave blank to keep existing" value={hfToken} onChange={(e) => setHfToken(e.target.value)} />
        </label>
        <div className="row">
          <button className="primary" onClick={save}>Save Settings</button>
          {savedMsg && <span className="muted">{savedMsg}</span>}
        </div>
      </div>

      <div className="card">
        <h2>Updates</h2>
        <div className="row between">
          <div>
            <div>Current Version: <span className="mono">{state.release.current_version}</span></div>
            <div className="muted">
              Latest Release: {state.release.latest_version ?? "not checked"}
              {state.release.error ? ` (${state.release.error})` : ""}
            </div>
          </div>
          <button className="secondary" onClick={() => api.checkRelease().then(onRefresh)}>Check GitHub Release</button>
        </div>
      </div>
    </div>
  );
}
