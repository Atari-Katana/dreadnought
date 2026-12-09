import { useCallback, useEffect, useState } from "react";
import {
  Activity, BarChart3, Boxes, Compass, Cpu, FlaskConical,
  KeyRound, MessageSquare, ScrollText, Settings as SettingsIcon,
} from "lucide-react";
import type { LauncherState } from "./api";
import { api } from "./api";
import { AblationPage } from "./pages/Ablation";
import { ChatPage } from "./pages/Chat";
import { ConnectPage } from "./pages/Connect";
import { DashboardPage } from "./pages/Dashboard";
import { DiscoverPage } from "./pages/Discover";
import { LogsPage } from "./pages/Logs";
import { ModelConfigurePage } from "./pages/ModelConfigure";
import { ModelsPage } from "./pages/Models";
import { SettingsPage } from "./pages/Settings";
import { UsagePage } from "./pages/Usage";

type RouteKey =
  | "dashboard"
  | "chat"
  | "models"
  | "configure"
  | "discover"
  | "ablation"
  | "connect"
  | "usage"
  | "logs"
  | "settings";

const NAV: { id: RouteKey; label: string; icon: typeof Activity }[] = [
  { id: "dashboard", label: "Dashboard", icon: Activity },
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "models", label: "Models", icon: Boxes },
  { id: "discover", label: "Discover", icon: Compass },
  { id: "ablation", label: "Ablation", icon: FlaskConical },
  { id: "connect", label: "Connect & Keys", icon: KeyRound },
  { id: "usage", label: "Usage", icon: BarChart3 },
  { id: "logs", label: "Logs", icon: ScrollText },
  { id: "settings", label: "Settings", icon: SettingsIcon },
];

export function App() {
  const [route, setRoute] = useState<RouteKey>("dashboard");
  const [editId, setEditId] = useState<string>("");
  const [state, setState] = useState<LauncherState | null>(null);
  const [needsSignIn, setNeedsSignIn] = useState(false);
  const [adminKey, setAdminKey] = useState("");
  const [err, setErr] = useState<string | null>(null);

  const refresh = useCallback(() => {
    api.session()
      .then((s) => {
        if (s.admin_required && !s.authenticated) {
          setNeedsSignIn(true);
          return null;
        }
        setNeedsSignIn(false);
        return api.state();
      })
      .then((st) => {
        if (st) setState(st);
        setErr(null);
      })
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [refresh]);

  if (needsSignIn) {
    return (
      <div style={{ maxWidth: 420, margin: "80px auto" }} className="card">
        <h1>Sign In</h1>
        <p className="muted">Enter an admin API key to access launcher controls.</p>
        <div className="row">
          <input
            style={{ flex: 1 }}
            type="password"
            placeholder="inx-..."
            value={adminKey}
            onChange={(e) => setAdminKey(e.target.value)}
          />
          <button
            className="primary"
            onClick={() => api.signIn(adminKey).then(refresh).catch((e) => setErr(String(e)))}
          >
            Sign In
          </button>
        </div>
        {err && <p style={{ color: "#fca5a5" }}>{err}</p>}
      </div>
    );
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand row"><Cpu size={18} /> Infernix Launcher</div>
        {NAV.map((item) => {
          const Icon = item.icon;
          const active = route === item.id || (route === "configure" && item.id === "models");
          return (
            <button
              key={item.id}
              className={`nav-btn ${active ? "active" : ""}`}
              onClick={() => setRoute(item.id)}
            >
              <Icon size={16} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </aside>
      <main className="main">
        {err && <div className="card" style={{ borderColor: "var(--err)", color: "#fca5a5" }}>{err}</div>}
        {!state ? (
          <div className="muted">Connecting to infernix-launcher backend...</div>
        ) : route === "dashboard" ? (
          <DashboardPage state={state} onRefresh={refresh} onSelectModel={(id) => { setEditId(id); setRoute("configure"); }} />
        ) : route === "chat" ? (
          <ChatPage state={state} />
        ) : route === "models" ? (
          <ModelsPage state={state} onRefresh={refresh} onSelectModel={(id) => { setEditId(id); setRoute("configure"); }} />
        ) : route === "configure" ? (
          <ModelConfigurePage configId={editId} onBack={() => setRoute("models")} onRefresh={refresh} />
        ) : route === "discover" ? (
          <DiscoverPage state={state} onRefresh={refresh} />
        ) : route === "ablation" ? (
          <AblationPage state={state} onRefresh={refresh} />
        ) : route === "connect" ? (
          <ConnectPage state={state} onRefresh={refresh} />
        ) : route === "usage" ? (
          <UsagePage />
        ) : route === "logs" ? (
          <LogsPage />
        ) : (
          <SettingsPage state={state} onRefresh={refresh} />
        )}
      </main>
    </div>
  );
}
