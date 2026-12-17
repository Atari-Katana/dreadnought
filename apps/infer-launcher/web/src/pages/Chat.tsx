import { useEffect, useState } from "react";
import type { LauncherState } from "../api";
import { api } from "../api";

interface Msg {
  role: "user" | "assistant";
  content: string;
}

export function ChatPage({ state }: { state: LauncherState }) {
  const [chats, setChats] = useState<{ id: string; title: string; model: string | null }[]>([]);
  const [activeId, setActiveId] = useState<string>(() => `chat-${Date.now()}`);
  const [model, setModel] = useState<string>(() => state.library.configs[0]?.id ?? "");
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.chats().then((r) => setChats(r.chats)).catch(() => {});
  }, []);

  useEffect(() => {
    if (!model && state.library.configs[0]) {
      setModel(state.library.configs[0].id);
    }
  }, [state.library.configs, model]);

  async function send() {
    const prompt = input.trim();
    if (!prompt || busy) return;
    setErr(null);
    const next: Msg[] = [...messages, { role: "user", content: prompt }];
    setMessages([...next, { role: "assistant", content: "" }]);
    setInput("");
    setBusy(true);

    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, messages: next, stream: true, max_completion_tokens: 512 }),
      });
      if (!res.ok || !res.body) {
        const txt = await res.text();
        throw new Error(txt || `HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let acc = "";
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") continue;
          try {
            const parsed = JSON.parse(payload);
            const delta = parsed?.choices?.[0]?.delta?.content ?? "";
            if (delta) {
              acc += delta;
              setMessages([...next, { role: "assistant", content: acc }]);
            }
          } catch { /* ignore partial frame */ }
        }
      }
      const finalMsgs: Msg[] = [...next, { role: "assistant", content: acc }];
      await api.saveChat(activeId, {
        id: activeId,
        title: prompt.slice(0, 48),
        model,
        updated_at: Date.now(),
        messages: finalMsgs,
      });
      const list = await api.chats();
      setChats(list.chats);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <h1>Chat Playground</h1>
      <div className="row" style={{ marginBottom: 12 }}>
        <select value={model} onChange={(e) => setModel(e.target.value)}>
          {state.library.configs.map((c) => (
            <option key={c.id} value={c.id}>{c.name}</option>
          ))}
        </select>
        <button
          className="secondary"
          onClick={() => {
            setActiveId(`chat-${Date.now()}`);
            setMessages([]);
          }}
        >
          New Chat
        </button>
        {chats.slice(0, 5).map((c) => (
          <button
            key={c.id}
            className="secondary"
            onClick={() =>
              api.getChat(c.id).then((r) => {
                setActiveId(r.id);
                setMessages(r.messages as Msg[]);
                if (r.model) setModel(r.model);
              })
            }
          >
            {c.title}
          </button>
        ))}
      </div>

      <div className="card" style={{ minHeight: 340, display: "flex", flexDirection: "column", gap: 10 }}>
        {messages.length === 0 ? (
          <div className="muted">Send a prompt to stream live completions through the launcher proxy.</div>
        ) : (
          messages.map((m, i) => (
            <div key={i} style={{ padding: 10, borderRadius: 8, background: m.role === "user" ? "var(--panel-alt)" : "var(--bg)" }}>
              <div className="muted" style={{ fontSize: 11.5, marginBottom: 4 }}>{m.role.toUpperCase()}</div>
              <div style={{ whiteSpace: "pre-wrap" }}>{m.content || (busy ? "..." : "")}</div>
            </div>
          ))
        )}
      </div>

      {err && <div style={{ color: "#fca5a5", marginBottom: 8 }}>{err}</div>}
      <div className="row">
        <input
          style={{ flex: 1 }}
          placeholder="Ask anything..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
        />
        <button className="primary" onClick={send} disabled={busy}>
          {busy ? "Streaming..." : "Send"}
        </button>
      </div>
    </div>
  );
}
