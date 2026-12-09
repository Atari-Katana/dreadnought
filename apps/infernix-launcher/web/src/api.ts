export interface LauncherState {
  version: string;
  settings: Record<string, unknown>;
  library: {
    artifacts: ArtifactEntry[];
    configs: ModelConfig[];
    warnings: string[];
  };
  instance: InstanceSnapshot;
  telemetry: TelemetrySample | null;
  downloads: DownloadJob[];
  ablation: AblationState;
  release: ReleaseInfo;
  activity: ProxyActivity[];
}

export interface ArtifactEntry {
  key: string;
  path: string;
  name: string;
  size_bytes: number;
  arch: string | null;
  family: string;
  kind: string;
  has_tokenizer: boolean;
  has_vision: boolean;
}

export interface ModelConfig {
  id: string;
  artifact_key: string;
  name: string;
  alias: string | null;
  args: string[];
  env: { name: string; value: string }[];
  updated_at: number;
}

export interface InstanceSnapshot {
  status: "stopped" | "starting" | "ready" | "stopping" | "error";
  config_id: string | null;
  model_name: string | null;
  pid: number | null;
  port: number | null;
  last_error: string | null;
}

export interface TelemetrySample {
  t: number;
  cpu_percent: number;
  ram_used_bytes: number;
  ram_total_bytes: number;
  gpu_name: string | null;
  vram_used_bytes: number;
  vram_total_bytes: number;
  gpu_util_percent: number | null;
  gpu_temp_c: number | null;
}

export interface DownloadJob {
  id: string;
  repo: string;
  file: string;
  status: string;
  downloaded_bytes: number;
  total_bytes: number;
  error: string | null;
}

export interface AblationState {
  python_path: string | null;
  python_version: string | null;
  ablate_dir: string | null;
  running: boolean;
  pid: number | null;
  last_exit_code: number | null;
  last_error: string | null;
  output_lines: string[];
}

export interface ReleaseInfo {
  current_version: string;
  latest_version: string | null;
  release_url: string | null;
  update_available: boolean;
  error: string | null;
}

export interface ProxyActivity {
  id: number;
  t: number;
  method: string;
  path: string;
  model: string | null;
  status: number;
  duration_ms: number;
}

export interface UsageTotals {
  total_requests: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  by_model: Record<string, { requests: number; prompt_tokens: number; completion_tokens: number }>;
}

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(`/launcher/api/${path}`, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) {
    throw new Error(data?.error?.message ?? `${method} ${path} failed (${res.status})`);
  }
  return data as T;
}

const enc = encodeURIComponent;

export const api = {
  state: () => req<LauncherState>("GET", "state"),
  saveSettings: (patch: Record<string, unknown>) => req<Record<string, unknown>>("PUT", "settings", patch),
  rescan: () => req<unknown>("POST", "library/rescan"),
  addDir: (path: string) => req<unknown>("POST", "dirs", { path }),
  removeDir: (path: string) => req<unknown>("DELETE", `dirs?path=${enc(path)}`),
  getConfig: (id: string) => req<ModelConfig>("GET", `models/${enc(id)}/config`),
  saveConfig: (id: string, patch: { name?: string; alias?: string | null; args?: string[] }) =>
    req<ModelConfig>("PUT", `models/${enc(id)}/config`, patch),
  planModel: (id: string) => req<Record<string, unknown>>("POST", `models/${enc(id)}/plan`),
  scriptModel: (id: string) => req<{ display: string; sh: string }>("GET", `models/${enc(id)}/script`),
  loadModel: (id: string) => req<InstanceSnapshot>("POST", `models/${enc(id)}/load`),
  unload: () => req<InstanceSnapshot>("POST", "unload"),
  logs: (after = 0) => req<{ lines: { seq: number; stream: string; line: string }[]; next: number }>("GET", `logs?after=${after}`),
  events: (after = 0) => req<{ entries: { seq: number; t: number; kind: string; message: string }[]; next: number }>("GET", `eventlog?after=${after}`),
  telemetry: () => req<{ samples: TelemetrySample[] }>("GET", "telemetry"),
  catalog: () => req<{ models: { id: string; title: string; repo: string; family: string; summary: string }[] }>("GET", "catalog"),
  hfFiles: (repo: string) => req<{ repo: string; files: { path: string; size: number; sha256: string | null }[] }>("GET", `hf/files?repo=${enc(repo)}`),
  enqueueDownload: (repo: string, files: string[]) => req<unknown>("POST", "downloads", { repo, files }),
  downloadAction: (id: string, action: string) => req<unknown>("POST", `downloads/${enc(id)}/${action}`),
  createKey: (name: string, scope: "api" | "admin") => req<{ id: string; name: string; prefix: string; scope: string; key: string }>("POST", "keys", { name, scope }),
  deleteKey: (id: string) => req<unknown>("DELETE", `keys/${enc(id)}`),
  session: () => req<{ authenticated: boolean; admin_required: boolean }>("GET", "session"),
  signIn: (key: string) => req<{ authenticated: boolean }>("POST", "session", { key }),
  chats: () => req<{ chats: { id: string; title: string; model: string | null; updated_at: number }[] }>("GET", "chats"),
  getChat: (id: string) => req<{ id: string; title: string; model: string | null; messages: { role: string; content: string }[] }>("GET", `chats/${enc(id)}`),
  saveChat: (id: string, chat: unknown) => req<unknown>("PUT", `chats/${enc(id)}`, chat),
  deleteChat: (id: string) => req<unknown>("DELETE", `chats/${enc(id)}`),
  usage: () => req<UsageTotals>("GET", "usage"),
  detectPython: () => req<AblationState>("POST", "ablation/python", {}),
  startAblation: (name: string, args: string[]) => req<AblationState>("POST", "ablation/runs", { name, args }),
  stopAblation: () => req<AblationState>("POST", "ablation/stop"),
  checkRelease: () => req<ReleaseInfo>("POST", "infernix/check"),
};

export function fmtBytes(n: number): string {
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GiB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}
