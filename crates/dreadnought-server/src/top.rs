use crate::protocol::TelemetrySnapshot;
use std::collections::VecDeque;
use std::fmt::Write as FmtWrite;
use std::io::{self, Write};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const SPARK_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
const HISTORY_LEN: usize = 48;
const WARDEN_IDLE_TRIGGER_SECS: f64 = 180.0;

// ANSI Escape Palette (Industrial Amber / Phosphor Cyan / Emerald)
const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const FG_CYAN: &str = "\x1b[38;5;81m";
const FG_AMBER: &str = "\x1b[38;5;214m";
const FG_GREEN: &str = "\x1b[38;5;83m";
const FG_RED: &str = "\x1b[38;5;203m";
const FG_SLATE: &str = "\x1b[38;5;245m";

/// RAII guard restoring main terminal buffer & cursor visibility on exit or Ctrl+C.
struct AltScreenGuard;

impl AltScreenGuard {
    fn enter() -> io::Result<Self> {
        let mut out = io::stdout();
        out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")?;
        out.flush()?;
        Ok(Self)
    }
}

impl Drop for AltScreenGuard {
    fn drop(&mut self) {
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
    }
}

#[derive(Clone, Debug)]
pub struct TopConfig {
    pub endpoint_host_port: String,
    pub refresh_interval: Duration,
    /// Optional finite frame count for non-interactive `--once` / CI snapshot mode.
    pub max_frames: Option<usize>,
}

impl Default for TopConfig {
    fn default() -> Self {
        Self {
            endpoint_host_port: "127.0.0.1:8080".to_string(),
            refresh_interval: Duration::from_millis(250),
            max_frames: None,
        }
    }
}

/// Rolling telemetry history powering live sparklines and RSI promotion logs.
pub struct TopDashboardState {
    pub tps_history: VecDeque<f64>,
    pub alpha_history: VecDeque<f64>,
    pub radix_hit_history: VecDeque<f64>,
    pub event_log: VecDeque<String>,
    last_seen_generation: Option<u64>,
    last_warden_cycles: Option<u64>,
    pub frames_rendered: usize,
    pub consecutive_errors: usize,
}

impl Default for TopDashboardState {
    fn default() -> Self {
        Self {
            tps_history: VecDeque::with_capacity(HISTORY_LEN),
            alpha_history: VecDeque::with_capacity(HISTORY_LEN),
            radix_hit_history: VecDeque::with_capacity(HISTORY_LEN),
            event_log: VecDeque::with_capacity(8),
            last_seen_generation: None,
            last_warden_cycles: None,
            frames_rendered: 0,
            consecutive_errors: 0,
        }
    }
}

impl TopDashboardState {
    pub fn ingest(&mut self, snap: &TelemetrySnapshot) {
        self.consecutive_errors = 0;
        self.frames_rendered += 1;
        push_bounded(&mut self.tps_history, snap.active_policy.measured_tps);
        push_bounded(&mut self.alpha_history, snap.speculative_alpha * 100.0);
        push_bounded(&mut self.radix_hit_history, snap.radix_hit_rate * 100.0);

        let gen = snap.active_policy.generation;
        if let Some(prev_gen) = self.last_seen_generation {
            if gen > prev_gen {
                self.push_event(format!(
                    "RSI PROMOTED -> Gen #{gen} ({:.1} tok/s | depth={} width={} chunk={})",
                    snap.active_policy.measured_tps,
                    snap.active_policy.spec.tree_depth,
                    snap.active_policy.spec.branch_width,
                    snap.active_policy.kernels.prefill_chunk_tokens
                ));
            }
        } else {
            self.push_event(format!(
                "Attached to Dreadnought 1.0 @ Gen #{gen} ({:.1} tok/s baseline)",
                snap.active_policy.measured_tps
            ));
        }
        self.last_seen_generation = Some(gen);

        if let Some(prev_cyc) = self.last_warden_cycles {
            if snap.warden_cycles_completed > prev_cyc {
                self.push_event(format!(
                    "180s Warden Cycle #{} completed (warmed={} compacted={} tuned={})",
                    snap.warden_cycles_completed,
                    snap.warden_engram_pages_warmed,
                    snap.warden_pages_compacted,
                    snap.warden_buckets_autotuned
                ));
            }
        }
        self.last_warden_cycles = Some(snap.warden_cycles_completed);
    }

    fn push_event(&mut self, msg: String) {
        if self.event_log.len() >= 6 {
            self.event_log.pop_front();
        }
        self.event_log.push_back(msg);
    }

    /// Renders a complete, flicker-free ANSI frame into `String` (testable without a TTY).
    pub fn render_ansi_frame(&self, host: &str, snap: Option<&TelemetrySnapshot>) -> String {
        let mut f = String::with_capacity(4096);
        // Cursor home + clear-to-end-of-line per row prevents full-screen tear
        f.push_str("\x1b[H");
        let _ = writeln!(
            f,
            "{BOLD}{FG_AMBER}╔══════════════════════════════════════════════════════════════════════════════╗\x1b[K"
        );
        let _ = writeln!(
            f,
            "║     D R E A D N O U G H T   1 . 0   //   L I V E   T E L E M E T R Y   T O P ║\x1b[K"
        );
        let _ = writeln!(
            f,
            "╚══════════════════════════════════════════════════════════════════════════════╝{RESET}\x1b[K"
        );

        let Some(s) = snap else {
            let _ = writeln!(
                f,
                " {FG_RED}● OFFLINE{RESET} — Waiting for `{host}/v1/dreadnought/telemetry` (retries: {})...\x1b[K",
                self.consecutive_errors
            );
            let _ = writeln!(f, " {DIM}Press Ctrl+C to exit.{RESET}\x1b[J");
            return f;
        };

        let engine_mode = if s.in_flight_requests > 0 {
            format!("{FG_GREEN}● SERVING ({} in-flight){RESET}", s.in_flight_requests)
        } else if s.idle_seconds >= WARDEN_IDLE_TRIGGER_SECS {
            format!("{FG_AMBER}⚙ MAINTENANCE / RSI ACTIVE{RESET}")
        } else {
            format!("{FG_CYAN}◐ IDLE STANDBY{RESET}")
        };

        let _ = writeln!(
            f,
            " Endpoint: {BOLD}{host}{RESET}   Status: {engine_mode}   RSI Gen: {BOLD}{FG_GREEN}#{}{RESET}\x1b[K",
            s.active_policy.generation
        );
        let _ = writeln!(
            f,
            " {FG_SLATE}──────────────────────────────────────────────────────────────────────────────{RESET}\x1b[K"
        );

        // --- Panel 1: Throughput & Speculative Draft-Tree Efficiency ---
        let tps = s.active_policy.measured_tps;
        let alpha_pct = s.speculative_alpha * 100.0;
        let tok_per_step = s.speculative_mean_tokens_per_step;
        let _ = writeln!(
            f,
            " {BOLD}THROUGHPUT & SPECULATIVE DECODING{RESET}\x1b[K"
        );
        let _ = writeln!(
            f,
            " Calibrated Tok/s : {BOLD}{FG_GREEN}{:>7.1} tok/s{RESET} │ {} \x1b[K",
            tps,
            render_sparkline(&self.tps_history, HISTORY_LEN, FG_GREEN)
        );
        let _ = writeln!(
            f,
            " Draft Accept (α) : {BOLD}{FG_CYAN}{:>6.1} %{RESET} │ {} \x1b[K",
            alpha_pct,
            render_sparkline(&self.alpha_history, HISTORY_LEN, FG_CYAN)
        );
        let _ = writeln!(
            f,
            " Mean Tokens/Pass : {BOLD}{:>6.2}x{RESET} │ Tree Topology: depth={BOLD}{}{RESET} width={BOLD}{}{RESET} conf>={:.2}\x1b[K",
            tok_per_step,
            s.active_policy.spec.tree_depth,
            s.active_policy.spec.branch_width,
            s.active_policy.spec.draft_confidence_floor
        );
        let _ = writeln!(f, "\x1b[K");

        // --- Panel 2: RadixAttention KV Slab & Structured FSM Cache ---
        let kv_pct = ((s.kv_utilization_ratio as f64) * 100.0).clamp(0.0, 100.0);
        let radix_pct = (s.radix_hit_rate * 100.0).clamp(0.0, 100.0);
        let kv_color = if kv_pct > 90.0 {
            FG_RED
        } else if kv_pct > 75.0 {
            FG_AMBER
        } else {
            FG_GREEN
        };
        let _ = writeln!(
            f,
            " {BOLD}RADIXATTENTION KV SLAB & AUTOTUNER{RESET}\x1b[K"
        );
        let _ = writeln!(
            f,
            " VRAM KV Slab     : {} {BOLD}{:>5.1}%{RESET} (cached={} free={} pages)\x1b[K",
            render_bar(kv_pct / 100.0, 24, kv_color),
            kv_pct,
            s.radix_cached_pages,
            s.kv_free_pages
        );
        let _ = writeln!(
            f,
            " Radix Prefix Hit : {} {BOLD}{:>5.1}%{RESET} │ FSM Schema Hits: {BOLD}{}{RESET}\x1b[K",
            render_bar(radix_pct / 100.0, 24, FG_CYAN),
            radix_pct,
            s.fsm_cache_hits
        );
        let _ = writeln!(
            f,
            " Kernel Dispatch  : warps={BOLD}{}{RESET} chunk={BOLD}{}{RESET} │ Autotune Buckets: {BOLD}{}{RESET} cached ({} pending)\x1b[K",
            s.active_policy.kernels.paged_attn_warps,
            s.active_policy.kernels.prefill_chunk_tokens,
            s.autotune_cached_buckets,
            s.autotune_pending_misses
        );
        let _ = writeln!(f, "\x1b[K");

        // --- Panel 3: 180-Second Idle Warden & RSI Evolution Counters ---
        let warden_ratio = (s.idle_seconds / WARDEN_IDLE_TRIGGER_SECS).clamp(0.0, 1.0);
        let rem_secs = (WARDEN_IDLE_TRIGGER_SECS - s.idle_seconds).max(0.0);
        let _ = writeln!(
            f,
            " {BOLD}180-SECOND IDLE WARDEN & RECURSIVE SELF-IMPROVEMENT{RESET}\x1b[K"
        );
        let _ = writeln!(
            f,
            " Idle Countdown   : {} {BOLD}{:>5.1}s{RESET} / 180s ({:.0}s to maintenance)\x1b[K",
            render_bar(warden_ratio, 24, FG_AMBER),
            s.idle_seconds,
            rem_secs
        );
        let _ = writeln!(
            f,
            " Warden Totals    : cycles={BOLD}{}{RESET} (preempted={}) │ Engram warmed={BOLD}{}{RESET}pg │ compacted={BOLD}{}{RESET}pg\x1b[K",
            s.warden_cycles_completed,
            s.warden_cycles_preempted,
            s.warden_engram_pages_warmed,
            s.warden_pages_compacted
        );
        let _ = writeln!(
            f,
            " Evolution Totals : autotuned={BOLD}{}{RESET} buckets │ monotonic RSI promotions={BOLD}{FG_GREEN}{}{RESET}\x1b[K",
            s.warden_buckets_autotuned,
            s.warden_rsi_promotions
        );
        let _ = writeln!(
            f,
            " {FG_SLATE}──────────────────────────────────────────────────────────────────────────────{RESET}\x1b[K"
        );

        // --- Panel 4: Recent RSI & Warden Event Stream ---
        let _ = writeln!(f, " {BOLD}EVENT LOG{RESET}\x1b[K");
        if self.event_log.is_empty() {
            let _ = writeln!(
                f,
                " {DIM}(no maintenance or RSI transitions yet){RESET}\x1b[K"
            );
        } else {
            for ev in &self.event_log {
                let _ = writeln!(f, " {FG_AMBER}›{RESET} {ev}\x1b[K");
            }
        }
        let _ = writeln!(f, "\x1b[K");
        let _ = write!(
            f,
            " {DIM}[Ctrl+C] Exit   Refresh: {}ms   Frame #{}{RESET}\x1b[J",
            250, self.frames_rendered
        );
        f
    }
}

/// Interactive TUI entrypoint invoked by `dreadnought top [--addr HOST:PORT]`.
pub async fn run_top_tui(cfg: TopConfig) -> io::Result<()> {
    let _screen = if cfg.max_frames.is_none() {
        Some(AltScreenGuard::enter()?)
    } else {
        None
    };
    let mut state = TopDashboardState::default();
    let mut ticker = tokio::time::interval(cfg.refresh_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = ticker.tick() => {
                let snap = match fetch_telemetry_http(&cfg.endpoint_host_port).await {
                    Ok(s) => {
                        state.ingest(&s);
                        Some(s)
                    }
                    Err(_) => {
                        state.consecutive_errors += 1;
                        None
                    }
                };
                let frame = state.render_ansi_frame(&cfg.endpoint_host_port, snap.as_ref());
                let mut stdout = io::stdout().lock();
                stdout.write_all(frame.as_bytes())?;
                stdout.flush()?;
                if let Some(limit) = cfg.max_frames {
                    if state.frames_rendered >= limit || state.consecutive_errors >= limit {
                        break;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Polls `GET /v1/dreadnought/telemetry` over raw Tokio TCP with zero external HTTP client crates.
pub async fn fetch_telemetry_http(host_port: &str) -> Result<TelemetrySnapshot, String> {
    let req = format!(
        "GET /v1/dreadnought/telemetry HTTP/1.1\r\n\
         Host: {host_port}\r\n\
         Accept: application/json\r\n\
         Connection: close\r\n\r\n"
    );
    let mut stream = tokio::time::timeout(Duration::from_millis(800), TcpStream::connect(host_port))
        .await
        .map_err(|_| "connect timeout".to_string())?
        .map_err(|e| e.to_string())?;
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut raw = Vec::with_capacity(4096);
    stream
        .read_to_end(&mut raw)
        .await
        .map_err(|e| e.to_string())?;
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP headers".to_string())?;
    let body = &raw[header_end + 4..];
    serde_json::from_slice::<TelemetrySnapshot>(body).map_err(|e| e.to_string())
}

fn push_bounded(buf: &mut VecDeque<f64>, val: f64) {
    if buf.len() >= HISTORY_LEN {
        buf.pop_front();
    }
    buf.push_back(if val.is_finite() { val.max(0.0) } else { 0.0 });
}

/// Renders a fixed-width Unicode sparkline (`▁▂▃▄▅▆▇█`) scaled dynamically to `[0, max(series)]`.
pub fn render_sparkline(series: &VecDeque<f64>, width: usize, color: &str) -> String {
    let max_val = series
        .iter()
        .copied()
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let mut out = String::with_capacity(width * 4 + 16);
    out.push_str(color);
    let pad = width.saturating_sub(series.len());
    for _ in 0..pad {
        out.push('·');
    }
    for &v in series
        .iter()
        .rev()
        .take(width)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        let idx = (((v / max_val) * 7.0).round() as usize).min(7);
        out.push(SPARK_BLOCKS[idx]);
    }
    out.push_str(RESET);
    out
}

/// Renders a horizontal progress bar (`[████████░░░░░░░░]`).
pub fn render_bar(ratio: f64, width: usize, color: &str) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = ((clamped * (width as f64)).round() as usize).min(width);
    let empty = width - filled;
    let mut s = String::with_capacity(width * 4 + 24);
    s.push('[');
    s.push_str(color);
    for _ in 0..filled {
        s.push('█');
    }
    s.push_str(FG_SLATE);
    for _ in 0..empty {
        s.push('░');
    }
    s.push_str(RESET);
    s.push(']');
    s
}
