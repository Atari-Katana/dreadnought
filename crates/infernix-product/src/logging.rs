//! Pretty duration/size/rate formatters and stable per-key 256-color ANSI helpers
//! (`src/product/logging/pretty_format.h`, `src/product/log_colour/log_colour.h`).

use std::io::IsTerminal;

pub fn stderr_is_console() -> bool {
    std::io::stderr().is_terminal()
}

/// Formats bytes into binary GiB/MiB/KiB/B strings matching CLI diagnostics.
pub fn format_pretty_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_pretty_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "n/a".into();
    }
    if seconds >= 60.0 {
        format!("{:.2} m", seconds / 60.0)
    } else if seconds >= 1.0 {
        format!("{seconds:.2} s")
    } else {
        format!("{:.1} ms", seconds * 1000.0)
    }
}

pub fn format_pretty_rate(items_per_sec: f64, unit: &str) -> String {
    if !items_per_sec.is_finite() || items_per_sec <= 0.0 {
        return "n/a".into();
    }
    format!("{items_per_sec:.1} {unit}/s")
}

pub fn format_pretty_percent(fraction: f64) -> String {
    if !fraction.is_finite() {
        return "n/a".into();
    }
    format!("{:.1}%", fraction * 100.0)
}

/// Deterministic 256-color ANSI wrap keyed by metric name so repeated stats keep consistent colors.
pub fn colourize(text: &str, key: &str, enabled: bool) -> String {
    if !enabled {
        return text.to_owned();
    }
    let hash = key.bytes().fold(0x811c_9dc5u32, |acc, b| {
        acc.wrapping_add(u32::from(b)).wrapping_mul(0x0100_0193)
    });
    let palette = [39u8, 45, 51, 79, 85, 117, 141, 149, 179, 215, 221];
    let code = palette[(hash as usize) % palette.len()];
    format!("\x1b[38;5;{code}m{text}\x1b[0m")
}
