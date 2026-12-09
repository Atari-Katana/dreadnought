//! Host CPU, RAM, cgroup, WSL, and CUDA VRAM budget inspection.

use std::fs;
use std::path::Path;

use crate::cuda::CudaContext;
use crate::error::{CoreError, CoreResult};

/// Default safety margin preserved when querying VRAM budgets (128 MiB).
pub const PAST_BUDGET_MARGIN_BYTES: u64 = 128 << 20;

/// Tolerance when measuring whether a GPU allocation spilled to shared host RAM (32 MiB).
pub const SPILL_TOLERANCE_BYTES: u64 = 32 << 20;

/// Host memory readings from `/proc/meminfo`, `/proc/self/status`, and cgroup limits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostMemorySnapshot {
    pub total_physical: u64,
    pub available_physical: u64,
    pub available_commit: u64,
    pub process_private: u64,
    pub process_resident: u64,
}

/// Hardware VRAM snapshot from CUDA driver telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramBudget {
    pub device_free: u64,
    pub device_total: u64,
}

/// Returns the number of online logical CPU threads available to the process.
pub fn cpu_count() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
}

/// Checks whether a `/proc/sys/kernel/osrelease` string indicates WSL2.
pub fn kernel_release_is_wsl(release: &str) -> bool {
    release.contains("Microsoft") || release.contains("microsoft")
}

/// Checks whether this process runs under WSL2.
pub fn host_is_wsl() -> bool {
    fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| kernel_release_is_wsl(&s))
        .unwrap_or(false)
}

fn parse_kib_field(contents: &str, key: &str) -> Option<u64> {
    for line in contents.lines() {
        let Some(rest) = line.strip_prefix(key) else {
            continue;
        };
        let trimmed = rest.trim_start();
        let num_str = trimmed.split_whitespace().next()?;
        let kib: u64 = num_str.parse().ok()?;
        return kib.checked_mul(1024);
    }
    None
}

fn read_cgroup_remaining_bytes(resident: u64) -> Option<u64> {
    let cgroup_rel = fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = cgroup_rel
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .map(str::trim)?;
    let rel_trimmed = rel.trim_start_matches('/');
    let dir = Path::new("/sys/fs/cgroup").join(rel_trimmed);

    for ancestor in dir.ancestors() {
        let max_path = ancestor.join("memory.max");
        let cur_path = ancestor.join("memory.current");
        let Ok(max_raw) = fs::read_to_string(&max_path) else {
            continue;
        };
        let max_s = max_raw.trim();
        if max_s == "max" {
            continue;
        }
        if let Ok(limit) = max_s.parse::<u64>() {
            let current = fs::read_to_string(&cur_path)
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(resident);
            return Some(limit.saturating_sub(current));
        }
    }
    None
}

/// Captures a snapshot of host physical memory, swap, cgroup caps, and process RSS.
pub fn host_memory_snapshot() -> CoreResult<HostMemorySnapshot> {
    let meminfo = fs::read_to_string("/proc/meminfo").map_err(CoreError::Io)?;
    let total_physical = parse_kib_field(&meminfo, "MemTotal:").unwrap_or(0);
    let mut available_physical = parse_kib_field(&meminfo, "MemAvailable:")
        .or_else(|| parse_kib_field(&meminfo, "MemFree:"))
        .unwrap_or(0);
    let swap_free = parse_kib_field(&meminfo, "SwapFree:").unwrap_or(0);

    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let rss = parse_kib_field(&status, "VmRSS:").unwrap_or(0);

    if let Some(cgroup_avail) = read_cgroup_remaining_bytes(rss) {
        available_physical = available_physical.min(cgroup_avail);
    }

    Ok(HostMemorySnapshot {
        total_physical,
        available_physical,
        available_commit: available_physical.saturating_add(swap_free),
        process_private: rss,
        process_resident: rss,
    })
}

/// Returns available physical RAM bytes immediately allocatable without heavy paging.
pub fn available_host_memory_bytes() -> CoreResult<u64> {
    Ok(host_memory_snapshot()?.available_physical)
}

/// Queries free and total VRAM bytes for an initialized `CudaContext`.
pub fn query_vram_budget(ctx: &CudaContext) -> CoreResult<VramBudget> {
    let info = ctx.mem_info()?;
    Ok(VramBudget {
        device_free: info.free_bytes as u64,
        device_total: info.total_bytes as u64,
    })
}

/// Computes bytes of an allocation step that spilled to system memory based on VRAM drop.
pub fn spill_shortfall(free_before: u64, free_after: u64, bytes: u64, tolerance: u64) -> u64 {
    let drop = free_before.saturating_sub(free_after);
    if drop.saturating_add(tolerance) >= bytes {
        0
    } else {
        bytes.saturating_sub(drop.saturating_add(tolerance))
    }
}
