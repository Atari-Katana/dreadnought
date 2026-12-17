//! Host CPU, RAM, cgroup, WSL, and CUDA VRAM budget inspection.

use std::fs;
#[cfg(not(windows))]
use std::path::Path;

use crate::cuda::CudaContext;
use crate::error::{CoreError, CoreResult};

/// Default safety margin preserved when querying VRAM budgets (128 MiB).
pub const PAST_BUDGET_MARGIN_BYTES: u64 = 128 << 20;

/// Tolerance when measuring whether a GPU allocation spilled to shared host RAM (32 MiB).
pub const SPILL_TOLERANCE_BYTES: u64 = 32 << 20;

/// Active tuned VRAM safety margin in bytes.
pub fn past_budget_margin_bytes() -> u64 {
    crate::tuning::active_tuning().core.past_budget_margin_bytes
}

/// Active tuned host-spill detection tolerance in bytes.
pub fn spill_tolerance_bytes() -> u64 {
    crate::tuning::active_tuning().core.spill_tolerance_bytes
}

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

#[cfg(not(windows))]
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

#[cfg(not(windows))]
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

/// Captures a snapshot of host physical memory, swap/commit limits, and process RSS.
#[cfg(not(windows))]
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

/// Captures a snapshot of host physical memory, commit limit, and process working set on Windows.
#[cfg(windows)]
pub fn host_memory_snapshot() -> CoreResult<HostMemorySnapshot> {
    use std::ffi::c_void;
    use std::mem::size_of;

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status.dw_length` is initialized to the exact struct size.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return Err(CoreError::Io(std::io::Error::last_os_error()));
    }

    let mut pmc = ProcessMemoryCounters {
        cb: size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    // SAFETY: `GetCurrentProcess()` returns a valid pseudo-handle and `pmc.cb` is exact.
    let pmc_ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut pmc,
            size_of::<ProcessMemoryCounters>() as u32,
        )
    };
    let (process_private, process_resident) = if pmc_ok != 0 {
        (pmc.pagefile_usage as u64, pmc.working_set_size as u64)
    } else {
        (0, 0)
    };

    Ok(HostMemorySnapshot {
        total_physical: status.ull_total_phys,
        available_physical: status.ull_avail_phys,
        available_commit: status.ull_avail_page_file,
        process_private,
        process_resident,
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
