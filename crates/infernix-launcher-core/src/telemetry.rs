//! Hardware telemetry sampler: GPU stats via `nvidia-smi` (with CUDA fallback),
//! host RAM via `infernix_core::host_system`, and CPU load via `/proc/stat` or `GetSystemTimes`.

use std::collections::VecDeque;
#[cfg(not(windows))]
use std::fs;
use std::process::Command;

use infernix_core::host_system::host_memory_snapshot;

use crate::store::now_ms;
use crate::types::TelemetrySample;

pub struct TelemetryCollector {
    prev_cpu_total: u64,
    prev_cpu_idle: u64,
    history: VecDeque<TelemetrySample>,
}

impl Default for TelemetryCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryCollector {
    pub fn new() -> Self {
        let cap = infernix_core::tuning::active_tuning()
            .launcher
            .telemetry_history_cap
            .max(1);
        Self {
            prev_cpu_total: 0,
            prev_cpu_idle: 0,
            history: VecDeque::with_capacity(cap),
        }
    }

    pub fn sample_now(&mut self) -> TelemetrySample {
        let cpu_percent = self.read_cpu_percent();
        let host_mem = host_memory_snapshot().unwrap_or_default();
        let ram_total = host_mem.total_physical;
        let ram_used = ram_total.saturating_sub(host_mem.available_physical);
        let (gpu_name, vram_used, vram_total, gpu_util, gpu_temp) = read_gpu_metrics();

        let sample = TelemetrySample {
            t: now_ms(),
            cpu_percent,
            ram_used_bytes: ram_used,
            ram_total_bytes: ram_total,
            gpu_name,
            vram_used_bytes: vram_used,
            vram_total_bytes: vram_total,
            gpu_util_percent: gpu_util,
            gpu_temp_c: gpu_temp,
        };
        let cap = infernix_core::tuning::active_tuning()
            .launcher
            .telemetry_history_cap
            .max(1);
        while self.history.len() >= cap {
            self.history.pop_front();
        }
        self.history.push_back(sample.clone());
        sample
    }

    pub fn history(&self) -> Vec<TelemetrySample> {
        self.history.iter().cloned().collect()
    }

    pub fn latest(&self) -> Option<TelemetrySample> {
        self.history.back().cloned()
    }

    fn read_cpu_percent(&mut self) -> f32 {
        #[cfg(windows)]
        {
            #[repr(C)]
            #[derive(Default, Clone, Copy)]
            struct FileTime {
                dw_low_date_time: u32,
                dw_high_date_time: u32,
            }
            impl FileTime {
                fn to_u64(self) -> u64 {
                    (u64::from(self.dw_high_date_time) << 32) | u64::from(self.dw_low_date_time)
                }
            }
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetSystemTimes(
                    lp_idle_time: *mut FileTime,
                    lp_kernel_time: *mut FileTime,
                    lp_user_time: *mut FileTime,
                ) -> i32;
            }
            let (mut idle_ft, mut kernel_ft, mut user_ft) = (
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
            );
            // SAFETY: Valid pointers to stack-allocated FILETIME structs.
            if unsafe { GetSystemTimes(&mut idle_ft, &mut kernel_ft, &mut user_ft) } == 0 {
                return 0.0;
            }
            let idle = idle_ft.to_u64();
            // `kernel_ft` in GetSystemTimes includes `idle_ft`.
            let total = kernel_ft.to_u64().saturating_add(user_ft.to_u64());
            let d_total = total.saturating_sub(self.prev_cpu_total);
            let d_idle = idle.saturating_sub(self.prev_cpu_idle);
            self.prev_cpu_total = total;
            self.prev_cpu_idle = idle;
            if d_total == 0 {
                0.0
            } else {
                ((d_total.saturating_sub(d_idle)) as f32 / d_total as f32) * 100.0
            }
        }
        #[cfg(not(windows))]
        {
            let Ok(raw) = fs::read_to_string("/proc/stat") else {
                return 0.0;
            };
            let Some(first) = raw.lines().next() else {
                return 0.0;
            };
            let nums: Vec<u64> = first
                .split_whitespace()
                .skip(1)
                .filter_map(|s| s.parse::<u64>().ok())
                .collect();
            if nums.len() < 4 {
                return 0.0;
            }
            let idle = nums[3] + nums.get(4).copied().unwrap_or(0);
            let total: u64 = nums.iter().sum();
            let d_total = total.saturating_sub(self.prev_cpu_total);
            let d_idle = idle.saturating_sub(self.prev_cpu_idle);
            self.prev_cpu_total = total;
            self.prev_cpu_idle = idle;
            if d_total == 0 {
                0.0
            } else {
                ((d_total.saturating_sub(d_idle)) as f32 / d_total as f32) * 100.0
            }
        }
    }
}

fn read_gpu_metrics() -> (Option<String>, u64, u64, Option<f32>, Option<f32>) {
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        && out.status.success()
        && let Ok(text) = String::from_utf8(out.stdout)
        && let Some(line) = text.lines().next()
    {
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() >= 5 {
            let name = (!cols[0].is_empty()).then(|| cols[0].to_owned());
            let used_mib = cols[1].parse::<u64>().unwrap_or(0);
            let total_mib = cols[2].parse::<u64>().unwrap_or(0);
            let util = cols[3].parse::<f32>().ok();
            let temp = cols[4].parse::<f32>().ok();
            return (name, used_mib << 20, total_mib << 20, util, temp);
        }
    }

    if let Ok(ctx) = infernix_core::cuda::CudaContext::new(0)
        && let Ok(info_mem) = ctx.mem_info()
    {
        let info = infernix_core::cuda::inspect_device(0).ok();
        return (
            info.map(|i| i.name),
            (info_mem.total_bytes as u64).saturating_sub(info_mem.free_bytes as u64),
            info_mem.total_bytes as u64,
            None,
            None,
        );
    }

    (None, 0, 0, None, None)
}
