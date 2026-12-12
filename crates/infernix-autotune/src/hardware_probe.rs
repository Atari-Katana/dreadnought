//! Empirical hardware probe measuring CUDA HBM, PCIe H2D/D2H, SSD I/O, and CPU throughput.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use infernix_core::direct_io::{AlignedBuffer, ReadOnlyFile};
use infernix_core::host_system::{cpu_count, host_memory_snapshot, query_vram_budget};
use infernix_core::tuning::HardwareFingerprint;
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::KernelCache;
use infernix_ops::linear::{LinearOutDType, linear};

use crate::stats::{make_bf16_bytes, time_gpu_ms};
use crate::types::{AutotuneResult, GpuRuntime, HardwareMeasurements, TuneMode};

/// Probes real hardware capabilities and microbenchmarks for the selected CUDA device and host.
pub fn probe_hardware(
    device: i32,
    mode: TuneMode,
) -> AutotuneResult<(HardwareMeasurements, GpuRuntime)> {
    let ctx = CudaContext::new(device)?;
    let stream = CudaStream::new(&ctx)?;
    let cache = KernelCache::new();
    let vram = query_vram_budget(&ctx)?;
    let host_mem = host_memory_snapshot()?;
    let cpus = cpu_count();
    let info = ctx.info();

    let fingerprint = HardwareFingerprint {
        gpu_name: info.name.clone(),
        cc_major: info.cc_major,
        cc_minor: info.cc_minor,
        sm_count: info.sm_count,
        vram_total_bytes: vram.device_total,
        cpu_threads: cpus,
        ram_total_bytes: host_mem.total_physical,
        os_arch: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
    };

    let (warmup, iters) = mode.warmup_iters();
    let hbm_d2d_gbps = measure_hbm_d2d_gbps(&ctx, &stream, warmup, iters)?;
    let (pcie_h2d_bps, pcie_d2h_bps, pcie_transfer_batch_s, pcie_latency_us) =
        measure_pcie(&ctx, &stream, warmup, iters)?;
    let (ssd_seq_bps, ssd_direct_bps, ssd_batch_s) = measure_ssd(iters)?;
    let (cpu_dot_us_per_col, cpu_dispatch_base_us) = measure_cpu_gemv(cpus, iters);
    let (gpu_mma_per_col_us, gpu_prefill_token_s) =
        measure_gpu_compute(&ctx, &stream, &cache, warmup, iters)?;

    let measurements = HardwareMeasurements {
        fingerprint,
        vram_free_bytes: vram.device_free,
        ram_free_bytes: host_mem.available_physical,
        hbm_d2d_gbps,
        pcie_h2d_bps,
        pcie_d2h_bps,
        pcie_transfer_batch_s,
        pcie_latency_us,
        ssd_seq_bps,
        ssd_direct_bps,
        ssd_batch_s,
        cpu_dot_us_per_col,
        cpu_dispatch_base_us,
        gpu_mma_per_col_us,
        gpu_prefill_token_s,
    };

    Ok((measurements, GpuRuntime { ctx, stream, cache }))
}

fn measure_hbm_d2d_gbps(
    ctx: &CudaContext,
    stream: &CudaStream,
    warmup: usize,
    iters: usize,
) -> AutotuneResult<f64> {
    let copy_bytes = 32usize << 20;
    let mut src = DeviceBuffer::alloc(ctx, copy_bytes)?;
    let mut dst = DeviceBuffer::alloc(ctx, copy_bytes)?;
    src.memset_zero_async(stream)?;
    let stats = time_gpu_ms(ctx, stream, warmup, iters, || {
        dst.copy_from_device_async(&src, copy_bytes, stream)?;
        Ok(())
    })?;
    let seconds = stats.median / 1e3;
    Ok(((2.0 * (copy_bytes as f64)) / 1e9) / seconds.max(1e-9))
}

fn measure_pcie(
    ctx: &CudaContext,
    stream: &CudaStream,
    warmup: usize,
    iters: usize,
) -> AutotuneResult<(f64, f64, f64, f64)> {
    let bulk_bytes = 16usize << 20;
    let mut pinned = PinnedHostBuffer::alloc(ctx, bulk_bytes)?;
    for (idx, b) in pinned.as_mut_slice().iter_mut().enumerate() {
        *b = (idx & 0xFF) as u8;
    }
    let mut dev = DeviceBuffer::alloc(ctx, bulk_bytes)?;
    let h2d = time_gpu_ms(ctx, stream, warmup, iters, || {
        // SAFETY: `pinned` outlives synchronous completion in `time_gpu_ms`.
        unsafe { dev.copy_from_host_async(pinned.as_slice(), stream)? };
        Ok(())
    })?;
    let d2h = time_gpu_ms(ctx, stream, warmup, iters, || {
        // SAFETY: `pinned` outlives synchronous completion in `time_gpu_ms`.
        unsafe { dev.copy_to_host_async(pinned.as_mut_slice(), stream)? };
        Ok(())
    })?;

    // Small 64 KiB pinned transfer to isolate per-batch PCIe submission latency.
    let small_bytes = 64usize << 10;
    let small_pin = PinnedHostBuffer::alloc(ctx, small_bytes)?;
    let mut small_dev = DeviceBuffer::alloc(ctx, small_bytes)?;
    let ev0 = CudaEvent::new(ctx, true)?;
    let ev1 = CudaEvent::new(ctx, true)?;
    for _ in 0..warmup {
        unsafe { small_dev.copy_from_host_async(small_pin.as_slice(), stream)? };
    }
    stream.synchronize()?;
    let mut small_samples = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        ev0.record(stream)?;
        unsafe { small_dev.copy_from_host_async(small_pin.as_slice(), stream)? };
        ev1.record(stream)?;
        ev1.synchronize()?;
        small_samples.push(f64::from(ev1.elapsed_ms(&ev0)?).max(1e-4));
    }
    small_samples.sort_by(f64::total_cmp);
    let med_small_ms = small_samples[small_samples.len() / 2];

    let h2d_bps = (bulk_bytes as f64) / (h2d.median / 1e3).max(1e-9);
    let d2h_bps = (bulk_bytes as f64) / (d2h.median / 1e3).max(1e-9);
    let batch_s = (med_small_ms / 1e3).clamp(1e-6, 0.05);
    let latency_us = (med_small_ms * 1000.0).max(1.0);
    Ok((h2d_bps, d2h_bps, batch_s, latency_us))
}

fn measure_ssd(iters: usize) -> AutotuneResult<(f64, f64, f64)> {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("infernix-autotune-io-{}.bin", std::process::id()));
    let total_bytes = 16usize << 20;
    let chunk = vec![0xA5u8; 1usize << 20];
    {
        let mut f = File::create(&path)?;
        for _ in 0..(total_bytes / chunk.len()) {
            f.write_all(&chunk)?;
        }
        f.flush()?;
    }

    let mut read_buf = vec![0u8; total_bytes];
    let mut seq_samples = Vec::with_capacity(iters.max(2));
    {
        let mut f = File::open(&path)?;
        for _ in 0..iters.clamp(2, 5) {
            f.seek(SeekFrom::Start(0))?;
            let t0 = Instant::now();
            f.read_exact(&mut read_buf)?;
            let sec = t0.elapsed().as_secs_f64().max(1e-6);
            seq_samples.push((total_bytes as f64) / sec);
        }
    }
    seq_samples.sort_by(f64::total_cmp);
    let seq_bps = seq_samples[seq_samples.len() / 2];

    let ro = ReadOnlyFile::open(&path)?;
    let mut aligned = AlignedBuffer::zeroed(1usize << 20)?;
    let mut direct_samples = Vec::new();
    for _ in 0..iters.clamp(2, 5) {
        let t0 = Instant::now();
        let mut off = 0u64;
        while off < total_bytes as u64 {
            let n = ro.read_direct(off, &mut aligned)?;
            if n == 0 {
                break;
            }
            off += n as u64;
        }
        let sec = t0.elapsed().as_secs_f64().max(1e-6);
        direct_samples.push((off as f64) / sec);
    }
    direct_samples.sort_by(f64::total_cmp);
    let direct_bps = direct_samples[direct_samples.len() / 2];

    let mut small = AlignedBuffer::zeroed(4096)?;
    let t0 = Instant::now();
    let _ = ro.read_direct(0, &mut small)?;
    let batch_s = t0.elapsed().as_secs_f64().clamp(1e-6, 0.05);

    let _ = std::fs::remove_file(&path);
    Ok((seq_bps, direct_bps, batch_s))
}

fn measure_cpu_gemv(cpus: usize, iters: usize) -> (f64, f64) {
    let cols = 64usize;
    let k = 2048usize;
    let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let w: Vec<u16> = (0..cols * k)
        .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.02).to_bits())
        .collect();
    let workers = cpus.clamp(1, 16);
    let rows_per = cols.div_ceil(workers);

    let t0 = Instant::now();
    for _ in 0..iters.clamp(2, 4) {
        std::thread::scope(|s| {
            for blk in w.chunks(rows_per * k) {
                s.spawn(|| {
                    let mut sum = 0.0f32;
                    for row in blk.chunks_exact(k) {
                        let mut acc = 0.0f32;
                        for (&wb, &xv) in row.iter().zip(x.iter()) {
                            acc += bf16::from_bits(wb).to_f32() * xv;
                        }
                        sum += acc;
                    }
                    std::hint::black_box(sum);
                });
            }
        });
    }
    let avg_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters.clamp(2, 4) as f64);
    let per_col_us = (avg_us / (cols as f64)).max(0.05);
    let base_us = (avg_us * 0.15).clamp(1.0, 500.0);
    (per_col_us, base_us)
}

fn measure_gpu_compute(
    ctx: &CudaContext,
    stream: &CudaStream,
    cache: &KernelCache,
    warmup: usize,
    iters: usize,
) -> AutotuneResult<(f64, f64)> {
    let (m, n, k) = (64usize, 2048usize, 2048usize);
    let x_bytes = make_bf16_bytes(m * k, 0.04, 13);
    let w_bytes = make_bf16_bytes(n * k, 0.03, 17);
    let mut d_x = DeviceBuffer::alloc(ctx, x_bytes.len())?;
    let mut d_w = DeviceBuffer::alloc(ctx, w_bytes.len())?;
    let d_y = DeviceBuffer::alloc(ctx, m * n * 2)?;
    d_x.copy_from_host(&x_bytes)?;
    d_w.copy_from_host(&w_bytes)?;
    let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])?;

    let stats = time_gpu_ms(ctx, stream, warmup, iters, || {
        linear(
            cache,
            ctx,
            stream,
            d_x.as_device_ptr(),
            d_w.as_device_ptr(),
            &geom,
            m,
            d_y.as_device_ptr(),
            LinearOutDType::Bf16,
        )?;
        Ok(())
    })?;
    let mma_per_col_us = ((stats.median * 1000.0) / (n as f64)).max(0.01);
    // Approximate full-layer per-token prefill cost (~8 GEMM projections x 32 layers / M).
    let prefill_token_s = ((stats.median / 1000.0) * 256.0 / (m as f64)).clamp(1e-6, 0.1);
    Ok((mma_per_col_us, prefill_token_s))
}
