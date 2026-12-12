//! Shared timing, allocation, and elementwise benchmark helpers for `bench-kernels`.

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaEvent, CudaStream, DeviceBuffer};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};
use infernix_ops::elementwise::{residual_add_bf16, swiglu_packed_bf16};
use infernix_ops::kernel_cache::KernelCache;
use serde_json::{Value, json};

pub fn time_gpu_op<F>(
    ctx: &CudaContext,
    stream: &CudaStream,
    warmup: usize,
    iters: usize,
    mut op: F,
) -> Result<f64, String>
where
    F: FnMut() -> Result<(), String>,
{
    for _ in 0..warmup {
        op()?;
    }
    stream.synchronize().map_err(|e| e.to_string())?;
    let ev_start = CudaEvent::new(ctx, true).map_err(|e| e.to_string())?;
    let ev_stop = CudaEvent::new(ctx, true).map_err(|e| e.to_string())?;
    ev_start.record(stream).map_err(|e| e.to_string())?;
    for _ in 0..iters {
        op()?;
    }
    ev_stop.record(stream).map_err(|e| e.to_string())?;
    ev_stop.synchronize().map_err(|e| e.to_string())?;
    let total_ms = f64::from(ev_stop.elapsed_ms(&ev_start).map_err(|e| e.to_string())?);
    Ok(total_ms / (iters as f64))
}

pub fn alloc_pattern_bf16(
    ctx: &CudaContext,
    elems: usize,
    scale: f32,
) -> Result<DeviceBuffer, String> {
    let bytes: Vec<u8> = (0..elems)
        .flat_map(|i| {
            let v = (((i % 29) as f32) - 14.0) * scale;
            bf16::from_f32(v).to_bits().to_le_bytes()
        })
        .collect();
    let mut buf = DeviceBuffer::alloc(ctx, bytes.len()).map_err(|e| e.to_string())?;
    buf.copy_from_host(&bytes).map_err(|e| e.to_string())?;
    Ok(buf)
}

pub fn alloc_pattern_f32(
    ctx: &CudaContext,
    elems: usize,
    scale: f32,
) -> Result<DeviceBuffer, String> {
    let bytes: Vec<u8> = (0..elems)
        .flat_map(|i| ((((i % 31) as f32) - 15.0) * scale).to_le_bytes())
        .collect();
    let mut buf = DeviceBuffer::alloc(ctx, bytes.len()).map_err(|e| e.to_string())?;
    buf.copy_from_host(&bytes).map_err(|e| e.to_string())?;
    Ok(buf)
}

pub fn alloc_nvfp4_weights(
    ctx: &CudaContext,
    n: usize,
    k: usize,
) -> Result<(WeightGeometry, DeviceBuffer), String> {
    let geom = weight_geometry(
        QType::Nvfp4Mul,
        QuantLayout::BlockScaleK16M128x4,
        &[n as u64, k as u64],
    )
    .map_err(|e| e.to_string())?;
    let mut raw = vec![0x34u8; geom.bytes as usize];
    let soff = geom.scale_offset as usize;
    let doff = geom.divisor_offset as usize;
    for b in &mut raw[soff..doff] {
        *b = 0x38;
    }
    raw[doff..doff + 4].copy_from_slice(&1.0f32.to_le_bytes());
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).map_err(|e| e.to_string())?;
    buf.copy_from_host(&raw).map_err(|e| e.to_string())?;
    Ok((geom, buf))
}

pub fn record_metric(name: &str, per_iter_ms: f64, bytes_or_flops: f64, unit: &str) -> Value {
    let rate = if per_iter_ms > 0.0 {
        (bytes_or_flops / 1e9) / (per_iter_ms / 1e3)
    } else {
        0.0
    };
    json!({
        "name": name,
        "per_iter_ms": per_iter_ms,
        "rate": rate,
        "rate_unit": unit,
    })
}

pub fn bench_elementwise_metrics(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    warmup: usize,
    iters: usize,
    metrics: &mut Vec<Value>,
) -> Result<(), String> {
    let (m, h, inter) = (128usize, 5120usize, 17_408usize);
    let d_a = alloc_pattern_bf16(ctx, m * inter * 2, 0.05)?;
    let d_b = alloc_pattern_bf16(ctx, m * h, 0.03)?;
    let d_o = DeviceBuffer::alloc(ctx, m * inter * 2).map_err(|e| e.to_string())?;
    let ms_res = time_gpu_op(ctx, stream, warmup, iters, || {
        residual_add_bf16(
            cache,
            ctx,
            stream,
            d_a.as_device_ptr(),
            d_b.as_device_ptr(),
            d_o.as_device_ptr(),
            m * h,
        )
        .map_err(|e| e.to_string())
    })?;
    metrics.push(record_metric(
        "res_add_128x5120",
        ms_res,
        (m * h * 6) as f64,
        "GB/s",
    ));
    let ms_sw = time_gpu_op(ctx, stream, warmup, iters, || {
        swiglu_packed_bf16(
            cache,
            ctx,
            stream,
            d_a.as_device_ptr(),
            d_o.as_device_ptr(),
            m,
            inter,
        )
        .map_err(|e| e.to_string())
    })?;
    metrics.push(record_metric(
        "swiglu_128x17408",
        ms_sw,
        (m * inter * 6) as f64,
        "GB/s",
    ));
    Ok(())
}
