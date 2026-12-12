//! GPU CUDA-event timing, CPU timing, distribution summaries, and numerical oracle guards.

use std::time::Instant;

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaEvent, CudaStream, DeviceBuffer};

use crate::types::{AutotuneError, AutotuneResult};

/// Statistical summary over repeated timing samples.
#[derive(Debug, Clone, Copy)]
pub struct TimingStats {
    pub median: f64,
    pub min: f64,
    pub iqr: f64,
}

pub fn summarize_samples(mut samples: Vec<f64>) -> TimingStats {
    if samples.is_empty() {
        return TimingStats {
            median: 0.0,
            min: 0.0,
            iqr: 0.0,
        };
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let median = if n.is_multiple_of(2) {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    } else {
        samples[n / 2]
    };
    let q1 = samples[n / 4];
    let q3 = samples[(3 * n) / 4];
    TimingStats {
        median,
        min: samples[0],
        iqr: (q3 - q1).max(0.0),
    }
}

/// Measures per-invocation GPU kernel latency in milliseconds using hardware `CudaEvent` timers.
pub fn time_gpu_ms<F>(
    ctx: &CudaContext,
    stream: &CudaStream,
    warmup: usize,
    iters: usize,
    mut launch: F,
) -> AutotuneResult<TimingStats>
where
    F: FnMut() -> AutotuneResult<()>,
{
    let start = CudaEvent::new(ctx, true)?;
    let stop = CudaEvent::new(ctx, true)?;
    for _ in 0..warmup {
        launch()?;
    }
    stream.synchronize()?;

    let mut samples = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        start.record(stream)?;
        launch()?;
        stop.record(stream)?;
        stop.synchronize()?;
        let ms = f64::from(stop.elapsed_ms(&start)?).max(1e-6);
        samples.push(ms);
    }
    Ok(summarize_samples(samples))
}

/// Measures CPU microbenchmark latency in microseconds using monotonic wall clock.
pub fn time_cpu_us<F>(warmup: usize, iters: usize, mut work: F) -> AutotuneResult<TimingStats>
where
    F: FnMut() -> AutotuneResult<()>,
{
    for _ in 0..warmup {
        work()?;
    }
    let mut samples = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        work()?;
        let us = t0.elapsed().as_secs_f64() * 1e6;
        samples.push(us.max(1e-3));
    }
    Ok(summarize_samples(samples))
}

/// Copies a BF16 device buffer back to host `f32` values for accuracy verification.
pub fn read_bf16_device(buf: &DeviceBuffer, len: usize) -> AutotuneResult<Vec<f32>> {
    let byte_len = len * 2;
    let mut raw = vec![0u8; byte_len];
    buf.copy_to_host(&mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}

/// Copies an FP32 device buffer back to host `f32` values for accuracy verification.
pub fn read_f32_device(buf: &DeviceBuffer, len: usize) -> AutotuneResult<Vec<f32>> {
    let mut raw = vec![0u8; len * 4];
    buf.copy_to_host(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Verifies `candidate` against `reference`, returning `VerificationFailed` if non-finite or beyond tolerance.
pub fn verify_close(
    tuner_id: &str,
    reference: &[f32],
    candidate: &[f32],
    max_abs_tol: f32,
    rel_l2_tol: f64,
) -> AutotuneResult<f64> {
    if reference.len() != candidate.len() || reference.is_empty() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: format!(
                "length mismatch ref={} cand={}",
                reference.len(),
                candidate.len()
            ),
        });
    }
    let mut max_abs = 0.0f32;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (idx, (&r, &c)) in reference.iter().zip(candidate.iter()).enumerate() {
        if !r.is_finite() || !c.is_finite() {
            return Err(AutotuneError::VerificationFailed {
                tuner_id: tuner_id.to_owned(),
                reason: format!("non-finite element at index {idx} (ref={r}, cand={c})"),
            });
        }
        let d = (r - c).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += f64::from(r - c) * f64::from(r - c);
        ref_sq += f64::from(r) * f64::from(r);
    }
    let rel_l2 = (diff_sq / ref_sq.max(1e-12)).sqrt();
    if max_abs > max_abs_tol && rel_l2 > rel_l2_tol {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: format!(
                "max_abs={max_abs:.5} > {max_abs_tol:.5} and rel_l2={rel_l2:.5} > {rel_l2_tol:.5}"
            ),
        });
    }
    Ok(rel_l2)
}

/// Generates deterministic seeded BF16 bytes `[len]` for GPU kernel benchmarks.
pub fn make_bf16_bytes(len: usize, scale: f32, seed_mul: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = (((i.wrapping_mul(seed_mul) % 29) as f32) - 14.0) * scale;
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

/// Generates deterministic seeded FP32 bytes `[len]`.
pub fn make_f32_bytes(len: usize, scale: f32, seed_mul: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for i in 0..len {
        let v = (((i.wrapping_mul(seed_mul) % 31) as f32) - 15.0) * scale;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
