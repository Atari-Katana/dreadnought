//! Offset-sorted, double-buffered pinned-memory async GPU weight streamer.

use std::sync::mpsc;

use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaEvent, CudaStream, PinnedHostBuffer};
use infernix_core::dtype::{DType, dtype_size};
use infernix_core::weight::QType;

use crate::error::{ModelError, ModelResult};
use crate::weights_loader::LoadedTensorObject;

const STAGING_BYTES: usize = 16 * 1024 * 1024;
const ASYNC_PIPELINE_THRESHOLD_BYTES: u64 = 2 * 1024 * 1024;

pub(crate) struct GpuUploadJob {
    pub obj_idx: usize,
    pub logical_offset: u64,
    pub bytes: u64,
}

struct UploadChunk {
    obj_idx: usize,
    logical_offset: u64,
    dst_offset: usize,
    len: usize,
}

struct CopyOp {
    obj_idx: usize,
    dst_offset: usize,
    src_offset: usize,
    len: usize,
}

struct StagingSlot {
    id: usize,
    buf: PinnedHostBuffer,
}

/// Uploads GPU tensor payloads for `jobs` sequentially by artifact offset using
/// double-buffered page-locked staging and asynchronous `cuMemcpyHtoDAsync`.
pub(crate) fn stream_upload_gpu_tensors(
    ctx: &CudaContext,
    reader: &ArtifactReader,
    mut jobs: Vec<GpuUploadJob>,
    objects: &mut [LoadedTensorObject],
) -> ModelResult<()> {
    jobs.retain(|j| j.bytes > 0);
    if jobs.is_empty() {
        return Ok(());
    }
    jobs.sort_unstable_by_key(|j| j.logical_offset);

    let total_bytes: u64 = jobs.iter().map(|j| j.bytes).sum();
    if total_bytes <= ASYNC_PIPELINE_THRESHOLD_BYTES {
        return upload_small_sync(reader, &jobs, objects);
    }

    reader.prepare_sequential_read()?;

    let mut chunks = Vec::with_capacity(jobs.len());
    let mut max_chunk_len = 0usize;
    for job in &jobs {
        let mut done = 0u64;
        while done < job.bytes {
            let chunk_len = (job.bytes - done).min(STAGING_BYTES as u64) as usize;
            max_chunk_len = max_chunk_len.max(chunk_len);
            chunks.push(UploadChunk {
                obj_idx: job.obj_idx,
                logical_offset: job.logical_offset + done,
                dst_offset: done as usize,
                len: chunk_len,
            });
            done += chunk_len as u64;
        }
    }

    let staging_bytes = STAGING_BYTES
        .min(total_bytes as usize)
        .max(max_chunk_len)
        .max(4096);
    let slot0 = StagingSlot {
        id: 0,
        buf: PinnedHostBuffer::alloc(ctx, staging_bytes)?,
    };
    let slot1 = StagingSlot {
        id: 1,
        buf: PinnedHostBuffer::alloc(ctx, staging_bytes)?,
    };
    let upload_stream = CudaStream::new(ctx)?;
    let events = [CudaEvent::new(ctx, false)?, CudaEvent::new(ctx, false)?];

    let (free_tx, free_rx) = mpsc::channel::<StagingSlot>();
    let (filled_tx, filled_rx) = mpsc::channel::<(StagingSlot, Vec<CopyOp>)>();
    let _ = free_tx.send(slot0);
    let _ = free_tx.send(slot1);

    std::thread::scope(|scope| {
        let reader_handle = scope.spawn(move || -> ModelResult<()> {
            let mut ci = 0usize;
            while ci < chunks.len() {
                let Ok(mut slot) = free_rx.recv() else {
                    break;
                };
                let buf_cap = slot.buf.bytes();
                let dst_slice = slot.buf.as_mut_slice();
                let mut packed = 0usize;
                let mut ops = Vec::new();
                while ci < chunks.len() {
                    let run_start_ci = ci;
                    let run_log_off = chunks[ci].logical_offset;
                    let run_buf_off = packed;
                    let mut run_end_log = run_log_off;
                    while ci < chunks.len() {
                        let c = &chunks[ci];
                        if packed + c.len > buf_cap {
                            break;
                        }
                        if ci > run_start_ci && c.logical_offset != run_end_log {
                            break;
                        }
                        ops.push(CopyOp {
                            obj_idx: c.obj_idx,
                            dst_offset: c.dst_offset,
                            src_offset: packed,
                            len: c.len,
                        });
                        packed += c.len;
                        run_end_log += c.len as u64;
                        ci += 1;
                    }
                    let read_len = packed - run_buf_off;
                    if read_len == 0 {
                        break;
                    }
                    reader.read_into(run_log_off, &mut dst_slice[run_buf_off..packed])?;
                    if ci < chunks.len() && packed + chunks[ci].len > buf_cap {
                        break;
                    }
                }
                if filled_tx.send((slot, ops)).is_err() {
                    break;
                }
            }
            drop(filled_tx);
            Ok(())
        });

        let mut in_flight: Option<StagingSlot> = None;
        let mut gpu_res: ModelResult<()> = Ok(());
        while let Ok((slot, ops)) = filled_rx.recv() {
            let src_slice = slot.buf.as_slice();
            for op in &ops {
                let Some(dbuf) = objects[op.obj_idx].device_buf.as_mut() else {
                    continue;
                };
                // SAFETY: `slot.buf` is page-locked and remains live until `events[slot.id]` syncs.
                let res = unsafe {
                    dbuf.copy_from_host_at_async(
                        op.dst_offset,
                        &src_slice[op.src_offset..op.src_offset + op.len],
                        &upload_stream,
                    )
                };
                if let Err(err) = res {
                    gpu_res = Err(err.into());
                    break;
                }
            }
            if gpu_res.is_err() {
                in_flight = Some(slot);
                break;
            }
            if let Err(err) = events[slot.id].record(&upload_stream) {
                gpu_res = Err(err.into());
                in_flight = Some(slot);
                break;
            }
            if let Some(prev_slot) = in_flight.replace(slot) {
                if let Err(err) = events[prev_slot.id].synchronize() {
                    gpu_res = Err(err.into());
                    in_flight = Some(prev_slot);
                    break;
                }
                if free_tx.send(prev_slot).is_err() {
                    break;
                }
            }
        }
        drop(free_tx);
        drop(filled_rx);
        let sync_res = upload_stream.synchronize();
        drop(in_flight);

        let reader_res = reader_handle
            .join()
            .expect("artifact weight reader thread panicked");
        gpu_res?;
        sync_res?;
        reader_res?;
        Ok(())
    })
}

fn upload_small_sync(
    reader: &ArtifactReader,
    jobs: &[GpuUploadJob],
    objects: &mut [LoadedTensorObject],
) -> ModelResult<()> {
    let max_bytes = jobs.iter().map(|j| j.bytes as usize).max().unwrap_or(0);
    let mut scratch = vec![0u8; max_bytes];
    for job in jobs {
        let len = job.bytes as usize;
        reader.read_into(job.logical_offset, &mut scratch[..len])?;
        if let Some(dbuf) = objects[job.obj_idx].device_buf.as_mut() {
            dbuf.copy_from_host(&scratch[..len])?;
        }
    }
    Ok(())
}

pub(crate) fn dtype_size_for_qtype(q: QType, name: &str) -> ModelResult<u64> {
    let dt = match q {
        QType::Bf16 => DType::BF16,
        QType::Fp32 => DType::FP32,
        QType::Int32 => DType::I32,
        _ => {
            return Err(ModelError::ShapeMismatch {
                name: name.to_owned(),
                detail: format!("non-element-addressable qtype {q:?}"),
            });
        }
    };
    Ok(dtype_size(dt) as u64)
}
