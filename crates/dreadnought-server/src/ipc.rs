#[cfg(unix)]
use crate::engine_bridge::{format_finish_reason, ServerHandle};
#[cfg(unix)]
use crate::protocol::SglangGenerateRequest;
#[cfg(unix)]
use dreadnought_core::IncrementalUtf8Decoder;
#[cfg(unix)]
use dreadnought_sched::SamplingParams;
#[cfg(unix)]
use smallvec::SmallVec;
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use tokio::io::{AsyncReadExt, AsyncWriteExt};
#[cfg(unix)]
use tokio::net::{UnixListener, UnixStream};
#[cfg(unix)]
use tokio_util::sync::CancellationToken;

/// Spawns a high-speed framed Unix Domain Socket IPC server at `socket_path`.
///
/// Wire Framing Protocol:
/// - Client -> Server: `[u32 little-endian len][JSON SglangGenerateRequest]`
/// - Server -> Client: One or more `[u32 little-endian len][JSON SglangGenerateChunk]` frames,
///   terminated by a `0u32` (4 zero bytes) end-of-stream sentinel.
#[cfg(unix)]
pub async fn serve_unix_ipc(
    socket_path: impl AsRef<Path>,
    handle: ServerHandle,
    shutdown: CancellationToken,
) -> std::io::Result<()> {
    let path = socket_path.as_ref().to_path_buf();
    if path.exists() {
        let _ = std::fs::remove_file(&path);
    }
    let listener = UnixListener::bind(&path)?;
    tracing::info!(?path, "Dreadnought Unix Domain Socket IPC listening");

    loop {
        tokio::select! {
            _ = shutdown.cancelled() => break,
            accept_res = listener.accept() => {
                let (stream, _) = accept_res?;
                let conn_handle = handle.clone();
                tokio::spawn(async move {
                    if let Err(err) = handle_ipc_connection(stream, conn_handle).await {
                        tracing::debug!(?err, "Unix IPC client closed");
                    }
                });
            }
        }
    }

    let _ = std::fs::remove_file(&path);
    Ok(())
}

#[cfg(unix)]
#[derive(serde::Serialize)]
struct SglangGenerateChunkRef<'a> {
    seq_id: u64,
    text: &'a str,
    token_ids: &'a [u32],
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'static str>,
}

#[cfg(unix)]
async fn handle_ipc_connection(
    mut stream: UnixStream,
    handle: ServerHandle,
) -> std::io::Result<()> {
    let mut read_buf = Vec::with_capacity(512);
    let mut write_buf = Vec::with_capacity(512);
    let mut text_buf = String::with_capacity(64);
    loop {
        let mut len_buf = [0u8; 4];
        match stream.read_exact(&mut len_buf).await {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e),
        }
        let req_len = u32::from_le_bytes(len_buf) as usize;
        if req_len == 0 || req_len > (16 * 1024 * 1024) {
            return Ok(());
        }
        read_buf.resize(req_len, 0);
        stream.read_exact(&mut read_buf).await?;

        let req: SglangGenerateRequest = serde_json::from_slice(&read_buf)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        let prompt_tokens = match (req.input_ids, req.text) {
            (Some(ids), _) if !ids.is_empty() => ids,
            (_, Some(ref txt)) => handle.tokenizer.encode(txt),
            _ => vec![32],
        };
        let sampling = SamplingParams {
            max_new_tokens: req.max_new_tokens.max(1),
            temperature: req.temperature.max(0.0),
            stop_token_ids: SmallVec::from_slice(&req.stop_token_ids),
        };

        let Ok((seq_id, mut delta_rx)) =
            handle.submit_streaming(prompt_tokens, sampling, req.json_schema.as_ref())
        else {
            // Write 0u32 sentinel cleanly if schema rejected or engine shutting down
            stream.write_all(&0u32.to_le_bytes()).await?;
            stream.flush().await?;
            continue;
        };

        let mut utf8_stream = IncrementalUtf8Decoder::new(handle.tokenizer.clone());
        let mut sent_sentinel = false;
        while let Some(delta) = delta_rx.recv().await {
            let finish_reason = delta.finish_reason.map(format_finish_reason);
            let is_done = finish_reason.is_some();
            text_buf.clear();
            utf8_stream.push_tokens_into(&delta.new_tokens, &mut text_buf);
            if is_done {
                utf8_stream.finish_into(&mut text_buf);
            }
            let chunk = SglangGenerateChunkRef {
                seq_id,
                text: &text_buf,
                token_ids: &delta.new_tokens,
                finish_reason,
            };
            write_buf.clear();
            write_buf.extend_from_slice(&[0u8; 4]);
            serde_json::to_writer(&mut write_buf, &chunk)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            let frame_len = (write_buf.len() - 4) as u32;
            write_buf[0..4].copy_from_slice(&frame_len.to_le_bytes());
            if is_done {
                write_buf.extend_from_slice(&0u32.to_le_bytes());
                sent_sentinel = true;
            }
            stream.write_all(&write_buf).await?;
            if is_done {
                break;
            }
        }

        // Write 0-length frame sentinel if channel closed before a finish_reason delta
        if !sent_sentinel {
            stream.write_all(&0u32.to_le_bytes()).await?;
        }
        stream.flush().await?;
    }
}
