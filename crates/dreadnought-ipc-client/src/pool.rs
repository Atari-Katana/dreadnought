#[cfg(unix)]
use crate::protocol::{
    BureauIpcError, CompletedTurn, IpcGenerateRequest, IpcTokenChunk, Result, MAX_IPC_FRAME_BYTES,
};
#[cfg(unix)]
use parking_lot::Mutex;
#[cfg(unix)]
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::Arc;
#[cfg(unix)]
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader};
#[cfg(unix)]
use tokio::net::UnixStream;
#[cfg(unix)]
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[cfg(unix)]
#[derive(Clone, Debug)]
pub struct BureauClientConfig {
    pub socket_path: PathBuf,
    pub max_concurrent_streams: usize,
    pub max_idle_sockets: usize,
}

#[cfg(unix)]
impl Default for BureauClientConfig {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::from("/tmp/dreadnought.sock"),
            max_concurrent_streams: 64,
            max_idle_sockets: 32,
        }
    }
}

#[cfg(unix)]
struct IdlePool {
    conns: Mutex<Vec<BufReader<UnixStream>>>,
    max_idle: usize,
}

#[cfg(unix)]
impl IdlePool {
    fn new(max_idle: usize) -> Self {
        Self {
            conns: Mutex::new(Vec::with_capacity(max_idle)),
            max_idle,
        }
    }

    fn pop(&self) -> Option<BufReader<UnixStream>> {
        self.conns.lock().pop()
    }

    fn recycle(&self, stream: BufReader<UnixStream>) {
        let mut guard = self.conns.lock();
        if guard.len() < self.max_idle {
            guard.push(stream);
        }
    }

    fn idle_count(&self) -> usize {
        self.conns.lock().len()
    }
}

/// Cloneable async IPC client shared across all agents in The Bureau.
#[cfg(unix)]
#[derive(Clone)]
pub struct BureauIpcClient {
    cfg: Arc<BureauClientConfig>,
    pool: Arc<IdlePool>,
    concurrency_gate: Arc<Semaphore>,
}

#[cfg(unix)]
impl BureauIpcClient {
    pub fn new(cfg: BureauClientConfig) -> Self {
        let gate = Arc::new(Semaphore::new(cfg.max_concurrent_streams.max(1)));
        let pool = Arc::new(IdlePool::new(cfg.max_idle_sockets));
        Self {
            cfg: Arc::new(cfg),
            pool,
            concurrency_gate: gate,
        }
    }

    pub fn with_socket_path(path: impl AsRef<Path>) -> Self {
        Self::new(BureauClientConfig {
            socket_path: path.as_ref().to_path_buf(),
            ..Default::default()
        })
    }

    #[inline]
    pub fn idle_socket_count(&self) -> usize {
        self.pool.idle_count()
    }

    pub async fn stream_generate(&self, req: &IpcGenerateRequest) -> Result<BureauTokenStream> {
        req.validate()?;
        let permit = self
            .concurrency_gate
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| BureauIpcError::ClientClosed)?;
        let mut payload = Vec::with_capacity(256);
        payload.extend_from_slice(&[0u8; 4]);
        serde_json::to_writer(&mut payload, req)?;
        let body_len = payload.len() - 4;
        if body_len > MAX_IPC_FRAME_BYTES {
            return Err(BureauIpcError::FrameTooLarge(body_len));
        }
        payload[0..4].copy_from_slice(&(body_len as u32).to_le_bytes());

        let reader = match self.pool.pop() {
            Some(mut cached) => match write_request_frame(cached.get_mut(), &payload).await {
                Ok(()) => cached,
                Err(_) => {
                    let mut fresh = UnixStream::connect(&self.cfg.socket_path).await?;
                    write_request_frame(&mut fresh, &payload).await?;
                    BufReader::with_capacity(16 * 1024, fresh)
                }
            },
            None => {
                let mut fresh = UnixStream::connect(&self.cfg.socket_path).await?;
                write_request_frame(&mut fresh, &payload).await?;
                BufReader::with_capacity(16 * 1024, fresh)
            }
        };

        Ok(BureauTokenStream {
            reader: Some(reader),
            pool: self.pool.clone(),
            _permit: permit,
            reached_eof_sentinel: false,
            scratch_buf: Vec::with_capacity(512),
        })
    }

    pub async fn complete(&self, req: &IpcGenerateRequest) -> Result<CompletedTurn> {
        let mut stream = self.stream_generate(req).await?;
        let mut seq_id = 0u64;
        let mut emitted_token_ids = Vec::with_capacity(req.max_new_tokens);
        let mut emitted_text = String::new();
        let mut finish_reason = None;
        let mut ipc_frames_received = 0usize;
        while let Some(chunk) = stream.next_chunk().await? {
            seq_id = chunk.seq_id;
            ipc_frames_received += 1;
            emitted_token_ids.extend_from_slice(&chunk.token_ids);
            emitted_text.push_str(&chunk.text);
            if chunk.finish_reason.is_some() {
                finish_reason = chunk.finish_reason;
            }
        }
        Ok(CompletedTurn {
            seq_id,
            emitted_token_ids,
            emitted_text,
            finish_reason,
            ipc_frames_received,
        })
    }

    /// Executes a schema-constrained generation over Unix IPC and deserializes the guaranteed-valid
    /// JSON output directly into `T`, returning both `(T, CompletedTurn)`.
    pub async fn complete_structured<T: serde::de::DeserializeOwned>(
        &self,
        mut req: IpcGenerateRequest,
        schema: serde_json::Value,
    ) -> Result<(T, CompletedTurn)> {
        req.json_schema = Some(schema);
        let turn = self.complete(&req).await?;
        let parsed: T = serde_json::from_str(&turn.emitted_text)?;
        Ok((parsed, turn))
    }
}

#[cfg(unix)]
async fn write_request_frame(
    stream: &mut UnixStream,
    framed_payload: &[u8],
) -> std::io::Result<()> {
    stream.write_all(framed_payload).await?;
    stream.flush().await
}

/// Streaming token cursor with automatic RAII socket recycling and poison protection.
#[cfg(unix)]
pub struct BureauTokenStream {
    reader: Option<BufReader<UnixStream>>,
    pool: Arc<IdlePool>,
    _permit: OwnedSemaphorePermit,
    reached_eof_sentinel: bool,
    scratch_buf: Vec<u8>,
}

#[cfg(unix)]
impl BureauTokenStream {
    pub async fn next_chunk(&mut self) -> Result<Option<IpcTokenChunk>> {
        if self.reached_eof_sentinel {
            return Ok(None);
        }
        let reader = self
            .reader
            .as_mut()
            .expect("reader present while stream active");
        let mut len_bytes = [0u8; 4];
        reader.read_exact(&mut len_bytes).await?;
        let frame_len = u32::from_le_bytes(len_bytes) as usize;
        if frame_len == 0 {
            self.reached_eof_sentinel = true;
            if let Some(clean_conn) = self.reader.take() {
                self.pool.recycle(clean_conn);
            }
            return Ok(None);
        }
        if frame_len > MAX_IPC_FRAME_BYTES {
            self.reader.take();
            return Err(BureauIpcError::FrameTooLarge(frame_len));
        }
        self.scratch_buf.resize(frame_len, 0);
        reader.read_exact(&mut self.scratch_buf).await?;
        let chunk: IpcTokenChunk = serde_json::from_slice(&self.scratch_buf)?;
        Ok(Some(chunk))
    }
}

#[cfg(unix)]
impl Drop for BureauTokenStream {
    fn drop(&mut self) {
        if self.reached_eof_sentinel {
            if let Some(clean_conn) = self.reader.take() {
                self.pool.recycle(clean_conn);
            }
        }
    }
}
