pub mod cadence;
pub mod pool;
pub mod protocol;
pub mod session;

#[cfg(all(unix, feature = "codec"))]
pub use cadence::AcousticCadenceAdapter;
pub use cadence::{AcousticClause, AcousticClauseChunker, BoundaryContour, CadenceConfig};
#[cfg(unix)]
pub use pool::{BureauClientConfig, BureauIpcClient, BureauTokenStream};
pub use protocol::{
    BureauIpcError, CompletedTurn, IpcGenerateRequest, IpcTokenChunk, Result, MAX_IPC_FRAME_BYTES,
};
#[cfg(unix)]
pub use session::AgentTurnSession;

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use smallvec::{smallvec, SmallVec};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixListener;
    use tokio_util::sync::CancellationToken;

    fn spawn_mock_dreadnought_ipc(sock_path: PathBuf, cancel: CancellationToken) {
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let seq_counter = Arc::new(AtomicU64::new(100));
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    Ok((mut stream, _)) = listener.accept() => {
                        let seq_gen = seq_counter.clone();
                        tokio::spawn(async move {
                            loop {
                                let mut len_buf = [0u8; 4];
                                if stream.read_exact(&mut len_buf).await.is_err() {
                                    break;
                                }
                                let n = u32::from_le_bytes(len_buf) as usize;
                                let mut body = vec![0u8; n];
                                if stream.read_exact(&mut body).await.is_err() {
                                    break;
                                }
                                let req: IpcGenerateRequest = serde_json::from_slice(&body).unwrap();
                                let seq_id = seq_gen.fetch_add(1, Ordering::Relaxed);
                                let mut remaining = req.max_new_tokens;
                                while remaining > 0 {
                                    let step = remaining.min(2);
                                    remaining -= step;
                                    let chunk = IpcTokenChunk {
                                        seq_id,
                                        token_ids: if step == 2 { smallvec![65, 66] } else { smallvec![67] },
                                        text: if step == 2 { "AB".into() } else { "C".into() },
                                        finish_reason: if remaining == 0 { Some("length".into()) } else { None },
                                    };
                                    let bytes = serde_json::to_vec(&chunk).unwrap();
                                    if stream.write_all(&(bytes.len() as u32).to_le_bytes()).await.is_err() {
                                        return;
                                    }
                                    if stream.write_all(&bytes).await.is_err() {
                                        return;
                                    }
                                }
                                if stream.write_all(&0u32.to_le_bytes()).await.is_err() {
                                    return;
                                }
                                let _ = stream.flush().await;
                            }
                        });
                    }
                }
            }
            let _ = std::fs::remove_file(&sock_path);
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_bureau_multi_agent_fork_and_keepalive_pooling() {
        let sock = std::env::temp_dir().join(format!(
            "dreadnought_bureau_pool_{}.sock",
            std::process::id()
        ));
        let cancel = CancellationToken::new();
        spawn_mock_dreadnought_ipc(sock.clone(), cancel.clone());
        let client = BureauIpcClient::with_socket_path(&sock);

        let mut planner = AgentTurnSession::new("bureau-planner", (1..=16).collect());
        let turn1 = planner
            .step_streaming(&client, 5, |_ids, _txt| {})
            .await
            .unwrap();
        assert_eq!(turn1.emitted_token_ids, vec![65, 66, 65, 66, 67]);
        assert_eq!(turn1.ipc_frames_received, 3);
        assert_eq!(planner.token_ledger().len(), 16 + 5);
        assert_eq!(client.idle_socket_count(), 1);

        let mut handles = Vec::new();
        for idx in 0..4 {
            let mut sub = planner.fork_subagent(format!("specialist-{idx}"));
            sub.append_context_tokens(&[900 + idx]);
            let c = client.clone();
            handles.push(tokio::spawn(async move {
                let res = sub.step_streaming(&c, 4, |_, _| {}).await.unwrap();
                (res, sub.token_ledger().len())
            }));
        }
        for h in handles {
            let (turn, final_len) = h.await.unwrap();
            assert_eq!(turn.emitted_text, "ABAB");
            assert_eq!(final_len, 21 + 1 + 4);
        }
        assert!(client.idle_socket_count() >= 1);
        cancel.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_mid_stream_drop_discards_poisoned_socket_safely() {
        let sock = std::env::temp_dir().join(format!(
            "dreadnought_bureau_abort_{}.sock",
            std::process::id()
        ));
        let cancel = CancellationToken::new();
        spawn_mock_dreadnought_ipc(sock.clone(), cancel.clone());
        let client = BureauIpcClient::with_socket_path(&sock);

        {
            let req = IpcGenerateRequest::from_tokens(vec![1, 2, 3, 4], 10);
            let mut stream = client.stream_generate(&req).await.unwrap();
            let first = stream.next_chunk().await.unwrap().unwrap();
            assert_eq!(first.token_ids.as_slice(), &[65, 66]);
        }
        assert_eq!(client.idle_socket_count(), 0);

        let follow_up = client
            .complete(&IpcGenerateRequest::from_tokens(vec![1, 2, 3, 4], 3))
            .await
            .unwrap();
        assert_eq!(follow_up.emitted_text, "ABC");
        assert_eq!(client.idle_socket_count(), 1);
        cancel.cancel();
    }

    #[test]
    fn test_two_gear_ttfa_and_abbreviation_decimal_guards() {
        let mut chunker = AcousticClauseChunker::new(CadenceConfig {
            first_clause_min_words: 4,
            steady_clause_min_words: 8,
            soft_max_words: 18,
            hard_max_words: 30,
            sanitize_markdown: true,
        });
        let text = "Well hello old friend, Dr. Jackson tuned v1.0 to 3.14 ms — and did the engine hold?";
        let mut clauses = Vec::new();
        for slice in text.as_bytes().chunks(3) {
            let s = std::str::from_utf8(slice).unwrap();
            clauses.extend(chunker.push_str(1, s));
        }
        if let Some(last) = chunker.finish(1) {
            clauses.push(last);
        }
        assert_eq!(clauses[0].text, "Well hello old friend,");
        assert_eq!(clauses[0].contour, BoundaryContour::ContinuationPause);
        assert_eq!(clauses[0].silence_pad_ms, 130);
        assert_eq!(clauses[1].text, "Dr. Jackson tuned v1.0 to 3.14 ms —");
        assert_eq!(clauses[1].contour, BoundaryContour::ContinuationPause);
        assert_eq!(clauses[2].text, "and did the engine hold?");
        assert_eq!(clauses[2].contour, BoundaryContour::QuestionRising);
    }

    #[test]
    fn test_markdown_and_fenced_code_sanitization_for_speech() {
        let mut chunker = AcousticClauseChunker::new(CadenceConfig::default());
        let md = "Here is **Bellwether** running:\n```rust\nlet x: u32 = *ptr;\n```\nClean and ready!";
        let mut spoken = Vec::new();
        for ch in md.chars() {
            let mut b = [0u8; 4];
            spoken.extend(chunker.push_str(7, ch.encode_utf8(&mut b)));
        }
        if let Some(tail) = chunker.finish(7) {
            spoken.push(tail);
        }
        let joined: String = spoken
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(!joined.contains("u32"));
        assert!(!joined.contains('*'));
        assert!(joined.contains("Here is Bellwether running:"));
        assert!(joined.contains("Clean and ready!"));
    }

    #[cfg(feature = "codec")]
    struct BytePassthroughCodec;
    #[cfg(feature = "codec")]
    impl dreadnought_core::TokenizerCodec for BytePassthroughCodec {
        fn encode(&self, text: &str) -> Vec<u32> {
            text.as_bytes().iter().map(|&b| b as u32).collect()
        }
        fn decode(&self, tokens: &[u32]) -> String {
            let b: Vec<u8> = tokens.iter().map(|&t| t as u8).collect();
            String::from_utf8_lossy(&b).into_owned()
        }
        fn decode_to_bytes(&self, tokens: &[u32], _skip_special: bool, out: &mut Vec<u8>) {
            out.extend(tokens.iter().map(|&t| t as u8));
        }
        fn vocab_size(&self) -> usize {
            256
        }
    }

    #[cfg(feature = "codec")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_end_to_end_ipc_split_utf8_streaming_into_acoustic_clauses() {
        let sock = std::env::temp_dir().join(format!(
            "dreadnought_tts_cadence_{}.sock",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let utterance = "Signal locked in tight — all systems nominal now!";
        let raw_bytes = utterance.as_bytes().to_vec();

        let sock_bg = sock.clone();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut len_buf = [0u8; 4];
            stream.read_exact(&mut len_buf).await.unwrap();
            let mut req_body = vec![0u8; u32::from_le_bytes(len_buf) as usize];
            stream.read_exact(&mut req_body).await.unwrap();

            let total_chunks = raw_bytes.chunks(2).len();
            for (idx, two_bytes) in raw_bytes.chunks(2).enumerate() {
                let token_ids: SmallVec<[u32; 8]> = two_bytes.iter().map(|&b| b as u32).collect();
                let chunk = IpcTokenChunk {
                    seq_id: 55,
                    token_ids,
                    text: String::new(),
                    finish_reason: if idx + 1 == total_chunks {
                        Some("stop".into())
                    } else {
                        None
                    },
                };
                let payload = serde_json::to_vec(&chunk).unwrap();
                stream
                    .write_all(&(payload.len() as u32).to_le_bytes())
                    .await
                    .unwrap();
                stream.write_all(&payload).await.unwrap();
            }
            stream.write_all(&0u32.to_le_bytes()).await.unwrap();
            let _ = stream.flush().await;
            let _ = std::fs::remove_file(&sock_bg);
        });

        let client = BureauIpcClient::with_socket_path(&sock);
        let adapter = AcousticCadenceAdapter::new(
            client,
            Arc::new(BytePassthroughCodec),
            CadenceConfig::default(),
        );
        let (mut clause_rx, turn_handle) = adapter
            .stream_clauses(IpcGenerateRequest::from_tokens(vec![1, 2, 3], 64))
            .await
            .unwrap();

        let mut received = Vec::new();
        while let Some(clause) = clause_rx.recv().await {
            assert!(!clause.text.contains(char::REPLACEMENT_CHARACTER));
            received.push(clause);
        }
        let completed = turn_handle.await.unwrap().unwrap();
        assert_eq!(completed.emitted_text, utterance);
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].text, "Signal locked in tight —");
        assert_eq!(received[0].contour, BoundaryContour::ContinuationPause);
        assert_eq!(received[1].text, "all systems nominal now!");
        assert_eq!(received[1].contour, BoundaryContour::Exclamatory);
    }
}
