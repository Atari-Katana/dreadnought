//! Live network probes for GitHub Releases, Hugging Face Hub inspection, and
//! local Axum HTTP Range/pause/resume + streaming SHA-256 download verification.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use axum::routing::get;
use infernix_launcher_core::ablation_updates::check_latest_release;
use infernix_launcher_core::downloads::DownloadManager;
use infernix_launcher_core::error::LauncherError;
use infernix_launcher_core::hf_hub::{builtin_catalog, hf_list_files};
use infernix_launcher_core::types::{DownloadJob, DownloadRequest, DownloadStatus};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tokio::time::sleep;

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type RangeLog = Arc<Mutex<Vec<(String, Option<String>)>>>;

#[derive(Clone)]
struct MockRangeState {
    payload: Arc<Vec<u8>>,
    ranges: RangeLog,
}

async fn serve_file(
    State(state): State<MockRangeState>,
    AxumPath((_owner, _repo, _rev, file)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
) -> Response {
    let range_hdr = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    state
        .ranges
        .lock()
        .unwrap()
        .push((file.clone(), range_hdr.clone()));

    let total = state.payload.len();
    let offset = range_hdr
        .as_deref()
        .and_then(|h| h.strip_prefix("bytes="))
        .and_then(|rest| rest.strip_suffix('-'))
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(0);

    if offset >= total {
        return Response::builder()
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .body(Body::empty())
            .unwrap();
    }

    let slice = &state.payload[offset..];
    let status = if offset > 0 {
        StatusCode::PARTIAL_CONTENT
    } else {
        StatusCode::OK
    };
    let len = slice.len();

    let mut builder = Response::builder()
        .status(status)
        .header(header::CONTENT_LENGTH, len.to_string())
        .header(header::ACCEPT_RANGES, "bytes");
    if offset > 0 {
        builder = builder.header(
            header::CONTENT_RANGE,
            format!("bytes {offset}-{}/{total}", total - 1),
        );
    }

    if file == "slow.bin" {
        let owned = slice.to_vec();
        let stream = async_stream_chunks(owned, 16 * 1024, Duration::from_millis(20));
        builder.body(Body::from_stream(stream)).unwrap()
    } else {
        builder.body(Body::from(slice.to_vec())).unwrap()
    }
}

fn async_stream_chunks(
    data: Vec<u8>,
    chunk_size: usize,
    delay: Duration,
) -> impl futures_core::Stream<Item = Result<Vec<u8>, std::io::Error>> + Send + 'static {
    tokio_stream::wrappers::UnboundedReceiverStream::new({
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            for (idx, chunk) in data.chunks(chunk_size).enumerate() {
                if idx > 0 {
                    sleep(delay).await;
                }
                if tx.send(Ok(chunk.to_vec())).is_err() {
                    break;
                }
            }
        });
        rx
    })
}

async fn wait_for_job(mgr: &DownloadManager, id: &str, timeout: Duration) -> DownloadJob {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(j) = mgr.list().into_iter().find(|j| j.id == id)
            && matches!(
                j.status,
                DownloadStatus::Completed | DownloadStatus::Failed | DownloadStatus::Cancelled
            )
        {
            return j;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for download job {id}"
        );
        sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn live_github_release_and_hf_hub_probe() {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(20))
        .build()
        .expect("reqwest client builds");

    let rel = check_latest_release(&client, "0.1.0").await;
    assert!(
        rel.checked_at.is_some(),
        "check_latest_release must always record checked_at"
    );
    match (&rel.latest_version, &rel.error) {
        (Some(tag), None) => println!(
            "[probe:github] status=ok current={} latest={} update_available={} url={:?}",
            rel.current_version, tag, rel.update_available, rel.release_url
        ),
        (None, None) => println!(
            "[probe:github] status=ok_no_tag current={} release={:?}",
            rel.current_version, rel
        ),
        (_, Some(err)) => {
            assert!(
                !err.trim().is_empty(),
                "error string from check_latest_release must not be blank"
            );
            println!(
                "[probe:github] status=clean_error current={} error={}",
                rel.current_version, err
            );
        }
    }

    let catalog = builtin_catalog();
    assert!(!catalog.is_empty(), "builtin catalog must be non-empty");
    let hf_token = std::env::var("HF_TOKEN").unwrap_or_default();
    for repo in [catalog[0].repo, "hf-internal-testing/tiny-random-gpt2"] {
        match hf_list_files(&client, repo, &hf_token).await {
            Ok(listing) => {
                assert_eq!(listing.repo, repo);
                assert_eq!(listing.revision, "main");
                println!(
                    "[probe:hf_hub] repo={} status=ok files={} first={:?}",
                    repo,
                    listing.files.len(),
                    listing.files.first().map(|f| (&f.path, f.size, &f.sha256))
                );
            }
            Err(LauncherError::BadGateway(msg)) => {
                assert!(!msg.trim().is_empty());
                println!("[probe:hf_hub] repo={repo} status=http_response detail={msg}");
            }
            Err(LauncherError::Http(err)) => {
                let msg = err.to_string();
                assert!(!msg.trim().is_empty());
                println!("[probe:hf_hub] repo={repo} status=reqwest_error detail={msg}");
            }
            Err(other) => {
                panic!("unexpected error variant from hf_list_files({repo}): {other}");
            }
        }
    }
}

#[tokio::test]
async fn download_range_resume_pause_and_sha256_verify_mismatch() {
    let payload: Vec<u8> = (0..(256 * 1024))
        .map(|i| ((i * 131 + (i >> 8)) & 0xff) as u8)
        .collect();
    let expected_sha = hex::encode(Sha256::digest(&payload));
    let wrong_sha = "0".repeat(64);
    assert_ne!(expected_sha, wrong_sha);

    let state = MockRangeState {
        payload: Arc::new(payload.clone()),
        ranges: Arc::new(Mutex::new(Vec::new())),
    };
    let app = Router::new()
        .route("/{owner}/{repo}/resolve/{rev}/{file}", get(serve_file))
        .with_state(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base_url = format!("http://{addr}");

    let tmp = TempTestDir::new("infernix_dl_test");
    let mgr = DownloadManager::new(reqwest::Client::new());
    let dest_dir = tmp.path().to_string_lossy().into_owned();

    // (a) Clean full download >64 KiB + streaming SHA-256 verification.
    let jobs = mgr
        .enqueue(
            DownloadRequest {
                repo: "acme/demo".into(),
                revision: "main".into(),
                files: vec!["full.bin".into()],
                dest_dir: Some(dest_dir.clone()),
                base_url: Some(base_url.clone()),
                sha256: BTreeMap::from([("full.bin".into(), expected_sha.clone())]),
            },
            &dest_dir,
            String::new(),
            true,
        )
        .expect("enqueue full.bin");
    let full_job = wait_for_job(&mgr, &jobs[0].id, Duration::from_secs(5)).await;
    assert_eq!(full_job.status, DownloadStatus::Completed, "{full_job:?}");
    assert_eq!(fs::read(&full_job.dest_path).unwrap(), payload);

    // (b) Pre-seeded `.part` resume via HTTP Range + SHA-256 verification.
    let part_prefix = 70_000usize;
    let resume_part = tmp.path().join("acme--demo/resume.bin.part");
    fs::write(&resume_part, &payload[..part_prefix]).unwrap();
    let jobs = mgr
        .enqueue(
            DownloadRequest {
                repo: "acme/demo".into(),
                revision: "main".into(),
                files: vec!["resume.bin".into()],
                dest_dir: Some(dest_dir.clone()),
                base_url: Some(base_url.clone()),
                sha256: BTreeMap::from([("resume.bin".into(), expected_sha.clone())]),
            },
            &dest_dir,
            String::new(),
            true,
        )
        .expect("enqueue resume.bin");
    let resume_job = wait_for_job(&mgr, &jobs[0].id, Duration::from_secs(5)).await;
    assert_eq!(
        resume_job.status,
        DownloadStatus::Completed,
        "{resume_job:?}"
    );
    assert_eq!(fs::read(&resume_job.dest_path).unwrap(), payload);
    assert!(!resume_part.exists());
    assert!(
        state
            .ranges
            .lock()
            .unwrap()
            .iter()
            .any(|(f, r)| f == "resume.bin" && r.as_deref() == Some("bytes=70000-"))
    );

    // (c) Live pause mid-transfer, then resume with HTTP Range + SHA-256 pass.
    let jobs = mgr
        .enqueue(
            DownloadRequest {
                repo: "acme/demo".into(),
                revision: "main".into(),
                files: vec!["slow.bin".into()],
                dest_dir: Some(dest_dir.clone()),
                base_url: Some(base_url.clone()),
                sha256: BTreeMap::from([("slow.bin".into(), expected_sha.clone())]),
            },
            &dest_dir,
            String::new(),
            true,
        )
        .expect("enqueue slow.bin");
    let slow_id = jobs[0].id.clone();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    loop {
        let j = mgr
            .list()
            .into_iter()
            .find(|j| j.id == slow_id)
            .expect("slow job");
        if j.downloaded_bytes >= 16 * 1024 {
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "never started");
        sleep(Duration::from_millis(5)).await;
    }
    mgr.pause(&slow_id).expect("pause slow.bin");
    sleep(Duration::from_millis(30)).await;
    let paused_job = mgr.list().into_iter().find(|j| j.id == slow_id).unwrap();
    assert_eq!(paused_job.status, DownloadStatus::Paused);
    assert!(paused_job.downloaded_bytes < payload.len() as u64);

    mgr.resume(&slow_id, String::new(), true)
        .expect("resume slow.bin");
    let slow_done = wait_for_job(&mgr, &slow_id, Duration::from_secs(5)).await;
    assert_eq!(slow_done.status, DownloadStatus::Completed, "{slow_done:?}");
    assert_eq!(fs::read(&slow_done.dest_path).unwrap(), payload);
    assert!(
        state
            .ranges
            .lock()
            .unwrap()
            .iter()
            .any(|(f, r)| f == "slow.bin" && r.as_ref().is_some_and(|s| s.starts_with("bytes=")))
    );

    // (d) Corrupted SHA-256 rejection keeps `.part` and never promotes final file.
    let jobs = mgr
        .enqueue(
            DownloadRequest {
                repo: "acme/demo".into(),
                revision: "main".into(),
                files: vec!["bad.bin".into()],
                dest_dir: Some(dest_dir.clone()),
                base_url: Some(base_url),
                sha256: BTreeMap::from([("bad.bin".into(), wrong_sha)]),
            },
            &dest_dir,
            String::new(),
            true,
        )
        .expect("enqueue bad.bin");
    let bad_job = wait_for_job(&mgr, &jobs[0].id, Duration::from_secs(5)).await;
    assert_eq!(bad_job.status, DownloadStatus::Failed, "{bad_job:?}");
    assert!(
        bad_job
            .error
            .as_deref()
            .is_some_and(|e| e.contains("SHA-256")),
        "expected SHA-256 mismatch error, got {:?}",
        bad_job.error
    );
    assert!(!Path::new(&bad_job.dest_path).exists());
    assert!(Path::new(&format!("{}.part", bad_job.dest_path)).exists());

    // (e) Terminal job guards + path / base_url input validation.
    mgr.cancel(&full_job.id)
        .expect("cancel on completed is no-op");
    let full_after = mgr
        .list()
        .into_iter()
        .find(|j| j.id == full_job.id)
        .expect("full job present");
    assert_eq!(full_after.status, DownloadStatus::Completed);
    assert!(
        mgr.enqueue(
            DownloadRequest {
                repo: "acme/demo".into(),
                revision: "main".into(),
                files: vec!["bad\\win.bin".into()],
                dest_dir: Some(dest_dir.clone()),
                base_url: None,
                sha256: BTreeMap::new(),
            },
            &dest_dir,
            String::new(),
            true,
        )
        .is_err()
    );
    assert!(
        mgr.enqueue(
            DownloadRequest {
                repo: "acme/demo".into(),
                revision: "main".into(),
                files: vec!["ok.bin".into()],
                dest_dir: Some(dest_dir.clone()),
                base_url: Some("ftp://invalid".into()),
                sha256: BTreeMap::new(),
            },
            &dest_dir,
            String::new(),
            true,
        )
        .is_err()
    );
}
