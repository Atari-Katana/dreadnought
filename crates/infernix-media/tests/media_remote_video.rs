//! Integration tests for remote HTTP(S) media fetching (SSRF, byte-caps, single-flight cache)
//! and real FFmpeg/FFprobe video probing, frame decoding, and spatial patchification.

use std::io::Cursor;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use image::{ImageBuffer, ImageFormat, Rgb};
use infernix_media::MediaError;
use infernix_media::acquire::{
    MediaSource, acquire_video_frames, load_media_bytes, load_media_bytes_async,
};
use infernix_media::decode::{MediaPolicy, decode_image};
use infernix_media::remote_fetch::{RemoteFetchConfig, RemoteMediaCache, fetch_remote_bytes};
use infernix_media::video::{
    VideoDecodeOptions, decode_video_frames, decode_video_frames_with_bin, probe_video_metadata,
    probe_video_metadata_with_bin,
};
use infernix_media::vision_preprocess::patchify_images_spatial;
use tokio::net::TcpListener;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("infernix_media_{tag}_{ns}"));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_test_png(w: u32, h: u32) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(w, h, |x, y| {
        Rgb([
            ((x * 19) % 256) as u8,
            ((y * 37) % 256) as u8,
            ((x + y * 3) % 256) as u8,
        ])
    });
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).unwrap();
    buf.into_inner()
}

#[derive(Clone)]
struct ServerState {
    png: Vec<u8>,
    hits: Arc<AtomicUsize>,
    base_url: String,
}

async fn handle_png(State(st): State<ServerState>) -> impl IntoResponse {
    st.hits.fetch_add(1, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(40)).await;
    let mut resp = (StatusCode::OK, st.png).into_response();
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    resp
}

async fn handle_stream_big() -> Response {
    let chunk = vec![0xABu8; 4096];
    let body = Body::from_stream(tokio_stream::iter(vec![
        Ok::<_, std::io::Error>(axum::body::Bytes::from(chunk.clone())),
        Ok::<_, std::io::Error>(axum::body::Bytes::from(chunk)),
    ]));
    Response::builder()
        .status(StatusCode::OK)
        .body(body)
        .unwrap()
}

async fn handle_redirect(State(st): State<ServerState>) -> Response {
    Response::builder()
        .status(StatusCode::FOUND)
        .header(header::LOCATION, format!("{}/img.png", st.base_url))
        .body(Body::empty())
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remote_fetch_ssrf_budget_and_single_flight_cache() {
    let png = make_test_png(32, 32);
    let hits = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let state = ServerState {
        png: png.clone(),
        hits: Arc::clone(&hits),
        base_url: base_url.clone(),
    };
    let app = Router::new()
        .route("/img.png", get(handle_png))
        .route("/big", get(handle_stream_big))
        .route("/redir", get(handle_redirect))
        .with_state(state);
    let srv_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let img_url = format!("{base_url}/img.png");

    // 1. Default config (allow_private_ips = false) MUST block 127.0.0.1 SSRF.
    let err = fetch_remote_bytes(&img_url, &RemoteFetchConfig::default())
        .await
        .expect_err("default config must block loopback IP");
    assert!(
        matches!(err, MediaError::InvalidInput(ref m) if m.contains("SSRF")),
        "unexpected error: {err:?}"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 0);

    // Sync load_media_bytes with RemoteUrl also enforces SSRF default inside Tokio.
    let sync_ssrf_err = load_media_bytes(&MediaSource::RemoteUrl(img_url.clone()), 1024 * 1024)
        .expect_err("sync load_media_bytes must also block loopback SSRF");
    assert!(matches!(sync_ssrf_err, MediaError::InvalidInput(_)));

    // Non-HTTP(S) scheme rejected cleanly.
    let scheme_err = fetch_remote_bytes("file:///etc/passwd", &RemoteFetchConfig::default())
        .await
        .expect_err("file:// scheme must be rejected");
    assert!(matches!(scheme_err, MediaError::InvalidInput(_)));

    // 2. With allow_private_ips = true, 8 concurrent tasks hit the HTTP endpoint only ONCE.
    let allow_cfg = RemoteFetchConfig {
        allow_private_ips: true,
        max_bytes: 1024 * 1024,
        ..RemoteFetchConfig::default()
    };
    let cache = RemoteMediaCache::new(allow_cfg.clone());
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let c = cache.clone();
        let u = img_url.clone();
        tasks.push(tokio::spawn(async move {
            load_media_bytes_async(&MediaSource::RemoteUrl(u), &c, 1024 * 1024).await
        }));
    }
    let mut expected_hash = None;
    for t in tasks {
        let (bytes, hash) = t.await.unwrap().unwrap();
        assert_eq!(bytes, png);
        if let Some(h) = expected_hash {
            assert_eq!(hash, h);
        } else {
            expected_hash = Some(hash);
        }
        let decoded = decode_image(&bytes, &MediaPolicy::default()).unwrap();
        assert_eq!((decoded.width, decoded.height), (32, 32));
    }
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "single-flight cache must issue exactly 1 HTTP GET"
    );

    // Redirect follows and re-validates cleanly when allowed.
    let (redir_bytes, _) = fetch_remote_bytes(&format!("{base_url}/redir"), &allow_cfg)
        .await
        .unwrap();
    assert_eq!(redir_bytes, png);

    // 3. Byte-cap rejection on both Content-Length and streaming chunks.
    let tiny_cfg = RemoteFetchConfig {
        allow_private_ips: true,
        max_bytes: 32,
        ..RemoteFetchConfig::default()
    };
    let cl_err = fetch_remote_bytes(&img_url, &tiny_cfg)
        .await
        .expect_err("Content-Length > max_bytes must return BudgetExceeded");
    assert!(
        matches!(cl_err, MediaError::BudgetExceeded(_)),
        "{cl_err:?}"
    );

    let stream_cfg = RemoteFetchConfig {
        allow_private_ips: true,
        max_bytes: 5000,
        ..RemoteFetchConfig::default()
    };
    let stream_err = fetch_remote_bytes(&format!("{base_url}/big"), &stream_cfg)
        .await
        .expect_err("chunked stream > max_bytes must return BudgetExceeded");
    assert!(
        matches!(stream_err, MediaError::BudgetExceeded(_)),
        "{stream_err:?}"
    );

    srv_handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ffmpeg_probe_decode_and_spatial_patchify_e2e() {
    let guard = TempDirGuard::new("video_e2e");
    let mp4_path = guard.0.join("testsrc.mp4");

    // Generate a real 1-second 64x64 @ 4fps MP4 using ffmpeg.
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=64x64:rate=4",
            "-pix_fmt",
            "yuv420p",
            mp4_path.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg must be installed to generate test MP4");
    assert!(
        status.success(),
        "ffmpeg testsrc generation failed: {status}"
    );

    // Probe metadata via ffprobe.
    let meta = probe_video_metadata(&mp4_path).unwrap();
    assert_eq!((meta.width, meta.height), (64, 64));
    assert_eq!(meta.frame_count, Some(4));
    assert!(meta.fps.is_some_and(|f| (f - 4.0).abs() < 0.01));
    assert!(meta.duration_secs.is_some_and(|d| (d - 1.0).abs() < 0.2));

    // Decode frames via ffmpeg.
    let opts = VideoDecodeOptions {
        max_frames: 8,
        fps: 4.0,
        max_width: 128,
        max_height: 128,
        max_frame_bytes: 64 * 64 * 3,
    };
    let frames = decode_video_frames(&mp4_path, &opts).unwrap();
    assert_eq!(frames.len(), 4);
    for frame in &frames {
        assert_eq!((frame.width, frame.height), (64, 64));
        assert_eq!(frame.rgb.len(), 64 * 64 * 3);
    }

    // Also verify MediaSource::VideoPath async acquisition matches.
    let cache = RemoteMediaCache::new(RemoteFetchConfig::default());
    let async_frames = acquire_video_frames(
        &MediaSource::VideoPath(mp4_path.clone()),
        &opts,
        &cache,
        16 << 20,
    )
    .await
    .unwrap();
    assert_eq!(async_frames, frames);

    // Patchify decoded frames with Qwen-style geometry (patch=16, temporal=2, merge=2).
    let batch = patchify_images_spatial(&frames, 16, 2, 2, [0.5; 3], [0.5; 3]).unwrap();
    assert_eq!((batch.grid_t, batch.grid_h, batch.grid_w), (2, 4, 4));
    assert_eq!(batch.num_patches, 32);
    assert_eq!(batch.patch_dim, 3 * 2 * 16 * 16);
    assert_eq!(batch.data.len(), 32 * 1536);
    assert!(
        batch
            .data
            .iter()
            .all(|v| v.is_finite() && (-1.0001..=1.0001).contains(v))
    );

    // Missing ffmpeg/ffprobe binaries must return VideoUnavailable (never fake frames).
    let missing_probe = probe_video_metadata_with_bin(&mp4_path, "/nonexistent/ffprobe", None)
        .expect_err("missing ffprobe must return VideoUnavailable");
    assert!(matches!(missing_probe, MediaError::VideoUnavailable(_)));

    let missing_dec = decode_video_frames_with_bin(
        &mp4_path,
        &opts,
        "ffprobe",
        Some("/usr/bin/ffprobe"),
        "/nonexistent/ffmpeg",
        None,
    )
    .expect_err("missing ffmpeg must return VideoUnavailable");
    assert!(matches!(missing_dec, MediaError::VideoUnavailable(_)));

    // BudgetExceeded check on max_frame_bytes.
    let tight = VideoDecodeOptions {
        max_frame_bytes: 100,
        ..opts
    };
    let tight_err = decode_video_frames(&mp4_path, &tight).unwrap_err();
    assert!(matches!(tight_err, MediaError::BudgetExceeded(_)));
}
