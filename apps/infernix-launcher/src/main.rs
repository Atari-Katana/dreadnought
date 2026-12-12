//! `infernix-launcher` supervisor, model-switching router, and embedded WebUI binary (`apps/launcher/main.cpp`).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::Ordering;

use infernix_launcher_core::default_seed::seed_default_model_if_unconfigured;
use infernix_launcher_core::server::BoundLauncherServer;
use infernix_launcher_core::state::{LauncherApp, LauncherOptions};

const EMBEDDED_INDEX_HTML: &str = include_str!("../assets/index.html");

fn default_data_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".infernix-launcher");
    }
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.trim().is_empty()
    {
        return PathBuf::from(profile).join(".infernix-launcher");
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
        && !local_app_data.trim().is_empty()
    {
        return PathBuf::from(local_app_data).join("infernix-launcher");
    }
    PathBuf::from(".infernix-launcher")
}

fn usage(argv0: &str) -> String {
    format!(
        "usage: {argv0} [options]\n\n\
         Starts the Infernix Launcher web UI and model-switching OpenAI/Anthropic proxy in front of infernix-serve.\n\n\
         options:\n  \
           --host ADDR        listen address (default: settings, 127.0.0.1)\n  \
           --port N           listen port (default: settings, 1234)\n  \
           --data-dir DIR     folder for infernix-launcher.json, chats, usage, events\n  \
           --serve FILE       infernix-serve binary path (default: sibling of launcher)\n  \
           --ui-dir DIR       serve WebUI from DIR instead of built-in bundle\n  \
           --ablate-tool DIR  folder holding ablate.py\n  \
           --no-autoload      do not auto-load the default model on startup\n  \
           --no-browser       do not attempt to open a browser\n  \
           --version          print version and exit\n  \
           --help, -h         print help and exit"
    )
}

fn parse_launcher_args(args: &[String]) -> Result<(LauncherOptions, bool, bool, bool), String> {
    let mut opts = LauncherOptions {
        data_dir: default_data_dir(),
        host: None,
        port: None,
        serve_executable: None,
        ui_dir: None,
        ablate_tool: None,
        open_browser: true,
        version: env!("CARGO_PKG_VERSION").to_owned(),
    };
    let mut show_help = false;
    let mut show_version = false;
    let mut no_autoload = false;

    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match a.as_str() {
            "--help" | "-h" => show_help = true,
            "--version" => show_version = true,
            "--no-autoload" => no_autoload = true,
            "--no-browser" => opts.open_browser = false,
            "--host" => opts.host = Some(next(&mut i, a)?),
            "--port" => {
                let v = next(&mut i, a)?;
                opts.port = Some(v.parse().map_err(|_| format!("invalid --port '{v}'"))?);
            }
            "--data-dir" => opts.data_dir = PathBuf::from(next(&mut i, a)?),
            "--serve" => opts.serve_executable = Some(PathBuf::from(next(&mut i, a)?)),
            "--ui-dir" => opts.ui_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--ablate-tool" => opts.ablate_tool = Some(PathBuf::from(next(&mut i, a)?)),
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    Ok((opts, show_help, show_version, no_autoload))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

fn browser_url_for_addr(addr: SocketAddr) -> String {
    match addr.ip() {
        std::net::IpAddr::V4(ip) if ip.is_unspecified() => {
            format!("http://127.0.0.1:{}", addr.port())
        }
        std::net::IpAddr::V6(ip) if ip.is_unspecified() => format!("http://[::1]:{}", addr.port()),
        std::net::IpAddr::V6(ip) => format!("http://[{ip}]:{}", addr.port()),
        std::net::IpAddr::V4(ip) => format!("http://{ip}:{}", addr.port()),
    }
}

fn maybe_open_browser(addr: SocketAddr, enabled: bool) {
    if !enabled {
        return;
    }
    let url = browser_url_for_addr(addr);
    #[cfg(target_os = "linux")]
    {
        let has_display = ["DISPLAY", "WAYLAND_DISPLAY"]
            .into_iter()
            .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()));
        if !has_display {
            return;
        }
        let _ = Command::new("xdg-open")
            .arg(&url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open")
            .arg(&url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("cmd")
            .args(["/C", "start", "", &url])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = url;
    }
}

fn run_launcher() -> Result<(), String> {
    if let Err(e) = infernix_core::tuning::load_and_install_default_profile(None) {
        eprintln!("warning: tuning profile load failed: {e}");
    }
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args
        .first()
        .map(String::as_str)
        .unwrap_or("infernix-launcher");
    let (opts, show_help, show_version, no_autoload) =
        parse_launcher_args(&args).map_err(|e| format!("{e}\n\n{}", usage(argv0)))?;
    if show_help {
        println!("{}", usage(argv0));
        return Ok(());
    }
    if show_version {
        println!("infernix-launcher {}", opts.version);
        return Ok(());
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime error: {e}"))?;

    rt.block_on(async move {
        let cli_open_browser = opts.open_browser;
        let app = LauncherApp::open(opts, Some(EMBEDDED_INDEX_HTML.to_owned()))
            .map_err(|e| format!("failed to initialize launcher: {e}"))?;
        if no_autoload {
            app.skip_autoload.store(true, Ordering::Release);
        }
        seed_default_model_if_unconfigured(&app);
        let settings_open_browser = app.store.lock().unwrap().config.settings.open_browser;
        let srv = BoundLauncherServer::bind(app)
            .await
            .map_err(|e| format!("failed to bind launcher server: {e}"))?;
        let local_addr = srv.local_addr();
        eprintln!("infernix-launcher listening on http://{local_addr}");
        maybe_open_browser(local_addr, cli_open_browser && settings_open_browser);
        srv.serve_until(async {
            shutdown_signal().await;
            eprintln!("\nstopping infernix-launcher cleanly...");
        })
        .await
        .map_err(|e| format!("launcher server error: {e}"))
    })
}

fn main() -> ExitCode {
    match run_launcher() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
