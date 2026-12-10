//! `infernix-launcher` supervisor, model-switching router, and embedded WebUI binary (`apps/launcher/main.cpp`).

use std::path::PathBuf;
use std::process::ExitCode;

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
           --no-browser       do not attempt to open a browser\n  \
           --version          print version and exit\n  \
           --help, -h         print help and exit"
    )
}

fn parse_launcher_args(args: &[String]) -> Result<(LauncherOptions, bool, bool), String> {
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
    Ok((opts, show_help, show_version))
}

fn run_launcher() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args
        .first()
        .map(String::as_str)
        .unwrap_or("infernix-launcher");
    let (opts, show_help, show_version) =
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
        let app = LauncherApp::open(opts, Some(EMBEDDED_INDEX_HTML.to_owned()))
            .map_err(|e| format!("failed to initialize launcher: {e}"))?;
        let srv = BoundLauncherServer::bind(app)
            .await
            .map_err(|e| format!("failed to bind launcher server: {e}"))?;
        eprintln!("infernix-launcher listening on http://{}", srv.local_addr());
        srv.serve_until(async {
            let _ = tokio::signal::ctrl_c().await;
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
