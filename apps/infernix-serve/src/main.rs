//! `infernix-serve` HTTP inference server binary (`src/serve/main.cpp`).

use std::fs;
use std::io::Write;
use std::process::ExitCode;
use std::sync::Arc;

use infernix_product::serve_options::{parse_serve_options, serve_usage_text};
use infernix_runtime::engine::Engine;
use infernix_serving::prompt_bridge::ServingContext;
use infernix_serving::server::BoundHttpServer;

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

fn run_serve() -> Result<i32, String> {
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().map(String::as_str).unwrap_or("infernix-serve");
    let opts =
        parse_serve_options(&args).map_err(|e| format!("{e}\n{}", serve_usage_text(argv0)))?;
    if opts.help_requested {
        println!("{}", serve_usage_text(argv0));
        return Ok(0);
    }

    let engine_opts = opts.to_engine_options();
    if let Some(plan_path) = &opts.plan_path {
        let plan = Engine::plan(&opts.artifact_path, &engine_opts)
            .map_err(|e| format!("Engine::plan failed: {e}"))?;
        let json = serde_json::to_string_pretty(&plan)
            .map_err(|e| format!("failed to serialize EnginePlan: {e}"))?;
        if plan_path.as_os_str() == "-" {
            println!("{json}");
        } else {
            let mut f = fs::File::create(plan_path)
                .map_err(|e| format!("failed to create '{}': {e}", plan_path.display()))?;
            f.write_all(json.as_bytes())
                .map_err(|e| format!("failed to write '{}': {e}", plan_path.display()))?;
            f.write_all(b"\n")
                .map_err(|e| format!("failed to write '{}': {e}", plan_path.display()))?;
        }
        return Ok(if plan.fits { 0 } else { 2 });
    }

    let engine =
        Arc::new(Engine::start(engine_opts).map_err(|e| format!("failed to start engine: {e}"))?);
    let ctx = Arc::new(ServingContext::new(Arc::clone(&engine), opts));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime error: {e}"))?;

    let server_res = rt.block_on(async move {
        let server = BoundHttpServer::bind(Arc::clone(&ctx))
            .await
            .map_err(|e| format!("failed to bind HTTP server: {e}"))?;
        eprintln!(
            "infernix-serve listening on http://{} (model_id={}, causal_scoring={})",
            server.local_addr(),
            ctx.model_id,
            ctx.options.causal_scoring
        );
        server
            .serve_until(shutdown_signal())
            .await
            .map_err(|e| format!("HTTP server error: {e}"))
    });

    engine.shutdown();
    server_res?;
    Ok(0)
}

fn main() -> ExitCode {
    match run_serve() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(code as u8),
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
