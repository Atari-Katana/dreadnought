//! `infernix` command-line inference executable (`apps/cli/main.cpp`).

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::schema::ObjectHandle;
use infernix_product::cli_options::{CliOptions, cli_usage_text, parse_cli_options};
use infernix_product::logging::{
    colourize, format_pretty_duration, format_pretty_rate, stderr_is_console,
};
use infernix_runtime::engine::Engine;
use infernix_runtime::sampling::resolve_sampling;
use infernix_runtime::types::{
    GenerationRequest, ModelSamplingDefaults, ReasoningBan, SamplingMode, StopPolicy,
};
use infernix_text::grammar::{CompiledGrammar, OutputConstraint};
use infernix_text::jinja::{ChatMessage, JinjaTemplate, lower_messages_roles};
use infernix_text::tokenizer::{DecodeOptions, EncodeOptions, Tokenizer, qwen_tokenizer_pipeline};
use serde_json::Value;

fn load_tokenizer_and_template(path: &Path) -> (Option<Arc<Tokenizer>>, Option<JinjaTemplate>) {
    let Ok(reader) = ArtifactReader::open(path) else {
        return (None, None);
    };
    let dir = reader.directory();
    let tok = dir
        .objects
        .iter()
        .enumerate()
        .find(|(_, o)| o.id().contains("tokenizer") && !o.id().contains("config"))
        .and_then(|(idx, _)| reader.read_object(ObjectHandle(idx)).ok())
        .and_then(|b| String::from_utf8(b).ok())
        .and_then(|json| {
            let pipe = qwen_tokenizer_pipeline(&json).ok()?;
            Tokenizer::from_json(&json, pipe).ok().map(Arc::new)
        });
    let tmpl = dir
        .components
        .get("text")
        .and_then(|c| c.config.get("chat_template"))
        .and_then(Value::as_str)
        .and_then(|src| JinjaTemplate::new(src.to_owned(), "chat_template".to_owned()).ok());
    (tok, tmpl)
}

fn encode_text(tok: Option<&Tokenizer>, text: &str, vocab_size: usize) -> Result<Vec<i32>, String> {
    if let Some(t) = tok {
        let mut ids = t
            .encode(text, &EncodeOptions::default())
            .map_err(|e| format!("tokenization failed: {e}"))?;
        if ids.is_empty() {
            ids.push(0);
        }
        return Ok(ids);
    }
    let vocab = vocab_size.max(32) as i32;
    let mut ids: Vec<i32> = text.bytes().map(|b| i32::from(b) % vocab).collect();
    if ids.is_empty() {
        ids.push(0);
    }
    Ok(ids)
}

fn decode_piece(tok: Option<&Tokenizer>, token_id: i32, raw_output: bool) -> String {
    if let Some(t) = tok
        && let Ok(s) = t.decode(
            &[token_id],
            &DecodeOptions {
                skip_special_tokens: !raw_output,
                stop_token_ids: Vec::new(),
            },
        )
    {
        return s;
    }
    let byte = (token_id.rem_euclid(95) + 32) as u8;
    String::from_utf8_lossy(&[byte]).into_owned()
}

fn build_prompt_text(cli: &CliOptions, tmpl: Option<&JinjaTemplate>) -> Result<String, String> {
    if let Some(msg_path) = &cli.messages_path {
        let raw = fs::read_to_string(msg_path)
            .map_err(|e| format!("failed to read --messages '{}': {e}", msg_path.display()))?;
        let mut msgs: Vec<ChatMessage> =
            serde_json::from_str(&raw).map_err(|e| format!("invalid --messages JSON: {e}"))?;
        if msgs.is_empty() {
            return Err("--messages JSON array must not be empty".into());
        }
        lower_messages_roles(&mut msgs, true);
        if let Some(t) = tmpl {
            let ctx_val = serde_json::json!({
                "messages": msgs,
                "add_generation_prompt": true,
            });
            let rendered = t
                .render(&ctx_val)
                .map_err(|e| format!("chat template render failed: {e}"))?;
            return Ok(rendered.text);
        }
        let mut out = String::new();
        for m in &msgs {
            let txt = m
                .content
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| m.content.to_string());
            out.push_str("<|im_start|>");
            out.push_str(&m.role);
            out.push('\n');
            out.push_str(&txt);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        return Ok(out);
    }
    if cli.prompt.is_empty() {
        return Err("provide --prompt TEXT or --messages FILE".into());
    }
    Ok(cli.prompt.clone())
}

fn compile_cli_constraint(cli: &CliOptions) -> Result<Option<Arc<CompiledGrammar>>, String> {
    let constraint = if let Some(p) = &cli.grammar_path {
        let gbnf = fs::read_to_string(p)
            .map_err(|e| format!("failed to read --grammar '{}': {e}", p.display()))?;
        Some(OutputConstraint::Gbnf(gbnf))
    } else if let Some(p) = &cli.json_schema_path {
        let schema = fs::read_to_string(p)
            .map_err(|e| format!("failed to read --json-schema '{}': {e}", p.display()))?;
        Some(OutputConstraint::JsonSchema(schema))
    } else if let Some(rx) = &cli.regex {
        Some(OutputConstraint::Regex(rx.clone()))
    } else if !cli.choices.is_empty() {
        Some(OutputConstraint::Choice(cli.choices.clone()))
    } else if cli.json_object {
        Some(OutputConstraint::JsonObject)
    } else {
        None
    };
    match constraint {
        Some(c) => CompiledGrammar::compile(&c)
            .map(|g| Some(Arc::new(g)))
            .map_err(|e| format!("constraint compilation failed: {e}")),
        None => Ok(None),
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().map(String::as_str).unwrap_or("infernix");
    let cli = parse_cli_options(&args).map_err(|e| format!("{e}\n{}", cli_usage_text(argv0)))?;
    if cli.help_requested {
        println!("{}", cli_usage_text(argv0));
        return Ok(());
    }

    let colour = cli.log_colours.unwrap_or_else(stderr_is_console);
    let (tok, tmpl) = load_tokenizer_and_template(&cli.artifact_path);
    let prompt_text = build_prompt_text(&cli, tmpl.as_ref())?;
    let compiled_grammar = compile_cli_constraint(&cli)?;

    let engine = Engine::start(cli.to_engine_options())
        .map_err(|e| format!("engine startup failed: {e}"))?;
    let meta = engine.metadata();
    let prompt_tokens = encode_text(tok.as_deref(), &prompt_text, meta.vocab_size)?;

    let mut overrides = cli.sampling;
    if cli.greedy {
        overrides.temperature = Some(0.0);
    }
    let sampling = resolve_sampling(
        ModelSamplingDefaults::default(),
        SamplingMode::Default,
        overrides,
        compiled_grammar.is_some(),
        false,
        cli.logits_dtype,
    )
    .map_err(|e| format!("invalid sampling options: {e}"))?;

    let mut eos = Vec::new();
    if let Some(id) = meta.eos_token_id {
        eos.push(id);
    }
    eos.extend_from_slice(&cli.stop_token_ids);
    let mut stop_sequences = Vec::new();
    for s in &cli.stop_strings {
        if let Ok(seq) = encode_text(tok.as_deref(), s, meta.vocab_size)
            && !seq.is_empty()
        {
            stop_sequences.push(seq);
        }
    }

    let req = GenerationRequest {
        prompt_tokens,
        max_tokens: cli.max_new,
        sampling,
        stop: StopPolicy {
            eos_tokens: eos,
            stop_sequences,
            ignore_eos: false,
        },
        decision: false,
        allow_prefix_reuse: true,
        apply_ablate: None,
        tokenizer: tok.clone(),
        compiled_grammar,
        reasoning_ban: ReasoningBan::inactive(),
        beacon_ratio: None,
        kv_sink_tokens: None,
        kv_window_tokens: None,
    };

    let t0 = Instant::now();
    let tok_cb = tok.clone();
    let print_ids = cli.print_token_ids;
    let raw_out = cli.raw_output;
    let handle = engine
        .submit(
            req,
            Some(Box::new(move |ev| {
                let mut out = io::stdout().lock();
                if print_ids {
                    let _ = write!(out, "[{}] ", ev.token_id);
                } else {
                    let s = decode_piece(tok_cb.as_deref(), ev.token_id, raw_out);
                    let _ = write!(out, "{s}");
                }
                let _ = out.flush();
            })),
        )
        .map_err(|e| format!("submission failed: {e}"))?;

    let res = handle
        .wait()
        .map_err(|e| format!("generation failed: {e}"))?;
    let elapsed = t0.elapsed().as_secs_f64();
    println!();

    let rate = if elapsed > 0.0 && res.completion_tokens > 0 {
        format_pretty_rate(f64::from(res.completion_tokens) / elapsed, "tok")
    } else {
        "n/a".into()
    };
    let summary = format!(
        "prompt={} cached={} completion={} finish={:?} elapsed={} rate={}",
        res.prompt_tokens,
        res.cached_prefix_tokens,
        res.completion_tokens,
        res.finish_reason,
        format_pretty_duration(elapsed),
        rate
    );
    eprintln!("{}", colourize(&summary, "\x1b[2m", colour));
    engine.shutdown();
    Ok(())
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
