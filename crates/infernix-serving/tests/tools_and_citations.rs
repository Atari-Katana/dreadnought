use infernix_serving::anthropic_messages::{
    build_anthropic_search_tool_schema, emit_anthropic_tool_use_sse, emit_cited_sse,
    format_anthropic_tool_use_blocks,
};
use infernix_serving::citations::{
    CitedTextBlock, apply_citations, extract_and_lower_documents, to_anthropic_content_blocks,
};
use infernix_serving::openai_chat::emit_chat_sse_tool_calls;
use infernix_serving::openai_responses::{
    emit_responses_sse_output, format_openai_responses_output,
};
use infernix_serving::prompt_bridge::{
    canonical_json_value, normalize_messages_for_template, normalize_tools_for_template,
};
use infernix_serving::tool_calls::{
    ParsedToolCall, SearchToolSpec, ToolLoopGuard, bm25_tokens, build_tool_search_result_block,
    canonical_arguments, parse_tool_calls, partition_deferred_tools, search_deferred_tools,
    try_search_deferred_tools,
};
use infernix_text::jinja::JinjaTemplate;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use axum::body::to_bytes;
use axum::response::{IntoResponse, Sse};

async fn drain_sse(
    rx: mpsc::UnboundedReceiver<Result<axum::response::sse::Event, std::convert::Infallible>>,
) -> String {
    let body = Sse::new(UnboundedReceiverStream::new(rx))
        .into_response()
        .into_body();
    let bytes = to_bytes(body, 1_048_576).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn template_tool_forwarding_and_message_normalization() {
    let tpl = JinjaTemplate::new(
        r#"{%- if tools -%}TOOLS:{%- for t in tools -%}{{ t.function.name }}({{ t.function.parameters.type }});{%- endfor -%}{%- endif -%}
{%- for m in messages -%}[{{ m.role }}:{{ m.content }}{%- if m.tool_calls -%}:TC={{ m.tool_calls[0].name }}{%- endif -%}]{%- endfor -%}"#
            .into(),
        "qwen_tools".into(),
    )
    .unwrap();

    let raw_tools = json!([
        {"type": "tool_search_tool_bm25_20251119", "name": "tool_search"},
        {"name": "lookup_doc", "description": "Fetch doc", "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}}}
    ]);
    let tools = normalize_tools_for_template(Some(&raw_tools));
    assert_eq!(tools.as_array().unwrap().len(), 1);

    let msgs = normalize_messages_for_template(&[
        json!({"role": "system", "content": "Follow schema."}),
        json!({"role": "user", "content": [{"type": "input_text", "text": "Read doc"}, {"type": "document", "title": "Spec", "source": {"type": "text", "data": "Alpha."}}]}),
        json!({"type": "function_call", "call_id": "c1", "name": "lookup_doc", "arguments": "{\"id\":\"1\"}"}),
        json!({"type": "function_call_output", "call_id": "c1", "output": "found"}),
    ]);
    let rendered = tpl
        .render(&json!({"messages": msgs, "tools": tools, "add_generation_prompt": true}))
        .unwrap()
        .text;
    assert!(rendered.starts_with("TOOLS:lookup_doc(object);"));
    assert!(rendered.contains("[system:Follow schema.]"));
    assert!(rendered.contains("Read doc"));
    assert!(rendered.contains("Alpha."));
    assert!(rendered.contains("TC=lookup_doc"));
    assert!(rendered.contains("[tool:found]"));
}

#[test]
fn tool_call_parsing_sync_and_sse_formatting() {
    let allowed = vec!["get_weather".to_string(), "calc".to_string()];

    let p1 = parse_tool_calls(
        "Let me check.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Boston\"}}</tool_call>",
        true,
        &allowed,
        "call",
    );
    assert_eq!(p1.text, "Let me check.");
    assert_eq!(p1.tool_calls.len(), 1);
    assert_eq!(
        canonical_arguments(&p1.tool_calls[0].arguments_json),
        "{\"city\":\"Boston\"}"
    );

    let p2 = parse_tool_calls(
        "```json\n[{\"name\":\"calc\",\"input\":{\"expr\":\"2+2\"}}]\n```",
        true,
        &allowed,
        "toolu",
    );
    assert_eq!(p2.tool_calls[0].name, "calc");

    let p3 = parse_tool_calls(
        "Sure {\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\"}} done",
        true,
        &allowed,
        "fc",
    );
    assert_eq!(p3.text, "Sure  done");
    assert!(
        parse_tool_calls(
            "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>",
            true,
            &allowed,
            "call"
        )
        .tool_calls
        .is_empty()
    );

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let calls = vec![ParsedToolCall {
            id: "call_1".into(),
            name: "get_weather".into(),
            arguments_json: "{\"city\":\"Boston\"}".into(),
        }];
        let (tx, rx) = mpsc::unbounded_channel();
        emit_chat_sse_tool_calls(&tx, "cmpl_1", 1, "m", &calls);
        drop(tx);
        let chat_sse = drain_sse(rx).await;
        assert!(chat_sse.contains("\"tool_calls\"") && chat_sse.contains("\"get_weather\""));

        let resp_sync = format_openai_responses_output("Thinking", &calls);
        assert_eq!(resp_sync[1]["type"], "function_call");
        let (tx, rx) = mpsc::unbounded_channel();
        emit_responses_sse_output(&tx, "Ok", &calls);
        drop(tx);
        let resp_sse = drain_sse(rx).await;
        assert!(resp_sse.contains("\"sequence_number\":0"));
        assert!(resp_sse.contains("event: response.content_part.added"));
        assert!(resp_sse.contains("event: response.output_text.done"));
        assert!(resp_sse.contains("event: response.function_call_arguments.delta"));

        let ant_blocks = format_anthropic_tool_use_blocks(&calls);
        assert_eq!(ant_blocks[0]["type"], "tool_use");

        let bad_calls = vec![
            ParsedToolCall {
                id: "t1".into(),
                name: "calc".into(),
                arguments_json: "{bad json".into(),
            },
            ParsedToolCall {
                id: "t2".into(),
                name: "calc".into(),
                arguments_json: "[1,2]".into(),
            },
        ];
        let (tx, rx) = mpsc::unbounded_channel();
        emit_anthropic_tool_use_sse(&tx, 0, &bad_calls);
        drop(tx);
        let ant_sse = drain_sse(rx).await;
        assert!(ant_sse.contains("\"partial_json\":\"{}\""));
        assert!(!ant_sse.contains("{bad json") && !ant_sse.contains("[1,2]"));
    });
}

#[test]
fn tool_loop_guard_identical_cyclic_polling_and_parallel() {
    let guard = ToolLoopGuard::default();

    // Identical arguments AND identical results -> stops at 3rd invocation
    let loop_hist = json!({
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "search", "arguments": "{\"b\":2,\"a\":1}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "same"},
            {"role": "assistant", "tool_calls": [{"id": "2", "function": {"name": "search", "arguments": "{\"a\":1,\"b\":2}"}}]},
            {"role": "tool", "tool_call_id": "2", "content": "same"}
        ]
    });
    assert!(guard.check_body(&loop_hist, "messages").is_none());
    let next_call = vec![ParsedToolCall {
        id: "3".into(),
        name: "search".into(),
        arguments_json: "{\"a\":1,\"b\":2}".into(),
    }];
    let det = guard
        .check_with_generated(&loop_hist, "messages", &next_call)
        .unwrap();
    assert_eq!((det.count, det.period), (3, 1));

    // Polling tool with CHANGING results must NOT false-trigger
    let poll_hist = json!({
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "status", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "10%"},
            {"role": "assistant", "tool_calls": [{"id": "2", "function": {"name": "status", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "2", "content": "50%"},
            {"role": "assistant", "tool_calls": [{"id": "3", "function": {"name": "status", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "3", "content": "90%"}
        ]
    });
    assert!(guard.check_body(&poll_hist, "messages").is_none());
    let poll_next = vec![ParsedToolCall {
        id: "4".into(),
        name: "status".into(),
        arguments_json: "{}".into(),
    }];
    assert!(
        guard
            .check_with_generated(&poll_hist, "messages", &poll_next)
            .is_none()
    );

    // Period-2 cycle detected via check_with_generated before the 6th step runs
    let cyc_hist = json!({
        "input": [
            {"type": "function_call", "call_id": "a1", "name": "step_a", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a1", "output": "ok_a"},
            {"type": "function_call", "call_id": "b1", "name": "step_b", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "b1", "output": "ok_b"},
            {"type": "function_call", "call_id": "a2", "name": "step_a", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a2", "output": "ok_a"},
            {"type": "function_call", "call_id": "b2", "name": "step_b", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "b2", "output": "ok_b"},
            {"type": "function_call", "call_id": "a3", "name": "step_a", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a3", "output": "ok_a"}
        ]
    });
    let gen_b = vec![ParsedToolCall {
        id: "b3".into(),
        name: "step_b".into(),
        arguments_json: "{}".into(),
    }];
    let det_c = guard
        .check_with_generated(&cyc_hist, "input", &gen_b)
        .unwrap();
    assert_eq!((det_c.period, det_c.count), (2, 3));

    // Parallel Responses function_calls grouped per turn even if reordered
    let mut par = Vec::new();
    for i in 0..3 {
        if i % 2 == 0 {
            par.push(json!({"type": "function_call", "call_id": format!("x{i}"), "name": "left", "arguments": "{}"}));
            par.push(json!({"type": "function_call", "call_id": format!("y{i}"), "name": "right", "arguments": "{}"}));
        } else {
            par.push(json!({"type": "function_call", "call_id": format!("y{i}"), "name": "right", "arguments": "{}"}));
            par.push(json!({"type": "function_call", "call_id": format!("x{i}"), "name": "left", "arguments": "{}"}));
        }
        par.push(
            json!({"type": "function_call_output", "call_id": format!("x{i}"), "output": "L"}),
        );
        par.push(
            json!({"type": "function_call_output", "call_id": format!("y{i}"), "output": "R"}),
        );
    }
    let det_par = guard.check_items(&par).unwrap();
    assert_eq!((det_par.period, det_par.count), (1, 3));

    let disabled = json!({"tool_loop_guard": false, "messages": loop_hist["messages"]});
    assert!(
        guard
            .check_with_generated(&disabled, "messages", &next_call)
            .is_none()
    );
}

#[test]
fn deferred_tool_regex_bm25_and_depth_cap() {
    let tools = json!([
        {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_bm25"},
        {"type": "tool_search_tool_regex_20251119", "name": "tool_search_regex"},
        {"name": "db", "description": "Primary SQL db", "defer_loading": true, "input_schema": {"type": "object"}},
        {"name": "mongodb", "description": "Document store", "defer_loading": true, "input_schema": {"type": "object"}},
        {"name": "getUserClass", "description": "Inspect user class definitions", "defer_loading": true, "input_schema": {"type": "object"}}
    ]);
    let p0 = partition_deferred_tools(Some(&tools), None);
    assert_eq!(p0.search_tools.len(), 2);
    assert_eq!(
        build_anthropic_search_tool_schema(&SearchToolSpec {
            name: "tool_search_regex".into(),
            is_regex: true
        })["input_schema"]["properties"]["pattern"]["type"],
        "string"
    );
    assert_eq!(
        build_anthropic_search_tool_schema(&SearchToolSpec {
            name: "tool_search_bm25".into(),
            is_regex: false
        })["input_schema"]["properties"]["query"]["type"],
        "string"
    );

    // Anchored ^db$ must match "db" ONLY, not "mongodb"
    let anchored = try_search_deferred_tools(&p0.deferred_tools, "^db$", true, 10).unwrap();
    assert_eq!(anchored.len(), 1);
    assert_eq!(anchored[0]["name"], "db");

    // Unanchored db matches both (with "db" or name match)
    let unanchored = search_deferred_tools(&p0.deferred_tools, "db", true, 10);
    assert_eq!(unanchored.len(), 2);
    assert!(try_search_deferred_tools(&p0.deferred_tools, "[unclosed", true, 10).is_err());

    // BM25 camelCase + preserve "class" (not "clas")
    assert_eq!(
        bm25_tokens("getUserClass classes"),
        vec!["get", "user", "class", "classe"]
    );
    let bm = search_deferred_tools(&p0.deferred_tools, "user class", false, 5);
    assert_eq!(bm[0]["name"], "getUserClass");

    // M5: tool_reference inside tool_result content array activates tool
    let ref_blk = build_tool_search_result_block("srv_1", &anchored);
    let msgs = json!([
        {"role": "assistant", "content": [ref_blk]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "tool_reference", "tool_name": "mongodb"}]}]}
    ]);
    let p1 = partition_deferred_tools(Some(&tools), Some(&msgs));
    assert_eq!(p1.active_tools.len(), 2);
    assert_eq!(p1.deferred_tools.len(), 1);

    // M1: deep JSON canonicalization does not overflow stack
    let mut deep = json!(1);
    for _ in 0..120 {
        deep = json!({"a": deep});
    }
    assert!(canonical_json_value(&deep).is_object());
}

#[test]
fn document_citations_extraction_and_sse() {
    let msgs = vec![json!({
        "role": "user",
        "content": [
            {"type": "document", "title": "Solar Report", "citations": {"enabled": true}, "source": {"type": "text", "data": "Solar grew fast in 2025. Wind remained steady."}},
            {"type": "document", "title": "Blocks", "citations": {"enabled": true}, "source": {"type": "content", "content": [{"type": "text", "text": "Paragraph zero content here."}, {"type": "text", "text": "Paragraph one details."}]}},
            {"type": "text", "text": "Summarize."}
        ]
    })];
    let (lowered, reg) = extract_and_lower_documents(&msgs);
    assert_eq!(reg.sources.len(), 2);
    assert!(
        lowered[0]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("[0.0] Solar grew fast in 2025.")
    );

    let cited = apply_citations(
        "<cite ids=\"0.0,0.1\">Clean energy expanded</cite>. Note: \"Paragraph one details\" is key [cite:2].",
        &reg,
    );
    let blocks = to_anthropic_content_blocks(&cited);
    assert_eq!(blocks[0]["citations"][0]["type"], "char_location");
    assert!(
        blocks
            .iter()
            .any(|b| b["citations"][0]["type"] == "content_block_location")
    );

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let (tx, rx) = mpsc::unbounded_channel();
        emit_cited_sse(
            &tx,
            0,
            &[CitedTextBlock {
                text: "Clean energy expanded".into(),
                citations: blocks[0]["citations"].as_array().unwrap().clone(),
            }],
        );
        drop(tx);
        let sse = drain_sse(rx).await;
        assert!(
            sse.contains("\"type\":\"citations_delta\"") && sse.contains("\"type\":\"text_delta\"")
        );
    });
}
