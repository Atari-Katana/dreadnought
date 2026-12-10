//! Model tool-call parsing, `ToolLoopGuard`, and deferred tool search filtering.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::error::next_id;
pub use crate::prompt_bridge::{
    DeferredToolPartition, SearchToolSpec, build_tool_search_result_block, canonical_arguments,
    canonical_json_value, extract_tool_names, partition_deferred_tools,
};
use crate::tool_search::CompiledToolRegex;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallParseResult {
    pub text: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolLoopDetection {
    pub count: usize,
    pub period: usize,
    pub tool_name: String,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct ToolLoopGuard {
    pub max_identical_repeats: usize,
    pub max_tool_turns: usize,
    pub max_cycle_period: usize,
}

impl Default for ToolLoopGuard {
    fn default() -> Self {
        Self {
            max_identical_repeats: 3,
            max_tool_turns: 16,
            max_cycle_period: 4,
        }
    }
}

pub(crate) fn sf<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}
fn va<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v.get(k)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn push_json_calls(
    v: &Value,
    allowed: &[String],
    pfx: &str,
    out: &mut Vec<ParsedToolCall>,
) -> bool {
    if let Value::Array(arr) = v {
        let n = out.len();
        arr.iter().for_each(|x| {
            push_json_calls(x, allowed, pfx, out);
        });
        return out.len() > n;
    }
    let name = sf(v, "name");
    if name.is_empty() || (!allowed.is_empty() && !allowed.iter().any(|n| n == name)) {
        return false;
    }
    let args = v
        .get("arguments")
        .or_else(|| v.get("input"))
        .or_else(|| v.get("parameters"));
    if args.is_none() && allowed.is_empty() {
        return false;
    }
    let arguments_json = match args {
        None | Some(Value::Null) => "{}".into(),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s)
            .ok()
            .and_then(|x| serde_json::to_string(&x).ok())
            .unwrap_or_else(|| s.clone()),
        Some(o) => serde_json::to_string(o).unwrap_or_else(|_| "{}".into()),
    };
    out.push(ParsedToolCall {
        id: next_id(pfx),
        name: name.into(),
        arguments_json,
    });
    true
}

pub fn parse_tool_calls(
    raw_text: &str,
    tools_supplied: bool,
    allowed: &[String],
    id_prefix: &str,
) -> ToolCallParseResult {
    if !tools_supplied && allowed.is_empty() {
        return ToolCallParseResult {
            text: raw_text.into(),
            tool_calls: Vec::new(),
        };
    }
    let mut calls = Vec::new();
    let mut kept = raw_text.to_owned();
    for (open, close, skip) in [("<tool_call>", "</tool_call>", false), ("```", "```", true)] {
        if !calls.is_empty() {
            break;
        }
        let (mut out, mut pos) = (String::new(), 0);
        while let Some(rel) = kept[pos..].find(open) {
            let (start, mut inner) = (pos + rel, pos + rel + open.len());
            if skip {
                let Some(nl) = kept[inner..].find('\n') else {
                    break;
                };
                inner += nl + 1;
            }
            let Some(rel_end) = kept[inner..].find(close) else {
                break;
            };
            let end = inner + rel_end;
            let ok = serde_json::from_str::<Value>(kept[inner..end].trim())
                .ok()
                .is_some_and(|v| push_json_calls(&v, allowed, id_prefix, &mut calls));
            out.push_str(if ok {
                &kept[pos..start]
            } else {
                &kept[pos..end + close.len()]
            });
            pos = end + close.len();
        }
        out.push_str(&kept[pos..]);
        kept = out;
    }
    if calls.is_empty() {
        let (b, mut out, mut i, mut last) = (kept.as_bytes(), String::new(), 0, 0);
        while i < b.len() {
            if b[i] == b'{' {
                let mut de = serde_json::Deserializer::from_str(&kept[i..]).into_iter::<Value>();
                if let Some(Ok(val)) = de.next()
                    && push_json_calls(&val, allowed, id_prefix, &mut calls)
                {
                    let end = i + de.byte_offset();
                    out.push_str(&kept[last..i]);
                    (last, i) = (end, end);
                    continue;
                }
            }
            i += 1;
        }
        out.push_str(&kept[last..]);
        kept = out;
    }
    ToolCallParseResult {
        text: if calls.is_empty() {
            kept
        } else {
            kept.trim().into()
        },
        tool_calls: calls,
    }
}

fn extract_history_steps(items: &[Value]) -> Vec<(String, String, String)> {
    let carg = |v: &Value| match v {
        Value::Null => "{}".into(),
        Value::String(s) => canonical_arguments(s),
        other => canonical_arguments(&other.to_string()),
    };
    let (mut steps, mut i) = (Vec::new(), 0usize);
    while i < items.len() {
        let it = &items[i];
        let mut calls = Vec::new();
        let mut push = |id: &str, name: &str, arg: &Value| {
            if !name.is_empty() {
                calls.push((id.to_owned(), name.to_owned(), carg(arg)));
            }
        };
        if sf(it, "type") == "function_call" {
            let mut k = i;
            while k < items.len() && sf(&items[k], "type") == "function_call" {
                let fc = &items[k];
                push(sf(fc, "call_id"), sf(fc, "name"), &fc["arguments"]);
                k += 1;
            }
            if !calls.is_empty() {
                i = k - 1;
            }
        } else if sf(it, "role") == "assistant" {
            for tc in va(it, "tool_calls") {
                let f = tc.get("function").unwrap_or(tc);
                push(sf(tc, "id"), sf(f, "name"), &f["arguments"]);
            }
            for p in va(it, "content")
                .iter()
                .filter(|p| sf(p, "type") == "tool_use")
            {
                push(sf(p, "id"), sf(p, "name"), &p["input"]);
            }
        }
        if calls.is_empty() {
            if matches!(sf(it, "role"), "user" | "system" | "developer") {
                steps.clear();
            }
            i += 1;
            continue;
        }
        let (mut res, mut j) = (HashMap::<String, String>::new(), i + 1);
        while j < items.len() {
            let n = &items[j];
            if sf(n, "type") == "function_call_output" {
                res.insert(sf(n, "call_id").into(), n["output"].to_string());
            } else if sf(n, "role") == "tool" {
                res.insert(sf(n, "tool_call_id").into(), n["content"].to_string());
            } else if sf(n, "role") == "user"
                && va(n, "content")
                    .iter()
                    .filter(|p| sf(p, "type") == "tool_result")
                    .map(|p| {
                        res.insert(sf(p, "tool_use_id").into(), p["content"].to_string());
                    })
                    .count()
                    > 0
            {
            } else {
                break;
            }
            j += 1;
        }
        let (mut cp, mut fp): (Vec<_>, Vec<_>) = calls
            .iter()
            .map(|(c, n, a)| {
                (
                    format!("{n}:{a}"),
                    format!("{n}:{a}=>{}", res.get(c).map(String::as_str).unwrap_or("-")),
                )
            })
            .unzip();
        cp.sort();
        fp.sort();
        steps.push((cp.join("|"), fp.join("|"), calls[0].1.clone()));
        i = j;
    }
    steps
}

impl ToolLoopGuard {
    pub fn check_items(&self, items: &[Value]) -> Option<ToolLoopDetection> {
        self.check_steps(&extract_history_steps(items), None)
    }

    pub fn check_body(&self, body: &Value, field: &str) -> Option<ToolLoopDetection> {
        self.check_with_generated(body, field, &[])
    }

    pub fn check_with_generated(
        &self,
        body: &Value,
        field: &str,
        gen_calls: &[ParsedToolCall],
    ) -> Option<ToolLoopDetection> {
        if body["tool_loop_guard"].as_bool() == Some(false) {
            return None;
        }
        let steps = extract_history_steps(va(body, field));
        let spec = (!gen_calls.is_empty()).then(|| {
            let mut parts: Vec<_> = gen_calls
                .iter()
                .map(|c| format!("{}:{}", c.name, canonical_arguments(&c.arguments_json)))
                .collect();
            parts.sort();
            (parts.join("|"), gen_calls[0].name.as_str())
        });
        self.check_steps(&steps, spec)
    }

    fn check_steps(
        &self,
        steps: &[(String, String, String)],
        spec: Option<(String, &str)>,
    ) -> Option<ToolLoopDetection> {
        let len = steps.len();
        let total = len + usize::from(spec.is_some());
        if total == 0 {
            return None;
        }
        let name = spec
            .as_ref()
            .map(|s| s.1)
            .or_else(|| steps.last().map(|s| s.2.as_str()))
            .unwrap_or("");
        for p in 1..=self.max_cycle_period {
            if 2 * p > total {
                break;
            }
            let mut run = p;
            while run < total {
                let b = total - 1 - run + p;
                let a = total - 1 - run;
                let eq = if b == len {
                    spec.as_ref().is_some_and(|s| s.0 == steps[a].0)
                } else {
                    steps[a].1 == steps[b].1
                };
                if !eq {
                    break;
                }
                run += 1;
            }
            let repeats = run / p;
            if repeats >= self.max_identical_repeats {
                let message = if p == 1 {
                    format!(
                        "[ToolLoopGuard: stopped repeated identical tool call '{name}' after {repeats} consecutive invocations]"
                    )
                } else {
                    format!(
                        "[ToolLoopGuard: stopped repeated {p}-step tool call cycle after {repeats} cycles]"
                    )
                };
                return Some(ToolLoopDetection {
                    count: repeats,
                    period: p,
                    tool_name: name.into(),
                    message,
                });
            }
        }
        (total >= self.max_tool_turns).then(|| ToolLoopDetection {
            count: total,
            period: 1,
            tool_name: name.into(),
            message: format!(
                "[ToolLoopGuard: stopped after reaching max tool-call turns ({})]",
                self.max_tool_turns
            ),
        })
    }
}

pub fn bm25_tokens(text: &str) -> Vec<String> {
    let (mut out, mut tok, mut prev) = (Vec::new(), String::new(), '\0');
    let flush = |tok: &mut String, out: &mut Vec<String>| {
        if tok.is_empty() {
            return;
        }
        let b = tok.as_bytes();
        if b.len() > 3 && b[b.len() - 1] == b's' && b[b.len() - 2] != b's' {
            tok.pop();
        }
        out.push(std::mem::take(tok));
    };
    for c in text.chars() {
        if !c.is_alphanumeric() {
            flush(&mut tok, &mut out);
            prev = '\0';
            continue;
        }
        if !tok.is_empty() && prev.is_lowercase() && c.is_uppercase() {
            flush(&mut tok, &mut out);
        }
        for lc in c.to_lowercase() {
            tok.push(lc);
        }
        prev = c;
    }
    flush(&mut tok, &mut out);
    out
}

fn rest_text(f: &Value) -> String {
    let mut r = String::from(sf(f, "description"));
    for (k, v) in f
        .get("parameters")
        .or_else(|| f.get("input_schema"))
        .and_then(|s| s["properties"].as_object())
        .into_iter()
        .flatten()
    {
        r.push_str(&format!(" {k} {}", sf(v, "description")));
    }
    r
}

pub fn try_search_deferred_tools(
    deferred: &[Value],
    query: &str,
    is_regex: bool,
    limit: usize,
) -> Result<Vec<Value>, String> {
    let limit = limit.clamp(1, 10_000);
    if deferred.is_empty() || query.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut scored: Vec<(usize, f64)> = Vec::new();
    if is_regex {
        let rx = CompiledToolRegex::compile(query)?;
        for (i, t) in deferred.iter().enumerate() {
            let f = t.get("function").unwrap_or(t);
            let sc = if rx.is_match(sf(f, "name"))? {
                2.0
            } else if rx.is_match(&rest_text(f))? {
                1.0
            } else {
                0.0
            };
            if sc > 0.0 {
                scored.push((i, sc));
            }
        }
    } else {
        let mut qseen = HashSet::new();
        let qt: Vec<_> = bm25_tokens(query)
            .into_iter()
            .filter(|t| qseen.insert(t.clone()))
            .collect();
        if qt.is_empty() {
            return Ok(Vec::new());
        }
        let docs: Vec<_> = deferred
            .iter()
            .map(|t| {
                let f = t.get("function").unwrap_or(t);
                (bm25_tokens(sf(f, "name")), bm25_tokens(&rest_text(f)))
            })
            .collect();
        let (n, mut df) = (docs.len() as f64, HashMap::<&str, usize>::new());
        let avgdl =
            (docs.iter().map(|(a, b)| a.len() + b.len()).sum::<usize>() as f64 / n).max(1.0);
        for (nt, rt) in &docs {
            for u in nt
                .iter()
                .chain(rt.iter())
                .map(String::as_str)
                .collect::<HashSet<_>>()
            {
                *df.entry(u).or_insert(0) += 1;
            }
        }
        for (i, (nt, rt)) in docs.iter().enumerate() {
            let dl = (nt.len() + rt.len()) as f64;
            let sc: f64 = qt
                .iter()
                .map(|q| {
                    let d = *df.get(q.as_str()).unwrap_or(&0) as f64;
                    let idf = ((n - d + 0.5) / (d + 0.5) + 1.0).ln().max(0.0);
                    let tf = 2.0 * nt.iter().filter(|x| *x == q).count() as f64
                        + rt.iter().filter(|x| *x == q).count() as f64;
                    if tf == 0.0 {
                        0.0
                    } else {
                        idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * dl / avgdl))
                    }
                })
                .sum();
            if sc > 0.0 {
                scored.push((i, sc));
            }
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(scored
        .into_iter()
        .take(limit)
        .map(|(i, _)| deferred[i].clone())
        .collect())
}

pub fn search_deferred_tools(
    deferred: &[Value],
    query: &str,
    is_regex: bool,
    limit: usize,
) -> Vec<Value> {
    try_search_deferred_tools(deferred, query, is_regex, limit).unwrap_or_default()
}
