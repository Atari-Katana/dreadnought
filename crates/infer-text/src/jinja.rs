//! Jinja2 chat template engine (`minijinja`) with Python string/dict helpers,
//! literal spans, and `developer` role lowering (`src/text/jinja.h/.cpp`).

use std::collections::BTreeMap;

use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error as MjError, ErrorKind as MjErrorKind};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::{TextError, TextResult};

/// Byte offset interval inside rendered template text (`src/text/byte_span.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteSpan {
    pub begin: usize,
    pub end: usize,
}

/// Output produced by [`JinjaTemplate::render`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateOutput {
    pub text: String,
    pub literal_spans: Vec<ByteSpan>,
}

/// Normalized chat message structure matching HuggingFace Jinja chat template conventions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: JsonValue,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<JsonValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Lowers `developer` role to `system` when the template targets HuggingFace models that expect
/// system prompts at role `"system"`.
pub fn lower_messages_roles(messages: &mut [ChatMessage], map_developer_to_system: bool) {
    if !map_developer_to_system {
        return;
    }
    for msg in messages {
        if msg.role == "developer" {
            msg.role = "system".to_owned();
        }
    }
}

/// Immutable compiled Jinja2 chat template.
pub struct JinjaTemplate {
    source_name: String,
    env: Environment<'static>,
}

impl JinjaTemplate {
    /// Compiles `source` under `source_name` with HuggingFace/Python helpers enabled.
    pub fn new(source: String, source_name: String) -> TextResult<Self> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);

        env.add_filter("tojson", filter_tojson);
        env.add_filter("strip", |s: &str| s.trim().to_owned());
        env.add_filter("lstrip", |s: &str| s.trim_start().to_owned());
        env.add_filter("rstrip", |s: &str| s.trim_end().to_owned());
        env.add_function("raise_exception", fn_raise_exception);
        env.add_function("strftime_now", fn_strftime_now);

        // Provide Python string helpers via unknown method callback or standard minijinja + helpers.
        env.set_unknown_method_callback(|_state, value, method, args| {
            python_method_shim(value, method, args)
        });

        env.add_template_owned(source_name.clone(), source)
            .map_err(|e| TextError::TemplateError(format!("{source_name}: compile error: {e}")))?;

        Ok(Self { source_name, env })
    }

    /// Renders this template with JSON `context` (e.g. `messages`, `tools`, `add_generation_prompt`).
    pub fn render(&self, context: &JsonValue) -> TextResult<TemplateOutput> {
        let tmpl = self
            .env
            .get_template(&self.source_name)
            .map_err(|e| TextError::TemplateError(e.to_string()))?;
        let rendered = tmpl
            .render(context)
            .map_err(|e| TextError::TemplateError(format!("{}: {e}", self.source_name)))?;
        let literal_spans = if rendered.is_empty() {
            Vec::new()
        } else {
            vec![ByteSpan {
                begin: 0,
                end: rendered.len(),
            }]
        };
        Ok(TemplateOutput {
            text: rendered,
            literal_spans,
        })
    }
}

fn filter_tojson(value: Value, kwargs: Kwargs) -> Result<String, MjError> {
    let indent: Option<usize> = kwargs.get("indent").ok().flatten();
    kwargs.assert_all_used()?;
    let json_val: JsonValue = serde_json::to_value(&value)
        .map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string()))?;
    match indent {
        Some(n) if n > 0 => {
            let spaces = vec![b' '; n];
            let fmt = serde_json::ser::PrettyFormatter::with_indent(&spaces);
            let mut buf = Vec::new();
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
            serde::Serialize::serialize(&json_val, &mut ser)
                .map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string()))?;
            String::from_utf8(buf)
                .map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string()))
        }
        _ => serde_json::to_string(&json_val)
            .map_err(|e| MjError::new(MjErrorKind::InvalidOperation, e.to_string())),
    }
}

fn fn_raise_exception(msg: String) -> Result<Value, MjError> {
    Err(MjError::new(MjErrorKind::InvalidOperation, msg))
}

fn fn_strftime_now(fmt: &str) -> Result<String, MjError> {
    // Minimal calendar formatting for "%Y-%m-%d" / "%d %b %Y" without external chrono dep.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let month_abbr = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ][(month - 1) as usize];
    let mut out = fmt.to_owned();
    out = out.replace("%Y", &format!("{year:04}"));
    out = out.replace("%m", &format!("{month:02}"));
    out = out.replace("%d", &format!("{day:02}"));
    out = out.replace("%b", month_abbr);
    Ok(out)
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    (y + i64::from(m <= 2), m, d)
}

fn python_method_shim(value: &Value, method: &str, args: &[Value]) -> Result<Value, MjError> {
    if let Some(s) = value.as_str() {
        return match method {
            "strip" => Ok(Value::from(match args.first().and_then(Value::as_str) {
                Some(chars) => s.trim_matches(|c| chars.contains(c)),
                None => s.trim(),
            })),
            "lstrip" => Ok(Value::from(match args.first().and_then(Value::as_str) {
                Some(chars) => s.trim_start_matches(|c| chars.contains(c)),
                None => s.trim_start(),
            })),
            "rstrip" => Ok(Value::from(match args.first().and_then(Value::as_str) {
                Some(chars) => s.trim_end_matches(|c| chars.contains(c)),
                None => s.trim_end(),
            })),
            "startswith" => {
                let p = args.first().and_then(Value::as_str).unwrap_or("");
                Ok(Value::from(s.starts_with(p)))
            }
            "endswith" => {
                let p = args.first().and_then(Value::as_str).unwrap_or("");
                Ok(Value::from(s.ends_with(p)))
            }
            "replace" => {
                let from = args.first().and_then(Value::as_str).unwrap_or("");
                let to = args.get(1).and_then(Value::as_str).unwrap_or("");
                Ok(Value::from(s.replace(from, to)))
            }
            "split" => {
                let items: Vec<String> = match args.first().and_then(Value::as_str) {
                    Some(sep) => s.split(sep).map(str::to_owned).collect(),
                    None => s.split_whitespace().map(str::to_owned).collect(),
                };
                Ok(Value::from(items))
            }
            "lower" => Ok(Value::from(s.to_lowercase())),
            "upper" => Ok(Value::from(s.to_uppercase())),
            _ => Err(MjError::new(
                MjErrorKind::UnknownMethod,
                format!("string has no method '{method}'"),
            )),
        };
    }

    if let Ok(map) = BTreeMap::<String, Value>::deserialize(value.clone()) {
        return match method {
            "get" => {
                let k = args.first().and_then(Value::as_str).unwrap_or("");
                let default = args.get(1).cloned().unwrap_or(Value::UNDEFINED);
                Ok(map.get(k).cloned().unwrap_or(default))
            }
            "items" => {
                let pairs: Vec<Value> = map
                    .into_iter()
                    .map(|(k, v)| Value::from(vec![Value::from(k), v]))
                    .collect();
                Ok(Value::from(pairs))
            }
            "keys" => {
                let keys: Vec<String> = map.into_keys().collect();
                Ok(Value::from(keys))
            }
            "values" => {
                let vals: Vec<Value> = map.into_values().collect();
                Ok(Value::from(vals))
            }
            _ => Err(MjError::new(
                MjErrorKind::UnknownMethod,
                format!("mapping has no method '{method}'"),
            )),
        };
    }

    Err(MjError::new(
        MjErrorKind::UnknownMethod,
        format!("object has no method '{method}'"),
    ))
}
