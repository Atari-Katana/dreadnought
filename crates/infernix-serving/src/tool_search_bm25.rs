//! Zero-allocation streaming BM25 deferred tool search and tokenizer helpers.

use std::fmt::Write;

use serde_json::Value;

use crate::tool_calls::sf;
use crate::tool_search::CompiledToolRegex;

pub(crate) fn for_each_bm25_token(text: &str, tok: &mut String, mut on_tok: impl FnMut(&str)) {
    let flush = |tok: &mut String, on_tok: &mut dyn FnMut(&str)| {
        if tok.is_empty() {
            return;
        }
        let b = tok.as_bytes();
        if b.len() > 3 && b[b.len() - 1] == b's' && b[b.len() - 2] != b's' {
            tok.pop();
        }
        on_tok(tok.as_str());
        tok.clear();
    };
    tok.clear();
    if text.is_ascii() {
        let mut prev_lower = false;
        for &b in text.as_bytes() {
            if !b.is_ascii_alphanumeric() {
                flush(tok, &mut on_tok);
                prev_lower = false;
                continue;
            }
            if !tok.is_empty() && prev_lower && b.is_ascii_uppercase() {
                flush(tok, &mut on_tok);
            }
            tok.push(b.to_ascii_lowercase() as char);
            prev_lower = b.is_ascii_lowercase();
        }
        flush(tok, &mut on_tok);
        return;
    }
    let mut prev = '\0';
    for c in text.chars() {
        if !c.is_alphanumeric() {
            flush(tok, &mut on_tok);
            prev = '\0';
            continue;
        }
        if !tok.is_empty() && prev.is_lowercase() && c.is_uppercase() {
            flush(tok, &mut on_tok);
        }
        for lc in c.to_lowercase() {
            tok.push(lc);
        }
        prev = c;
    }
    flush(tok, &mut on_tok);
}

/// Tokenizes identifiers and descriptions into normalized lowercase stemmed BM25 terms.
pub fn bm25_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut tok = String::new();
    for_each_bm25_token(text, &mut tok, |t| out.push(t.to_owned()));
    out
}

fn fill_rest_text(f: &Value, buf: &mut String) {
    buf.clear();
    buf.push_str(sf(f, "description"));
    for (k, v) in f
        .get("parameters")
        .or_else(|| f.get("input_schema"))
        .and_then(|s| s["properties"].as_object())
        .into_iter()
        .flatten()
    {
        let _ = write!(buf, " {k} {}", sf(v, "description"));
    }
}

/// Searches deferred tool definitions using either compiled regex or streaming BM25 ranking.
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
        let mut rest_buf = String::new();
        for (i, t) in deferred.iter().enumerate() {
            let f = t.get("function").unwrap_or(t);
            let sc = if rx.is_match(sf(f, "name"))? {
                2.0
            } else {
                fill_rest_text(f, &mut rest_buf);
                if rx.is_match(&rest_buf)? { 1.0 } else { 0.0 }
            };
            if sc > 0.0 {
                scored.push((i, sc));
            }
        }
    } else {
        let mut tok_buf = String::new();
        let mut qt: Vec<String> = Vec::new();
        for_each_bm25_token(query, &mut tok_buf, |t| {
            if !qt.iter().any(|q| q == t) {
                qt.push(t.to_owned());
            }
        });
        if qt.is_empty() {
            return Ok(Vec::new());
        }
        let qlen = qt.len();
        let ndocs = deferred.len();
        let mut name_tf = vec![0u32; ndocs * qlen];
        let mut rest_tf = vec![0u32; ndocs * qlen];
        let mut dls = vec![0usize; ndocs];
        let mut df = vec![0usize; qlen];
        let mut total_dl = 0usize;
        for (i, t) in deferred.iter().enumerate() {
            let f = t.get("function").unwrap_or(t);
            let base = i * qlen;
            let mut dl = 0usize;
            for_each_bm25_token(sf(f, "name"), &mut tok_buf, |tok| {
                dl += 1;
                if let Some(q_idx) = qt.iter().position(|q| q == tok) {
                    name_tf[base + q_idx] += 1;
                }
            });
            let mut scan_rest = |s: &str| {
                for_each_bm25_token(s, &mut tok_buf, |tok| {
                    dl += 1;
                    if let Some(q_idx) = qt.iter().position(|q| q == tok) {
                        rest_tf[base + q_idx] += 1;
                    }
                });
            };
            scan_rest(sf(f, "description"));
            for (k, v) in f
                .get("parameters")
                .or_else(|| f.get("input_schema"))
                .and_then(|s| s["properties"].as_object())
                .into_iter()
                .flatten()
            {
                scan_rest(k);
                scan_rest(sf(v, "description"));
            }
            dls[i] = dl;
            total_dl += dl;
            for q_idx in 0..qlen {
                if name_tf[base + q_idx] + rest_tf[base + q_idx] > 0 {
                    df[q_idx] += 1;
                }
            }
        }
        let n = ndocs as f64;
        let avgdl = (total_dl as f64 / n).max(1.0);
        let sv = &infernix_core::tuning::active_tuning().serving;
        let (k1, b, nb) = (sv.tool_bm25_k1, sv.tool_bm25_b, sv.tool_bm25_name_boost);
        let idfs: Vec<f64> = df
            .iter()
            .map(|&d| {
                ((n - d as f64 + 0.5) / (d as f64 + 0.5) + 1.0)
                    .ln()
                    .max(0.0)
            })
            .collect();
        for (i, &dl_u32) in dls.iter().enumerate() {
            let base = i * qlen;
            let dl = dl_u32 as f64;
            let mut sc = 0.0;
            for q_idx in 0..qlen {
                let tf = nb * f64::from(name_tf[base + q_idx]) + f64::from(rest_tf[base + q_idx]);
                if tf > 0.0 {
                    sc += idfs[q_idx] * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl));
                }
            }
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

/// Convenience wrapper over [`try_search_deferred_tools`] returning an empty list on error.
pub fn search_deferred_tools(
    deferred: &[Value],
    query: &str,
    is_regex: bool,
    limit: usize,
) -> Vec<Value> {
    try_search_deferred_tools(deferred, query, is_regex, limit).unwrap_or_default()
}

pub(crate) fn is_word(c: char, asc: bool) -> bool {
    if asc || c.is_ascii() {
        c.is_ascii_alphanumeric() || c == '_'
    } else {
        c.is_alphanumeric() || c == '_'
    }
}

#[derive(Clone, Default)]
pub(crate) struct CharClass {
    pub(crate) ranges: Vec<(char, char)>,
    pub(crate) cats: Vec<char>,
    pub(crate) neg: bool,
    pub(crate) fold: bool,
    pub(crate) asc: bool,
}

impl CharClass {
    fn has(&self, c: char) -> bool {
        let dig = if self.asc || c.is_ascii() {
            c.is_ascii_digit()
        } else {
            c.is_numeric()
        };
        self.ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi)
            || self.cats.iter().any(|&k| match k {
                'd' => dig,
                'D' => !dig,
                'w' => is_word(c, self.asc),
                'W' => !is_word(c, self.asc),
                's' => c.is_whitespace(),
                'S' => !c.is_whitespace(),
                _ => false,
            })
    }

    pub(crate) fn matches(&self, c: char) -> bool {
        let mut h = self.has(c);
        if !h && self.fold {
            h = c.to_lowercase().any(|x| self.has(x)) || c.to_uppercase().any(|x| self.has(x));
        }
        h != self.neg
    }
}
