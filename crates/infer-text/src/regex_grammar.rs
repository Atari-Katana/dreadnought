//! Regex-to-GBNF lowering helper for incremental byte-level prefix recognition.

use crate::error::{TextError, TextResult};

/// Lowers regular expressions into GBNF rules for incremental Earley prefix matching.
pub(crate) fn regex_to_gbnf(pattern: &str) -> TextResult<String> {
    let mut s = pattern.trim();
    if let Some(rest) = s.strip_prefix('^') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix('$') {
        s = rest;
    }
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let body = parse_re_alts(bytes, &mut pos)?;
    Ok(format!("root ::= {body}\n"))
}

fn parse_re_alts(bytes: &[u8], pos: &mut usize) -> TextResult<String> {
    let mut alts = vec![parse_re_seq(bytes, pos)?];
    while *pos < bytes.len() && bytes[*pos] == b'|' {
        *pos += 1;
        alts.push(parse_re_seq(bytes, pos)?);
    }
    Ok(alts.join(" | "))
}

fn parse_re_seq(bytes: &[u8], pos: &mut usize) -> TextResult<String> {
    let mut parts = Vec::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'|' || b == b')' {
            break;
        }
        let atom = match b {
            b'(' => {
                *pos += 1;
                if bytes[*pos..].starts_with(b"?:") {
                    *pos += 2;
                }
                let inner = parse_re_alts(bytes, pos)?;
                if *pos < bytes.len() && bytes[*pos] == b')' {
                    *pos += 1;
                }
                format!("( {inner} )")
            }
            b'[' => {
                let start = *pos;
                *pos += 1;
                while *pos < bytes.len() && bytes[*pos] != b']' {
                    if bytes[*pos] == b'\\' && *pos + 1 < bytes.len() {
                        *pos += 2;
                    } else {
                        *pos += 1;
                    }
                }
                if *pos < bytes.len() {
                    *pos += 1;
                }
                String::from_utf8_lossy(&bytes[start..*pos]).into_owned()
            }
            b'.' => {
                *pos += 1;
                "[^\\n\\r]".to_owned()
            }
            b'\\' => {
                *pos += 1;
                if *pos >= bytes.len() {
                    return Err(TextError::GrammarError {
                        pointer: None,
                        message: "trailing backslash in regex".into(),
                    });
                }
                let esc = bytes[*pos];
                *pos += 1;
                match esc {
                    b'd' => "[0-9]".to_owned(),
                    b'D' => "[^0-9]".to_owned(),
                    b'w' => "[0-9A-Za-z_]".to_owned(),
                    b's' => "[ \\t\\r\\n]".to_owned(),
                    b'n' => "\"\\n\"".to_owned(),
                    b'r' => "\"\\r\"".to_owned(),
                    b't' => "\"\\t\"".to_owned(),
                    c => format!("\"{}\"", c as char),
                }
            }
            _ => {
                let ch = std::str::from_utf8(&bytes[*pos..])
                    .ok()
                    .and_then(|st| st.chars().next())
                    .ok_or_else(|| TextError::GrammarError {
                        pointer: None,
                        message: "non-UTF8 regex byte".into(),
                    })?;
                *pos += ch.len_utf8();
                match ch {
                    '"' => "\"\\\"\"".into(),
                    c => format!("\"{c}\""),
                }
            }
        };
        if *pos < bytes.len() {
            match bytes[*pos] {
                b'*' | b'+' | b'?' => {
                    let q = bytes[*pos] as char;
                    *pos += 1;
                    parts.push(format!("{atom}{q}"));
                    continue;
                }
                b'{' => {
                    if let Some(end_rel) = bytes[*pos..].iter().position(|&c| c == b'}') {
                        let inner =
                            std::str::from_utf8(&bytes[*pos + 1..*pos + end_rel]).unwrap_or("");
                        *pos += end_rel + 1;
                        let expanded = expand_brace_repeat(&atom, inner);
                        parts.push(expanded);
                        continue;
                    }
                }
                _ => {}
            }
        }
        parts.push(atom);
    }
    Ok(parts.join(" "))
}

fn expand_brace_repeat(atom: &str, spec: &str) -> String {
    if let Some((min_s, max_s)) = spec.split_once(',') {
        let min = min_s.trim().parse::<usize>().unwrap_or(0);
        if max_s.trim().is_empty() {
            let mut seq = vec![atom.to_owned(); min];
            seq.push(format!("{atom}*"));
            return seq.join(" ");
        }
        let max = max_s.trim().parse::<usize>().unwrap_or(min);
        let mut seq = vec![atom.to_owned(); min];
        for _ in min..max {
            seq.push(format!("{atom}?"));
        }
        return seq.join(" ");
    }
    let exact = spec.trim().parse::<usize>().unwrap_or(1);
    vec![atom.to_owned(); exact].join(" ")
}
