//! Anthropic document extraction, sentence chunking, and citation resolution
//! (`char_location` / `content_block_location`) for assistant text blocks.

use serde_json::{Value, json};

pub const MAX_SENTENCE_CODE_POINTS: u64 = 1_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SentenceSpan {
    pub byte_begin: usize,
    pub byte_end: usize,
    pub point_begin: u64,
    pub point_end: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CitableFormat {
    Text,
    Content,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CitationChunk {
    pub text: String,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CitableSource {
    pub format: CitableFormat,
    pub document_index: usize,
    pub document_title: Option<String>,
    pub chunks: Vec<CitationChunk>,
}

#[derive(Debug, Clone, Default)]
pub struct CitationRegistry {
    pub sources: Vec<CitableSource>,
    global_chunks: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CitedTextBlock {
    pub text: String,
    pub citations: Vec<Value>,
}

fn blk(text: impl Into<String>, citations: Vec<Value>) -> CitedTextBlock {
    CitedTextBlock {
        text: text.into(),
        citations,
    }
}
fn is_term(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '。' | '！' | '？')
}

fn no_end(text: &str, mark: usize, full_stop: bool, next_ch: char) -> bool {
    if matches!(next_ch, '.' | '!' | '?') || (full_stop && next_ch.is_ascii_lowercase()) {
        return true;
    }
    if !full_stop {
        return false;
    }
    let w = text[..mark]
        .rsplit([' ', '\t', '\n', '\r'])
        .next()
        .unwrap_or("");
    let ab = [
        "fig", "eq", "no", "sec", "ch", "vol", "p", "pp", "ref", "tab",
    ];
    (next_ch.is_ascii_digit() && ab.iter().any(|&a| w.eq_ignore_ascii_case(a)))
        || (!w.is_empty() && w.chars().all(|c| c.is_ascii_digit() || c == '.') && !w.ends_with('.'))
}

pub fn split_sentences(text: &str) -> Vec<SentenceSpan> {
    if text.is_empty() {
        return Vec::new();
    }
    let (mut spans, mut bb, mut pb, mut cb, mut cp, mut content) = (Vec::new(), 0, 0, 0, 0, false);
    let adv = |mut b: usize, mut p: u64, pred: fn(char) -> bool| -> (usize, u64) {
        while b < text.len()
            && let Some(ch) = text[b..].chars().next()
            && pred(ch)
        {
            b += ch.len_utf8();
            p += 1;
        }
        (b, p)
    };
    while cb < text.len() {
        let ch = text[cb..].chars().next().unwrap();
        let mut flush: Option<(usize, u64)> = None;
        if is_term(ch) {
            let (full_stop, wide) = (ch == '.', !ch.is_ascii());
            let (ab, ap) = adv(cb + ch.len_utf8(), cp + 1, |c| {
                is_term(c) || matches!(c, '"' | '\'' | ')' | ']')
            });
            let (nb, np) = adv(ab, ap, char::is_whitespace);
            content = true;
            if (wide || nb == text.len() || nb > ab)
                && (wide
                    || nb == text.len()
                    || !no_end(text, cb, full_stop, text[nb..].chars().next().unwrap()))
            {
                flush = Some((nb, np));
            } else {
                (cb, cp) = (ab, ap);
            }
        } else if ch.is_whitespace() {
            let (nb, np) = adv(cb, cp, char::is_whitespace);
            if content
                && (text[cb..nb].bytes().filter(|&b| b == b'\n').count() >= 2
                    || cp - pb
                        >= infernix_core::tuning::active_tuning()
                            .serving
                            .citation_max_sentence_codepoints as u64)
            {
                flush = Some((nb, np));
            } else {
                (cb, cp) = (nb, np);
            }
        } else {
            content = true;
            cb += ch.len_utf8();
            cp += 1;
        }
        if let Some((nb, np)) = flush {
            spans.push(SentenceSpan {
                byte_begin: bb,
                byte_end: nb,
                point_begin: pb,
                point_end: np,
            });
            (bb, pb, cb, cp, content) = (nb, np, nb, np, false);
        }
    }
    if bb < text.len() {
        let sp = SentenceSpan {
            byte_begin: bb,
            byte_end: cb,
            point_begin: pb,
            point_end: cp,
        };
        if content || spans.is_empty() {
            spans.push(sp);
        } else if let Some(l) = spans.last_mut() {
            (l.byte_end, l.point_end) = (cb, cp);
        }
    }
    spans
}

impl CitationRegistry {
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }
    pub fn add_source(&mut self, source: CitableSource) -> usize {
        let pos = self.sources.len();
        (0..source.chunks.len()).for_each(|c| self.global_chunks.push((pos, c)));
        self.sources.push(source);
        pos
    }
    pub fn parse_id(&self, token: &str) -> Option<(usize, usize)> {
        let t = token.trim().trim_matches(['[', ']']);
        if let Some((s, c)) = t.split_once('.') {
            let (sp, ci) = (s.parse::<usize>().ok()?, c.parse::<usize>().ok()?);
            return (sp < self.sources.len() && ci < self.sources[sp].chunks.len())
                .then_some((sp, ci));
        }
        self.global_chunks.get(t.parse::<usize>().ok()?).copied()
    }
    pub fn build_citation_value(
        &self,
        ids: &[(usize, usize)],
        over: Option<(u64, u64, &str)>,
    ) -> Vec<Value> {
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for &(s, c) in ids {
            if s < self.sources.len() && c < self.sources[s].chunks.len() {
                if let Some(l) = runs.last_mut()
                    && l.0 == s
                    && l.2 + 1 == c
                {
                    l.2 = c;
                } else {
                    runs.push((s, c, c));
                }
            }
        }
        runs.into_iter().map(|(s, first, last)| {
            let src = &self.sources[s];
            let title = src.document_title.as_deref().map(|t| json!(t)).unwrap_or(Value::Null);
            let joined: String = src.chunks[first..=last].iter().map(|ch| ch.text.as_str()).collect();
            let (st, en, txt) = over.unwrap_or((src.chunks[first].start, src.chunks[last].end, joined.as_str()));
            let (ty, k1, k2, a, b) = if src.format == CitableFormat::Text {
                ("char_location", "start_char_index", "end_char_index", st, en)
            } else { ("content_block_location", "start_block_index", "end_block_index", src.chunks[first].start, src.chunks[last].end) };
            json!({"type": ty, "cited_text": txt, "document_index": src.document_index, "document_title": title, k1: a, k2: b})
        }).collect()
    }
}

pub fn extract_and_lower_documents(messages: &[Value]) -> (Vec<Value>, CitationRegistry) {
    let (mut reg, mut doc_idx, mut inst) = (CitationRegistry::default(), 0usize, false);
    let lowered = messages.iter().map(|msg| {
        let Some(parts) = msg["content"].as_array().filter(|ps| ps.iter().any(|p| p["type"] == "document")) else {
            return msg.clone();
        };
        let mut nm = msg.clone();
        nm["content"] = Value::Array(parts.iter().map(|p| {
            if p["type"] != "document" { p.clone() }
            else { json!({"type": "text", "text": lower_doc(p, &mut doc_idx, &mut reg, &mut inst)}) }
        }).collect());
        nm
    }).collect();
    (lowered, reg)
}

fn lower_doc(
    doc: &Value,
    doc_idx: &mut usize,
    reg: &mut CitationRegistry,
    inst: &mut bool,
) -> String {
    let idx = *doc_idx;
    *doc_idx += 1;
    let title = doc["title"].as_str().map(str::to_owned);
    let enabled = doc["citations"]["enabled"].as_bool().unwrap_or(false);
    let src = &doc["source"];
    let mut out = String::from("<document>\n");
    if let Some(t) = &title
        && !t.is_empty()
    {
        out.push_str(&format!("<title>{t}</title>\n"));
    }
    let (sp, mut chunks, mut fmt) = (reg.sources.len(), Vec::new(), CitableFormat::Text);
    let mut add = |text: &str, start, end| {
        chunks.push(CitationChunk {
            text: text.into(),
            start,
            end,
        })
    };
    if src["type"] == "content" {
        fmt = CitableFormat::Content;
        for (bi, b) in src["content"].as_array().into_iter().flatten().enumerate() {
            let t = b["text"].as_str().unwrap_or("");
            if bi > 0 {
                out.push_str("\n\n");
            }
            if enabled {
                out.push_str(&format!("[{sp}.{bi}] "));
            }
            out.push_str(t);
            add(t, bi as u64, (bi + 1) as u64);
        }
    } else {
        let t = src["data"]
            .as_str()
            .or_else(|| src["text"].as_str())
            .or_else(|| doc["text"].as_str())
            .unwrap_or("");
        if enabled {
            for (ci, s) in split_sentences(t).iter().enumerate() {
                let sl = &t[s.byte_begin..s.byte_end];
                out.push_str(&format!("[{sp}.{ci}] {sl}"));
                add(sl, s.point_begin, s.point_end);
            }
        } else {
            out.push_str(t);
        }
    }
    if enabled {
        reg.add_source(CitableSource {
            format: fmt,
            document_index: idx,
            document_title: title,
            chunks,
        });
    }
    out.push_str("\n</document>\n");
    if enabled && !*inst {
        out.push_str("When answering using the provided documents, wrap cited words in <cite ids=\"S.C\">...</cite> or annotate claims with [cite:N] referencing the bracketed passage IDs.\n");
        *inst = true;
    }
    out
}

pub fn apply_citations(text: &str, reg: &CitationRegistry) -> Vec<CitedTextBlock> {
    if text.is_empty() {
        return Vec::new();
    }
    if reg.is_empty() {
        return vec![blk(text, vec![])];
    }
    let b = parse_cite_tags(text, reg);
    match_excerpts(parse_inline_markers(b, reg), reg)
}

fn parse_ids(spec: &str, reg: &CitationRegistry) -> Vec<(usize, usize)> {
    spec.split([',', ' ', '\t'])
        .filter_map(|s| reg.parse_id(s))
        .fold(Vec::new(), |mut out, id| {
            if !out.contains(&id) {
                out.push(id);
            }
            out
        })
}

fn parse_cite_tags(text: &str, reg: &CitationRegistry) -> Vec<CitedTextBlock> {
    let (mut out, mut pos) = (Vec::new(), 0usize);
    while let Some(rel) = text[pos..].find("<cite") {
        let open_s = pos + rel;
        let Some(gt) = text[open_s..].find('>') else {
            break;
        };
        let open_e = open_s + gt + 1;
        let Some(cl) = text[open_e..].find("</cite>") else {
            break;
        };
        let (close_s, close_e) = (open_e + cl, open_e + cl + 7);
        let ids = text[open_s + 5..open_e - 1]
            .split("ids")
            .nth(1)
            .and_then(|r| r.trim_start().strip_prefix('='))
            .and_then(|r| r.trim_start().split(['"', '\'']).nth(1))
            .map(|s| parse_ids(s, reg))
            .unwrap_or_default();
        if open_s > pos {
            out.push(blk(&text[pos..open_s], vec![]));
        }
        if close_s > open_e {
            out.push(blk(
                &text[open_e..close_s],
                reg.build_citation_value(&ids, None),
            ));
        }
        pos = close_e;
    }
    if pos < text.len() {
        out.push(blk(&text[pos..], vec![]));
    }
    out
}

fn parse_inline_markers(
    blocks: Vec<CitedTextBlock>,
    reg: &CitationRegistry,
) -> Vec<CitedTextBlock> {
    let mut out = Vec::new();
    for b in blocks {
        if !b.citations.is_empty() {
            out.push(b);
            continue;
        }
        let (s, mut pos, mut span_s) = (&b.text, 0usize, 0usize);
        while let Some(rel) = s[pos..].find("[cite:") {
            let (ms, spec_s) = (pos + rel, pos + rel + 6);
            let Some(me_rel) = s[spec_s..].find(']') else {
                break;
            };
            let me = spec_s + me_rel + 1;
            let ids = parse_ids(&s[spec_s..spec_s + me_rel], reg);
            if ids.is_empty() {
                pos = me;
                continue;
            }
            let prefix = &s[span_s..ms];
            let split = prefix
                .rfind(['.', '!', '?', '\n'])
                .map(|i| i + 1)
                .unwrap_or(0);
            let (head, body) = prefix.split_at(split);
            if !head.is_empty() {
                out.push(blk(head, vec![]));
            }
            let trimmed = body.trim_end();
            let ct = if trimmed.is_empty() { body } else { trimmed };
            if !ct.is_empty() {
                out.push(blk(ct, reg.build_citation_value(&ids, None)));
            }
            if !trimmed.is_empty()
                && trimmed.len() < body.len()
                && me < s.len()
                && !s[me..].starts_with(['.', ',', ';', ':', '!', '?'])
            {
                out.push(blk(&body[trimmed.len()..], vec![]));
            }
            (span_s, pos) = (me, me);
        }
        if span_s < s.len() {
            out.push(blk(&s[span_s..], vec![]));
        }
    }
    out
}

fn match_excerpts(blocks: Vec<CitedTextBlock>, reg: &CitationRegistry) -> Vec<CitedTextBlock> {
    let mut out: Vec<CitedTextBlock> = Vec::new();
    let push = |out: &mut Vec<CitedTextBlock>, b: CitedTextBlock| {
        if b.text.is_empty() {
            return;
        }
        if b.citations.is_empty()
            && let Some(p) = out.last_mut()
            && p.citations.is_empty()
        {
            p.text.push_str(&b.text);
        } else {
            out.push(b);
        }
    };
    for b in blocks {
        if !b.citations.is_empty() {
            push(&mut out, b);
            continue;
        }
        let (text, mut cur) = (&b.text, 0usize);
        while cur < text.len() {
            let q = text[cur..].find('"').and_then(|qr| {
                let qs = cur + qr + 1;
                text[qs..]
                    .find('"')
                    .map(|qe| (qs, &text[qs..qs + qe]))
                    .filter(|x| x.1.len() >= 8)
            });
            let mut best: Option<(usize, usize, usize, u64, &str)> = None;
            for (si, src) in reg.sources.iter().enumerate() {
                for (ci, ch) in src.chunks.iter().enumerate() {
                    let nd = ch.text.trim();
                    let cand = if nd.len()
                        >= infernix_core::tuning::active_tuning()
                            .serving
                            .citation_min_direct_match_bytes
                    {
                        text[cur..].find(nd).map(|r| (cur + r, nd))
                    } else {
                        None
                    };
                    for (pos, m) in cand.into_iter().chain(q) {
                        if best.is_none_or(|b| pos < b.0)
                            && let Some(off) = ch.text.find(m)
                        {
                            best = Some((
                                pos,
                                si,
                                ci,
                                ch.start + ch.text[..off].chars().count() as u64,
                                m,
                            ));
                        }
                    }
                }
            }
            let Some((st, si, ci, c_st, m)) = best else {
                break;
            };
            let en = st + m.len();
            if st > cur {
                push(&mut out, blk(&text[cur..st], vec![]));
            }
            let c_en = c_st + m.chars().count() as u64;
            push(
                &mut out,
                blk(
                    &text[st..en],
                    reg.build_citation_value(&[(si, ci)], Some((c_st, c_en, m))),
                ),
            );
            cur = en;
        }
        if cur < text.len() {
            push(&mut out, blk(&text[cur..], vec![]));
        }
    }
    out
}

pub fn to_anthropic_content_blocks(blocks: &[CitedTextBlock]) -> Vec<Value> {
    blocks
        .iter()
        .map(|b| {
            if b.citations.is_empty() {
                json!({"type": "text", "text": b.text})
            } else {
                json!({"type": "text", "text": b.text, "citations": b.citations})
            }
        })
        .collect()
}
