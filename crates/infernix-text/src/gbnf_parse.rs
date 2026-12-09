//! GBNF AST parser and context-free grammar lowering into flat productions.

use std::collections::BTreeMap;

use crate::error::{TextError, TextResult};
use crate::gbnf::{Atom, Production};

#[derive(Debug, Clone)]
pub(crate) enum AstItem {
    Literal(Vec<u8>),
    CharClass(Vec<(u8, u8)>, bool),
    RuleRef(String),
    Group(Vec<Vec<AstItem>>),
    Repeat(Box<AstItem>, bool, bool),
}

pub(crate) fn parse_gbnf_rules(src: &str) -> TextResult<BTreeMap<String, Vec<Vec<AstItem>>>> {
    let mut parser = Parser {
        bytes: src.as_bytes(),
        pos: 0,
    };
    parser.parse_file()
}

pub(crate) fn compile_alts(
    lhs: usize,
    alts: Vec<Vec<AstItem>>,
    name_map: &mut BTreeMap<String, usize>,
    prods: &mut Vec<Production>,
) -> TextResult<()> {
    for alt in alts {
        let mut rhs = Vec::new();
        for item in alt {
            lower_item(item, name_map, prods, &mut rhs)?;
        }
        prods.push(Production { lhs, rhs });
    }
    Ok(())
}

fn alloc_aux(name_map: &mut BTreeMap<String, usize>) -> usize {
    let idx = name_map.len();
    name_map.insert(format!("__aux_{idx}"), idx);
    idx
}

fn lower_item(
    item: AstItem,
    name_map: &mut BTreeMap<String, usize>,
    prods: &mut Vec<Production>,
    out_rhs: &mut Vec<Atom>,
) -> TextResult<()> {
    match item {
        AstItem::Literal(bytes) => {
            for b in bytes {
                out_rhs.push(Atom::TerminalByte(b));
            }
        }
        AstItem::CharClass(ranges, neg) => out_rhs.push(Atom::CharRange(ranges, neg)),
        AstItem::RuleRef(name) => {
            let &nt = name_map.get(&name).ok_or_else(|| TextError::GrammarError {
                pointer: None,
                message: format!("undefined GBNF rule '{name}'"),
            })?;
            out_rhs.push(Atom::NonTerminal(nt));
        }
        AstItem::Group(alts) => {
            let grp = alloc_aux(name_map);
            compile_alts(grp, alts, name_map, prods)?;
            out_rhs.push(Atom::NonTerminal(grp));
        }
        AstItem::Repeat(inner, can_zero, can_multi) => {
            let rep = alloc_aux(name_map);
            let inner_id = alloc_aux(name_map);
            let mut inner_rhs = Vec::new();
            lower_item(*inner, name_map, prods, &mut inner_rhs)?;
            prods.push(Production {
                lhs: inner_id,
                rhs: inner_rhs,
            });
            if can_multi {
                prods.push(Production {
                    lhs: rep,
                    rhs: vec![Atom::NonTerminal(rep), Atom::NonTerminal(inner_id)],
                });
            }
            if !can_zero {
                prods.push(Production {
                    lhs: rep,
                    rhs: vec![Atom::NonTerminal(inner_id)],
                });
            } else {
                prods.push(Production {
                    lhs: rep,
                    rhs: vec![],
                });
                if !can_multi {
                    prods.push(Production {
                        lhs: rep,
                        rhs: vec![Atom::NonTerminal(inner_id)],
                    });
                }
            }
            out_rhs.push(Atom::NonTerminal(rep));
        }
    }
    Ok(())
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self, stop_newline: bool) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'#' {
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else if b == b' ' || b == b'\t' || b == b'\r' || (!stop_newline && b == b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_file(&mut self) -> TextResult<BTreeMap<String, Vec<Vec<AstItem>>>> {
        let mut rules: BTreeMap<String, Vec<Vec<AstItem>>> = BTreeMap::new();
        loop {
            self.skip_ws(false);
            if self.pos >= self.bytes.len() {
                break;
            }
            let name = self.parse_ident()?;
            self.skip_ws(true);
            if !self.bytes[self.pos..].starts_with(b"::=") {
                return Err(TextError::GrammarError {
                    pointer: None,
                    message: format!("expected '::=' after rule '{name}'"),
                });
            }
            self.pos += 3;
            let alts = self.parse_alts(false)?;
            rules.entry(name).or_default().extend(alts);
        }
        Ok(rules)
    }

    fn parse_ident(&mut self) -> TextResult<String> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(TextError::GrammarError {
                pointer: None,
                message: format!("unexpected char at byte {}", self.pos),
            });
        }
        Ok(String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned())
    }

    fn parse_alts(&mut self, in_paren: bool) -> TextResult<Vec<Vec<AstItem>>> {
        let mut alts = Vec::new();
        loop {
            let seq = self.parse_seq(in_paren)?;
            alts.push(seq);
            self.skip_ws(!in_paren);
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'|' {
                self.pos += 1;
                continue;
            }
            if in_paren && self.pos < self.bytes.len() && self.bytes[self.pos] == b')' {
                self.pos += 1;
            }
            break;
        }
        Ok(alts)
    }

    fn parse_seq(&mut self, in_paren: bool) -> TextResult<Vec<AstItem>> {
        let mut seq = Vec::new();
        loop {
            self.skip_ws(!in_paren);
            if self.pos >= self.bytes.len() {
                break;
            }
            let b = self.bytes[self.pos];
            if b == b'\n' || b == b'|' || (in_paren && b == b')') {
                break;
            }
            let atom = match b {
                b'"' => AstItem::Literal(self.parse_string()?),
                b'[' => self.parse_char_class()?,
                b'(' => {
                    self.pos += 1;
                    AstItem::Group(self.parse_alts(true)?)
                }
                _ => AstItem::RuleRef(self.parse_ident()?),
            };
            self.skip_ws(!in_paren);
            let wrapped = if self.pos < self.bytes.len() {
                match self.bytes[self.pos] {
                    b'?' => {
                        self.pos += 1;
                        AstItem::Repeat(Box::new(atom), true, false)
                    }
                    b'*' => {
                        self.pos += 1;
                        AstItem::Repeat(Box::new(atom), true, true)
                    }
                    b'+' => {
                        self.pos += 1;
                        AstItem::Repeat(Box::new(atom), false, true)
                    }
                    _ => atom,
                }
            } else {
                atom
            };
            seq.push(wrapped);
        }
        Ok(seq)
    }

    fn parse_escape(&mut self) -> TextResult<u8> {
        if self.pos >= self.bytes.len() {
            return Err(TextError::GrammarError {
                pointer: None,
                message: "unterminated escape in GBNF".into(),
            });
        }
        let esc = self.bytes[self.pos];
        self.pos += 1;
        Ok(match esc {
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'"' => b'"',
            b'\\' => b'\\',
            b'x' => {
                if self.pos + 2 > self.bytes.len() {
                    return Err(TextError::GrammarError {
                        pointer: None,
                        message: "truncated \\xHH escape".into(),
                    });
                }
                let hex =
                    std::str::from_utf8(&self.bytes[self.pos..self.pos + 2]).map_err(|_| {
                        TextError::GrammarError {
                            pointer: None,
                            message: "non-UTF8 \\xHH escape".into(),
                        }
                    })?;
                self.pos += 2;
                u8::from_str_radix(hex, 16).map_err(|_| TextError::GrammarError {
                    pointer: None,
                    message: format!("invalid \\xHH '{hex}'"),
                })?
            }
            other => other,
        })
    }

    fn parse_string(&mut self) -> TextResult<Vec<u8>> {
        self.pos += 1;
        let mut out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                out.push(self.parse_escape()?);
            } else {
                out.push(b);
            }
        }
        Err(TextError::GrammarError {
            pointer: None,
            message: "unterminated GBNF string".into(),
        })
    }

    fn parse_char_class(&mut self) -> TextResult<AstItem> {
        self.pos += 1;
        let neg = if self.pos < self.bytes.len() && self.bytes[self.pos] == b'^' {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b']' {
                return Ok(AstItem::CharClass(ranges, neg));
            }
            let lo = if b == b'\\' { self.parse_escape()? } else { b };
            if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'-'
                && self.bytes[self.pos + 1] != b']'
            {
                self.pos += 1;
                let nb = self.bytes[self.pos];
                self.pos += 1;
                let hi = if nb == b'\\' {
                    self.parse_escape()?
                } else {
                    nb
                };
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Err(TextError::GrammarError {
            pointer: None,
            message: "unterminated GBNF char class".into(),
        })
    }
}
