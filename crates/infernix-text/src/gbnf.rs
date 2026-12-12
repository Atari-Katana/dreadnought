//! Incremental Earley byte-level recognizer over parsed [`GbnfGrammar`] rules.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use crate::error::{TextError, TextResult};
use crate::gbnf_parse::{compile_alts, parse_gbnf_rules};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Atom {
    TerminalByte(u8),
    CharRange(Vec<(u8, u8)>, bool),
    NonTerminal(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct Production {
    pub lhs: usize,
    pub rhs: Vec<Atom>,
}

/// Compiled context-free GBNF grammar rooted at `root`.
#[derive(Debug, Clone)]
pub struct GbnfGrammar {
    pub(crate) root: usize,
    pub(crate) prods: Vec<Production>,
    pub(crate) by_lhs: Vec<Vec<usize>>,
}

impl GbnfGrammar {
    /// Parses a GBNF specification (starting from `root ::= ...`) and lowers groups/quantifiers.
    pub fn parse(src: &str) -> TextResult<Self> {
        let rules = parse_gbnf_rules(src)?;
        if !rules.contains_key("root") {
            return Err(TextError::GrammarError {
                pointer: None,
                message: "GBNF grammar missing 'root' rule".into(),
            });
        }
        let mut names = vec!["root".to_owned()];
        for k in rules.keys() {
            if k != "root" {
                names.push(k.clone());
            }
        }
        let mut name_map: BTreeMap<String, usize> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();
        let mut prods = Vec::new();
        for rname in names {
            let lhs = name_map[&rname];
            compile_alts(lhs, rules[&rname].clone(), &mut name_map, &mut prods)?;
        }
        let mut by_lhs = vec![Vec::new(); name_map.len()];
        for (idx, p) in prods.iter().enumerate() {
            by_lhs[p.lhs].push(idx);
        }
        Ok(Self {
            root: 0,
            prods,
            by_lhs,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EarleyItem {
    prod: usize,
    dot: usize,
    origin: usize,
}

#[derive(Debug, Clone)]
struct ChartSnapshot {
    items: Vec<EarleyItem>,
}

/// Incremental Earley byte-level recognizer over [`GbnfGrammar`].
#[derive(Debug, Clone)]
pub struct GbnfMatcher {
    grammar: Arc<GbnfGrammar>,
    charts: Vec<ChartSnapshot>,
    current: usize,
}

impl GbnfMatcher {
    /// Constructs a new matcher initialized at start state `0`.
    pub fn new(grammar: GbnfGrammar) -> Self {
        Self::from_arc(Arc::new(grammar))
    }

    /// Constructs a new matcher sharing an already-compiled grammar behind an `Arc`.
    pub fn from_arc(grammar: Arc<GbnfGrammar>) -> Self {
        let mut init = Vec::new();
        for &p in &grammar.by_lhs[grammar.root] {
            init.push(EarleyItem {
                prod: p,
                dot: 0,
                origin: 0,
            });
        }
        let mut matcher = Self {
            grammar,
            charts: vec![ChartSnapshot { items: Vec::new() }],
            current: 0,
        };
        matcher.charts[0].items = matcher.close_chart(0, init);
        matcher
    }

    /// Attempts to consume a single byte `b`, advancing state on success or returning `false`.
    pub fn accept_byte(&mut self, b: u8) -> bool {
        let next_pos = self.current + 1;
        let mut seed = Vec::new();
        for &item in &self.charts[self.current].items {
            let prod = &self.grammar.prods[item.prod];
            if item.dot < prod.rhs.len() && atom_matches(&prod.rhs[item.dot], b) {
                seed.push(EarleyItem {
                    prod: item.prod,
                    dot: item.dot + 1,
                    origin: item.origin,
                });
            }
        }
        if seed.is_empty() {
            return false;
        }
        let closed = self.close_chart(next_pos, seed);
        self.charts.push(ChartSnapshot { items: closed });
        self.current = next_pos;
        true
    }

    /// Atomically attempts to consume all bytes in `bytes`; rolls back completely on mismatch.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        let saved_len = self.charts.len();
        for &b in bytes {
            if !self.accept_byte(b) {
                self.charts.truncate(saved_len);
                self.current = saved_len - 1;
                return false;
            }
        }
        true
    }

    /// Returns a 256-entry lookup table indicating which next bytes can validly advance at `current`.
    pub fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut allowed = [false; 256];
        for &item in &self.charts[self.current].items {
            let prod = &self.grammar.prods[item.prod];
            if item.dot < prod.rhs.len() {
                match &prod.rhs[item.dot] {
                    Atom::TerminalByte(b) => allowed[*b as usize] = true,
                    Atom::CharRange(ranges, negated) => {
                        if *negated {
                            for b in 0u8..=255 {
                                let hit = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
                                if !hit {
                                    allowed[b as usize] = true;
                                }
                            }
                        } else {
                            for &(lo, hi) in ranges {
                                for b in lo..=hi {
                                    allowed[b as usize] = true;
                                }
                            }
                        }
                    }
                    Atom::NonTerminal(_) => {}
                }
            }
        }
        allowed
    }

    /// Probes whether `bytes` can validly extend the current recognizer state without committing.
    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if let Some(&first) = bytes.first() {
            let any_first = self.charts[self.current].items.iter().any(|&item| {
                let prod = &self.grammar.prods[item.prod];
                item.dot < prod.rhs.len() && atom_matches(&prod.rhs[item.dot], first)
            });
            if !any_first {
                return false;
            }
        }
        let mut cloned = self.clone();
        cloned.accept_bytes(bytes)
    }

    /// Probes whether `bytes` can validly extend using a precomputed `allowed_first_bytes` filter.
    pub fn can_accept_bytes_with_first(&self, bytes: &[u8], first_bytes: &[bool; 256]) -> bool {
        if let Some(&first) = bytes.first()
            && !first_bytes[first as usize]
        {
            return false;
        }
        let mut cloned = self.clone();
        cloned.accept_bytes(bytes)
    }

    /// Returns `true` if the bytes accepted so far form a complete valid sentence of `root`.
    pub fn is_complete(&self) -> bool {
        self.charts[self.current].items.iter().any(|item| {
            let prod = &self.grammar.prods[item.prod];
            prod.lhs == self.grammar.root && item.origin == 0 && item.dot == prod.rhs.len()
        })
    }

    /// Undoes the last `steps` accepted byte steps.
    pub fn rollback(&mut self, steps: usize) {
        let keep = self.charts.len().saturating_sub(steps).max(1);
        self.charts.truncate(keep);
        self.current = keep - 1;
    }

    fn close_chart(&self, pos: usize, mut work: Vec<EarleyItem>) -> Vec<EarleyItem> {
        let mut seen: HashSet<EarleyItem> = work.iter().copied().collect();
        let mut i = 0usize;
        while i < work.len() {
            let item = work[i];
            i += 1;
            let prod = &self.grammar.prods[item.prod];
            if item.dot < prod.rhs.len() {
                if let Atom::NonTerminal(nt) = prod.rhs[item.dot] {
                    for &np in &self.grammar.by_lhs[nt] {
                        let pred = EarleyItem {
                            prod: np,
                            dot: 0,
                            origin: pos,
                        };
                        if seen.insert(pred) {
                            work.push(pred);
                        }
                    }
                    for existing_idx in 0..work.len() {
                        let ex = work[existing_idx];
                        let ep = &self.grammar.prods[ex.prod];
                        if ex.origin == pos && ep.lhs == nt && ex.dot == ep.rhs.len() {
                            let adv = EarleyItem {
                                prod: item.prod,
                                dot: item.dot + 1,
                                origin: item.origin,
                            };
                            if seen.insert(adv) {
                                work.push(adv);
                            }
                        }
                    }
                }
            } else {
                let completed_nt = prod.lhs;
                if item.origin == pos {
                    let cur_len = work.len();
                    for widx in 0..cur_len {
                        let wait = work[widx];
                        let wp = &self.grammar.prods[wait.prod];
                        if wait.dot < wp.rhs.len()
                            && let Atom::NonTerminal(nt) = wp.rhs[wait.dot]
                            && nt == completed_nt
                        {
                            let adv = EarleyItem {
                                prod: wait.prod,
                                dot: wait.dot + 1,
                                origin: wait.origin,
                            };
                            if seen.insert(adv) {
                                work.push(adv);
                            }
                        }
                    }
                } else {
                    for &wait in &self.charts[item.origin].items {
                        let wp = &self.grammar.prods[wait.prod];
                        if wait.dot < wp.rhs.len()
                            && let Atom::NonTerminal(nt) = wp.rhs[wait.dot]
                            && nt == completed_nt
                        {
                            let adv = EarleyItem {
                                prod: wait.prod,
                                dot: wait.dot + 1,
                                origin: wait.origin,
                            };
                            if seen.insert(adv) {
                                work.push(adv);
                            }
                        }
                    }
                }
            }
        }
        work
    }
}

fn atom_matches(atom: &Atom, b: u8) -> bool {
    match atom {
        Atom::TerminalByte(t) => *t == b,
        Atom::CharRange(ranges, negated) => {
            let hit = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
            if *negated { !hit } else { hit }
        }
        Atom::NonTerminal(_) => false,
    }
}
