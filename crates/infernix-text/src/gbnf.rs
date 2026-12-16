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
    pub(crate) single_byte_nt: Vec<[bool; 256]>,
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
        let single_byte_nt = compute_single_byte_nt(name_map.len(), &prods);
        Ok(Self {
            root: 0,
            prods,
            by_lhs,
            single_byte_nt,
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
        let first_bytes = self.allowed_first_bytes();
        self.can_accept_bytes_with_first(bytes, &first_bytes)
    }

    /// Probes whether `bytes` can validly extend using a precomputed `allowed_first_bytes` filter.
    pub fn can_accept_bytes_with_first(&self, bytes: &[u8], first_bytes: &[bool; 256]) -> bool {
        let Some(&first) = bytes.first() else {
            return true;
        };
        if !first_bytes[first as usize] {
            return false;
        }
        if bytes.len() == 1 {
            return true;
        }
        let mut extra: Vec<Vec<EarleyItem>> = Vec::with_capacity(bytes.len());
        let Some(first_chart) = self.step_overlay(
            &extra,
            &self.charts[self.current].items,
            self.current + 1,
            first,
        ) else {
            return false;
        };
        extra.push(first_chart);
        self.can_continue_from_step1(&mut extra, &bytes[1..])
    }

    /// Fills a packed GPU vocab bitmask using single-byte self-loops, step-1 caching, and zero-clone Earley probing.
    pub fn fill_vocab_bitmask(
        &self,
        tok: &crate::tokenizer::Tokenizer,
        eos_tokens: &[i32],
        bitmask: &mut [u32],
        limit: usize,
    ) {
        let first_bytes = self.allowed_first_bytes();
        let repeats = self.active_repeat_byte_masks();
        let is_complete = self.is_complete();
        let mut step1: Vec<Option<Option<Vec<EarleyItem>>>> = vec![None; 256];
        let mut extra: Vec<Vec<EarleyItem>> = Vec::with_capacity(16);

        for id in 0..limit {
            let tid = id as i32;
            let allowed = if eos_tokens.contains(&tid) {
                is_complete
            } else if tok.is_special(tid) {
                false
            } else if let Some(bytes) = tok.token_bytes(tid)
                && let Some(&b0) = bytes.first()
            {
                if !first_bytes[b0 as usize] {
                    false
                } else if bytes.len() == 1
                    || repeats.iter().any(|m| bytes.iter().all(|&b| m[b as usize]))
                {
                    true
                } else {
                    let cached = step1[b0 as usize].get_or_insert_with(|| {
                        self.step_overlay(
                            &[],
                            &self.charts[self.current].items,
                            self.current + 1,
                            b0,
                        )
                    });
                    if let Some(chart1) = cached {
                        extra.clear();
                        extra.push(chart1.clone());
                        self.can_continue_from_step1(&mut extra, &bytes[1..])
                    } else {
                        false
                    }
                }
            } else {
                false
            };
            if allowed {
                bitmask[id >> 5] |= 1u32 << (id & 31);
            }
        }
    }

    fn can_continue_from_step1(&self, extra: &mut Vec<Vec<EarleyItem>>, tail: &[u8]) -> bool {
        for &b in tail {
            let next_pos = self.charts.len() + extra.len();
            let prev = extra.last().expect("step1 chart present");
            let Some(next_chart) = self.step_overlay(extra, prev, next_pos, b) else {
                return false;
            };
            extra.push(next_chart);
        }
        true
    }

    fn active_repeat_byte_masks(&self) -> Vec<[bool; 256]> {
        let mut masks = Vec::new();
        for &item in &self.charts[self.current].items {
            let p = &self.grammar.prods[item.prod];
            let inner_id = if item.dot == 1
                && p.rhs.len() == 2
                && p.rhs[0] == Atom::NonTerminal(p.lhs)
                && let Atom::NonTerminal(inner) = p.rhs[1]
            {
                Some(inner)
            } else if item.dot == 0
                && p.rhs.len() == 2
                && p.rhs[1] == Atom::NonTerminal(p.lhs)
                && let Atom::NonTerminal(inner) = p.rhs[0]
            {
                Some(inner)
            } else {
                None
            };
            if let Some(inner) = inner_id
                && let m = self.grammar.single_byte_nt[inner]
                && m.iter().any(|&v| v)
                && !masks.contains(&m)
            {
                masks.push(m);
            }
        }
        masks
    }

    fn step_overlay(
        &self,
        extra: &[Vec<EarleyItem>],
        cur_items: &[EarleyItem],
        next_pos: usize,
        b: u8,
    ) -> Option<Vec<EarleyItem>> {
        let mut seed = Vec::new();
        for &item in cur_items {
            let prod = &self.grammar.prods[item.prod];
            if item.dot < prod.rhs.len() && atom_matches(&prod.rhs[item.dot], b) {
                seed.push(EarleyItem {
                    prod: item.prod,
                    dot: item.dot + 1,
                    origin: item.origin,
                });
            }
        }
        (!seed.is_empty()).then(|| self.close_chart_with(extra, next_pos, seed))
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

    fn close_chart(&self, pos: usize, work: Vec<EarleyItem>) -> Vec<EarleyItem> {
        self.close_chart_with(&[], pos, work)
    }

    fn close_chart_with(
        &self,
        extra: &[Vec<EarleyItem>],
        pos: usize,
        mut work: Vec<EarleyItem>,
    ) -> Vec<EarleyItem> {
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
                    let origin_items: &[EarleyItem] = if item.origin < self.charts.len() {
                        &self.charts[item.origin].items
                    } else {
                        &extra[item.origin - self.charts.len()]
                    };
                    for &wait in origin_items {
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

fn compute_single_byte_nt(num_nt: usize, prods: &[Production]) -> Vec<[bool; 256]> {
    let mut table = vec![[false; 256]; num_nt];
    for p in prods {
        if p.rhs.len() == 1 {
            match &p.rhs[0] {
                Atom::TerminalByte(b) => table[p.lhs][*b as usize] = true,
                Atom::CharRange(ranges, neg) => {
                    for b in 0u8..=255 {
                        let hit = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
                        if if *neg { !hit } else { hit } {
                            table[p.lhs][b as usize] = true;
                        }
                    }
                }
                Atom::NonTerminal(_) => {}
            }
        }
    }
    loop {
        let mut changed = false;
        for p in prods {
            if p.rhs.len() == 1
                && let Atom::NonTerminal(child) = p.rhs[0]
            {
                let child_row = table[child];
                for b in 0..256 {
                    if child_row[b] && !table[p.lhs][b] {
                        table[p.lhs][b] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return table;
        }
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
