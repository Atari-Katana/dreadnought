//! Bounded Thompson-NFA regular-expression engine for deferred tool search, plus search re-exports.

pub use crate::prompt_bridge::{
    DeferredToolPartition, SearchToolSpec, build_tool_search_result_block, partition_deferred_tools,
};
pub use crate::tool_calls::{bm25_tokens, search_deferred_tools, try_search_deferred_tools};
use crate::tool_search_bm25::{CharClass, is_word};

const F_FOLD: u8 = 1;
const F_DOT: u8 = 2;
const F_MULTI: u8 = 4;
const F_ASC: u8 = 8;

#[derive(Clone)]
enum Inst {
    Lit(char, bool),
    Any(bool),
    Class(usize),
    Assert(u8, bool),
    Split(usize, usize),
    Jump(usize),
    Match,
}

pub struct CompiledToolRegex {
    insts: Vec<Inst>,
    classes: Vec<CharClass>,
}

struct Rx {
    chars: Vec<char>,
    pos: usize,
    flags: u8,
    insts: Vec<Inst>,
    classes: Vec<CharClass>,
}

impl Rx {
    fn peek(&self, o: usize) -> Option<char> {
        self.chars.get(self.pos + o).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek(0)?;
        self.pos += 1;
        Some(c)
    }

    fn fl(&self, b: u8) -> bool {
        self.flags & b != 0
    }

    fn emit(&mut self, i: Inst) -> Result<usize, String> {
        let max_ops = infernix_core::tuning::active_tuning()
            .serving
            .tool_regex_max_nfa_ops;
        if self.insts.len() >= max_ops {
            return Err("regex instruction budget exceeded".into());
        }
        self.insts.push(i);
        Ok(self.insts.len() - 1)
    }

    fn patch_y(&mut self, sp: usize) {
        let end = self.insts.len();
        if let Inst::Split(_, y) = &mut self.insts[sp] {
            *y = end;
        }
    }

    fn parse(pat: &str) -> Result<CompiledToolRegex, String> {
        let mut p = Self {
            chars: pat.chars().collect(),
            pos: 0,
            flags: F_FOLD,
            insts: vec![Inst::Split(3, 1), Inst::Any(true), Inst::Jump(0)],
            classes: Vec::new(),
        };
        while p.peek(0) == Some('(') && p.peek(1) == Some('?') {
            let mut k = p.pos + 2;
            while p
                .chars
                .get(k)
                .is_some_and(|c| matches!(c, 'i' | 's' | 'm' | 'a' | 'u' | '-'))
            {
                k += 1;
            }
            if k == p.pos + 2 || p.chars.get(k) != Some(&')') {
                break;
            }
            let mut neg = false;
            for j in p.pos + 2..k {
                let bit = match p.chars[j] {
                    '-' => {
                        neg = true;
                        0
                    }
                    'i' => F_FOLD,
                    's' => F_DOT,
                    'm' => F_MULTI,
                    'a' | 'u' => F_ASC,
                    _ => 0,
                };
                if p.chars[j] == 'u' {
                    p.flags &= !F_ASC;
                } else if neg {
                    p.flags &= !bit;
                } else {
                    p.flags |= bit;
                }
            }
            p.pos = k + 1;
        }
        p.alt(0)?;
        if p.pos < p.chars.len() {
            return Err(format!("unexpected ')' at {}", p.pos));
        }
        p.emit(Inst::Match)?;
        Ok(CompiledToolRegex {
            insts: p.insts,
            classes: p.classes,
        })
    }

    fn alt(&mut self, d: usize) -> Result<(), String> {
        if d > 64 {
            return Err("regex nesting too deep".into());
        }
        let mut jumps = Vec::new();
        loop {
            let sp = self.emit(Inst::Split(self.insts.len() + 1, usize::MAX))?;
            while self.peek(0).is_some_and(|c| c != '|' && c != ')') {
                self.rep(d)?;
            }
            if self.peek(0) == Some('|') {
                self.pos += 1;
                jumps.push(self.emit(Inst::Jump(usize::MAX))?);
                self.patch_y(sp);
            } else {
                self.insts[sp] = Inst::Jump(sp + 1);
                break;
            }
        }
        let end = self.insts.len();
        for j in jumps {
            self.insts[j] = Inst::Jump(end);
        }
        Ok(())
    }

    fn rep(&mut self, d: usize) -> Result<(), String> {
        let start = self.insts.len();
        self.atom(d)?;
        loop {
            let (min, max) = match self.peek(0) {
                Some('*') => {
                    self.pos += 1;
                    (0, None)
                }
                Some('+') => {
                    self.pos += 1;
                    (1, None)
                }
                Some('?') => {
                    self.pos += 1;
                    (0, Some(1))
                }
                Some('{') => match self.brace()? {
                    Some(b) => b,
                    None => break,
                },
                _ => break,
            };
            if matches!(self.peek(0), Some('?' | '+')) {
                self.pos += 1;
            }
            if min > 64 || max.is_some_and(|m| m > 64 || m < min) {
                return Err("invalid quantifier".into());
            }
            let saved = self.insts.split_off(start);
            let copy = |p: &mut Self| -> Result<(), String> {
                let base = p.insts.len();
                let mp = |t: usize| {
                    if t == usize::MAX {
                        usize::MAX
                    } else {
                        t - start + base
                    }
                };
                for ins in &saved {
                    p.emit(match ins {
                        Inst::Split(x, y) => Inst::Split(mp(*x), mp(*y)),
                        Inst::Jump(t) => Inst::Jump(mp(*t)),
                        o => o.clone(),
                    })?;
                }
                Ok(())
            };
            for _ in 0..min {
                copy(self)?;
            }
            if max.is_none() && min > 0 {
                let sp = self.emit(Inst::Split(start, usize::MAX))?;
                self.patch_y(sp);
            } else {
                for _ in min..max.unwrap_or(min + 1) {
                    let sp = self.emit(Inst::Split(self.insts.len() + 1, usize::MAX))?;
                    copy(self)?;
                    if max.is_none() {
                        self.emit(Inst::Jump(sp))?;
                    }
                    self.patch_y(sp);
                }
            }
        }
        Ok(())
    }

    fn brace(&mut self) -> Result<Option<(usize, Option<usize>)>, String> {
        let save = self.pos;
        self.pos += 1;
        let num = |p: &mut Self| {
            let s = p.pos;
            while p.peek(0).is_some_and(|c| c.is_ascii_digit()) {
                p.pos += 1;
            }
            (p.pos > s)
                .then(|| p.chars[s..p.pos].iter().collect::<String>().parse().ok())
                .flatten()
        };
        let Some(min) = num(self) else {
            self.pos = save;
            return Ok(None);
        };
        let max = if self.peek(0) == Some(',') {
            self.pos += 1;
            if self.peek(0) == Some('}') {
                None
            } else {
                Some(num(self).ok_or("bad {}")?)
            }
        } else {
            Some(min)
        };
        if self.next() != Some('}') {
            self.pos = save;
            return Ok(None);
        }
        Ok(Some((min, max)))
    }

    fn esc(&mut self) -> Result<char, String> {
        Ok(match self.next().ok_or("trailing '\\'")? {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            x => x,
        })
    }

    fn atom(&mut self, d: usize) -> Result<(), String> {
        let asc = self.fl(F_ASC);
        match self.next().ok_or("unexpected end")? {
            '(' => {
                if self.peek(0) == Some('?') {
                    self.pos += 1;
                    if self.next() != Some(':') {
                        return Err("unsupported (?...)".into());
                    }
                }
                self.alt(d + 1)?;
                if self.next() != Some(')') {
                    return Err("unclosed '('".into());
                }
                Ok(())
            }
            '[' => self.char_class(),
            '.' => self.emit(Inst::Any(self.fl(F_DOT))).map(|_| ()),
            '^' => self
                .emit(Inst::Assert(
                    if self.fl(F_MULTI) { b'L' } else { b'^' },
                    asc,
                ))
                .map(|_| ()),
            '$' => self
                .emit(Inst::Assert(
                    if self.fl(F_MULTI) { b'E' } else { b'$' },
                    asc,
                ))
                .map(|_| ()),
            '\\' => match self.esc()? {
                c @ ('d' | 'D' | 'w' | 'W' | 's' | 'S') => {
                    self.classes.push(CharClass {
                        cats: vec![c],
                        asc,
                        ..CharClass::default()
                    });
                    self.emit(Inst::Class(self.classes.len() - 1)).map(|_| ())
                }
                c @ ('A' | 'Z' | 'b' | 'B') => self.emit(Inst::Assert(c as u8, asc)).map(|_| ()),
                lit => self.emit(Inst::Lit(lit, self.fl(F_FOLD))).map(|_| ()),
            },
            c @ ('*' | '+' | '?') => Err(format!("nothing to repeat before '{c}'")),
            c => self.emit(Inst::Lit(c, self.fl(F_FOLD))).map(|_| ()),
        }
    }

    fn char_class(&mut self) -> Result<(), String> {
        let mut cc = CharClass {
            fold: self.fl(F_FOLD),
            asc: self.fl(F_ASC),
            ..CharClass::default()
        };
        if self.peek(0) == Some('^') {
            cc.neg = true;
            self.pos += 1;
        }
        let mut first = true;
        loop {
            let c = self.next().ok_or("unterminated '['")?;
            if c == ']' && !first {
                break;
            }
            first = false;
            let lo = if c == '\\' {
                let e = self.esc()?;
                if matches!(e, 'd' | 'D' | 'w' | 'W' | 's' | 'S') {
                    cc.cats.push(e);
                    continue;
                }
                e
            } else {
                c
            };
            if self.peek(0) == Some('-') && !matches!(self.peek(1), Some(']') | None) {
                self.pos += 1;
                let hc = self.next().ok_or("unterminated '['")?;
                let hi = if hc == '\\' { self.esc()? } else { hc };
                if hi < lo {
                    return Err("reversed range".into());
                }
                cc.ranges.push((lo, hi));
            } else {
                cc.ranges.push((lo, lo));
            }
        }
        self.classes.push(cc);
        self.emit(Inst::Class(self.classes.len() - 1)).map(|_| ())
    }
}

impl CompiledToolRegex {
    pub fn compile(pat: &str) -> Result<Self, String> {
        Rx::parse(pat)
    }

    pub fn is_match(&self, text: &str) -> Result<bool, String> {
        let max_steps = infernix_core::tuning::active_tuning()
            .serving
            .tool_regex_max_steps;
        let (mut cur, mut next, mut steps, mut seen, mut stk) = (
            Vec::new(),
            Vec::new(),
            0usize,
            vec![false; self.insts.len()],
            Vec::with_capacity(16),
        );
        let add = |pc: usize,
                   pos: usize,
                   len: usize,
                   at: &dyn Fn(usize) -> char,
                   dst: &mut Vec<usize>,
                   seen: &mut Vec<bool>,
                   stk: &mut Vec<usize>|
         -> bool {
            stk.clear();
            stk.push(pc);
            while let Some(i) = stk.pop() {
                if seen[i] {
                    continue;
                }
                seen[i] = true;
                match &self.insts[i] {
                    Inst::Match => return true,
                    Inst::Jump(t) => stk.push(*t),
                    Inst::Split(x, y) => {
                        stk.push(*y);
                        stk.push(*x);
                    }
                    Inst::Assert(a, asc) => {
                        let ok = match a {
                            b'^' | b'A' => pos == 0,
                            b'L' => pos == 0 || at(pos - 1) == '\n',
                            b'Z' => pos == len,
                            b'$' => pos == len || (pos + 1 == len && at(pos) == '\n'),
                            b'E' => pos == len || at(pos) == '\n',
                            b'b' | b'B' => {
                                ((pos > 0 && is_word(at(pos - 1), *asc))
                                    != (pos < len && is_word(at(pos), *asc)))
                                    == (*a == b'b')
                            }
                            _ => false,
                        };
                        if ok {
                            stk.push(i + 1);
                        }
                    }
                    _ => dst.push(i),
                }
            }
            false
        };
        let bytes = text.as_bytes();
        let chars_owned = if text.is_ascii() {
            Vec::new()
        } else {
            text.chars().collect()
        };
        let len = if chars_owned.is_empty() {
            bytes.len()
        } else {
            chars_owned.len()
        };
        let at_fn = |p: usize| {
            if chars_owned.is_empty() {
                bytes[p] as char
            } else {
                chars_owned[p]
            }
        };
        if add(0, 0, len, &at_fn, &mut cur, &mut seen, &mut stk) {
            return Ok(true);
        }
        for pos in 0..len {
            let ch = at_fn(pos);
            next.clear();
            seen.fill(false);
            steps += cur.len();
            if steps > max_steps {
                return Err("regex step budget exceeded".into());
            }
            for &pc in &cur {
                let hit = match &self.insts[pc] {
                    Inst::Lit(lit, fold) => {
                        *lit == ch
                            || (*fold
                                && if ch.is_ascii() && lit.is_ascii() {
                                    ch.eq_ignore_ascii_case(lit)
                                } else {
                                    ch.to_lowercase().eq(lit.to_lowercase())
                                })
                    }
                    Inst::Any(dot) => *dot || ch != '\n',
                    Inst::Class(k) => self.classes[*k].matches(ch),
                    _ => false,
                };
                if hit && add(pc + 1, pos + 1, len, &at_fn, &mut next, &mut seen, &mut stk) {
                    return Ok(true);
                }
            }
            std::mem::swap(&mut cur, &mut next);
            if cur.is_empty() {
                break;
            }
        }
        Ok(false)
    }
}
