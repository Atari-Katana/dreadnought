use crate::fsm::{CompressedFsm, FsmState, VocabBitmask};
use ahash::{AHashMap, AHashSet};
use dreadnought_core::TokenizerCodec;
use serde_json::{Map, Value};
use smallvec::SmallVec;
use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SchemaCompileError {
    #[error("JSON Schema root must be a JSON object")]
    InvalidRoot,
    #[error("Unsupported or missing schema `type`: {0}")]
    UnsupportedType(String),
    #[error("Object schema must declare a non-empty `properties` map")]
    EmptyObjectProperties,
    #[error("Enum array must contain at least one literal value")]
    EmptyEnum,
    #[error("Compiled DFA exceeded safety state limit ({0} states)")]
    StateLimitExceeded(usize),
    #[error("Tokenizer vocabulary cannot reach any terminal JSON state")]
    UnreachableTerminalState,
}

const MAX_DFA_STATES: usize = 8_192;

// ============================================================================
// Phase 1: Thompson Byte-NFA Builder for JSON Schema AST
// ============================================================================

#[derive(Clone, Default)]
struct NfaNode {
    byte_edges: Vec<(u8, u32)>,
    epsilons: SmallVec<[u32; 4]>,
}

struct ByteNfa {
    nodes: Vec<NfaNode>,
}

impl ByteNfa {
    fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(256),
        }
    }

    fn state(&mut self) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(NfaNode::default());
        id
    }

    #[inline]
    fn on_byte(&mut self, from: u32, b: u8, to: u32) {
        self.nodes[from as usize].byte_edges.push((b, to));
    }

    #[inline]
    fn on_eps(&mut self, from: u32, to: u32) {
        if !self.nodes[from as usize].epsilons.contains(&to) {
            self.nodes[from as usize].epsilons.push(to);
        }
    }

    fn emit_bytes(&mut self, mut curr: u32, bytes: &[u8]) -> u32 {
        for &b in bytes {
            let next = self.state();
            self.on_byte(curr, b, next);
            curr = next;
        }
        curr
    }

    fn compile_schema(
        &mut self,
        schema: &Value,
        entry: u32,
        exit: u32,
    ) -> Result<(), SchemaCompileError> {
        let obj = schema.as_object().ok_or(SchemaCompileError::InvalidRoot)?;

        // 1. `"const"` exact literal
        if let Some(val) = obj.get("const") {
            let s = serde_json::to_string(val).unwrap();
            let end = self.emit_bytes(entry, s.as_bytes());
            self.on_eps(end, exit);
            return Ok(());
        }

        // 2. `"enum"` finite set of literals
        if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
            if arr.is_empty() {
                return Err(SchemaCompileError::EmptyEnum);
            }
            for item in arr {
                let s = serde_json::to_string(item).unwrap();
                let end = self.emit_bytes(entry, s.as_bytes());
                self.on_eps(end, exit);
            }
            return Ok(());
        }

        let ty = obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| SchemaCompileError::UnsupportedType("<missing>".into()))?;

        match ty {
            "boolean" => {
                let t_end = self.emit_bytes(entry, b"true");
                self.on_eps(t_end, exit);
                let f_end = self.emit_bytes(entry, b"false");
                self.on_eps(f_end, exit);
                Ok(())
            }
            "null" => {
                let n_end = self.emit_bytes(entry, b"null");
                self.on_eps(n_end, exit);
                Ok(())
            }
            "string" => {
                let body = self.state();
                let esc = self.state();
                self.on_byte(entry, b'"', body);
                self.on_byte(body, b'"', exit);
                self.on_byte(body, b'\\', esc);
                for b in 0x20u8..=0xF4u8 {
                    if b != b'"' && b != b'\\' && b != 0x7F {
                        self.on_byte(body, b, body);
                    }
                }
                for &e in b"\"\\/bfnrt" {
                    self.on_byte(esc, e, body);
                }
                Ok(())
            }
            "integer" => {
                self.compile_int_core(entry, exit);
                Ok(())
            }
            "number" => {
                let int_end = self.state();
                self.compile_int_core(entry, int_end);
                self.on_eps(int_end, exit);
                let frac_first = self.state();
                let frac_loop = self.state();
                self.on_byte(int_end, b'.', frac_first);
                for d in b'0'..=b'9' {
                    self.on_byte(frac_first, d, frac_loop);
                    self.on_byte(frac_loop, d, frac_loop);
                }
                self.on_eps(frac_loop, exit);
                Ok(())
            }
            "array" => {
                let item_schema = obj.get("items").ok_or_else(|| {
                    SchemaCompileError::UnsupportedType("array missing `items`".into())
                })?;
                let after_open = self.state();
                self.on_byte(entry, b'[', after_open);
                // Empty array `[]`
                self.on_byte(after_open, b']', exit);
                // Non-empty `[item (, item)*]`
                let elem_entry = self.state();
                let elem_exit = self.state();
                self.on_eps(after_open, elem_entry);
                self.compile_schema(item_schema, elem_entry, elem_exit)?;
                self.on_byte(elem_exit, b',', elem_entry);
                self.on_byte(elem_exit, b']', exit);
                Ok(())
            }
            "object" => self.compile_object(obj, entry, exit),
            other => Err(SchemaCompileError::UnsupportedType(other.to_string())),
        }
    }

    fn compile_int_core(&mut self, entry: u32, exit: u32) {
        let sign_done = self.state();
        self.on_eps(entry, sign_done);
        self.on_byte(entry, b'-', sign_done);
        // Either single `0` or `[1-9][0-9]*`
        self.on_byte(sign_done, b'0', exit);
        let digits = self.state();
        for d in b'1'..=b'9' {
            self.on_byte(sign_done, d, digits);
        }
        for d in b'0'..=b'9' {
            self.on_byte(digits, d, digits);
        }
        self.on_eps(digits, exit);
    }

    fn compile_object(
        &mut self,
        obj: &Map<String, Value>,
        entry: u32,
        exit: u32,
    ) -> Result<(), SchemaCompileError> {
        let props = obj
            .get("properties")
            .and_then(Value::as_object)
            .ok_or(SchemaCompileError::EmptyObjectProperties)?;
        if props.is_empty() {
            return Err(SchemaCompileError::EmptyObjectProperties);
        }
        let required_set: AHashSet<&str> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();

        let fields: Vec<(&String, &Value, bool)> = props
            .iter()
            .map(|(k, v)| {
                let is_req = if obj.contains_key("required") {
                    required_set.contains(k.as_str())
                } else {
                    true
                };
                (k, v, is_req)
            })
            .collect();

        let after_lbrace = self.state();
        self.on_byte(entry, b'{', after_lbrace);
        let mut empty_track: Option<u32> = Some(after_lbrace);
        let mut nonempty_track: Option<u32> = None;

        for (key, prop_schema, is_required) in fields {
            let key_prefix = format!("\"{}\":", escape_json_key(key));
            let comma_key_prefix = format!(",\"{}\":", escape_json_key(key));
            let next_nonempty = self.state();
            let val_entry = self.state();

            if let Some(et) = empty_track {
                let k_end = self.emit_bytes(et, key_prefix.as_bytes());
                self.on_eps(k_end, val_entry);
            }
            if let Some(nt) = nonempty_track {
                let ck_end = self.emit_bytes(nt, comma_key_prefix.as_bytes());
                self.on_eps(ck_end, val_entry);
            }
            self.compile_schema(prop_schema, val_entry, next_nonempty)?;

            if is_required {
                empty_track = None;
                nonempty_track = Some(next_nonempty);
            } else {
                if let Some(prev_nt) = nonempty_track {
                    self.on_eps(prev_nt, next_nonempty);
                }
                nonempty_track = Some(next_nonempty);
            }
        }

        if let Some(et) = empty_track {
            self.on_byte(et, b'}', exit);
        }
        if let Some(nt) = nonempty_track {
            self.on_byte(nt, b'}', exit);
        }
        Ok(())
    }
}

fn escape_json_key(raw: &str) -> String {
    let quoted = serde_json::to_string(raw).unwrap();
    quoted[1..quoted.len() - 1].to_string()
}

// ============================================================================
// Phase 2: Powerset Epsilon-Closure Determinizer (`ByteNfa` -> `ByteDfa`)
// ============================================================================

#[derive(Clone, Debug)]
struct DfaState {
    edges: [u32; 256],
    edge_count: u16,
    only_byte: u8,
    is_terminal: bool,
}

impl DfaState {
    #[inline]
    fn new(is_terminal: bool) -> Self {
        Self {
            edges: [u32::MAX; 256],
            edge_count: 0,
            only_byte: 0,
            is_terminal,
        }
    }

    #[inline]
    fn set_edge(&mut self, byte: u8, target: u32) {
        if self.edges[byte as usize] == u32::MAX {
            self.edge_count += 1;
            self.only_byte = byte;
        }
        self.edges[byte as usize] = target;
    }

    #[inline]
    fn single_edge(&self) -> Option<(u8, u32)> {
        if self.edge_count == 1 {
            Some((self.only_byte, self.edges[self.only_byte as usize]))
        } else {
            None
        }
    }
}

struct ByteDfa {
    states: Vec<DfaState>,
}

fn determinize_nfa(
    nfa: &ByteNfa,
    start_nfa: u32,
    accept_nfa: u32,
) -> Result<ByteDfa, SchemaCompileError> {
    let eps_closure = |seed: &[u32]| -> BTreeSet<u32> {
        let mut set: BTreeSet<u32> = seed.iter().copied().collect();
        let mut stack: Vec<u32> = seed.to_vec();
        while let Some(u) = stack.pop() {
            for &v in &nfa.nodes[u as usize].epsilons {
                if set.insert(v) {
                    stack.push(v);
                }
            }
        }
        set
    };

    let init_set = eps_closure(&[start_nfa]);
    let mut set_to_id: AHashMap<BTreeSet<u32>, u32> = AHashMap::new();
    let mut dfa_states: Vec<DfaState> = Vec::new();
    let mut queue: VecDeque<BTreeSet<u32>> = VecDeque::new();

    set_to_id.insert(init_set.clone(), 0);
    dfa_states.push(DfaState::new(init_set.contains(&accept_nfa)));
    queue.push_back(init_set);

    while let Some(curr_set) = queue.pop_front() {
        let curr_dfa_id = set_to_id[&curr_set];
        let mut by_byte: AHashMap<u8, Vec<u32>> = AHashMap::new();
        for &nfa_u in &curr_set {
            for &(b, nfa_v) in &nfa.nodes[nfa_u as usize].byte_edges {
                by_byte.entry(b).or_default().push(nfa_v);
            }
        }
        for (byte, targets) in by_byte {
            let next_set = eps_closure(&targets);
            let next_dfa_id = if let Some(&existing) = set_to_id.get(&next_set) {
                existing
            } else {
                let new_id = dfa_states.len() as u32;
                if (new_id as usize) >= MAX_DFA_STATES {
                    return Err(SchemaCompileError::StateLimitExceeded(MAX_DFA_STATES));
                }
                let is_term = next_set.contains(&accept_nfa);
                set_to_id.insert(next_set.clone(), new_id);
                dfa_states.push(DfaState::new(is_term));
                queue.push_back(next_set);
                new_id
            };
            dfa_states[curr_dfa_id as usize].set_edge(byte, next_dfa_id);
        }
    }

    Ok(ByteDfa { states: dfa_states })
}

// ============================================================================
// Phase 3: Jump-Forward Chain Detector & Subword Vocabulary Projection
// ============================================================================

/// Compiles any RFC 8259 JSON Schema (`serde_json::Value`) against `codec` into an immutable,
/// shareable `Arc<CompressedFsm>` with pre-packed GPU `VocabBitmask` rows and automatic
/// deterministic jump-forward edges (`{"field":`, `,"next":`, `}`).
pub fn compile_json_schema_to_fsm(
    schema: &Value,
    codec: &dyn TokenizerCodec,
) -> Result<Arc<CompressedFsm>, SchemaCompileError> {
    let mut nfa = ByteNfa::new();
    let nfa_start = nfa.state();
    let nfa_accept = nfa.state();
    nfa.compile_schema(schema, nfa_start, nfa_accept)?;
    let dfa = determinize_nfa(&nfa, nfa_start, nfa_accept)?;

    let num_states = dfa.states.len();
    let vocab_size = codec.vocab_size();

    let mut vocab_bytes: Vec<(u32, SmallVec<[u8; 16]>)> = Vec::with_capacity(vocab_size);
    let mut raw_scratch = Vec::with_capacity(32);
    for tok_id in 0..(vocab_size as u32) {
        if Some(tok_id) == codec.bos_token_id() || Some(tok_id) == codec.eos_token_id() {
            continue;
        }
        raw_scratch.clear();
        codec.decode_to_bytes(&[tok_id], true, &mut raw_scratch);
        if !raw_scratch.is_empty() {
            vocab_bytes.push((tok_id, SmallVec::from_slice(&raw_scratch)));
        }
    }

    let mut buckets: Vec<Vec<(u32, &[u8])>> = vec![Vec::new(); 256];
    for (tok_id, t_bytes) in &vocab_bytes {
        buckets[t_bytes[0] as usize].push((*tok_id, t_bytes.as_slice()));
    }

    let mut jump_table: Vec<Option<(SmallVec<[u32; 16]>, u32)>> = vec![None; num_states];
    let mut chain_bytes = Vec::with_capacity(64);
    for (st_idx, jump_slot) in jump_table.iter_mut().enumerate() {
        let st = &dfa.states[st_idx];
        if st.is_terminal || st.edge_count != 1 {
            continue;
        }
        chain_bytes.clear();
        let mut walk = st_idx as u32;
        let mut visited_guard = 0usize;
        while !dfa.states[walk as usize].is_terminal && visited_guard < 512 {
            let Some((only_byte, next_st)) = dfa.states[walk as usize].single_edge() else {
                break;
            };
            chain_bytes.push(only_byte);
            walk = next_st;
            visited_guard += 1;
        }
        if chain_bytes.len() >= 2 {
            if let Ok(utf8_span) = std::str::from_utf8(&chain_bytes) {
                let encoded_ids = codec.encode(utf8_span);
                raw_scratch.clear();
                codec.decode_to_bytes(&encoded_ids, true, &mut raw_scratch);
                if !encoded_ids.is_empty() && raw_scratch == chain_bytes {
                    let mut inline_ids = SmallVec::new();
                    inline_ids.extend_from_slice(&encoded_ids);
                    *jump_slot = Some((inline_ids, walk));
                }
            }
        }
    }

    let mut fsm_states: Vec<FsmState> = jump_table
        .into_iter()
        .enumerate()
        .map(|(i, jump_forward)| FsmState {
            allowed_mask: VocabBitmask::new_all_blocked(vocab_size),
            transitions: AHashMap::new(),
            jump_forward,
            is_terminal: dfa.states[i].is_terminal,
        })
        .collect();

    let mut bfs = VecDeque::new();
    let mut scheduled = vec![false; num_states];
    bfs.push_back(0u32);
    scheduled[0] = true;
    let mut reached_any_terminal = false;

    while let Some(state_id) = bfs.pop_front() {
        let idx = state_id as usize;
        if fsm_states[idx].is_terminal {
            reached_any_terminal = true;
        }
        if let Some((_, jump_target)) = fsm_states[idx].jump_forward {
            if !scheduled[jump_target as usize] {
                scheduled[jump_target as usize] = true;
                bfs.push_back(jump_target);
            }
            continue;
        }
        if dfa.states[idx].edge_count == 0 {
            continue;
        }

        let state_edges = &dfa.states[idx].edges;
        let fsm_state = &mut fsm_states[idx];
        for b in 0..256usize {
            let first_next = state_edges[b];
            if first_next == u32::MAX {
                continue;
            }
            'tok_loop: for &(tok_id, t_bytes) in &buckets[b] {
                let mut cur = first_next;
                for &byte in &t_bytes[1..] {
                    let nxt = dfa.states[cur as usize].edges[byte as usize];
                    if nxt == u32::MAX {
                        continue 'tok_loop;
                    }
                    cur = nxt;
                }
                fsm_state.allowed_mask.allow_token(tok_id);
                fsm_state.transitions.insert(tok_id, cur);
                if !scheduled[cur as usize] {
                    scheduled[cur as usize] = true;
                    bfs.push_back(cur);
                }
            }
        }
    }

    if !reached_any_terminal {
        return Err(SchemaCompileError::UnreachableTerminalState);
    }
    Ok(Arc::new(CompressedFsm::new(vocab_size, 0, fsm_states)))
}
