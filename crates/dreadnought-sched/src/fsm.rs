use ahash::AHashMap;
use smallvec::SmallVec;
use std::sync::Arc;

/// Bit-packed vocabulary mask (32 tokens per `u32` word; 16 KB for 131,072 vocab).
/// Bit `1` = token allowed; Bit `0` = masked to `-inf` in the sampler kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabBitmask {
    words: Box<[u32]>,
    vocab_size: usize,
}

impl VocabBitmask {
    pub fn new_all_blocked(vocab_size: usize) -> Self {
        let num_words = vocab_size.div_ceil(32);
        Self {
            words: vec![0u32; num_words].into_boxed_slice(),
            vocab_size,
        }
    }

    pub fn new_all_allowed(vocab_size: usize) -> Self {
        let num_words = vocab_size.div_ceil(32);
        let mut words = vec![u32::MAX; num_words];
        let rem = vocab_size % 32;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last = (1u32 << rem) - 1;
            }
        }
        Self {
            words: words.into_boxed_slice(),
            vocab_size,
        }
    }

    pub fn from_words(words: &[u32], vocab_size: usize) -> Self {
        Self {
            words: words.to_vec().into_boxed_slice(),
            vocab_size,
        }
    }

    #[inline]
    pub fn allow_token(&mut self, token_id: u32) {
        let idx = token_id as usize;
        assert!(
            idx < self.vocab_size,
            "token_id {} >= vocab_size {}",
            idx,
            self.vocab_size
        );
        self.words[idx >> 5] |= 1u32 << (idx & 31);
    }

    #[inline]
    pub fn is_allowed(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return false;
        }
        ((self.words[idx >> 5] >> (idx & 31)) & 1) == 1
    }

    #[inline]
    pub fn as_words(&self) -> &[u32] {
        &self.words
    }

    #[inline]
    pub fn word_len(&self) -> usize {
        self.words.len()
    }
}

#[derive(Clone, Debug)]
pub struct FsmState {
    /// Pre-computed packed bitmask copied straight into the pinned H2D staging buffer.
    pub allowed_mask: VocabBitmask,
    /// Token transition table `token_id -> next_state`.
    pub transitions: AHashMap<u32, u32>,
    /// SGLang compressed jump-forward edge: if this state has only one deterministic path
    /// (e.g., JSON punctuation `{"result": `), emit all tokens immediately and land on `target_state`.
    pub jump_forward: Option<(SmallVec<[u32; 16]>, u32)>,
    pub is_terminal: bool,
}

/// Immutable compiled grammar shared (`Arc`) across concurrent structured-output requests.
#[derive(Debug)]
pub struct CompressedFsm {
    vocab_size: usize,
    initial_state: u32,
    states: Vec<FsmState>,
}

impl CompressedFsm {
    pub fn new(vocab_size: usize, initial_state: u32, states: Vec<FsmState>) -> Self {
        assert!(
            !states.is_empty(),
            "CompressedFsm must contain at least one state"
        );
        Self {
            vocab_size,
            initial_state,
            states,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn initial_state(&self) -> u32 {
        self.initial_state
    }

    #[inline]
    pub fn state(&self, state_id: u32) -> &FsmState {
        &self.states[state_id as usize]
    }
}

/// Per-sequence mutable cursor tracking live grammar progress.
#[derive(Clone, Debug)]
pub struct GrammarCursor {
    fsm: Arc<CompressedFsm>,
    current_state: u32,
}

impl GrammarCursor {
    pub fn new(fsm: Arc<CompressedFsm>) -> Self {
        let initial_state = fsm.initial_state();
        Self {
            fsm,
            current_state: initial_state,
        }
    }

    #[inline]
    pub fn current_mask(&self) -> &VocabBitmask {
        &self.fsm.state(self.current_state).allowed_mask
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.fsm.state(self.current_state).is_terminal
    }

    /// Consumes a sampled token, validates it against the grammar, and transitions state.
    pub fn advance(&mut self, token_id: u32) -> bool {
        let st = self.fsm.state(self.current_state);
        if let Some(&next) = st.transitions.get(&token_id) {
            self.current_state = next;
            true
        } else {
            false
        }
    }

    /// Drains any consecutive deterministic jump-forward edges from the current state,
    /// returning forced tokens that skip GPU sampling entirely.
    pub fn take_jump_forward(&mut self) -> SmallVec<[u32; 16]> {
        let mut forced = SmallVec::new();
        while let Some((ref span, next_state)) = self.fsm.state(self.current_state).jump_forward {
            forced.extend_from_slice(span);
            self.current_state = next_state;
        }
        forced
    }
}
