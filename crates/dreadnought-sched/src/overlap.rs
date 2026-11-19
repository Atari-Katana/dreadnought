use crate::batch::{BatchOutput, BatchPlan};
use crate::request::InferenceRequest;
use crate::scheduler::{ContinuousBatcher, SchedulerConfig};
use crossbeam_channel::{Receiver, RecvTimeoutError};
use dreadnought_core::{EngineState, Result};
use dreadnought_radix::RadixCache;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Hardware execution contract implemented by `dreadnought-kernels` / `dreadnought-server`.
pub trait GpuBatchExecutor: Send + Sync + 'static {
    type InFlightTicket: Send;
    fn launch_async(&self, slot_idx: usize, plan: &BatchPlan) -> Result<Self::InFlightTicket>;
    fn synchronize(&self, ticket: Self::InFlightTicket) -> Result<BatchOutput>;
}

pub struct OverlapRuntime {
    config: SchedulerConfig,
    batcher: ContinuousBatcher,
    ingress_rx: Receiver<InferenceRequest>,
    shutdown: Arc<AtomicBool>,
}

impl OverlapRuntime {
    pub fn new(
        config: SchedulerConfig,
        radix: RadixCache,
        engine_state: Arc<EngineState>,
        ingress_rx: Receiver<InferenceRequest>,
        shutdown: Arc<AtomicBool>,
    ) -> Self {
        let batcher = ContinuousBatcher::new(config, radix, engine_state);
        Self {
            config,
            batcher,
            ingress_rx,
            shutdown,
        }
    }

    /// Runs the pinned zero-overhead overlap loop using dual ping-pong `BatchPlan` slots.
    pub fn run_loop<E: GpuBatchExecutor>(&mut self, executor: &E) -> Result<()> {
        let vocab_words = self.config.vocab_size.div_ceil(32);
        let mut slots = [
            BatchPlan::with_capacity(
                self.config.max_running_seqs,
                self.config.max_batch_tokens,
                vocab_words,
            ),
            BatchPlan::with_capacity(
                self.config.max_running_seqs,
                self.config.max_batch_tokens,
                vocab_words,
            ),
        ];
        let mut active_slot = 0usize;
        let mut in_flight: Option<E::InFlightTicket> = None;

        while !self.shutdown.load(Ordering::Acquire) {
            while let Ok(req) = self.ingress_rx.try_recv() {
                self.batcher.enqueue(req);
            }

            if in_flight.is_none() && !self.batcher.has_pending_work() {
                match self.ingress_rx.recv_timeout(Duration::from_millis(25)) {
                    Ok(req) => self.batcher.enqueue(req),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
                while let Ok(req) = self.ingress_rx.try_recv() {
                    self.batcher.enqueue(req);
                }
            }

            if in_flight.is_some() {
                let prev_ticket = in_flight.take().unwrap();
                let output = executor.synchronize(prev_ticket)?;
                self.batcher.commit_batch_output(&output)?;
            }

            self.batcher.build_next_batch(&mut slots[active_slot])?;
            if !slots[active_slot].is_empty() {
                let ticket = executor.launch_async(active_slot, &slots[active_slot])?;
                in_flight = Some(ticket);
                active_slot ^= 1;
            }
        }

        if let Some(ticket) = in_flight.take() {
            let output = executor.synchronize(ticket)?;
            self.batcher.commit_batch_output(&output)?;
        }
        Ok(())
    }
}
