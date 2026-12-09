//! KV capacity curve solver, WDDM/device budget arithmetic, 2 MiB driver page alignment,
//! and binary search for `largest_fitting_context` (`engine/kv_capacity.cpp`, `engine_plan.cpp`).

use crate::error::{RuntimeError, RuntimeResult};
use crate::types::{EnginePlan, KvCapacityMode, KvCapacityPolicy, KvCapacityResolution};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceCapacityCurve {
    pub main_page_tokens: u32,
    pub minimum_main_page_groups: u32,
    pub maximum_main_page_groups: u32,
    pub minimum_device_reservation_bytes: usize,
    pub bytes_per_additional_main_page_group: usize,
}

impl SequenceCapacityCurve {
    pub fn validate(&self) -> RuntimeResult<()> {
        if self.main_page_tokens == 0
            || self.minimum_main_page_groups == 0
            || self.minimum_main_page_groups > self.maximum_main_page_groups
            || self.minimum_device_reservation_bytes == 0
        {
            return Err(RuntimeError::InvalidOptions(
                "sequence capacity curve is invalid".into(),
            ));
        }
        if self.minimum_main_page_groups < self.maximum_main_page_groups
            && self.bytes_per_additional_main_page_group == 0
        {
            return Err(RuntimeError::InvalidOptions(
                "expandable sequence capacity curve has zero byte stride".into(),
            ));
        }
        Ok(())
    }

    pub fn reservation_bytes(&self, main_page_groups: u32) -> RuntimeResult<usize> {
        self.validate()?;
        if main_page_groups < self.minimum_main_page_groups
            || main_page_groups > self.maximum_main_page_groups
        {
            return Err(RuntimeError::CapacityRefused(
                "main KV page count is outside target capacity curve".into(),
            ));
        }
        let add = (main_page_groups - self.minimum_main_page_groups) as usize;
        add.checked_mul(self.bytes_per_additional_main_page_group)
            .and_then(|b| self.minimum_device_reservation_bytes.checked_add(b))
            .ok_or_else(|| RuntimeError::CapacityRefused("KV reservation overflows usize".into()))
    }

    pub fn resolved_tokens(&self, main_page_groups: u32) -> RuntimeResult<u32> {
        self.validate()?;
        if main_page_groups < self.minimum_main_page_groups
            || main_page_groups > self.maximum_main_page_groups
        {
            return Err(RuntimeError::CapacityRefused(
                "main KV page count is outside target capacity curve".into(),
            ));
        }
        u64::from(main_page_groups)
            .checked_mul(u64::from(self.main_page_tokens))
            .and_then(|t| u32::try_from(t).ok())
            .ok_or_else(|| RuntimeError::CapacityRefused("resolved KV tokens overflows u32".into()))
    }
}

pub fn kv_available_bytes(
    automatic: bool,
    device_free: usize,
    budget_left: Option<u64>,
    automatic_headroom_bytes: usize,
    budget_margin_bytes: usize,
) -> usize {
    let Some(mut bound) = budget_left else {
        return device_free;
    };
    if automatic {
        bound = bound.saturating_sub(budget_margin_bytes as u64);
        bound = bound.saturating_add(automatic_headroom_bytes as u64);
    }
    bound.min(device_free as u64) as usize
}

pub fn resolve_kv_capacity(
    policy: KvCapacityPolicy,
    curve: &SequenceCapacityCurve,
    available_runtime_bytes: usize,
    automatic_headroom_bytes: usize,
) -> RuntimeResult<KvCapacityResolution> {
    curve.validate()?;
    let (pages, capacity_budget, headroom) = match policy.mode {
        KvCapacityMode::Explicit => {
            if policy.explicit_tokens == 0 {
                return Err(RuntimeError::InvalidOptions(
                    "explicit KV capacity must be positive".into(),
                ));
            }
            let p64 =
                1u64 + (u64::from(policy.explicit_tokens) - 1) / u64::from(curve.main_page_tokens);
            let pages = u32::try_from(p64).map_err(|_| {
                RuntimeError::CapacityRefused("explicit KV page count exceeds u32".into())
            })?;
            (pages, available_runtime_bytes, 0usize)
        }
        KvCapacityMode::Automatic => {
            if available_runtime_bytes < automatic_headroom_bytes {
                return Err(RuntimeError::CapacityRefused(format!(
                    "automatic KV headroom requires {automatic_headroom_bytes} bytes, only {available_runtime_bytes} free"
                )));
            }
            let budget = available_runtime_bytes - automatic_headroom_bytes;
            if budget < curve.minimum_device_reservation_bytes {
                return Err(RuntimeError::CapacityRefused(format!(
                    "automatic KV capacity requires {} + {automatic_headroom_bytes} bytes, only {available_runtime_bytes} free",
                    curve.minimum_device_reservation_bytes
                )));
            }
            let pages = if curve.minimum_main_page_groups < curve.maximum_main_page_groups {
                let extra = (budget - curve.minimum_device_reservation_bytes)
                    / curve.bytes_per_additional_main_page_group;
                ((u64::from(curve.minimum_main_page_groups) + extra as u64)
                    .min(u64::from(curve.maximum_main_page_groups))) as u32
            } else {
                curve.minimum_main_page_groups
            };
            (pages, budget, automatic_headroom_bytes)
        }
    };

    let reservation = curve.reservation_bytes(pages)?;
    if reservation > capacity_budget {
        return Err(RuntimeError::CapacityRefused(format!(
            "requested Engine reservation requires {reservation} bytes, only {capacity_budget} bytes available"
        )));
    }
    Ok(KvCapacityResolution {
        mode: policy.mode,
        main_page_groups: pages,
        maximum_main_page_groups: curve.maximum_main_page_groups,
        resolved_tokens: curve.resolved_tokens(pages)?,
        minimum_runtime_reservation_bytes: curve.minimum_device_reservation_bytes,
        bytes_per_additional_main_page_group: curve.bytes_per_additional_main_page_group,
        runtime_reservation_bytes: reservation,
        available_after_weights_bytes: available_runtime_bytes,
        automatic_headroom_bytes: headroom,
        planned_slack_bytes: available_runtime_bytes - reservation,
    })
}

pub fn resolve_kv_capacity_beside(
    policy: KvCapacityPolicy,
    curve: &SequenceCapacityCurve,
    available_runtime_bytes: usize,
    automatic_headroom_bytes: usize,
    ordinary: &KvCapacityResolution,
    lane_page_groups: u64,
) -> Option<KvCapacityResolution> {
    let grown = resolve_kv_capacity(
        policy,
        curve,
        available_runtime_bytes,
        automatic_headroom_bytes,
    )
    .ok()?;
    let required = match policy.mode {
        KvCapacityMode::Automatic => u64::from(ordinary.main_page_groups).min(lane_page_groups),
        KvCapacityMode::Explicit => u64::from(ordinary.main_page_groups),
    };
    (u64::from(grown.main_page_groups) >= required).then_some(grown)
}

/// Counts CUDA driver 2 MiB pages for large device allocations plus one 2 MiB kernel image block.
pub fn planned_start_device_bytes(allocations: &[u64]) -> u64 {
    const PAGE: u64 = 2u64 << 20;
    allocations
        .iter()
        .map(|&a| if a == 0 { 0 } else { a.div_ceil(PAGE) * PAGE })
        .fold(PAGE, u64::saturating_add)
}

/// Counts CUDA driver 2 MiB pages for offloaded starts (>= 2 MiB individually + shared 2 MiB + images).
pub fn planned_offload_start_device_bytes(allocations: &[u64]) -> u64 {
    const PAGE: u64 = 2u64 << 20;
    allocations
        .iter()
        .filter(|&&a| a >= PAGE)
        .map(|&a| a.div_ceil(PAGE) * PAGE)
        .fold(2 * PAGE, u64::saturating_add)
}

pub fn plan_ram_totals(plan: &mut EnginePlan, planned: u64) {
    plan.ram.planned_bytes = planned;
    let used = plan.ram.ram_free_bytes.saturating_add(planned);
    plan.ram.left_bytes = plan.ram.available_bytes.saturating_sub(used);
}

pub fn largest_fitting_context<F>(upper: u32, hint: u32, mut fits: F) -> Option<u32>
where
    F: FnMut(u32) -> bool,
{
    if upper == 0 {
        return None;
    }
    let hint = hint.clamp(1, upper);
    let (mut low, mut high) = if fits(hint) {
        if hint == upper || fits(upper) {
            return Some(upper);
        }
        (hint, upper)
    } else {
        if hint == 1 || !fits(1) {
            return None;
        }
        (1, hint)
    };
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if fits(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    Some(low)
}
