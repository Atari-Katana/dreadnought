//! Paged KV cache allocator for P=64 physical page groups with reservation,
//! atomic first-fit allocation, reference counting, and elastic VMM backing.

use std::ops::Range;

use crate::error::{CoreError, CoreResult};
use crate::kv_format::{KvPageGeometry, PAGED_KV_PAGE_SIZE, PagedKvStorageLayout};

/// Stable reference to one physical KV page group with ABA generation protection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvPageHandle {
    pub index: u32,
    pub generation: u32,
}

#[derive(Debug, Clone, Copy)]
struct PageSlot {
    generation: u32,
    ref_count: u32,
}

/// Pre-reserved capacity of pages within a [`PagedKvPool`], guaranteed not to fail
/// on [`PagedKvPool::materialize`] unless over-committed.
#[derive(Debug)]
pub struct KvPageReservation {
    pages: u32,
}

impl KvPageReservation {
    /// Returns the number of currently unmaterialized reserved pages.
    pub fn pages(&self) -> u32 {
        self.pages
    }
}

/// Physical page-group allocator managing `capacity_pages` slots of `P=64` tokens.
///
/// Tracks `backed_pages <= capacity_pages` to support elastic VMM shrinkage/growth
/// while awarding pages lowest-index first so top physical ranges free up cleanly.
pub struct PagedKvPool {
    layout: PagedKvStorageLayout,
    geometry: KvPageGeometry,
    capacity_pages: u32,
    backed_pages: u32,
    slots: Vec<PageSlot>,
    free_pages: Vec<u32>,
    allocated_pages: u32,
    reserved_pages: u32,
}

impl PagedKvPool {
    /// Creates a new allocator over `capacity_pages` physical page groups.
    pub fn new(
        layout: PagedKvStorageLayout,
        geometry: KvPageGeometry,
        capacity_pages: u32,
    ) -> CoreResult<Self> {
        if geometry.page_tokens != PAGED_KV_PAGE_SIZE {
            return Err(CoreError::InvalidArgument(format!(
                "KV page tokens must be {PAGED_KV_PAGE_SIZE}, got {}",
                geometry.page_tokens
            )));
        }
        let cap = capacity_pages as usize;
        let slots = vec![
            PageSlot {
                generation: 1,
                ref_count: 0,
            };
            cap
        ];
        let free_pages: Vec<u32> = (0..capacity_pages).rev().collect();
        Ok(Self {
            layout,
            geometry,
            capacity_pages,
            backed_pages: capacity_pages,
            slots,
            free_pages,
            allocated_pages: 0,
            reserved_pages: 0,
        })
    }

    pub fn layout(&self) -> PagedKvStorageLayout {
        self.layout
    }

    pub fn geometry(&self) -> &KvPageGeometry {
        &self.geometry
    }

    pub fn capacity_pages(&self) -> u32 {
        self.capacity_pages
    }

    pub fn backed_pages(&self) -> u32 {
        self.backed_pages
    }

    pub fn allocated_pages(&self) -> u32 {
        self.allocated_pages
    }

    pub fn reserved_pages(&self) -> u32 {
        self.reserved_pages
    }

    /// Free physical pages inside `[0, backed_pages)` excluding outstanding reservations.
    pub fn available_pages(&self) -> u32 {
        self.backed_pages
            .saturating_sub(self.allocated_pages)
            .saturating_sub(self.reserved_pages)
    }

    /// Returns true if all pages in `[pages, backed_pages)` are currently unallocated,
    /// allowing `backed_pages` to drop to `pages` safely.
    pub fn can_back(&self, pages: u32) -> bool {
        if pages > self.capacity_pages {
            return false;
        }
        if pages <= self.backed_pages {
            for idx in pages..self.backed_pages {
                if self.slots[idx as usize].ref_count > 0 {
                    return false;
                }
            }
            if pages.saturating_sub(self.allocated_pages) < self.reserved_pages {
                return false;
            }
        }
        true
    }

    /// Adjusts the elastic backed page limit within `[0, capacity_pages]`.
    pub fn set_backed_pages(&mut self, pages: u32) -> CoreResult<()> {
        if pages > self.capacity_pages {
            return Err(CoreError::InvalidArgument(format!(
                "backed_pages {pages} exceeds capacity {}",
                self.capacity_pages
            )));
        }
        if pages < self.backed_pages {
            if !self.can_back(pages) {
                return Err(CoreError::CapacityExhausted(format!(
                    "cannot shrink backed pages to {pages}: upper pages still active or reserved"
                )));
            }
            self.free_pages.retain(|&idx| idx < pages);
        } else if pages > self.backed_pages {
            for idx in self.backed_pages..pages {
                self.free_pages.push(idx);
            }
            self.free_pages.sort_unstable_by(|a, b| b.cmp(a));
        }
        self.backed_pages = pages;
        Ok(())
    }

    /// Reserves `pages` unmaterialized page slots, or fails with `CapacityExhausted`.
    pub fn reserve(&mut self, pages: u32) -> CoreResult<KvPageReservation> {
        if pages > self.available_pages() {
            return Err(CoreError::CapacityExhausted(format!(
                "cannot reserve {pages} KV pages (available={})",
                self.available_pages()
            )));
        }
        self.reserved_pages += pages;
        Ok(KvPageReservation { pages })
    }

    /// Rolls back and returns all pages held inside `reservation` to the free pool.
    pub fn release_reservation(&mut self, reservation: &mut KvPageReservation) {
        self.reserved_pages = self.reserved_pages.saturating_sub(reservation.pages);
        reservation.pages = 0;
    }

    /// Materializes `target_count` total pages into `handles` using `reservation`.
    /// First-fit lowest physical index order maximizes contiguous free regions at the top.
    pub fn materialize(
        &mut self,
        reservation: &mut KvPageReservation,
        target_count: usize,
        handles: &mut Vec<KvPageHandle>,
    ) -> CoreResult<()> {
        if handles.len() >= target_count {
            return Ok(());
        }
        let needed = (target_count - handles.len()) as u32;
        if needed > reservation.pages {
            return Err(CoreError::InvalidArgument(format!(
                "materialize requested {needed} pages but reservation holds {}",
                reservation.pages
            )));
        }
        if (self.free_pages.len() as u32) < needed {
            return Err(CoreError::CapacityExhausted(
                "free KV page list unexpectedly exhausted".to_string(),
            ));
        }

        // Maintain ascending physical index preference by scanning from the top of the reverse-sorted stack.
        self.free_pages.sort_unstable_by(|a, b| b.cmp(a));
        for _ in 0..needed {
            let idx = self.free_pages.pop().expect("checked length");
            let slot = &mut self.slots[idx as usize];
            debug_assert_eq!(slot.ref_count, 0);
            slot.ref_count = 1;
            self.allocated_pages += 1;
            self.reserved_pages -= 1;
            reservation.pages -= 1;
            handles.push(KvPageHandle {
                index: idx,
                generation: slot.generation,
            });
        }
        Ok(())
    }

    /// Acquires an additional reference to an active KV page handle (for prefix sharing).
    pub fn retain(&mut self, handle: KvPageHandle) -> CoreResult<()> {
        let slot = self.validate_mut(handle)?;
        slot.ref_count = slot
            .ref_count
            .checked_add(1)
            .ok_or(CoreError::Overflow("KV page ref_count"))?;
        Ok(())
    }

    /// Releases one reference to `handle`; returns it to the free pool when `ref_count == 0`.
    /// If `demote_to_reservation` is `Some(res)`, capacity moves back into `res` atomically.
    pub fn release(
        &mut self,
        handle: KvPageHandle,
        mut demote_to_reservation: Option<&mut KvPageReservation>,
    ) -> CoreResult<bool> {
        let idx = handle.index;
        let slot = self.validate_mut(handle)?;
        slot.ref_count -= 1;
        if slot.ref_count == 0 {
            slot.generation = slot.generation.wrapping_add(1).max(1);
            self.allocated_pages -= 1;
            if idx < self.backed_pages {
                self.free_pages.push(idx);
            }
            if let Some(ref mut res) = demote_to_reservation {
                self.reserved_pages += 1;
                res.pages += 1;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Releases a slice range of handles in reverse order.
    pub fn release_all(&mut self, handles: &[KvPageHandle], range: Range<usize>) -> CoreResult<()> {
        for &h in &handles[range] {
            self.release(h, None)?;
        }
        Ok(())
    }

    /// Returns the active reference count for a valid handle, or `None` if stale.
    pub fn ref_count(&self, handle: KvPageHandle) -> Option<u32> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation && slot.ref_count > 0 {
            Some(slot.ref_count)
        } else {
            None
        }
    }

    fn validate_mut(&mut self, handle: KvPageHandle) -> CoreResult<&mut PageSlot> {
        let Some(slot) = self.slots.get_mut(handle.index as usize) else {
            return Err(CoreError::InvalidArgument(format!(
                "KV page index {} out of bounds",
                handle.index
            )));
        };
        if slot.generation != handle.generation || slot.ref_count == 0 {
            return Err(CoreError::InvalidArgument(format!(
                "stale KV page handle idx={} gen={}",
                handle.index, handle.generation
            )));
        }
        Ok(slot)
    }
}
