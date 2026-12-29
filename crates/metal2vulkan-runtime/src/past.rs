//! The buffer slots past Metal's table of 31, which a kernel of OpenCL mode alone takes
//! (`ComputePipelineDescriptor::open_cl_mode_enabled`): what a compute encoder binds there, beside
//! its argument table (`crate::tables`), which holds none of them. A kernel reaches such a slot at
//! its address, never through a binding of set 0.
//!
//! A dispatch asks one question of the list, whether there is one, where it finds its facts, where
//! it fills its parameters and where it reads its declarations. A slot nothing is bound at needs no
//! more: the table's readers answer it as any unbound one. The dispatch of a list that holds
//! something counts each buffer the kernel reaches there among the encoder's `use_resource`
//! declarations, so its hazards, its heap placements and its copies over buffers follow from those.

use crate::buffer::{Buffer, BufferObject};
use crate::command::Building;
use crate::declared::DeclaredResources;
use crate::encoder::{bounds, check_alignment};
use crate::error::Error;
use crate::hazard::Access;
use crate::kept::Lent;
use crate::pipeline::{address_word, FieldValue, Interface, Place};
use crate::tables::Bound;

/// The buffer slots a compute encoder binds: Metal's 31, and past them those a kernel of OpenCL
/// mode alone takes, its 1,024 arguments at most after the mode's three hidden buffers.
pub(crate) const KERNEL_BUFFER_SLOTS: u32 = 1024 + 3;

/// What a compute encoder binds past the table, made at the first slot bound there: every encoder
/// moves at its open and its close, and one that binds nothing there carries a pointer alone.
#[derive(Default)]
pub(crate) struct Past(Option<Box<Reached>>);

const _: () = assert!(size_of::<Past>() == size_of::<usize>());

/// What the slots past the table hold, and the declarations of a dispatch that reaches one.
#[derive(Default)]
pub(crate) struct Reached {
    pub(crate) slots: Slots,
    /// The encoder's declarations and the buffers the kernel reaches through the slots, as the last
    /// [`declare`](Self::declare) found them.
    pub(crate) declared: DeclaredResources,
}

/// What the slots past the table hold: each slot something is bound at, ascending.
#[derive(Clone, Default)]
pub(crate) struct Slots(Vec<(u32, Bound)>);

impl Slots {
    /// The slots something is bound at.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Binds `bound` at `slot`, below [`KERNEL_BUFFER_SLOTS`]; [`Bound::Empty`] unbinds it.
    fn set(&mut self, slot: u32, bound: Bound) {
        let place = self.0.binary_search_by_key(&slot, |&(at, _)| at);
        match (place, bound) {
            (Ok(place), Bound::Empty) => drop(self.0.remove(place)),
            (Ok(place), bound) => self.0[place].1 = bound,
            (Err(_), Bound::Empty) => {}
            (Err(place), bound) => self.0.insert(place, (slot, bound)),
        }
    }

    /// What `slot` holds, where something is bound there.
    fn get(&self, slot: u32) -> Option<&Bound> {
        let place = self.0.binary_search_by_key(&slot, |&(at, _)| at);
        Some(&self.0[place.ok()?].1)
    }

    /// The buffers a kernel of `interface` reaches through the slots, with its access.
    fn buffers<'a>(
        &'a self,
        interface: &'a Interface,
    ) -> impl Iterator<Item = (&'a Lent<Buffer>, Access)> + 'a {
        (interface.buffers.iter()).filter_map(|&(slot, access)| match self.get(slot)? {
            Bound::Buffer { buffer, .. } => Some((buffer, access)),
            Bound::Bytes(..) | Bound::Empty => None,
        })
    }

    /// Writes the fields of the slots past the table, over those of an unbound slot's: `words` gives
    /// a field's bytes, and `copied` the length a `set_bytes` copy is checked against.
    #[cold]
    #[inline(never)]
    pub(crate) fn fill(
        &self,
        interface: &Interface,
        copied: impl Fn(u64) -> u64,
        mut words: impl FnMut(&Place, [u8; 8]),
    ) {
        for field in &interface.fields {
            let (FieldValue::BufferAddress { slot, .. } | FieldValue::BufferBounds(slot)) =
                field.value
            else {
                continue;
            };
            let Some(bound) = self.get(slot) else {
                continue;
            };
            let address = matches!(field.value, FieldValue::BufferAddress { .. });
            let bytes = match (bound, address) {
                (Bound::Empty, _) => continue,
                (Bound::Buffer { buffer, offset, .. }, true) => {
                    address_word(buffer.gpu_address().wrapping_add(*offset)).to_le_bytes()
                }
                (Bound::Bytes(placed, ..), true) => address_word(placed.address).to_le_bytes(),
                (Bound::Buffer { buffer, offset, .. }, false) => bounds(buffer.length(), *offset),
                (Bound::Bytes(_, length, _), false) => bounds(copied(u64::from(*length)), 0),
            };
            words(&field.place, bytes);
        }
    }
}

impl Past {
    /// Binds what `slots` hold, lent as `lent` says.
    pub(crate) fn of(slots: &Slots, mut lent: impl FnMut(&Bound) -> Bound) -> Past {
        let slots: Vec<_> = slots
            .0
            .iter()
            .map(|(at, bound)| (*at, lent(bound)))
            .collect();
        Past((!slots.is_empty()).then(|| {
            Box::new(Reached {
                slots: Slots(slots),
                ..Reached::default()
            })
        }))
    }

    /// Whether nothing is bound past the table.
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// The slots, where something is bound at one.
    #[inline(always)]
    pub(crate) fn slots(&self) -> Option<&Slots> {
        self.0.as_deref().map(|reached| &reached.slots)
    }

    /// The slots and the declarations, where something is bound at one.
    #[inline(always)]
    pub(crate) fn reached(&mut self) -> Option<&mut Reached> {
        self.0.as_deref_mut()
    }

    /// What `slot` holds, where something is bound there.
    pub(crate) fn get(&self, slot: u32) -> Option<&Bound> {
        self.slots()?.get(slot)
    }

    /// Binds `bound` at `slot`, below [`KERNEL_BUFFER_SLOTS`]; [`Bound::Empty`] unbinds it, and the
    /// last one unbound frees the list.
    #[cold]
    #[inline(never)]
    pub(crate) fn set(&mut self, slot: u32, bound: Bound) {
        if self.is_empty() && matches!(bound, Bound::Empty) {
            return;
        }
        let reached = self.0.get_or_insert_default();
        reached.slots.set(slot, bound);
        if reached.slots.0.is_empty() {
            self.0 = None;
        }
    }

    /// Unbinds every slot and frees the list.
    #[cold]
    #[inline(never)]
    pub(crate) fn clear(&mut self) {
        self.0 = None;
    }
}

impl Reached {
    /// Checks the alignment of each buffer bound, as `encoder::check_alignments` does the table's,
    /// and finds [`declared`](Self::declared) again of the encoder's `declared` for a dispatch of
    /// `interface`, recorded by `building`. An address past the table is held to what the kernel's
    /// accesses need already, so none is bound below its argument's alignment for another module.
    ///
    /// Err: as `encoder::check_alignment`.
    #[cold]
    #[inline(never)]
    pub(crate) fn declare(
        &mut self,
        interface: &Interface,
        declared: &DeclaredResources,
        building: &mut Building,
    ) -> Result<(), Error> {
        for field in &interface.fields {
            if let FieldValue::BufferAddress { slot, mask } = field.value {
                if let Some(Bound::Buffer { buffer, offset, .. }) = self.slots.get(slot) {
                    check_alignment(slot, mask, buffer, *offset)?;
                }
            }
        }
        for (buffer, access) in self.slots.buffers(interface) {
            if access.writes() {
                building.wrote_buffer(&**buffer);
            }
        }
        self.declared = declared.with_bound(self.slots.buffers(interface));
        Ok(())
    }
}
