//! The device's tables by the index of a resource ID.
//!
//! What a function reads of a texture beyond its descriptor and its resource ID, it finds in a
//! table of the device: one `u32` for each index of set 1's texture arrays, at the address its
//! launches push. No module holds the address, as it differs from run to run and the driver's
//! caches key a pipeline by its module. There are three:
//!
//! - the texture buffers' swizzles, for a content lowered under `LoweringInputs::texel_swizzles`
//!   (`PushField::TexelSwizzles`): a texel-buffer view maps no swizzle and a texture buffer's
//!   resource ID says nothing of its own. Made with the first texture buffer that reads through a
//!   swizzle, or the first launch that reads one;
//! - the textures' levels, for a function that reads or writes a storage texture through a handle at
//!   a level other than the constant 0 (`PushField::HandleLevels`): the texture's run of level
//!   elements (`crate::arrays::LevelRuns`), which it takes at the first launch of such a function
//!   that may reach it (`TextureObject::name_levels`). Made with the first such launch;
//! - the 64-bit views of `RG32Uint` textures made for atomics, for a function that updates a `ulong`
//!   texel by a texture atomic through a handle (`PushField::HandleWords`): the texture's run of
//!   level elements that holds them, taken and named as its levels' is.
//!
//! Each lives as long as the device: 256 KiB in the parameter ring's memory type.
//!
//! The host writes an index's entry as its texture comes to have one and as the texture leaves the
//! index, under the grants' lock, as its elements of set 1 are written (`crate::arrays`), and under
//! the same rule: no work in flight reaches a texture at an index another takes. So a command buffer
//! committed after an entry was written reads it, and one committed before it reaches none of that
//! index, or reaches none by what the entry says.

use crate::counters::Gauge;
use crate::device::Core;
use crate::error::Error;
use crate::floor::TEXTURES;
use crate::made::Made;
use crate::own_buffer::{OwnBuffer, OwnKind};

/// Which table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexTable {
    /// Each entry a `metal2vulkan::metal::resource_word::TexelSwizzle`.
    TexelSwizzles,
    /// Each entry a `metal2vulkan::metal::resource_word::HandleLevels`.
    HandleLevels,
    /// Each entry a `metal2vulkan::metal::resource_word::HandleLevels`, of a run of 64-bit views.
    HandleWords,
}

impl IndexTable {
    /// Its bit of a set of tables, a function's or a state's ([`hold`]).
    pub(crate) fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// The device's tables, each once it is made.
#[derive(Default)]
pub(crate) struct IndexTables([Made<OwnBuffer>; 3]);

impl IndexTables {
    fn of(&self, which: IndexTable) -> &Made<OwnBuffer> {
        match which {
            IndexTable::TexelSwizzles => &self.0[0],
            IndexTable::HandleLevels => &self.0[1],
            IndexTable::HandleWords => &self.0[2],
        }
    }

    /// Table `which`'s device address, 0 where it is not made. A launch whose function reads one
    /// made it first ([`hold`]).
    pub(crate) fn at(&self, which: IndexTable) -> u64 {
        self.of(which).get().map_or(0, |own| own.address)
    }

    /// Writes index `index`'s entry of table `which`, where the table is made: every entry of one
    /// that is not is 0. The caller holds the grants' lock, and no work in flight reaches a
    /// texture at the index by what the entry says.
    pub(crate) fn write(&self, which: IndexTable, index: u32, entry: u32) {
        if let Some(own) = self.of(which).get().filter(|_| index < TEXTURES) {
            // SAFETY: the entry is the table's, mapped and 4-byte aligned; the grants' lock is
            // held, so no other thread writes it, and the caller's contract keeps the GPU from it.
            unsafe {
                let at = own.host().at(4 * u64::from(index)).cast::<u32>();
                at.write_volatile(entry);
            }
        }
    }

    /// The tables' buffers, taken at the device's end.
    pub(crate) fn take(&mut self) -> impl Iterator<Item = OwnBuffer> + '_ {
        self.0.iter_mut().filter_map(Made::take)
    }
}

/// Makes each table of `tables`, a bit each ([`IndexTable::bit`]), that is not made: those a
/// function reads, before a launch of it takes their addresses ([`IndexTables::at`]).
///
/// Err: as [`address`].
pub(crate) fn hold(core: &Core, tables: u8) -> Result<(), Error> {
    let each = [
        IndexTable::TexelSwizzles,
        IndexTable::HandleLevels,
        IndexTable::HandleWords,
    ];
    for which in each {
        if tables & which.bit() != 0 {
            address(core, which)?;
        }
    }
    Ok(())
}

/// Table `which`'s device address, made here where it is not: each entry 0.
///
/// Err: what [`OwnBuffer::make`] returns.
pub(crate) fn address(core: &Core, which: IndexTable) -> Result<u64, Error> {
    let own = core.arrays.tables.of(which).ensure(|| {
        let len = u64::from(TEXTURES) * 4;
        let own = OwnBuffer::make(core, OwnKind::IndexTable(which), len)?;
        // SAFETY: the mapping spans the `len` bytes, which nothing else reads or writes yet.
        unsafe { own.host().get().write_bytes(0, len as usize) };
        core.counters.rise(Gauge::IndexTables);
        Ok(own)
    })?;
    Ok(own.address)
}
