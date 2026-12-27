//! The texture buffers' swizzle table.
//!
//! A texel-buffer view maps no swizzle and a texture buffer's resource ID says nothing of its own,
//! so a content lowered under `LoweringInputs::texel_swizzles` reads the swizzle of each texture
//! buffer from one table of the device, by the index of its resource ID, at the address its launches
//! push (`PushField::TexelSwizzles`): no module holds it, as it differs from run to run and the
//! driver's caches key a pipeline by its module. The table is made with the first texture buffer
//! that reads through a swizzle, or the first launch that reads one, and lives as long as the
//! device: 256 KiB in the parameter ring's memory type.
//!
//! The host writes an index's entry as a texture buffer takes the index and as it leaves it, under
//! the grants' lock, as its elements of set 1 are written (`crate::arrays`), and under the same
//! rule: no work in flight reaches a texture buffer at an index another takes. So a command buffer
//! committed after a texture buffer was made reads its entry, and one committed before reaches
//! none of that index.

use crate::device::Core;
use crate::error::Error;
use crate::floor::TEXTURES;
use crate::made::Made;
use crate::own_buffer::{OwnBuffer, OwnKind};
use metal2vulkan::metal::resource_word::TexelSwizzle;

/// The device's table, once it is made.
pub(crate) type Table = Made<OwnBuffer>;

/// The table's device address, made here where it is not: each entry 0, each channel's own.
///
/// Err: what [`OwnBuffer::make`] returns.
pub(crate) fn address(core: &Core) -> Result<u64, Error> {
    let own = core.texel_swizzles.ensure(|| {
        let len = u64::from(TEXTURES) * 4;
        let own = OwnBuffer::make(core, OwnKind::TexelSwizzles, len)?;
        // SAFETY: the mapping spans the `len` bytes, which nothing else reads or writes yet.
        unsafe { own.host().get().write_bytes(0, len as usize) };
        Ok(own)
    })?;
    Ok(own.address)
}

/// Writes index `index`'s entry, `swizzle`, where the table is made: every entry of one that is
/// not is each channel's own. The caller holds the grants' lock (`Arrays::place_texels`,
/// `Arrays::vacate_texels`), and no work in flight reaches a texture buffer at the index.
pub(crate) fn write(table: &Table, index: u32, swizzle: TexelSwizzle) {
    if let Some(own) = table.get().filter(|_| index < TEXTURES) {
        // SAFETY: the entry is the table's, mapped and 4-byte aligned; the grants' lock is held,
        // so no other thread writes it, and the caller's contract keeps the GPU from it.
        unsafe {
            let entry = own.host().at(4 * u64::from(index)).cast::<u32>();
            entry.write_volatile(swizzle.0);
        }
    }
}
