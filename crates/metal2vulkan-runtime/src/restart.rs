//! Where an encoder's indexed strips and lists restart
//! ([`RenderCommandEncoder::set_primitive_restart`](crate::RenderCommandEncoder::set_primitive_restart)),
//! and `VK_EXT_primitive_restart_index`, which ash 0.38 does not bind: its feature structure and
//! its entry point, declared from the specification. The declarations go once ash binds the
//! extension.
//!
//! Metal's documented strips restart at the all-ones index of their index type, as Vulkan's with
//! primitive restart enabled do: an encoder that asks for nothing else records what it did before
//! this. Another index is dynamic state of the command buffer that every bind of an index buffer
//! takes away (`vkCmdSetPrimitiveRestartIndexEXT`), so the command buffer keeps the two together
//! (`Building::restart_needed`). A list restarts under the same enable and the same index, where the
//! device has `VK_EXT_primitive_topology_list_restart`; Metal's does in a pass of its private OpenGL
//! mode alone.

use std::ffi::{c_void, CStr};

use ash::vk;
use metal2vulkan::metal::IndexType;

/// The extension's name.
pub(crate) const NAME: &CStr = c"VK_EXT_primitive_restart_index";

/// Where the indexed strips and lists an encoder draws from now on restart
/// ([`RenderCommandEncoder::set_primitive_restart`](crate::RenderCommandEncoder::set_primitive_restart)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrimitiveRestart {
    /// At the all-ones index of the draw's index type, `0xffff` or `0xffffffff`: Metal's documented
    /// behaviour, and every new encoder's.
    #[default]
    AllOnes,
    /// At this index alone, or at the all-ones index of a draw's type that is less: every other
    /// index is a vertex, the all-ones one too. Metal's `setPrimitiveRestartEnabled:index:` with
    /// `YES`, which Apple does not declare in its headers (SPI).
    Index(u32),
    /// As [`AllOnes`](Self::AllOnes), and in lists too: at the all-ones index of the draw's index
    /// type a list of points, lines or triangles leaves out that index and the vertices of the
    /// primitive it cuts short, and starts its next primitive after it. It is what a Metal encoder
    /// draws by until it is told another index, and after `setPrimitiveRestartEnabled:` with `YES`,
    /// in a render pass whose descriptor has `setOpenGLModeEnabled:` with `YES` (SPI, which OpenGL on
    /// Metal sets); in every other pass Metal's lists do not restart. The runtime's
    /// [`RenderPassDescriptor`](crate::RenderPassDescriptor) has no such flag: a caller with such a
    /// pass sets this on each of its encoders
    /// ([`Device::supports_primitive_restart_in_lists`](crate::Device::supports_primitive_restart_in_lists)).
    AllOnesInLists,
    /// As [`Index`](Self::Index), and in lists too, as
    /// [`AllOnesInLists`](Self::AllOnesInLists) restarts them: Metal's
    /// `setPrimitiveRestartEnabled:index:` with `YES` in a pass of that mode.
    IndexInLists(u32),
    /// Nowhere: every index is a vertex. In a pass of OpenGL mode
    /// ([`AllOnesInLists`](Self::AllOnesInLists)) it is Metal's `setPrimitiveRestartEnabled:index:`
    /// with `NO`, whatever its index, and its `setPrimitiveRestartEnabled:` with `NO`. In any other
    /// pass it has no counterpart.
    Never,
}

/// The all-ones index of `index_type`.
pub(crate) fn all_ones(index_type: IndexType) -> u32 {
    match index_type {
        IndexType::UInt16 => u32::from(u16::MAX),
        IndexType::UInt32 => u32::MAX,
    }
}

impl PrimitiveRestart {
    /// The index a draw of `index_type` restarts at where Vulkan restarts it at another without
    /// `vkCmdSetPrimitiveRestartIndexEXT`: less than the type's all ones, so a value of the type
    /// (`VUID-vkCmdDrawIndexed-primitiveRestartIndex-12401`).
    pub(crate) fn own(self, index_type: IndexType) -> Option<u32> {
        match self {
            PrimitiveRestart::Index(at) | PrimitiveRestart::IndexInLists(at) => {
                Some(at).filter(|&at| at < all_ones(index_type))
            }
            PrimitiveRestart::AllOnes
            | PrimitiveRestart::AllOnesInLists
            | PrimitiveRestart::Never => None,
        }
    }

    /// Whether an indexed draw of a strip, where `strip`, or of a list restarts at all.
    pub(crate) fn restarts(self, strip: bool) -> bool {
        match self {
            PrimitiveRestart::AllOnes | PrimitiveRestart::Index(_) => strip,
            PrimitiveRestart::AllOnesInLists | PrimitiveRestart::IndexInLists(_) => true,
            PrimitiveRestart::Never => false,
        }
    }

    /// Whether lists restart too.
    pub(crate) fn in_lists(self) -> bool {
        self.restarts(false)
    }
}

/// No Metal counterpart: `VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT`, which ash 0.38 does
/// not declare, as the floor reads and enables it ([`Features`](crate::floor::Features)).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RestartIndexFeatures {
    s_type: vk::StructureType,
    pub(crate) p_next: *mut c_void,
    /// `primitiveRestartIndex`.
    pub primitive_restart_index: vk::Bool32,
}

// SAFETY: plain data; the chain pointer is cleared once the structure is read, as ash's
// structures' are.
unsafe impl Send for RestartIndexFeatures {}
// SAFETY: as above.
unsafe impl Sync for RestartIndexFeatures {}
// SAFETY: it starts with `sType` and `pNext`, as the chain requires.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for RestartIndexFeatures {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for RestartIndexFeatures {}

impl Default for RestartIndexFeatures {
    fn default() -> RestartIndexFeatures {
        RestartIndexFeatures {
            // `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_RESTART_INDEX_FEATURES_EXT`.
            s_type: vk::StructureType::from_raw(1_000_678_000),
            p_next: std::ptr::null_mut(),
            primitive_restart_index: vk::FALSE,
        }
    }
}

/// `vkCmdSetPrimitiveRestartIndexEXT`.
pub(crate) type SetRestartIndex = unsafe extern "system" fn(vk::CommandBuffer, u32);

/// `device`'s `vkCmdSetPrimitiveRestartIndexEXT`; `None` where it is missing.
///
/// # Safety
///
/// `device` was made from `instance` with the extension enabled.
pub(crate) unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Option<SetRestartIndex> {
    let name = c"vkCmdSetPrimitiveRestartIndexEXT";
    // SAFETY: the caller's contract; the pointer is the entry point of its name, whose signature the
    // type declares from the specification.
    unsafe {
        std::mem::transmute::<vk::PFN_vkVoidFunction, Option<SetRestartIndex>>((instance
            .fp_v1_0()
            .get_device_proc_addr)(
            device,
            name.as_ptr(),
        ))
    }
}

/// The structure's size and members' offsets, as the specification's C declaration lays them out
/// on a 64-bit target.
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<RestartIndexFeatures>() == 24);
    assert!(offset_of!(RestartIndexFeatures, p_next) == 8);
    assert!(offset_of!(RestartIndexFeatures, primitive_restart_index) == 16);
};

#[cfg(test)]
mod tests {
    use super::PrimitiveRestart::{self, AllOnes, AllOnesInLists, Index, IndexInLists, Never};
    use metal2vulkan::metal::IndexType::{UInt16, UInt32};

    /// The indices a draw restarts at that are not its type's all ones, which alone take
    /// `VK_EXT_primitive_restart_index`: each less than the type's all ones, so a value of the type.
    #[test]
    fn an_index_of_its_own_is_less_than_the_type_s_all_ones() {
        assert_eq!(PrimitiveRestart::default(), AllOnes);
        for (restart, narrow, wide) in [
            (AllOnes, None, None),
            (AllOnesInLists, None, None),
            (Never, None, None),
            (Index(0), Some(0), Some(0)),
            (Index(3), Some(3), Some(3)),
            (Index(0xfffe), Some(0xfffe), Some(0xfffe)),
            (Index(0xffff), None, Some(0xffff)),
            (Index(0x1_0003), None, Some(0x1_0003)),
            (Index(0xffff_fffe), None, Some(0xffff_fffe)),
            (Index(u32::MAX), None, None),
        ] {
            assert_eq!(restart.own(UInt16), narrow, "{restart:?}, 16 bits");
            assert_eq!(restart.own(UInt32), wide, "{restart:?}, 32 bits");
            if let Index(at) = restart {
                let lists = IndexInLists(at);
                assert_eq!(lists.own(UInt16), narrow, "{lists:?}, 16 bits");
                assert_eq!(lists.own(UInt32), wide, "{lists:?}, 32 bits");
            }
        }
    }

    /// Lists restart under [`AllOnesInLists`] and [`IndexInLists`] alone, strips under all but
    /// [`Never`].
    #[test]
    fn a_list_restarts_under_the_values_for_lists_alone() {
        for (restart, strip, list) in [
            (AllOnes, true, false),
            (Index(3), true, false),
            (AllOnesInLists, true, true),
            (IndexInLists(3), true, true),
            (IndexInLists(u32::MAX), true, true),
            (Never, false, false),
        ] {
            assert_eq!(
                [true, false].map(|of| restart.restarts(of)),
                [strip, list],
                "{restart:?}"
            );
        }
    }
}
