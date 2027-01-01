//! What the device answers a texture's plan (`crate::texture`'s `plan`), kept for the device's
//! life, so that a make asks the device and walks the profile once per class of texture rather
//! than once per texture.
//!
//! Two maps, each of a fixed capacity, the least recently used entry forgotten past it
//! ([`Lru`]):
//!
//! - the image format query's answer (`vkGetPhysicalDeviceImageFormatProperties2`) to each query
//!   asked: its format, image type, tiling, usage, flags and the formats the image lists, the
//!   whole of what the query reads ([`ImageQuery`]), so that no other structure can be chained
//!   to a query the map answers; and
//! - the part of a plan the device profile alone decides (its form, the formats its image lists
//!   and whether it is extended for their storage: `crate::texture`'s `form` and `listed`), for
//!   each pixel format, texture type, usage, swizzle, sample count and extension asked
//!   ([`FormKey`]), the descriptor's fields those read; and the form alone for each class of view
//!   of a texture's image, which lists no formats. A form the profile refuses is not kept: its
//!   refusal is asked again.
//!
//! Neither holds anything that depends on an image or its memory: the extent, levels and layers
//! of each texture are compared against the kept answer's limits at each make, and memory
//! requirements are asked per image. The image format query is a property of the physical device
//! and of its arguments; the specification states no sentence that its answer is constant, but
//! calls such queries invariant in passing (section 5.2, Devices, of a device group's physical
//! devices), and the runtime already relied on its answer holding between a plan and the
//! `vkCreateImage` that follows it.
//!
//! A lookup holds the map's lock for a hash lookup and a clone of the entry; a miss asks the
//! device or the profile with no lock held, then keeps the answer under the lock, which a keep past
//! the capacity holds for one scan of the entries to find the least recently used.
//! [`Gauges::texture_facts`](crate::Gauges::texture_facts) counts the entries of both maps, and the
//! device's teardown forgets them.

use crate::counters::{Counters, Gauge};
use crate::device::{lock, Core};
use crate::kernel_map::Lru;
use crate::texture::Plan;
use ash::vk;
use metal2vulkan::metal::{PixelFormat, TextureSwizzleChannels, TextureType, TextureUsage};
use std::sync::Mutex;

/// The image format query answers the device keeps.
pub(crate) const QUERY_ENTRIES: usize = 4096;
/// The forms the device keeps.
pub(crate) const FORM_ENTRIES: usize = 1024;

/// One image format query: everything `vkGetPhysicalDeviceImageFormatProperties2` reads of it.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct ImageQuery {
    pub(crate) format: vk::Format,
    pub(crate) ty: vk::ImageType,
    pub(crate) tiling: vk::ImageTiling,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) flags: vk::ImageCreateFlags,
    /// The formats the image lists for its views (`VkImageFormatListCreateInfo`), none where it
    /// lists none.
    pub(crate) view_formats: Vec<vk::Format>,
}

impl ImageQuery {
    /// The device's answer to the query, asked now: what it makes of such an image, `None` where
    /// it makes none.
    pub(crate) fn ask(&self, instance: &ash::Instance, physical: vk::PhysicalDevice) -> Answer {
        (self.answer(instance, physical, None).ok()).map(|(_, made)| made)
    }

    /// The device's answer for such an image over memory shared through `handle`, asked now and
    /// not kept: what it says of that memory, and what it makes of the image, or the query's
    /// error. An image of a DRM format modifier's tiling is asked for `modifier`; one of another
    /// tiling reads none.
    pub(crate) fn external(
        &self,
        core: &Core,
        handle: vk::ExternalMemoryHandleTypeFlags,
        modifier: u64,
    ) -> Result<(vk::ExternalMemoryProperties, vk::ImageFormatProperties), vk::Result> {
        self.answer(core.instance.vk(), core.physical, Some((handle, modifier)))
    }

    /// [`ask`](Self::ask)'s answer, or, with a handle type and a modifier,
    /// [`external`](Self::external)'s.
    pub(crate) fn answer(
        &self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        shared: Option<(vk::ExternalMemoryHandleTypeFlags, u64)>,
    ) -> Result<(vk::ExternalMemoryProperties, vk::ImageFormatProperties), vk::Result> {
        let (handle, modifier) = shared.unwrap_or_default();
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&self.view_formats);
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
        let mut modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(self.format)
            .ty(self.ty)
            .tiling(self.tiling)
            .usage(self.usage)
            .flags(self.flags);
        if !self.view_formats.is_empty() {
            info = info.push_next(&mut list);
        }
        if self.tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
            info = info.push_next(&mut modifier);
        }
        let mut memory = vk::ExternalImageFormatProperties::default();
        let mut made = vk::ImageFormatProperties2::default();
        if shared.is_some() {
            info = info.push_next(&mut external);
            made = made.push_next(&mut memory);
        }
        // SAFETY: the physical device is the instance's, which is Vulkan 1.3; a handle's extension
        // is enabled where a caller names one, and the modifier extension where the tiling is a
        // modifier's.
        unsafe {
            instance.get_physical_device_image_format_properties2(physical, &info, &mut made)
        }?;
        let made = made.image_format_properties;
        Ok((memory.external_memory_properties, made))
    }
}

/// The image format query's answer: what the device makes of such an image, `None` where it makes
/// none.
pub(crate) type Answer = Option<vk::ImageFormatProperties>;

/// What a plan's profile-decided part reads of a descriptor and its usage
/// (`crate::texture`'s `form` and `listed`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FormKey {
    pub(crate) pixel_format: PixelFormat,
    pub(crate) texture_type: TextureType,
    /// The usage taken (Metal's unknown usage already its four bits).
    pub(crate) usage: TextureUsage,
    pub(crate) swizzle: TextureSwizzleChannels,
    pub(crate) sample_count: u32,
    /// Whether the plan is extended for its views' storage where it takes it (`Plan::extended`),
    /// or `None` for the form alone, a view's of another texture's image.
    pub(crate) extend: Option<bool>,
}

/// The device's kept answers ([module docs](self)).
pub(crate) struct Facts {
    queries: Mutex<Lru<ImageQuery, Answer>>,
    forms: Mutex<Lru<FormKey, Plan>>,
}

impl Facts {
    /// Empty maps of [`QUERY_ENTRIES`] and [`FORM_ENTRIES`].
    pub(crate) fn new() -> Facts {
        Facts::of(QUERY_ENTRIES, FORM_ENTRIES)
    }

    /// Empty maps of `queries` and `forms` entries.
    pub(crate) fn of(queries: usize, forms: usize) -> Facts {
        Facts {
            queries: Mutex::new(Lru::new(queries)),
            forms: Mutex::new(Lru::new(forms)),
        }
    }

    /// The answer to `query`: the one kept, or `ask`'s, asked with no lock held and kept now.
    pub(crate) fn query(
        &self,
        query: &ImageQuery,
        counters: Option<&Counters>,
        ask: impl FnOnce() -> Answer,
    ) -> Answer {
        if let Some(answer) = lock(&self.queries).get(query, ()) {
            return answer;
        }
        let answer = ask();
        let (kept, gone) = lock(&self.queries).keep(query.clone(), answer, ());
        rise(counters, gone.is_none());
        kept
    }

    /// The form of `key`: the one kept, or `make`'s, made with no lock held and kept where the
    /// profile makes one; a refusal is not kept.
    pub(crate) fn form<E>(
        &self,
        key: FormKey,
        counters: Option<&Counters>,
        make: impl FnOnce() -> Result<Plan, E>,
    ) -> Result<Plan, E> {
        if let Some(plan) = lock(&self.forms).get(&key, ()) {
            return Ok(plan);
        }
        let plan = make()?;
        let (kept, gone) = lock(&self.forms).keep(key, plan, ());
        rise(counters, gone.is_none());
        Ok(kept)
    }

    /// Forgets every entry, at the device's end.
    pub(crate) fn clear(&self, counters: &Counters) {
        let queries = lock(&self.queries).clear().len();
        let forms = lock(&self.forms).clear().len();
        for _ in 0..queries + forms {
            counters.fall(Gauge::TextureFacts);
        }
    }

    /// For the device tests: the entries each map holds, the queries' then the forms'.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn held(&self) -> (usize, usize) {
        (lock(&self.queries).len(), lock(&self.forms).len())
    }

    /// For the device tests: at most `queries` and `forms` entries from now on, set before any
    /// texture is made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_caps(&self, queries: usize, forms: usize) {
        lock(&self.queries).set_cap(queries);
        lock(&self.forms).set_cap(forms);
    }
}

/// One more entry in [`Gauges::texture_facts`](crate::Gauges::texture_facts) where `new`: a keep
/// beside the others, not in place of the least recently used or of the entry another thread kept
/// first. A device's maps count; a map made for a comparison (`counters` `None`) does not.
fn rise(counters: Option<&Counters>, new: bool) {
    if let (Some(counters), true) = (counters, new) {
        counters.rise(Gauge::TextureFacts);
    }
}
