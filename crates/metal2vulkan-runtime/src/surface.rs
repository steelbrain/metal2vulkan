//! Exported surfaces: a picture's planes as textures whose memory the consumer shares with
//! another API through one handle ([`Device::new_exported_surface`]), such as a video decoder
//! that writes decoded pictures into it, or an encoder that reads the pictures rt renders. Metal
//! has no counterpart, as it has none of exports: the consumer's own path.
//!
//! The surface takes one of two forms, decided at its make by the device's queries alone:
//!
//! - **In place.** Each plane's texture is a linear image in the shared memory, laid where the
//!   answer says. A dma-buf's planes are images of the DRM format modifier
//!   `DRM_FORMAT_MOD_LINEAR` (`VK_EXT_image_drm_format_modifier`), each on its own dedicated
//!   import of the surface's memory, which is freed once the imports and the handle exist, as the
//!   imports and the handle hold its payload. Where the consumer names the modifiers it can take
//!   ([`SurfaceSpec::modifiers`]), a dma-buf's one plane is instead an image of one of them that
//!   the device lists for the plane's format and usages, the driver choosing among them, bound at
//!   the first byte of one exportable allocation dedicated to it, laid as the driver lays that
//!   modifier's memory planes ([`Query::modifier_image`]). An opaque handle's planes are `LINEAR`
//!   images bound in one exportable allocation that holds no buffer. Each image's own tiling holds what the
//!   device's optimal image of its format has for its usage ([`held_usage`]); one that renders
//!   through `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` alone ([`linear_alone`]) is
//!   marked: it renders in place in a pass of such images, and through its stand-in, an optimal
//!   image of the runtime's, in a pass that mixes it with another attachment
//!   (`crate::pass::StandIn`).
//! - **The copy form.** The surface is an exported block ([`Device::new_exported_block`]) and
//!   each plane's texture is a texture over a buffer in it ([`Buffer::new_texture`]), an optimal
//!   image the submissions copy the bytes into and back (`crate::over`). The answer names why
//!   ([`SurfaceCopy`]).
//!
//! Both forms lay the planes alike: one pitch for every plane, and each plane at an exact start.

use crate::block::Block;
use crate::buffer::Buffer;
#[cfg(unix)]
use crate::counters::Gauge;
use crate::counters::{Metric, Part};
use crate::device::{lock, Core, Device};
use crate::error::{Error, Gap, Limit, Refusal};
use crate::export::{Export, ExportHandle};
use crate::floor::DriverBug;
use crate::handed::{Aliases, Handed};
use crate::hazard::HeapId;
use crate::memory;
use crate::texture::{Backing, SurfaceImage, Texture, TextureDescriptor};
use crate::times::host_time;
use ash::vk;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

/// For the device tests: ends an in-place make's step `name` on this thread (the test-only `steps` module).
macro_rules! step {
    ($name:literal) => {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        steps::mark($name);
    };
}

/// For the device tests: the steps of the latest surface make on this thread, each its name and
/// the nanoseconds of [`host_time`] since the step before it, in order. A step taken more than once
/// (one per plane) is listed each time.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) mod steps {
    use crate::times::host_time;
    use std::cell::RefCell;

    thread_local! {
        static STEPS: RefCell<(u64, Vec<(&'static str, u64)>)> =
            const { RefCell::new((0, Vec::new())) };
    }

    /// Starts a make's steps.
    pub(crate) fn begin() {
        crate::submit::waits::take();
        STEPS.with(|steps| {
            let mut steps = steps.borrow_mut();
            steps.0 = host_time();
            steps.1.clear();
        });
    }

    /// Ends the step `name`.
    pub(crate) fn mark(name: &'static str) {
        STEPS.with(|steps| {
            let mut steps = steps.borrow_mut();
            let now = host_time();
            let took = now.saturating_sub(steps.0);
            steps.0 = now;
            steps.1.push((name, took));
        });
    }

    /// The latest make's steps.
    pub(crate) fn taken() -> Vec<(&'static str, u64)> {
        STEPS.with(|steps| steps.borrow().1.clone())
    }
}

/// The most planes a surface has: a DRM format's memory planes.
pub(crate) const MAX_PLANES: usize = 4;

/// The image usage a plane's image in place takes in every case: sampled, rendered, copied from
/// and into. Storage joins it where the query offers it.
const IN_PLACE_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// `DRM_FORMAT_MOD_LINEAR`.
const MOD_LINEAR: u64 = 0;

/// The tiling of a plane's image in place, in memory another API writes in place: linear, whose
/// texel layout the subresource layout states and which Vulkan takes as a host-accessible alias
/// in the general layout (section 12.11), or the DRM format modifier tiling, whose layout the
/// modifier and the driver's memory planes state to the other API. No value names
/// `VK_IMAGE_TILING_OPTIMAL`, and [`make_image`], the one maker of such an image, takes its
/// tiling from this type alone, so no path places an optimal image in that memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InPlaceTiling {
    /// `VK_IMAGE_TILING_LINEAR`: an opaque handle's planes.
    Linear,
    /// `VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT`: a dma-buf's planes, of `DRM_FORMAT_MOD_LINEAR`
    /// where the spec names no modifiers or none of them holds the plane, else of one of the
    /// consumer's modifiers ([`SurfaceSpec::modifiers`]), tiled or linear, as the driver chooses.
    DrmModifier,
}

impl InPlaceTiling {
    /// For the tests: every value.
    #[cfg(test)]
    pub(crate) const ALL: [InPlaceTiling; 2] = [InPlaceTiling::Linear, InPlaceTiling::DrmModifier];

    /// The tiling `handle`'s planes take in place.
    pub(crate) fn of(handle: ExportHandle) -> InPlaceTiling {
        match handle {
            ExportHandle::DmaBuf => InPlaceTiling::DrmModifier,
            _ => InPlaceTiling::Linear,
        }
    }

    /// Its Vulkan tiling.
    pub(crate) fn vk(self) -> vk::ImageTiling {
        match self {
            InPlaceTiling::Linear => vk::ImageTiling::LINEAR,
            InPlaceTiling::DrmModifier => vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
        }
    }
}

/// A plane's image in place, as `Query::plane` finds it.
struct PlaneImage {
    /// Every bit of `IN_PLACE_USAGE`, storage and the plan's usage that its tiling holds
    /// ([`held_usage`]) and the query offers, with the feedback usage where the plan asks it and
    /// the query offers it with the rest and the export features alike.
    usage: vk::ImageUsageFlags,
    /// Its view-format list: the plan's formats the tiling samples, none where the query refuses
    /// it.
    list: Vec<vk::Format>,
    /// Whether it renders as a linear colour attachment alone ([`linear_alone`]), so marked.
    linear: bool,
}

/// A dma-buf's one plane's image in one of the consumer's modifiers, as
/// [`Query::modifier_image`] finds it.
#[cfg(unix)]
struct ModifierImage {
    /// The usage every modifier of `modifiers` holds.
    usage: vk::ImageUsageFlags,
    /// Its view-format list, none where fewer than two formats sample in every modifier.
    list: Vec<vk::Format>,
    /// The modifiers the image is made with, the driver choosing, in the consumer's order, each
    /// with its memory planes.
    modifiers: Vec<(u64, u32)>,
}

/// No Metal counterpart: what [`Device::new_exported_surface`] makes. [`SurfaceSpec::new`]
/// makes one, and its fields are set after.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct SurfaceSpec<'a> {
    /// The handle the surface's memory is shared through.
    pub handle: ExportHandle,
    /// What the planes' one pitch is a multiple of: the other API's pitch rule (256 for a VA-API
    /// import, 4 for NVIDIA's opaque fd route, for instance). At least 1. An image of one of
    /// `modifiers` takes the driver's pitch instead.
    pub pitch_multiple: u64,
    /// What each plane's start after the first is a multiple of: the other API's rule. At least 1.
    pub start_multiple: u64,
    /// The planes, in their order in memory: at least one, at most four.
    pub planes: &'a [PlaneSpec],
    /// The DRM format modifiers the other API can take for the one plane's format, in its order
    /// (a Wayland compositor's `zwp_linux_dmabuf_feedback_v1` tranches, for one). Where any is
    /// listed, the plane's image is an image of one of them that the device lists for the
    /// plane's format and usages, the driver choosing among them, and where the device offers no
    /// such image, the surface takes the form it takes with none. Only a dma-buf of one plane
    /// takes them; none by default.
    pub modifiers: &'a [u64],
}

impl<'a> SurfaceSpec<'a> {
    /// No Metal counterpart: a spec of `planes` shared through `handle`, with multiples of 1 and
    /// no modifiers.
    pub fn new(handle: ExportHandle, planes: &'a [PlaneSpec]) -> SurfaceSpec<'a> {
        SurfaceSpec {
            handle,
            pitch_multiple: 1,
            start_multiple: 1,
            planes,
            modifiers: &[],
        }
    }
}

/// No Metal counterpart: one plane of a [`SurfaceSpec`].
#[derive(Clone, Copy, Debug)]
pub struct PlaneSpec {
    /// The plane's texture, as [`Buffer::new_texture`] takes it: 2D, of one level, sample and
    /// slice, of a color format of one texel an element.
    pub descriptor: TextureDescriptor,
    /// The texture's index, as for [`Device::new_texture`]; with none, a plane shaders read or
    /// write is reached through its views alone, each with an index of its own, as
    /// [`Device::new_texture_for_views`] makes a texture: the image under the textures a consumer
    /// makes over the plane as its views.
    pub index: Option<u32>,
    /// Rows of room below the plane's own rows, before the next plane's start.
    pub rows_below: u32,
}

/// No Metal counterpart: where a plane lies in the surface's memory, as the other API imports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    /// The plane's first byte's offset in the memory.
    pub offset: u64,
    /// The bytes from a row's first byte to the next row's: the surface's one pitch, or for a
    /// memory plane of a modifier's image, the driver's row pitch of that plane.
    pub row_pitch: u64,
}

/// No Metal counterpart: the form a surface took ([`Device::new_exported_surface`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceForm {
    /// Each plane's texture is a linear image in the shared memory.
    InPlace,
    /// Each plane's texture is a texture over a buffer in an exported block, copied, and why.
    Copy(SurfaceCopy),
}

/// No Metal counterpart: why a surface took the copy form, decided by the device's queries and
/// the images it made, or by a row of the driver-bug table.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceCopy {
    /// The driver-bug table's row for the device's driver makes the surface take the copy form
    /// ([`DriverBug`]): the driver's exported surfaces cannot be written by the other API in
    /// place.
    DriverBug(DriverBug),
    /// A dma-buf on a device without `VK_EXT_image_drm_format_modifier`.
    NoModifier,
    /// The plane's format in the handle's tiling (`DRM_FORMAT_MOD_LINEAR` for a dma-buf, `LINEAR`
    /// for an opaque handle) lacks sampling, rendering or either copy, or is not exportable and
    /// importable as the handle (`vkGetPhysicalDeviceImageFormatProperties2`).
    Tiling {
        /// The plane's index.
        plane: usize,
    },
    /// The plane's image is exported only in an allocation of its own
    /// (`VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT`), or, bound in the opaque handle's one
    /// allocation, requires one of its own.
    Dedicated {
        /// The plane's index.
        plane: usize,
    },
    /// The plane's image takes no row pitch that is the surface's one pitch: the driver's fixed
    /// pitch of an opaque handle's image differs from the first plane's or is not a multiple of
    /// the consumer's, or the driver refuses the pitch stated for a dma-buf's image.
    Pitch {
        /// The plane's index.
        plane: usize,
    },
    /// The plane's image does not lie at its exact start: off its memory alignment or inside the
    /// plane before it in the opaque handle's allocation, or an offset the driver refuses for a
    /// dma-buf's image.
    Start {
        /// The plane's index.
        plane: usize,
    },
    /// No memory type holds every plane's image.
    MemoryType,
    /// The plane's format in the handle's tiling lacks a usage the plane's texture asks that the
    /// optimal tiling holds (`ShaderWrite`'s storage, for one), or the image is not exportable
    /// and importable as the handle with it (`vkGetPhysicalDeviceImageFormatProperties2`).
    Usage {
        /// The plane's index.
        plane: usize,
    },
}

/// No Metal counterpart: what [`Device::new_exported_surface`] gives the consumer to pass to the
/// other API.
#[non_exhaustive]
#[derive(Debug)]
pub struct SurfaceExport {
    /// The memory's handle, its size and its type, as for an exported block.
    pub export: Export,
    /// Each plane's offset and pitch, in the spec's order. Plane 0 is at offset 0. For an image
    /// of one of the spec's modifiers, each memory plane of the modifier the driver chose
    /// (`VK_IMAGE_ASPECT_MEMORY_PLANE_i_BIT_EXT`), in order, its metadata planes among them, at
    /// the offset and row pitch the driver laid it (`vkGetImageSubresourceLayout`), all in the
    /// one handle's memory.
    pub planes: Vec<PlaneLayout>,
    /// The form the surface took.
    pub form: SurfaceForm,
    /// A dma-buf's DRM format modifier: the one the driver chose among the spec's modifiers,
    /// where the plane is an image of one, else `DRM_FORMAT_MOD_LINEAR` (0), in place or in the
    /// copy form. `None` for every other handle.
    pub modifier: Option<u64>,
}

/// No Metal counterpart: a picture's planes as textures over memory shared with another API
/// ([`Device::new_exported_surface`], and `Device::import_d3d11_surface` on Windows).
pub struct Surface {
    device: Device,
    /// The handle an exported surface's memory is shared through; `None` for an import.
    handle: Option<ExportHandle>,
    planes: Vec<Texture>,
    kind: Kind,
    /// Where its making completes, the point the other API's first access waits for
    /// ([`Surface::wait_until_ready`]): in place, its planes' ([`Work::create`]); in the copy
    /// form, its block's. `None` for a Direct3D 11 import, which Direct3D 11 made.
    ///
    /// [`Work::create`]: crate::submit::Work::create
    ready: Option<Arc<AtomicU64>>,
    /// The set of the resources over its memory (`crate::handed::Aliases`), which holds its
    /// pending release point ([`Surface::wait_for_release`]): in place, its planes' and its
    /// buffer's; in the copy form, its block's alone.
    #[cfg(target_os = "linux")]
    release: Arc<Aliases>,
}

/// The surface's form, and what its buffer is ([`Surface::buffer`]).
enum Kind {
    /// In place: the buffer's memory, and the buffer once it is made.
    InPlace(View),
    /// The copy form's block and its buffer, the surface's buffer.
    Copy(Block, Buffer),
    /// Imported planes, each in memory of its own (`Device::import_d3d11_surface`): no buffer.
    #[cfg(windows)]
    Imported,
}

/// An in-place surface's buffer: made at its first call, on the surface's own memory.
struct View {
    /// The surface's id in the hazard sets, which its planes and its buffer take as one
    /// ([`HeapId::unit`]).
    unit: Arc<HeapId>,
    /// The memory's length, the export's size.
    len: u64,
    state: Mutex<ViewState>,
    /// The planes' images and, once made, the buffer, which alias the memory: a part hands over
    /// each of them that lives with any one (`crate::handed::Aliases`).
    aliases: Arc<Aliases>,
}

/// What an in-place surface's buffer is made on, until it is made.
enum ViewState {
    Source(Source),
    Made(Buffer),
}

/// The memory an in-place surface's buffer is made on.
enum Source {
    /// The opaque handle's one allocation, which the planes are bound in, the handle and the
    /// memory type.
    Opaque(Arc<memory::Block>, ExportHandle, u32),
    /// The runtime's own fd of the dma-buf, and the memory type the planes' imports took.
    #[cfg(unix)]
    DmaBuf(std::os::fd::OwnedFd, u32),
    /// A dma-buf whose plane is an image of this modifier, which is not
    /// `DRM_FORMAT_MOD_LINEAR`: no buffer, as its bytes are not rows, and its allocation is
    /// dedicated to the image.
    #[cfg(unix)]
    Tiled(u64),
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface")
            .field("handle", &self.handle)
            .field("planes", &self.planes.len())
            .field("in_place", &!matches!(self.kind, Kind::Copy(..)))
            .finish()
    }
}

/// A plane's checked texture: its image format, the image usage its uses ask, whether its image
/// asks the feedback usage, the formats its views may take and its texel's bytes.
#[derive(Clone)]
pub(crate) struct PlanePlan {
    pub(crate) format: vk::Format,
    pub(crate) usage: vk::ImageUsageFlags,
    /// A draw may read an attachment of its own pass through the texture, on a device with the
    /// attachment feedback loop: its image takes the feedback usage where the handle's query
    /// offers it with the rest ([`Query::plane`]), else a draw reads it through its shadow.
    pub(crate) looped: bool,
    /// A pass renders the plane on a device without the attachment feedback loop: its image takes
    /// the input attachment usage where the handle's query offers it with the rest and its
    /// tiling's features hold the colour attachment ([`Query::plane`]), so a render pass object's
    /// subpass of the own inputs form takes it as its own input attachment (`crate::render_pass`);
    /// else a pass that attaches it takes the no inputs form.
    pub(crate) inputs: bool,
    pub(crate) view_formats: Vec<vk::Format>,
    pub(crate) texel: u64,
}

/// The greatest common divisor.
fn gcd(a: u64, b: u64) -> u64 {
    match b {
        0 => a,
        _ => gcd(b, a % b),
    }
}

/// The least common multiple of `values`, none of them 0; `None` past `u64`.
fn lcm(values: impl IntoIterator<Item = u64>) -> Option<u64> {
    values
        .into_iter()
        .try_fold(1u64, |all, v| (all / gcd(all, v)).checked_mul(v))
}

/// The planes laid at `pitch`: each start, and the end of the last plane's rows and room. Plane 0
/// at 0; each next one at the first multiple of `start_multiple` and of its texel at or past the
/// previous plane's start plus its rows and room.
fn lay(spec: &SurfaceSpec<'_>, plans: &[PlanePlan], pitch: u64) -> Option<(Vec<u64>, u64)> {
    let mut starts = Vec::with_capacity(spec.planes.len());
    let mut end = 0u64;
    for (plane, plan) in spec.planes.iter().zip(plans) {
        let start = match starts.is_empty() {
            true => 0,
            false => end.checked_next_multiple_of(lcm([spec.start_multiple, plan.texel])?)?,
        };
        let rows = u64::from(plane.descriptor.height).checked_add(u64::from(plane.rows_below))?;
        end = start.checked_add(pitch.checked_mul(rows)?)?;
        starts.push(start);
    }
    Some((starts, end))
}

/// The device's image format queries for a plane in place.
struct Query<'a> {
    instance: &'a ash::Instance,
    physical: vk::PhysicalDevice,
    handle: ExportHandle,
    /// The device enabled `linearColorAttachment` (`Core::linear_attachments`).
    linear_attachments: bool,
}

impl Query<'_> {
    /// A query of `core`'s device for planes shared through `handle`.
    fn new(core: &Core, handle: ExportHandle) -> Query<'_> {
        Query {
            instance: core.instance.vk(),
            physical: core.physical,
            handle,
            linear_attachments: core.linear_attachments,
        }
    }

    /// The tiling the handle's planes take in place ([`InPlaceTiling`]).
    fn tiling(&self) -> vk::ImageTiling {
        InPlaceTiling::of(self.handle).vk()
    }

    /// The external memory features of an image of `format`, `usage` and view-format `list`
    /// (none where it has one entry or none), in the handle's tiling (a dma-buf's of
    /// `DRM_FORMAT_MOD_LINEAR`); `None` where the device makes no such image.
    fn external(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        list: &[vk::Format],
    ) -> Option<vk::ExternalMemoryFeatureFlags> {
        (self.answer(format, usage, list, MOD_LINEAR)).map(|(features, _)| features)
    }

    /// [`external`](Self::external)'s answer for a dma-buf's image of `modifier`, with the
    /// largest extent the device makes such an image of (`maxExtent`).
    fn answer(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        list: &[vk::Format],
        modifier: u64,
    ) -> Option<(vk::ExternalMemoryFeatureFlags, vk::Extent3D)> {
        let mut external =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(self.handle.vk());
        let mut formats = vk::ImageFormatListCreateInfo::default().view_formats(list);
        let mut modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(self.tiling())
            .usage(usage)
            .push_next(&mut external);
        if list.len() > 1 {
            info = info
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                .push_next(&mut formats);
        }
        if self.handle == ExportHandle::DmaBuf {
            info = info.push_next(&mut modifier);
        }
        let mut external_out = vk::ExternalImageFormatProperties::default();
        let mut out = vk::ImageFormatProperties2::default().push_next(&mut external_out);
        // SAFETY: `physical` is `instance`'s, the handle's extensions are enabled, and a dma-buf's
        // query runs where the device enabled the modifier extension.
        let answer = unsafe {
            (self.instance).get_physical_device_image_format_properties2(
                self.physical,
                &info,
                &mut out,
            )
        };
        let extent = out.image_format_properties.max_extent;
        answer.ok().map(|()| {
            let features = (external_out.external_memory_properties).external_memory_features;
            (features, extent)
        })
    }

    /// The format features of `format` in the handle's tiling, its image's own (`LINEAR`'s for an
    /// opaque handle, the `DRM_FORMAT_MOD_LINEAR` modifier's for a dma-buf, none where the device
    /// lists no such modifier for the format), and in the optimal tiling.
    fn features(&self, format: vk::Format) -> (vk::FormatFeatureFlags2, vk::FormatFeatureFlags2) {
        let (tilings, optimal) = self.tilings(format);
        (tilings.of(InPlaceTiling::of(self.handle)), optimal)
    }

    /// The format features of `format` in the two tilings of a plane's image in place
    /// ([`TilingFeatures`]; the modifier's are asked for a dma-buf alone, none for an opaque
    /// handle), and in the optimal tiling.
    fn tilings(&self, format: vk::Format) -> (TilingFeatures, vk::FormatFeatureFlags2) {
        let mut three = vk::FormatProperties3::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut three);
        // SAFETY: `physical` is `instance`'s, which is Vulkan 1.3.
        unsafe {
            (self.instance).get_physical_device_format_properties2(
                self.physical,
                format,
                &mut properties,
            )
        };
        let (linear, optimal) = (three.linear_tiling_features, three.optimal_tiling_features);
        let modifier = (self.modifiers(format).iter())
            .find(|entry| entry.drm_format_modifier == MOD_LINEAR)
            .map_or(vk::FormatFeatureFlags2::empty(), |entry| {
                entry.drm_format_modifier_tiling_features
            });
        (TilingFeatures { linear, modifier }, optimal)
    }

    /// The DRM format modifiers the device lists for `format`, each with its memory planes and
    /// its tiling features (`VkDrmFormatModifierPropertiesList2EXT`); none for an opaque handle.
    fn modifiers(&self, format: vk::Format) -> Vec<vk::DrmFormatModifierProperties2EXT> {
        if self.handle != ExportHandle::DmaBuf {
            return Vec::new();
        }
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: as above; a dma-buf's query runs where the device enabled the modifier
        // extension.
        unsafe {
            (self.instance).get_physical_device_format_properties2(
                self.physical,
                format,
                &mut properties,
            )
        };
        let mut entries = vec![
            vk::DrmFormatModifierProperties2EXT::default();
            list.drm_format_modifier_count as usize
        ];
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default()
            .drm_format_modifier_properties(&mut entries);
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: as above; `entries` holds the count the device answered.
        unsafe {
            (self.instance).get_physical_device_format_properties2(
                self.physical,
                format,
                &mut properties,
            )
        };
        let written = list.drm_format_modifier_count as usize;
        entries.truncate(written);
        entries
    }

    /// The plane's image in place; `Err` with the copy form's reason.
    fn plane(&self, at: usize, plan: &PlanePlan) -> Result<PlaneImage, SurfaceCopy> {
        let wanted = IN_PLACE_USAGE | vk::ImageUsageFlags::STORAGE | plan.usage;
        let (own, optimal) = self.features(plan.format);
        let (tiling, attachments) = (self.tiling(), self.linear_attachments);
        let held = held_usage(plan.format, wanted, own, optimal, tiling, attachments);
        let offered = usage_bits(held)
            .filter(|&bit| self.external(plan.format, bit, &[]).is_some())
            .fold(vk::ImageUsageFlags::empty(), |all, bit| all | bit);
        if !offered.contains(IN_PLACE_USAGE) {
            return Err(SurfaceCopy::Tiling { plane: at });
        }
        usage_verdict(at, plan.usage, offered)?;
        let tiling = InPlaceTiling::of(self.handle);
        let mut list = view_list(&plan.view_formats, tiling, |format| self.tilings(format).0);
        let features = match self.external(plan.format, offered, &list) {
            Some(features) => features,
            None => {
                list.clear();
                match self.external(plan.format, offered, &list) {
                    Some(features) => features,
                    None => return Err(SurfaceCopy::Tiling { plane: at }),
                }
            }
        };
        tiling_verdict(at, offered, features)?;
        let alone = linear_alone(offered, own);
        let looped = offered | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        let keeps = |features| tiling_verdict(at, looped, features).is_ok();
        if plan.looped && self.external(plan.format, looped, &list).is_some_and(keeps) {
            return Ok(PlaneImage {
                usage: looped,
                list,
                linear: alone,
            });
        }
        let inputs = offered | vk::ImageUsageFlags::INPUT_ATTACHMENT;
        let rendered = offered.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) && !alone;
        let keeps = |features| tiling_verdict(at, inputs, features).is_ok();
        if plan.inputs && rendered && self.external(plan.format, inputs, &list).is_some_and(keeps) {
            return Ok(PlaneImage {
                usage: inputs,
                list,
                linear: alone,
            });
        }
        Ok(PlaneImage {
            usage: offered,
            list,
            linear: alone,
        })
    }

    /// The image of a dma-buf's one plane, of `descriptor` and `plan`, in one of the consumer's
    /// `modifiers`: the modifiers, in the consumer's order, that the device lists for the plane's
    /// format whose tiling features hold [`IN_PLACE_USAGE`] and the plane's usage, as an image
    /// in place holds them ([`held_usage`]: the optimal tiling's features for each usage, the
    /// colour attachment feature itself), and whose image of each usage bit the image format
    /// query makes, exportable and importable. Every modifier of the list that the image is made
    /// with must hold its usage, flags and view formats
    /// (`VUID-VkImageDrmFormatModifierListCreateInfoEXT-pDrmFormatModifiers-02263`), so one
    /// usage and one view list serve them all: the usage they all hold, storage among it only
    /// where each holds it, and the plan's view formats that each modifier samples (a view's
    /// format features are its format's of the image's modifier), none where fewer than two do.
    /// A modifier whose image of that usage and list the query refuses, or whose largest image
    /// (`maxExtent`) is narrower or shorter than the plane, is left out; one whose largest image
    /// is the plane's size is kept. Where none takes the list, the list is dropped and each is
    /// asked again without it. The feedback loop's usage joins where the plan asks it and every
    /// modifier left takes it, else the input attachment's, likewise. Each modifier comes with
    /// its memory planes. `None` where no modifier holds the plane: the surface then takes the
    /// form it takes without modifiers. Allocations dedicated to the image are no bar: the
    /// image always takes one.
    #[cfg(unix)]
    fn modifier_image(
        &self,
        descriptor: &TextureDescriptor,
        plan: &PlanePlan,
        modifiers: &[u64],
    ) -> Option<ModifierImage> {
        let listed = self.modifiers(plan.format);
        let (_, optimal) = self.tilings(plan.format);
        let wanted = IN_PLACE_USAGE | vk::ImageUsageFlags::STORAGE | plan.usage;
        let needed = IN_PLACE_USAGE | plan.usage;
        let tiling = vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
        // Each modifier the device lists that holds the plane, with its planes and its usage.
        let mut held: Vec<(u64, u32, vk::ImageUsageFlags)> = Vec::new();
        for &modifier in modifiers {
            if held.iter().any(|&(m, ..)| m == modifier) {
                continue;
            }
            let Some(entry) = listed.iter().find(|e| e.drm_format_modifier == modifier) else {
                continue;
            };
            let own = entry.drm_format_modifier_tiling_features;
            let attachments = self.linear_attachments;
            let usage = held_usage(plan.format, wanted, own, optimal, tiling, attachments);
            let offered = usage_bits(usage)
                .filter(|&bit| self.answer(plan.format, bit, &[], modifier).is_some())
                .fold(vk::ImageUsageFlags::empty(), |all, bit| all | bit);
            if offered.contains(needed) {
                held.push((modifier, entry.drm_format_modifier_plane_count, offered));
            }
        }
        let usage = (held.iter()).fold(wanted, |all, &(_, _, offered)| all & offered);
        // The plan's view formats each modifier left samples.
        let samples = |format: vk::Format| {
            let theirs = self.modifiers(format);
            held.iter().all(|&(modifier, ..)| {
                theirs.iter().any(|e| {
                    e.drm_format_modifier == modifier
                        && (e.drm_format_modifier_tiling_features)
                            .contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE)
                })
            })
        };
        let mut list: Vec<vk::Format> = (plan.view_formats.iter().copied())
            .filter(|&format| samples(format))
            .collect();
        if list.len() < 2 {
            list.clear();
        }
        let both =
            vk::ExternalMemoryFeatureFlags::EXPORTABLE | vk::ExternalMemoryFeatureFlags::IMPORTABLE;
        let (width, height) = (descriptor.width, descriptor.height);
        let takes = |modifier: u64, usage: vk::ImageUsageFlags, list: &[vk::Format]| {
            self.answer(plan.format, usage, list, modifier)
                .is_some_and(|(features, extent)| {
                    features.contains(both) && extent.width >= width && extent.height >= height
                })
        };
        let kept = |list: &[vk::Format]| -> Vec<(u64, u32)> {
            (held.iter())
                .filter(|&&(modifier, ..)| takes(modifier, usage, list))
                .map(|&(modifier, planes, _)| (modifier, planes))
                .collect()
        };
        let mut chosen = kept(&list);
        if chosen.is_empty() && !list.is_empty() {
            list.clear();
            chosen = kept(&list);
        }
        if chosen.is_empty() {
            return None;
        }
        let all_take = |usage| chosen.iter().all(|&(m, _)| takes(m, usage, &list));
        let looped = usage | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        let inputs = usage | vk::ImageUsageFlags::INPUT_ATTACHMENT;
        let usage = if plan.looped && all_take(looped) {
            looped
        } else if plan.inputs && all_take(inputs) {
            inputs
        } else {
            usage
        };
        Some(ModifierImage {
            usage,
            list,
            modifiers: chosen,
        })
    }
}

/// The tiling features of `DRM_FORMAT_MOD_LINEAR` that `core`'s device lists for `format` with
/// one memory plane (`VkDrmFormatModifierPropertiesList2EXT`), the features of a texture over a
/// dma-buf's buffer as an explicit image of that modifier (`crate::texture`'s `check_over`);
/// `None` where it lists no such entry. Asked where the device enabled the modifier extension.
pub(crate) fn mod_linear_features(
    core: &Core,
    format: vk::Format,
) -> Option<vk::FormatFeatureFlags2> {
    let query = Query::new(core, ExportHandle::DmaBuf);
    (query.modifiers(format).into_iter())
        .find(|entry| entry.drm_format_modifier == MOD_LINEAR)
        .filter(|entry| entry.drm_format_modifier_plane_count == 1)
        .map(|entry| entry.drm_format_modifier_tiling_features)
}

/// A format's features in the two tilings a plane's image in place takes ([`InPlaceTiling`]): its
/// `LINEAR` tiling's (`VkFormatProperties3::linearTilingFeatures`), and its
/// `DRM_FORMAT_MOD_LINEAR` modifier's (`drmFormatModifierTilingFeatures`; none where the device
/// lists no such modifier for the format).
#[derive(Clone, Copy)]
pub(crate) struct TilingFeatures {
    pub(crate) linear: vk::FormatFeatureFlags2,
    pub(crate) modifier: vk::FormatFeatureFlags2,
}

impl TilingFeatures {
    /// The features of an image of `tiling`: for the modifier tiling, `DRM_FORMAT_MOD_LINEAR`'s,
    /// the one modifier a plane takes outside the consumer's list (a modifier of the list is
    /// asked of its own features, `Query::modifier_image`).
    pub(crate) fn of(self, tiling: InPlaceTiling) -> vk::FormatFeatureFlags2 {
        match tiling {
            InPlaceTiling::Linear => self.linear,
            InPlaceTiling::DrmModifier => self.modifier,
        }
    }
}

/// The view-format list of a plane's image in place in `tiling`: each of the plan's `formats`
/// whose features in that tiling (`features`) sample, as a view's format features are its
/// format's in its image's own tiling (Vulkan 12.6.1: a `LINEAR` image's, the format's
/// `linearTilingFeatures`; a modifier image's, the format's `drmFormatModifierTilingFeatures` of
/// the image's modifier); none where fewer than two remain, as a list of one format is the
/// image's own.
pub(crate) fn view_list(
    formats: &[vk::Format],
    tiling: InPlaceTiling,
    features: impl Fn(vk::Format) -> TilingFeatures,
) -> Vec<vk::Format> {
    let list: Vec<vk::Format> = (formats.iter().copied())
        .filter(|&format| {
            features(format)
                .of(tiling)
                .contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE)
        })
        .collect();
    match list.len() {
        0 | 1 => Vec::new(),
        _ => list,
    }
}

/// Plane `at`'s verdict on its usage: in place where the usage its image in place holds and
/// exports (`offered`) has each bit its texture asks (`asked`), else the copy form, whose texture
/// over the block's buffer is an optimal image of that usage ([`SurfaceCopy::Usage`]).
pub(crate) fn usage_verdict(
    at: usize,
    asked: vk::ImageUsageFlags,
    offered: vk::ImageUsageFlags,
) -> Result<(), SurfaceCopy> {
    if offered.contains(asked) {
        Ok(())
    } else {
        Err(SurfaceCopy::Usage { plane: at })
    }
}

/// Each bit of `usage`, lowest first.
fn usage_bits(usage: vk::ImageUsageFlags) -> impl Iterator<Item = vk::ImageUsageFlags> {
    (0..32)
        .map(|bit| vk::ImageUsageFlags::from_raw(1u32 << bit))
        .filter(move |&bit| usage.contains(bit))
}

/// The bits of `wanted` that a plane's image of `format` in place holds in its own tiling's format
/// features (`own`: the `LINEAR` tiling's for an opaque handle, the `DRM_FORMAT_MOD_LINEAR`
/// modifier's for a dma-buf): for each, what the device's optimal image of the format (`optimal`)
/// has for that usage in a view of the format ([`kept_features`](crate::texture::kept_features),
/// the storage atomic in `R32_UINT` and `R32_SINT` alone), and for the colour attachment usage
/// the colour attachment feature itself, as a view of that usage asks
/// (`VUID-VkImageViewCreateInfo-usage-08931`). That feature is the plain
/// `VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT`, or `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV`
/// where the device enabled `linearColorAttachment` (`linear_attachments`) and the image's
/// `tiling` is `LINEAR`. Vulkan sets that bit "for renderable color formats in the
/// linearTilingFeatures" alone, and a modifier's image is not `LINEAR`, so in a modifier's
/// features it holds nothing.
pub(crate) fn held_usage(
    format: vk::Format,
    wanted: vk::ImageUsageFlags,
    own: vk::FormatFeatureFlags2,
    optimal: vk::FormatFeatureFlags2,
    tiling: vk::ImageTiling,
    linear_attachments: bool,
) -> vk::ImageUsageFlags {
    type F = vk::FormatFeatureFlags2;
    let linear = linear_attachments && tiling == vk::ImageTiling::LINEAR;
    let own = match linear && own.contains(F::LINEAR_COLOR_ATTACHMENT_NV) {
        true => own | F::COLOR_ATTACHMENT,
        false => own,
    };
    usage_bits(wanted)
        .filter(|&bit| {
            let mut needs = optimal & crate::texture::kept_features(format, bit);
            if bit == vk::ImageUsageFlags::COLOR_ATTACHMENT {
                needs |= F::COLOR_ATTACHMENT;
            }
            own.contains(needs)
        })
        .fold(vk::ImageUsageFlags::empty(), |all, bit| all | bit)
}

/// Whether a plane's image of `usage`, of a format whose own tiling has the features `own`,
/// renders as a linear colour attachment alone: it renders, and `own` lacks the plain colour
/// attachment feature, so [`held_usage`] held it through
/// `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV`. Such an image is marked: a pass renders
/// it in place only beside other such images, and through its stand-in otherwise
/// (`crate::pass::StandIn`).
pub(crate) fn linear_alone(usage: vk::ImageUsageFlags, own: vk::FormatFeatureFlags2) -> bool {
    usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        && !own.contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT)
}

/// Whether plane `at`'s tiling holds it in place, from the query's answers: the usage it offers,
/// and the external memory features of an image of that usage. `Tiling` where it lacks one of
/// [`IN_PLACE_USAGE`] or is not both exportable and importable; `Dedicated` where it is exported
/// only in an allocation of its own.
pub(crate) fn tiling_verdict(
    at: usize,
    offered: vk::ImageUsageFlags,
    features: vk::ExternalMemoryFeatureFlags,
) -> Result<(), SurfaceCopy> {
    let both =
        vk::ExternalMemoryFeatureFlags::EXPORTABLE | vk::ExternalMemoryFeatureFlags::IMPORTABLE;
    if !offered.contains(IN_PLACE_USAGE) || !features.contains(both) {
        return Err(SurfaceCopy::Tiling { plane: at });
    }
    if features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY) {
        return Err(SurfaceCopy::Dedicated { plane: at });
    }
    Ok(())
}

/// What an opaque handle's layout reads of a plane's `LINEAR` image: its pitch and offset, its
/// requirement's size and alignment, and whether it requires an allocation of its own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlaneShape {
    pub(crate) row_pitch: u64,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) alignment: u64,
    pub(crate) requires: bool,
}

/// An opaque handle's one pitch: the first image's, where every image takes it, it is a multiple
/// of `multiple`, and none requires an allocation of its own (`Dedicated`); else `Pitch`.
pub(crate) fn opaque_pitch(shapes: &[PlaneShape], multiple: u64) -> Result<u64, SurfaceCopy> {
    let pitch = shapes.first().map_or(0, |shape| shape.row_pitch);
    for (at, shape) in shapes.iter().enumerate() {
        if shape.requires {
            return Err(SurfaceCopy::Dedicated { plane: at });
        }
        if shape.row_pitch != pitch || !pitch.is_multiple_of(multiple) {
            return Err(SurfaceCopy::Pitch { plane: at });
        }
    }
    Ok(pitch)
}

/// Whether an opaque handle's images lie at `starts`: each at its image's offset 0, on its
/// alignment, past the plane before's requirement; else `Start`.
pub(crate) fn opaque_starts(shapes: &[PlaneShape], starts: &[u64]) -> Result<(), SurfaceCopy> {
    for (at, (shape, &start)) in shapes.iter().zip(starts).enumerate() {
        let clear = at == 0 || starts[at - 1] + shapes[at - 1].size <= start;
        if shape.offset != 0 || !start.is_multiple_of(shape.alignment.max(1)) || !clear {
            return Err(SurfaceCopy::Start { plane: at });
        }
    }
    Ok(())
}

/// The memory type every plane's image takes, from each image's type `bits`: `private` where they
/// all take it, else the lowest of `device_local`'s, else the lowest; `None` where none.
pub(crate) fn type_of(bits: &[u32], private: u32, device_local: u32) -> Option<u32> {
    let bits = bits.iter().fold(u32::MAX, |all, b| all & b);
    match (bits, bits & device_local) {
        (0, _) => None,
        (bits, _) if bits & (1 << private) != 0 => Some(private),
        (_, 0) => Some(bits.trailing_zeros()),
        (_, local) => Some(local.trailing_zeros()),
    }
}

/// A plane image made for the surface, not yet bound.
struct Made {
    image: vk::Image,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    list: Vec<vk::Format>,
    needs: vk::MemoryRequirements,
    layout: vk::SubresourceLayout,
    requires: bool,
}

/// The DRM format modifier a dma-buf's plane image takes ([`make_image`]).
#[derive(Clone, Copy)]
enum Modifier<'a> {
    /// One of these, the driver choosing, at the layout it chooses
    /// (`VkImageDrmFormatModifierListCreateInfoEXT`).
    Listed(&'a [u64]),
    /// `DRM_FORMAT_MOD_LINEAR` at this offset and row pitch
    /// (`VkImageDrmFormatModifierExplicitCreateInfoEXT`): a dma-buf's, so on Unix alone.
    #[cfg(unix)]
    Stated(u64, u64),
}

/// `DRM_FORMAT_MOD_LINEAR` at the driver's layout.
const DRIVER_LINEAR: Modifier<'static> = Modifier::Listed(&[MOD_LINEAR]);

/// Makes a plane's image of `format`, `usage` and view-format `list`, external as `handle`, in
/// the handle's [`InPlaceTiling`]: for a dma-buf, of `modifier`. Its requirements and its first
/// memory plane's subresource layout come with it. Timed in
/// [`Metrics::image_creates`](crate::Metrics::image_creates).
///
/// # Safety
///
/// The device makes such an image ([`Query::plane`] or [`Query::modifier_image`] accepted it),
/// its extensions enabled.
unsafe fn make_image(
    core: &Core,
    descriptor: &TextureDescriptor,
    (format, usage, list): (vk::Format, vk::ImageUsageFlags, &[vk::Format]),
    handle: ExportHandle,
    modifier: Modifier<'_>,
) -> Result<Made, vk::Result> {
    let tiling = InPlaceTiling::of(handle);
    let dma = tiling == InPlaceTiling::DrmModifier;
    let (modifiers, stated) = match modifier {
        Modifier::Listed(modifiers) => (modifiers, None),
        #[cfg(unix)]
        Modifier::Stated(offset, row_pitch) => (&[][..], Some((offset, row_pitch))),
    };
    let (offset, row_pitch) = stated.unwrap_or((0, 0));
    let mut implicit =
        vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(modifiers);
    let layouts = [vk::SubresourceLayout {
        offset,
        size: 0,
        row_pitch,
        array_pitch: 0,
        depth_pitch: 0,
    }];
    let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(MOD_LINEAR)
        .plane_layouts(&layouts);
    let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle.vk());
    let mut formats = vk::ImageFormatListCreateInfo::default().view_formats(list);
    let aspect = match dma {
        true => vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
        false => vk::ImageAspectFlags::COLOR,
    };
    let mut info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: descriptor.width,
            height: descriptor.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(tiling.vk())
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        // An external image is made undefined (`VUID-VkImageCreateInfo-pNext-01443`).
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external);
    if !list.is_empty() {
        info = info
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .push_next(&mut formats);
    }
    if dma {
        info = match stated {
            Some(_) => info.push_next(&mut explicit),
            None => info.push_next(&mut implicit),
        };
    }
    let device = &core.device;
    let started = host_time();
    // SAFETY: the caller's contract.
    let image = unsafe { device.create_image(&info, None) }?;
    let created = host_time() - started;
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut needs = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    // SAFETY: the image is the device's.
    unsafe {
        device.get_image_memory_requirements2(
            &vk::ImageMemoryRequirementsInfo2::default().image(image),
            &mut needs,
        )
    };
    let bytes = needs.memory_requirements.size;
    (core.counters).timed(Part::ImageCreate, bytes, created, false);
    let sub = vk::ImageSubresource {
        aspect_mask: aspect,
        mip_level: 0,
        array_layer: 0,
    };
    // SAFETY: the image is linear, or of a modifier, whose memory plane 0 every modifier has.
    let layout = unsafe { device.get_image_subresource_layout(image, sub) };
    Ok(Made {
        image,
        format,
        usage,
        list: list.to_vec(),
        needs: needs.memory_requirements,
        layout,
        requires: dedicated.requires_dedicated_allocation == vk::TRUE,
    })
}

/// The memory type every plane's image takes ([`type_of`]).
fn common_type(core: &Core, made: &[Made]) -> Option<u32> {
    let bits: Vec<u32> = made.iter().map(|m| m.needs.memory_type_bits).collect();
    let private = core.memory_type(crate::MemoryClass::Private);
    type_of(&bits, private, core.device_local)
}

/// What the in-place forms make: each plane's image, bound, the export, and what the surface's
/// buffer is made on.
struct InPlace {
    images: Vec<SurfaceImage>,
    export: Export,
    planes: Vec<PlaneLayout>,
    source: Source,
    /// The export's modifier ([`SurfaceExport::modifier`]).
    modifier: Option<u64>,
}

/// Destroys images not yet bound or wrapped.
fn destroy(device: &ash::Device, made: Vec<Made>) {
    for m in made {
        // SAFETY: nothing uses the image, bound to nothing that outlives it.
        unsafe { device.destroy_image(m.image, None) };
    }
}

impl Device {
    /// No Metal counterpart: a surface of `spec`'s planes, whose memory the consumer shares with
    /// another API through `spec.handle`: a video decoder that writes pictures into it, or an
    /// encoder that reads the pictures rt renders into it. The answer is the surface, whose
    /// [`planes`](Surface::planes) are textures as the spec's descriptors make them, and the
    /// [`SurfaceExport`]: the memory's handle, size and type, each plane's offset and pitch, and
    /// the form the surface took. The memory's bytes are undefined, as a taken block's are.
    ///
    /// **Layout.** The planes share one pitch, a multiple of `spec.pitch_multiple` and of every
    /// plane's texel. Plane 0 is at offset 0; each next plane starts at the first multiple of
    /// `spec.start_multiple` and of its texel at or past the previous plane's start plus its
    /// rows and its `rows_below` at the pitch, so a start multiple of 1 and no rows below put a
    /// plane directly below the one before. The layout is linear (`DRM_FORMAT_MOD_LINEAR` for a
    /// dma-buf's import).
    ///
    /// **Form.** In place where the device's queries and the images made hold the layout exactly
    /// (the crate's guide says what each handle asks); else the copy form, whose reason the
    /// answer names, laid alike at the tightest pitch the multiples allow. Decided at the make.
    /// The call makes no submission and waits for nothing. The memory is the runtime's until its
    /// making: in place, each plane's image moves out of the undefined layout to the general one
    /// and is released to the other API's queue family in one barrier, and in the copy form the
    /// block's buffer is released, at the head of the runtime's submission that carries the next
    /// commit, ahead of every command buffer committed after the make. The other API's first
    /// access waits for that submission ([`Surface::wait_until_ready`]), which has it go at once
    /// where none has. Each form counts in
    /// [`Metrics::surfaces_in_place`](crate::Metrics::surfaces_in_place) or
    /// [`Metrics::surfaces_copied`](crate::Metrics::surfaces_copied).
    ///
    /// **Modifiers.** Where `spec.modifiers` lists any, of a dma-buf's one plane, the plane's image
    /// is made of every listed modifier that the device lists for the plane's format and holds
    /// the plane's usages in place, the driver choosing among them, and bound at the first byte
    /// of one exportable allocation dedicated to it; its layout is the driver's, so the
    /// multiples are not read. The answer names the chosen modifier and each of its memory
    /// planes, metadata planes among them, at the offset and row pitch the driver laid it. Where
    /// none is listed by the device or holds the plane, the surface takes the form it takes with
    /// no modifiers, and the answer's modifier is `DRM_FORMAT_MOD_LINEAR`, which the consumer
    /// may not take: a modifier outside its list says the call found none.
    ///
    /// **Views.** A plane's image in place lists, for views of another format, the formats of the
    /// texture's own list that its tiling samples (of a modifier's image, that every listed
    /// modifier samples), and none where the device refuses that list: a view of another format
    /// the image does not list is [`Gap::TextureView`] of
    /// [`TextureViewKind::SurfacePixelFormat`](crate::TextureViewKind::SurfacePixelFormat).
    ///
    /// Err: [`Refusal::SurfacePlanes`] for no plane, more than four, or a multiple of 0;
    /// [`Refusal::SurfaceModifiers`] for modifiers with another handle than a dma-buf or with
    /// more than one plane;
    /// [`Limit::NoExport`] and [`Limit::ExportType`] as for [`Device::new_exported_block`];
    /// what [`Buffer::new_texture`] refuses of a plane's descriptor and layout; [`Limit::BlockLen`]
    /// past the device's longest allocation; [`Limit::MemoryAllocations`]; [`Error::Vulkan`];
    /// [`Error::Quiesced`].
    pub fn new_exported_surface(
        &self,
        spec: &SurfaceSpec<'_>,
    ) -> Result<(Surface, SurfaceExport), Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        steps::begin();
        let core = self.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let count = spec.planes.len();
        if count == 0 || count > MAX_PLANES || spec.pitch_multiple == 0 || spec.start_multiple == 0
        {
            return Err(Error::Refused(Refusal::SurfacePlanes {
                planes: count,
                pitch_multiple: spec.pitch_multiple,
                start_multiple: spec.start_multiple,
            }));
        }
        let handle = spec.handle;
        if !spec.modifiers.is_empty() && (handle != ExportHandle::DmaBuf || count != 1) {
            return Err(Error::Refused(Refusal::SurfaceModifiers {
                planes: count,
                handle,
            }));
        }
        if !core.exports.offers(handle) {
            return Err(Error::Limit(Limit::NoExport { handle }));
        }
        if handle.foreign() && !core.exports.foreign {
            return Err(Error::Limit(Limit::ExportType {
                handle,
                listed: None,
            }));
        }
        let plans = (spec.planes.iter())
            .map(|plane| self.plane_plan(&plane.descriptor))
            .collect::<Result<Vec<_>, _>>()?;
        let multiple = lcm(
            std::iter::once(spec.pitch_multiple).chain(plans.iter().map(|p| p.texel))
        )
        .ok_or(Error::Refused(Refusal::SurfacePlanes {
            planes: count,
            pitch_multiple: spec.pitch_multiple,
            start_multiple: spec.start_multiple,
        }))?;
        step!("plans");
        // A driver-bug row on an opaque handle's surface: the copy form, as the row's docs say.
        let opaque = matches!(handle, ExportHandle::OpaqueFd | ExportHandle::OpaqueWin32);
        let bug = (opaque && core.opaque_surface_compression)
            .then_some(DriverBug::OpaqueSurfaceCompression);
        let in_place = |plans: &[PlanePlan]| match bug {
            Some(bug) => Ok(Err(SurfaceCopy::DriverBug(bug))),
            None => match handle {
                ExportHandle::DmaBuf if !core.exports.modifiers => Ok(Err(SurfaceCopy::NoModifier)),
                #[cfg(unix)]
                ExportHandle::DmaBuf => self.dma_buf_in_place(spec, plans, multiple),
                _ => self.opaque_in_place(spec, plans, multiple),
            },
        };
        #[cfg(unix)]
        let modified = match spec.modifiers.is_empty() {
            true => None,
            false => self.modifier_in_place(spec, &plans)?,
        };
        #[cfg(not(unix))]
        let modified = None;
        let mut in_place_made = match modified {
            Some(made) => Ok(made),
            None => in_place(&plans)?,
        };
        // Where the images with the feedback usage do not hold the layout, the images without it
        // may: a draw then reads such a plane as an attachment of its own pass through its shadow.
        let laid = matches!(
            in_place_made,
            Ok(_)
                | Err(SurfaceCopy::Tiling { .. }
                    | SurfaceCopy::Usage { .. }
                    | SurfaceCopy::NoModifier
                    | SurfaceCopy::DriverBug(_))
        );
        if !laid && plans.iter().any(|plan| plan.looped || plan.inputs) {
            let plain: Vec<PlanePlan> = (plans.iter())
                .map(|plan| PlanePlan {
                    looped: false,
                    inputs: false,
                    ..plan.clone()
                })
                .collect();
            in_place_made = in_place(&plain)?;
        }
        let made = match in_place_made {
            Ok(made) => made,
            Err(reason) => return self.copy_form(spec, &plans, multiple, reason),
        };
        let unit = HeapId::unit(core);
        let aliases = Arc::new(Aliases::default());
        let mut planes = Vec::with_capacity(count);
        let mut images = made.images.into_iter();
        for (plane, image) in spec.planes.iter().zip(images.by_ref()) {
            let unit = Arc::clone(&unit);
            let aliased = Some(Arc::clone(&aliases));
            match self.surface_texture(&plane.descriptor, plane.index, image, unit, aliased) {
                Ok(texture) => planes.push(texture),
                Err(error) => {
                    for image in images {
                        // SAFETY: nothing uses the image or its memory.
                        unsafe { crate::texture::discard_surface_image(core, image) };
                    }
                    return Err(error);
                }
            }
        }
        step!("textures");
        // The images move to the general layout and go to the other API in the next commit's
        // submission, which the make does not wait for: the consumer waits for it on its own
        // thread (`Surface::wait_until_ready`).
        let images: Vec<Handed> = (planes.iter())
            .map(|texture| Handed::Image(texture.held_image()))
            .collect();
        for image in &images {
            aliases.join(image);
        }
        let ready = Some(core.work.create(core, &images)?);
        step!("ready point");
        core.counters.count(Metric::SurfacesInPlace);
        #[cfg(target_os = "linux")]
        let release = Arc::clone(&aliases);
        let view = View {
            unit,
            len: made.export.size,
            state: Mutex::new(ViewState::Source(made.source)),
            aliases,
        };
        let surface = Surface {
            device: self.clone(),
            handle: Some(handle),
            planes,
            kind: Kind::InPlace(view),
            ready,
            #[cfg(target_os = "linux")]
            release,
        };
        let export = SurfaceExport {
            export: made.export,
            planes: made.planes,
            form: SurfaceForm::InPlace,
            modifier: made.modifier,
        };
        Ok((surface, export))
    }

    /// The copy form: an exported block laid at the tightest pitch the multiples allow, a buffer
    /// over it, and each plane's texture over the buffer at its start.
    fn copy_form(
        &self,
        spec: &SurfaceSpec<'_>,
        plans: &[PlanePlan],
        multiple: u64,
        reason: SurfaceCopy,
    ) -> Result<(Surface, SurfaceExport), Error> {
        let row = (spec.planes.iter().zip(plans))
            .map(|(plane, plan)| u64::from(plane.descriptor.width) * plan.texel)
            .max()
            .unwrap_or(0);
        let max = self.core().max_block_len;
        let too_long = || Error::Limit(Limit::BlockLen { len: u64::MAX, max });
        let pitch = row
            .checked_next_multiple_of(multiple)
            .ok_or_else(too_long)?;
        let (starts, end) = lay(spec, plans, pitch).ok_or_else(too_long)?;
        // The block is the surface's memory alone: its release points are its hand-overs'.
        let aliases = Arc::new(Aliases::default());
        let (block, export) = self.exported_block(spec.handle, end, Some(Arc::clone(&aliases)))?;
        let buffer = self.new_buffer(block.id, 0, block.len, None)?;
        let planes = (spec.planes.iter().zip(&starts))
            .map(|(plane, &start)| {
                buffer.new_plane_texture(&plane.descriptor, plane.index, start, pitch)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.core().counters.count(Metric::SurfacesCopied);
        let layouts = (starts.iter())
            .map(|&offset| PlaneLayout {
                offset,
                row_pitch: pitch,
            })
            .collect();
        let ready = block.ready();
        let surface = Surface {
            device: self.clone(),
            handle: Some(spec.handle),
            planes,
            kind: Kind::Copy(block, buffer),
            ready,
            #[cfg(target_os = "linux")]
            release: aliases,
        };
        let export = SurfaceExport {
            export,
            planes: layouts,
            form: SurfaceForm::Copy(reason),
            modifier: (spec.handle == ExportHandle::DmaBuf).then_some(MOD_LINEAR),
        };
        Ok((surface, export))
    }

    /// An opaque handle's planes in place: `LINEAR` images, each at its start in one exportable
    /// allocation that holds no buffer, of the driver's one pitch.
    fn opaque_in_place(
        &self,
        spec: &SurfaceSpec<'_>,
        plans: &[PlanePlan],
        multiple: u64,
    ) -> Result<Result<InPlace, SurfaceCopy>, Error> {
        let core = self.core();
        let device = &core.device;
        let query = Query::new(core, spec.handle);
        let mut made: Vec<Made> = Vec::with_capacity(plans.len());
        // Whether each plane's image renders as a linear colour attachment alone.
        let mut alone = Vec::with_capacity(plans.len());
        let copy =
            |made: Vec<Made>, reason: SurfaceCopy| -> Result<Result<InPlace, SurfaceCopy>, Error> {
                destroy(device, made);
                Ok(Err(reason))
            };
        for (at, (plane, plan)) in spec.planes.iter().zip(plans).enumerate() {
            let PlaneImage {
                usage,
                list,
                linear,
            } = match query.plane(at, plan) {
                Ok(found) => found,
                Err(reason) => return copy(made, reason),
            };
            alone.push(linear);
            step!("queries");
            // SAFETY: the query accepted the image; the handle's extensions are enabled.
            let image = unsafe {
                make_image(
                    core,
                    &plane.descriptor,
                    (plan.format, usage, &list),
                    spec.handle,
                    DRIVER_LINEAR,
                )
            };
            match image {
                Ok(image) => made.push(image),
                Err(result) => {
                    destroy(device, made);
                    return Err(Error::Vulkan {
                        call: "vkCreateImage",
                        result,
                    });
                }
            }
            step!("images");
        }
        let shapes: Vec<PlaneShape> = (made.iter())
            .map(|m| PlaneShape {
                row_pitch: m.layout.row_pitch,
                offset: m.layout.offset,
                size: m.needs.size,
                alignment: m.needs.alignment,
                requires: m.requires,
            })
            .collect();
        let pitch = match opaque_pitch(&shapes, multiple) {
            Ok(pitch) => pitch,
            Err(reason) => return copy(made, reason),
        };
        let Some((starts, end)) = lay(spec, plans, pitch) else {
            return copy(made, SurfaceCopy::Start { plane: 0 });
        };
        if let Err(reason) = opaque_starts(&shapes, &starts) {
            return copy(made, reason);
        }
        let Some(index) = common_type(core, &made) else {
            return copy(made, SurfaceCopy::MemoryType);
        };
        let reach = (made.iter().zip(&starts)).map(|(m, &start)| start + m.needs.size);
        let len = reach.fold(end, u64::max);
        step!("layout");
        // SAFETY: each image's handle is the allocation's, and none requires an allocation of
        // its own.
        let memory = match unsafe { memory::export_surface(core, len, index, spec.handle, None) } {
            Ok(memory) => memory,
            Err(error) => {
                destroy(device, made);
                return Err(error);
            }
        };
        let raw = memory.device_memory();
        let block = Arc::new(memory::Block::new(memory, Arc::clone(core)));
        step!("allocate");
        for at in 0..made.len() {
            let (image, start, size) = (made[at].image, starts[at], made[at].needs.size);
            // SAFETY: the allocation holds the image's size from its start, at its alignment, in a
            // type its requirements list, exportable as a handle the image was made for.
            let bind = || unsafe { device.bind_image_memory(image, raw, start) };
            if let Err(result) = core.counters.time(Part::ImageBind, size, bind) {
                destroy(device, made);
                return Err(Error::Vulkan {
                    call: "vkBindImageMemory",
                    result,
                });
            }
        }
        step!("bind");
        let bytes = block.memory.len;
        let exported = core.counters.time(Part::SurfaceHandle, bytes, || {
            core.exports.handle(raw, spec.handle)
        });
        let fd = match exported {
            Ok(fd) => fd,
            Err(error) => {
                destroy(device, made);
                return Err(error);
            }
        };
        step!("export");
        let export = Export {
            handle: fd,
            size: block.memory.len,
            memory_type: index,
        };
        let source = Source::Opaque(Arc::clone(&block), spec.handle, index);
        let planes: Vec<PlaneLayout> = (starts.iter())
            .map(|&offset| PlaneLayout {
                offset,
                row_pitch: pitch,
            })
            .collect();
        let images = (made.into_iter().zip(alone).zip(&planes))
            .map(|((m, linear), &laid)| SurfaceImage {
                image: m.image,
                backing: Backing::InBlock,
                bytes: m.needs.size,
                usage: m.usage,
                format: m.format,
                view_formats: m.list,
                block: Some(Arc::clone(&block)),
                d3d11: false,
                family: spec.handle.family(),
                linear_attachment: linear,
                laid: Some(laid),
            })
            .collect();
        Ok(Ok(InPlace {
            images,
            export,
            planes,
            source,
            modifier: None,
        }))
    }

    /// A dma-buf's planes in place: `DRM_FORMAT_MOD_LINEAR` images at the driver's widest pitch
    /// of the implicit list, rounded up to the multiples, each stated at its start and on its own
    /// dedicated import of one exportable allocation, which is freed once the imports and the
    /// handle exist.
    #[cfg(unix)]
    fn dma_buf_in_place(
        &self,
        spec: &SurfaceSpec<'_>,
        plans: &[PlanePlan],
        multiple: u64,
    ) -> Result<Result<InPlace, SurfaceCopy>, Error> {
        use std::os::fd::{AsRawFd, IntoRawFd};
        let core = self.core();
        let device = &core.device;
        let query = Query::new(core, spec.handle);
        let vulkan = |call: &'static str| move |result: vk::Result| Error::Vulkan { call, result };
        // Each plane's image with the implicit list: the driver's own pitch.
        let mut chosen = Vec::with_capacity(plans.len());
        let mut pitch = 0u64;
        for (at, (plane, plan)) in spec.planes.iter().zip(plans).enumerate() {
            let PlaneImage {
                usage,
                list,
                linear,
            } = match query.plane(at, plan) {
                Ok(found) => found,
                Err(reason) => return Ok(Err(reason)),
            };
            step!("queries");
            // SAFETY: the query accepted the image; the extensions are enabled.
            let implicit = unsafe {
                make_image(
                    core,
                    &plane.descriptor,
                    (plan.format, usage, &list),
                    spec.handle,
                    DRIVER_LINEAR,
                )
            }
            .map_err(vulkan("vkCreateImage"))?;
            pitch = pitch.max(implicit.layout.row_pitch);
            destroy(device, vec![implicit]);
            chosen.push((usage, list, linear));
            step!("images");
        }
        let max = self.core().max_block_len;
        let too_long = || Error::Limit(Limit::BlockLen { len: u64::MAX, max });
        let pitch = pitch
            .checked_next_multiple_of(multiple)
            .ok_or_else(too_long)?;
        let (starts, end) = lay(spec, plans, pitch).ok_or_else(too_long)?;
        // Each plane's image stated at its start and the pitch.
        let mut made: Vec<Made> = Vec::with_capacity(plans.len());
        let copy =
            |made: Vec<Made>, reason: SurfaceCopy| -> Result<Result<InPlace, SurfaceCopy>, Error> {
                destroy(device, made);
                Ok(Err(reason))
            };
        for (at, ((plane, plan), (usage, list, _))) in
            spec.planes.iter().zip(plans).zip(&chosen).enumerate()
        {
            let parts = (plan.format, *usage, list.as_slice());
            // SAFETY: as above; the layout is the driver's to refuse.
            let stated = unsafe {
                make_image(
                    core,
                    &plane.descriptor,
                    parts,
                    spec.handle,
                    Modifier::Stated(starts[at], pitch),
                )
            };
            let refused = vk::Result::ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
            step!("images");
            match stated {
                Ok(image) => made.push(image),
                Err(result) if result == refused => {
                    // The pitch alone, at offset 0, tells which the driver refuses.
                    // SAFETY: as above.
                    let at_zero = unsafe {
                        make_image(
                            core,
                            &plane.descriptor,
                            parts,
                            spec.handle,
                            Modifier::Stated(0, pitch),
                        )
                    };
                    let reason = match at_zero {
                        Ok(image) => {
                            destroy(device, vec![image]);
                            SurfaceCopy::Start { plane: at }
                        }
                        Err(_) => SurfaceCopy::Pitch { plane: at },
                    };
                    return copy(made, reason);
                }
                Err(result) => {
                    destroy(device, made);
                    return Err(Error::Vulkan {
                        call: "vkCreateImage",
                        result,
                    });
                }
            }
        }
        for at in 0..made.len() {
            if made[at].layout.row_pitch != pitch {
                return copy(made, SurfaceCopy::Pitch { plane: at });
            }
            if made[at].layout.offset != starts[at] {
                return copy(made, SurfaceCopy::Start { plane: at });
            }
        }
        let Some(index) = common_type(core, &made) else {
            return copy(made, SurfaceCopy::MemoryType);
        };
        // Each import holds its plane's rows from the stated offset, whatever its requirement
        // counts of them.
        let sizes: Vec<u64> = (made.iter())
            .map(|m| m.needs.size.max(m.layout.offset + m.layout.size))
            .collect();
        let len = sizes.iter().copied().fold(end, u64::max);
        let len = match memory::round(len, memory::GRANULE, core.max_block_len) {
            Ok(len) => len,
            Err(error) => {
                destroy(device, made);
                return Err(error);
            }
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(spec.handle.vk());
        // The allocation, each plane's import and the buffer's ([`Surface::buffer`]) take
        // `memory::payload_flags`: one payload's allocations in one device take one set of flags
        // (ANV, of Mesa 26.2, refused the buffer's import with device addresses beside planes'
        // imports without them, `VK_ERROR_INVALID_EXTERNAL_HANDLE`).
        let mut flags = memory::payload_flags();
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(index)
            .push_next(&mut export)
            .push_next(&mut flags);
        step!("layout");
        let started = host_time();
        // SAFETY: an exportable allocation of a type every image takes, bound to nothing.
        let block = match unsafe {
            memory::allocate(device, &core.counters, core.max_allocations, &info, None)
        } {
            Ok(block) => block,
            Err(error) => {
                destroy(device, made);
                return Err(error);
            }
        };
        (core.counters).timed(Part::SurfaceAllocation, len, host_time() - started, true);
        let exported = || {
            let handle = || core.exports.handle(block, spec.handle);
            core.counters.time(Part::SurfaceHandle, len, handle)
        };
        step!("allocate");
        let free_block = || {
            // SAFETY: nothing is bound to the allocation; the imports and the handles hold the
            // payload ("freeing ... releases that memory object's reference" alone).
            unsafe { device.free_memory(block, None) };
            core.counters.fall(Gauge::Blocks);
        };
        let Some(fds) = core.exports.fds() else {
            free_block();
            destroy(device, made);
            return Err(Error::Limit(Limit::NoExport {
                handle: spec.handle,
            }));
        };
        let mut images = Vec::with_capacity(made.len());
        let mut imported: Vec<vk::DeviceMemory> = Vec::with_capacity(made.len());
        let mut first_type = None;
        let undo = |imported: Vec<vk::DeviceMemory>,
                    made: Vec<Made>,
                    error: Error|
         -> Result<Result<InPlace, SurfaceCopy>, Error> {
            destroy(device, made);
            for (memory, &size) in imported.into_iter().zip(&sizes) {
                // SAFETY: the image bound to it is destroyed.
                unsafe { device.free_memory(memory, None) };
                core.counters.fall(Gauge::Blocks);
                core.counters.surface_import_freed(size);
            }
            free_block();
            Err(error)
        };
        for at in 0..made.len() {
            let (image, image_bits, size) =
                (made[at].image, made[at].needs.memory_type_bits, sizes[at]);
            let fd = match exported() {
                Ok(fd) => fd,
                Err(error) => return undo(imported, made, error),
            };
            step!("export");
            let mut properties = vk::MemoryFdPropertiesKHR::default();
            // SAFETY: the fd is a dma-buf the device exported.
            let types = unsafe {
                fds.get_memory_fd_properties(spec.handle.vk(), fd.as_raw_fd(), &mut properties)
            };
            if let Err(result) = types {
                return undo(imported, made, vulkan("vkGetMemoryFdPropertiesKHR")(result));
            }
            let bits = properties.memory_type_bits & image_bits;
            let import_type = match bits & (1 << index) {
                0 if bits == 0 => {
                    return undo(
                        imported,
                        made,
                        Error::Limit(Limit::ExportType {
                            handle: spec.handle,
                            listed: Some(properties.memory_type_bits),
                        }),
                    );
                }
                0 => bits.trailing_zeros(),
                _ => index,
            };
            first_type = first_type.or(Some(import_type));
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(spec.handle.vk())
                .fd(fd.as_raw_fd());
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let mut flags = memory::payload_flags();
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(import_type)
                .push_next(&mut import)
                .push_next(&mut dedicated)
                .push_next(&mut flags);
            // SAFETY: an import of the dma-buf, dedicated to the image, of a type both take, at
            // least the image's requirement and its stated rows.
            let memory = match unsafe {
                memory::allocate(device, &core.counters, core.max_allocations, &info, None)
            } {
                Ok(memory) => memory,
                Err(error) => return undo(imported, made, error),
            };
            // A successful import owns the fd.
            let _ = fd.into_raw_fd();
            core.counters.surface_imported(size);
            imported.push(memory);
            step!("import");
            // SAFETY: the memory is the image's dedicated import, of its size and a type it lists.
            let bind = || unsafe { device.bind_image_memory(image, memory, 0) };
            let bound = (core.counters).time(Part::ImageBind, made[at].needs.size, bind);
            if let Err(result) = bound {
                return undo(imported, made, vulkan("vkBindImageMemory")(result));
            }
            step!("bind");
        }
        let handle = match exported() {
            Ok(fd) => fd,
            Err(error) => return undo(imported, made, error),
        };
        // The runtime's own fd, which the surface's buffer's import duplicates.
        let spare = match exported() {
            Ok(fd) => fd,
            Err(error) => return undo(imported, made, error),
        };
        free_block();
        step!("export");
        let planes: Vec<PlaneLayout> = (starts.iter())
            .map(|&offset| PlaneLayout {
                offset,
                row_pitch: pitch,
            })
            .collect();
        let imports = imported.into_iter().zip(sizes);
        let made = made.into_iter().zip(imports).zip(chosen).zip(&planes);
        for (((m, (memory, size)), (_, _, linear)), &laid) in made {
            images.push(SurfaceImage {
                image: m.image,
                backing: Backing::Import(memory, size),
                bytes: size,
                usage: m.usage,
                format: m.format,
                view_formats: m.list,
                block: None,
                d3d11: false,
                family: spec.handle.family(),
                linear_attachment: linear,
                laid: Some(laid),
            });
        }
        let export = Export {
            handle,
            size: len,
            memory_type: index,
        };
        Ok(Ok(InPlace {
            images,
            export,
            planes,
            source: Source::DmaBuf(spare, first_type.unwrap_or(index)),
            modifier: Some(MOD_LINEAR),
        }))
    }

    /// A dma-buf's one plane in place as an image of one of the consumer's modifiers that the
    /// device lists for the plane's format and usages ([`Query::modifier_image`]), the driver
    /// choosing among them, bound at the first byte of one exportable allocation dedicated to
    /// it: every device takes one for such an image, NVIDIA's query answering
    /// `VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT` and RADV requiring it of an external image
    /// that is not `LINEAR`. The export names the modifier the driver chose
    /// (`vkGetImageDrmFormatModifierPropertiesEXT`) and each of its memory planes at the offset
    /// and row pitch the driver laid it. `None` where the spec has more than one plane, the
    /// device has no modifier extension, no modifier holds the plane, no memory type holds the
    /// image, or the driver names a modifier outside the list, which Vulkan does not allow: the
    /// call's other forms then decide.
    #[cfg(unix)]
    fn modifier_in_place(
        &self,
        spec: &SurfaceSpec<'_>,
        plans: &[PlanePlan],
    ) -> Result<Option<InPlace>, Error> {
        let core = self.core();
        let device = &core.device;
        let (Some(drm), [plane], [plan]) = (core.exports.drm(), spec.planes, plans) else {
            return Ok(None);
        };
        let query = Query::new(core, spec.handle);
        let Some(found) = query.modifier_image(&plane.descriptor, plan, spec.modifiers) else {
            return Ok(None);
        };
        step!("queries");
        let listed: Vec<u64> = found
            .modifiers
            .iter()
            .map(|&(modifier, _)| modifier)
            .collect();
        let parts = (plan.format, found.usage, found.list.as_slice());
        let listed = Modifier::Listed(&listed);
        // SAFETY: the query accepted each modifier's image; the extensions are enabled.
        let made = unsafe { make_image(core, &plane.descriptor, parts, spec.handle, listed) }
            .map_err(Error::vulkan("vkCreateImage"))?;
        step!("images");
        let mut chosen = vk::ImageDrmFormatModifierPropertiesEXT::default();
        // SAFETY: the image is of the modifier tiling, the extension enabled.
        let read = unsafe { drm.get_image_drm_format_modifier_properties(made.image, &mut chosen) };
        if let Err(result) = read {
            destroy(device, vec![made]);
            return Err(Error::vulkan("vkGetImageDrmFormatModifierPropertiesEXT")(
                result,
            ));
        }
        let modifier = chosen.drm_format_modifier;
        let found_planes = (found.modifiers.iter()).find(|&&(m, _)| m == modifier);
        let (Some(&(_, count)), Some(index)) =
            (found_planes, common_type(core, std::slice::from_ref(&made)))
        else {
            destroy(device, vec![made]);
            return Ok(None);
        };
        // Each memory plane as the driver laid it, from the image's first byte, which is the
        // allocation's (`VUID-vkGetImageSubresourceLayout-tiling-09433`: plane `i` of the
        // modifier's count).
        let layouts: Vec<PlaneLayout> = (0..count)
            .map(|i| {
                let aspect = vk::ImageAspectFlags::MEMORY_PLANE_0_EXT.as_raw() << i;
                let sub = vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::from_raw(aspect),
                    mip_level: 0,
                    array_layer: 0,
                };
                // SAFETY: the image is live, of a modifier with `count` memory planes.
                let layout = unsafe { device.get_image_subresource_layout(made.image, sub) };
                PlaneLayout {
                    offset: layout.offset,
                    row_pitch: layout.row_pitch,
                }
            })
            .collect();
        step!("layout");
        let (image, size) = (made.image, made.needs.size);
        // SAFETY: the image is made for the handle, and the allocation is dedicated to it.
        let exported =
            unsafe { memory::export_surface(core, size, index, spec.handle, Some(image)) };
        let memory = match exported {
            Ok(memory) => memory,
            Err(error) => {
                destroy(device, vec![made]);
                return Err(error);
            }
        };
        let raw = memory.device_memory();
        let block = Arc::new(memory::Block::new(memory, Arc::clone(core)));
        step!("allocate");
        // SAFETY: the allocation is the image's dedicated one, of its size and a type it lists.
        let bind = || unsafe { device.bind_image_memory(image, raw, 0) };
        if let Err(result) = core.counters.time(Part::ImageBind, size, bind) {
            destroy(device, vec![made]);
            return Err(Error::vulkan("vkBindImageMemory")(result));
        }
        step!("bind");
        let bytes = block.memory.len;
        let exported = || {
            let handle = || core.exports.handle(raw, spec.handle);
            core.counters.time(Part::SurfaceHandle, bytes, handle)
        };
        // A linear plane's buffer imports the runtime's own fd ([`Surface::buffer`]).
        let handles = exported().and_then(|handle| match modifier {
            MOD_LINEAR => Ok((handle, Source::DmaBuf(exported()?, index))),
            _ => Ok((handle, Source::Tiled(modifier))),
        });
        let (handle, source) = match handles {
            Ok(handles) => handles,
            Err(error) => {
                destroy(device, vec![made]);
                return Err(error);
            }
        };
        step!("export");
        let image = SurfaceImage {
            image,
            backing: Backing::InBlock,
            bytes: size,
            usage: made.usage,
            format: made.format,
            view_formats: made.list,
            block: Some(block),
            d3d11: false,
            family: spec.handle.family(),
            linear_attachment: false,
            laid: layouts.first().copied().filter(|_| modifier == MOD_LINEAR),
        };
        let export = Export {
            handle,
            size: bytes,
            memory_type: index,
        };
        Ok(Some(InPlace {
            images: vec![image],
            export,
            planes: layouts,
            source,
            modifier: Some(modifier),
        }))
    }
}

impl Surface {
    /// The planes' textures, in the spec's order.
    pub fn planes(&self) -> &[Texture] {
        &self.planes
    }

    /// For the device tests: its ready point's progress value, 0 until the submission that takes
    /// its making's upload sets it; `None` without one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn ready_for_test(&self) -> Option<u64> {
        (self.ready.as_ref()).map(|ready| ready.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The handle an exported surface's memory is shared through; `None` for an import of
    /// Direct3D 11 textures (`Device::import_d3d11_surface`, on Windows).
    pub fn handle(&self) -> Option<ExportHandle> {
        self.handle
    }

    /// The surface of Direct3D 11 textures' `planes`, each in memory of its own
    /// (`Device::import_d3d11_surface`).
    #[cfg(windows)]
    pub(crate) fn imported(device: Device, planes: Vec<Texture>) -> Surface {
        Surface {
            device,
            handle: None,
            planes,
            kind: Kind::Imported,
            ready: None,
        }
    }

    /// An IOSurface-backed buffer's counterpart (`MTLBuffer.h` speaks of a buffer "backed by an
    /// IOSurface"; `MTLDevice.h` makes a plane's texture from one,
    /// `newTextureWithDescriptor:iosurface:plane:`, and no buffer): a buffer over the surface's
    /// own memory from its first byte, whose bytes lie at the layout the [`SurfaceExport`]
    /// states: plane `i`'s row `y` at `planes[i].offset + y * planes[i].row_pitch`. In place it
    /// spans the export's size ([`Export::size`]); in the copy form, its block's length, which
    /// holds every plane and which the export's size passes where the driver's allocation is
    /// larger. Private: its `contents` is `None`, and the host reads its bytes
    /// through a copy into a Shared buffer, where Metal's host reads an IOSurface's bytes through
    /// the surface's own mapping. Every call answers the same buffer.
    ///
    /// **Form.** In place, the buffer is made at the first call, never at the surface's make: of
    /// an opaque handle, a buffer bound at the first byte of the one allocation the planes are
    /// bound in; of a dma-buf, a buffer on one more import of the surface's dma-buf, into the
    /// memory type the planes' imports took, which the call attempts only where the fd's query
    /// and the buffer's memory requirements list that type. Either counts in
    /// [`Gauges::surface_buffers`](crate::Gauges::surface_buffers) while it lives, a dma-buf's
    /// also in [`Gauges::surface_imports`](crate::Gauges::surface_imports). The call records
    /// nothing: the buffer is in memory the other API owns between the runtime's submissions,
    /// and, as the planes are, it is acquired from the other API's queue family at the head of
    /// each `vkQueueSubmit2` that uses it and released to it at that submission's end
    /// ([`Metrics::external_acquires`](crate::Metrics::external_acquires),
    /// [`Metrics::external_releases`](crate::Metrics::external_releases)). In the copy form the
    /// buffer is the block's, which the planes are textures over, so the planes' copies carry the
    /// bytes between them.
    ///
    /// **Order.** The surface, its planes (and their views) and its buffer are one resource in
    /// the runtime's ordering of reads and writes, as a heap's resources are: a write through the
    /// buffer is ordered before a later read through a plane, and the reverse, as two uses of one
    /// texture are. A blit copy between the buffer and a plane in place takes the plane's rows at
    /// their place in the buffer
    /// ([`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer)).
    ///
    /// **Basis.** Vulkan makes the buffer and the planes aliases of the surface's memory
    /// (section 12.11, Memory Aliasing): "A range of a VkDeviceMemory allocation is aliased if it
    /// is bound to multiple resources simultaneously, as described below, via vkBindImageMemory,
    /// vkBindBufferMemory, vkBindAccelerationStructureMemoryNV, vkBindTensorMemoryARM, via sparse
    /// memory bindings, or by binding the memory to resources in multiple Vulkan instances or
    /// external APIs using external memory handle export and import mechanisms." The planes in
    /// place are linear images in the general layout, and "Buffers, linear tensors, and linear
    /// image subresources are considered host-accessible subresources when they are in any of
    /// these layouts: VK_IMAGE_LAYOUT_PREINITIALIZED, VK_IMAGE_LAYOUT_GENERAL,
    /// VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT", and "If two aliases are both host-accessible, then
    /// they interpret the contents of the memory in consistent ways, and data written to one alias
    /// can be read by the other alias." A dma-buf's buffer and planes are distinct imports of one
    /// payload in one instance, which the fd import allows ("multiple times into a given Vulkan
    /// instance. In all cases, each import operation must create a distinct VkDeviceMemory
    /// object"); the section names aliases through export and import "in multiple Vulkan
    /// instances or external APIs" ("Aliases created by binding the same memory to resources in
    /// multiple Vulkan instances or external APIs using external memory handle export and import
    /// mechanisms interpret the contents of the memory in consistent ways, and data written to one
    /// alias can be read by the other alias"), and the runtime takes imports in one instance as
    /// those aliases, as its planes, each on an import of its own, already do. The order is the
    /// section's: "Use of an overlapping range by two aliases must be separated by a memory
    /// dependency using the appropriate access types if at least one of those uses performs
    /// writes"; the runtime's are global memory barriers, which reach every alias.
    ///
    /// Err: in place, at the call that makes the buffer: [`Refusal::InScheduledHandler`] in a
    /// scheduled handler; [`Error::Quiesced`]; [`Limit::ExportType`] where the buffer's memory
    /// requirements (and for a dma-buf the fd's query) do not list the surface memory's type, ask
    /// more than its length, or require an allocation of its own;
    /// [`Limit::NoImport`] for a dma-buf on a device whose buffers import
    /// none; [`Error::Fd`]; [`Limit::MemoryAllocations`]; [`Error::Vulkan`]
    /// where the buffer, its import or its binding cannot be made. A refused call makes nothing,
    /// and a later call tries again. [`Gap::TiledSurfaceBuffer`] for a dma-buf whose plane is an
    /// image of a modifier other than `DRM_FORMAT_MOD_LINEAR` ([`SurfaceSpec::modifiers`]): its
    /// bytes are not rows; a texture over its plane reads and writes through the plane's image,
    /// and [`Texture::get_bytes`] and [`Texture::replace_region`] through their staging copies.
    pub fn buffer(&self) -> Result<Buffer, Error> {
        let view = match &self.kind {
            Kind::Copy(_, buffer) => return Ok(buffer.clone()),
            Kind::InPlace(view) => view,
            #[cfg(windows)]
            Kind::Imported => return Err(Error::Unsupported(Gap::D3d11SurfaceBuffer)),
        };
        let mut state = lock(&view.state);
        let source = match &*state {
            ViewState::Made(buffer) => return Ok(buffer.clone()),
            ViewState::Source(source) => source,
        };
        crate::command::not_in_scheduled_handler()?;
        let core = self.device.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let mut block = match source {
            Source::Opaque(under, handle, index) => {
                // SAFETY: the allocation is the opaque handle's surface allocation, of type
                // `index`, exportable as the surface's handle.
                unsafe { memory::surface_view(core, under, *handle, *index) }?
            }
            #[cfg(unix)]
            Source::DmaBuf(fd, index) => crate::import::surface_import(core, fd, view.len, *index)?,
            #[cfg(unix)]
            Source::Tiled(modifier) => {
                let modifier = *modifier;
                return Err(Error::Unsupported(Gap::TiledSurfaceBuffer { modifier }));
            }
        };
        // The buffer aliases the planes' memory: a part hands them over together.
        block.aliases = Some(Arc::clone(&view.aliases));
        let block = Arc::new(block);
        view.aliases.join(&Handed::Block(Arc::clone(&block)));
        let unit = Some(Arc::clone(&view.unit));
        let buffer = self.device.buffer(block, 0, view.len, None, None, unit);
        *state = ViewState::Made(buffer.clone());
        Ok(buffer)
    }

    /// No Metal counterpart: waits until the surface's memory is the other API's to write, on
    /// the calling thread, the consumer's own. Metal has no such wait: an IOSurface's planes are
    /// ready as it is made.
    ///
    /// The surface is the runtime's until its making, in the runtime's first submission after the
    /// make, which [`Device::new_exported_surface`] does not wait for: in place, each plane's
    /// image moves out of the undefined layout into the general one, a move that may discard
    /// what the memory holds, and is released to the other API's queue family; in the copy form,
    /// the block's buffer is released ([`Block::wait_until_ready`]). So the other API's first
    /// access of the memory comes after the making. The call has that submission go at once where
    /// it is not yet made, and returns once the making has completed: once that submission has,
    /// where it went before the call; else once the batch at its head that carries the making and
    /// the uploads has, ahead of the command buffers of a group that goes in it, which the call
    /// does not wait for (where an upload in that batch uses memory another API shares, the batch
    /// is a part of its own, which acquires that memory). The runtime's own commands need no such
    /// wait: the making goes ahead of every command buffer committed after the make. For a
    /// Direct3D 11 import (`Device::import_d3d11_surface`, on Windows), which Direct3D 11 made,
    /// the call returns at once. Each call that waits counts in
    /// [`Metrics::surface_waits`](crate::Metrics::surface_waits), with its time and the
    /// submissions it waited for.
    ///
    /// Err: [`Refusal::InScheduledHandler`] in a scheduled handler; [`Error::Quiesced`];
    /// [`Error::Vulkan`] where the device is lost first or the progress semaphore cannot be read.
    pub fn wait_until_ready(&self) -> Result<(), Error> {
        let Some(ready) = &self.ready else {
            return Ok(());
        };
        crate::command::not_in_scheduled_handler()?;
        let core = self.device.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let (waited, submissions) = core.work.wait_ready(core, ready)?;
        core.counters.surface_wait(waited, submissions);
        Ok(())
    }

    /// No Metal counterpart: the other API's writes into this surface are done, and the
    /// runtime's commands may now read its planes, as [`Block::external_writes_done`] is for a
    /// block. The consumer calls it once the other API's work that wrote the surface has
    /// completed, and before it commits the command buffers that use the surface.
    ///
    /// In the copy form it is the block's call: the planes' images take the block's bytes again
    /// before their next use. In place, and for a Direct3D 11 import
    /// (`Device::import_d3d11_surface`, on Windows), the call records nothing and changes
    /// nothing: each `vkQueueSubmit2` that uses the planes, or the buffer, acquires them from the
    /// other API's queue family at its head, the general layout kept, and releases them to it at
    /// its end ([`Metrics::external_acquires`](crate::Metrics::external_acquires),
    /// [`Metrics::external_releases`](crate::Metrics::external_releases)), so what the other API
    /// wrote is kept whether the call comes before or after the commit.
    ///
    /// Err: in the copy form, what [`Block::external_writes_done`] returns.
    pub fn external_writes_done(&self) -> Result<(), Error> {
        match &self.kind {
            Kind::Copy(block, ..) => block.external_writes_done(),
            Kind::InPlace(_) => Ok(()),
            #[cfg(windows)]
            Kind::Imported => Ok(()),
        }
    }

    /// No Metal counterpart: the other API's release point of the surface's memory, a Linux sync
    /// file (a compositor's release of a buffer it showed, for one), which the runtime's next use
    /// of the surface waits for on the GPU, so the consumer need not wait for it on its own
    /// thread before it commits the command buffers that use the surface.
    ///
    /// The call waits for nothing. The surface holds the sync file until a part of a
    /// `vkQueueSubmit2` hands the surface's memory over (its planes, its buffer, or the copy
    /// form's block, [`Surface::external_writes_done`]): the first such part of that submission
    /// imports it into a binary semaphore, temporarily, and the submit info that the acquire at
    /// the part's head starts waits for it at every stage, counted in
    /// [`Metrics::surface_release_waits`](crate::Metrics::surface_release_waits). A second call
    /// before such a part merges the two sync files into one that signals
    /// once both have (the kernel's `SYNC_IOC_MERGE`), counted in
    /// [`Metrics::surface_release_merges`](crate::Metrics::surface_release_merges). The call
    /// takes the file. A file that is not a sync file is refused at the call, as Vulkan imports
    /// only a sync file (`VUID-VkImportSemaphoreFdInfoKHR-fd-01544`), by one kernel call: with
    /// none pending, its merge with itself; with one pending, the merge with it.
    ///
    /// The acquire's barrier orders every later command on the device's queue after the wait, so
    /// the parts after it wait behind the other API's release too, whether they use the surface
    /// or not: a known gap in the runtime's README. Values are unchanged. A sync file signals once
    /// its fences have, which the kernel's fences do in a bounded time.
    ///
    /// Err: [`Error::Quiesced`]; on a lost device, its loss ([`Device::loss`]) as
    /// [`Error::Vulkan`], as the device's waits answer it, the file closed and none held;
    /// [`Limit::NoSyncFile`] on a device that imports no sync file; [`Error::Fd`] for a file that
    /// is not a sync file, or where the merge with a pending one fails, which keeps the pending
    /// one.
    #[cfg(target_os = "linux")]
    pub fn wait_for_release(&self, sync_file: std::os::fd::OwnedFd) -> Result<(), Error> {
        let core = self.device.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        if let Some(loss) = core.work.lock().loss() {
            return Err(Error::Vulkan {
                call: loss.call,
                result: loss.result,
            });
        }
        if core.exports.sync_file.is_none() {
            return Err(Error::Limit(Limit::NoSyncFile));
        }
        if self.release.release.hold(sync_file).map_err(Error::Fd)? {
            core.counters.count(Metric::SurfaceReleaseMerges);
        }
        Ok(())
    }

    /// For the device tests: whether a release point is pending ([`Surface::wait_for_release`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
    pub(crate) fn release_pending(&self) -> bool {
        self.release.release.pending()
    }
}
