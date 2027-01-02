//! Render pass descriptors: what a render command encoder renders into ([`RenderPassDescriptor`]),
//! checked against its textures into the one dynamic rendering the encoder begins ([`Pass`]). The
//! README's "Render encoders" states the load and store actions, the resolves and the two render
//! areas; this names what holds them.
//!
//! Each attachment is one level and slice of its texture, viewed through an image view of that
//! level and layer with the identity swizzle, which the texture keeps. A `Clear` of a unorm, snorm
//! or sRGB attachment stores the device's conversion of the clear colour
//! ([`PrecisionNote::DeviceColorConversion`], [`RenderPassDescriptor::precision_notes`]).
//!
//! A texture of a format the device samples but does not render, whose word's integer format it
//! renders (`metal::format::WordAttachment`), is attached through a view of its word
//! ([`Attachment::word`]), the format the translator gives a pipeline's attachment of it: its
//! `Load` and store keep the bits, and its `Clear` writes the word of the clear ([`word_clear`]).
//! Such an attachment is never multisampled, so no resolve reads it.
//!
//! Metal's render area is `Pass::area`; Vulkan's, where the load, store and resolve operations act,
//! is `Pass::reach`, Metal's rounded up to [`REACH`] pixels a side and cut to the smallest
//! attachment's level. A two-plane RGB attachment's separate store reaches the rounded area cut to
//! that attachment's own size (see [`YCbCrTarget`]).
//!
//! A color attachment resolves by `AVERAGE` ([`PrecisionNote::DeviceRoundedResolve`]), a depth
//! attachment by its [`MultisampleDepthResolveFilter`]'s mode and a stencil attachment by its
//! [`MultisampleStencilResolveFilter`]'s. An uninterrupted `MultisampleResolve` of transient
//! colours can discard the samples ([`crate::render_pass::transient_resolve`]). A texture in place
//! over a buffer whose linear image takes no attachment usage is resolved into through its resolve
//! image (`Resolve::copy`): the pass moves the image from undefined, resolves into it, moves it to
//! the transfer source layout as it ends, and the encoder's end copies Vulkan's render area of it
//! into the buffer's bytes at the texture's pitch.
//!
//! A surface plane that renders as a linear colour attachment alone ([`Attachment::linear`]:
//! `VK_NV_linear_color_attachment`'s `LINEAR` image, `crate::surface`) renders in place only in a
//! pass whose colour attachments are all such planes, with no depth or stencil attachment and no
//! resolve into one: Vulkan renders such a format "as long as all the color attachments in the
//! render pass instance have VK_IMAGE_TILING_LINEAR tiling", and an RTX 3090 lost the device
//! rendering one beside a depth attachment. A pass that mixes one with another attachment
//! ([`mixes_linear`], decided by the mark alone) renders or resolves into the plane's stand-in
//! instead ([`StandIn`]), copied from and to the plane at its begin and end as its actions ask (the
//! README's "Linear attachments").
//!
//! A device without the attachment feedback loop begins a render pass object in place of the
//! dynamic rendering ([`Pass::objects`], `crate::render_pass`), of the same attachments, loads,
//! stores, resolves and render area. Each colour attachment below `IN_PLACE_COLORS` that its pass
//! renders in place and whose view takes the input attachment usage is in the general layout from
//! the check on, the one Vulkan leaves a colour attachment that is its subpass's input attachment
//! too in a pass of the own inputs form.

use crate::buffer::{Buffer, BufferObject};
use crate::device::Core;
use crate::error::{Error, Gap, Refusal, RenderPassKind, YCbCrPlanesGap};
use crate::floor::DriverBug;
use crate::ring::Reserved;
use crate::stencil_values::Values;
use crate::texture::{
    barrier_layers, Attachment, AttachmentView, OverCopy, ResolveCopy, ResolvedDepth, Texture,
    TextureObject,
};
use crate::Device;
use ash::vk;
use metal2vulkan::metal::format::{self as formats, FormatEmulation, WordAttachment};
use metal2vulkan::metal::{PixelFormat, TextureType};
use metal2vulkan::pipeline::{ConvertedPlanes, LevelSource, PrecisionNote, SampledType};
use std::sync::Arc;

/// The color attachments a pass has (`MTLRenderPassDescriptor.colorAttachments`).
pub const MAX_COLOR_ATTACHMENTS: usize = 8;

/// `MTLLoadAction`: what an attachment holds as its pass starts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LoadAction {
    /// `MTLLoadActionDontCare`: texels the pass does not read, `VK_ATTACHMENT_LOAD_OP_DONT_CARE`.
    #[default]
    DontCare,
    /// `MTLLoadActionLoad`: the attachment's texels, `VK_ATTACHMENT_LOAD_OP_LOAD`.
    Load,
    /// `MTLLoadActionClear`: the attachment's clear value, `VK_ATTACHMENT_LOAD_OP_CLEAR`.
    Clear,
}

/// `MTLVisibilityResultType`: what a pass's visibility results do with the words of the
/// visibility result buffer they are written to.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VisibilityResultType {
    /// `MTLVisibilityResultTypeReset`, Metal's default: each offset a mode of the encoder takes
    /// is written its result; every other word keeps its bytes, as an Apple M3 Max's do (macOS
    /// 27.0.1).
    #[default]
    Reset,
    /// `MTLVisibilityResultTypeAccumulate`, which Metal documents as accumulating the results
    /// across render passes: each offset a mode takes has a `Counting` result added to its word's
    /// low 32 bits, which wrap there, its high 32 bits kept, and a `Boolean` one ORed into it, on
    /// every device, as an Apple M3 Max writes them (macOS 27.0.1); every other word keeps its
    /// bytes. The runtime's sum kernel writes them after the pass's rendering
    /// ([`RenderCommandEncoder::set_visibility_result_mode`](crate::RenderCommandEncoder::set_visibility_result_mode)).
    /// Metal on a Radeon Pro 5300M and a UHD Graphics 630 (macOS 26.7.1) writes each result in
    /// place of its word, as `Reset` does (docs/API.md, accepted differences).
    Accumulate,
}

/// `MTLStoreAction`: what an attachment keeps as its pass ends.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StoreAction {
    /// `MTLStoreActionDontCare`: the attachment's texels are undefined after the pass. The
    /// runtime keeps them, `VK_ATTACHMENT_STORE_OP_STORE`: a pass that ends its rendering early
    /// and begins it again loads what it stored.
    DontCare,
    /// `MTLStoreActionStore`: the pass's texels are kept, `VK_ATTACHMENT_STORE_OP_STORE`.
    #[default]
    Store,
    /// `MTLStoreActionMultisampleResolve`: the pass resolves the attachment into its resolve
    /// texture as its rendering ends. A final resolve can discard the multisample texels of
    /// a transient colour attachment. Refused with no resolve texture, [`Refusal::ResolveTexture`].
    MultisampleResolve,
    /// `MTLStoreActionStoreAndMultisampleResolve`: the pass keeps the texels and resolves them.
    StoreAndMultisampleResolve,
    /// `MTLStoreActionUnknown`, left to the encoder to decide before it ends
    /// ([`RenderCommandEncoder::set_color_store_action`](crate::RenderCommandEncoder::set_color_store_action)
    /// and its depth and stencil siblings): `VK_ATTACHMENT_STORE_OP_STORE`, as Vulkan fixes the
    /// store as the rendering begins. A `DontCare` set later keeps the texels, as `DontCare` does;
    /// on a tile-based device this stores a target Metal would have discarded. Where the
    /// attachment names a resolve texture the rendering resolves into it, as Vulkan fixes the
    /// resolve as the rendering begins too: the encoder may then set only an action that resolves
    /// ([`RenderPassKind::LateStore`]).
    Unknown,
    /// `MTLStoreActionCustomSampleDepthStore`: refused, [`Gap::RenderPass`] of
    /// [`RenderPassKind::StoreAction`].
    CustomSampleDepthStore,
}

/// `MTLMultisampleDepthResolveFilter`: the depth a resolve of a multisample depth attachment
/// keeps of each pixel's samples, by the Vulkan resolve mode of the same choice. Sample 0 is on
/// every device (`VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`, which Vulkan requires); `Min` and `Max` where
/// the device's `supportedDepthResolveModes` has `VK_RESOLVE_MODE_MIN_BIT` or
/// `VK_RESOLVE_MODE_MAX_BIT`, else [`Gap::RenderPass`] of [`RenderPassKind::ResolveFilter`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MultisampleDepthResolveFilter {
    /// `MTLMultisampleDepthResolveFilterSample0`: sample 0's depth.
    #[default]
    Sample0,
    /// `MTLMultisampleDepthResolveFilterMin`: the least of the samples' depths.
    Min,
    /// `MTLMultisampleDepthResolveFilterMax`: the greatest of the samples' depths.
    Max,
}

/// `MTLMultisampleStencilResolveFilter`: the stencil a resolve of a multisample stencil
/// attachment keeps of each pixel's samples.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MultisampleStencilResolveFilter {
    /// `MTLMultisampleStencilResolveFilterSample0`: sample 0's stencil,
    /// `VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`, which Vulkan requires of every device.
    #[default]
    Sample0,
    /// `MTLMultisampleStencilResolveFilterDepthResolvedSample`: the stencil of the sample whose
    /// depth the depth resolve keeps. Beside a depth that resolves by
    /// [`Sample0`](MultisampleDepthResolveFilter::Sample0) that is sample 0's. Beside any other no
    /// Vulkan resolve mode picks it: refused, [`Gap::RenderPass`] of
    /// [`RenderPassKind::DepthResolvedSample`].
    DepthResolvedSample,
}

/// `MTLClearColor`: the color a `Clear` load action writes, in the attachment format's channels
/// (red, green, blue, alpha).
///
/// A float, normalized or sRGB channel takes the value as a `float`, which the device converts to
/// the format by its own rules (Vulkan clamps a normalized value and asks the device to round to
/// nearest; Metal rounds to nearest even); an integer channel takes it truncated toward zero and
/// saturated to the channel's range, NaN 0, as Metal does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClearColor {
    /// `red`.
    pub red: f64,
    /// `green`.
    pub green: f64,
    /// `blue`.
    pub blue: f64,
    /// `alpha`.
    pub alpha: f64,
}

impl Default for ClearColor {
    /// Metal's default: opaque black.
    fn default() -> ClearColor {
        ClearColor::new(0.0, 0.0, 0.0, 1.0)
    }
}

impl ClearColor {
    /// `MTLClearColorMake(red, green, blue, alpha)`.
    pub fn new(red: f64, green: f64, blue: f64, alpha: f64) -> ClearColor {
        ClearColor {
            red,
            green,
            blue,
            alpha,
        }
    }
}

/// `MTLRenderPassColorAttachmentDescriptor`, with `MTLRenderPassAttachmentDescriptor`'s
/// properties.
///
/// A store action that resolves resolves into `resolve_texture` by the device's average (the
/// module's documentation). Refused, as [`Gap::RenderPass`] of [`RenderPassKind::Resolve`]: a
/// resolve of a bfloat or YCbCr format, which Vulkan's average would take in the image's own
/// encoding. `BGR10_XR_sRGB` and `BGRA10_XR_sRGB` samples resolve by the runtime's own draw, which
/// averages linear values. An integer format has no resolve, [`Refusal::ResolveFormat`].
///
/// Not built: `storeActionOptions`, whose one option needs more than one sample.
///
/// Its default is Metal's: no texture or resolve texture, levels, slices and planes 0, `DontCare`
/// load, `Store` store, opaque black clear.
#[derive(Clone, Default)]
pub struct RenderPassColorAttachmentDescriptor {
    /// `texture`: the texture rendered into; `None` for no attachment at this index. It needs
    /// `RenderTarget` usage and a color format; a 2D texture, a 2D array, a cube, a cube array, a
    /// 2D multisample texture or array, or a 3D texture's depth planes (`depth_plane`).
    pub texture: Option<Texture>,
    /// `level`: the mipmap level rendered into.
    pub level: u32,
    /// `slice`: the array slice or cube face rendered into, the first of a layered pass's
    /// ([`RenderPassDescriptor::render_target_array_length`]).
    pub slice: u32,
    /// `depthPlane`: a 3D texture's depth plane rendered into, the first of a layered pass's
    /// ([`RenderPassDescriptor::render_target_array_length`] 2 or more), whose layer `i` renders
    /// plane `depth_plane + i`, as Metal's does (an Apple M3 Max, conformance recording
    /// `layered-volume-array-length`); inside the level's depth, the last of a layered pass's
    /// planes included ([`Refusal::AttachmentPlace`] past it). It renders through a 2D view of
    /// that plane of its image, or a 2D array view of a layered pass's planes, which a 3D texture
    /// of `RenderTarget` usage is made to take; the level's other planes keep their texels. Read
    /// of no other type, as Metal with its validation layer off ignores it (its layer stops a
    /// plane but 0 of a texture one plane deep; probe `resolve_depth_planes.m`).
    pub depth_plane: u32,
    /// `loadAction`: `DontCare` by default.
    pub load_action: LoadAction,
    /// `storeAction`: `Store` by default.
    pub store_action: StoreAction,
    /// `clearColor`: opaque black by default.
    pub clear_color: ClearColor,
    /// `resolveTexture`: the texture a store action that resolves resolves into; `None` by
    /// default, and read only where the store action resolves, as Metal reads it. It takes the
    /// attachment's pixel format and one sample, and its level the attachment level's width and
    /// height; another is [`Gap::RenderPass`] of [`RenderPassKind::Resolve`]. Metal resolves into
    /// a texture of any usage, and so does the runtime into a colour texture whose format the
    /// device's optimal image renders, into one in place over a buffer whose format the device's
    /// linear tiling renders, and into one in place over a buffer of the runtime's own memory
    /// whose linear image does not render, through the texture's resolve image, which the pass's
    /// end copies into the buffer (a copy Metal does not make, [`Metrics::resolve_copies`]); into
    /// one made without `RenderTarget` usage whose image has no attachment usage and that has no
    /// resolve image, such as a texture in place over a dma-buf's import, it is
    /// [`Gap::RenderPass`] of [`RenderPassKind::ResolveUsage`].
    ///
    /// [`Metrics::resolve_copies`]: crate::Metrics::resolve_copies
    pub resolve_texture: Option<Texture>,
    /// `resolveLevel`: the resolve texture's mipmap level resolved into.
    pub resolve_level: u32,
    /// `resolveSlice`: the resolve texture's array slice or cube face resolved into, the first of a
    /// layered pass's.
    pub resolve_slice: u32,
    /// `resolveDepthPlane`: a 3D resolve texture's depth plane. Read of no other type: Metal with
    /// its validation layer off resolves into a resolve texture of another type at a plane but 0
    /// as at 0 (its layer stops the pass: "depth plane is 3, but the texture has a depth of 1 at
    /// mip level 0"; probe `resolve_depth_planes.m`), and so does the runtime. The first plane of
    /// a layered pass's; one past the level's depth is [`Refusal::AttachmentPlace`].
    pub resolve_depth_plane: u32,
}

/// `MTLRenderPassDepthAttachmentDescriptor`.
///
/// Loaded, cleared and stored as a color attachment is, an optimal image in its real layout, of
/// the Vulkan format the translator's format table chooses by the device's format query; draws
/// test and write it as their depth-stencil state says. With a stencil attachment beside it,
/// both are one texture's same level and slice, a format of depth and stencil, as Vulkan's
/// rendering takes them; two others are refused, [`Gap::RenderPass`] of
/// [`RenderPassKind::DepthStencilViews`]. A `Clear` load's depth lies in `[0, 1]`; another is
/// refused, [`RenderPassKind::ClearDepth`].
///
/// A store action that resolves resolves into `resolve_texture` by `depth_resolve_filter`, as a
/// color attachment's resolves (the module's documentation).
///
/// Not built: a 3D texture's `depthPlane`; a depth attachment of a 3D texture is
/// [`Gap::RenderPass`] of [`RenderPassKind::TextureType`].
#[derive(Clone)]
pub struct RenderPassDepthAttachmentDescriptor {
    /// `texture`: the texture whose depth is rendered into; `None` for no depth attachment. It
    /// needs `RenderTarget` usage, a format with depth and one sample.
    pub texture: Option<Texture>,
    /// `level`: the mipmap level rendered into.
    pub level: u32,
    /// `slice`: the array slice or cube face rendered into, the first of a layered pass's
    /// ([`RenderPassDescriptor::render_target_array_length`]).
    pub slice: u32,
    /// `loadAction`: `Clear` by default.
    pub load_action: LoadAction,
    /// `storeAction`: `DontCare` by default.
    pub store_action: StoreAction,
    /// `clearDepth`: 1 by default.
    pub clear_depth: f64,
    /// `resolveTexture`, as a color attachment's.
    pub resolve_texture: Option<Texture>,
    /// `resolveLevel`, as a color attachment's.
    pub resolve_level: u32,
    /// `resolveSlice`, as a color attachment's.
    pub resolve_slice: u32,
    /// `resolveDepthPlane`, as a color attachment's.
    pub resolve_depth_plane: u32,
    /// `depthResolveFilter`: `Sample0` by default.
    pub depth_resolve_filter: MultisampleDepthResolveFilter,
}

impl Default for RenderPassDepthAttachmentDescriptor {
    /// Metal's defaults: no texture or resolve texture, levels, slices and planes 0, `Clear` load,
    /// `DontCare` store, a clear depth of 1, the `Sample0` resolve filter.
    fn default() -> RenderPassDepthAttachmentDescriptor {
        RenderPassDepthAttachmentDescriptor {
            texture: None,
            level: 0,
            slice: 0,
            load_action: LoadAction::Clear,
            store_action: StoreAction::DontCare,
            clear_depth: 1.0,
            resolve_texture: None,
            resolve_level: 0,
            resolve_slice: 0,
            resolve_depth_plane: 0,
            depth_resolve_filter: MultisampleDepthResolveFilter::Sample0,
        }
    }
}

/// `MTLRenderPassStencilAttachmentDescriptor`.
///
/// A store action that resolves resolves into `resolve_texture` by `stencil_resolve_filter`, as
/// a color attachment's resolves (the module's documentation). With a depth attachment that
/// resolves too, both resolve into one view (`VUID-VkRenderingInfo-pDepthAttachment-06086`), else
/// [`Gap::RenderPass`] of [`RenderPassKind::Resolve`].
///
/// Not built: a 3D texture's `depthPlane`, as a depth attachment's.
#[derive(Clone)]
pub struct RenderPassStencilAttachmentDescriptor {
    /// `texture`: the texture whose stencil is rendered into; `None` for no stencil attachment. It
    /// needs `RenderTarget` usage, a format with stencil and one sample.
    pub texture: Option<Texture>,
    /// `level`: the mipmap level rendered into.
    pub level: u32,
    /// `slice`: the array slice or cube face rendered into, the first of a layered pass's
    /// ([`RenderPassDescriptor::render_target_array_length`]).
    pub slice: u32,
    /// `loadAction`: `Clear` by default.
    pub load_action: LoadAction,
    /// `storeAction`: `DontCare` by default.
    pub store_action: StoreAction,
    /// `clearStencil`: 0 by default; its low 8 bits are the stencil's, as Metal keeps them.
    pub clear_stencil: u32,
    /// `resolveTexture`, as a color attachment's.
    pub resolve_texture: Option<Texture>,
    /// `resolveLevel`, as a color attachment's.
    pub resolve_level: u32,
    /// `resolveSlice`, as a color attachment's.
    pub resolve_slice: u32,
    /// `resolveDepthPlane`, as a color attachment's.
    pub resolve_depth_plane: u32,
    /// `stencilResolveFilter`: `Sample0` by default.
    pub stencil_resolve_filter: MultisampleStencilResolveFilter,
}

impl Default for RenderPassStencilAttachmentDescriptor {
    /// Metal's defaults: no texture or resolve texture, levels, slices and planes 0, `Clear` load,
    /// `DontCare` store, a clear stencil of 0, the `Sample0` resolve filter.
    fn default() -> RenderPassStencilAttachmentDescriptor {
        RenderPassStencilAttachmentDescriptor {
            texture: None,
            level: 0,
            slice: 0,
            load_action: LoadAction::Clear,
            store_action: StoreAction::DontCare,
            clear_stencil: 0,
            resolve_texture: None,
            resolve_level: 0,
            resolve_slice: 0,
            resolve_depth_plane: 0,
            stencil_resolve_filter: MultisampleStencilResolveFilter::Sample0,
        }
    }
}

/// `MTLRenderPassDescriptor`: the attachments a render command encoder renders into
/// ([`CommandBuffer::render_command_encoder`](crate::CommandBuffer::render_command_encoder)).
///
/// Not built, and so not fields: a rasterization rate map, tile sizes, imageblock and threadgroup
/// memory lengths and sample buffer attachments.
#[derive(Clone, Default)]
pub struct RenderPassDescriptor {
    /// `colorAttachments`.
    pub color_attachments: [RenderPassColorAttachmentDescriptor; MAX_COLOR_ATTACHMENTS],
    /// `depthAttachment`.
    pub depth_attachment: RenderPassDepthAttachmentDescriptor,
    /// `stencilAttachment`.
    pub stencil_attachment: RenderPassStencilAttachmentDescriptor,
    /// `renderTargetWidth`: where nonzero, the width of Metal's render area, cut to the smallest
    /// attachment's. The pass's draws are cut to that area; its load, store and resolve act on it
    /// rounded up to 32 pixels and cut to the smallest attachment, as a Mac's `Clear` reaches. A
    /// pass with no attachment is that wide.
    pub render_target_width: u32,
    /// `renderTargetHeight`: where nonzero, the height of Metal's render area, cut to the smallest
    /// attachment's, rounded up as the width is for the load, store and resolve. A pass with no
    /// attachment is that tall.
    pub render_target_height: u32,
    /// `defaultRasterSampleCount`: the samples of a pass with no attachment, 0 by default as in
    /// Metal, where such a pass is refused. It draws with pipeline states of that
    /// `raster_sample_count`
    /// ([`DrawKind::AttachmentFormats`](crate::DrawKind::AttachmentFormats) otherwise) and with
    /// those whose rasterization is disabled, which reach their answers through memory alone. A
    /// pass with an attachment takes its attachments' samples and reads none of this, as Metal's
    /// does.
    pub default_raster_sample_count: u32,
    /// `renderTargetArrayLength`: the layers the pass renders, 0 by default. At 2 or more every
    /// attachment and every resolve texture renders that many slices from its own `slice` (a
    /// cube's faces are slices), a 3D texture's colour attachment that many depth planes from its
    /// `depth_plane`, the pass's load, store and resolve act on each of them, and a vertex
    /// function's `[[render_target_array_index]]` `i` renders slice `slice + i` (plane
    /// `depth_plane + i`), an index at or past the length rendering the first; at 0 and 1 the pass
    /// renders the attachment's slice or plane alone, whatever index the vertex function writes,
    /// as Metal's does. A fragment function reads the index as the vertex function wrote it. A 3D
    /// texture's attachment beside another attachment renders, both layered, as Metal with its
    /// validation layer off renders it (its layer stops the pass: "Mixing MTLTextureType3D with
    /// other attachment types is not allowed when renderTargetArrayLength is not zero";
    /// conformance recording `layered-volume-beside-depth`). An attachment or resolve texture with
    /// fewer slices or planes from its own is refused, [`Refusal::AttachmentPlace`] naming the
    /// last slice or plane the pass would render; a length past the device's
    /// `maxFramebufferLayers`, [`Gap::RenderPass`] of [`RenderPassKind::ArrayLength`].
    pub render_target_array_length: u32,
    /// `visibilityResultBuffer`: `None` by default. The command buffer keeps it until it retires.
    /// The pass writes the 8 bytes at each offset a `Boolean` or `Counting` mode of its encoder
    /// takes
    /// ([`RenderCommandEncoder::set_visibility_result_mode`](crate::RenderCommandEncoder::set_visibility_result_mode)),
    /// after its rendering and before its second barrier, ordered as a blit's write is; every other
    /// byte keeps its value, as Metal's pass keeps it under either `visibilityResultType` where its
    /// encoder enables no mode (an Apple M3 Max, macOS 27.0.1).
    pub visibility_result_buffer: Option<Buffer>,
    /// `visibilityResultType`: [`VisibilityResultType::Reset`] by default.
    pub visibility_result_type: VisibilityResultType,
    /// `setSamplePositions:count:` and `getSamplePositions:count:`: where the pass's samples lie
    /// in each pixel, sample `i` at position `i`, or empty, Metal's default, for the device's own
    /// positions. The pass rasterizes at them, each coordinate taken to the nearest sixteenth of
    /// a pixel (a tie up, at most 15/16) and each sample past them at the pixel's corner, as an
    /// Apple M4 took them, through `VK_EXT_sample_locations`
    /// ([`Device::programmable_sample_positions_supported`](crate::Device::programmable_sample_positions_supported)).
    /// A set that comes to Metal's default positions at 1, 2, 4 or 8 samples (Vulkan's standard
    /// locations) rasterizes as an empty one, on every device.
    ///
    /// Refused ([`Refusal::SamplePositions`]), as Metal's validation stops the descriptor: more
    /// positions than the pass's samples, a coordinate outside `[0, 1)`, other positions in a pass
    /// of one sample, or on a device that answers no. Not built
    /// ([`RenderPassKind::SamplePositions`]): other positions at a sample count whose locations the
    /// device does not offer, in a pass that resolves its depth attachment, or beside a depth
    /// attachment whose image format query does not make its image for them. A
    /// fragment function that interpolates at a sample reads its input at the sample's position
    /// here, as on Metal; a mesh pipeline state's that does so is not built
    /// ([`DrawKind::SamplePositions`](crate::DrawKind::SamplePositions)).
    pub sample_positions: Vec<crate::SamplePosition>,
    /// `openGLModeEnabled`, Apple SPI, `false` by default: the pass clips and maps clip space's z as
    /// OpenGL does, whatever its pipeline states' own flag. With `n` and `f` a viewport's `znear`
    /// and `zfar`, the `Clip` depth clip mode keeps `-w <= z <= w`, and the depth is
    /// `n + z / w * (f - n)`, so `z / w` of -1 comes to `2n - f`; the `Clamp` mode clips nothing
    /// and clamps the depth to `[2n - f, f]` (an Apple M3 Max, macOS 27.0.1: the conformance case
    /// `open-gl-pass-depth`). OpenGL's range of `[0, 1]` is the viewport `0.5` to `1`. Drawn
    /// through `VK_EXT_depth_clip_control`'s `negativeOneToOne` with viewports of depths `2n - f`
    /// to `f`.
    ///
    /// A `VkPipeline` holds the mode, and a state's creation makes the one of its own flag
    /// (`PrivateRenderState::open_gl_mode_enabled`): the first draw of a state in a pass of the
    /// other mode makes another. Metal's mode also restarts the pass's indexed lists, which the
    /// encoder is told of apart
    /// ([`PrimitiveRestart::AllOnesInLists`](crate::PrimitiveRestart::AllOnesInLists)).
    ///
    /// Where `2n - f` lies outside `[0, 1]` and the draw's depth shows, in a depth attachment or a
    /// fragment function that may read `[[position]]`'s z or w, the draw goes as in a pass without
    /// the mode, clipped at `z = 0` (Known gaps of render encoders in the README). Refused
    /// ([`RenderPassKind::OpenGlMode`]) on a device that does not answer
    /// [`Device::supports_open_gl_depth_mode`](crate::Device::supports_open_gl_depth_mode).
    pub open_gl_mode_enabled: bool,
}

impl RenderPassDescriptor {
    /// No Metal counterpart: the static notes of the pass's clears, its stores into a texture's
    /// planes (two-plane RGB or converted) and its color resolves, each once,
    /// in [`PrecisionNote`]'s order, decided by the descriptor alone, never by a clear's colour,
    /// and returned by value, with nothing allocated ([`PassNotes`]).
    /// [`PrecisionNote::DeviceColorConversion`] where a color or depth attachment whose clear the
    /// device converts, by its texture's (or view's) format (`metal::format::clear_converted`,
    /// which each texture and view answers once, at its making), loads by `Clear`. The device
    /// converts the clear value's `float`: for a unorm or snorm channel, and a `Depth16Unorm` or
    /// `Depth24Unorm_Stencil8` depth, Vulkan lets it store either code nearest the value, for an
    /// sRGB channel its own encoding, and for a half-float or small-float channel its own
    /// rounding, where Metal stores its own clear's code (an sRGB channel's through its twelve-bit
    /// table); and a target rendered through its 8-bit sRGB word stores the codes of the sRGB
    /// transfer in `f64`. An Apple M3 Max's codes stand in docs/API.md (section 9). Also where a color attachment's texture
    /// is `RGB8_444_2P` or `RGB8_420_2P` and its store action is not `DontCare`, whatever its
    /// load: the pass holds the texture's values in its image of floats as `half`s, as Metal's
    /// tile holds them, each the nearest-even `half` of the `float` written there (a converted
    /// 10-bit format's drawn `float` the `half` toward zero; the clear
    /// colour's, the function's output and a loaded texel), but a blend's result, which the
    /// device's fixed-function blending rounds into the `half` by its own rounding, which Vulkan
    /// leaves to the device, where Metal rounds to nearest even; and its end
    /// stores the image into the planes, the device converting each channel's `half`, clamped to
    /// `[0, 1]`, to its 8-bit code, which Vulkan lets be either code nearest the value, where
    /// Metal rounds to nearest (`metal::format::ycbcr_renders`), 0.5, its one tie, to 128; an
    /// `RGB8_420_2P` chroma code the store's draw works out as Metal does, from the codes of its
    /// 2 x 2 group's clamped channels, their sum rounded half up. Also where it is a converted
    /// texture (`YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`,
    /// `YCBCR10_422_2P`, `YCBCR10_444_2P`) and its store
    /// action is not `DontCare`: the store's kernel works Metal's codes in integers
    /// (`metal2vulkan::pipeline::OwnKernel::YCbCrStore`) and writes each to its plane's normalized
    /// storage view as the `float` of the code over `2^8 - 1` (a 10-bit code's word over
    /// `2^16 - 1`), which the device rounds to the plane's code, either code nearest the value
    /// times the format's largest code; a blend into its image of floats carries the note at its
    /// pipeline.
    /// [`PrecisionNote::DeviceRoundedResolve`] where a color attachment's store action resolves
    /// (or is `Unknown` with a resolve texture), as Vulkan's `AVERAGE` leaves the average's
    /// rounding, and an sRGB format's conversion, to the device. Empty where neither holds: an
    /// integer clear's code is the runtime's own (truncated and saturated), a 32-bit float clear
    /// or 32-bit depth stores the `float`, and a depth or stencil resolve keeps one sample's value,
    /// or the least or greatest.
    pub fn precision_notes(&self) -> PassNotes {
        let mut notes = PassNotes::default();
        let depth = &self.depth_attachment;
        if depth.load_action == LoadAction::Clear
            && (depth.texture.as_ref()).is_some_and(Texture::clear_converted)
        {
            notes = notes.with(0);
        }
        for c in &self.color_attachments {
            let Some(texture) = &c.texture else {
                continue;
            };
            if c.load_action == LoadAction::Clear && texture.clear_converted() {
                notes = notes.with(0);
            }
            let stores_planes = crate::texture::renders_planes(texture.descriptor().pixel_format)
                && c.store_action != StoreAction::DontCare;
            if stores_planes {
                notes = notes.with(0);
            }
            // `resolving`'s `Ok(true)`, without its refusal, which the encoder's check makes: an
            // action that resolves, or `Unknown`, with a resolve texture.
            let store = c.store_action;
            if c.resolve_texture.is_some() && (resolves(store) || store == StoreAction::Unknown) {
                notes = notes.with(1);
            }
        }
        notes
    }
}

/// No Metal counterpart: a render pass's static notes
/// ([`RenderPassDescriptor::precision_notes`]), each at most once, which iterate in
/// [`PrecisionNote`]'s order: [`PrecisionNote::DeviceColorConversion`], then
/// [`PrecisionNote::DeviceRoundedResolve`] ([`PassNotesIter`]). A bit set, copied and iterated
/// with nothing allocated; empty where the pass carries neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PassNotes {
    /// Bit `i` set where the pass carries `PASS_NOTES[i]`.
    bits: u8,
}

/// The notes a [`PassNotes`] holds, by bit, in [`PrecisionNote`]'s order.
const PASS_NOTES: [PrecisionNote; 2] = [
    PrecisionNote::DeviceColorConversion,
    PrecisionNote::DeviceRoundedResolve,
];

impl PassNotes {
    /// The set with `PASS_NOTES[at]` added.
    fn with(self, at: usize) -> PassNotes {
        PassNotes {
            bits: self.bits | 1 << at,
        }
    }
}

impl IntoIterator for PassNotes {
    type Item = PrecisionNote;
    type IntoIter = PassNotesIter;

    #[inline]
    fn into_iter(self) -> PassNotesIter {
        PassNotesIter { bits: self.bits }
    }
}

/// No Metal counterpart: the notes of a [`PassNotes`] not yet taken, in [`PrecisionNote`]'s
/// order.
#[derive(Clone, Debug)]
pub struct PassNotesIter {
    bits: u8,
}

impl Iterator for PassNotesIter {
    type Item = PrecisionNote;

    #[inline]
    fn next(&mut self) -> Option<PrecisionNote> {
        if self.bits == 0 {
            return None;
        }
        let at = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some(PASS_NOTES[at])
    }
}

/// The device's depth and stencil resolve modes
/// (`VkPhysicalDeviceVulkan12Properties`, Vulkan 1.2's depth-stencil resolve properties).
#[derive(Clone, Copy)]
pub(crate) struct ResolveModes {
    /// `supportedDepthResolveModes`.
    pub(crate) depth: vk::ResolveModeFlags,
    /// `supportedStencilResolveModes`.
    pub(crate) stencil: vk::ResolveModeFlags,
    /// `independentResolveNone`: one aspect of a depth-stencil attachment may resolve while the
    /// other does not.
    pub(crate) independent_none: bool,
    /// `independentResolve`: the two aspects may resolve by different modes.
    pub(crate) independent: bool,
}

/// The resolve of an attachment of a checked pass: a view of its resolve texture's level and
/// the pass's layers from its slice, and the mode Vulkan resolves by.
pub(crate) struct Resolve {
    pub(crate) texture: Texture,
    pub(crate) attachment: Attachment,
    /// The layout the pass resolves into it in: its home, or the attachment layout for an image
    /// whose home is shader-read-only, which the pass moves there and back.
    pub(crate) layout: vk::ImageLayout,
    pub(crate) mode: vk::ResolveModeFlags,
    /// Where it resolves into the texture's resolve image, in place of a linear or a depth image
    /// that takes no attachment usage, or into a texture of the runtime's own, in place of planes
    /// of a 3D texture the resolve command does not take: the copy of the image into the buffer's
    /// bytes or into the texture's image, which the pass's end records, cut to its render area
    /// (`Texture::resolve_attachment`, `Texture::resolve_between`).
    pub(crate) copy: Option<ResolveCopy>,
    /// Where it resolves into a marked plane in a pass that mixes it ([`mixes_linear`]): the
    /// stand-in it resolves into in the plane's place, which the pass's end copies into the plane.
    pub(crate) stand_in: Option<StandIn>,
    /// The pass moves it and has not yet: it is in its home layout until the pass's first
    /// barrier, or for an attachment a copy or a move ahead of the rendering.
    pub(crate) at_home: bool,
    /// Into a depth plane of a level of a 3D texture another plane of which an earlier colour
    /// attachment resolves into: a barrier names every plane of the level ([`range`]), so the
    /// earlier one's moves it.
    pub(crate) follows: bool,
    /// Into planes of a 3D texture, of samples and a texture that both take the transfer usages:
    /// the resolve command makes it behind the pass's rendering, which resolves nothing there
    /// (`RenderCommandEncoder::resolve_behind`), as a driver's rendering can leave such a plane as
    /// it was; or a draw of the runtime's own, of a format whose codes no device averages. Its image
    /// stays at home until then.
    pub(crate) behind: Option<Behind>,
}

/// What makes a resolve behind the pass's rendering ([`Resolve::behind`]).
#[derive(Clone)]
pub(crate) enum Behind {
    /// The resolve command, into planes of a 3D texture: the first of them, which the attachment's
    /// layer does not name (a 3D level has one). None where the driver's command writes another
    /// plane ([`DriverBug::PlaneResolve`]), whose rendering resolves into each right.
    Planes(u32),
    /// A draw for each layer, which averages the samples' values
    /// (`metal2vulkan::pipeline::own_level_draw`): the samples hold sRGB codes in an image of
    /// UNORM ones (`crate::texture::srgb_texels`).
    Drawn(Arc<Drawn>),
}

/// The draws of [`Behind::Drawn`].
#[derive(Clone)]
pub(crate) struct Drawn {
    pub(crate) pipeline: vk::Pipeline,
    /// The samples' element of set 1's sampled-image array, and the pass's first slice there.
    pub(crate) element: (u32, u32),
    /// The resolve texture's view of each layer, and its draw's parameter block, which each
    /// command buffer writes as the pass begins in it.
    pub(crate) layers: Vec<(Attachment, u64)>,
}

impl Resolve {
    /// The draws that make it, where draws do.
    pub(crate) fn drawn_mut(&mut self) -> Option<&mut Drawn> {
        match &mut self.behind {
            Some(Behind::Drawn(drawn)) => Some(Arc::make_mut(drawn)),
            _ => None,
        }
    }
}

impl Resolve {
    /// The resolve of a pass that goes on ([`Pass::continued`]), into the same level and layers,
    /// which are at home between the two.
    fn continued(&self, device: &Device) -> Resolve {
        Resolve {
            texture: self.texture.held_with(device),
            attachment: self.attachment.clone(),
            copy: self.copy.clone(),
            stand_in: self.stand_in.as_ref().map(StandIn::continued),
            at_home: false,
            behind: self.behind.clone(),
            ..*self
        }
    }

    /// Where its copy writes a depth or stencil texture, where it makes that one.
    fn depth(&self) -> Option<&ResolvedDepth> {
        match &self.copy {
            Some(ResolveCopy::Depth(into)) => Some(into),
            _ => None,
        }
    }

    /// Whether the pass moves its image out of home and back, by a barrier of its own
    /// ([`follows`](Self::follows)): where it resolves into a layout other than home, and for a
    /// resolve image (`copy`), which each pass moves from undefined and
    /// whose move at the pass's end orders the resolve's writes before its copy, of the same
    /// layout under unified image layouts.
    pub(crate) fn moves(&self) -> bool {
        self.copy.is_some() || self.layout != self.attachment.home && !self.follows
    }

    /// The layout the pass moves its image away from: its home, or undefined for a resolve image
    /// (`copy`), which keeps nothing between passes: each resolves every texel of its render
    /// area into it, and copies those alone.
    pub(crate) fn from(&self) -> vk::ImageLayout {
        match self.copy {
            Some(_) => vk::ImageLayout::UNDEFINED,
            None => self.attachment.home,
        }
    }

    /// The barrier that moves its level and layers, every aspect, from `old` to `new`, after
    /// every earlier command and before every later one.
    pub(crate) fn barrier(
        &self,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let a = &self.attachment;
        layout_barrier(a.image, range(a), old, new)
    }
}

/// The level and layers of `a`, every aspect, as a barrier names them (a 3D image's as
/// [`barrier_layers`] does).
pub(crate) fn range(a: &Attachment) -> vk::ImageSubresourceRange {
    let [base_array_layer, layer_count] = barrier_layers(a.volume, a.layer, a.layers);
    vk::ImageSubresourceRange {
        aspect_mask: a.aspects,
        base_mip_level: a.level,
        level_count: 1,
        base_array_layer,
        layer_count,
    }
}

/// A marked surface plane's stand-in in a pass that mixes the plane with another attachment
/// ([`mixes_linear`]): the optimal image the pass renders or resolves into in the plane's place
/// (`TextureObject::stand_in`), in the attachment layout through the rendering (`layout`), and the
/// copies of the pass's render area that its begin and its end make between it and the plane,
/// which stays in its home layout, general (`crate::render_encoder`). Between the pieces of a pass
/// parted in its command buffer it stays in the layout the pass renders it in.
#[derive(Clone)]
pub(crate) struct StandIn {
    /// The stand-in's attachment view and its image.
    pub(crate) view: Arc<AttachmentView>,
    pub(crate) image: vk::Image,
    /// The plane's image, and its level and layer the pass renders.
    pub(crate) plane: vk::Image,
    pub(crate) level: u32,
    pub(crate) layer: u32,
    /// A texel's bytes on load. The store of a combined image names only stencil.
    pub(crate) texel: u32,
    /// The aspects of the stand-in, covered together by its barriers and initial copy.
    pub(crate) aspects: vk::ImageAspectFlags,
    /// The pass needs the plane's prior content, including any packed depth to preserve.
    pub(crate) copy_in: bool,
    /// The pass stores into the plane (a store action but `DontCare`, or a resolve): its end
    /// copies the stand-in into the plane.
    pub(crate) copy_out: bool,
    /// The layout the pass renders the stand-in in: the attachment layout, or the general one
    /// under unified image layouts (`Core::home`), where its copies name it in the general layout
    /// too ([`copy_layout`](Self::copy_layout)).
    pub(crate) layout: vk::ImageLayout,
}

impl StandIn {
    /// The stand-in of a pass that goes on ([`Pass::continued`]), which holds what the piece ahead
    /// rendered into it.
    fn continued(&self) -> StandIn {
        StandIn {
            copy_in: false,
            ..self.clone()
        }
    }

    /// The stand-in of `texture`'s marked plane for its attachment `a`, its copies as `copy_in`
    /// and `copy_out` say.
    ///
    /// Err: as `TextureObject::stand_in`.
    fn of(
        core: &Core,
        texture: &Texture,
        a: &Attachment,
        copy_in: bool,
        copy_out: bool,
    ) -> Result<StandIn, Error> {
        let (view, image) = texture.stand_in(a)?;
        Ok(StandIn {
            view,
            image,
            plane: a.image,
            level: a.level,
            layer: a.layer,
            texel: if a.aspects.contains(vk::ImageAspectFlags::STENCIL) {
                match a.format {
                    vk::Format::D32_SFLOAT_S8_UINT => 8,
                    _ => 4,
                }
            } else {
                texture.unit().map_or(0, |unit| unit.bytes)
            },
            aspects: a.aspects,
            copy_in,
            copy_out,
            layout: core.home(vk::ImageLayout::ATTACHMENT_OPTIMAL),
        })
    }

    /// The layout a copy names the stand-in in, for its role's `transfer` layout: the general
    /// layout where the pass renders it in the general layout (under unified image layouts),
    /// `transfer` elsewhere.
    pub(crate) fn copy_layout(&self, transfer: vk::ImageLayout) -> vk::ImageLayout {
        match self.layout == vk::ImageLayout::GENERAL {
            true => vk::ImageLayout::GENERAL,
            false => transfer,
        }
    }

    /// The barrier that moves the stand-in from `old` to `new`, after every earlier command and
    /// before every later one.
    pub(crate) fn barrier(
        &self,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let range = vk::ImageSubresourceRange {
            aspect_mask: self.aspects,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        layout_barrier(self.image, range, old, new)
    }

    /// The copy of the render area `reach` between the plane and the stand-in: into the stand-in
    /// (`into`), or out of it into the plane.
    pub(crate) fn region(&self, reach: [u32; 2], into: bool) -> vk::ImageCopy {
        let layers = |mip_level, base_array_layer| vk::ImageSubresourceLayers {
            aspect_mask: if into {
                self.aspects
            } else {
                self.aspects & !vk::ImageAspectFlags::DEPTH
            },
            mip_level,
            base_array_layer,
            layer_count: 1,
        };
        let (plane, stand_in) = (layers(self.level, self.layer), layers(0, 0));
        let (src_subresource, dst_subresource) = match into {
            true => (plane, stand_in),
            false => (stand_in, plane),
        };
        vk::ImageCopy {
            src_subresource,
            src_offset: vk::Offset3D::default(),
            dst_subresource,
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D {
                width: reach[0],
                height: reach[1],
                depth: 1,
            },
        }
    }

    /// The bytes of one copy of the render area `reach`.
    pub(crate) fn bytes(&self, reach: [u32; 2], into: bool) -> u64 {
        let texel = if !into && self.aspects.contains(vk::ImageAspectFlags::STENCIL) {
            1
        } else {
            self.texel
        };
        u64::from(reach[0]) * u64::from(reach[1]) * u64::from(texel)
    }
}

/// A two-plane RGB or converted colour attachment's parts beside its image of floats, which its
/// target renders ([`Target`]'s `attachment`): the pass's own draws load the image from the
/// texture's planes as the pass begins, where its load action is `Load`, and the pass's end stores
/// it into them, where its store action is not `DontCare` (`crate::render_encoder`): a two-plane
/// RGB attachment's by draws into the planes as attachments, a converted one's by a dispatch of
/// its store kernel over the box the pass wrote.
pub(crate) struct YCbCrTarget {
    /// The image of floats' texture, which the command buffer keeps, once the pass's begin made
    /// or took it ([`Pass::floats`]).
    pub(crate) floats: Option<Texture>,
    /// The image of floats' element of set 1, which the store reads.
    pub(crate) element: u32,
    /// The chroma plane, which the command buffer keeps.
    pub(crate) chroma: Texture,
    /// The luma and the chroma plane as the store's attachments.
    pub(crate) planes: [Attachment; 2],
    /// The store's reach, clipped to this attachment alone, set in [`Pass::floats`].
    pub(crate) reach: [u32; 2],
    /// Whether the store writes a half-size chroma plane in a separate draw: of the two-plane RGB
    /// formats, the 4:2:0 one's.
    pub(crate) halved: bool,
    /// The load's pipeline, made as the pass begins (null where the pass loads nothing).
    pub(crate) loaded: vk::Pipeline,
    /// The store's second pipeline, made as the pass begins: an `RGB8_420_2P` target's chroma
    /// store, whose draw writes the chroma plane at half size after the luma's
    /// ([`stored`](Self::stored)). `None` for `RGB8_444_2P`, whose one store draw writes both
    /// planes, and where the pass stores nothing.
    pub(crate) chroma_store: Option<vk::Pipeline>,
    /// Whether the pass's begin loads the planes: for a `Load` action, in the first piece of a
    /// parted pass ([`Pass::ahead`]).
    pub(crate) load: bool,
    /// Whether the planes keep the texels no draw covers, for a `Load` action.
    pub(crate) keeps: bool,
    /// Whether the pass stores into the planes: its store action is not `DontCare`.
    pub(crate) store: bool,
    /// The device addresses of the load's and the store's parameter blocks, each the element its
    /// draw reads, written as the pass begins, before any command of it is recorded, so nothing
    /// after can fail (0 where the pass makes no such draw).
    pub(crate) blocks: [u64; 2],
    /// The store's pipeline, made as the pass begins (null where the pass stores nothing): a
    /// converted attachment's store kernel's compute pipeline.
    pub(crate) stored: vk::Pipeline,
    /// A converted attachment's layout, range and matrix: its store is the kernel's
    /// (`metal2vulkan::pipeline::OwnKernel::YCbCrStore`), its planes ([`planes`](Self::planes))
    /// the images it writes, which are never attachments. `None` for a two-plane RGB one.
    pub(crate) converted: Option<ConvertedPlanes>,
    /// A converted attachment's store: the first of its texture's run of level elements, its
    /// planes' storage views (`Texture::ycbcr_store_run`), and its parameter block, reserved as
    /// the pass begins and written as it ends, so nothing at the end can fail.
    pub(crate) store_at: Option<(u32, Reserved)>,
    /// A converted attachment's box of luma texels its loaded pass's draws may write, per axis
    /// `[first, end)`: the bounds of the scissors each draw records, cut to Metal's render area,
    /// grown at each draw, empty until one (`crate::render_encoder`).
    pub(crate) drawn: [[u32; 2]; 2],
}

impl YCbCrTarget {
    /// The parts of a pass that goes on ([`Pass::continued`]): the image of floats holds what the
    /// piece ahead rendered, so the planes are not loaded again, and the box is the one that piece's
    /// draws came to.
    fn continued(&self, device: &Device) -> YCbCrTarget {
        YCbCrTarget {
            floats: (self.floats.as_ref()).map(|floats| floats.held_with(device)),
            chroma: self.chroma.held_with(device),
            planes: self.planes.clone(),
            loaded: vk::Pipeline::null(),
            chroma_store: None,
            load: false,
            blocks: [0; 2],
            stored: vk::Pipeline::null(),
            store_at: None,
            ..*self
        }
    }

    /// Grows the box of a converted attachment's loaded pass ([`drawn`](Self::drawn)) by the
    /// pixels `[x, y]` a draw covers, each axis `[first, end)`; an empty one adds nothing.
    pub(crate) fn drew(&mut self, [x, y]: [[u32; 2]; 2]) {
        if self.converted.is_none() || !self.keeps || x[0] >= x[1] || y[0] >= y[1] {
            return;
        }
        let [bx, by] = &mut self.drawn;
        match bx[0] < bx[1] && by[0] < by[1] {
            true => {
                *bx = [bx[0].min(x[0]), bx[1].max(x[1])];
                *by = [by[0].min(y[0]), by[1].max(y[1])];
            }
            false => self.drawn = [x, y],
        }
    }

    /// The box a converted attachment's store writes, per axis `[first, end)`: a loaded pass's
    /// draws' box ([`drawn`](Self::drawn)), and the store's reach for a pass that clears or does
    /// not care, as it stores every texel it reaches.
    pub(crate) fn store_box(&self) -> [[u32; 2]; 2] {
        match self.keeps {
            true => self.drawn,
            false => [[0, self.reach[0]], [0, self.reach[1]]],
        }
    }
}

/// One attachment of a checked pass.
pub(crate) struct Target {
    pub(crate) texture: Texture,
    pub(crate) attachment: Attachment,
    /// The layout the pass renders it in: its home, or the attachment layout for an image whose
    /// home is shader-read-only, which the pass moves there and back; the feedback layout once a
    /// draw of the pass read it through a texture (`crate::render_encoder`).
    pub(crate) layout: vk::ImageLayout,
    pub(crate) load: vk::AttachmentLoadOp,
    pub(crate) store: vk::AttachmentStoreOp,
    /// The pass renders its aspect read-only now ([`Pass::set_still`]).
    pub(crate) still: bool,
    pub(crate) clear: vk::ClearValue,
    /// Where its store action resolves, its resolve, boxed: a pass that resolves nothing moves
    /// no resolve's room.
    pub(crate) resolve: Option<Box<Resolve>>,
    /// Where it is a marked plane in a pass that mixes it ([`mixes_linear`]): the stand-in the pass
    /// renders into in its place. Its own layout stays its home, general.
    pub(crate) stand_in: Option<StandIn>,
    /// Present for two-plane RGB color attachments rendered through a backing `RGBA16Float` image.
    pub(crate) ycbcr: Option<Box<YCbCrTarget>>,
    /// A depth plane of a level of a 3D texture another plane of which is an earlier attachment: a
    /// barrier names every plane of the level ([`range`]), so the earlier one's moves it.
    pub(crate) follows: bool,
    /// The pass moves it and has not yet: it is in its home layout until the pass's first
    /// barrier, or for an attachment a copy or a move ahead of the rendering.
    pub(crate) at_home: bool,
}

impl Target {
    /// Whether this attachment renders the given level and layer of its image.
    pub(crate) fn renders(&self, (level, layer): (u32, u32)) -> bool {
        let a = &self.attachment;
        a.level == level && (a.layer..a.layer + a.layers).contains(&layer)
    }

    /// The attachment of a pass that goes on ([`Pass::continued`]): the same level and layers,
    /// loaded. One an earlier pass of the command buffer before left in the feedback layout
    /// (`crate::loops`) went home at its end, so this one renders it as a pass that finds it there.
    fn continued(&self, device: &Device) -> Target {
        let layout = match self.layout {
            vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT => {
                rendered_in(self.attachment.home)
            }
            layout => layout,
        };
        Target {
            layout,
            texture: self.texture.held_with(device),
            attachment: self.attachment.clone(),
            load: vk::AttachmentLoadOp::LOAD,
            resolve: (self.resolve.as_deref()).map(|resolve| Box::new(resolve.continued(device))),
            stand_in: self.stand_in.as_ref().map(StandIn::continued),
            ycbcr: (self.ycbcr.as_deref()).map(|y| Box::new(y.continued(device))),
            at_home: false,
            ..*self
        }
    }

    /// Whether the pass moves its image out of home and back, by a barrier of its own
    /// ([`follows`](Self::follows)).
    pub(crate) fn moves(&self) -> bool {
        self.layout != self.attachment.home && !self.follows
    }

    /// Whether its load writes its whole level before anything reads it: `Clear` or `DontCare`
    /// over a Vulkan render area, `reach` ([`Pass::reach`]), of the level's size.
    pub(crate) fn writes_whole(&self, reach: [u32; 2]) -> bool {
        let writes = matches!(
            self.load,
            vk::AttachmentLoadOp::CLEAR | vk::AttachmentLoadOp::DONT_CARE
        );
        writes && reach == self.attachment.extent
    }

    /// The colour the pass clears it to, as its rendering's load clears it: `None` for an
    /// attachment the pass loads or does not care for, and for the stencil attachment.
    pub(crate) fn clear_color(&self) -> Option<vk::ClearColorValue> {
        let color = self.attachment.aspects == vk::ImageAspectFlags::COLOR;
        if !color || self.load != vk::AttachmentLoadOp::CLEAR {
            return None;
        }
        // SAFETY: a colour attachment's clear value is its colour (`Pass::check`).
        Some(unsafe { self.clear.color })
    }

    /// Its load and store operations; `resumed`, for a rendering the pass begins again. A
    /// read-only aspect is loaded and never stored: an attachment that the load or the store
    /// writes takes no other access in its rendering (`VUID-vkCmdDraw-None-09003`).
    pub(crate) fn ops(&self, resumed: bool) -> (vk::AttachmentLoadOp, vk::AttachmentStoreOp) {
        let load = match resumed || self.still {
            true => vk::AttachmentLoadOp::LOAD,
            false => self.load,
        };
        let store = match self.still {
            true => vk::AttachmentStoreOp::NONE,
            false => self.store,
        };
        (load, store)
    }

    /// Its `VkRenderingAttachmentInfo`; `resumed`, for a rendering the pass begins again, which
    /// loads what the pass stored.
    /// Where it resolves, the rendering resolves it as it ends, each time it begins, but for a
    /// resolve made behind it.
    pub(crate) fn info(&self, resumed: bool) -> vk::RenderingAttachmentInfo<'static> {
        let (view, layout) = match &self.stand_in {
            Some(s) => (s.view.handle(), s.layout),
            None => (self.attachment.view, self.layout),
        };
        let (load, store) = self.ops(resumed);
        let info = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(layout)
            .load_op(load)
            .store_op(store)
            .clear_value(self.clear);
        match self.resolve_in_rendering() {
            Some(r) => {
                let (view, layout) = match &r.stand_in {
                    Some(s) => (s.view.handle(), s.layout),
                    None => (r.attachment.view, r.layout),
                };
                info.resolve_mode(r.mode)
                    .resolve_image_view(view)
                    .resolve_image_layout(layout)
            }
            None => info,
        }
    }

    /// Its resolve where the rendering makes it.
    pub(crate) fn resolve_in_rendering(&self) -> Option<&Resolve> {
        self.resolve.as_deref().filter(|r| r.behind.is_none())
    }

    /// The barrier that moves its level and layers, every aspect, from `old` to `new`, after
    /// every earlier command and before every later one.
    pub(crate) fn barrier(
        &self,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let a = &self.attachment;
        layout_barrier(a.image, self.range(), old, new)
    }

    /// Its level and layers, every aspect.
    pub(crate) fn range(&self) -> vk::ImageSubresourceRange {
        range(&self.attachment)
    }
}

/// A barrier that moves `range` of `image` from `old` to `new` within its queue family, with no
/// scopes yet.
pub(crate) fn moved(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
}

/// The barrier that moves `range` of `image` from `old` to `new`, after every earlier command and
/// before every later one.
pub(crate) fn layout_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    moved(image, range, old, new)
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
}

/// The granularity, in pixels a side, to which a pass's Vulkan render area rounds Metal's area up
/// (`Pass::reach`).
pub(crate) const REACH: u32 = 32;

/// A pass descriptor checked against its textures: its attachments, by index for the colors,
/// and its two areas.
pub(crate) struct Pass {
    /// Up to the last color attachment with a texture.
    pub(crate) colors: Vec<Option<Target>>,
    /// The second plane of each color attachment of a format Metal holds in two planes
    /// (`RGB10A8_2P_XR10`'s alpha plane), in index order: a color attachment of its own, past the
    /// last of `colors`, at the place `metal::format::second_plane_attachments` gives it, as a
    /// render pipeline of the pass's formats places it. Its load, store and clear are its
    /// attachment's, its clear the alpha's byte (`metal::format::second_plane_clear`).
    pub(crate) planes: Vec<Target>,
    /// Each of `colors`' formats by index, `UNDEFINED` for an absent one, then each of `planes`':
    /// the colour formats a render pipeline state's content renders into the pass with
    /// (`RenderCompiled::renders_into`, at each set of a state), one slice made at
    /// [`check`](Self::check) and again where [`floats`](Self::floats) puts a target's image of
    /// floats in its place. They are held in the pass ([`Formats`]), as each render encoder makes
    /// its pass.
    pub(crate) formats: Formats,
    /// The depth attachment and the stencil attachment: one view of one image where both are set
    /// (`Pass::check`), each with its own load, store and clear.
    pub(crate) depth: Option<Target>,
    pub(crate) stencil: Option<Target>,
    /// The aspects of their image the pass renders read-only now ([`Pass::set_still`]), the bits
    /// of depth and stencil in one byte, as an encoder holds the pass.
    still: u8,
    /// Metal's area: the smallest attachment's level, cut to `renderTargetWidth` and
    /// `renderTargetHeight` where they are set. Every scissor, the default viewport and scissor,
    /// the areas a draw fetches and the shadows are cut to it.
    pub(crate) area: [u32; 2],
    /// The Vulkan render area, where the load, store and resolve operations act: `area` rounded up
    /// to [`REACH`] pixels a side, cut to the smallest attachment's level.
    pub(crate) reach: [u32; 2],
    /// `renderTargetWidth` and `renderTargetHeight` as its descriptor sets them.
    size: [u32; 2],
    /// Every attachment's samples, one bit: the pass refuses attachments of two counts.
    pub(crate) samples: vk::SampleCountFlags,
    /// The layers every attachment and resolve renders from its own slice:
    /// `renderTargetArrayLength`, at least 1. The rendering's `layerCount`, and the length each
    /// draw pushes to a vertex function that writes `[[render_target_array_index]]`
    /// (`PushField::RenderTargetArrayLength`), which stores `Layer` 0 for an index at or past it.
    pub(crate) layers: u32,
    /// Whether any attachment resolves: a pass that resolves nothing walks no resolve as its
    /// encoder begins and ends ([`Pass::resolves`]).
    pub(crate) resolving: bool,
    /// Bit `id % 64` for the hazard id of each attachment's texture ([`Pass::may_render`]).
    hazards: u64,
    /// Whether a converted colour attachment of the pass loads, so its store writes the box its
    /// draws cover ([`YCbCrTarget::drawn`]): a pass with none takes no box at a draw.
    pub(crate) boxes_draws: bool,
    /// The sample locations the pass rasterizes at, where its descriptor sets positions other
    /// than the defaults (`crate::positions::check`): its draws take pipelines made for them, and
    /// the encoder records them before its first draw.
    pub(crate) positions: Option<crate::positions::PassPositions>,
    /// The positions its descriptor sets, as set, which a fragment function that calls
    /// `get_sample_position()` reads (`crate::positions::words`): empty for the defaults.
    pub(crate) set_positions: Vec<crate::SamplePosition>,
    /// The pass is in OpenGL mode ([`RenderPassDescriptor::open_gl_mode_enabled`]).
    pub(crate) open_gl: bool,
    /// On a device without the attachment feedback loop, the render pass objects, framebuffer and
    /// clear values its begins name (`crate::render_pass`), which the encoder sets as it begins
    /// the pass; `None` on a device with the loop, where the pass is a dynamic
    /// rendering.
    pub(crate) objects: Option<crate::render_pass::Begun>,
    /// Whether an attachment or a resolve of the pass renders through a stand-in
    /// ([`mixes_linear`]): a pass with none walks none ([`Pass::stand_ins`]).
    pub(crate) stands_in: bool,
    /// A piece of the pass comes ahead of this one, or behind it, in its command buffer
    /// (`RenderCommandEncoder::execute_chosen`): the images the pass renders in an attachment's
    /// place (`YCbCrTarget`, [`StandIn`]) go from one to the next as they are, which the first
    /// loads and the last stores.
    pub(crate) ahead: bool,
    pub(crate) behind: bool,
    /// The pass clears its depth, and its stencil where it clears that, in a rendering of its own
    /// ahead of the one that draws, which loads them (`TextureInner::clears_depth_apart`): a clear
    /// of the whole level. A pass begun through render pass objects never does.
    pub(crate) clears_apart: bool,
    /// The colour attachment its rendering takes the draws' stencil outputs in, on a device without
    /// stencil export (`crate::stencil_values`): from before the first draw that writes one until
    /// the rendering ends, whose end stores them. None of its [`colors`](Self::colors), nor of
    /// its [`formats`](Self::formats), but where its draws write none of eight, whose one it takes
    /// the place of ([`attaches`](Self::attaches)).
    pub(crate) values: Option<Box<Values>>,
}

/// What [`crate::kept::KEPT_BOUND`] counts of a pass and its lists' room, of every attachment and
/// every second plane.
const _: () =
    assert!(size_of::<Pass>() + 2 * MAX_COLOR_ATTACHMENTS * size_of::<Option<Target>>() <= 8 << 10);

impl Default for Pass {
    /// A pass of nothing, for [`check`](Pass::check) to fill.
    fn default() -> Pass {
        Pass {
            colors: Vec::new(),
            planes: Vec::new(),
            formats: Formats::none(),
            depth: None,
            stencil: None,
            area: [0; 2],
            size: [0; 2],
            reach: [0; 2],
            samples: vk::SampleCountFlags::empty(),
            layers: 1,
            resolving: false,
            hazards: 0,
            boxes_draws: false,
            positions: None,
            set_positions: Vec::new(),
            open_gl: false,
            still: 0,
            objects: None,
            stands_in: false,
            ahead: false,
            behind: false,
            clears_apart: false,
            values: None,
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The walks of a pass's resolves ([`Pass::resolves`]) on this thread, which a test reads.
    pub(crate) static RESOLVE_WALKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The walks of a pass's attachments ([`Pass::targets`]) on this thread, which a test reads.
    pub(crate) static TARGET_WALKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Pass {
    /// Releases what it holds, keeping its colour list's room for the next pass checked into it.
    pub(crate) fn clear(&mut self) {
        self.colors.clear();
        self.planes.clear();
        self.formats = Formats::none();
        self.depth = None;
        self.stencil = None;
        self.positions = None;
        self.set_positions.clear();
        self.still = 0;
        self.objects = None;
        self.values = None;
    }

    /// Whether a later render encoder may go on in a rendering of it (`crate::joined`): it has an
    /// attachment, and its rendering's end does no more than store each: it resolves nothing,
    /// renders each in its own image, none of it read-only, at the device's own sample positions.
    /// A plane of a 3D texture and a texture of `Memoryless` storage are not taken.
    pub(crate) fn left_open(&self) -> bool {
        let mut each = (self.colors.iter().flatten())
            .chain(&self.depth)
            .chain(&self.stencil)
            .peekable();
        !self.resolving
            && !self.stands_in
            && self.planes.is_empty()
            && self.still == 0
            && self.set_positions.is_empty()
            && each.peek().is_some()
            && each.all(|t| {
                t.ycbcr.is_none() && !t.attachment.volume && !TextureObject::memoryless(&t.texture)
            })
    }

    /// Whether the pass `d` describes goes on in a rendering of this one, which stored each
    /// attachment ([`left_open`](Self::left_open)): it has the same attachments, each at the same
    /// level and slice, loads each or does not care for it, renders the same area and layers in
    /// the same OpenGL mode, and resolves nothing.
    pub(crate) fn goes_on(&self, d: &RenderPassDescriptor) -> bool {
        let layers = d.render_target_array_length.max(1);
        let same = |texture: &Option<Texture>, t: Option<&Target>, [level, slice]: [u32; 2]| match (
            texture, t,
        ) {
            (None, None) => true,
            (Some(texture), Some(t)) => {
                let [first, layer] = texture.base();
                <crate::texture::Texture as crate::kept::Handle>::address(texture)
                    == <crate::texture::Texture as crate::kept::Handle>::address(&t.texture)
                    && t.attachment.level == first + level
                    && t.attachment.layer == layer + slice
            }
            _ => false,
        };
        // Its load writes nothing, and its store is a store alone.
        let keeps = |load, store, resolve: &Option<Texture>| {
            load != LoadAction::Clear
                && ops(load, store).is_ok()
                && matches!(resolving(store, resolve.is_some()), Ok(false))
        };
        let (z, s) = (&d.depth_attachment, &d.stencil_attachment);
        // The last of this pass's colour attachments names a texture ([`check`](Self::check)).
        let (colors, past) = d.color_attachments.split_at(self.colors.len());
        layers == self.layers
            && [d.render_target_width, d.render_target_height] == self.size
            && d.visibility_result_buffer.is_none()
            && d.sample_positions.is_empty()
            && d.open_gl_mode_enabled == self.open_gl
            && colors.iter().zip(&self.colors).all(|(c, target)| {
                same(&c.texture, target.as_ref(), [c.level, c.slice])
                    && (c.texture.is_none()
                        || keeps(c.load_action, c.store_action, &c.resolve_texture))
            })
            && past.iter().all(|c| c.texture.is_none())
            && same(&z.texture, self.depth.as_ref(), [z.level, z.slice])
            && (z.texture.is_none() || keeps(z.load_action, z.store_action, &z.resolve_texture))
            && same(&s.texture, self.stencil.as_ref(), [s.level, s.slice])
            && (s.texture.is_none() || keeps(s.load_action, s.store_action, &s.resolve_texture))
    }

    /// The first `count` colour attachments in Vulkan order, those that may be their subpass's own
    /// inputs (`floor::Capabilities::in_place_colors`), retaining holes in the Metal attachments
    /// and placing each second plane past the last of them.
    pub(crate) fn input_colors(&self, count: u32) -> impl Iterator<Item = Option<&Target>> {
        self.colors
            .iter()
            .map(Option::as_ref)
            .chain(self.planes.iter().map(Some))
            .take(count as usize)
    }

    /// [`each_target`](Self::each_target), to change.
    pub(crate) fn each_target_mut(&mut self) -> impl Iterator<Item = &mut Target> {
        (self.colors.iter_mut().flatten())
            .chain(&mut self.planes)
            .chain(&mut self.depth)
            .chain(&mut self.stencil)
    }

    /// [`resolves`](Self::resolves), to change.
    pub(crate) fn resolves_mut(&mut self) -> impl Iterator<Item = &mut Resolve> {
        let depth_resolves = self.depth.as_ref().is_some_and(|t| t.resolve.is_some());
        let stencil = self
            .stencil
            .as_mut()
            .filter(|_| !depth_resolves)
            .and_then(|t| t.resolve.as_deref_mut());
        (self.colors.iter_mut().flatten())
            .filter_map(|t| t.resolve.as_deref_mut())
            .chain(self.depth.as_mut().and_then(|t| t.resolve.as_deref_mut()))
            .chain(stencil)
    }

    /// Every attachment's image once, colors first: the stencil attachment's only where there is
    /// no depth attachment, whose image it otherwise is.
    pub(crate) fn targets(&self) -> impl Iterator<Item = &Target> {
        #[cfg(test)]
        TARGET_WALKS.with(|walks| walks.set(walks.get() + 1));
        let stencil = self.stencil.as_ref().filter(|_| self.depth.is_none());
        (self.colors.iter().flatten())
            .chain(&self.planes)
            .chain(&self.depth)
            .chain(stencil)
    }

    /// Every attachment, the stencil attachment where the depth attachment shares its image too.
    fn each_target(&self) -> impl Iterator<Item = &Target> {
        (self.colors.iter().flatten())
            .chain(&self.planes)
            .chain(&self.depth)
            .chain(&self.stencil)
    }

    /// Whether an attachment may be of the texture of hazard id `hazard`, as nearly every texture
    /// a draw samples is not: false only where none is.
    pub(crate) fn may_render(&self, hazard: u32) -> bool {
        self.hazards >> (hazard % u64::BITS) & 1 == 1
    }

    /// Whether its rendering's load clears an attachment: the rendering's begin writes it.
    pub(crate) fn clears_any(&self) -> bool {
        (self.each_target()).any(|t| t.load == vk::AttachmentLoadOp::CLEAR)
    }

    /// Bit `c` for each Metal colour `c` its rendering's load clears, whose second plane, where it
    /// has one, it clears with it.
    pub(crate) fn cleared_colors(&self) -> u8 {
        const { assert!(MAX_COLOR_ATTACHMENTS <= u8::BITS as usize) }
        let cleared = |t: &Option<Target>| {
            (t.as_ref()).is_some_and(|t| t.load == vk::AttachmentLoadOp::CLEAR)
        };
        (self.colors.iter().enumerate())
            .filter(|(_, t)| cleared(t))
            .fold(0, |mask, (color, _)| mask | 1 << color)
    }

    /// Whether its rendering's load writes an attachment: one it clears or does not care for.
    pub(crate) fn loads_write(&self) -> bool {
        (self.each_target()).any(|t| t.load != vk::AttachmentLoadOp::LOAD)
    }

    /// The aspects of its depth and stencil attachment its load writes whole
    /// ([`Target::writes_whole`]).
    pub(crate) fn whole_aspects(&self) -> vk::ImageAspectFlags {
        let whole = |t: &Option<Target>, aspect| match t {
            Some(t) if t.writes_whole(self.reach) => aspect,
            _ => vk::ImageAspectFlags::empty(),
        };
        whole(&self.depth, vk::ImageAspectFlags::DEPTH)
            | whole(&self.stencil, vk::ImageAspectFlags::STENCIL)
    }

    /// The aspects of its depth and stencil attachment the pass renders read-only now
    /// ([`set_still`](Self::set_still)).
    pub(crate) fn still(&self) -> vk::ImageAspectFlags {
        vk::ImageAspectFlags::from_raw(self.still.into())
    }

    /// Has the pass render `still` of its depth and stencil attachment's image read-only from its
    /// next begin, so its draws may read them through textures while they write neither: the image
    /// in the layout read-only in those aspects, each such aspect loaded and not stored. An aspect
    /// the image holds and the pass does not attach may be among them.
    pub(crate) fn set_still(&mut self, still: vk::ImageAspectFlags) {
        self.still = still.as_raw() as u8;
        let depth = (self.depth.iter_mut()).map(|t| (t, vk::ImageAspectFlags::DEPTH));
        let stencil = (self.stencil.iter_mut()).map(|t| (t, vk::ImageAspectFlags::STENCIL));
        for (t, aspect) in depth.chain(stencil) {
            t.still = still.contains(aspect);
            // One the pass moved to the general layout, for a draw that samples the image beside it,
            // stays there.
            let home = match t.layout {
                vk::ImageLayout::GENERAL => t.layout,
                _ => t.attachment.home,
            };
            t.layout = still_in(home, t.attachment.aspects, still);
        }
    }

    /// Whether its rendering's load clears `aspects` of its depth or stencil attachment.
    pub(crate) fn clears_aspects(&self, aspects: vk::ImageAspectFlags) -> bool {
        let clears = |t: &Option<Target>, aspect| {
            aspects.contains(aspect)
                && (t.as_ref()).is_some_and(|t| t.load == vk::AttachmentLoadOp::CLEAR)
        };
        clears(&self.depth, vk::ImageAspectFlags::DEPTH)
            || clears(&self.stencil, vk::ImageAspectFlags::STENCIL)
    }

    /// Whether its rendering's load clears an attachment of `image`, the depth's and the
    /// stencil's each where they share it.
    pub(crate) fn clears(&self, image: vk::Image) -> bool {
        (self.each_target())
            .any(|t| t.load == vk::AttachmentLoadOp::CLEAR && t.attachment.image == image)
    }

    /// Every attachment's resolve, colors first: the stencil attachment's only where the depth
    /// attachment does not resolve, whose resolve view it otherwise shares. Walked only where the
    /// pass is [`resolving`](Pass::resolving).
    pub(crate) fn resolves(&self) -> impl Iterator<Item = &Resolve> {
        #[cfg(test)]
        RESOLVE_WALKS.with(|walks| walks.set(walks.get() + 1));
        let depth = self.depth.as_ref().and_then(|t| t.resolve.as_deref());
        let stencil =
            (self.stencil.as_ref().and_then(|t| t.resolve.as_deref())).filter(|_| depth.is_none());
        (self.colors.iter().flatten())
            .filter_map(|t| t.resolve.as_deref())
            .chain(depth)
            .chain(stencil)
    }

    /// Every stand-in of the pass ([`mixes_linear`]): its colour attachments', then their
    /// resolves', then a separate stencil level where one is needed.
    pub(crate) fn stand_ins(&self) -> impl Iterator<Item = &StandIn> {
        let colors = self.colors[..if self.stands_in { self.colors.len() } else { 0 }]
            .iter()
            .flatten();
        let resolves = colors.clone().filter_map(|t| t.resolve.as_deref());
        (colors.filter_map(|t| t.stand_in.as_ref()))
            .chain(resolves.filter_map(|r| r.stand_in.as_ref()))
            .chain(self.stencil.as_ref().and_then(|t| t.stand_in.as_ref()))
    }

    /// The texture of every attachment and resolve the pass holds out of its home layout: the
    /// attachment layout of a shader-read one, or the feedback layout once a draw of the pass read
    /// it through a slot. A pass that resolves nothing walks no resolve.
    pub(crate) fn held(&self) -> impl Iterator<Item = &Texture> {
        let resolves = (self.resolving.then(|| self.resolves()))
            .into_iter()
            .flatten();
        (self.targets().filter(|t| t.moves()).map(|t| &t.texture))
            .chain(resolves.filter(|r| r.moves()).map(|r| &r.texture))
    }

    /// Names in each of `copies` whose image the pass renders or resolves into, a texture over a
    /// buffer in an image of its own (`crate::over`), the layout the pass holds the image in now:
    /// the copy, recorded while the pass's rendering has ended, takes the image from there and
    /// leaves it there for the rendering to begin again. Any other copy keeps its image's home.
    pub(crate) fn hold<'a>(&self, copies: impl Iterator<Item = &'a mut OverCopy>) {
        for copy in copies {
            let target = (self.each_target())
                .filter(|t| !t.at_home && t.attachment.image == copy.image)
                .map(|t| t.layout);
            let resolve = (self.resolving.then(|| self.resolves()))
                .into_iter()
                .flatten()
                .filter(|r| !r.at_home && r.attachment.image == copy.image)
                .map(|r| r.layout);
            if let Some(layout) = target.chain(resolve).next() {
                copy.layout = layout;
            }
        }
    }

    /// The pass of a render encoder that goes on in another command buffer, or in a later rendering
    /// of its own (`RenderCommandEncoder::continue_in`, `RenderCommandEncoder::execute_chosen`):
    /// the same attachments, areas and resolves, every attachment loaded and none cleared, each held
    /// with `device`, of the command buffer it goes on in. The pass moved none to the feedback
    /// layout itself. One with an attachment rendered through another image (`YCbCrTarget`,
    /// [`StandIn`]) goes on in its own command buffer alone, where nothing comes between that reads
    /// the attachment ([`behind`](Self::behind)).
    pub(crate) fn continued(&self, device: &Device) -> Pass {
        let colors: Vec<_> = (self.colors.iter())
            .map(|t| t.as_ref().map(|t| t.continued(device)))
            .collect();
        let planes: Vec<_> = self.planes.iter().map(|t| t.continued(device)).collect();
        let mut pass = Pass {
            clears_apart: false,
            formats: Formats::of(&colors, &planes),
            colors,
            planes,
            depth: self.depth.as_ref().map(|t| t.continued(device)),
            stencil: self.stencil.as_ref().map(|t| t.continued(device)),
            positions: self.positions.clone(),
            set_positions: self.set_positions.clone(),
            objects: None,
            ahead: true,
            behind: false,
            values: None,
            ..*self
        };
        // Its depth and stencil image is at home between the two, whatever a draw read of it.
        if pass.still != 0 {
            pass.set_still(vk::ImageAspectFlags::empty());
        }
        pass
    }

    /// Records `vkCmdBeginRendering` of the pass into `command`; `resumed`, again after the
    /// encoder ended it early, loading what it stored. Where the pass clears its depth apart
    /// ([`clears_apart`](Self::clears_apart)), the first begin comes after the rendering that does
    /// ([`clear_apart`](Self::clear_apart)). The colours of `drawn`, one bit an index, it leaves
    /// undefined for a draw that clears them (`crate::drawn_clears`).
    ///
    /// # Safety
    ///
    /// `command` records outside any rendering and keeps each attachment's texture until it
    /// retires; each attachment is in the layout the pass renders it in.
    pub(crate) unsafe fn begin(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        resumed: bool,
        drawn: u8,
    ) {
        if let Some(objects) = self.rendered_objects() {
            // SAFETY: as the caller states.
            unsafe { objects.begin(device, command, self, resumed) };
            return;
        }
        // `check` refuses a pass of more.
        let mut colors = [vk::RenderingAttachmentInfo::default(); MAX_COLOR_ATTACHMENTS];
        let mut count = self.colors.len() + self.planes.len();
        let targets = (self.colors.iter().map(Option::as_ref)).chain(self.planes.iter().map(Some));
        for (at, (info, target)) in colors.iter_mut().zip(targets).enumerate() {
            if let Some(target) = target {
                *info = target.info(resumed);
                if drawn >> at & 1 == 1 {
                    info.load_op = vk::AttachmentLoadOp::DONT_CARE;
                }
            }
        }
        if let Some(values) = &self.values {
            let color = values.color as usize;
            colors[color] = values.info();
            count = count.max(color + 1);
        }
        let apart = self.clears_apart && !resumed;
        if apart {
            // SAFETY: as the caller states.
            unsafe { self.clear_apart(device, command) };
        }
        let depth = self.depth.as_ref().map(|t| t.info(resumed || apart));
        let stencil = self.stencil.as_ref().map(|t| t.info(resumed || apart));
        let [width, height] = self.reach;
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(self.layers)
            .color_attachments(&colors[..count]);
        if let Some(depth) = &depth {
            info = info.depth_attachment(depth);
        }
        if let Some(stencil) = &stencil {
            info = info.stencil_attachment(stencil);
        }
        // SAFETY: as the caller states; the render area (`reach`) lies inside every attachment,
        // and every draw's scissor inside Metal's area, which lies inside it; each attachment and
        // resolve is a view of one level and the pass's layers of its image, at most the device's
        // `maxFramebufferLayers` (`Pass::check`), and a depth and a stencil attachment both set are
        // one view.
        unsafe { device.cmd_begin_rendering(command, &info) };
    }

    /// Whether the pass has an attachment of its own at the colour location `color`, a second
    /// plane's included.
    pub(crate) fn attaches(&self, color: u32) -> bool {
        let color = color as usize;
        match color.checked_sub(self.colors.len()) {
            None => self.colors[color].is_some(),
            Some(plane) => plane < self.planes.len(),
        }
    }

    /// The render pass objects its rendering names: those with the stencil values' attachment
    /// while it takes them ([`Values::objects`]), else the pass's own.
    fn rendered_objects(&self) -> Option<&crate::render_pass::Begun> {
        let values = self.values.as_ref().and_then(|v| v.objects.as_ref());
        values.or(self.objects.as_ref())
    }

    /// Records the load actions of the pass's depth and stencil attachments into `command` as a
    /// rendering of their own that draws nothing, and the barrier that makes them visible to the
    /// pass's.
    ///
    /// # Safety
    ///
    /// As [`begin`](Self::begin)'s.
    unsafe fn clear_apart(&self, device: &ash::Device, command: vk::CommandBuffer) {
        // It resolves nothing: the pass's rendering does, as it ends.
        let alone = |t: &Target| {
            t.info(false)
                .resolve_mode(vk::ResolveModeFlags::NONE)
                .resolve_image_view(vk::ImageView::null())
        };
        let depth = self.depth.as_ref().map(alone);
        let stencil = self.stencil.as_ref().map(alone);
        let [width, height] = self.reach;
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(self.layers);
        if let Some(depth) = &depth {
            info = info.depth_attachment(depth);
        }
        if let Some(stencil) = &stencil {
            info = info.stencil_attachment(stencil);
        }
        let tests = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        let write = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
        let cleared = [vk::MemoryBarrier2::default()
            .src_stage_mask(tests)
            .src_access_mask(write)
            .dst_stage_mask(tests)
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | write)];
        // SAFETY: as the caller states; the attachments are the pass's own, as in `begin`.
        unsafe {
            device.cmd_begin_rendering(command, &info);
            device.cmd_end_rendering(command);
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().memory_barriers(&cleared),
            );
        }
    }

    /// Ends the pass's rendering in `command`: `vkCmdEndRendering`, or `vkCmdEndRenderPass2` of a
    /// pass begun through its render pass objects.
    ///
    /// # Safety
    ///
    /// `command` is inside the pass's rendering, which [`begin`](Self::begin) began.
    pub(crate) unsafe fn end(&self, device: &ash::Device, command: vk::CommandBuffer) {
        match self.rendered_objects() {
            // SAFETY: as the caller states.
            Some(objects) => unsafe { objects.end(device, command) },
            // SAFETY: as the caller states.
            None => unsafe { device.cmd_end_rendering(command) },
        }
    }

    /// Each two-plane RGB colour attachment's image of floats on `device`, made at the first pass
    /// that renders its texture and kept for the texture's life ([`Texture::ycbcr_floats`]), in
    /// its target's place: the target renders the image, in the layout a target of it takes (that
    /// of its home, or the general layout as [`check`](Self::check) gives an attachment of the own
    /// inputs form), and the luma plane's view `check` held there goes to the store's
    /// attachments. Called as the pass begins, before any command of it is recorded, so a failed
    /// make leaves the command buffer as it was.
    ///
    /// Err: what [`Texture::ycbcr_floats`] answers; [`Error::Vulkan`] where the image's view
    /// cannot be made.
    pub(crate) fn floats(&mut self, device: &crate::Device) -> Result<(), Error> {
        let swaps = |t: &Target| t.ycbcr.is_some() || t.texture.needs_transient_fetch();
        if !self.colors.iter().flatten().any(swaps) {
            return Ok(());
        }
        for t in self.colors.iter_mut().flatten() {
            let Some(y) = t.ycbcr.as_deref_mut() else {
                continue;
            };
            // The store reaches the pass's area rounded up to 32 pixels a side, cut to this
            // attachment alone: on an Apple M3 Max (macOS 27.0.1), beside a 3 x 3 attachment, a
            // clear of a 40 x 36 target of either format stores 32 x 32 and a load of a 4:2:0 one
            // resamples that band where no fragment runs (the conformance cases
            // `ycbcr-plane-targets-*-wide-*-beside-small`).
            y.reach = std::array::from_fn(|axis| {
                self.area[axis]
                    .next_multiple_of(REACH)
                    .min(t.attachment.extent[axis])
            });
            let floats = t.texture.ycbcr_floats(device)?;
            let (level, layer, layers) =
                (t.attachment.level, t.attachment.layer, t.attachment.layers);
            t.attachment = floats.attachment(level, layer, None, layers)?;
            t.layout = rendered_in(t.attachment.home);
            y.floats = Some(floats);
        }
        // A transient `Memoryless` colour target past the colours the device takes as inputs, or in a
        // pass without `own_inputs`, swaps in its lazy non-transient fallback before `pass.objects`
        // is built.
        let bound = device.core().capabilities.in_place_colors as usize;
        let past: [_; MAX_COLOR_ATTACHMENTS] = std::array::from_fn(|j| {
            let t = self.colors.get(bound + j)?.as_ref();
            t.map(|t| t.texture.hazard_id())
        });
        loop {
            let no_inputs = !device.core().capabilities.feedback_loop
                && !crate::render_pass::own_inputs(device.core(), self);
            let mut swapped = false;
            for (i, slot) in self.colors.iter_mut().enumerate() {
                let Some(t) = slot else { continue };
                if t.texture.needs_transient_fetch()
                    && (no_inputs || i >= bound || past.contains(&Some(t.texture.hazard_id())))
                {
                    let fallback = t.texture.transient_fetch_fallback(device)?;
                    let (lv, ly, lys) =
                        (t.attachment.level, t.attachment.layer, t.attachment.layers);
                    t.attachment = fallback.attachment(lv, ly, None, lys)?;
                    t.layout = rendered_in(t.attachment.home);
                    t.texture = fallback;
                    swapped = true;
                }
            }
            if !swapped {
                break;
            }
        }
        self.formats = Formats::of(&self.colors, &self.planes);
        self.input_layouts(&device.core().capabilities);
        Ok(())
    }

    /// Checks `d` on the device of `core` into this pass, which holds nothing
    /// ([`clear`](Self::clear)); a refused descriptor leaves in it what the check had come to, for
    /// the caller to clear. A two-plane RGB colour attachment's target holds its
    /// luma plane's view until the pass's begin puts its image of floats' there
    /// ([`floats`](Self::floats)).
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture or visibility result buffer;
    /// [`Refusal::AttachmentUsage`]; [`Refusal::AttachmentPlace`]; [`Refusal::AttachmentFormat`];
    /// [`Refusal::ResolveTexture`]; [`Refusal::ResolveFormat`]; [`Refusal::NoAttachmentPass`];
    /// [`Refusal::SamplePositions`]; [`Gap::RenderPass`]; [`Gap::YCbCrPlanes`] for a colour
    /// attachment held as its planes with no image of floats ([`YCbCrPlanesGap::RenderTarget`];
    /// [`YCbCrPlanesGap::LinearStorage`] for a converted one whose planes take no store) or whose
    /// index a later texture took ([`YCbCrPlanesGap::Displaced`]). Also the errors of
    /// `TextureObject::stand_in` and [`Error::Vulkan`] where an attachment's view or a stand-in
    /// cannot be made.
    pub(crate) fn check(
        &mut self,
        core: &Arc<Core>,
        d: &RenderPassDescriptor,
    ) -> Result<(), Error> {
        let gap = |kind| Error::Unsupported(Gap::RenderPass { kind });
        // Metal's 0 and 1 both render the attachment's slice alone.
        let layers = d.render_target_array_length.max(1);
        if layers > core.limits.max_framebuffer_layers {
            return Err(gap(RenderPassKind::ArrayLength));
        }
        let mine = |texture: &Texture| match texture.is_of(core) {
            true => Ok(()),
            false => Err(Error::Refused(Refusal::OtherDevice)),
        };
        if let Some(buffer) = &d.visibility_result_buffer {
            if !buffer.is_of(core) {
                return Err(Error::Refused(Refusal::OtherDevice));
            }
        }
        let mut any_resolve = false;
        let mut two_planes = false;
        for (index, c) in d.color_attachments.iter().enumerate() {
            let Some(texture) = &c.texture else {
                continue;
            };
            mine(texture)?;
            let pf = texture.descriptor().pixel_format;
            two_planes |= formats::second_plane(pf).is_some();
            if formats::is_depth_stencil(pf) || formats::block_extent(pf).is_some() {
                return Err(Error::Refused(Refusal::AttachmentFormat {
                    pixel_format: pf,
                }));
            }
            // A two-plane RGB or converted texture of render-target usage renders through its
            // image of floats, which the pass loads from its planes and stores into them
            // (`crate::render_encoder`), through the elements of its index; no other texture held
            // as its planes renders (`Buffer::new_ycbcr_texture`), a converted one whose planes
            // take no store among them.
            let planes_gap = |cause| {
                Err(Error::Unsupported(Gap::YCbCrPlanes {
                    pixel_format: pf,
                    cause,
                }))
            };
            let ycbcr = match texture.ycbcr_target() {
                Some(..) if !texture.owns_index() => return planes_gap(YCbCrPlanesGap::Displaced),
                None if texture.object().planes_unstored() => {
                    return planes_gap(YCbCrPlanesGap::LinearStorage)
                }
                None if texture.object().held_as_planes() || texture.views_luma() => {
                    return planes_gap(YCbCrPlanesGap::RenderTarget)
                }
                ycbcr => ycbcr,
            };
            // A converted attachment's planes are the images its store kernel writes, never
            // attachments: their parts, of no view, stand in their place, the luma plane's
            // until the pass's begin puts its image of floats' there ([`Pass::floats`]).
            let converted = (ycbcr.as_ref()).and_then(|&(.., converted)| converted);
            let attachment = match converted {
                Some(_) => {
                    // As `attachment` refuses a place past the texture's one level and slice.
                    if c.level != 0 || c.slice != 0 || layers != 1 {
                        let slice = match c.level != 0 || c.slice != 0 {
                            true => c.slice,
                            false => layers - 1,
                        };
                        return Err(Error::Refused(Refusal::AttachmentPlace {
                            level: c.level,
                            slice,
                        }));
                    }
                    texture.plane_part()
                }
                None => texture.attachment(c.level, c.slice, Some(c.depth_plane), layers)?,
            };
            let (attachment, ycbcr) = match ycbcr {
                Some((element, chroma, converted)) => {
                    let place = (c.level, c.slice, Some(c.depth_plane), layers);
                    let (planes, held) = match converted {
                        Some(_) => ([attachment, chroma.plane_part()], texture.plane_part()),
                        None => {
                            let planes = [
                                attachment,
                                chroma.attachment(place.0, place.1, place.2, place.3)?,
                            ];
                            // The luma plane's view again, until the pass's begin puts its image
                            // of floats' in its place ([`Pass::floats`]): the two share their
                            // extent and samples, which the checks below read.
                            (
                                planes,
                                texture.attachment(place.0, place.1, place.2, place.3)?,
                            )
                        }
                    };
                    let target = YCbCrTarget {
                        floats: None,
                        element,
                        chroma,
                        planes,
                        reach: [0; 2],
                        halved: pf == PixelFormat::RGB84202P,
                        loaded: vk::Pipeline::null(),
                        chroma_store: None,
                        load: c.load_action == LoadAction::Load,
                        keeps: c.load_action == LoadAction::Load,
                        store: c.store_action != StoreAction::DontCare,
                        blocks: [0; 2],
                        stored: vk::Pipeline::null(),
                        converted,
                        store_at: None,
                        drawn: [[0; 2]; 2],
                    };
                    (held, Some(Box::new(target)))
                }
                None => (attachment, None),
            };
            let resolve = match (
                resolving(c.store_action, c.resolve_texture.is_some())?,
                &c.resolve_texture,
            ) {
                (true, Some(into)) => {
                    // Metal resolves no integer format.
                    if !matches!(formats::sampled_type(pf), Some(SampledType::Float)) {
                        return Err(Error::Refused(Refusal::ResolveFormat { pixel_format: pf }));
                    }
                    // A resolve averages the image's own encoding, or values the runtime's own
                    // draw decodes ([`Behind::Drawn`]).
                    if !crate::blit::averaged(pf, texture.emulation())
                        && crate::texture::srgb_texels(pf).is_none()
                    {
                        return Err(gap(RenderPassKind::Resolve));
                    }
                    let into = ResolveInto {
                        texture: into,
                        level: c.resolve_level,
                        slice: c.resolve_slice,
                        plane: Some(c.resolve_depth_plane),
                    };
                    Some(Box::new(resolve(
                        core,
                        texture,
                        &attachment,
                        into,
                        vk::ResolveModeFlags::AVERAGE,
                    )?))
                }
                _ => None,
            };
            let clear = match c.load_action {
                LoadAction::Clear => vk::ClearValue {
                    color: match (&ycbcr, attachment.word) {
                        // The image of floats holds the nearest-even `half` of the clear
                        // colour's `float`, as Metal's tile holds it, which the device's
                        // conversion keeps exactly (`FormatEmulation::YCbCrRendered`).
                        (Some(_), _) => {
                            let rgba = [
                                c.clear_color.red,
                                c.clear_color.green,
                                c.clear_color.blue,
                                c.clear_color.alpha,
                            ];
                            vk::ClearColorValue {
                                float32: formats::ycbcr_clear(pf, rgba)
                                    .ok_or_else(|| gap(RenderPassKind::ClearFormat))?,
                            }
                        }
                        (None, Some(word)) => word_clear(word, c.clear_color),
                        (None, None) => clear_color(pf, texture.emulation(), c.clear_color)
                            .ok_or_else(|| gap(RenderPassKind::ClearFormat))?,
                    },
                },
                LoadAction::Load | LoadAction::DontCare => vk::ClearValue::default(),
            };
            any_resolve |= resolve.is_some();
            self.colors.resize_with(index, || None);
            let mut t = target(
                texture,
                attachment,
                c.load_action,
                c.store_action,
                clear,
                resolve,
            )?;
            t.ycbcr = ycbcr;
            let a = &t.attachment;
            t.follows = a.volume
                && (self.colors.iter().flatten())
                    .map(|earlier| &earlier.attachment)
                    .any(|earlier| earlier.image == a.image && earlier.level == a.level);
            if let Some(r) = t.resolve.as_deref_mut().filter(|r| r.attachment.volume) {
                r.follows = (self.colors.iter().flatten())
                    .filter_map(|earlier| earlier.resolve.as_deref())
                    .any(|earlier| {
                        earlier.attachment.image == r.attachment.image
                            && earlier.attachment.level == r.attachment.level
                            && earlier.behind.is_some() == r.behind.is_some()
                    });
            }
            self.colors.push(Some(t));
        }
        let z = &d.depth_attachment;
        self.depth = match &z.texture {
            Some(texture) => {
                mine(texture)?;
                let pf = texture.descriptor().pixel_format;
                let depth = metal2vulkan::vk::ImageAspectFlags::DEPTH;
                if !formats::aspects(pf).is_some_and(|aspects| aspects.contains(depth)) {
                    return Err(Error::Refused(Refusal::AttachmentFormat {
                        pixel_format: pf,
                    }));
                }
                let attachment = texture.attachment(z.level, z.slice, None, layers)?;
                let resolve = match (
                    resolving(z.store_action, z.resolve_texture.is_some())?,
                    &z.resolve_texture,
                ) {
                    (true, Some(into)) => {
                        let mode = match z.depth_resolve_filter {
                            MultisampleDepthResolveFilter::Sample0 => {
                                vk::ResolveModeFlags::SAMPLE_ZERO
                            }
                            MultisampleDepthResolveFilter::Min => vk::ResolveModeFlags::MIN,
                            MultisampleDepthResolveFilter::Max => vk::ResolveModeFlags::MAX,
                        };
                        if !core.resolve_modes.depth.contains(mode) {
                            // The stencil's filter keeps its name whatever the depth's modes.
                            let s = &d.stencil_attachment;
                            let into = s.resolve_texture.is_some();
                            let of_depth = s.texture.is_some()
                                && matches!(resolving(s.store_action, into), Ok(true))
                                && s.stencil_resolve_filter
                                    == MultisampleStencilResolveFilter::DepthResolvedSample;
                            return Err(gap(match of_depth {
                                true => RenderPassKind::DepthResolvedSample,
                                false => RenderPassKind::ResolveFilter,
                            }));
                        }
                        let into = ResolveInto {
                            texture: into,
                            level: z.resolve_level,
                            slice: z.resolve_slice,
                            plane: None,
                        };
                        Some(Box::new(resolve(core, texture, &attachment, into, mode)?))
                    }
                    _ => None,
                };
                let clear = match z.load_action {
                    LoadAction::Clear if !(0.0..=1.0).contains(&z.clear_depth) => {
                        return Err(gap(RenderPassKind::ClearDepth))
                    }
                    LoadAction::Clear => z.clear_depth as f32,
                    LoadAction::Load | LoadAction::DontCare => 0.0,
                };
                any_resolve |= resolve.is_some();
                let clear = vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: clear,
                        stencil: 0,
                    },
                };
                Some(target(
                    texture,
                    attachment,
                    z.load_action,
                    z.store_action,
                    clear,
                    resolve,
                )?)
            }
            None => None,
        };
        let s = &d.stencil_attachment;
        self.stencil = match &s.texture {
            Some(texture) => {
                mine(texture)?;
                let pf = texture.descriptor().pixel_format;
                let stencil = metal2vulkan::vk::ImageAspectFlags::STENCIL;
                if !formats::aspects(pf).is_some_and(|aspects| aspects.contains(stencil)) {
                    return Err(Error::Refused(Refusal::AttachmentFormat {
                        pixel_format: pf,
                    }));
                }
                let attachment = texture.attachment(s.level, s.slice, None, layers)?;
                let resolve = match (
                    resolving(s.store_action, s.resolve_texture.is_some())?,
                    &s.resolve_texture,
                ) {
                    (true, Some(into)) => {
                        let mode = match s.stencil_resolve_filter {
                            MultisampleStencilResolveFilter::Sample0 => {
                                vk::ResolveModeFlags::SAMPLE_ZERO
                            }
                            // The depth's resolve keeps sample 0.
                            MultisampleStencilResolveFilter::DepthResolvedSample
                                if (self.depth.as_ref())
                                    .and_then(|depth| depth.resolve.as_ref())
                                    .is_some_and(|resolve| {
                                        resolve.mode == vk::ResolveModeFlags::SAMPLE_ZERO
                                    }) =>
                            {
                                vk::ResolveModeFlags::SAMPLE_ZERO
                            }
                            MultisampleStencilResolveFilter::DepthResolvedSample => {
                                return Err(gap(RenderPassKind::DepthResolvedSample))
                            }
                        };
                        if !core.resolve_modes.stencil.contains(mode) {
                            return Err(gap(RenderPassKind::ResolveFilter));
                        }
                        let into = ResolveInto {
                            texture: into,
                            level: s.resolve_level,
                            slice: s.resolve_slice,
                            plane: None,
                        };
                        Some(Box::new(resolve(core, texture, &attachment, into, mode)?))
                    }
                    _ => None,
                };
                let clear = vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 0.0,
                        stencil: s.clear_stencil & 0xff,
                    },
                };
                any_resolve |= resolve.is_some();
                Some(target(
                    texture,
                    attachment,
                    s.load_action,
                    s.store_action,
                    clear,
                    resolve,
                )?)
            }
            None => None,
        };
        if let (Some(depth), Some(stencil)) = (&self.depth, &self.stencil) {
            if depth.attachment.view != stencil.attachment.view {
                return Err(gap(RenderPassKind::DepthStencilViews));
            }
            // One view's two aspects resolve as the device pairs them
            // (VUID-VkRenderingInfo-pDepthAttachment-06086 and -06105).
            let modes = &core.resolve_modes;
            match (&depth.resolve, &stencil.resolve) {
                _ if !any_resolve => {}
                // Two slices of a texture share a depth resolve image, but not its copy.
                (Some(d), Some(s))
                    if d.attachment.view != s.attachment.view || d.depth() != s.depth() =>
                {
                    return Err(gap(RenderPassKind::Resolve))
                }
                (Some(d), Some(s)) if d.mode != s.mode && !modes.independent => {
                    return Err(gap(RenderPassKind::ResolveFilter))
                }
                _ => {}
            }
        }
        // One aspect resolves alone beside the other attached (-06104). A render pass object names
        // one resolve attachment for the two: there a texture of both aspects is such a pair
        // whatever the pass attaches
        // (VUID-VkSubpassDescriptionDepthStencilResolve-pDepthStencilResolveAttachment-03185).
        if !core.resolve_modes.independent_none {
            let resolves =
                [&self.depth, &self.stencil].map(|t| t.as_ref().and_then(|t| t.resolve.as_deref()));
            let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            let pair = |r: &Resolve| {
                self.depth.is_some() && self.stencil.is_some()
                    || !core.capabilities.feedback_loop && r.attachment.aspects.contains(both)
            };
            if resolves[0].xor(resolves[1]).is_some_and(pair) {
                return Err(gap(RenderPassKind::ResolveFilter));
            }
        }
        // A copy of a depth resolve image writes the aspects the pass resolves into it alone, so a
        // texture of both keeps the other. The depth's resolve makes the one copy of both.
        if any_resolve {
            use vk::ImageAspectFlags as Aspects;
            let mut resolves =
                [&mut self.depth, &mut self.stencil].map(|t| t.as_mut()?.resolve.as_deref_mut());
            let written = [Aspects::DEPTH, Aspects::STENCIL].into_iter();
            let written = (written.zip(&resolves))
                .filter(|(_, r)| r.is_some())
                .fold(Aspects::empty(), |all, (aspect, _)| all | aspect);
            for r in resolves.iter_mut().flatten() {
                if let Some(ResolveCopy::Depth(copy)) = &mut r.copy {
                    copy.aspects = written;
                }
            }
        }
        if two_planes {
            self.planes = planes(&self.colors, d)?;
            // Only planes pass Metal's eight, and the floor holds the device's limit to no fewer.
            let count = (self.colors.len() + self.planes.len()) as u32;
            let limits = core.translator.profile().limits();
            if count > (limits.max_color_attachments).min(MAX_COLOR_ATTACHMENTS as u32) {
                return Err(gap(RenderPassKind::ColorAttachments { count }));
            }
        }
        self.formats = Formats::of(&self.colors, &self.planes);
        self.boxes_draws = (self.colors.iter().flatten())
            .filter_map(|t| t.ycbcr.as_deref())
            .any(|y| y.converted.is_some() && y.keeps);
        self.layers = layers;
        self.size = [d.render_target_width, d.render_target_height];
        self.resolving = any_resolve;
        self.hazards =
            (self.each_target()).fold(0, |all, t| all | 1 << (t.texture.hazard_id() % u64::BITS));
        let colors = self.colors.iter().flatten();
        let resolves = (any_resolve.then(|| colors.clone()).into_iter().flatten())
            .filter_map(|t| t.resolve_in_rendering().map(|r| r.attachment.linear));
        // A two-plane RGB target renders its image of floats, an optimal image.
        let mixed = mixes_linear(
            colors.map(|t| t.ycbcr.is_none() && t.attachment.linear),
            resolves,
            self.depth.is_some() || self.stencil.is_some(),
        );
        self.stands_in = mixed;
        if let Some(t) = self.stencil.as_mut().filter(|_| self.depth.is_none()) {
            let a = &t.attachment;
            // A stencil-only pass over a combined image can otherwise read and write
            // level zero at every mip. Give it one level and store only stencil.
            if a.level != 0 && layers == 1 && t.texture.object().separate_stencil_level() {
                let load = s.load_action == LoadAction::Load;
                let store = s.store_action != StoreAction::DontCare;
                // A packed stencil transfer may store the depth word too. Carry
                // the original depth through the pass, even for a stencil clear.
                t.stand_in = Some(StandIn::of(core, &t.texture, a, load || store, store)?);
                self.stands_in = true;
            }
        }
        if mixed {
            let colors = d.color_attachments.iter();
            for (t, c) in self.colors.iter_mut().zip(colors) {
                let Some(t) = t else {
                    continue;
                };
                if t.ycbcr.is_none() && t.attachment.linear {
                    let load = c.load_action == LoadAction::Load;
                    let store = c.store_action != StoreAction::DontCare;
                    let stand_in = StandIn::of(core, &t.texture, &t.attachment, load, store)?;
                    t.stand_in = Some(stand_in);
                }
                let own = |r: &&mut Resolve| r.attachment.linear && r.behind.is_none();
                if let Some(r) = t.resolve.as_deref_mut().filter(own) {
                    r.stand_in = Some(StandIn::of(core, &r.texture, &r.attachment, false, true)?);
                }
            }
        }
        // Vulkan renders one sample count into every attachment of a pass
        // (VUID-VkRenderingInfo-multisampledRenderToSingleSampled-06857).
        let mut samples = vk::SampleCountFlags::empty();
        let mut level = [u32::MAX; 2];
        for target in self.targets() {
            let (own, extent) = (target.attachment.samples, target.attachment.extent);
            if !samples.is_empty() && samples != own {
                return Err(gap(RenderPassKind::SampleCounts));
            }
            samples = own;
            level = [level[0].min(extent[0]), level[1].min(extent[1])];
        }
        self.samples = samples;
        if level[0] == u32::MAX {
            // No attachment: Metal's area is `renderTargetWidth` by `renderTargetHeight`, and its
            // samples `defaultRasterSampleCount`, which a draw's pipeline state matches; Vulkan's
            // rendering of no attachment takes the pipeline's samples alone.
            let size = [d.render_target_width, d.render_target_height];
            let count = d.default_raster_sample_count;
            if size.contains(&0) || count == 0 {
                return Err(Error::Refused(Refusal::NoAttachmentPass {
                    width: size[0],
                    height: size[1],
                    samples: count,
                }));
            }
            // VUID-VkRenderingInfo-pNext-07815 and -07816.
            if (size.iter().zip(core.limits.max_framebuffer)).any(|(&side, max)| side > max) {
                return Err(gap(RenderPassKind::NoAttachment));
            }
            self.samples = vk::SampleCountFlags::from_raw(count);
            level = size;
        }
        for (axis, set) in [d.render_target_width, d.render_target_height]
            .into_iter()
            .enumerate()
        {
            let area = match set {
                0 => level[axis],
                set => level[axis].min(set),
            };
            self.area[axis] = area;
            self.reach[axis] = area.next_multiple_of(REACH).min(level[axis]);
        }
        // A depth attachment's image is rendered at positions of the pass's own where it was made
        // for them, and no command of a dynamic rendering names the ones a resolve of it reads.
        let depth = self.depth.as_ref().is_some_and(|t| {
            t.resolve.is_some() || !TextureObject::object(&t.texture).renders_at_positions()
        });
        self.positions = crate::positions::check(
            core.sample_locations.as_ref(),
            &d.sample_positions,
            self.samples,
            depth,
        )?;
        self.set_positions.clone_from(&d.sample_positions);
        self.open_gl = d.open_gl_mode_enabled;
        if self.open_gl && !core.capabilities.depth_clip_control {
            return Err(gap(RenderPassKind::OpenGlMode));
        }
        self.input_layouts(&core.capabilities);
        self.clears_apart = self.depth.as_ref().is_some_and(|t| {
            // SAFETY: a depth attachment's clear value is its depth and stencil, set above.
            let depth = unsafe { t.clear.depth_stencil }.depth;
            t.load == vk::AttachmentLoadOp::CLEAR
                && core.capabilities.feedback_loop
                && t.attachment.extent == self.reach
                && TextureObject::object(&t.texture).clears_depth_apart(depth)
        });
        Ok(())
    }

    /// Without the loop (`feedback_loop` false), each colour attachment below the bound whose view
    /// takes the input attachment usage renders in the general layout, the one a colour and input
    /// attachment of one subpass takes, as its subpass's own input attachment in a pass of the own
    /// inputs form, and the same in one of the no inputs form (`crate::render_pass`).
    fn input_layouts(&mut self, capabilities: &crate::floor::Capabilities) {
        if capabilities.feedback_loop {
            return;
        }
        let bound = capabilities.in_place_colors as usize;
        let colors = self.colors.iter_mut().map(Option::as_mut);
        for t in colors
            .chain(self.planes.iter_mut().map(Some))
            .take(bound)
            .flatten()
        {
            if crate::render_pass::own_input(t) {
                t.layout = vk::ImageLayout::GENERAL;
            }
        }
    }
}

/// Whether a pass mixes an image that renders as a linear colour attachment alone
/// ([`Attachment::linear`], a surface plane's: `VK_NV_linear_color_attachment` renders such a format
/// "as long as all the color attachments in the render pass instance have
/// `VK_IMAGE_TILING_LINEAR` tiling") with another attachment, from each colour attachment's mark
/// (`colors`), each colour resolve's (`resolves`) and whether the pass has a depth or a stencil
/// attachment: a resolve into a marked image, a marked colour attachment beside a depth or stencil
/// attachment (an RTX 3090 lost the device on that shape), or beside an unmarked colour
/// attachment. Such a pass renders each marked image through its stand-in ([`StandIn`]); one
/// where nothing is marked, or where every colour attachment is marked with nothing else set,
/// renders each in place.
pub(crate) fn mixes_linear(
    colors: impl IntoIterator<Item = bool>,
    resolves: impl IntoIterator<Item = bool>,
    depth_or_stencil: bool,
) -> bool {
    if resolves.into_iter().any(|linear| linear) {
        return true;
    }
    let (marked, unmarked) = colors
        .into_iter()
        .fold((false, false), |(marked, unmarked), linear| {
            (marked || linear, unmarked || !linear)
        });
    marked && (depth_or_stencil || unmarked)
}

/// The Vulkan load and store operations of Metal's `load` and `store` actions: the load one to
/// one, and `STORE` for `Store`, `DontCare` ([`StoreAction::DontCare`]), `Unknown`
/// ([`StoreAction::Unknown`]) and the two that resolve, whose resolve is the attachment's
/// ([`Target::info`]). A compatible render pass object can omit the final store of transient
/// multisample colours ([`crate::render_pass::transient_resolve`]).
///
/// Err: [`Gap::RenderPass`] of [`RenderPassKind::StoreAction`].
pub(crate) fn ops(
    load: LoadAction,
    store: StoreAction,
) -> Result<(vk::AttachmentLoadOp, vk::AttachmentStoreOp), Error> {
    let load = match load {
        LoadAction::DontCare => vk::AttachmentLoadOp::DONT_CARE,
        LoadAction::Load => vk::AttachmentLoadOp::LOAD,
        LoadAction::Clear => vk::AttachmentLoadOp::CLEAR,
    };
    let gap = |kind| Err(Error::Unsupported(Gap::RenderPass { kind }));
    let store = match store {
        StoreAction::DontCare
        | StoreAction::Store
        | StoreAction::Unknown
        | StoreAction::MultisampleResolve
        | StoreAction::StoreAndMultisampleResolve => vk::AttachmentStoreOp::STORE,
        StoreAction::CustomSampleDepthStore => return gap(RenderPassKind::StoreAction),
    };
    Ok((load, store))
}

/// Whether store action `store` resolves: `MultisampleResolve` or `StoreAndMultisampleResolve`.
fn resolves(store: StoreAction) -> bool {
    matches!(
        store,
        StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
    )
}

/// Whether an attachment of store action `store` resolves, `named` where it names a resolve
/// texture: an action that resolves, and `Unknown` with a resolve texture, which the encoder is
/// left to set to one (Vulkan fixes the resolve as the rendering begins).
///
/// Err: [`Refusal::ResolveTexture`] for an action that resolves with no resolve texture.
pub(crate) fn resolving(store: StoreAction, named: bool) -> Result<bool, Error> {
    match (resolves(store), named) {
        (true, false) => Err(Error::Refused(Refusal::ResolveTexture)),
        (true, true) => Ok(true),
        (false, named) => Ok(named && store == StoreAction::Unknown),
    }
}

/// Where an attachment resolves: the resolve texture, its level and slice, and a colour's depth
/// plane (`resolveDepthPlane`), which is read of a 3D resolve texture alone, as Metal reads it. No
/// texture of a depth or stencil format is 3D.
struct ResolveInto<'a> {
    texture: &'a Texture,
    level: u32,
    slice: u32,
    plane: Option<u32>,
}

/// The resolve of `texture`'s attachment `attachment` into `into` by `mode`: a view of the
/// resolve texture's level and the attachment's layers from its slice, or a 3D one's planes from
/// its depth plane, as an attachment's.
///
/// Err: [`Refusal::OtherDevice`] for another device's resolve texture; [`Gap::RenderPass`] of
/// [`RenderPassKind::Resolve`] for an attachment of one sample, and for a resolve texture of
/// another pixel format, of more than one sample, or whose level is not the attachment level's
/// width and height; what the resolve texture's resolve attachment returns, [`Gap::RenderPass`]
/// of [`RenderPassKind::ResolveUsage`] for a resolve texture whose image has no attachment usage
/// and that has no resolve image among it.
fn resolve(
    core: &Arc<Core>,
    texture: &Texture,
    attachment: &Attachment,
    into: ResolveInto<'_>,
    mode: vk::ResolveModeFlags,
) -> Result<Resolve, Error> {
    let gap = |kind| Err(Error::Unsupported(Gap::RenderPass { kind }));
    if !into.texture.is_of(core) {
        return Err(Error::Refused(Refusal::OtherDevice));
    }
    let d = into.texture.descriptor();
    if attachment.samples == vk::SampleCountFlags::TYPE_1
        || d.sample_count != 1
        || d.pixel_format != texture.descriptor().pixel_format
    {
        return gap(RenderPassKind::Resolve);
    }
    // Beside planes of a 3D texture, of `plane` the first, then copied into them.
    let between = |plane| {
        let planes = attachment.layers;
        let (view, copy) = (into.texture).resolve_between(into.level, plane, planes)?;
        Ok::<_, Error>((view, Some(copy)))
    };
    let averaged = crate::texture::srgb_texels(d.pixel_format).is_none();
    let unrendered = (into.plane).filter(|_| averaged && into.texture.planes_unrendered());
    let (mut view, mut copy) = match unrendered {
        Some(plane) => between(plane)?,
        None => (into.texture).resolve_attachment(
            into.level,
            into.slice,
            into.plane,
            attachment.layers,
        )?,
    };
    if view.extent != attachment.extent || view.format != attachment.format {
        return gap(RenderPassKind::Resolve);
    }
    let (from, to) = (
        vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageUsageFlags::TRANSFER_DST,
    );
    let drawn = drawn(core, texture, attachment, &into, &view)?;
    let commanded = into.plane.filter(|_| {
        drawn.is_none()
            && view.volume
            && (texture.object()).can_transfer_resolve(attachment, from, false)
            && (into.texture.object()).can_transfer_resolve(&view, to, false)
    });
    // Left to the rendering, a driver can drop it without a word (the runtime's README, Known gaps
    // of textures): what the command does not take resolves beside the planes and is copied.
    let made = drawn.is_some() || commanded.is_some();
    if let Some(plane) = into.plane.filter(|_| view.volume && !made) {
        (view, copy) = between(plane)?;
    }
    // Where the driver's command writes plane 0 whichever is asked for, the rendering, right there.
    let planes = commanded.filter(|_| !core.has_bug(DriverBug::PlaneResolve));
    let behind = (drawn.map(|drawn| Behind::Drawn(Arc::new(drawn)))).or(planes.map(Behind::Planes));
    // A resolve image's home is the layout its copy reads it in.
    let layout = match view.home {
        home if behind.is_some() => home,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => vk::ImageLayout::ATTACHMENT_OPTIMAL,
        home => rendered_in(home),
    };
    Ok(Resolve {
        texture: into.texture.clone(),
        attachment: view,
        layout,
        mode,
        copy,
        stand_in: None,
        at_home: false,
        follows: false,
        behind,
    })
}

/// The draws that resolve `texture`'s attachment `attachment` into `into`, whose view is `view`,
/// where the format's samples are sRGB codes no device averages ([`Behind::Drawn`]); `None` for any
/// other format.
///
/// Err: [`Gap::RenderPass`] of [`RenderPassKind::Resolve`] on a device with no fetch tail
/// (`crate::floor::FETCH_ELEMENTS`), or a full one, for the samples' element; [`Error::Vulkan`] or
/// [`Error::Translation`] where a view or the pipeline cannot be made.
fn drawn(
    core: &Arc<Core>,
    texture: &Texture,
    attachment: &Attachment,
    into: &ResolveInto<'_>,
    view: &Attachment,
) -> Result<Option<Drawn>, Error> {
    let d = texture.descriptor();
    let Some(texels) = crate::texture::srgb_texels(d.pixel_format) else {
        return Ok(None);
    };
    let Some(element) = texture.object().resolved_element(attachment)? else {
        return Err(Error::Unsupported(Gap::RenderPass {
            kind: RenderPassKind::Resolve,
        }));
    };
    let source = LevelSource::Samples {
        count: d.sample_count,
        arrayed: d.texture_type == TextureType::Type2DMultisampleArray,
    };
    let pipeline = core.own.level_draw(core, (source, view.format, texels))?;
    let layers = match attachment.layers {
        1 => vec![(view.clone(), 0)],
        layers => (0..layers)
            .map(|at| {
                let (slice, plane) = match view.volume {
                    true => (into.slice, into.plane.map(|plane| plane + at)),
                    false => (into.slice + at, into.plane),
                };
                let one = (into.texture).resolve_attachment(into.level, slice, plane, 1)?;
                Ok((one.0, 0))
            })
            .collect::<Result<_, Error>>()?,
    };
    Ok(Some(Drawn {
        pipeline,
        element,
        layers,
    }))
}

/// The colour formats of a pass ([`Pass::formats`]): each colour attachment's by index,
/// `UNDEFINED` for an absent one, then each second plane's, at most [`MAX_COLOR_ATTACHMENTS`] in
/// all ([`Pass::check`]). They are held in the pass, so beginning one allocates nothing for them.
pub(crate) struct Formats {
    /// How many of `formats` the pass has, its first.
    len: u8,
    formats: [vk::Format; MAX_COLOR_ATTACHMENTS],
}

impl Formats {
    /// No format.
    const fn none() -> Formats {
        Formats {
            len: 0,
            formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
        }
    }

    /// The formats of a pass of `colors` and `planes`.
    fn of(colors: &[Option<Target>], planes: &[Target]) -> Formats {
        let format = |t: &Target| t.attachment.format;
        let colors = colors
            .iter()
            .map(|t| t.as_ref().map_or(vk::Format::UNDEFINED, format));
        Formats::held(colors.chain(planes.iter().map(format)))
    }

    /// `formats`, in order, at most [`MAX_COLOR_ATTACHMENTS`].
    pub(crate) fn held(formats: impl Iterator<Item = vk::Format>) -> Formats {
        let mut held = Formats::none();
        for format in formats {
            held.formats[usize::from(held.len)] = format;
            held.len += 1;
        }
        held
    }

    /// The formats, in order.
    pub(crate) fn as_slice(&self) -> &[vk::Format] {
        &self.formats[..usize::from(self.len)]
    }
}

/// The second planes of `colors`, the color attachments of `d` ([`Pass::planes`]): each
/// texture's second image, or its alpha plane over a surface's bytes, a texture of its own that
/// the target then names (`TextureInner::alpha_plane`).
///
/// Err: [`Gap::RenderPass`] of [`RenderPassKind::SecondPlane`] for an attachment of a format with
/// a second plane whose texture holds none; [`Error::Vulkan`] where a plane's view cannot be made;
/// as [`ops`].
fn planes(colors: &[Option<Target>], d: &RenderPassDescriptor) -> Result<Vec<Target>, Error> {
    let formats: Vec<Option<PixelFormat>> = (colors.iter())
        .map(|t| t.as_ref().map(|t| t.texture.descriptor().pixel_format))
        .collect();
    let mut planes = Vec::new();
    for (index, _) in formats::second_plane_attachments(&formats) {
        let (Some(t), Some(c)) = (
            colors.get(index as usize).and_then(Option::as_ref),
            d.color_attachments.get(index as usize),
        ) else {
            continue;
        };
        let alpha = (t.texture.object().alpha_plane()).map(|plane| t.texture.beside(plane));
        let (texture, attachment) = match &alpha {
            Some(alpha) => {
                let at = (c.level, c.slice, Some(c.depth_plane), t.attachment.layers);
                (alpha, alpha.attachment(at.0, at.1, at.2, at.3)?)
            }
            None => match t.texture.plane_attachment(&t.attachment)? {
                Some(attachment) => (&t.texture, attachment),
                None => {
                    return Err(Error::Unsupported(Gap::RenderPass {
                        kind: RenderPassKind::SecondPlane,
                    }))
                }
            },
        };
        let pf = t.texture.descriptor().pixel_format;
        let rgba = [
            c.clear_color.red,
            c.clear_color.green,
            c.clear_color.blue,
            c.clear_color.alpha,
        ];
        let clear = match c.load_action {
            LoadAction::Clear => vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: formats::second_plane_clear(pf, rgba).unwrap_or_default(),
                },
            },
            LoadAction::Load | LoadAction::DontCare => vk::ClearValue::default(),
        };
        planes.push(target(
            texture,
            attachment,
            c.load_action,
            c.store_action,
            clear,
            None,
        )?);
    }
    Ok(planes)
}

/// The layout a pass renders an attachment at home in `home` in: its home, or the attachment
/// layout for one whose home is read-only, which the pass moves there and back.
pub(crate) fn rendered_in(home: vk::ImageLayout) -> vk::ImageLayout {
    match home {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        | vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => vk::ImageLayout::ATTACHMENT_OPTIMAL,
        home => home,
    }
}

/// The layout a pass renders a depth and stencil image of `aspects`, at home in `home`, in while
/// it renders `still` of them read-only ([`Pass::set_still`]): the general layout for one at home
/// there, else the layout read-only in those aspects alone, whose read-only aspects a sampled view
/// at home reads (vkspec 1.4.366, 12.5.1, Image Layout Matching Rules).
fn still_in(
    home: vk::ImageLayout,
    aspects: vk::ImageAspectFlags,
    still: vk::ImageAspectFlags,
) -> vk::ImageLayout {
    let still = still & aspects;
    if home == vk::ImageLayout::GENERAL || still.is_empty() {
        return rendered_in(home);
    }
    if still == aspects {
        return vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    }
    match still.contains(vk::ImageAspectFlags::DEPTH) {
        true => vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
        false => vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
    }
}

/// One attachment of `texture`, viewed as `attachment`, with its load and store actions, its
/// clear value and its resolve.
///
/// Err: as [`ops`].
fn target(
    texture: &Texture,
    attachment: Attachment,
    load: LoadAction,
    store: StoreAction,
    clear: vk::ClearValue,
    resolve: Option<Box<Resolve>>,
) -> Result<Target, Error> {
    let (load, store) = ops(load, store)?;
    let layout = rendered_in(attachment.home);
    Ok(Target {
        texture: texture.clone(),
        attachment,
        layout,
        load,
        store,
        still: false,
        clear,
        resolve,
        stand_in: None,
        ycbcr: None,
        follows: false,
        at_home: false,
    })
}

/// The Vulkan clear value of `color` for a colour attachment that renders through the view of its
/// word `word` (`metal::format::WordAttachment`, the view's one unsigned integer component): the
/// word of the codes the clear stores. A packed 16-bit format's and `RGB9E5Float`'s are Metal's
/// own clear, its colour through `float` (`WordAttachment::output_word`); an 8-bit sRGB format's
/// are the sRGB transfer of each channel ([`srgb_code`]), where Metal's clear takes its
/// twelve-bit table ([`PrecisionNote::DeviceColorConversion`], which the pass carries:
/// [`RenderPassDescriptor::precision_notes`]).
pub(crate) fn word_clear(word: WordAttachment, color: ClearColor) -> vk::ClearColorValue {
    let rgba = [color.red, color.green, color.blue, color.alpha].map(|c| c as f32);
    let word = match word.output_word(rgba) {
        Some(word) => word,
        None => word.pack(rgba.map(srgb_code)),
    };
    vk::ClearColorValue {
        uint32: [word, 0, 0, 0],
    }
}

/// The 8-bit code of the sRGB transfer of linear `x`: NaN 0, clamped to `[0, 1]`, `12.92 x` up
/// to `0.0031308` and `1.055 x^(1/2.4) - 0.055` above, in `f64`, times 255 rounded to nearest
/// even.
pub(crate) fn srgb_code(x: f32) -> u32 {
    let x = match x.is_nan() {
        true => 0.0,
        false => f64::from(x).clamp(0.0, 1.0),
    };
    let s = match x <= 0.003_130_8 {
        true => 12.92 * x,
        false => 1.055 * x.powf(1.0 / 2.4) - 0.055,
    };
    (s * 255.0).round_ties_even().clamp(0.0, 255.0) as u32
}

/// The Vulkan clear value of `color` for a color attachment of `pf` held as `emulation`: an
/// integer channel's value truncated toward zero and saturated to its range, NaN 0; any other
/// channel's as a `float`, in the image's channels: a rotated format's, and `A8Unorm`'s held in
/// `R8_UNORM`, rotated (`to_rotated_image`), so its alpha lands in red; `BGR10_XR`'s and
/// `BGRA10_XR`'s and `RGB10A8_2P_XR10`'s color plane's as the UNORM codes Metal's clear stores
/// (`metal::format::extended_unorm_clear`; the alpha plane's is [`planes`]').
/// Linear padded planes clear to unsigned lanes with six low zero bits per channel.
/// `None` where only a shader clears the format: another extended-range, bfloat or YCbCr format.
pub(crate) fn clear_color(
    pf: PixelFormat,
    emulation: FormatEmulation,
    color: ClearColor,
) -> Option<vk::ClearColorValue> {
    let rgba = [color.red, color.green, color.blue, color.alpha];
    if emulation == FormatEmulation::ExtendedRange {
        return formats::ExtendedRange::of(pf)?
            .padded_plane_clear(rgba)
            .map(|uint32| vk::ClearColorValue { uint32 });
    }
    if emulation == FormatEmulation::ExtendedRangeUnorm {
        return formats::extended_unorm_clear(pf, rgba)
            .map(|float32| vk::ClearColorValue { float32 });
    }
    if matches!(emulation, FormatEmulation::XChannel) {
        // An RGBX format Metal renders into stores X as the bits of the green field it stores
        // (`metal::format::x_channel_renders`): the clear colour's green goes to the fourth lane.
        let float32 = rgba.map(|x| x as f32);
        return Some(vk::ClearColorValue {
            float32: [float32[0], float32[1], float32[2], float32[1]],
        });
    }
    if !matches!(
        emulation,
        FormatEmulation::Direct | FormatEmulation::RotatedView | FormatEmulation::AlphaInRed
    ) {
        return None;
    }
    // A channel narrower than 32 bits: byte `c` of the word holds `32 - bits`.
    let word = formats::integer_channels_word(pf);
    let bits: [u32; 4] = std::array::from_fn(|c| 32 - ((word >> (8 * c)) & 0xff));
    match formats::sampled_type(pf)? {
        SampledType::Uint => Some(vk::ClearColorValue {
            uint32: std::array::from_fn(|c| {
                let max = ((1u64 << bits[c]) - 1) as f64;
                match rgba[c].is_nan() {
                    true => 0,
                    false => rgba[c].trunc().clamp(0.0, max) as u32,
                }
            }),
        }),
        SampledType::Sint => Some(vk::ClearColorValue {
            int32: std::array::from_fn(|c| {
                let half = (1u64 << (bits[c] - 1)) as f64;
                match rgba[c].is_nan() {
                    true => 0,
                    false => rgba[c].trunc().clamp(-half, half - 1.0) as i32,
                }
            }),
        }),
        SampledType::Float => {
            let float32 = rgba.map(|x| x as f32);
            Some(vk::ClearColorValue {
                float32: match emulation {
                    FormatEmulation::RotatedView | FormatEmulation::AlphaInRed => {
                        formats::to_rotated_image(float32)
                    }
                    _ => float32,
                },
            })
        }
        _ => None,
    }
}
