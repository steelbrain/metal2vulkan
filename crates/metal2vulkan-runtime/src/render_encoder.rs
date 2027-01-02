//! Render command encoders: one dynamic rendering a Metal render encoder, begun at the encoder's
//! first command that needs it and ended as it ends, and the draws recorded into it. What each
//! command records, when the rendering begins, ends and begins again, and what is refused is
//! docs/runtime/RENDER-ENCODERS.md; this is how the code holds it.
//!
//! A pass that only loads and resolves resolves its images directly where the driver drops a
//! drawless colour resolve (`RenderCommandEncoder::resolve_loaded`).
//!
//! The pass's first barrier is recorded as the rendering begins, or before an execution's count
//! kernel ahead of it; a pass with a stand-in, a two-plane load or a wider clear records it as the
//! encoder is made, before those. An attachment that a copy into a shadow or a move to the feedback
//! layout takes ahead of the rendering leaves home in that work's own barrier instead, which orders
//! every earlier command too. A pass with no attachment left to move records none after such work,
//! after a blit, nor where it opens its segment's command buffer: every earlier command is then
//! ordered before every later one already (`Building::order`; an earlier command buffer's by its
//! end barrier, `record::end`). Nor does one record any that touches nothing the passes before it
//! touched ([`RenderCommandEncoder::beside`]). The second barrier, where it moves nothing, is owed
//! (`Building::owe_pass`) to the segment's next command. What the pass's barriers and the one after
//! it name of the memory is `crate::unordered`'s: the images earlier renderings wrote where they
//! wrote nothing else, every write where they may have. An attachment's home is `Core::home`'s
//! answer.
//!
//! A memory barrier after a draw that wrote memory ends the rendering, records one barrier and
//! begins the rendering again, loading what it stored; so does a draw that needs a copy first (a
//! texture over a buffer in an image of its own, or one over a Managed buffer's device copy,
//! `crate::over`), recording the copy between. A memory barrier after draws that wrote none is owed
//! to the encoder's next draw that writes memory, which one of them may read: that draw ends the
//! rendering for it first, and where none comes it records nothing.
//!
//! A draw's read of an attachment of its own pass goes through the attachment feedback loop where
//! the device has it, the image's textures then read through their second elements
//! (`crate::arrays`), else through a copy (`crate::shadow`), from any of the draw's functions.
//! Through a copy, a read of a 3D texture whose depth plane the pass renders is refused
//! ([`AttachmentReadCause::DepthPlaneShadow`]), as a shadow's copies are of layers.
//!
//! An `RGB10A8_2P_XR10` render target's alpha plane is at home in the feedback layout on a device
//! with the loop (`crate::texture`'s `Plan::plane_loop`), and its pass renders it there, so a draw
//! whose `[[color(n)]]` read takes the attachment's alpha (`PushField::FetchedPlane`) reads the
//! plane through its set-2 element with no move; the global barriers that order the colour plane's
//! reads order the plane's too.
//!
//! What such a draw reads that an earlier draw of the pass rendered, Metal orders by a memory
//! barrier between the two, and a colour read after every earlier fragment of its pixel. Both are
//! owed to the next draw that reads an attachment. A draw whose reads through the loop are at its
//! fragments' own pixels alone, in a pass of one layer and one sample, or whose reads through it
//! are of colours alone (`[[color(n)]]`), in a layered pass of one sample, pays by one by-region
//! barrier inside the rendering, which `dynamicRenderingLocalRead` allows in a dynamic rendering: a
//! global memory barrier, as an image barrier there names no image in the feedback layout. It
//! orders the draw's own pixels alone, so the memory barrier stays owed to a later draw that reads
//! beyond them. A draw none of whose pixels lies in or beside a rectangle the draws since the last
//! such barrier rendered pays none and leaves it owed: once a pass moved an image, the encoder
//! keeps those rectangles ([`RenderCommandEncoder::near_drawn`]). Any other pays by the rendering
//! ended, one global barrier and the rendering begun again, which orders every pixel. A move orders
//! everything before it, so a barrier before the pass's first move records nothing. A draw that
//! reads a colour at its fragments' own pixels and writes none owes the next draw that writes that
//! colour an execution dependency ([`RenderCommandEncoder::writes_ordered`]). One that reads a
//! colour through the loop beyond them owes it, once a memory barrier follows, the rendering's end
//! before the next draw that writes that colour.
//!
//! Vulkan's query begins and ends inside one rendering, so a command that ends the rendering while
//! a visibility result mode counts ends the query first, and the mode's next draw begins the next;
//! the pass writes each mode's result, its queries' counts added, after the rendering ends
//! (`crate::visibility`). A draw whose fragment function's `[[stencil]]` output goes through a
//! colour, on a device without stencil export, ends the rendering before it and behind it, where
//! the runtime's own draws, which no query counts, store the output (`crate::stencil_values`); nor
//! does one count a run of the draw beside its own.
//!
//! Metal's state is dynamic state: every state at the encoder's first draw, Metal's defaults where
//! the encoder set none, and after that what changed. A depth-stencil state that tests or writes
//! depth carries [`PrecisionNote::DepthDenormals`], and a biased draw
//! [`PrecisionNote::DeviceDepthBias`].

use crate::alias;
use crate::away::{self, Away};
use crate::bound::Size;
use crate::buffer::{Buffer, BufferInner, BufferObject};
use crate::command::{Building, CommandBuffer, LastDraw, COUNTED_DRAWS};
use crate::command_states::{Primitives, Run, StripIndices};
use crate::counters::{home_moves, Gauge, Metric};
use crate::declared::{self, declared_through, Declared, DeclaredResources};
use crate::depth_stencil::{DepthStencilState, Face, Tests};
use crate::device::Core;
use crate::drawn_clears;
use crate::dynamic::{line_width, needed, Several, MAX_VIEWPORTS};
use crate::encoder::{
    bounds, check_alignment, check_arguments, check_bicubic, check_read_planes, check_read_write,
    check_usage, recording, usage_refused, Resource, ResourceUsage, BUFFER_SLOTS, TEXTURE_SLOTS,
};
use crate::error::{
    AttachmentReadCause, ChromaPairsGap, DrawKind, Error, Gap, IndirectCommandsKind, Limit,
    Refusal, RenderPassKind, TwoPlaneGap,
};
use crate::fence::Fence;
use crate::floor::DriverBug;
use crate::function_table::VisibleFunctionTable;
use crate::hazard::Access;
use crate::index_tables::{self, IndexTables};
use crate::indirect::{
    direct_record, of_strips, CommandDraw, Counted, Execution, IndirectCommandBuffer, PartCounts,
    DIRECT_RECORD, UNCHECKED_BOUNDS,
};
use crate::joined::{OpenPass, PassState, Ranges, Uses};
use crate::kept::{Handle, Lent, Loan, Uncounted};
use crate::kernel_map::{Aliases, Chroma, Kinds, Layered, SlotForm};
use crate::loops::{Loop, Loops};
use crate::memory::BlockId;
use crate::mesh_draw::{self, Launch, MeshCall, MeshGrid};
use crate::over::{self, Outside, Reached, Span, Through};
use crate::pass::{
    layout_barrier, ops, resolving, Behind, LoadAction, Pass, RenderPassDescriptor, Resolve,
    StandIn, StoreAction, Target, VisibilityResultType, YCbCrTarget,
};
use crate::pipeline::{address_word, FieldValue, WordsRun, PUSH_STAGES};
use crate::program::Program;
use crate::record::{memory_barrier, Reach};
use crate::render::{
    BindingStride, DepthClip, DrawBinding, DrawPlace, Draws, Fold, IdPlace, OffsetLayout,
    OffsetUse, Polygon, PulledBuffer, Raster, RenderCompiled, RenderPipelineState, FRAGMENT, MESH,
    OBJECT, TABLES, VERTEX,
};
use crate::restart::PrimitiveRestart;
use crate::ring::Placed;
use crate::sampler::SamplerState;
use crate::shadow::{self, Area, Copied, Held, Planned};
use crate::stencil_values::{Runs, StencilRun, Values};
use crate::tables::{Bound, Tables};
use crate::texture::{
    live_padded_plane, LevelViews, ResolveCopy, TexelBytes, Texture, TextureInner, TextureObject,
};
use crate::unordered::{Early, Unordered};
use crate::visibility::Results;
use ash::vk;
use metal2vulkan::bind::{alpha_test_code, tessellation_factor_scale};
use metal2vulkan::metal::format::FormatEmulation;
use metal2vulkan::metal::state::{self, input_assembly};
use metal2vulkan::metal::{
    BarrierScope, CullMode, DepthClipMode, IndexType, PrimitiveType,
    TessellationControlPointIndexType, TriangleFillMode, Winding,
};
use metal2vulkan::pipeline::{
    in_place_word, BlendColorOrder, ConvertedPlanes, IndirectDrawLayout, IndirectMeshLayout,
    OwnKernel, PrecisionNote, Stage, XrSrgbState, YCbCrDraw, YCbCrStoreBlock, INPUT_ATTACHMENT_SET,
    IN_PLACE, IN_PLACE_COLORS,
};
use std::cell::OnceCell;
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// `MTLViewport`: an origin and size in pixels, and a depth range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// `originX`.
    pub origin_x: f64,
    /// `originY`.
    pub origin_y: f64,
    /// `width`.
    pub width: f64,
    /// `height`: negative flips the draw.
    pub height: f64,
    /// `znear`.
    pub znear: f64,
    /// `zfar`.
    pub zfar: f64,
}

/// `MTLScissorRect`: a rectangle of pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScissorRect {
    /// `x`.
    pub x: u64,
    /// `y`.
    pub y: u64,
    /// `width`.
    pub width: u64,
    /// `height`.
    pub height: u64,
}

/// `MTLVisibilityResultMode`, which
/// [`RenderCommandEncoder::set_visibility_result_mode`] takes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VisibilityResultMode {
    /// `MTLVisibilityResultModeDisabled`, Metal's default: the draws write no result.
    #[default]
    Disabled,
    /// `MTLVisibilityResultModeBoolean`: the draws write whether a sample passed the depth and
    /// stencil tests: a nonzero word of the device's choice where one did, else 0; Metal documents
    /// a nonzero result, and an Apple M3 Max writes 1 (docs/ACCEPTED-DIFFERENCES.md).
    Boolean,
    /// `MTLVisibilityResultModeCounting`: the draws write the count of samples that passed the
    /// depth and stencil tests, the device's own
    /// ([`RenderCommandEncoder::VISIBILITY_NOTE`]).
    Counting,
}

/// The index buffer of an indexed draw
/// ([`RenderCommandEncoder::draw_indexed_primitives`]): `indexBuffer`, `indexBufferOffset` and
/// `indexType`.
#[derive(Clone, Copy)]
pub struct IndexBuffer<'a> {
    /// `indexBuffer`.
    pub buffer: &'a Buffer,
    /// `indexBufferOffset`.
    pub offset: u64,
    /// `indexType`.
    pub index_type: IndexType,
}

/// The index buffers of an indexed patch draw
/// ([`RenderCommandEncoder::draw_indexed_patches`]): `patchIndexBuffer` and
/// `patchIndexBufferOffset`, and `controlPointIndexBuffer` and `controlPointIndexBufferOffset`,
/// which Metal's call takes as four arguments.
#[derive(Clone, Copy)]
pub struct PatchIndexBuffers<'a> {
    /// `patchIndexBuffer` and `patchIndexBufferOffset`, where the draw has a patch index buffer:
    /// the patch at position `p` (`patchStart` plus its place in the draw) takes the `uint` at
    /// index `p` there as its `[[patch_id]]`, and `p` itself without one.
    pub patches: Option<(&'a Buffer, u64)>,
    /// `controlPointIndexBuffer` and `controlPointIndexBufferOffset`: control point `j` of the
    /// patch `[[patch_id]]` names is the one at the index there at `patch_id * N + j`, `N` the
    /// function's control points per patch, each index of the pipeline state's control-point
    /// index type.
    pub control_points: (&'a Buffer, u64),
}

/// The index buffers a patch draw reads: a patch index buffer where it has one, and a
/// control-point index buffer where it is an indexed patch draw.
#[derive(Clone, Copy)]
struct PatchReads<'a> {
    patches: Option<(&'a Buffer, u64)>,
    control_points: Option<(&'a Buffer, u64)>,
}

/// The vertex a primitive's flat inputs are read from
/// ([`RenderCommandEncoder::set_provoking_vertex_mode`]), the argument of `setProvokingVertexMode:`,
/// a method of Metal's render command encoders that Apple does not declare in its headers (SPI):
/// each value is the one it takes. Metal draws every other value a third way, which this does not
/// name.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum ProvokingVertexMode {
    /// 0, each encoder's own: a primitive's first vertex, on every device.
    #[default]
    FirstVertex = 0,
    /// 1: a primitive's last vertex, on a device that answers
    /// [`Device::supports_provoking_vertex_mode`](crate::Device::supports_provoking_vertex_mode).
    LastVertex = 1,
}

/// The dynamic state a draw records before it: the viewport and scissor, the cull mode, the front
/// face, the depth test, the stencil references, the blend constants, the depth bias, the stencil
/// test, the pass's sample locations, where it sets its own, and the line width. A setter marks its
/// state only where the value it sets differs from the one it replaces; `set_depth_stencil_state`
/// marks its depth and stencil tests each apart. Every other but `set_depth_bias` and
/// `set_line_width` counts a value equal to the one it replaces
/// ([`Metrics::repeated_state_sets`](crate::Metrics::repeated_state_sets)). A viewport marked has
/// its scissor found again too, which is cut to the pixels it covers; a scissor marked leaves the
/// viewport as recorded. A draw records of the states marked only what differs from what the
/// command buffer holds (`crate::dynamic`).
const VIEWPORT: u32 = 1;
const CULL: u32 = 2;
const FRONT: u32 = 4;
const DEPTH: u32 = 8;
const REFERENCE: u32 = 16;
const BLEND: u32 = 32;
const BIAS: u32 = 64;
const STENCIL: u32 = 128;
const LOCATIONS: u32 = 256;
const SCISSOR: u32 = 512;
const LINE_WIDTH: u32 = 1024;
const ALL: u32 = 2047;

/// The most multi-draws one part of an execution over the records takes: one for each of the two
/// kinds of command.
const KIND_DRAWS: u32 = 2;

/// An image the pass moved whole from home, which its second barrier moves home: to the feedback
/// layout, or, for one its draws sample beside the level and layers they render, to the general
/// layout ([`RenderCommandEncoder::samples_beside`]).
struct Moved {
    image: vk::Image,
    /// Every level and layer of it.
    whole: vk::ImageSubresourceRange,
    home: vk::ImageLayout,
    to: vk::ImageLayout,
    /// The passes after it may find it where it moved (`crate::loops`): nothing else reaches its
    /// memory, no copy at the pass's end takes it to a buffer it lies over, and its textures' own
    /// elements read it at home.
    stays: bool,
}

impl Moved {
    /// The move of `texture`'s image to the feedback layout.
    fn of(texture: &impl TextureObject) -> Moved {
        Moved {
            image: texture.image(),
            whole: texture.whole(),
            home: texture.home(),
            to: vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
            stays: texture.memory_alone()
                && texture.over_buffer().is_none()
                && [
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                ]
                .contains(&texture.home()),
        }
    }

    /// The move of `texture`'s image to the general layout.
    fn beside(texture: &impl TextureObject) -> Moved {
        Moved {
            to: vk::ImageLayout::GENERAL,
            stays: false,
            ..Moved::of(texture)
        }
    }
}

/// A colour image the pass's draws read as an attachment through its shadow, on a device without the
/// feedback loop (`crate::shadow`), and what the shadow holds of it.
struct Shadowed {
    /// The bytes its texture's texels lie in.
    bytes: TexelBytes,
    image: vk::Image,
    shadow: vk::Image,
    /// The level and layer this entry tracks. Other slices can share the shadow image.
    rendered: (u32, u32),
    layout: vk::ImageLayout,
    home: vk::ImageLayout,
    /// The bytes of a texel.
    texel: u64,
    /// Level 0 `[width, height]` of the root image backing `shadow`.
    base_extent: [u32; 2],
    held: Held,
    /// The pass clears this subresource, even if its shadow needs a copy of the clear.
    load_clears: bool,
    /// The colour the pass cleared the rendered level and layer to, where clearing the shadow with
    /// it writes the exact texels the pass's clear wrote (`crate::shadow`, same format or an
    /// equivalent 8-bit sRGB/UNORM twin endpoint clear); `None` elsewhere.
    cleared: Option<vk::ClearColorValue>,
    /// The pass resolves into the image: each end of its rendering may write it other than as
    /// its attachment.
    resolved: bool,
    /// Its key among the heap placements (`crate::alias`), where the attachment is a heap texture:
    /// the next pass keeps its levels only while no other placement is written.
    placement: Option<usize>,
}

impl Shadowed {
    /// A memory barrier after draws, or a draw that reads the attachment at its own pixel after
    /// draws (`Held::barrier`).
    fn barrier(&mut self) {
        if self.resolved {
            self.held.written();
        }
        self.held.barrier();
    }
}

/// What a draw of the encoder's pipeline state reaches of its bound resources, worked out at the
/// first draw after either changes and kept until the next change: the vertex buffers it binds,
/// and whether it reads an attachment of its pass through a texture, reaches a Managed buffer's
/// device copy or a texture over one, or writes memory the host may read. A draw after no change
/// runs none of the scans; one after a change checks its vertex buffers' offsets and its buffers'
/// alignments again.
///
/// A change is the encoder's own call: a pipeline state set, or a buffer, an offset, bytes or a
/// texture bound. A buffer slot that takes another offset, buffer or copy of bytes at the same
/// stride leaves the facts held, where the draw writes none of them, but for its vertex buffer,
/// which the draw patches ([`update_offsets`]), and for `managed`, which its bind raises: a
/// `managed` that no buffer bound explains any more has each draw look at its buffers again, no
/// more. A texture slot a function only reads that takes one plain texture for another, neither an
/// attachment of the pass, leaves them held too: the bind moves the slot's ID in the push bytes and
/// nothing else ([`Draws::ids`]), as a sampler slot's does. Nothing outside the encoder changes
/// what a fact holds: each is of the objects
/// bound (a buffer's device copy, storage and length, a texture's image, storage and pixel
/// format) and of the pass, which do not change. What can change outside it between two draws, a
/// Managed buffer's textures over its device copy and the textures over a buffer in images of
/// their own that live, each draw looks at again where a fact says it may matter.
#[derive(Default)]
struct Facts {
    /// The facts are the bound pipeline state's and resources'.
    held: bool,
    /// The fixed-function vertex buffers the vertex descriptor reads: binding, buffer, offset and
    /// stride, which a draw binds as dynamic state where the content's strides are
    /// ([`Draws::strides`]).
    vertex: Vec<(u32, vk::Buffer, u64, u64)>,
    /// A texture the draw reads is of an image the pass renders, or the fragment function reads
    /// a colour attachment (`Draws::fetched`).
    attachments: bool,
    /// A buffer the draw reaches has a device copy, a texture it writes is over one, or a texture
    /// it reads is in place over one.
    managed: bool,
    /// A texture it reads or writes is over a device copy in an image of its own.
    images: bool,
    /// The count (`Building::managed_turn`) at which a draw last looked at those: while it stands,
    /// the next has nothing to look for.
    turn: Option<u32>,
    /// A write the host may read once the command buffer completes: to a Shared buffer or a
    /// texture over one, or through an address outside the draw's resources.
    host: bool,
    /// The nil buffer's address where a buffer argument the draw reaches is bound to nothing
    /// (`Ring::nil`), else 0, the zero range's where the draw checks a load (`Ring::zero`), else
    /// 0, the whole execution range's where the vertex function reads an execution range
    /// (`Ring::whole`), else 0.
    nil: Owns,
    /// The number (`Building::number`) of the last command whose heap placements, of what the
    /// encoder binds and declares, were looked at (`crate::alias`), where none of them asks more of
    /// a draw: a placement that begins to take part later asks nothing of a read of what was there
    /// before it. None where a binding or a declaration changed since.
    placed: Option<u64>,
    /// Where the segment's textures over buffers in images of their own stood
    /// (`Building::overs_turn`) as a draw looked at those the encoder binds and declares, and owed
    /// no copy: while they stand there, another of the same resources owes none. None where a
    /// binding or a declaration that may owe one changed since.
    apart: Option<(usize, u64)>,
}

/// The room of the lists an encoder's draws fill, its [`Facts::vertex`] and its push bytes, which
/// goes from an encoder of a command buffer to its next, and from a retired command buffer to the
/// queue's next (`crate::kept::ByKind::draw_lists`): at most a vertex buffer a buffer slot and the
/// push range's 256 bytes. What they hold is an earlier encoder's: the first draw fills both anew.
#[derive(Default)]
pub(crate) struct DrawLists {
    vertex: Vec<(u32, vk::Buffer, u64, u64)>,
    push: Vec<u8>,
}

impl Facts {
    /// The facts of a draw of `draws` with `tables` bound in `pass`, but the alignments, which the
    /// draw checks after its attachment reads, and the encoder's `use_resource` declarations
    /// `declared`, through a content that declares the texture slots of `aliases` as their bound
    /// textures' storage aliases ([`RenderPipelineState::for_draws`]).
    ///
    /// Err: [`Refusal::VertexBufferOffset`]; [`Refusal::NoBufferAtIndex`] for a vertex buffer the
    /// vertex descriptor reads that is not bound; [`Gap::SwizzledReadWrite`];
    /// [`Refusal::TextureUsageAtSlot`];
    /// [`Gap::BicubicTexels`]; [`Gap::StorageElement`];
    /// [`Limit::LevelElements`].
    fn find(
        &mut self,
        draws: &Draws,
        tables: &[Tables; TABLES],
        pass: &Pass,
        declared: &Declarations,
        aliases: &Aliases,
    ) -> Result<(), Error> {
        #[cfg(debug_assertions)]
        for &(table, slot, _) in &draws.textures {
            let texture = tables[table].texture(slot);
            let of = |texture: &Arc<TextureInner>| {
                let hazard = texture.hazard_id();
                texture.plain() && !pass.targets().any(|t| t.texture.hazard_id() == hazard)
            };
            assert!(
                tables[table].is_odd(slot) || texture.is_none_or(of),
                "a texture at slot {slot} not marked as one a draw asks more of"
            );
        }
        (self.placed, self.apart) = (None, None);
        let mut managed = declared.all.managed;
        self.vertex.clear();
        for &DrawBinding {
            binding,
            index,
            stride,
            mask,
            ..
        } in &draws.bindings
        {
            let (buffer, offset) = match tables[VERTEX].buffers.get(index as usize) {
                Some(Bound::Buffer { buffer, offset, .. }) => {
                    managed |= buffer.held().1.is_some();
                    vertex_range(index, buffer, (*offset, mask))?
                }
                Some(Bound::Bytes(placed, ..)) => (placed.buffer, placed.offset),
                Some(Bound::Empty) | None => {
                    return Err(Error::Refused(Refusal::NoBufferAtIndex { index }))
                }
            };
            let stride = match stride {
                BindingStride::Static(stride) => u64::from(stride),
                // One Vulkan's vertex input fetches at: a draw at any other goes through the
                // content that fetches in the shader (`RenderCommandEncoder::bind_content`).
                BindingStride::PerBind { .. } => tables[VERTEX].stride(index),
            };
            self.vertex.push((binding, buffer, offset, stride));
        }
        let odd = tables.iter().any(|table| table.odd != 0);
        if odd || draws.asks_textures {
            check_textures(draws, tables, declared, aliases, odd)?;
        }
        self.attachments = !draws.fetched.is_empty()
            || !draws.in_place_colors.is_empty()
            || odd && meets_target(draws, tables, pass);
        self.images = declared.all.images;
        self.turn = None;
        self.host = draws.writes_unbound || declared.all.host_write;
        for &(table, slot, access) in &draws.buffers {
            if let Some(buffer) = tables[table].buffer(slot) {
                managed |= buffer.held().1.is_some();
                self.host |= access.writes() && buffer.is_shared();
            }
        }
        self.managed = managed;
        // Of the textures, those written and those that may lie over a buffer.
        let mut look = |texture, access| {
            self.managed |= over::is_managed(Through::Texture(texture), access);
            self.images |= over::managed_image(Through::Texture(texture));
            self.host |= access.writes() && over::is_shared(Through::Texture(texture));
        };
        for &(table, slot, access) in &draws.stored {
            if let Some(texture) = tables[table].texture(slot).filter(|_| access.writes()) {
                look(texture, access);
            }
        }
        if odd {
            for (table, slot, access) in odd_slots(draws, tables) {
                if let Some(texture) = tables[table].texture(slot) {
                    look(texture, access);
                }
            }
        }
        Ok(())
    }
}

/// Whether an odd texture a draw of `draws` reads through its slots, with `tables` bound, has a byte
/// of an attachment of `pass`.
fn meets_target(draws: &Draws, tables: &[Tables; TABLES], pass: &Pass) -> bool {
    odd_slots(draws, tables).any(|(table, slot, _)| {
        tables[table].texture(slot).is_some_and(|texture| {
            let bytes = texture.texel_bytes_in();
            pass.targets().any(|t| bytes.meet(&t.texture))
        })
    })
}

/// The stage whose slots the argument table `table` of a render encoder holds.
fn stage_of(table: usize) -> Stage {
    match table {
        VERTEX => Stage::Vertex,
        OBJECT => Stage::Object,
        MESH => Stage::Mesh,
        _ => Stage::Fragment,
    }
}

/// What the textures bound in `tables` may refuse a draw of `draws`, and the level elements it
/// holds: of a content that writes a texture, reads one as storage, samples one through a bicubic
/// filter or names one's levels ([`Draws::asks_textures`]), or, where `odd`, with a texture bound
/// that may ask more than its ID.
///
/// Err: as [`Facts::find`].
// Out of line: nearly no draw calls it.
#[inline(never)]
fn check_textures(
    draws: &Draws,
    tables: &[Tables; TABLES],
    declared: &Declarations,
    aliases: &Aliases,
    odd: bool,
) -> Result<(), Error> {
    for &(table, slot) in &draws.storage_reads {
        let Some(texture) = tables[table].texture(slot) else {
            continue;
        };
        check_read_planes(slot, texture)?;
        // One whose swizzle the content applies.
        if !aliases.swizzles(table, slot) {
            check_read_write(slot, texture)?;
        }
    }
    // Each texture the functions' slots reach, of the usage their access there asks.
    let every = odd || !draws.stored.is_empty();
    let usages: &[_] = if every { &draws.usages } else { &[] };
    for &(table, slot, asked) in usages {
        // A plain texture has the usage a read asks.
        if asked == crate::TextureUsage::SHADER_READ && !tables[table].is_odd(slot) {
            continue;
        }
        if let Some(texture) = tables[table].texture(slot) {
            check_usage(stage_of(table), slot, asked, texture)?;
        }
    }
    // A bicubic sample's texture, of a format the filter's treatment is known for; a content
    // with no bicubic slot has none to look at.
    for &(table, slot) in &draws.bicubic {
        if let Some(texture) = tables[table].texture(slot) {
            check_bicubic(slot, texture)?;
        }
    }
    for &(table, slot, access) in &draws.stored {
        // A storage alias's view the content declares the slot as.
        if aliases.holds(table, slot) {
            continue;
        }
        let read = draws.storage_reads.contains(&(table, slot));
        let stored = access != Access::Read || read;
        // Its format's own answers, for the writes and reads declared without a format.
        let formatless = draws.formatless.contains(&(table, slot));
        let unstored = match tables[table].texture(slot) {
            Some(texture) if stored && (read || !texture.discards_writes()) => {
                texture.storage_gap(formatless && access.writes(), formatless && read)
            }
            _ => None,
        };
        if let Some(gap) = unstored {
            return Err(gap.refused(Some(slot)));
        }
    }
    // A texture declared written with no storage element, which a function may reach through
    // its storage image beyond its slots.
    if let (true, Some(gap)) = (draws.unbound_storage, declared.all.unstored_write) {
        return Err(gap.refused(None));
    }
    // The run of level elements of each texture a function writes or reads at a level other
    // than the constant 0, or updates `ulong` texels of, which its push names.
    for &(table, slot, views) in &draws.levels {
        if let Some(texture) = tables[table].texture(slot) {
            let read = draws.storage_reads.contains(&(table, slot));
            texture.hold_levels(views, read, slot)?;
        }
    }
    // And those of each texture a function may reach through a handle at such a level where a choice
    // takes a slot's beside an argument buffer's; the declared ones' are named already
    // (`RenderCommandEncoder::find_facts`).
    if draws.addresses.levels != 0 {
        for views in LevelViews::of(draws.addresses.levels) {
            for &(table, slot, _) in &draws.textures {
                if let Some(texture) = tables[table].texture(slot) {
                    texture.name_levels(views)?;
                }
            }
        }
    }
    Ok(())
}

/// What a draw reads of its pass's attachments through textures
/// ([`RenderCommandEncoder::attachment_reads`]).
struct AttachmentReads {
    /// Through the feedback loop: a texture reaches an attachment's level and layer.
    reads: bool,
    /// Through the feedback loop: the draw reads an image of an attachment in the feedback layout
    /// other than as an attachment, the draw's own moves included: a texture that reaches the
    /// attachment, one whose image the pass moved (through its second element), or a colour the
    /// fragment function fetches other than in place. Its draw sets the loop's enable to the
    /// colour aspect, and any other draw to none.
    looped: bool,
    /// The aspects of the pass's depth and stencil attachment the draw reads through a texture, in
    /// a rendering that attaches them read-only (`crate::pass::Pass::set_still`).
    still: vk::ImageAspectFlags,
    /// The draw reads a surface plane that the pass's end writes, as it was before the pass.
    planes: bool,
    /// The images the draw moves first, to the feedback layout or the general one.
    moves: Vec<Moved>,
    /// Without the feedback loop: each texture that reads a shadow, and what the draw reads
    /// through it.
    shadow_reads: Vec<ShadowRead>,
    /// Their slots: function and slot.
    shadow_slots: Vec<(usize, u32)>,
    /// Bit `c` for each colour `c` the draw's fragment function fetches at its own pixel through
    /// the loop or its input attachment, with no shadow and no tile image between.
    fetched: u8,
    /// The same of a colour it reads there through a texture.
    sampled: u8,
    /// What the draw reads in place: through input attachments, or through tile images.
    in_place: InPlace,
    /// Bit `c` for each colour `c` of the pass it reads so other than there (`beyond`), through a
    /// texture.
    colors_beyond: u8,
    /// It reads, through the feedback loop, what the attachment holds other than at its
    /// fragments' own pixels: through a texture slot the fragment function does not read only at
    /// its own pixel (`Draws::own_pixel`), or in a pass whose by-region barriers do not order the
    /// read ([`pixel_regions`](RenderCommandEncoder::pixel_regions), and
    /// [`fetch_regions`](RenderCommandEncoder::fetch_regions) for a colour read).
    beyond: bool,
}

/// What a draw reads in place, with nothing copied (`metal2vulkan::pipeline::IN_PLACE`): on a
/// device without the feedback loop, of colours the pass renders as their own input attachments
/// (`crate::render_pass::own_input`); on a device with coherent tile-image reads
/// (`floor::Capabilities::tile_image_color_read`), of colours the fragment function fetches, through their tile
/// images.
#[derive(Default, PartialEq, Eq)]
struct InPlace {
    /// Each slot of the fragment function of `Draws::in_place_textures` whose texture is such a
    /// colour's, with the colour.
    slots: Vec<(u32, u32)>,
    /// Bit `c` for each Metal colour `c` the draw reads in place.
    colors: u8,
}

impl InPlace {
    fn reads(&self) -> bool {
        !self.slots.is_empty() || self.colors != 0
    }

    /// The caller found the target at `color` in the pass's Metal colour attachments.
    fn read_color(&mut self, color: u32) {
        const { assert!(crate::pass::MAX_COLOR_ATTACHMENTS <= u8::BITS as usize) }
        self.colors |= 1 << color;
    }

    /// Whether the draw reads in place a colour of `colors`, bit `c` for Metal colour `c`.
    fn reads_any(&self, colors: u8) -> bool {
        self.colors & colors != 0
            || (self.slots.iter())
                .any(|&(_, color)| colors & 1u8.checked_shl(color).unwrap_or(0) != 0)
    }

    fn reads_color(&self, color: u32) -> bool {
        self.colors & 1u8.checked_shl(color).unwrap_or(0) != 0
    }
}

/// A texture through which a draw reads an attachment of its pass from the image's shadow, and
/// what it reads (`crate::shadow`).
struct ShadowRead {
    texture: Arc<TextureInner>,
    /// The rendered subresource this read reaches.
    rendered: (u32, u32),
    areas: Vec<Area>,
    /// The read is at the fragment's own pixel: through a slot the fragment function reads only
    /// there, or a colour attachment it fetches; else of every level and layer the texture
    /// reaches.
    own_pixel: bool,
}

impl ShadowRead {
    /// The reads of a colour attachment a fragment function fetches (`[[color(n)]]`), in the
    /// scissor `drawn`: of each layer the pass renders, a fragment reads its own.
    fn fetched<'a>(
        texture: &'a Arc<TextureInner>,
        target: &Target,
        drawn: [[u32; 2]; 2],
    ) -> impl Iterator<Item = ShadowRead> + 'a {
        let a = &target.attachment;
        let level = a.level;
        (a.layer..a.layer + a.layers).map(move |layer| ShadowRead {
            texture: texture.clone(),
            rendered: (level, layer),
            areas: (texture.read_areas(Some(drawn)).into_iter())
                .map(|area| Area {
                    layers: [layer, layer + 1],
                    ..area
                })
                .collect(),
            own_pixel: true,
        })
    }

    fn new(texture: &Arc<TextureInner>, target: &Target, own: Option<[[u32; 2]; 2]>) -> Self {
        let a = &target.attachment;
        // A layered attachment admits only a 2D view fixed to one of its layers.
        let layer = if a.layers == 1 {
            a.layer
        } else {
            texture.base()[1]
        };
        Self {
            texture: texture.clone(),
            rendered: (a.level, layer),
            areas: texture.read_areas(own),
            own_pixel: own.is_some(),
        }
    }

    /// A read of whole levels of a single-layer image, with no other way to write
    /// its texels through a buffer or surface. Heap-placed textures stay eligible
    /// because `Building::aliases` invalidates `shadow_levels` whenever another
    /// placement writes or an alias move runs.
    fn pyramid(&self) -> bool {
        let t = &self.texture;
        !self.own_pixel
            && self.areas.len() > 1
            && t.descriptor().texture_type == crate::TextureType::Type2D
            && t.whole().layer_count == 1
            && t.backing() == crate::TextureBacking::Texture
            && !t.metal_usage().contains(crate::TextureUsage::SHADER_WRITE)
    }
}

/// The Vulkan buffer and offset fixed-function vertex input fetches vertex buffer `index` at
/// ([`vertex_place`]).
fn vertex_range(
    index: u32,
    buffer: &Arc<BufferInner>,
    (offset, mask): (u64, u64),
) -> Result<(vk::Buffer, u64), Error> {
    vertex_place(buffer, (offset, mask)).ok_or_else(|| {
        Error::Refused(Refusal::VertexBufferOffset {
            index,
            offset,
            length: buffer.length(),
        })
    })
}

/// `buffer` from `offset`, rounded down to the vertex binding's alignment (`mask`,
/// [`DrawBinding::mask`]). None past its end.
#[inline(always)]
fn vertex_place(
    buffer: &Arc<BufferInner>,
    (offset, mask): (u64, u64),
) -> Option<(vk::Buffer, u64)> {
    (offset < buffer.length()).then(|| {
        let (reached, at) = buffer.device_range();
        (reached, (at + offset) & !mask)
    })
}

fn update_offset(bound: &mut u64, offset: u64, dirty: &mut u32, slot: usize) {
    if *bound != offset {
        *bound = offset;
        *dirty |= 1 << slot;
    }
}

/// The slots of `draws` whose textures of `tables` a draw may have to ask more of than their IDs
/// ([`Tables::odd`]), one that it reads as storage through a swizzle or under a declared format
/// among them.
fn odd_slots<'a>(
    draws: &'a Draws,
    tables: &'a [Tables; TABLES],
) -> impl Iterator<Item = (usize, u32, Access)> + Clone + 'a {
    let reads = &draws.storage_reads;
    let any = !reads.is_empty() || tables.iter().any(|table| table.odd != 0);
    let slots: &[(usize, u32, Access)] = if any { &draws.textures } else { &[] };
    (slots.iter().copied()).filter(move |&(table, slot, _)| {
        tables[table].is_odd(slot)
            || reads.contains(&(table, slot))
                && (tables[table].texture(slot))
                    .is_some_and(|t| t.storage_swizzle().is_some() || t.read_form().is_some())
    })
}

/// The buffers a draw of `draws` with `tables` bound reads words of through its slots, and its vertex
/// buffers.
fn words_read<'a>(
    draws: &'a Draws,
    tables: &'a [Tables; TABLES],
) -> impl Iterator<Item = Span> + Clone + 'a {
    let bound = (draws.buffers.iter())
        .filter(|(.., access)| access.reads())
        .filter_map(|&(table, slot, _)| tables[table].buffer(slot));
    let fetched = (draws.bindings.iter())
        .filter_map(|&DrawBinding { index, .. }| tables[VERTEX].buffer(index));
    bound.chain(fetched).map(BufferObject::span)
}

/// What a draw of `draws` with `tables` bound reaches through its buffer slots and the texture slots
/// `textures`, with its access.
fn through<'a>(
    draws: &'a Draws,
    tables: &'a [Tables; TABLES],
    textures: impl Iterator<Item = (usize, u32, Access)> + Clone + 'a,
) -> impl Iterator<Item = (Through<'a>, Access)> + Clone + 'a {
    let buffers = (draws.buffers.iter()).filter_map(move |&(table, slot, access)| {
        Some((Through::Buffer(tables[table].buffer(slot)?), access))
    });
    let textures = textures.filter_map(move |(table, slot, access)| {
        Some((Through::Texture(tables[table].texture(slot)?), access))
    });
    buffers.chain(textures)
}

/// The `VkPipeline` a draw of `compiled` takes for `taken`, its topology, whether its words twin runs
/// and whether the pass is of the own inputs form, under `raster`: the one `last` took for the same,
/// else found or made now, and `last`'s from here where the draw is not `apart`, one whose raster
/// state is not the encoder's.
///
/// Err: as [`RenderCompiled::pipeline`].
// Inlined, as each function so marked here is: a draw calls them all, and as hints alone they
// cost one 65 to 107 instructions more, of 240 to 8,680 (lavapipe).
#[inline(always)]
fn taken_pipeline(
    last: &mut LastDraw,
    compiled: &RenderCompiled,
    taken: (vk::PrimitiveTopology, bool, bool),
    (raster, apart): (Raster, bool),
) -> Result<vk::Pipeline, Error> {
    if let Some((_, pipeline)) = last.pipeline.filter(|&(of, _)| of == taken && !apart) {
        return Ok(pipeline);
    }
    // The content's pipelines of one class and raster state, the words twin's among them, all take
    // the line width as dynamic state or none does.
    let (made, line_width) = match compiled.main_made(taken, raster) {
        Some(made) => (made, false),
        None => {
            let (topology, words, own_inputs) = taken;
            let made = compiled.pipeline(topology, raster, words, own_inputs)?;
            (made, compiled.takes_line_width(topology, raster))
        }
    };
    last.pipeline = (!apart).then_some((taken, made));
    last.line_width = line_width;
    Ok(made)
}

/// Where a draw reads `count` indices of `indices`: the `VkBuffer`, the offset there and the index
/// type.
///
/// Err: [`Refusal::OtherDevice`]; [`Refusal::IndexBufferOffset`]; [`Refusal::ArgumentPlace`].
// Inlined: as `taken_pipeline`.
#[inline(always)]
fn index_place(
    core: &Arc<Core>,
    indices: IndexBuffer<'_>,
    count: u32,
) -> Result<(vk::Buffer, u64, vk::IndexType), Error> {
    let IndexBuffer {
        buffer,
        offset,
        index_type,
    } = indices;
    if !buffer.is_of(core) {
        return Err(Error::Refused(Refusal::OtherDevice));
    }
    let size = match index_type {
        IndexType::UInt16 => 2,
        IndexType::UInt32 => 4,
    };
    let end = u64::from(count)
        .checked_mul(size)
        .and_then(|bytes| offset.checked_add(bytes));
    if offset % size != 0 || end.is_none_or(|end| end > buffer.length()) {
        return Err(Error::Refused(Refusal::IndexBufferOffset {
            offset,
            length: buffer.length(),
        }));
    }
    let (reached, place) = buffer.argument_place(offset, size)?;
    let ty = metal2vulkan::metal::state::index_type(index_type);
    Ok((reached, place, vk::IndexType::from_raw(ty.as_raw())))
}

/// Binds the vertex buffers `vertex`, a draw's, that `building`'s command buffer does not hold, those
/// at bindings next to one another in one call, each with its stride where the pipeline's `strides`
/// are dynamic state (`vkCmdBindVertexBuffers2`), the pipeline holding none. Those the last draw left
/// bound are looked at again only where something changed.
///
/// # Safety
///
/// `command` is `building`'s, recording, and keeps every buffer named until it retires.
// Inlined: as `taken_pipeline`.
#[inline(always)]
unsafe fn bind_vertex(
    building: &mut Building,
    device: &ash::Device,
    command: vk::CommandBuffer,
    (vertex, strides): (&[(u32, vk::Buffer, u64, u64)], bool),
) {
    if building.vertex_held() {
        return;
    }
    // The most one call binds: a draw of more bindings makes another.
    const RUN: usize = 4;
    let mut run = ([vk::Buffer::null(); RUN], [0; RUN], [0; RUN]);
    let (mut first, mut count) = (0, 0);
    let mut left = vertex.iter();
    loop {
        let next = left.find(|&&(binding, buffer, offset, stride)| {
            building.vertex_needed(binding, buffer, offset, strides.then_some(stride))
        });
        let follows = next.is_some_and(|&(binding, ..)| {
            count < RUN && binding as usize == first as usize + count
        });
        if count > 0 && !follows {
            let (buffers, offsets, strided) = (&run.0[..count], &run.1[..count], &run.2[..count]);
            // SAFETY: the caller's.
            unsafe {
                match strides {
                    true => device.cmd_bind_vertex_buffers2(
                        command,
                        first,
                        buffers,
                        offsets,
                        None,
                        Some(strided),
                    ),
                    false => device.cmd_bind_vertex_buffers(command, first, buffers, offsets),
                }
            }
            count = 0;
        }
        let Some(&(binding, buffer, offset, stride)) = next else {
            break;
        };
        if count == 0 {
            first = binding;
        }
        (run.0[count], run.1[count], run.2[count]) = (buffer, offset, stride);
        count += 1;
    }
    building.vertex_bound();
}

/// The heap placements a draw of `draws` uses with `tables` bound and `declared` declared, each with
/// its access, but for those of the buffers its call names, `None` for what lies in no heap. A
/// command of an indirect command buffer (`commands`) holds its buffers in its record, by address.
fn placements<'a>(
    draws: &'a Draws,
    tables: &'a [Tables; TABLES],
    declared: &'a [Declared],
    commands: bool,
) -> impl Iterator<Item = (Option<&'a Arc<alias::Placement>>, alias::Touch)> {
    let bound = (draws.buffers.iter()).map(|&(table, slot, access)| {
        let placement = tables[table].buffer(slot).and_then(|b| b.placement());
        (placement, access.into())
    });
    let textures = (draws.textures.iter()).map(|&(table, slot, access)| {
        let placement = tables[table].texture(slot).and_then(|t| t.placement());
        (placement, access.into())
    });
    let written = (draws.writes_handles, commands || draws.writes_unbound);
    let declared = declared::places(declared, written);
    let vertex = (draws.bindings.iter())
        .filter_map(|&DrawBinding { index, .. }| tables[VERTEX].buffer(index))
        .map(|buffer| (buffer.placement(), Access::Read.into()));
    bound.chain(textures).chain(declared).chain(vertex)
}

/// Whether an encoder's next draw may be recorded as the last one's like
/// ([`RenderCommandEncoder::draw_again`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Settled {
    /// It asks all a draw asks.
    No,
    /// The last draw asked no more than its kind does, and what it left of the pass is not looked at
    /// yet ([`RenderCommandEncoder::settles`]): an encoder of one draw does not pay for the look.
    Asks,
    Yes,
    /// As `Yes`, of a state that may reach more than its slots hold
    /// ([`RenderCompiled::past_slots`](crate::render::RenderCompiled::past_slots)): each draw looks
    /// at what lives. And of an encoder beside linear images over buffers (`crate::beside`): each
    /// draw looks at the buffers it reads where they changed.
    Past,
}

/// What a pass's first draw asks of the earlier passes no barrier ordered
/// ([`RenderCommandEncoder::behind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum First {
    /// No draw was asked yet.
    None,
    /// It touches nothing such a pass wrote.
    Beside,
    /// It has to run behind them, or is not known not to.
    Behind,
}

/// What a pass has to do with the earlier passes no barrier ordered, but for what a state reaches
/// past its slots, and with the images earlier passes left in the feedback layout.
#[derive(Default)]
struct EarlierSlots {
    /// Whether there is anything: none of the slots is set, and neither [`queue`](Self::queue) nor
    /// [`looped`](Self::looped) is, where this isn't. The one flag a draw behind a new state and a
    /// texture's bind ask.
    any: bool,
    /// Earlier passes left images in the feedback layout (`crate::loops`), which no barrier the pass
    /// waits for takes home.
    looped: bool,
    /// The program asked that the pass run after earlier work of the queue, whatever the two touch
    /// (`waitForFence:beforeStages:`, `barrierAfterQueueStages:beforeStages:`).
    queue: bool,
    /// The texture slots whose image such a pass wrote, a bit each, by table.
    slots: [u128; TABLES],
}

impl EarlierSlots {
    /// Of a pass that begins, where earlier ones left images in the feedback layout (`looped`).
    fn of(looped: bool) -> EarlierSlots {
        EarlierSlots {
            any: looped,
            looped,
            ..EarlierSlots::default()
        }
    }

    /// Sets slot `slot` of `table` to `wrote`.
    #[cold]
    #[inline(never)]
    fn set(&mut self, table: usize, slot: u32, wrote: bool) {
        self.any |= wrote;
        let slots = &mut self.slots[table];
        *slots = *slots & !(1 << slot) | u128::from(wrote) << slot;
    }

    /// A barrier ordered every earlier pass: the pass waits for none.
    fn ordered(&mut self) {
        if self.any {
            *self = EarlierSlots::of(self.looped);
        }
    }

    /// Whether a draw of a state that reads `slots` runs behind one.
    #[cold]
    #[inline(never)]
    fn meets(&self, slots: &[u128; TABLES]) -> bool {
        self.queue || (self.slots.iter().zip(slots)).any(|(wrote, slots)| wrote & slots != 0)
    }
}

/// What has the next draw of an encoder ask all a draw asks ([`RenderCommandEncoder::unsettle`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unsettles {
    /// A draw that asks all: one refused, or that fails, part way leaves what it asked behind.
    Draw,
    /// The rendering's end between two draws, and what a barrier, a copy or a move records there.
    Interrupt,
}

/// Whether a draw of `building`'s open pass, with `tables` bound and `declared` declared, looks at the
/// textures over a buffer in an image of their own that it reaches (`crate::over`): while one lives,
/// where one is bound or declared, or one the segment used has its image ahead of its buffer.
// Inlined: as `taken_pipeline`.
#[inline(always)]
fn looks_over(building: &Building, tables: &[Tables; TABLES], declared: &Declarations) -> bool {
    building.copies_over()
        && (tables.iter().any(|table| table.copied != 0)
            || declared.all.copied
            || building.overs_ahead())
}

/// Whether a draw of `building`'s open pass looks at the textures over the device copies of the
/// Managed buffers it reaches (`crate::over::ManagedOvers`): those its `facts` tell of, and those
/// its call names, which `named` answers for. While none lives in an image of its own, it does not.
// Inlined: as `taken_pipeline`.
#[inline(always)]
fn looks_managed(building: &Building, facts: &Facts, named: impl FnOnce() -> bool) -> bool {
    building.device.core().counters.live(Gauge::ManagedOvers) > 0
        && (facts.managed || (facts.images && facts.turn != Some(building.managed_turn)) || named())
}

/// Records the one command of `call`, a draw that is neither an execution of commands nor a mesh
/// draw, of `instances` and the base instance, `indexed` where an index buffer is bound for it.
///
/// # Safety
///
/// `command` is inside a rendering, with all the draw reads bound, and keeps it until it retires.
// Inlined: as `taken_pipeline`.
#[inline(always)]
unsafe fn launch(
    device: &ash::Device,
    command: vk::CommandBuffer,
    call: Call<'_>,
    ([instances, base_instance], indexed): ([u32; 2], bool),
) {
    // SAFETY: the caller's.
    unsafe {
        match call {
            Call::Indexed {
                index_count,
                base_vertex,
                ..
            } => device.cmd_draw_indexed(
                command,
                index_count,
                instances,
                0,
                base_vertex,
                base_instance,
            ),
            Call::Direct {
                vertex_start: first,
                vertex_count: count,
            }
            | Call::Patches {
                patch_start: first,
                patch_count: count,
                ..
            } => device.cmd_draw(command, count, instances, first, base_instance),
            Call::Indirect {
                arguments, offset, ..
            } => {
                let (reached, at) = arguments.device_range();
                let at = at + offset;
                let stride = indirect_bytes(indexed) as u32;
                match indexed {
                    true => device.cmd_draw_indexed_indirect(command, reached, at, 1, stride),
                    false => device.cmd_draw_indirect(command, reached, at, 1, stride),
                }
            }
            Call::Commands { .. } | Call::Mesh(..) | Call::MeshCommand(_) => {}
        }
    }
}

/// On a failed check the caller discards both caches and runs the original checks,
/// preserving their error order even for multiple dirty slots.
fn update_offsets(
    layout: &OffsetLayout,
    dirty: [u32; TABLES],
    tables: &[Tables; TABLES],
    vertex: &mut [(u32, vk::Buffer, u64, u64)],
    push: &mut [u8],
    last: &mut LastDraw,
) -> bool {
    for (stage, mut slots) in dirty.into_iter().enumerate() {
        let table = &tables[stage];
        while slots != 0 {
            let slot = slots.trailing_zeros();
            slots &= slots - 1;
            let held = &table.buffers[slot as usize];
            for &used in layout.uses(stage, slot) {
                match used {
                    OffsetUse::Address { at, mask } => {
                        if let Bound::Buffer { buffer, offset, .. } = held {
                            if check_alignment(slot, mask, buffer, *offset).is_err() {
                                return false;
                            }
                        }
                        write_buffer_address(push, at, table, slot, 0);
                        last.pushes(at, 8);
                    }
                    OffsetUse::Bounds(at) => {
                        push[at..at + 8].copy_from_slice(&table.bounds(slot));
                        last.pushes(at, 8);
                    }
                    OffsetUse::Vertex { binding, mask } => {
                        let (buffer, at) = match held {
                            Bound::Buffer { buffer, offset, .. } => {
                                match vertex_range(slot, buffer, (*offset, mask)) {
                                    Ok(range) => range,
                                    Err(_) => return false,
                                }
                            }
                            Bound::Bytes(placed, ..) => (placed.buffer, placed.offset),
                            Bound::Empty => return false,
                        };
                        (vertex[binding].1, vertex[binding].2) = (buffer, at);
                        last.vertex = None;
                    }
                }
            }
        }
    }
    true
}

fn write_buffer_address(bytes: &mut [u8], at: usize, table: &Tables, slot: u32, nil: u64) {
    let word = address_word(table.address(slot, nil));
    bytes[at..at + 8].copy_from_slice(&word.to_le_bytes());
}

/// What a draw of `draws` reaches through its slots with `tables` bound and through the
/// `use_resource` declarations `declared`, as the copies over buffers read it (`crate::over`), in
/// order: its buffers where `buffers`, then its textures, then the declared textures and, where
/// `buffers`, buffers; with `written`, those it writes alone, of the declared textures where
/// `storage` ([`declared::overs`]).
fn slots<'a>(
    draws: &'a Draws,
    tables: &'a [Tables; TABLES],
    declared: &'a [Declared],
    buffers: bool,
    (written, storage): (bool, bool),
) -> impl Iterator<Item = (Reached<'a>, Access)> + 'a {
    let kept = move |&&(_, _, access): &&(usize, u32, Access)| !written || access.writes();
    let bound: &[(usize, u32, Access)] = match buffers {
        true => &draws.buffers,
        false => &[],
    };
    (bound.iter().filter(kept))
        .filter_map(move |&(table, slot, access)| {
            Some((Reached::Buffer(tables[table].buffer(slot)?.span()), access))
        })
        .chain(
            (draws.textures.iter().filter(kept)).filter_map(move |&(table, slot, access)| {
                Some((Reached::Texture(tables[table].texture(slot)?), access))
            }),
        )
        .chain(declared::overs(declared, buffers, (written, storage)))
}

/// What a draw of `draws`, or an execution of `commands`, reaches of memory outside its resources.
fn outside(draws: &Draws, commands: bool) -> Outside {
    match draws.reads_unbound {
        _ if draws.writes_unbound || commands => Outside::Anything,
        true => Outside::DrawReads,
        false => Outside::Nothing,
    }
}

/// What a draw draws.
#[derive(Clone, Copy)]
enum Call<'a> {
    Direct {
        vertex_start: u32,
        vertex_count: u32,
    },
    Indexed {
        index_count: u32,
        indices: IndexBuffer<'a>,
        base_vertex: i32,
    },
    /// A draw of patches: each patch one vertex of a patch list, at its position, reading the
    /// index buffers `reads` names.
    Patches {
        patch_start: u32,
        patch_count: u32,
        reads: PatchReads<'a>,
    },
    /// A draw whose counts and starts the GPU reads from `arguments` at `offset`, each Metal's
    /// layout Vulkan's indirect command's too: `MTLDrawIndexedPrimitivesIndirectArguments` where it
    /// has `indices`, `MTLDrawPatchIndirectArguments` where it has `patches` (each patch one
    /// vertex, as a direct patch draw's, reading the index buffers they name), else
    /// `MTLDrawPrimitivesIndirectArguments`.
    Indirect {
        arguments: &'a Buffer,
        offset: u64,
        indices: Option<IndexBuffer<'a>>,
        patches: Option<PatchReads<'a>>,
    },
    /// An execution of `sequences` commands of an indirect command buffer from command `first`
    /// (`crate::indirect`), one run's (`crate::command_states`), each command a sequence of the
    /// run's primitive type, or of patches for a buffer of patch
    /// draws, each patch one vertex as a direct patch draw's, its indexed strips' indices
    /// `indices`: over the range the CPU gave, or, where
    /// `range` holds a buffer and an offset, over the range that buffer holds there, from command
    /// 0 through every command, each part running as many as `counts` says. With `apart`, one
    /// command of a run each of whose commands is a draw of its own.
    Commands {
        buffer: &'a IndirectCommandBuffer,
        first: u32,
        sequences: u32,
        indices: Option<&'a StripIndices>,
        range: Option<(&'a Buffer, u64)>,
        counts: Counted,
        apart: Option<Apart<'a>>,
    },
    /// A mesh draw of a mesh render pipeline state (`crate::mesh_draw`), with an indirect draw's
    /// arguments, Metal's `MTLDispatchThreadgroupsIndirectArguments`, at an offset into a buffer.
    Mesh(MeshCall, Option<(&'a Buffer, u64)>),
    /// One command of an indirect command buffer of mesh draws.
    MeshCommand(&'a MeshCommand<'a>),
}

/// One command of a run whose commands read a colour that the device does not order among them, so
/// that each is a draw of its own ([`RenderCommandEncoder::draws_apart`]), or may be of several
/// primitive types, so that each is one a type: the run's execution, or its one of the type, of
/// one command a part, which the first of them makes, the command's place in it, and the run's
/// commands.
#[derive(Clone, Copy)]
struct Apart<'a> {
    execution: &'a OnceCell<Execution>,
    at: u32,
    of: u32,
}

/// Records a draw of the pipeline bound, a content's plain one, and one of `twin`, its words twin,
/// one of which its submission leaves to run (`crate::either`): the draw's indirect command
/// ([`Call::stated`]), and whether it reads the index buffer bound, and the twin's dynamic state:
/// the states not every pipeline takes that it does, and whether the rasterizer's discard is one.
///
/// # Safety
///
/// As a draw of the pipeline bound: `twin` is a pipeline of its layout, interface and dynamic state,
/// so it takes the same sets, push bytes and vertex buffers.
#[cold]
#[inline(never)]
unsafe fn draw_either(
    core: &Core,
    building: &mut Building,
    command: vk::CommandBuffer,
    ((stated, len), indexed): (Stated, bool),
    (twin, (strides, looped, discards)): (vk::Pipeline, (bool, bool, bool)),
) -> Result<(), Error> {
    let device = &core.device;
    let either = building.either(&stated[..len], INSTANCES)?;
    let [plain, words] = either.placed();
    // SAFETY: by the caller; each command's arguments lie in the ring.
    unsafe {
        let stride = indirect_bytes(indexed) as u32;
        let draw = |at: Placed| match indexed {
            true => device.cmd_draw_indexed_indirect(command, at.buffer, at.offset, 1, stride),
            false => device.cmd_draw_indirect(command, at.buffer, at.offset, 1, stride),
        };
        draw(plain);
        building.bind_graphics(twin, (strides, looped));
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, twin);
        if discards {
            device.cmd_set_rasterizer_discard_enable(command, true);
        }
        draw(words);
    }
    building.keep_either(either);
    Ok(())
}

/// Records the line width `width` where the command buffer holds another or none.
///
/// # Safety
///
/// `command` records, and is `building`'s current one; the pipeline bound takes the width as dynamic
/// state, and `width` lies in the device's `lineWidthRange`.
#[cold]
#[inline(never)]
unsafe fn record_line_width(
    core: &Core,
    building: &mut Building,
    command: vk::CommandBuffer,
    width: f32,
) {
    if building.dynamic().line_width_needed(width) {
        // SAFETY: by the caller.
        unsafe { core.device.cmd_set_line_width(command, width) };
    }
}

/// The words of a draw's indirect command, and how many it has.
type Stated = ([u32; 5], usize);

/// The word of a `VkDrawIndirectCommand` and of a `VkDrawIndexedIndirectCommand` that counts its
/// instances.
const INSTANCES: usize = 1;

impl<'a> Call<'a> {
    /// The index buffers a draw of patches reads, direct or indirect; none for any other call, an
    /// execution of an indirect command buffer's patch draws, which carry their own, among them.
    fn patches(self) -> Option<PatchReads<'a>> {
        match self {
            Call::Patches { reads, .. } => Some(reads),
            Call::Indirect { patches, .. } => patches,
            _ => None,
        }
    }

    /// The indirect command of a draw that states its counts, drawing `instances`, a count and a
    /// base, and how many words it is: `VkDrawIndexedIndirectCommand`'s 5 for an indexed draw,
    /// `VkDrawIndirectCommand`'s 4 for one of vertices or patches. None for a draw whose counts lie
    /// in a buffer, an execution of an indirect command buffer's commands and a mesh draw, and for a
    /// draw of patches in more than one instance: KosmicKrisp (Mesa 26.3.1) runs patches of an
    /// indirect one's later instances on an earlier one's control points, and a direct one right.
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn stated(self, [instances, base]: [u32; 2]) -> Option<Stated> {
        match self {
            Call::Direct {
                vertex_start,
                vertex_count,
            } => Some(([vertex_count, instances, vertex_start, base, 0], 4)),
            Call::Indexed {
                index_count,
                base_vertex,
                ..
            } => Some(([index_count, instances, 0, base_vertex as u32, base], 5)),
            Call::Patches {
                patch_start,
                patch_count,
                ..
            } if instances <= 1 => Some(([patch_count, instances, patch_start, base, 0], 4)),
            Call::Patches { .. }
            | Call::Indirect { .. }
            | Call::Commands { .. }
            | Call::Mesh(..)
            | Call::MeshCommand(_) => None,
        }
    }
}

/// The bytes of a draw's indirect arguments: `VkDrawIndexedIndirectCommand`'s 20 for an indexed
/// draw, `VkDrawIndirectCommand`'s 16 for another.
fn indirect_bytes(indexed: bool) -> u64 {
    match indexed {
        true => 20,
        false => 16,
    }
}

/// A render encoder's `use_resource` and `use_heap` declarations.
#[derive(Default)]
struct Declarations {
    all: DeclaredResources,
    /// The heaps' blocks `use_heap` declared, each once.
    heaps: Vec<BlockId>,
    /// A read declaration covers an attachment the pass holds out of its home layout
    /// ([`Pass::held`]): a draw that may read beyond its slots then counts in
    /// [`Metrics::unslotted_attachment_reads`](crate::Metrics::unslotted_attachment_reads).
    /// Settled as a declaration is made and as an attachment moves to the feedback layout, so a
    /// draw tests it alone; once set it holds for the pass, whose declarations and moves last
    /// until its end.
    held: bool,
}

impl Declarations {
    /// Whether a read declaration covers `texture`: a `use_resource` read of it or of a view
    /// that shares its image, or a `use_heap` of the heap its image lies in.
    fn reads(&self, texture: &Texture) -> bool {
        let hazard = texture.hazard_id();
        (self.all.each.iter()).any(|&([id, _], access, ..)| id == hazard && access.reads())
            || (TextureObject::object(texture).heap_block())
                .is_some_and(|b| self.heaps.contains(&b))
    }
}

/// `MTLRenderCommandEncoder`: one dynamic rendering into its pass's attachments, begun at the
/// encoder's first command that needs it, with each attachment's load action, and ended by
/// [`end_encoding`](Self::end_encoding), with each one's store action; its draws record into it.
///
/// It orders itself against every command before and after it with a barrier of its own on each
/// side, as a blit's copy does: it needs no hazard tracking of its own and leaves none for the
/// encoders after it. Its draws take no barrier between them, as Metal orders none: a draw sees
/// what an earlier draw of the encoder wrote after a
/// [`memory_barrier`](Self::memory_barrier).
///
/// Built: a render pipeline state, the vertex and fragment functions' buffers, bytes, textures and
/// sampler states, the stride a vertex buffer's or bytes' bind sets for a vertex layout of
/// `MTLBufferLayoutStrideDynamic` (a fixed-function draw at a stride Vulkan's vertex input does not
/// take is [`DrawKind::VertexStride`]), up to 16 viewports and scissor rectangles, the cull mode,
/// the front-facing winding, the depth clip mode, the triangle fill modes `Fill` and `Lines`, a
/// depth-stencil state's depth and stencil tests, the depth bias and its clamp, the stencil
/// references, the blend color, the line width ([`set_line_width`](Self::set_line_width)), the
/// provoking vertex ([`set_provoking_vertex_mode`](Self::set_provoking_vertex_mode)), the
/// store actions an encoder sets for an attachment whose pass left them unknown, memory barriers,
/// fences, draws of points, lines and triangles, indexed or not, draws of patches with a
/// tessellation factor buffer, through a patch index buffer or not, and of indexed patches, each
/// direct or indirect, executions of an indirect command buffer's indexed triangle draws,
/// `useResource:`, `useHeap:`, and every visibility result mode, of a `Reset` pass and of an
/// `Accumulate` one ([`VisibilityResultType::Accumulate`]). Not built, and so not methods: the
/// store action options setters and tile functions. A draw of what the runtime does not build is
/// [`Gap::Draw`], naming its [`DrawKind`].
///
/// Owned: one thread encodes at a time. Dropping it ends it, as
/// [`end_encoding`](Self::end_encoding) does.
pub struct RenderCommandEncoder {
    command_buffer: CommandBuffer,
    /// The device, borrowed from the recording's own handle in `building` with no count of its
    /// own: every use is while the encoder is open, and so while `building` holds that handle.
    core: Uncounted<Core>,
    /// The program of the command buffer's queue, borrowed as the core is: what the encoder's draws
    /// may reach through a handle (`crate::program`).
    program: Uncounted<Program>,
    /// What the command buffer records, held while the encoder is open.
    building: Option<Box<Building>>,
    /// The checked pass, for its second barrier and to begin its rendering again.
    pass: Loan<Pass>,
    /// The command buffer the pass records into, a secondary while a resolve's stores can wait.
    command: vk::CommandBuffer,
    /// The transient multisample sources may be discarded if the pass ends uninterrupted.
    discard: bool,
    /// The first rendering's draws are recording in a secondary.
    secondary: bool,
    /// The vertex function's argument tables, then the fragment function's, then a mesh state's
    /// object function's and mesh function's ([`crate::render::OBJECT`], [`crate::render::MESH`]).
    tables: Loan<[Tables; TABLES]>,
    /// Whether any table's texture slot holds a texture of `Memoryless` storage
    /// ([`Tables`]'s `memoryless`): a draw tests it alone where none does.
    memoryless: bool,
    /// Whether any table's texture slot holds a texture whose image a draw that samples it moves
    /// from home first ([`Tables`]'s `samples_away`): a draw tests it alone where none does.
    samples_away: bool,
    /// Whether each draw says what it reads as words of buffers and as texels of linear images over
    /// them (`crate::beside`): a driver mixes the two up, and one of those images was bound, or
    /// declared, or an earlier pass's draw read one.
    mixes: bool,
    /// The state a draw draws through, borrowed from what the command buffer keeps
    /// (`crate::kept`): `base`, or its content for the buffers and textures bound
    /// ([`RenderPipelineState::for_draws`]).
    pipeline: Option<Lent<RenderPipelineState>>,
    /// The state set, or its content for the pass ([`set_render_pipeline_state`]), borrowed
    /// likewise.
    ///
    /// [`set_render_pipeline_state`]: Self::set_render_pipeline_state
    base: Option<Lent<RenderPipelineState>>,
    /// The buffer slots `pipeline`'s content holds to 4, as
    /// [`RenderPipelineState::for_draws`] takes them; 0 where it is `base`.
    words: u64,
    /// The texture slots `pipeline`'s content declares as their bound textures' storage aliases,
    /// as [`RenderPipelineState::for_draws`] takes them; none where it is `base`.
    aliases: Aliases,
    /// The 4:2:2 textures `pipeline`'s content decodes, as [`RenderPipelineState::for_draws`]
    /// takes them; none where it is `base`.
    chroma: Chroma,
    /// An extended-range texture is at a slot a function samples or reads, and `pipeline`'s content
    /// maps no border (`Kinds::has_borders`): a sampler bound that reads one asks another content.
    borderless: bool,
    /// Whether a sampler a function samples through at a slot, or a constexpr one, may read a border
    /// (`Handles::borders`), true until it is looked at.
    border: bool,
    /// The twin whose state `pipeline` is ([`RenderPipelineState::folded`]), none where it folds
    /// nothing.
    folded: Fold,
    /// The lengths set for the object function's threadgroup memory arguments, each by its index
    /// (`setObjectThreadgroupMemoryLength:atIndex:`), whatever state is set.
    object_lengths: Vec<(u32, u32)>,
    /// The state set takes threadgroup memory from the encoder, and `pipeline` is not yet its state
    /// for `object_lengths` ([`RenderPipelineState::with_object_memory`]).
    unsized_memory: bool,
    /// The tessellation factor buffer and its offset, borrowed likewise.
    factors: Option<(Lent<Buffer>, u64)>,
    /// The instance stride the tessellation factor buffer was bound with.
    factor_stride: u64,
    /// The tessellation factor scale as a draw pushes it (`tessellation_factor_scale`), 0 where a
    /// state that enables the scale draws no patch: until the encoder sets one, too.
    factor_scale: f32,
    /// The control points of each patch the last patch draw stated, as a draw pushes them
    /// (`count_control_points`): 0 before the first.
    patch_control_points: u32,
    /// The addresses of the patch index buffer and the control-point index buffer the push bytes
    /// hold, each 0 where the last draw had none.
    patch_indices: [u64; 2],
    /// Whether the pipeline state renders into the pass's attachments' formats.
    renders_into: bool,
    /// The last content a set made for the pass failed: the next set of the state that is set
    /// makes it again, where one of the same state does nothing otherwise.
    set_failed: bool,
    /// The viewports set whose depth range reaches past `[0, 1]` (`set_viewport`), bit `i`
    /// viewport `i`, found when they are set.
    past: u16,
    /// The viewports set whose depth range in OpenGL mode, `2 * znear - zfar` to `zfar`, reaches
    /// past `[0, 1]`, as `past`; none in a pass that is not in that mode.
    past_open_gl: u16,
    /// What every draw is refused for while the pipeline state, the viewports and the depth clip
    /// mode are what they are ([`route`](Self::route)), found when any is set, so a draw reads
    /// one field: `AttachmentFormats` where the state does not render into the pass, else
    /// `Viewport` where the viewport asks for a fold and no twin draws it.
    refused: Option<DrawKind>,
    /// The state's twin that draws go through ([`route`](Self::route)), found with `refused`.
    fold: Fold,
    /// The depth-stencil state's tests, Metal's default state's where none is set.
    tests: Tests,
    /// The run of a draw being recorded, of one whose fragment function's stencil output asks
    /// several ([`draw_runs`](Self::draw_runs)); none outside it.
    run: Option<StencilRun>,
    /// The viewports set (`setViewports:count:`), at least one.
    viewports: Several<Viewport>,
    /// Bit `i` for viewport `i` set as one Vulkan takes no form of, which a draw records as
    /// [`mapped`] maps it.
    mapped: u16,
    /// Metal's scissor rectangles cut to Metal's render area (`Pass::area`), per axis
    /// `[first, end)`, at least one.
    scissors: Several<[[u32; 2]; 2]>,
    cull_mode: CullMode,
    winding: Winding,
    /// The front and back stencil references, saturated to 8 bits.
    stencil_reference: [u32; 2],
    blend_color: [f32; 4],
    /// The alpha test reference's 8-bit unorm code (`metal2vulkan::bind::alpha_test_code`),
    /// Metal's 1 until set.
    alpha_test: u32,
    /// The width the device draws the encoder's lines at (`dynamic::line_width`), of the one
    /// `set_line_width` set last; Metal's 1 until set.
    line_width: f32,
    /// The depth clip mode, the triangle fill mode and the provoking vertex set last, Metal's
    /// `Clip`, `Fill` and first vertex until set, and whether the pass sets sample positions of its
    /// own, which each draw's `VkPipeline` takes.
    raster: Raster,
    /// Where the encoder's indexed strips and lists restart, strips at the all-ones index until set.
    restart: PrimitiveRestart,
    /// The depth bias's constant, slope scale and clamp, Metal's `depthBias`, `slopeScale` and
    /// `clamp`.
    depth_bias: [f32; 3],
    /// Whether the last draw recorded an empty scissor, for points it does not rasterize
    /// ([`RenderCommandEncoder::draw_primitives`]).
    hidden: bool,
    /// The topology of the last draw, and its primitive restart, none where it was a mesh state's.
    primitives: (vk::PrimitiveTopology, Option<bool>),
    /// The dynamic state to record before the next draw.
    dirty: u32,
    /// The pass's visibility result buffer, borrowed from what the command buffer keeps
    /// (`crate::kept`).
    visibility: Option<Lent<Buffer>>,
    /// The visibility results' segments, their queries and their sums, of the pass's
    /// `visibilityResultType`.
    results: Results,
    /// A draw since the rendering began wrote memory: a memory barrier ends the rendering.
    wrote: bool,
    /// A draw since the encoder last ordered its draws rendered.
    drew: bool,
    /// A draw of the pass recorded: what the pass cleared may hold more than its clear colour.
    pass_drew: bool,
    /// The encoder is the first to use its segment, and counts no draws: until its first draw
    /// only the pass's attachments were used there ([`needs_render_split`]).
    fresh_pass: bool,
    /// A draw read, through a texture, a surface plane the pass's end writes: that write waits for it.
    planes_read: bool,
    /// A memory barrier over what the pass renders came after a draw: a surface plane the pass's
    /// end writes no longer holds what Metal's texture does
    /// ([`attachment_reads`](Self::attachment_reads)).
    planes_late: bool,
    /// What the pass's load and draws wrote is a later draw's to read: a memory barrier came in the
    /// pass, or the encoder goes on in a rendering an earlier one began (`crate::joined`). A draw
    /// that samples an attachment's other levels then reads the attachment's own too
    /// ([`samples_beside`](Self::samples_beside)).
    contents_ordered: bool,
    /// The aspects of the pass's depth and stencil attachment whose contents Metal leaves undefined
    /// to every draw that writes them: the pass's load wrote the attachment whole, and no memory
    /// barrier came in the pass. A draw then samples the image's other levels and layers beside the
    /// ones it writes ([`samples_depth_beside`](Self::samples_depth_beside)). A pass cut in two
    /// loads what it stored, and keeps them.
    undefined: vk::ImageAspectFlags,
    /// The encoder goes on in a rendering an earlier one drew in (`crate::joined`), and no barrier
    /// has come since: a draw that writes memory ends the rendering for one first, as an earlier
    /// encoder's draws may read what it writes.
    follows: bool,
    /// A memory barrier came after a draw that wrote no memory, with none recorded since: a draw
    /// that writes memory ends the rendering for one first, as the earlier may read what it writes.
    read_before: bool,
    /// The pass's rendering began ([`rendering`](Self::rendering)): at the encoder's first command
    /// that records into it, or at its end where it owes one; until then nothing ends it.
    begun: bool,
    /// The pass's first barrier is still to come ([`flush_away`](Self::flush_away)).
    away_deferred: bool,
    /// An attachment or a resolve texture may be at home still, for that barrier to move
    /// ([`Target::at_home`]): where none is, it walks none.
    leaves: bool,
    /// Why the pass's barriers from here on are of every stage: the state of a draw so far needs them
    /// (`Draws::early`), or an execution, whose commands' stages are not looked at; or the state
    /// that began it began an earlier pass that came to need them (`RenderCompiled::early_after`);
    /// or it has a visibility result buffer, whose results are copied after it.
    early: Option<Early>,
    /// The state its first barrier was recorded for the draw of ([`flush_away`](Self::flush_away)),
    /// borrowed as `pipeline` is.
    began: Option<Lent<RenderPipelineState>>,
    /// A copy back the encoder's work took left the pass's attachments and resolve textures
    /// behind their next write, which marks them written again
    /// ([`written_again`](Self::written_again)).
    took_back: bool,
    /// A memory barrier after draws that wrote no memory, in a pass that moved an image to the
    /// feedback layout, which the next draw that reads an attachment beyond its fragments' own
    /// pixels pays: the rendering ends, one global barrier is recorded and it begins again. A
    /// draw that reads at its fragments' own pixels alone pays its part by region instead
    /// ([`pixel_owed`](Self::pixel_owed)), and leaves it owed.
    owed: bool,
    /// The images the pass moved to the feedback layout or the general one.
    moved: Vec<Moved>,
    /// The images, none of them an attachment of the pass, that its draws moved from home to
    /// sample them, which its second barrier moves home (`crate::away`).
    away: Away,
    /// The images the pass's draws read through their shadows, without the feedback loop.
    shadowed: Vec<Shadowed>,
    /// The texture slots of the draw being recorded that read a shadow: function and slot.
    shadow_slots: Vec<(usize, u32)>,
    /// What the draw being recorded reads in place, without the feedback loop
    /// ([`AttachmentReads`]'s `in_place`).
    in_place: InPlace,
    /// Draws since the pass's last barrier that Metal orders before a later draw's read (a memory
    /// barrier after them, or, but in a pass of the own inputs form, a colour read): the next draw
    /// that reads in place, or through the feedback loop at its fragments' own pixels, records one
    /// by-region barrier inside the rendering first ([`pixel_ordered`](Self::pixel_ordered)). In a
    /// pass of the own inputs form a colour read waits on the draws that wrote its colour alone
    /// ([`unordered`](Self::unordered)).
    pixel_owed: bool,
    /// Whether the pass's first draw may run beside the earlier passes no barrier ordered
    /// ([`behind`](Self::behind)).
    first: First,
    /// What the pass has to do with the earlier passes no barrier ordered. Each texture is noted as
    /// one the pass reads, and asked whether such a pass wrote it, as it is bound
    /// ([`reads_texture`]), so a draw of another state, or of another texture, asks no more than this
    /// ([`reads`](Self::reads)).
    earlier: EarlierSlots,
    /// Where the draws that wrote a colour since the pass's last such barrier may have rendered, in
    /// a pass that moved an image to the feedback layout: a draw that reads through the feedback
    /// loop at its fragments' own pixels, none of them near one of these, records no barrier and
    /// leaves it owed ([`near_drawn`](Self::near_drawn)). At most `shadow::HELD` rectangles, past
    /// them the one that bounds them. They name no colour, so a draw that wrote another
    /// attachment, one over the same bytes too, counts as one that wrote what is read.
    drawn_since: Vec<Area>,
    /// Bit `c` for each Metal colour `c` the rendering's begin cleared in a pass of the own inputs
    /// form, with no barrier since, by region or around the rendering's end: the next draw that reads one of
    /// them in place records that barrier first too.
    cleared: u8,
    /// The pass is of the own inputs form on a device where a read in place waits on a barrier for
    /// what a draw before it wrote (`Core::unordered_writes`): [`unordered`](Self::unordered) is
    /// kept, 0 in every other pass.
    keeps_unordered: bool,
    /// The pass keeps what its draws wrote: `keeps_unordered`, or it moved an image
    /// ([`drawn_since`](Self::drawn_since)). A draw of any other pass tests this alone.
    notes_writes: bool,
    /// Bit `c` for each Metal colour `c` a draw wrote in this rendering, with no barrier since, by
    /// region or around the rendering's end, but, where the device orders reads in place
    /// (`floor::Capabilities::raster_order`), a draw through a pipeline that takes the order's
    /// flag: the next draw that reads one of them in place, where Metal orders it after that draw,
    /// records that barrier first. One that reads another colour records none, and leaves each bit.
    unordered: u8,
    /// Bit `c` for each Metal colour `c` that a draw which wrote no colour read at its fragments'
    /// own pixels and that Metal orders before a later draw's write of it, with no barrier since: the
    /// next draw that writes one of them records one by-region barrier inside the rendering first
    /// ([`writes_ordered`](Self::writes_ordered)).
    read_alone: u8,
    /// The same of a read through a texture, which Metal orders once a memory barrier follows it.
    sampled_alone: u8,
    /// Bit `c` for each Metal colour `c` a draw read through the feedback loop other than at its
    /// fragments' own pixels, whatever it wrote, with no memory barrier since.
    read_beyond: u8,
    /// Such a read is among those `read_alone` holds: the draw that writes one of its colours ends
    /// the rendering for the barrier, as no region of its own orders the read.
    beyond_owed: bool,
    /// The pass's set 3, the input attachments, written at its first draw that reads in place.
    inputs: Option<vk::DescriptorSet>,
    /// Set 3 is bound in the pass's command buffer, and no bind since may have left it unbound.
    inputs_bound: bool,
    /// What a draw of the pipeline state reaches of the bound resources.
    facts: Facts,
    /// The `use_resource` declarations.
    declared: Declarations,
    /// The push bytes of the last draw.
    push: Vec<u8>,
    /// The parameter blocks of the last draw's functions, where their fields spill.
    blocks: [Vec<u8>; TABLES],
    /// The push bytes are those of the bound pipeline state and resources, and of the images the
    /// pass moved and the shadows the last draw read: the next draw pushes them as they are.
    push_filled: bool,
    /// For the device tests' debug builds: a bind moved an ID alone since the last draw
    /// ([`push_id`](Self::push_id)), which the next draw checks.
    #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
    patched: bool,
    /// Buffer slots whose offset changed, or that hold another buffer or copy of bytes in place of
    /// one with the same stride ([`rebind`](Self::rebind)), by stage.
    dirty_offsets: [u32; TABLES],
    /// Whether the last draw left nothing for another of its state and topology to ask, to pay or to
    /// order, and nothing since may have changed that ([`unsettle`](Self::unsettle)): the next looks
    /// at what a call between them may have changed, and records what moved and itself
    /// ([`draw_again`](Self::draw_again)).
    settled: Settled,
    /// The times the segment's command buffer was taken as the encoder began, where what every
    /// command before it reaches is accounted for (`crate::joined::Uses`).
    listed: Option<u64>,
    /// What the encoder drew, as far as its end lists the bytes it read.
    drawn: Drawn,
}

/// What a render encoder drew ([`RenderCommandEncoder::drawn`]).
#[derive(Clone, Copy)]
enum Drawn {
    Nothing,
    /// One draw, of these vertices, not indexed: the first and how many.
    Once([u32; 2]),
    /// More, or another.
    More,
}

impl CommandBuffer {
    /// `renderCommandEncoderWithDescriptor:`: begins `descriptor`'s pass, its first barrier, and
    /// one `vkCmdBeginRendering` at its first command that needs it (the module's docs). The
    /// command buffer keeps each attachment's texture, and the visibility result buffer, until it
    /// retires. A pass that resolves into a texture of `Memoryless` storage runs, and its command
    /// buffer fails with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's does.
    ///
    /// Err: [`Refusal::Committed`];
    /// [`Refusal::EncoderOpen`] while another encoder of the command
    /// buffer is open; [`Refusal::OtherDevice`] for another device's
    /// texture or visibility result buffer; [`Refusal::AttachmentUsage`];
    /// [`Refusal::AttachmentPlace`];
    /// [`Refusal::AttachmentFormat`];
    /// [`Gap::RenderPass`]; [`Error::Vulkan`] where an
    /// attachment's view cannot be made or the command buffer cannot record. A refused
    /// descriptor leaves the command buffer as it was, open for another encoder.
    pub fn render_command_encoder(
        &self,
        descriptor: &RenderPassDescriptor,
    ) -> Result<RenderCommandEncoder, Error> {
        self.encoder(Source::New(descriptor))
    }

    /// An encoder of the pass of `source`, with nothing bound and Metal's defaults set.
    ///
    /// Err: as [`render_command_encoder`](Self::render_command_encoder), the command buffer then
    /// open for another encoder.
    fn encoder(&self, source: Source) -> Result<RenderCommandEncoder, Error> {
        let mut building = self.open_encoder()?;
        // SAFETY: the encoder holds `building`, whose device handle keeps the core, until it ends;
        // nothing uses the borrow after that, and a refused descriptor drops it with no use.
        let core = unsafe { Uncounted::of(building.device.core()) };
        // SAFETY: as above.
        let program = unsafe { Uncounted::of(building.device.program()) };
        let fresh_pass = building.opens_command_buffer();
        let joined = match source {
            Source::New(d) => building.rejoin(d),
            Source::Continued(_) => None,
        };
        // An encoder that goes on in the rendering of the one before it begins nothing: its pass
        // is that one's, checked, moved and marked (`crate::joined`).
        let (pass, opened, joined) = match joined {
            Some(joined) => {
                building.loops().pass();
                building.count(Metric::Passes);
                let listed = building.uses().0.goes_on();
                let OpenPass {
                    pass,
                    command,
                    state,
                } = joined;
                let opened = Opened {
                    command,
                    visibility: None,
                    away_deferred: false,
                    leaves: false,
                    listed,
                };
                (pass, opened, Some(state))
            }
            None => {
                // What earlier passes left in the feedback layout stays there for this one.
                building.end_open_pass();
                building.loops().pass();
                let mut pass = building.gpu_kept().pass.take().unwrap_or_default();
                match begin(&mut building, &core, &source, &mut pass) {
                    Ok(opened) => (pass, opened, None),
                    Err(error) => {
                        building.loops_ended(false);
                        pass.clear();
                        building.gpu_kept().pass = Some(pass);
                        self.close_encoder(building);
                        return Err(error);
                    }
                }
            }
        };
        let Opened {
            command,
            visibility,
            away_deferred,
            leaves,
            listed,
        } = opened;
        let fresh_pass = fresh_pass && visibility.is_none();
        let begun = joined.is_some();
        // A rendering an earlier encoder began holds what that one drew.
        let undefined = match begun {
            true => vk::ImageAspectFlags::empty(),
            false => pass.whole_aspects(),
        };
        let state = joined.unwrap_or_default();
        let (discard, results) = match source {
            Source::New(d) => (
                crate::render_pass::transient_resolve(&pass, d),
                Results::new(d.visibility_result_type == VisibilityResultType::Accumulate),
            ),
            Source::Continued(from) => (false, from.results.continued()),
        };
        let [width, height] = pass.area;
        let keeps_unordered = core.unordered_writes()
            && (pass.objects.as_ref()).is_some_and(|objects| objects.inputs());
        let raster = Raster {
            positions: pass.positions.is_some(),
            clip: DepthClip::of(false, pass.open_gl),
            ..Raster::default()
        };
        let early = state.early;
        let looped = !building.loops().is_empty();
        let mixes = building.looks_beside();
        let tables = Loan::new(building.gpu_kept().tables.take().unwrap_or_default());
        let DrawLists { vertex, push } = building.gpu_kept().draw_lists.take().unwrap_or_default();
        Ok(RenderCommandEncoder {
            command_buffer: self.clone(),
            core,
            program,
            building: Some(building),
            command,
            discard,
            secondary: false,
            tables,
            memoryless: false,
            samples_away: false,
            mixes,
            pipeline: None,
            base: None,
            words: 0,
            aliases: Aliases::default(),
            chroma: Chroma::default(),
            borderless: false,
            border: true,
            folded: Fold::default(),
            object_lengths: Vec::new(),
            unsized_memory: false,
            factors: None,
            factor_stride: 0,
            factor_scale: 0.0,
            patch_control_points: 0,
            patch_indices: [0; 2],
            renders_into: false,
            set_failed: false,
            past: 0,
            // The first viewport's default depths, 0 to 1.
            past_open_gl: u16::from(raster.clip.open_gl()),
            mapped: 0,
            refused: Some(DrawKind::AttachmentFormats),
            fold: Fold::default(),
            tests: Tests::DEFAULT,
            run: None,
            viewports: Several::One(Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(width),
                height: f64::from(height),
                znear: 0.0,
                zfar: 1.0,
            }),
            scissors: Several::One([[0, width], [0, height]]),
            cull_mode: CullMode::None,
            winding: Winding::Clockwise,
            stencil_reference: [0; 2],
            blend_color: [0.0; 4],
            alpha_test: alpha_test_code(1.0),
            line_width: 1.0,
            raster,
            restart: PrimitiveRestart::AllOnes,
            depth_bias: [0.0; 3],
            hidden: false,
            primitives: (vk::PrimitiveTopology::TRIANGLE_LIST, None),
            dirty: ALL,
            visibility,
            results,
            wrote: false,
            drew: state.drew,
            pass_drew: state.pass_drew,
            fresh_pass,
            planes_read: false,
            planes_late: false,
            contents_ordered: begun,
            undefined,
            follows: state.pass_drew,
            read_before: false,
            begun,
            away_deferred,
            leaves,
            early,
            began: state.began,
            took_back: state.took_back,
            owed: false,
            moved: Vec::new(),
            away: Away::default(),
            shadowed: Vec::new(),
            shadow_slots: Vec::new(),
            in_place: InPlace::default(),
            pixel_owed: state.pixel_owed,
            first: First::None,
            earlier: EarlierSlots::of(looped),
            drawn_since: Vec::new(),
            cleared: state.cleared,
            keeps_unordered,
            notes_writes: keeps_unordered,
            unordered: state.unordered,
            read_alone: state.read_alone,
            sampled_alone: 0,
            read_beyond: 0,
            beyond_owed: false,
            inputs: state.inputs,
            inputs_bound: false,
            facts: Facts {
                vertex,
                ..Facts::default()
            },
            declared: Declarations::default(),
            push,
            blocks: Default::default(),
            push_filled: false,
            #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
            patched: false,
            dirty_offsets: [0; TABLES],
            settled: Settled::No,
            listed,
            drawn: Drawn::Nothing,
            pass: Loan::new(pass),
        })
    }
}

/// How the begin of a pass of Vulkan render area `reach` reaches its attachment `t`
/// (`crate::over`): whole where the pass's load writes it whole before anything reads it,
/// `Clear` or `DontCare` over its level, where one in an image of its own over a buffer takes no
/// copy in; else its render area alone.
fn reached(t: &Target, reach: [u32; 2]) -> Reached<'_> {
    let texture = TextureObject::object(&t.texture);
    match t.writes_whole(reach) {
        true => Reached::Whole(texture),
        false => area(texture, reach),
    }
}

/// How a pass of Vulkan render area `reach` reaches `texture`, an attachment or a resolve texture:
/// it writes no texel outside the area.
fn area(texture: &Arc<TextureInner>, [width, height]: [u32; 2]) -> Reached<'_> {
    Reached::Part(texture, [0, 0, width, height])
}

pub(crate) const INLINE_BARRIERS: usize = 12;

/// The image barriers a pass records in one command: up to [`INLINE_BARRIERS`] in place, more in an
/// allocation. Making one writes nothing but its count.
pub(crate) struct InlineBarriers {
    /// The first `len` are made.
    stack: [std::mem::MaybeUninit<vk::ImageMemoryBarrier2<'static>>; INLINE_BARRIERS],
    len: usize,
    pub(crate) spilled: Option<Vec<vk::ImageMemoryBarrier2<'static>>>,
}

impl InlineBarriers {
    pub(crate) fn new() -> Self {
        Self {
            stack: [const { std::mem::MaybeUninit::uninit() }; INLINE_BARRIERS],
            len: 0,
            spilled: None,
        }
    }

    pub(crate) fn push(&mut self, item: vk::ImageMemoryBarrier2<'static>) {
        if let Some(vec) = &mut self.spilled {
            vec.push(item);
            return;
        }
        if self.len < INLINE_BARRIERS {
            self.stack[self.len].write(item);
            self.len += 1;
            return;
        }
        let mut vec = Vec::with_capacity(INLINE_BARRIERS * 2);
        vec.extend_from_slice(self.inline());
        vec.push(item);
        self.spilled = Some(vec);
    }

    pub(crate) fn extend(
        &mut self,
        iter: impl IntoIterator<Item = vk::ImageMemoryBarrier2<'static>>,
    ) {
        for item in iter {
            self.push(item);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.spilled.as_ref().map_or(self.len == 0, Vec::is_empty)
    }

    /// Those in place.
    fn inline(&self) -> &[vk::ImageMemoryBarrier2<'static>] {
        // SAFETY: `push` made the first `len`, in order.
        unsafe { self.stack[..self.len].assume_init_ref() }
    }

    pub(crate) fn as_slice(&self) -> &[vk::ImageMemoryBarrier2<'static>] {
        self.spilled.as_deref().unwrap_or(self.inline())
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [vk::ImageMemoryBarrier2<'static>] {
        match &mut self.spilled {
            Some(spilled) => spilled,
            // SAFETY: `push` made the first `len`, in order.
            None => unsafe { self.stack[..self.len].assume_init_mut() },
        }
    }
}

/// What an encoder's making begins ([`begin`]) beside its checked pass: its command buffer, the
/// visibility result buffer borrowed, and the state of the pass's first barrier, the encoder's
/// fields of the same names.
struct Opened {
    command: vk::CommandBuffer,
    visibility: Option<Lent<Buffer>>,
    away_deferred: bool,
    leaves: bool,
    listed: Option<u64>,
}

/// Where the pass of an encoder comes from ([`CommandBuffer::encoder`]).
enum Source<'a> {
    /// A descriptor, checked first.
    New(&'a RenderPassDescriptor),
    /// The pass of an encoder that goes on in this command buffer
    /// ([`RenderCommandEncoder::continue_in`]).
    Continued(&'a RenderCommandEncoder),
}

/// Puts the pass of `source` into `pass`, which holds nothing, and marks what it writes; the
/// visibility result buffer borrowed. The rendering begins later, at the encoder's first command
/// that needs it ([`RenderCommandEncoder::rendering`]), and the pass's first barrier with it
/// ([`RenderCommandEncoder::flush_away`]), but in a pass with stand-ins, a two-plane load or a
/// wider clear, whose own copies and draws are recorded here after it.
fn begin(
    building: &mut Building,
    core: &Arc<Core>,
    source: &Source,
    pass: &mut Pass,
) -> Result<Opened, Error> {
    // The command buffer taken once below, and once more while heap placements take part, reaches
    // nothing but the pass's textures; a taking for anything else leaves what it reached unlisted.
    let takes = 1 + u64::from(building.aliased());
    let expected = match building.opens_command_buffer() {
        true => Some(takes),
        false => building.uses().0.settled().map(|taken| taken + takes),
    };
    // The visibility result buffer is kept as Metal's pass holds it; its writes are the encoder's,
    // at its first mode and its end.
    let visibility = match *source {
        Source::New(descriptor) => {
            pass.check(core, descriptor)?;
            // Make the image of floats before recording commands.
            pass.floats(&building.device)?;
            for (c, slot) in descriptor.color_attachments.iter().zip(&pass.colors) {
                if let (Some(original), Some(t)) = (&c.texture, slot) {
                    if original.hazard_id() != t.texture.hazard_id() {
                        building.keep_texture(original);
                    }
                }
            }
            (descriptor.visibility_result_buffer.as_ref())
                // SAFETY: the encoder holds the borrow, and it ends before its command buffer
                // commits.
                .map(|buffer| unsafe { building.lend_buffer(buffer) })
        }
        Source::Continued(from) => {
            *pass = from.pass.continued(&building.device);
            // SAFETY: as above.
            (from.visibility.as_ref()).map(|buffer| unsafe { building.lend_buffer_object(buffer) })
        }
    };
    // Make the pipelines and parameter blocks before recording commands. A pass may mix 4:4:4 and
    // 4:2:0. Each load reads the planes through their index and each store reads the image through
    // the second element (`crate::pass::YCbCrTarget`).
    let mut planes_in = false;
    let mut wider_clear = false;
    let own = |draw| core.own.ycbcr_draw(core, draw);
    // Each load's and each draw store's block is the element it reads.
    let block = |building: &mut Building, element: u32| building.write_ring(&element.to_le_bytes());
    for t in pass.colors.iter_mut().flatten() {
        let Some(y) = t.ycbcr.as_deref_mut() else {
            continue;
        };
        if y.load {
            y.loaded = own(match y.converted {
                Some(planes) => YCbCrDraw::LoadConverted(planes),
                None if y.halved => YCbCrDraw::LoadRgb84202p,
                None => YCbCrDraw::LoadRgb84442p,
            })?;
            let luma = y.element - crate::floor::TEXTURES;
            y.blocks[0] = block(building, luma)?;
            planes_in = true;
        }
        if y.store {
            match y.converted {
                // The store kernel, its planes' run of level elements, and its block, reserved
                // now and written at the pass's end, which knows the box its draws wrote.
                Some(planes) => {
                    y.stored = core.own.pipeline(core, OwnKernel::YCbCrStore(planes))?;
                    let run = t.texture.ycbcr_store_run()?;
                    let bytes = u64::from(YCbCrStoreBlock::BYTES);
                    y.store_at = Some((run, building.reserve_ring(bytes)?));
                }
                None if y.halved => {
                    y.stored = own(YCbCrDraw::StoreRgb84202pLuma)?;
                    y.chroma_store = Some(own(YCbCrDraw::StoreRgb84202pChroma)?);
                    y.blocks[1] = block(building, y.element)?;
                }
                None => {
                    y.stored = own(YCbCrDraw::StoreRgb84442p)?;
                    y.blocks[1] = block(building, y.element)?;
                }
            }
            wider_clear |= t.load == vk::AttachmentLoadOp::CLEAR && y.reach != pass.reach;
        }
    }
    // The blocks of the draws that resolve behind the rendering (`crate::pass::Behind::Drawn`).
    if pass.resolving {
        for drawn in pass.resolves_mut().filter_map(|r| r.drawn_mut()) {
            let (element, slice) = drawn.element;
            for ((_, block), at) in drawn.layers.iter_mut().zip(slice..) {
                let words = crate::blit::levels::block(element, [0, at], [0; 3], [0; 3]);
                *block = building.write_ring(&words)?;
            }
        }
    }
    // Without the loop, the pass renders through render pass objects (`crate::render_pass`).
    if !core.capabilities.feedback_loop {
        pass.objects = Some(crate::render_pass::begun(
            core,
            pass,
            visibility.is_none(),
            None,
        )?);
    }
    // The attachments, and where the pass resolves the resolve textures, which the pass writes:
    // a pass that resolves nothing walks no resolve.
    let resolves = || {
        pass.resolving
            .then(|| pass.resolves())
            .into_iter()
            .flatten()
    };
    // A two-plane RGB attachment's texture reaches its chroma plane too, whole where the pass
    // writes its image of floats whole (`Overs::before`): the store then writes both planes whole.
    let overs_before = || {
        (pass.targets().map(|t| reached(t, pass.reach)))
            .chain(resolves().map(|r| area(TextureObject::object(&r.texture), pass.reach)))
            .map(|reached| (reached, Access::ReadWrite))
    };
    // Mark attachments and resolves written here. The store draws mark the two-plane
    // RGB targets written as the pass ends (`RenderCommandEncoder::end`).
    let overs_after = || {
        (pass.targets().filter(|t| t.ycbcr.is_none()))
            .map(|t| reached(t, pass.reach))
            .chain(resolves().map(|r| area(TextureObject::object(&r.texture), pass.reach)))
            .map(|reached| (reached, Access::ReadWrite))
    };
    // Each attachment's texture, and its view, which the texture evicts only once no command
    // buffer keeps it. A stencil target that `targets` skips shares the depth target's view.
    // Those written whole are marked first: a two-plane texture's use is its alpha plane's too, a
    // target of its own.
    // Such a texture, of an image of its own over a Managed buffer's device copy, has its entry in
    // the gauge while it lives (`crate::over::ManagedOvers`): where none does, none is looked for.
    let managed = core.counters.live(Gauge::ManagedOvers) > 0;
    if managed {
        for t in pass.targets() {
            if t.ycbcr.is_none() && t.writes_whole(pass.reach) {
                building.cleared_managed(&t.texture);
            }
        }
    }
    // Whether the pass notes a write of one of them below, beside its image's.
    let mut noted = false;
    for t in pass.targets() {
        building.keep_texture(&t.texture);
        building.hold_attachment_view(&t.attachment);
        noted |= t.attachment.noted;
        if let Some(y) = &t.ycbcr {
            noted = true;
            if let Some(floats) = &y.floats {
                building.keep_texture(floats);
            }
            building.keep_texture(&y.chroma);
            for plane in &y.planes {
                building.hold_attachment_view(plane);
            }
        }
    }
    if pass.resolving {
        for r in pass.resolves() {
            building.keep_texture(&r.texture);
            if let Some(ResolveCopy::Planes(into)) = &r.copy {
                building.keep_texture(&into.between);
            }
            building.hold_attachment_view(&r.attachment);
            noted |= r.attachment.noted;
        }
        // A resolve into a texture of `Memoryless` storage: plain Metal fails the command
        // buffer. The pass runs, resolving into the texture's image.
        if pass.resolves().any(|r| r.texture.memoryless()) {
            building.invalid_resource();
        }
    }
    if let Some(objects) = &pass.objects {
        building.keep_render_pass(objects.held());
    }
    // Heap textures it renders into that an alias's write left stale move from undefined first
    // (`crate::alias`), in the pass's own segment, a new one past a signal, whose command buffer
    // begins before any is marked: a begin that fails marks nothing.
    building.open()?;
    if building.aliased() {
        building.current()?;
        building.places(|| attachment_places(pass))?;
    }
    // Of the copies in the begin records, those into an image its load writes whole, counted
    // (`Metrics::over_copies_before_clears`): none, `Reached::Whole` taking none.
    let whole = |image: vk::Image| {
        (pass.targets()).any(|t| {
            let planes = t.ycbcr.as_deref().map_or(&[][..], |y| &y.planes[..]);
            t.writes_whole(pass.reach)
                && (t.attachment.image == image || planes.iter().any(|p| p.image == image))
        })
    };
    if building.copies_over() {
        building.overs_before_pass(overs_before(), whole)?;
    }
    // Set 2, which the load reads, bound before what is owed is paid and before anything is marked
    // or moved: nothing after fails, so the barrier that pays it is recorded.
    if planes_in {
        let command = building.current()?;
        // SAFETY: `command` is the current segment's, recording outside any rendering.
        unsafe { building.bind_planes(core, command, vk::PipelineBindPoint::GRAPHICS) }?;
    }
    // An attachment in place over a Managed buffer's device copy reaches it as a buffer slot does:
    // the copies back of the textures over it go first, and it owes them their copies in. One in
    // an image of its own takes what the command buffer wrote of the buffer, but where its load
    // writes it whole (`crate::over::ManagedOvers`). While no such texture lives, none is looked
    // at.
    if managed {
        let mut sides = over::Sides::default();
        let attached = || {
            let targets = (pass.targets()).map(|t| {
                let whole = t.ycbcr.is_none() && t.writes_whole(pass.reach);
                (&t.texture, whole)
            });
            targets.chain(resolves().map(|r| (&r.texture, false)))
        };
        let planes = |texture| {
            let texture = TextureObject::object(texture);
            [Some(texture), texture.plane_texture()]
                .into_iter()
                .flatten()
        };
        for (texture, whole) in attached() {
            for texture in planes(texture) {
                if let Some(buffer) = texture.managed_in_place() {
                    building.managed_reach(buffer, Access::ReadWrite, &mut sides.backs);
                }
                building.managed_use(texture, whole, &mut sides);
            }
        }
        for buffer in (attached().flat_map(|(texture, _)| planes(texture)))
            .filter_map(TextureObject::managed_in_place)
        {
            building.device_written(buffer);
        }
        building.managed_sides(sides)?;
    }
    let command = building.paying_command()?;
    // The pass's first barrier, recorded below or before its first draw, reaches every command
    // where they may have written any memory.
    if building.unordered().is_memory() {
        building.reached();
    }
    // The attachments and resolve textures the pass writes, marked in the pass's own segment
    // (`crate::over::ManagedOvers`, but for YCbCr planes, marked in `end()` after the store
    // draws). Each in Shared memory, a chroma plane too, is the pass's to write
    // (`crate::coherence`), and the host reads one in place over a Shared buffer in the buffer.
    // One over no buffer and in no Shared memory takes nothing, and a pass of such alone walks none.
    if noted {
        let mut host_reads = false;
        let mut written = |texture: &Texture, managed: bool| {
            if managed {
                building.wrote_texture_managed(texture);
            }
            host_reads |= texture.host_reads();
            building.wrote_texture(texture);
        };
        for t in pass.targets() {
            written(&t.texture, t.ycbcr.is_none());
            if let Some(y) = &t.ycbcr {
                written(&y.chroma, false);
            }
        }
        for r in resolves() {
            written(&r.texture, true);
        }
        if host_reads {
            building.wrote_host();
        }
    }
    match building.copies_over() {
        true => building.overs_attached(overs_after()),
        false => building.overs_untracked(),
    }
    building.count(Metric::Passes);
    // A pass that resolves, or renders through images of the runtime's own, finds each at home.
    let own = |t: &Target| t.ycbcr.is_some() || t.stand_in.is_some();
    if !building.loops().is_empty() && (pass.resolving || pass.targets().any(own)) {
        building.loops_home();
    }
    if !planes_in && !wider_clear && !pass.stands_in {
        let mut leaves = false;
        for t in pass.each_target_mut() {
            // Where an earlier pass left it, in which this one renders it.
            if building.loops().render(t.attachment.image) {
                (t.at_home, t.layout) =
                    (false, vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT);
                continue;
            }
            t.at_home |= t.moves();
            leaves |= t.at_home;
        }
        if pass.resolving {
            for r in pass.resolves_mut() {
                r.at_home |= r.moves();
                leaves |= r.at_home;
            }
        }
        let taken = building.uses().0.taken();
        return Ok(Opened {
            command,
            visibility,
            away_deferred: true,
            leaves,
            listed: expected.filter(|&expected| expected == taken),
        });
    }
    let mut away = InlineBarriers::new();
    away.extend(
        (pass.targets().filter(|t| t.moves())).map(|t| t.barrier(t.attachment.home, t.layout)),
    );
    if pass.resolving {
        away.extend(
            (pass.resolves())
                .filter(|r| r.moves())
                .map(|r| r.barrier(r.from(), r.layout)),
        );
    }
    // Each marked plane's stand-in (`crate::pass::StandIn`) moves from undefined: to the transfer
    // destination layout where the pass loads the plane into it, else to the attachment layout
    // (each the general layout under unified image layouts).
    let into = |s: &StandIn| s.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    // One the piece ahead rendered stays where that left it, and its writes are ordered.
    away.extend(pass.stand_ins().map(|s| {
        let to = match s.copy_in {
            true => into(s),
            false => s.layout,
        };
        let from = match pass.ahead {
            true => s.layout,
            false => vk::ImageLayout::UNDEFINED,
        };
        s.barrier(from, to)
    }));
    let device = &core.device;
    // Each attachment is in its home layout between commands, which the barrier moves to the
    // layout the pass names, also where the pass clears it whole: its load operation says already
    // that no texel is needed, and a move from the undefined layout has a driver set up the image's
    // compression state, which the clear then sets up again.
    building.order(command, away.as_slice(), Metric::PassStartBarriers);
    building.count_by(Metric::HomeMoves, home_moves(away.as_slice()));
    // A stand-in the pass loads takes the plane's render area, after the barrier that ordered
    // the plane's earlier writes before it, and then moves to the attachment layout: a copy Metal
    // does not make.
    let loads: Vec<_> = pass.stand_ins().filter(|s| s.copy_in).collect();
    if !loads.is_empty() {
        for s in &loads {
            // SAFETY: the command buffer records outside any render pass and keeps the plane's
            // texture, which holds the stand-in, until it retires; the plane is in its home
            // layout, general, and the stand-in in the transfer destination layout; the region,
            // the render area, lies in both, which are of one format.
            unsafe {
                device.cmd_copy_image(
                    command,
                    s.plane,
                    vk::ImageLayout::GENERAL,
                    s.image,
                    into(s),
                    &[s.region(pass.reach, true)],
                )
            };
            core.counters.plane_copied(true, s.bytes(pass.reach));
            building.wrote_memory();
        }
        let moves: Vec<_> = (loads.iter())
            .map(|s| s.barrier(into(s), s.layout))
            .collect();
        // SAFETY: as above; each stand-in is in the transfer destination layout.
        unsafe {
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&moves),
            );
        }
        building.count(Metric::OtherBarriers);
        building.count_by(Metric::HomeMoves, home_moves(&moves));
    }
    // A load draws the planes into the image of floats before rendering. If a smaller
    // sibling clips the main rendering, clear the image out to its own store's reach too.
    // Both operations use the device's conversion to half, ordered before the pass.
    if planes_in || wider_clear {
        let written = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(
                vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            )];
        for t in pass.colors.iter().flatten() {
            let Some(y) = t.ycbcr.as_deref() else {
                continue;
            };
            let image = vk::RenderingAttachmentInfo::default()
                .image_view(t.attachment.view)
                .image_layout(t.layout)
                .store_op(vk::AttachmentStoreOp::STORE);
            let (draw, image) = if y.load {
                building.count(Metric::YCbCrLoadDraws);
                (
                    Some((y.loaded, y.blocks[0])),
                    image.load_op(vk::AttachmentLoadOp::DONT_CARE),
                )
            } else if y.store && t.load == vk::AttachmentLoadOp::CLEAR && y.reach != pass.reach {
                (None, image.load_op(t.load).clear_value(t.clear))
            } else {
                continue;
            };
            // SAFETY: the command buffer records outside any rendering and keeps the texture,
            // its planes and the image until it retires. The image is in the layout the pass
            // renders it in, the planes at home, set 2 bound for a load. The reach fits the
            // image and the barrier orders the writes before the main rendering.
            unsafe {
                record_ycbcr_rendering(core, building, command, draw, &[image], y.reach);
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().memory_barriers(&written),
                );
            }
            building.count(Metric::OtherBarriers);
        }
    }
    Ok(Opened {
        command,
        visibility,
        away_deferred: false,
        leaves: false,
        listed: None,
    })
}

/// Whether a draw or a `useHeap:` of `pass`, whose uses of heap placements with links are `uses`,
/// needs the segment to end first ([`Building::needs_alias_split`]). While no two placements of the
/// device met, commands kept no number, and any of them may have used the bytes. Before the pass's
/// first draw in a segment no other encoder used (`first`) there are none but its begin, which
/// reaches heap placements through its attachments alone.
fn needs_render_split(
    building: &mut Building,
    uses: &[(&Arc<alias::Placement>, alias::Use)],
    pass: &Pass,
    first: bool,
) -> bool {
    building.needs_alias_split(uses)
        && (!first || attachment_places(pass).any(|(place, _)| place.is_some()))
}

/// The heap placements `pass` writes: those of its attachments and resolve textures, `None` for one
/// in no heap.
pub(crate) fn attachment_places(
    pass: &Pass,
) -> impl Iterator<Item = (Option<&Arc<alias::Placement>>, Access)> {
    let resolves = pass
        .resolving
        .then(|| pass.resolves())
        .into_iter()
        .flatten();
    pass.targets()
        .map(|t| &t.texture)
        .chain(resolves.map(|r| &r.texture))
        .map(|texture| (TextureObject::object(texture).placement(), Access::Write))
}

/// Notes what a rendering of `pass` that just ended wrote, for the barrier after it
/// ([`Building::order`]): its attachments' and resolve textures' images alone, where nothing else
/// reaches the memory of any and no draw wrote memory (`wrote`); else any memory. A pass that
/// renders in a stand-in or an image of floats, or copies what it resolved, writes the texture
/// itself after its rendering, and one with no attachment has its reads alone to order.
fn rendered(building: &mut Building, pass: &Pass, wrote: bool) {
    let unordered = building.unordered();
    let mut any = false;
    for t in pass.targets() {
        any = true;
        rendered_into(unordered, t);
    }
    let resolves = pass.resolving.then(|| pass.resolves());
    for r in resolves.into_iter().flatten() {
        resolved_into(unordered, r);
    }
    if wrote || !any {
        unordered.memory();
    }
}

/// [`rendered`]'s note of one attachment.
fn rendered_into(unordered: &mut Unordered, t: &Target) {
    let own = t.stand_in.is_none() && t.ycbcr.is_none();
    match t.texture.levels_alone().filter(|_| own) {
        Some(levels) => unordered.image(t.attachment.image, t.range(), levels),
        None => unordered.memory(),
    }
}

/// [`rendered`]'s note of one resolve.
fn resolved_into(unordered: &mut Unordered, r: &Resolve) {
    let own = r.stand_in.is_none() && r.copy.is_none();
    match r.texture.levels_alone().filter(|_| own) {
        Some(levels) => {
            let range = crate::pass::range(&r.attachment);
            unordered.image(r.attachment.image, range, levels);
        }
        None => unordered.memory(),
    }
}

/// Before the end of a rendering the encoder began: the attachment feedback loop's enable set to
/// none where `building`'s command buffer holds the colour aspect
/// ([`Building::loop_ends`]), so each rendering whose draw reads an attachment through the loop
/// records the colour aspect as a change of the enable. Nothing on a device without the loop.
///
/// # Safety
///
/// `command` is `building`'s current command buffer, inside the encoder's rendering, its bound
/// graphics pipeline one of a render content's, which takes the enable as dynamic state.
unsafe fn loop_ends(core: &Core, building: &mut Building, command: vk::CommandBuffer) {
    if let (true, Some(enable)) = (building.loop_ends(), &core.loop_enable) {
        // SAFETY: the caller's contract; the device enabled the enable's feature.
        unsafe {
            (enable.fp().cmd_set_attachment_feedback_loop_enable_ext)(
                command,
                vk::ImageAspectFlags::NONE,
            )
        };
    }
}

/// Renders `attachments` over `[0, extent)`, a clear alone or a fullscreen draw
/// (`metal2vulkan::pipeline::YCbCrDraw`) with its parameter block. The draw leaves the
/// graphics pipeline bound, so the encoder's next draw binds its own, and its vertex strides
/// forgotten.
///
/// # Safety
///
/// `command` records outside any rendering; each attachment is in the layout it names; the
/// elements the block names hold their images in the layouts their views were written with; set
/// 2 is bound where `pipeline` reads it.
pub(crate) unsafe fn record_ycbcr_rendering(
    core: &Core,
    building: &mut Building,
    command: vk::CommandBuffer,
    draw: Option<(vk::Pipeline, u64)>,
    attachments: &[vk::RenderingAttachmentInfo<'_>],
    [width, height]: [u32; 2],
) {
    let device = &core.device;
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let info = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(1)
        .color_attachments(attachments);
    let Some((pipeline, block)) = draw else {
        // SAFETY: as the caller states. The attachment's load clears it.
        unsafe {
            device.cmd_begin_rendering(command, &info);
            device.cmd_end_rendering(command);
        }
        building.wrote_memory();
        return;
    };
    let push = block.to_le_bytes();
    // Its pipeline holds its strides, the attachment feedback loop's enable and the line width
    // static.
    let (bind, first) = building.bind_graphics(pipeline, (false, false));
    building.dynamic().line_width = None;
    // SAFETY: the caller's contract; the pipeline is of the device's layout (set 2's where it
    // reads set 2, which agrees with it up to set 1), its viewport and scissor dynamic.
    unsafe {
        device.cmd_begin_rendering(command, &info);
        // Set 1 at the command buffer's first graphics pipeline, as a draw binds it.
        if first {
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                core.layout,
                1,
                &[core.arrays.set()],
                &[],
            );
        }
        if bind {
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
        building.dynamic().forget();
        device.cmd_set_viewport(command, 0, &[viewport]);
        device.cmd_set_scissor(command, 0, &[area]);
        if building.push_needed(&push) {
            device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
        }
        device.cmd_draw(command, 3, 1, 0, 0);
        device.cmd_end_rendering(command);
    }
    building.wrote_memory();
}

impl RenderCommandEncoder {
    fn building(&mut self) -> &mut Building {
        recording(&mut self.building)
    }

    /// The next draw asks all a draw asks ([`settled`](Self::settled)).
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn unsettle(&mut self, by: Unsettles) {
        // A test leaves each out, and finds a draw that should have asked (`tests::drawn_again`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self.core.stands.leaves_settled(by) {
            return;
        }
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        let _ = by;
        self.settled = Settled::No;
    }

    /// Whether what no binding tells of has a draw refused, count or move more than its slots do:
    /// the draws under a state, viewports and tests the pass refuses, what is declared read out of
    /// its home layout, and a read of the pass's own colour that a draw which wrote none made
    /// before a memory barrier.
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn asks_more(&self) -> bool {
        self.refused.is_some()
            || self.declared.held
            || self.declared.all.samples_away
            || (self.tests.stencil && self.pass.stencil.is_none())
            || self.read_alone != 0
    }

    /// The pipeline state or a binding changed: the next draw finds its facts and fills its push
    /// bytes again.
    fn changed(&mut self) {
        self.facts.held = false;
        self.push_filled = false;
        self.dirty_offsets = [0; TABLES];
    }

    /// `setRenderPipelineState:`. The command buffer keeps the state until it retires.
    ///
    /// A state that names colours past the pass's last colour attachment, its formats up to that
    /// attachment, its depth and stencil formats and its raster sample count all the pass's,
    /// draws through the state of its descriptor without those colours, as plain Metal draws it
    /// (Metal's validation stops it). A state whose fragment function fetches a colour
    /// (`[[color(n)]]`) whose attachment is a 2D array texture draws through its content that
    /// fetches it through an element holding a 2D array view. Either costs one key of the
    /// descriptor and a lookup of the device's contents at the first such call, and that
    /// content's translation where the device holds none; the state keeps the last two such
    /// contents it took, so a later call takes one of them with neither. So is a state whose
    /// fragment function interpolates at a sample, in a pass that sets its sample positions
    /// ([`RenderPassDescriptor::sample_positions`](crate::RenderPassDescriptor::sample_positions)).
    /// A state that renders into the pass and does neither takes none of it.
    ///
    /// A state whose rasterization is disabled draws in any pass, as Metal draws it: where
    /// its formats or its raster sample count are not the pass's, through its content of the pass's
    /// own, found and made as those are.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's state; the error of making that content
    /// (as `new_render_pipeline_state`), whose draws the encoder then refuses: as
    /// `DrawKind::AttachmentFormats` where the state lacked colours, else as
    /// `DrawKind::FetchedAttachment` where they fetch a 2D array attachment or a 3D one, or as
    /// `DrawKind::SamplePositions` where they interpolate at a sample of a pass that sets its
    /// sample positions. The state set again tries to make it again.
    pub fn set_render_pipeline_state(&mut self, state: &RenderPipelineState) -> Result<(), Error> {
        if !state.is_of(self.building().device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if self.base.as_ref().is_some_and(|set| set.is(state))
            && !std::mem::take(&mut self.set_failed)
        {
            return Ok(());
        }
        (self.command_buffer).bound(state.inner.tag.load(Relaxed), true);
        let compiled = &state.inner.compiled;
        self.renders_into = compiled.renders_into(&self.pass);
        let lacked = match self.renders_into {
            true => Some(0),
            false if state.draws_unrasterized() => return self.set_unrasterized(state),
            false => compiled.lacked_past(&self.pass),
        };
        let layered = compiled.layered_fetches(&self.pass, |color, target| {
            self.fetches_in_place(&compiled.draws, color, target)
        });
        let placed = self.raster.positions && state.reads_placed_samples();
        let own = |&lacked: &u8| lacked != 0 || layered != Layered::NONE || placed;
        let Some(lacked) = lacked.filter(own) else {
            // SAFETY: the encoder holds the borrow, and it ends before its command buffer commits.
            let lent = unsafe { self.building().lend_render_pipeline(state) };
            self.set_base(lent);
            return Ok(());
        };
        let (drawn, failed) = match state.for_pass((lacked, layered, placed), &self.pass) {
            Ok(made) => (made, None),
            Err(error) => (state.clone(), Some(error)),
        };
        // Where that content failed, the state itself renders into the pass only where it lacked
        // no colour.
        self.renders_into = failed.is_none() || lacked == 0;
        self.set_failed = failed.is_some();
        // SAFETY: as above.
        let lent = unsafe { self.building().lend_render_pipeline(&drawn) };
        self.set_base(lent);
        failed.map_or(Ok(()), Err)
    }

    /// Sets `state`, whose rasterization is disabled and which does not render into the pass, as
    /// the state it draws through there ([`RenderPipelineState::unrasterized`]); where that has no
    /// content, `state` itself, whose draws are refused.
    ///
    /// Err: that content's.
    #[cold]
    #[inline(never)]
    fn set_unrasterized(&mut self, state: &RenderPipelineState) -> Result<(), Error> {
        let made = state.unrasterized(&self.pass);
        self.renders_into = made.is_ok();
        self.set_failed = made.is_err();
        // SAFETY: the encoder holds the borrow, and it ends before its command buffer commits.
        let lent = unsafe {
            self.building()
                .lend_render_pipeline(made.as_ref().unwrap_or(state))
        };
        self.set_base(lent);
        made.map(drop)
    }

    /// The encoder's later draws take `raster`: another than the last draw's finds their pipeline
    /// again.
    fn set_raster(&mut self, raster: Raster) {
        if self.raster != raster {
            self.raster = raster;
            self.building().last_draw.pipeline = None;
        }
    }

    /// `state` drawn through, its draws' buffers to be looked at again.
    fn set_base(&mut self, state: Lent<RenderPipelineState>) {
        let extended = state.extended();
        self.unsized_memory = state.inner.compiled.object_memory.is_some();
        let order = |of: &Option<Lent<RenderPipelineState>>| {
            (of.as_ref()).map_or(BlendColorOrder::Metal, |of| {
                of.inner.compiled.draws.blend_color_order
            })
        };
        let before = order(&self.pipeline);
        self.pipeline = Some(state.clone());
        if order(&self.pipeline) != before {
            self.dirty |= BLEND;
        }
        self.building().last_draw.pipeline = None;
        self.base = Some(state);
        self.words = 0;
        self.aliases = Aliases::default();
        self.chroma = Chroma::own(extended);
        self.borderless = false;
        self.border = true;
        self.folded = Fold::default();
        self.route_draws();
        self.changed();
    }

    /// What every draw is refused for under the pipeline state, the viewports set and the depth
    /// clip mode ([`refused`](Self::refused)), and the state's twin that draws go through
    /// ([`fold`](Self::fold)): [`DrawKind::AttachmentFormats`] where the state does not render
    /// into the pass's formats. Else, where a viewport the draws reach (the first, or any set for
    /// a vertex function that writes `[[viewport_array_index]]`) has a depth range past `[0, 1]`
    /// ([`set_viewport`](Self::set_viewport)) and the pass has a depth attachment or the fragment
    /// function may read `[[position]]`'s z or w, where that range shows, the twin that folds the
    /// range; and where one is a viewport Vulkan takes no form of, the twin that folds its map.
    /// A vertex function that writes `[[viewport_array_index]]` folds those of the viewport it
    /// selects. [`DrawKind::Viewport`] for a mesh state, which has no vertex function to fold, or
    /// under the `Clamp` mode for a range all of which lies past `[0, 1]` that a fragment function
    /// may read, as [`depth_fold`] says. The
    /// contents a state draws through (`bind_content`) share its functions' interfaces,
    /// so the state set answers for them.
    fn route(&self) -> (Option<DrawKind>, Fold) {
        let none = Fold::default();
        if !self.renders_into {
            return (Some(DrawKind::AttachmentFormats), none);
        }
        let Some(compiled) = self.base.as_ref().map(|state| &state.inner.compiled) else {
            return (None, none);
        };
        let depth = self.depth_shows(self.past);
        let maps = compiled.reaches(self.mapped);
        // What the buffers bound ask is found with the content (`bind_content`).
        let fold = Fold::new(depth, maps, false);
        if !fold.any() {
            return (None, none);
        }
        // A mesh state's twin would fold the viewport in its mesh function, which nothing builds.
        let mesh = compiled.mesh.is_some();
        // The viewports a draw reaches: each the encoder set where the vertex function selects one.
        let reached = match compiled.draws.selects_viewport {
            true => &self.viewports[..],
            false => &self.viewports[..1],
        };
        let one_depth = |v: &Viewport| {
            let [low, high] = depth_fold(v, true).1.map(f64::from);
            low == high && [v.znear, v.zfar] != [low; 2]
        };
        let lost = depth
            && self.raster.clip.clamps()
            && compiled.reads_position_depth()
            && reached.iter().any(one_depth);
        match lost || mesh {
            true => (Some(DrawKind::Viewport), none),
            false => (None, fold),
        }
    }

    /// Whether the pipeline state's draws reach one of `viewports`, bit `i` viewport `i`, and show
    /// the depth it gives them, in the pass's depth attachment or to a fragment function that may
    /// read `[[position]]`'s z or w.
    fn depth_shows(&self, viewports: u16) -> bool {
        (self.base.as_ref().map(|state| &state.inner.compiled)).is_some_and(|compiled| {
            compiled.reaches(viewports)
                && (self.pass.depth.is_some() || compiled.reads_position_depth())
        })
    }

    /// In a pass in OpenGL mode: its draws take that mode's clip volume but where a depth range of
    /// it Vulkan takes no form of shows, where they draw as in any other pass. Found where the
    /// viewports are set, and, while one's range is such a one, with the draws' route.
    #[cold]
    fn clip_open_gl(&mut self) {
        let open_gl = !self.depth_shows(self.past_open_gl);
        if open_gl != self.raster.clip.open_gl() {
            self.dirty |= VIEWPORT;
            self.set_raster(Raster {
                clip: DepthClip::of(self.raster.clip.clamps(), open_gl),
                ..self.raster
            });
        }
    }

    /// The pipeline state, the viewports or the depth clip mode changed: finds what every draw is
    /// refused for and which twin draws go through ([`route`](Self::route)), the next draw binding
    /// its content again where the latter changed.
    ///
    /// In a pass in OpenGL mode it finds as well whether they take that mode's clip volume
    /// ([`clip_open_gl`](Self::clip_open_gl)).
    fn route_draws(&mut self) {
        // Viewports within Vulkan's bounds and depths ask for nothing.
        let plain = self.renders_into && self.mapped | self.past | self.past_open_gl == 0;
        let (refused, fold) = match plain {
            true => (None, Fold::default()),
            false => {
                if self.past_open_gl != 0 {
                    self.clip_open_gl();
                }
                self.route()
            }
        };
        self.refused = refused;
        if fold != self.fold {
            self.fold = fold;
            self.dirty |= VIEWPORT;
            self.changed();
        }
    }

    /// The state the `BGR10_XR_sRGB` textures bound at `chroma`'s slots of each function are sampled
    /// under (`LoweringInputs::xr_srgb_state`).
    fn xr_srgb_states(&self, chroma: Chroma) -> [XrSrgbState; 2] {
        std::array::from_fn(|table| {
            let slots = chroma.srgb(table);
            let (Some(tables), Some(base)) = (self.tables.get(table), &self.base) else {
                return XrSrgbState::default();
            };
            crate::kernel_map::xr_srgb_state(
                slots,
                |slot| tables.texture(slot),
                (base.inner.compiled.draws.fields.iter()).filter_map(
                    |&(_, at, value)| match value {
                        FieldValue::SamplerId(slot) if at == table => {
                            Some(tables.samplers.get(slot as usize).and_then(Option::as_ref))
                        }
                        _ => None,
                    },
                ),
                !base.inner.compiled.constexprs.is_empty(),
            )
        })
    }

    /// Whether the sampler bound at slot `index` of stage `table` reads a border.
    fn samples_a_border(&self, table: usize, index: u32) -> bool {
        (self.tables[table].samplers.get(index as usize))
            .and_then(Option::as_ref)
            .is_some_and(|sampler| sampler.reads_border())
    }

    /// Whether a function of `state` may sample a border: a sampler bound at a slot it samples
    /// through reads one, or a constexpr sampler of its own does.
    fn reads_a_border(&self, state: &RenderPipelineState) -> bool {
        let compiled = &state.inner.compiled;
        let bound = compiled.draws.fields.iter().any(|&(_, at, value)| {
            matches!(value, FieldValue::SamplerId(slot) if self.samples_a_border(at, slot))
        });
        let profile = self.core.translator.profile();
        bound || crate::sampler::constexprs_read_a_border(profile, &compiled.constexprs)
    }

    /// Where the buffers and textures bound change what a draw draws through: `base`, or the
    /// state's content for them ([`RenderPipelineState::for_draws`]), one of the last two the
    /// state took, else found in the device's map of contents or made now: where a buffer argument of a function the state lowers whose
    /// alignment is 8 or 16 is bound at a multiple of 4 below it, one that holds those slots to
    /// what their accesses need, which plain Metal draws, each element at its own address; and
    /// where a texture slot such a function writes, or reads through `access::read_write`, holds
    /// a texture written through its storage alias ([`TextureObject::alias`]), one that declares
    /// the slot as the alias and converts there, as Metal stores a write to the texture's format.
    /// A bind off a multiple of 4 is left to the draw's checks, which refuse it, and so is such a
    /// texture at a slot of a function the consumer compiled.
    /// An execution whose commands bind their own buffer slots (`binds`) holds none of the
    /// encoder's to 4; its textures are the encoder's. Where the depth range shows
    /// ([`fold`](Self::fold)), or a bind set a stride Vulkan's vertex input does not fetch at, the
    /// draw goes through that content's twin for it ([`RenderPipelineState::folded`]). A mesh state
    /// whose object function takes threadgroup memory draws through its state for the lengths set
    /// ([`RenderPipelineState::with_object_memory`]).
    ///
    /// Err: as [`RenderPipelineState::for_draws`], [`RenderPipelineState::folded`] and
    /// [`RenderPipelineState::with_object_memory`].
    fn bind_content(&mut self, binds: bool) -> Result<(), Error> {
        let Some(base) = self.base.clone() else {
            return Ok(());
        };
        let lowered = base.lowered_stages();
        let draws = &base.inner.compiled.draws;
        // The texture slots bound to a 4:2:2 texture, to one held in two planes or to one of
        // `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, and whether a function may reach one of them or a padded 10-bit plane
        // through a handle while one lives in its queue's program: only a content
        // lowered for them reads its texels as Metal's, which a function the consumer compiled, or
        // a mesh state's, has none of.
        let compiled_function = || {
            Error::Unsupported(Gap::ChromaPairsUse {
                cause: ChromaPairsGap::CompiledFunction,
            })
        };
        let unplaned = || {
            Error::Unsupported(Gap::TwoPlaneUse {
                cause: TwoPlaneGap::CompiledFunction,
            })
        };
        // And whether the content maps an extended-range texture's codes: the state's own does, or
        // a slot it reads as `float` is bound to one, or it may reach one through a handle while
        // one lives. A function the consumer compiled holds the map.
        let mut extended = base.extended();
        let mut chroma = Chroma::default();
        let (mut srgb, mut srgb_planes) = (false, false);
        // And whether one a function samples or reads is of an extended-range format, whose border
        // the content maps where a sampler reads one.
        let mut codes = false;
        let odd = odd_slots(draws, &self.tables);
        for (table, slot, _) in odd.clone() {
            let Some(t) = self.tables[table].texture(slot) else {
                continue;
            };
            srgb_planes |= t.srgb_planes();
            if t.chroma_pairs() {
                match (lowered[table], chroma.slots.get_mut(table)) {
                    (true, Some(slots)) => *slots |= 1 << slot,
                    _ => return Err(compiled_function()),
                }
            }
            if t.two_plane() {
                match (lowered[table], chroma.planes.get_mut(table)) {
                    (true, Some(planes)) => *planes |= 1 << slot,
                    _ => return Err(unplaned()),
                }
            }
            let reads = lowered[table] && draws.extended_slots[table] >> slot & 1 == 1;
            extended |= reads && t.codes();
            codes |= reads && t.blends_codes();
            if t.xr_srgb() {
                let slots = (chroma.slots.get_mut(table)).zip(chroma.planes.get_mut(table));
                match (lowered[table], slots) {
                    (true, Some((slots, planes))) => {
                        *slots |= 1 << slot;
                        *planes |= 1 << slot;
                        srgb = true;
                    }
                    _ => {
                        return Err(crate::texture::undecoded_xr_srgb(Some(
                            t.descriptor().pixel_format,
                        )))
                    }
                }
            }
        }
        // Asked where such a texture is at a slot, and of a state that may reach past its slots
        // while one that asks lives: every other draws through what its slots ask, and no sampler
        // asks it for a border.
        let live = (&**self.program, self.declared.all.alias_write.is_some());
        let past = base.inner.compiled.past_slots && Kinds::asked(live.0, live.1);
        let reached = match codes || past {
            true => {
                let reads = || self.reads_a_border(&base);
                let (kinds, border) = draws.through_handles().kinds(live, codes, reads);
                self.borderless = codes && !kinds.has_borders();
                self.border = border;
                kinds
            }
            false => {
                (self.borderless, self.border) = (false, true);
                Kinds::default()
            }
        };
        chroma.kinds = match srgb {
            true => reached.sampled(self.xr_srgb_states(chroma)),
            false => reached,
        };
        extended |= reached.maps();
        chroma.kinds = chroma.kinds.extended(extended).srgb_planes(srgb_planes);
        if reached != Kinds::default() && !base.lowers_every_stage() {
            if reached.pairs() {
                return Err(compiled_function());
            }
            if reached.planes() {
                return Err(unplaned());
            }
            if reached.srgb() {
                return Err(crate::texture::undecoded_xr_srgb(None));
            }
            let padded = || live_padded_plane(&self.program);
            if let Some(pixel_format) = reached.padded().then(padded).flatten() {
                return Err(crate::texture::unconverted(pixel_format));
            }
            if let (true, Some(gap)) = (reached.aliased(), self.declared.all.alias_write) {
                return Err(gap.refused(None));
            }
            if reached.has_texels() && !base.lowers_every_swizzle() {
                return Err(crate::texture::unswizzled(None));
            }
        }
        // The texture slots a function the runtime lowers writes, or reads as storage, that are
        // bound to a texture written through its storage alias, which the content declares as
        // the alias, or read as storage and swizzled, whose swizzle the content applies; a function
        // the consumer compiled is refused such a slot (`Facts::find`).
        let mut aliases = Aliases::default();
        for (table, slot, access) in odd {
            let read = draws.storage_reads.contains(&(table, slot));
            let stored = access.writes() || read;
            let Some(texture) = self.tables[table].texture(slot) else {
                continue;
            };
            if stored {
                let form = SlotForm {
                    slot,
                    alias: (texture.alias())
                        .or(texture.read_form().filter(|_| read))
                        .map(|alias| alias.form),
                    swizzle: texture.storage_swizzle().filter(|_| read),
                };
                let any = form.alias.is_some() || form.swizzle.is_some();
                if let (true, true, Some(slots)) =
                    (any, lowered[table], aliases.slots.get_mut(table))
                {
                    slots.push(form);
                }
            } else if let Some(codes) = texture.sampled_codes() {
                // No content samples such a plane through a bicubic filter.
                if draws.bicubic.contains(&(table, slot)) {
                    check_bicubic(slot, texture)?;
                }
                // A sampled photo plane also needs a shader specialized for its codes.
                match (lowered[table], aliases.slots.get_mut(table)) {
                    (true, Some(slots)) => slots.push(SlotForm {
                        slot,
                        alias: Some(codes),
                        swizzle: None,
                    }),
                    _ => return Err(texture.conversion_gap()),
                }
            } else if texture.texel_swizzle().is_some() && !draws.texel_swizzles[table] {
                // Nor does a buffer view map a swizzle: the content looks it up.
                match base.lowers_for_swizzles()[table] {
                    true => chroma.kinds = chroma.kinds.texels(true),
                    false => return Err(crate::texture::unswizzled(Some(slot))),
                }
            }
        }
        let mut words = 0;
        let slots = &draws.addresses.slots;
        for &(table, slot, mask) in (!binds).then_some(slots).into_iter().flatten() {
            if let Some(Bound::Buffer { buffer, offset, .. }) =
                self.tables[table].buffers.get(slot as usize)
            {
                let at = buffer.gpu_address().wrapping_add(*offset);
                // A table whose function is not lowered again, a mesh state's object and mesh
                // tables among them, holds no slot to 4: the draw's own check refuses the bind.
                if lowered[table] && mask > 3 && at & mask != 0 && at & 3 == 0 {
                    words |= 1 << (32 * table as u32 + slot);
                }
            }
        }
        // A stride a bind set that Vulkan's vertex input does not fetch at: the shader fetches.
        let most = self.core.limits.max_vertex_stride;
        let pulled = draws.strides
            && (draws.bindings.iter()).any(|binding| {
                let bound = self.tables[VERTEX].stride(binding.index);
                !binding.stride.fetches(bound, most)
            });
        let fold = Fold::new(self.fold.depth(), self.fold.viewport(), pulled);
        // Alone with what a handle reaches, a content the state holds already may serve: the one
        // made for the same, or one for more.
        let alone = words == 0 && base.inner.compiled.past_slots && !aliases.any();
        let asked = alone.then(|| base.asked_for(chroma)).flatten();
        if alone && asked.is_none() {
            if let Some(held) = base.serving(chroma).filter(|&held| held != chroma) {
                chroma = held;
                self.building().count(Metric::KeptAskingRuns);
            }
        }
        // Nearly every content is made for no alias, and their lists cost more to compare.
        let aliased = aliases.any() || self.aliases.any();
        if (words, chroma, fold) == (self.words, self.chroma, self.folded)
            && (!aliased || aliases == self.aliases)
            && !self.unsized_memory
        {
            return Ok(());
        }
        let other = chroma != Chroma::own(base.extended());
        let drawn = match (asked, words, aliases.any(), other) {
            // SAFETY: the encoder holds the borrow, and it ends before its command buffer commits.
            (Some(state), ..) => unsafe { self.building().lend_render_pipeline(state) },
            (None, 0, false, false) => base,
            _ => {
                let made = base.for_draws((words, &aliases, chroma))?;
                // SAFETY: as above.
                unsafe { self.building().lend_render_pipeline(&made) }
            }
        };
        let drawn = match fold.any() {
            false => drawn,
            true => {
                let folded = drawn.folded(fold)?;
                // SAFETY: as above.
                unsafe { self.building().lend_render_pipeline(&folded) }
            }
        };
        // An object function's threadgroup memory: the state for the lengths set.
        let drawn = match drawn.inner.compiled.object_memory {
            None => drawn,
            Some(_) => {
                let sized = drawn.with_object_memory(&self.object_lengths)?;
                // SAFETY: as above.
                unsafe { self.building().lend_render_pipeline(&sized) }
            }
        };
        self.unsized_memory = false;
        self.pipeline = Some(drawn);
        self.building().last_draw.pipeline = None;
        self.words = words;
        self.aliases = aliases;
        self.chroma = chroma;
        self.folded = fold;
        self.push_filled = false;
        Ok(())
    }

    /// `setVertexBuffer:offset:atIndex:` (`setVertexBuffers:offsets:withRange:` is a loop of it).
    /// `None` unbinds the slot. The slot serves the vertex function's buffer argument of its index
    /// and the vertex descriptor's layout of its index alike. The command buffer keeps the buffer,
    /// and so its block, until it retires. A layout of `MTLBufferLayoutStrideDynamic` at the slot
    /// reads a stride of 0 after it, as an M3 Max reads one (the conformance suite's
    /// `vertex-stride-plain-binds` case).
    ///
    /// Err: [`Refusal::BufferIndex`] for an index of 31 or more; [`Refusal::OtherDevice`] for
    /// another device's buffer.
    pub fn set_vertex_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer(VERTEX, buffer, offset, 0, index)
    }

    /// `setVertexBuffer:offset:attributeStride:atIndex:`
    /// (`setVertexBuffers:offsets:attributeStrides:withRange:` is a loop of it): `buffer` bound as
    /// [`set_vertex_buffer`](Self::set_vertex_buffer) binds it, with `stride`, at which the vertex
    /// descriptor's layout of `MTLBufferLayoutStrideDynamic` whose buffer index is `index` fetches
    /// its elements at each later draw. A layout of a stride of its own fetches at that stride
    /// whatever the bind's, as an M3 Max fetches it (the conformance suite's `vertex-stride-*`
    /// cases, recorded with Metal's API validation off: the validation layer stops a draw after
    /// this call on such a layout, and one at `MTLAttributeStrideStatic` on a layout of
    /// `MTLBufferLayoutStrideDynamic`, and the runtime draws both as plain Metal does).
    ///
    /// A state made for indirect command buffers fetches its attributes in its shader, at the
    /// stride's low 32 bits: every stride reads as Metal reads it, `MTLAttributeStrideStatic`
    /// (`u64::MAX`) the element at the bind offset and zeros past it. Any other state fetches
    /// through fixed-function vertex input, which takes the stride as its binding's, and a draw at
    /// a stride past the device's `maxVertexInputBindingStride` (`MTLAttributeStrideStatic` among
    /// them), not a multiple of the alignment the layout's attribute formats take, or nonzero and
    /// below the end of the layout's last attribute fetches in the shader too, through a content
    /// made at the first such draw ([`Metrics::pulled_twins`](crate::Metrics::pulled_twins)). A
    /// state whose vertex function the consumer compiled has none: such a draw is [`Gap::Draw`] of
    /// [`DrawKind::VertexStride`].
    ///
    /// Err: as [`set_vertex_buffer`](Self::set_vertex_buffer).
    pub fn set_vertex_buffer_with_attribute_stride(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer(VERTEX, buffer, offset, stride, index)
    }

    /// `setFragmentBuffer:offset:atIndex:` (`setFragmentBuffers:offsets:withRange:` is a loop of
    /// it), as [`set_vertex_buffer`](Self::set_vertex_buffer) for the fragment function.
    ///
    /// Err: as [`set_vertex_buffer`](Self::set_vertex_buffer).
    pub fn set_fragment_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer(FRAGMENT, buffer, offset, 0, index)
    }

    /// Binds `buffer` at `offset` with `stride` at slot `index` of `table`
    /// ([`set_vertex_buffer_with_attribute_stride`](Self::set_vertex_buffer_with_attribute_stride)).
    fn set_buffer(
        &mut self,
        table: usize,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        let slot = slot(index)?;
        let bound = match buffer {
            Some(buffer) => {
                if matches!(&self.tables[table].buffers[slot], Bound::Buffer { buffer: held, .. }
                    if held.address() == buffer.address())
                {
                    self.move_buffer(table, slot, offset, stride);
                    return Ok(());
                }
                let building = self.building();
                if !buffer.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                Bound::Buffer {
                    // SAFETY: the encoder's table holds the borrow, and it ends before its command
                    // buffer commits.
                    buffer: unsafe { building.lend_buffer(buffer) },
                    offset,
                    stride,
                }
            }
            None => Bound::Empty,
        };
        self.rebind(table, slot, bound);
        Ok(())
    }

    /// Moves the buffer bound at slot `slot` of `table` to `offset`, with `stride`. Returns
    /// whether one is bound there.
    fn move_buffer(&mut self, table: usize, slot: usize, offset: u64, stride: u64) -> bool {
        let Bound::Buffer {
            offset: bound,
            stride: kept,
            ..
        } = &mut self.tables[table].buffers[slot]
        else {
            return false;
        };
        update_offset(bound, offset, &mut self.dirty_offsets[table], slot);
        // Another stride changes what a draw binds and pushes for the slot.
        if *kept != stride {
            *kept = stride;
            self.changed();
        }
        true
    }

    /// Forgets that a draw owed no copy ([`Facts::apart`]) where `buffer`, bound since, owes one: of
    /// a buffer's bytes, only an image ahead of them does (`Overs::before`).
    #[inline(never)]
    fn bound_apart(&mut self, buffer: &Arc<BufferInner>) {
        let read = (Reached::Buffer(buffer.span()), Access::Read);
        let building = recording(&mut self.building);
        if !building.overs_stand(std::iter::once(read), Outside::Nothing) {
            self.facts.apart = None;
        }
    }

    /// Binds `bound` at buffer slot `slot` of `table`. In place of another buffer or copy of bytes
    /// bound with the same stride, it changes what the slot's address, bounds and vertex range
    /// are, which the next draw patches as it patches a moved offset, and whether a buffer the
    /// draw reaches has a device copy. A slot that was empty, or is now, and another stride change
    /// what a draw reads beside those. An empty slot emptied changes nothing.
    fn rebind(&mut self, table: usize, slot: usize, bound: Bound) {
        let stride = |bound: &Bound| match bound {
            Bound::Buffer { stride, .. } | Bound::Bytes(_, _, stride) => Some(*stride),
            Bound::Empty => None,
        };
        let held = &self.tables[table].buffers[slot];
        if matches!((held, &bound), (Bound::Empty, Bound::Empty)) {
            return;
        }
        let patched = stride(&bound).is_some() && stride(held) == stride(&bound);
        if let Bound::Buffer { buffer, .. } = &bound {
            self.facts.managed |= buffer.held().1.is_some();
            if self.facts.apart.is_some() {
                self.bound_apart(buffer);
            }
        }
        self.tables[table].set_buffer(slot, bound);
        self.facts.placed = None;
        match patched {
            true => self.dirty_offsets[table] |= 1 << slot,
            false => self.changed(),
        }
    }

    /// `setVertexVisibleFunctionTable:atBufferIndex:`
    /// (`setVertexVisibleFunctionTables:withBufferRange:` is a loop of it): the table takes the
    /// vertex function's buffer argument `index`, which its `visible_function_table` argument there
    /// reads, as a buffer bound there would. `None` unbinds the slot, which then reads as a null
    /// table. The command buffer keeps the table's words until it retires.
    ///
    /// Err: as [`set_vertex_buffer`](Self::set_vertex_buffer).
    pub fn set_vertex_visible_function_table(
        &mut self,
        table: Option<&VisibleFunctionTable>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_function_table(VERTEX, table, index)
    }

    /// `setFragmentVisibleFunctionTable:atBufferIndex:`
    /// (`setFragmentVisibleFunctionTables:withBufferRange:` is a loop of it), as
    /// [`set_vertex_visible_function_table`](Self::set_vertex_visible_function_table).
    pub fn set_fragment_visible_function_table(
        &mut self,
        table: Option<&VisibleFunctionTable>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_function_table(FRAGMENT, table, index)
    }

    /// The words of `bound` at buffer index `index` of `table`.
    fn set_function_table(
        &mut self,
        table: usize,
        bound: Option<&VisibleFunctionTable>,
        index: u32,
    ) -> Result<(), Error> {
        let device = &self.building().device;
        let words = bound.map(|bound| Buffer::of(Arc::clone(&bound.words), device.clone()));
        self.set_buffer(table, words.as_ref(), 0, 0, index)
    }

    /// `setVertexBufferOffset:atIndex:`. A layout of `MTLBufferLayoutStrideDynamic` at the slot
    /// reads a stride of 0 after it, as after [`set_vertex_buffer`](Self::set_vertex_buffer).
    ///
    /// Err: [`Refusal::BufferIndex`] for an index of 31 or more; [`Refusal::NoBufferAtIndex`]
    /// where no buffer is bound there.
    pub fn set_vertex_buffer_offset(&mut self, offset: u64, index: u32) -> Result<(), Error> {
        self.set_buffer_offset(VERTEX, offset, 0, index)
    }

    /// `setVertexBufferOffset:attributeStride:atIndex:`: the buffer bound at `index` moved to
    /// `offset`, as [`set_vertex_buffer_offset`](Self::set_vertex_buffer_offset) moves it, with
    /// `stride` in place of the slot's, read as
    /// [`set_vertex_buffer_with_attribute_stride`](Self::set_vertex_buffer_with_attribute_stride)
    /// reads it.
    ///
    /// Err: as [`set_vertex_buffer_offset`](Self::set_vertex_buffer_offset).
    pub fn set_vertex_buffer_offset_with_attribute_stride(
        &mut self,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer_offset(VERTEX, offset, stride, index)
    }

    /// `setFragmentBufferOffset:atIndex:`.
    ///
    /// Err: as [`set_vertex_buffer_offset`](Self::set_vertex_buffer_offset).
    pub fn set_fragment_buffer_offset(&mut self, offset: u64, index: u32) -> Result<(), Error> {
        self.set_buffer_offset(FRAGMENT, offset, 0, index)
    }

    /// Moves the buffer bound at slot `index` of `table` to `offset`, with `stride`
    /// ([`set_vertex_buffer_offset_with_attribute_stride`](Self::set_vertex_buffer_offset_with_attribute_stride)).
    fn set_buffer_offset(
        &mut self,
        table: usize,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        let slot = slot(index)?;
        match self.move_buffer(table, slot, offset, stride) {
            true => Ok(()),
            false => Err(Error::Refused(Refusal::NoBufferAtIndex { index })),
        }
    }

    /// `setVertexBytes:length:atIndex:`: the bytes are copied into the parameter ring now, as
    /// Metal copies them, and the slot is the copy, for the vertex function's argument and the
    /// vertex descriptor's layout alike. A layout of `MTLBufferLayoutStrideDynamic` at the slot
    /// reads a stride of 0 after it, as after [`set_vertex_buffer`](Self::set_vertex_buffer).
    ///
    /// Data longer than one ring chunk (64 KiB) takes a block of its own, as
    /// [`ComputeCommandEncoder::set_bytes`](crate::ComputeCommandEncoder::set_bytes) says.
    ///
    /// Err: as [`ComputeCommandEncoder::set_bytes`](crate::ComputeCommandEncoder::set_bytes).
    pub fn set_vertex_bytes(&mut self, bytes: &[u8], index: u32) -> Result<(), Error> {
        self.set_bytes(VERTEX, bytes, 0, index)
    }

    /// `setVertexBytes:length:attributeStride:atIndex:`: the bytes copied and bound as
    /// [`set_vertex_bytes`](Self::set_vertex_bytes) copies and binds them, with `stride`, read as
    /// [`set_vertex_buffer_with_attribute_stride`](Self::set_vertex_buffer_with_attribute_stride)
    /// reads it.
    ///
    /// Err: as [`set_vertex_bytes`](Self::set_vertex_bytes).
    pub fn set_vertex_bytes_with_attribute_stride(
        &mut self,
        bytes: &[u8],
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_bytes(VERTEX, bytes, stride, index)
    }

    /// `setFragmentBytes:length:atIndex:`, as [`set_vertex_bytes`](Self::set_vertex_bytes) for
    /// the fragment function.
    ///
    /// Err: as [`set_vertex_bytes`](Self::set_vertex_bytes).
    pub fn set_fragment_bytes(&mut self, bytes: &[u8], index: u32) -> Result<(), Error> {
        self.set_bytes(FRAGMENT, bytes, 0, index)
    }

    /// Copies `bytes` and binds the copy with `stride` at slot `index` of `table`
    /// ([`set_vertex_bytes_with_attribute_stride`](Self::set_vertex_bytes_with_attribute_stride)).
    fn set_bytes(
        &mut self,
        table: usize,
        bytes: &[u8],
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        let slot = slot(index)?;
        let length = crate::encoder::bytes_length(bytes)?;
        let placed = self.building().write_ring_placed(bytes)?;
        self.rebind(table, slot, Bound::Bytes(placed, length, stride));
        Ok(())
    }

    /// `setVertexTexture:atIndex:` (`setVertexTextures:withRange:` is a loop of it). `None`
    /// unbinds the slot. A draw pushes the texture's `gpuResourceID` for each texture slot its
    /// vertex function reads, and the channel widths an integer write saturates to where the
    /// function takes them. The command buffer keeps the texture until it retires.
    ///
    /// Err, binding nothing: [`Refusal::TextureArgumentIndex`] for an index of 128 or more;
    /// [`Refusal::OtherDevice`] for another device's texture; [`Refusal::TextureWithoutIndex`]
    /// for a texture shaders reach through its views alone. A texture whose usage lacks what the
    /// function's access at the slot asks binds, as Metal's does, and the draw is
    /// [`Refusal::TextureUsageAtSlot`]. A texture of `Memoryless` storage binds, and a draw whose
    /// function uses its slot answers `Ok`, records nothing and fails the command buffer with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's does.
    pub fn set_vertex_texture(
        &mut self,
        texture: Option<&Texture>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_texture(VERTEX, texture, index)
    }

    /// `setFragmentTexture:atIndex:` (`setFragmentTextures:withRange:` is a loop of it), as
    /// [`set_vertex_texture`](Self::set_vertex_texture) for the fragment function.
    ///
    /// Err: as [`set_vertex_texture`](Self::set_vertex_texture).
    pub fn set_fragment_texture(
        &mut self,
        texture: Option<&Texture>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_texture(FRAGMENT, texture, index)
    }

    fn set_texture(
        &mut self,
        table: usize,
        texture: Option<&Texture>,
        index: u32,
    ) -> Result<(), Error> {
        if index >= TEXTURE_SLOTS {
            return Err(Error::Refused(Refusal::TextureArgumentIndex { index }));
        }
        let held = &self.tables[table].textures[index as usize];
        if held.as_ref().map(Lent::address) == texture.map(Handle::address) {
            return Ok(());
        }
        let lent = match texture {
            Some(texture) => {
                let building = self.building();
                if !texture.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                if texture.views_alone() {
                    return Err(Error::Refused(Refusal::TextureWithoutIndex { index }));
                }
                // SAFETY: the encoder's table holds the borrow, and it ends before its command
                // buffer commits.
                Some(unsafe { building.lend_texture(texture) })
            }
            None => None,
        };
        let odd = lent.as_deref().is_some_and(|texture| {
            let hazard = texture.hazard_id();
            !texture.plain()
                || self.pass.may_render(hazard)
                    && (self.pass.targets()).any(|t| t.texture.hazard_id() == hazard)
        });
        // The pass reads it from here on. Where an earlier pass wrote it, the next draw asks again.
        let wrote = lent.as_deref().is_some_and(|texture| {
            reads_texture(
                recording(&mut self.building).unordered(),
                TextureObject::object(texture),
            )
        });
        let mut looped = false;
        if wrote || self.earlier.any {
            self.earlier.set(table, index, wrote);
            // One left in the feedback layout is read there through its second element.
            looped = lent.as_deref().is_some_and(|texture| {
                let texture = TextureObject::object(texture);
                !texture.texels() && self.building().loops().holds(texture.image())
            });
        }
        // Neither it nor what the slot holds is of a kind the tables mark.
        if !odd && !self.tables[table].is_odd(index) {
            let place = self.plain_place(table, index);
            match place.filter(|_| !wrote && !looped) {
                Some(at) => {
                    let id = lent.as_deref().map_or(0, |t| t.gpu_resource_id().to_bits());
                    let size = || lent.as_deref().map_or(0, |t| t.size_word());
                    self.push_id(at, id, size);
                }
                None => self.changed(),
            }
            self.tables[table].replace_plain(index, lent);
            return Ok(());
        }
        if let Some(texture) = lent.as_deref() {
            self.mix(texture);
        }
        self.tables[table].set_texture(index, lent, odd);
        self.memoryless = self.tables.iter().any(|t| t.memoryless != 0);
        self.samples_away = self.tables.iter().any(|t| t.samples_away != 0);
        self.changed();
        Ok(())
    }

    /// Holds `texture`, bound or declared read, where it is a linear image over a buffer and the
    /// driver mixes up words of the buffer and its texels (`crate::beside`): each draw from here on
    /// says what it reads.
    #[cold]
    fn mix(&mut self, texture: &impl TextureObject) {
        if let Some(texels) = texture.texels_span() {
            if self.core.has_bug(DriverBug::WordsBesideTexels) {
                self.mixes = true;
                if self.settled == Settled::Yes {
                    self.settled = Settled::Past;
                }
                recording(&mut self.building).holds_beside(texels);
            }
        }
    }

    /// [`mix`](Self::mix) of what an encoder's next piece took over, which its command buffer holds
    /// none of yet: each texture bound, and each declared read.
    #[cold]
    fn mix_again(&mut self) {
        let bound = (self.tables.iter()).flat_map(|table| table.textures.iter().flatten());
        let declared = (self.declared.all.each.iter())
            .filter(|(_, access, ..)| access.reads())
            .filter_map(|(_, _, texture, ..)| texture.as_ref()?.texels_span());
        let texels: Vec<_> = (bound.filter_map(|texture| texture.texels_span()))
            .chain(declared)
            .collect();
        self.mixes = true;
        for texels in texels {
            recording(&mut self.building).holds_beside(texels);
        }
    }

    /// Whether the buffers the state set reads hold no byte of an image a draw may read, and none
    /// read so far did ([`Building::apart_beside`]).
    #[inline(never)]
    fn apart_beside(&self) -> bool {
        let words = (self.pipeline.as_ref())
            .map(|state| words_read(&state.inner.compiled.draws, &self.tables));
        (self.building.as_deref()).is_some_and(|b| b.apart_beside(words.into_iter().flatten()))
    }

    /// [`apart_beside`](Self::apart_beside) of the buffers at the slots moved or bound since the last
    /// draw, which is all that changed.
    #[inline(never)]
    fn moved_apart(&self) -> bool {
        let Some(building) = self.building.as_deref() else {
            return false;
        };
        if !building.apart_beside(std::iter::empty()) {
            return false;
        }
        for (table, mut slots) in self.dirty_offsets.into_iter().enumerate() {
            while slots != 0 {
                let buffer = self.tables[table].buffer(slots.trailing_zeros());
                slots &= slots - 1;
                if !building.apart_beside(buffer.map(BufferObject::span).into_iter()) {
                    return false;
                }
            }
        }
        true
    }

    /// Of a draw behind another, [`apart_beside`](Self::apart_beside) where its facts are to be found
    /// again, [`moved_apart`](Self::moved_apart) where they hold.
    fn changed_apart(&self) -> bool {
        match self.facts.held {
            true => self.dirty_offsets == [0; TABLES] || self.moved_apart(),
            false => self.apart_beside(),
        }
    }

    /// A draw that reads bytes as words that an earlier one read as texels of a linear image over
    /// them, or as texels what one read as words, runs behind a barrier, for which the rendering
    /// ends, on a driver that mixes the two up (`crate::beside`). What it reads is what its state
    /// reads of its slots, and its vertex buffers.
    ///
    /// Err: as [`ordered`](Self::ordered).
    #[cold]
    #[inline(never)]
    fn reads_beside(&mut self) -> Result<(), Error> {
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let draws = &state.inner.compiled.draws;
        let tables = &self.tables;
        let texels = (draws.textures.iter())
            .filter(|(.., access)| access.reads())
            .filter_map(|&(table, slot, _)| tables[table].texture(slot)?.texels_span());
        let words = words_read(draws, tables);
        match recording(&mut self.building).reads_beside(texels, words) {
            true => self.order_beside(),
            false => Ok(()),
        }
    }

    /// What a function may read through a handle of a resource declared, `texels` of a linear image
    /// over a buffer or `words` of a buffer, counts as read here, once (`crate::beside`).
    ///
    /// Err: as [`ordered`](Self::ordered).
    #[cold]
    fn declared_beside(&mut self, texels: Option<Span>, words: Option<Span>) -> Result<(), Error> {
        let words = words.into_iter();
        if self.building().apart_beside(words.clone()) {
            return Ok(());
        }
        // The next draw says anew what it reads.
        self.changed();
        match self.building().reads_beside(texels.into_iter(), words) {
            true => self.order_beside(),
            false => Ok(()),
        }
    }

    /// The barrier between bytes read as words and as texels of a linear image over them. It orders
    /// reads alone, which nothing else tells of.
    #[cold]
    fn order_beside(&mut self) -> Result<(), Error> {
        self.building().unordered().memory();
        self.ordered()
    }

    /// Where the push bytes hold the ID of texture slot `slot` of `table`, where a draw takes
    /// nothing else of another texture that is not [`odd`](Tables::odd) in place of what the slot
    /// holds: the facts held are of a content that only reads the slot, or does not name it
    /// ([`Draws::ids`]), and of no attachment read, and what it holds is not odd either.
    fn plain_place(&self, table: usize, slot: u32) -> Option<IdPlace> {
        if !self.facts.held || self.facts.attachments || self.tables[table].is_odd(slot) {
            return None;
        }
        let draws = &self.pipeline.as_ref()?.inner.compiled.draws;
        draws.ids.as_ref()?.texture(table, slot)
    }

    /// Puts the resource ID `id`, and a texture's `size` word where its function reads it and the
    /// bytes hold another, at their `place` in the push bytes, where they are filled: else the next
    /// draw fills them from the tables. A slot no function names has none.
    fn push_id(&mut self, place: IdPlace, id: u64, size: impl FnOnce() -> u32) {
        self.facts.placed = None;
        #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
        {
            self.patched = true;
        }
        let IdPlace::Push { id: at, size: word } = place else {
            return;
        };
        if self.push_filled {
            self.push[at..at + 8].copy_from_slice(&id.to_le_bytes());
            self.building().last_draw.pushes(at, 8);
            if let Some(at) = word {
                let size = size().to_le_bytes();
                let held = &mut self.push[at..at + 4];
                if *held != size {
                    held.copy_from_slice(&size);
                    self.building().last_draw.pushes(at, 4);
                }
            }
        }
    }

    /// For the device tests' debug builds, at each draw after a bind that moved an ID alone
    /// ([`push_id`](Self::push_id)): the content, the facts and the push bytes the draw holds are
    /// the ones it would find.
    #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
    fn check_patched(&mut self, binds: bool) {
        let content = |encoder: &Self| {
            (encoder.pipeline.as_ref()).map(|state| std::ptr::from_ref(&*state.inner.compiled))
        };
        let held = content(self);
        (self.bind_content(binds)).expect("the content of a draw after a texture's ID moved");
        assert_eq!(held, content(self), "another content than the one held");
        let state = self.pipeline.as_ref().expect("a content held");
        let draws = &state.inner.compiled.draws;
        let mut found = Facts::default();
        (found.find(
            draws,
            &self.tables,
            &self.pass,
            &self.declared,
            &self.aliases,
        ))
        .expect("the facts of a draw after a texture's ID moved");
        let of = |f: &Facts| (f.vertex.clone(), f.attachments, f.host);
        assert_eq!(
            of(&self.facts),
            of(&found),
            "other facts than the ones held"
        );
        assert!(self.facts.managed || !found.managed, "a device copy missed");
        let factors = (self.factors.as_ref()).map_or(0, |(buffer, offset)| {
            buffer.gpu_address().wrapping_add(*offset)
        });
        let [patches, control_points] = self.patch_indices;
        let (mut push, mut blocks) = (Vec::new(), Default::default());
        fill_push(
            (&mut push, &mut blocks),
            (
                &self.tables,
                (self.facts.nil, &self.core.arrays.tables),
                [factors, patches, control_points],
            ),
            (
                [
                    self.alpha_test,
                    self.viewports.len() as u32,
                    self.factor_stride as u32,
                    self.factor_scale.to_bits(),
                    self.patch_control_points,
                ],
                &self.blend_color,
            ),
            (
                |at| depth_range(&self.viewports[at], self.raster.clip.clamps()),
                |at| self.mapped(at).1,
            ),
            (&self.pass, Some(&self.elsewhere())),
            state,
        );
        for at in (draws.blocks.iter().flatten()).map(|&(_, at)| at as usize) {
            // Where the block went in the ring, which a draw writes behind the fill.
            push[at..at + 8].copy_from_slice(&self.push[at..at + 8]);
        }
        if let Some(at) = draws.stencil_values.map(|output| output.at as usize) {
            // What each face leaves of a stencil output, which a draw writes behind the fill too.
            push[at..at + 4].copy_from_slice(&self.push[at..at + 4]);
        }
        assert_eq!(self.push, push, "other push bytes than the ones held");
        assert!(
            !draws.spills || self.blocks == blocks,
            "other parameter blocks than the ones held"
        );
    }

    /// `setVertexSamplerState:atIndex:` (`setVertexSamplerStates:withRange:` is a loop of it).
    /// `None` unbinds the slot. A draw pushes the state's `gpuResourceID` for each sampler slot its
    /// vertex function samples through. The command buffer keeps the state until it retires.
    ///
    /// Err: [`Refusal::SamplerArgumentIndex`] for an index of 16 or more;
    /// [`Refusal::OtherDevice`] for another device's state.
    pub fn set_vertex_sampler_state(
        &mut self,
        sampler: Option<&SamplerState>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(VERTEX, sampler, None, index)
    }

    /// `setFragmentSamplerState:atIndex:` (`setFragmentSamplerStates:withRange:` is a loop of
    /// it), as [`set_vertex_sampler_state`](Self::set_vertex_sampler_state) for the fragment
    /// function.
    ///
    /// Err: as [`set_vertex_sampler_state`](Self::set_vertex_sampler_state).
    pub fn set_fragment_sampler_state(
        &mut self,
        sampler: Option<&SamplerState>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(FRAGMENT, sampler, None, index)
    }

    /// `setVertexSamplerState:lodMinClamp:lodMaxClamp:atIndex:`
    /// (`setVertexSamplerStates:lodMinClamps:lodMaxClamps:withRange:` is a loop of it): the state
    /// bound as [`set_vertex_sampler_state`](Self::set_vertex_sampler_state) binds it, sampling
    /// with these clamps in place of its own, as Metal's bind does: a lower bound above the upper
    /// reads every sample at the upper's level, as the clamps `(max, max)`, and a NaN bound, which
    /// Metal documents no answer for, binds the state as it is. Where the clamps read alike with
    /// the state's own, the state itself is bound; otherwise the slot takes the state's variant of
    /// them, the state's descriptor with these clamps, whose device samplers come from the
    /// device's shared ones and whose `gpuResourceID`, at a variant element of set 1's sampler
    /// arrays, the slot pushes. The state keeps its 16 most recently bound variants for later
    /// binds.
    ///
    /// Err, binding nothing: as [`set_vertex_sampler_state`](Self::set_vertex_sampler_state);
    /// [`Limit::DeviceSamplers`] and [`Error::Vulkan`] as
    /// [`Device::new_sampler_state`](crate::Device::new_sampler_state)'s device samplers;
    /// [`Limit::LodClampVariants`] where every variant
    /// element is held.
    pub fn set_vertex_sampler_state_with_lod_clamps(
        &mut self,
        sampler: Option<&SamplerState>,
        lod_min_clamp: f32,
        lod_max_clamp: f32,
        index: u32,
    ) -> Result<(), Error> {
        let clamps = Some((lod_min_clamp, lod_max_clamp));
        self.set_sampler_state(VERTEX, sampler, clamps, index)
    }

    /// `setFragmentSamplerState:lodMinClamp:lodMaxClamp:atIndex:`
    /// (`setFragmentSamplerStates:lodMinClamps:lodMaxClamps:withRange:` is a loop of it), as
    /// [`set_vertex_sampler_state_with_lod_clamps`](Self::set_vertex_sampler_state_with_lod_clamps)
    /// for the fragment function.
    ///
    /// Err: as
    /// [`set_vertex_sampler_state_with_lod_clamps`](Self::set_vertex_sampler_state_with_lod_clamps).
    pub fn set_fragment_sampler_state_with_lod_clamps(
        &mut self,
        sampler: Option<&SamplerState>,
        lod_min_clamp: f32,
        lod_max_clamp: f32,
        index: u32,
    ) -> Result<(), Error> {
        let clamps = Some((lod_min_clamp, lod_max_clamp));
        self.set_sampler_state(FRAGMENT, sampler, clamps, index)
    }

    /// `setObjectBuffer:offset:atIndex:` (`setObjectBuffers:offsets:withRange:` is a loop of it),
    /// as [`set_vertex_buffer`](Self::set_vertex_buffer) for a mesh render pipeline state's
    /// object function.
    ///
    /// Err: as [`set_vertex_buffer`](Self::set_vertex_buffer).
    pub fn set_object_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer(OBJECT, buffer, offset, 0, index)
    }

    /// `setObjectBufferOffset:atIndex:`.
    ///
    /// Err: as [`set_vertex_buffer_offset`](Self::set_vertex_buffer_offset).
    pub fn set_object_buffer_offset(&mut self, offset: u64, index: u32) -> Result<(), Error> {
        self.set_buffer_offset(OBJECT, offset, 0, index)
    }

    /// `setObjectBytes:length:atIndex:`, as [`set_vertex_bytes`](Self::set_vertex_bytes) for a
    /// mesh render pipeline state's object function.
    ///
    /// Err: as [`set_vertex_bytes`](Self::set_vertex_bytes).
    pub fn set_object_bytes(&mut self, bytes: &[u8], index: u32) -> Result<(), Error> {
        self.set_bytes(OBJECT, bytes, 0, index)
    }

    /// `setObjectTexture:atIndex:` (`setObjectTextures:withRange:` is a loop of it), as
    /// [`set_vertex_texture`](Self::set_vertex_texture) for a mesh render pipeline state's
    /// object function.
    ///
    /// Err: as [`set_vertex_texture`](Self::set_vertex_texture).
    pub fn set_object_texture(
        &mut self,
        texture: Option<&Texture>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_texture(OBJECT, texture, index)
    }

    /// `setObjectSamplerState:atIndex:` (`setObjectSamplerStates:withRange:` is a loop of it), as
    /// [`set_vertex_sampler_state`](Self::set_vertex_sampler_state) for a mesh render pipeline
    /// state's object function.
    ///
    /// Err: as [`set_vertex_sampler_state`](Self::set_vertex_sampler_state).
    pub fn set_object_sampler_state(
        &mut self,
        sampler: Option<&SamplerState>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(OBJECT, sampler, None, index)
    }

    /// `setObjectSamplerState:lodMinClamp:lodMaxClamp:atIndex:`
    /// (`setObjectSamplerStates:lodMinClamps:lodMaxClamps:withRange:` is a loop of it), as
    /// [`set_vertex_sampler_state_with_lod_clamps`](Self::set_vertex_sampler_state_with_lod_clamps)
    /// for a mesh render pipeline state's object function.
    ///
    /// Err: as
    /// [`set_vertex_sampler_state_with_lod_clamps`](Self::set_vertex_sampler_state_with_lod_clamps).
    pub fn set_object_sampler_state_with_lod_clamps(
        &mut self,
        sampler: Option<&SamplerState>,
        lod_min_clamp: f32,
        lod_max_clamp: f32,
        index: u32,
    ) -> Result<(), Error> {
        let clamps = Some((lod_min_clamp, lod_max_clamp));
        self.set_sampler_state(OBJECT, sampler, clamps, index)
    }

    /// `setObjectThreadgroupMemoryLength:atIndex:`: the bytes of a mesh render pipeline state's
    /// object function's `[[threadgroup(index)]]` argument, for each later draw of the encoder,
    /// whatever state it sets. The length is a specialization constant of the pipeline, as a
    /// kernel's is ([`set_threadgroup_memory_length`](crate::ComputeCommandEncoder::set_threadgroup_memory_length)),
    /// and is rounded up the same way: to a multiple of 16 bytes, then of 512 where the device's
    /// object stage has room for every length so rounded. The first draw of a state with lengths
    /// it has not drawn with makes its shader modules and its `VkPipeline` and waits for them
    /// ([`Metrics::first_use_unfinished_waits`](crate::Metrics::first_use_unfinished_waits)),
    /// where Metal's makes nothing; the state keeps the last 8 sets it drew with. An argument
    /// whose length the encoder never set has 0 bytes. A draw whose lengths, with the function's
    /// own threadgroup memory, the device's object stage does not hold is refused
    /// ([`Limit::ThreadgroupMemory`]).
    ///
    /// Err: [`Refusal::BufferIndex`] for an index of 31 or more.
    pub fn set_object_threadgroup_memory_length(
        &mut self,
        length: u32,
        index: u32,
    ) -> Result<(), Error> {
        slot(index)?;
        match (self.object_lengths.iter_mut()).find(|(set, _)| *set == index) {
            Some((_, set)) if *set == length => return Ok(()),
            Some((_, set)) => *set = length,
            None => self.object_lengths.push((index, length)),
        }
        if (self.base.as_ref()).is_some_and(|state| state.inner.compiled.object_memory.is_some()) {
            self.unsized_memory = true;
            self.changed();
        }
        Ok(())
    }

    /// `setMeshBuffer:offset:atIndex:` (`setMeshBuffers:offsets:withRange:` is a loop of it),
    /// as [`set_vertex_buffer`](Self::set_vertex_buffer) for a mesh render pipeline state's
    /// mesh function.
    ///
    /// Err: as [`set_vertex_buffer`](Self::set_vertex_buffer).
    pub fn set_mesh_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer(MESH, buffer, offset, 0, index)
    }

    /// `setMeshBufferOffset:atIndex:`.
    ///
    /// Err: as [`set_vertex_buffer_offset`](Self::set_vertex_buffer_offset).
    pub fn set_mesh_buffer_offset(&mut self, offset: u64, index: u32) -> Result<(), Error> {
        self.set_buffer_offset(MESH, offset, 0, index)
    }

    /// `setMeshBytes:length:atIndex:`, as [`set_vertex_bytes`](Self::set_vertex_bytes) for a
    /// mesh render pipeline state's mesh function.
    ///
    /// Err: as [`set_vertex_bytes`](Self::set_vertex_bytes).
    pub fn set_mesh_bytes(&mut self, bytes: &[u8], index: u32) -> Result<(), Error> {
        self.set_bytes(MESH, bytes, 0, index)
    }

    /// `setMeshTexture:atIndex:` (`setMeshTextures:withRange:` is a loop of it), as
    /// [`set_vertex_texture`](Self::set_vertex_texture) for a mesh render pipeline state's
    /// mesh function.
    ///
    /// Err: as [`set_vertex_texture`](Self::set_vertex_texture).
    pub fn set_mesh_texture(&mut self, texture: Option<&Texture>, index: u32) -> Result<(), Error> {
        self.set_texture(MESH, texture, index)
    }

    /// `setMeshSamplerState:atIndex:` (`setMeshSamplerStates:withRange:` is a loop of it), as
    /// [`set_vertex_sampler_state`](Self::set_vertex_sampler_state) for a mesh render pipeline
    /// state's mesh function.
    ///
    /// Err: as [`set_vertex_sampler_state`](Self::set_vertex_sampler_state).
    pub fn set_mesh_sampler_state(
        &mut self,
        sampler: Option<&SamplerState>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(MESH, sampler, None, index)
    }

    /// `setMeshSamplerState:lodMinClamp:lodMaxClamp:atIndex:`
    /// (`setMeshSamplerStates:lodMinClamps:lodMaxClamps:withRange:` is a loop of it), as
    /// [`set_vertex_sampler_state_with_lod_clamps`](Self::set_vertex_sampler_state_with_lod_clamps)
    /// for a mesh render pipeline state's mesh function.
    ///
    /// Err: as
    /// [`set_vertex_sampler_state_with_lod_clamps`](Self::set_vertex_sampler_state_with_lod_clamps).
    pub fn set_mesh_sampler_state_with_lod_clamps(
        &mut self,
        sampler: Option<&SamplerState>,
        lod_min_clamp: f32,
        lod_max_clamp: f32,
        index: u32,
    ) -> Result<(), Error> {
        let clamps = Some((lod_min_clamp, lod_max_clamp));
        self.set_sampler_state(MESH, sampler, clamps, index)
    }

    /// Binds `sampler` at slot `index` of stage `table`, sampling with the LOD clamps `clamps`
    /// where it is `Some`
    /// ([`set_vertex_sampler_state_with_lod_clamps`](Self::set_vertex_sampler_state_with_lod_clamps)).
    fn set_sampler_state(
        &mut self,
        table: usize,
        sampler: Option<&SamplerState>,
        clamps: Option<(f32, f32)>,
        index: u32,
    ) -> Result<(), Error> {
        let building = recording(&mut self.building);
        let Some(id) = self.tables[table].bind_sampler(building, index, sampler, clamps)? else {
            return Ok(());
        };
        // The first that reads a border beside an extended-range texture asks the content that
        // maps it.
        if (self.borderless || !self.border) && self.samples_a_border(table, index) {
            self.border = true;
            if self.borderless {
                self.changed();
                return Ok(());
            }
        }
        // The slot's ID alone, but where a content depends on the samplers' filters
        // (`xr_srgb_states`).
        let at = (self.pipeline.as_ref())
            .filter(|_| self.facts.held && !self.chroma.kinds.samples())
            .and_then(|state| state.inner.compiled.draws.ids.as_ref())
            .and_then(|ids| ids.sampler(table, index));
        match at {
            Some(at) => self.push_id(at, id, || 0),
            None => self.push_filled = false,
        }
        Ok(())
    }

    /// `setViewport:`. Metal's default covers Metal's render area with the depth range `[0, 1]`. A
    /// viewport of no width or height draws nothing, as Metal's; so does one whose origin's x is
    /// NaN, as plain Metal draws nothing through it. A negative height flips the draw, as Metal's.
    ///
    /// Vulkan takes no viewport of a negative width, which mirrors the draw in Metal, nor one past
    /// the device's bounds, which the runtime takes as those of 16384 a side on every device. A
    /// draw through one goes through its state's viewport twin (`RenderPipelineState::folded`):
    /// its vertex function, lowered again at the state's first such draw, stores its position in
    /// the clip space of the viewport the draw records in its place, which covers the same pixels
    /// of the render area, so the draw lands where Metal's does and winds as Metal's, through the
    /// device's own arithmetic ([`RenderCommandEncoder::VIEWPORT_NOTE`]). That lowering and its
    /// `VkPipeline`'s compile are a stall of that draw
    /// ([`Metrics::viewport_twins`](crate::Metrics::viewport_twins)). One that covers no pixel of
    /// the render area draws nothing, as Metal draws nothing through it. A draw of a vertex
    /// function that writes `[[viewport_array_index]]` while the viewports set need different
    /// maps, one of a vertex function the consumer compiled and a mesh draw are refused, as they
    /// are for a depth range past `[0, 1]`.
    ///
    /// A depth range past `[0, 1]` is set, as Metal and its API validation take it. Metal maps
    /// clip space's z through it unclamped into a fragment function's `[[position]].z`, and a
    /// depth attachment stores that, and a `[[depth]]` output, clamped to `[0, 1]` (an Apple M3
    /// Max, macOS 27.0.1). Vulkan takes no such range here (the runtime enables no
    /// `VK_EXT_depth_range_unrestricted`), so the viewport is recorded with its range cut to
    /// `[0, 1]`, which a draw shows nowhere where its pass has no depth attachment and its
    /// fragment function reads no `[[position]]` z or w: clipping is in clip space. Any other draw
    /// goes through its state's depth range twin
    /// (`RenderPipelineState::folded`): its vertex function, lowered again at the state's first
    /// such draw, stores Metal's depth for the range as its position's z and its clip space's z
    /// bounds as two clip distances after its own, and the draw takes the viewport at `[0, 1]`
    /// with the device's depth clamp, so it clips what Metal clips, and its fragment function
    /// reads, and its depth attachment stores, what Metal's do, through the device's own
    /// arithmetic ([`RenderCommandEncoder::DEPTH_RANGE_NOTE`]). Under the `Clamp` depth clip mode
    /// the two distances clip nothing and the viewport takes the range's part in `[0, 1]`, to
    /// which Metal clamps the depth there. That lowering and its
    /// `VkPipeline`'s compile are a stall of that draw
    /// ([`Metrics::depth_range_twins`](crate::Metrics::depth_range_twins)). A vertex
    /// function that writes `[[viewport_array_index]]` folds the range of the viewport it selects
    /// ([`set_viewports`](Self::set_viewports)). Draws under the `Clamp` mode whose fragment
    /// function may read `[[position]]`'s z or w through a range all of which lies past `[0, 1]`
    /// are refused ([`Gap::Draw`] of
    /// [`DrawKind::Viewport`]), as is a draw whose twin the translator refuses: its vertex
    /// function's clip distances and the twin's two past the device's `maxClipDistances` or
    /// `maxCombinedClipAndCullDistances` ([`Error::Translation`]), a draw of a vertex function
    /// the consumer compiled, and a mesh draw, whose mesh function folds no range: a mesh state's
    /// fragment function of its AIR is taken to read `[[position]]`'s z or w, as the state lowers
    /// none of its functions apart.
    ///
    /// Err: [`Refusal::ViewportNotFinite`] for any other field NaN or infinite.
    pub fn set_viewport(&mut self, viewport: Viewport) -> Result<(), Error> {
        // The one set as it is, the pass's whole area where the encoder set none: it was checked.
        if *self.viewports == [viewport] {
            self.building().count(Metric::RepeatedStateSets);
            return Ok(());
        }
        let (v, mapped) = self.checked(viewport)?;
        if *self.viewports == [v] {
            self.building().count(Metric::RepeatedStateSets);
            return Ok(());
        }
        self.viewports_set(Several::One(v), u16::from(mapped));
        Ok(())
    }

    /// `viewport` as a draw takes it, checked as [`set_viewport`](Self::set_viewport) says, and
    /// whether it is one Vulkan takes no form of, which a draw records as [`mapped`] maps it.
    ///
    /// Such a viewport that covers no pixel of the render area, through which Metal draws nothing,
    /// becomes one of no width or height at the area's origin with its depths cut to `[0, 1]`:
    /// Vulkan takes it, it covers no pixel either (`viewport_pixels`), and a draw through it
    /// records an empty scissor.
    fn checked(&self, viewport: Viewport) -> Result<(Viewport, bool), Error> {
        let v = match viewport.origin_x.is_nan() {
            true => Viewport {
                origin_x: 0.0,
                width: 0.0,
                ..viewport
            },
            false => viewport,
        };
        let fields = [v.origin_x, v.origin_y, v.width, v.height, v.znear, v.zfar];
        if fields.iter().any(|f| !f.is_finite()) {
            return Err(Error::Refused(Refusal::ViewportNotFinite));
        }
        if fits(&v, self.core.limits.viewport_sides()) == [true; 2] {
            return Ok((v, false));
        }
        let [columns, rows] = viewport_pixels(&v, self.pass.area);
        Ok(match columns[0] == columns[1] || rows[0] == rows[1] {
            true => {
                let nothing = Viewport {
                    origin_x: 0.0,
                    origin_y: 0.0,
                    width: 0.0,
                    height: 0.0,
                    znear: v.znear.clamp(0.0, 1.0),
                    zfar: v.zfar.clamp(0.0, 1.0),
                };
                (nothing, false)
            }
            false => (v, true),
        })
    }

    /// Viewport `at` of those set, as [`mapped`] maps it for this encoder's draws.
    fn mapped(&self, at: usize) -> (Viewport, [f32; 4]) {
        let sides = self.core.limits.viewport_sides();
        mapped(&self.viewports[at], self.pass.area, sides)
    }

    /// Sets `viewports`, bit `i` of `mapped` for each Vulkan takes no form of: each later draw
    /// records them, and one whose vertex function writes `[[viewport_array_index]]` pushes how
    /// many they are.
    fn viewports_set(&mut self, viewports: Several<Viewport>, mapped: u16) {
        if viewports.len() != self.viewports.len() {
            self.push_filled = false;
        }
        self.viewports = viewports;
        let unit = 0.0..=1.0;
        let set = &self.viewports;
        let past = |near: fn(&Viewport) -> f64| {
            let past = |v: &Viewport| !unit.contains(&near(v)) || !unit.contains(&v.zfar);
            (set.iter().enumerate()).fold(0, |bits, (at, v)| bits | u16::from(past(v)) << at)
        };
        self.past = past(|v| v.znear);
        if self.pass.open_gl {
            self.past_open_gl = past(open_gl_near);
            self.clip_open_gl();
        }
        self.mapped = mapped;
        self.route_draws();
        // A draw through a twin pushes what it folds of the first viewport.
        if self.fold.any() {
            self.push_filled = false;
        }
        self.dirty |= VIEWPORT;
    }

    /// Metal's scissor rectangle `rect` cut to Metal's render area.
    fn cut(&self, rect: ScissorRect) -> [[u32; 2]; 2] {
        let [width, height] = self.pass.area;
        let cut = |origin: u64, size: u64, limit: u32| {
            let limit = u64::from(limit);
            [origin.min(limit), origin.saturating_add(size).min(limit)].map(|at| at as u32)
        };
        [
            cut(rect.x, rect.width, width),
            cut(rect.y, rect.height, height),
        ]
    }

    /// `setScissorRect:`. Metal's default is Metal's render area. A rectangle past that area,
    /// which Metal's validation stops, is cut to it, as plain Metal cuts it; the pass's load and
    /// store reach past it to 32-pixel rounding (`RenderPassDescriptor::render_target_width`).
    pub fn set_scissor_rect(&mut self, rect: ScissorRect) {
        let cut = self.cut(rect);
        if *self.scissors == [cut] {
            self.building().count(Metric::RepeatedStateSets);
            return;
        }
        self.scissors = Several::One(cut);
        self.dirty |= SCISSOR;
    }

    /// `setCullMode:`. Metal's default culls nothing.
    pub fn set_cull_mode(&mut self, mode: CullMode) {
        if mode == self.cull_mode {
            self.building().count(Metric::RepeatedStateSets);
            return;
        }
        self.cull_mode = mode;
        self.dirty |= CULL;
    }

    /// `setFrontFacingWinding:`. Metal's default is clockwise.
    pub fn set_front_facing_winding(&mut self, winding: Winding) {
        if winding == self.winding {
            self.building().count(Metric::RepeatedStateSets);
            return;
        }
        self.winding = winding;
        self.dirty |= FRONT;
    }

    /// `setDepthStencilState:`; `None` sets Metal's default state again, which tests nothing. A
    /// state whose depth or stencil tests are the ones set already records nothing of them.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's state.
    pub fn set_depth_stencil_state(
        &mut self,
        state: Option<&DepthStencilState>,
    ) -> Result<(), Error> {
        let tests = match state {
            Some(state) => {
                if !state.is_of(self.building().device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                state.tests()
            }
            None => Tests::DEFAULT,
        };
        if tests.depth() != self.tests.depth() {
            self.dirty |= DEPTH;
        }
        if tests.stencil() != self.tests.stencil() {
            self.dirty |= STENCIL;
        }
        self.tests = tests;
        // The next draw may write what the rendering attaches read-only, which a full draw asks
        // ([`render_still`](Self::render_still)).
        if self.writes_still() {
            self.settled = Settled::No;
        }
        Ok(())
    }

    /// `setStencilReferenceValue:`: both faces' reference, saturated to 255 as Metal stores it.
    pub fn set_stencil_reference_value(&mut self, value: u32) {
        self.set_stencil_front_back_reference_value(value, value);
    }

    /// `setStencilFrontReferenceValue:backReferenceValue:`, each saturated to 255.
    pub fn set_stencil_front_back_reference_value(&mut self, front: u32, back: u32) {
        let reference = [front.min(255), back.min(255)];
        if reference == self.stencil_reference {
            self.building().count(Metric::RepeatedStateSets);
            return;
        }
        self.stencil_reference = reference;
        self.dirty |= REFERENCE;
    }

    /// `setBlendColorRed:green:blue:alpha:`. Metal's default is zero.
    pub fn set_blend_color(&mut self, red: f32, green: f32, blue: f32, alpha: f32) {
        let color = [red, green, blue, alpha];
        // By their bits: a NaN set again is the same colour, and a zero of the other sign is not.
        if color.map(f32::to_bits) == self.blend_color.map(f32::to_bits) {
            self.building().count(Metric::RepeatedStateSets);
            return;
        }
        self.blend_color = color;
        self.dirty |= BLEND;
        let pushes = |of: &Lent<RenderPipelineState>| of.inner.compiled.draws.pushes_blend_color;
        if self.pipeline.as_ref().is_some_and(pushes) {
            self.push_filled = false;
        }
    }

    /// `setAlphaTestReferenceValue:` (Apple SPI, of OpenGL on Metal): the reference a state with
    /// the private alpha test (`PrivateRenderState::alpha_test_enabled` with a compare function
    /// other than `Never` or `Always`) compares each fragment's color 0 alpha with, both as
    /// Metal's 8-bit unorm codes (`metal2vulkan::bind::alpha_test_code`: a NaN taken as 0, the
    /// value clamped to `[0, 1]`, the exact product with 255 rounded to nearest). It holds for the
    /// encoder's later draws; each encoder starts at Metal's 1, and a reference set in an earlier
    /// encoder is not kept (probes on an Apple M3 Max, macOS 27.0.1). Every value is accepted, as
    /// on Metal. A draw of a state the test reads it in pushes its code; any other reads none.
    pub fn set_alpha_test_reference_value(&mut self, value: f32) {
        let code = alpha_test_code(value);
        if code != self.alpha_test {
            self.alpha_test = code;
            self.push_filled = false;
        }
    }

    /// `setLineWidth:`, a method of Metal's render command encoders that Apple does not declare
    /// in its headers (SPI): the width the encoder's later lines are drawn at, each encoder
    /// starting at Metal's 1. It is the width of lines and line strips, of a mesh function's lines,
    /// and of the edges of triangles and patches in the triangle fill mode `Lines`; filled triangles
    /// and points draw alike at every width, as on Metal.
    ///
    /// Every width is accepted, as on Metal, which draws a whole number of sixteenths of a pixel,
    /// rounded down, from 1/16 (0, a negative width and NaN too) to 16. On a device with
    /// `wideLines` (`floor::Capabilities::wide_lines`) lines draw at that width, at most the widest
    /// of the device's `lineWidthRange`, and 1 pixel wide where it is below 1, as Vulkan's line rule
    /// has it; on any other device they draw 1 pixel wide. No width is refused. How a wide line's
    /// pixels, its rounded width among them, may differ from Metal's is what
    /// [`LINE_NOTE`](Self::LINE_NOTE) says, on both.
    ///
    /// A draw that draws lines records the width where the command buffer does not hold it; no
    /// other draw does.
    pub fn set_line_width(&mut self, width: f32) {
        let width = line_width(width, self.core.limits.widest_line);
        if width != self.line_width {
            self.line_width = width;
            self.dirty |= LINE_WIDTH;
        }
    }

    /// `setProvokingVertexMode:`, a method of Metal's render command encoders that Apple does not
    /// declare in its headers (SPI; Apple's OpenGL sets it): the vertex the flat inputs of the
    /// encoder's later draws are read from. Each encoder starts at a primitive's first vertex
    /// ([`ProvokingVertexMode::FirstVertex`]), and the mode holds across draws and pipeline states
    /// until set again, as Metal's does.
    ///
    /// Under [`ProvokingVertexMode::LastVertex`] that vertex is a triangle's third (vertex `i + 2`
    /// of triangle `i` of a strip), and a line's second (vertex `i + 1` of line `i` of a strip), of
    /// a mesh function's primitives too, and `[[barycentric_coord]]` weighs the vertices of a
    /// strip's odd triangle `i` in the order `i + 1`, `i`, `i + 2`, where the first vertex's order
    /// is `i`, `i + 2`, `i + 1`. Nothing else a draw shows depends on the mode: a draw of points,
    /// and one through a state whose fragment function reads no flat input and no
    /// `[[barycentric_coord]]`, is the same draw under both, and `[[primitive_id]]` is the same. An
    /// indirect command buffer's commands read the first vertex under both, as Metal's do. Which
    /// vertex of a tessellated patch's triangles the last one is, Vulkan leaves to the device. A
    /// `[[render_target_array_index]]` or a `[[viewport_array_index]]` is one value at every vertex
    /// of a primitive, as Metal requires, so the mode chooses none.
    ///
    /// A draw the mode shows in is drawn through a `VkPipeline` of its state made for the last
    /// vertex (`VK_EXT_provoking_vertex`) by its first draw under it, as for the triangle fill mode
    /// `Lines`; no command is recorded for the mode.
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::ProvokingVertex`] for
    /// [`ProvokingVertexMode::LastVertex`] on a device that does not answer
    /// [`Device::supports_provoking_vertex_mode`](crate::Device::supports_provoking_vertex_mode);
    /// the encoder's mode is unchanged.
    pub fn set_provoking_vertex_mode(&mut self, mode: ProvokingVertexMode) -> Result<(), Error> {
        let last = mode == ProvokingVertexMode::LastVertex;
        if last && !self.core.capabilities.provoking_vertex_last {
            return Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::ProvokingVertex,
            }));
        }
        self.set_raster(Raster {
            last,
            ..self.raster
        });
        Ok(())
    }

    /// Where the encoder's later indexed draws, direct or indirect, restart their strips of lines or
    /// of triangles, and, under the two values for lists, their lists. A new encoder's strips
    /// restart at the all-ones index of their index type, [`PrimitiveRestart::AllOnes`], Metal's
    /// documented behaviour.
    ///
    /// [`PrimitiveRestart::Index`] is `setPrimitiveRestartEnabled:index:` with `YES`, a method of
    /// Metal's render command encoders that Apple does not declare in its headers (SPI): a strip
    /// restarts at that index alone, or, where a 16-bit strip's all-ones index is less, at that one,
    /// and every other index is a vertex, the all-ones one too. The `BOOL` has two answers on Metal,
    /// so the runtime takes none: an Apple M3 Max takes the index of a call with `NO` as one with
    /// `YES`, and an Intel GPU's encoder restarts at all ones then. `setPrimitiveRestartEnabled:`,
    /// of either `BOOL`, is [`PrimitiveRestart::AllOnes`] again, but in the passes below.
    ///
    /// A list of points, of lines or of triangles restarts under [`PrimitiveRestart::AllOnesInLists`]
    /// and [`PrimitiveRestart::IndexInLists`] alone, at the index a strip does. They are for the
    /// encoder of a Metal render pass in OpenGL mode (`setOpenGLModeEnabled:` of the pass's
    /// descriptor, SPI). The runtime's flag
    /// ([`RenderPassDescriptor::open_gl_mode_enabled`](crate::RenderPassDescriptor::open_gl_mode_enabled))
    /// changes no restart, which this method alone sets: such an encoder is given
    /// [`PrimitiveRestart::AllOnesInLists`] at its start and for `setPrimitiveRestartEnabled:` with
    /// `YES`, [`PrimitiveRestart::IndexInLists`] for a `YES` and an index, and
    /// [`PrimitiveRestart::Never`] for a `NO` of either method, whatever its index. Patches never
    /// restart. The commands of an indirect command buffer restart at all ones, their strips alone,
    /// whatever the encoder has here, [`PrimitiveRestart::Never`] too, as Metal's do.
    ///
    /// Nothing is recorded for a restart until a draw that restarts comes under it, and nothing ever
    /// for [`PrimitiveRestart::AllOnes`].
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::PrimitiveRestartIndex`] for an index below `0xffff`, of
    /// strips or of lists too, on a device without `VK_EXT_primitive_restart_index`
    /// ([`Device::supports_primitive_restart_index`](crate::Device::supports_primitive_restart_index)),
    /// the encoder's restart unchanged. An index from there to `0xfffffffe` is the all-ones one of
    /// 16-bit indices, so the draw that would restart at it in 32-bit ones refuses it there.
    /// [`Gap::Draw`] of [`DrawKind::PrimitiveRestartInLists`] for either value for lists, whatever
    /// its index, on a device that restarts no list
    /// ([`Device::supports_primitive_restart_in_lists`](crate::Device::supports_primitive_restart_in_lists)),
    /// the encoder's restart unchanged.
    pub fn set_primitive_restart(&mut self, restart: PrimitiveRestart) -> Result<(), Error> {
        if restart.in_lists() && !self.core.capabilities.primitive_restart_in_lists {
            return Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::PrimitiveRestartInLists,
            }));
        }
        if restart.own(IndexType::UInt16).is_some() && self.core.restart_index.is_none() {
            return Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::PrimitiveRestartIndex,
            }));
        }
        self.restart = restart;
        Ok(())
    }

    /// The static precision note of a draw through a depth range twin, under a viewport depth
    /// range past `[0, 1]` that the draw's depth attachment or fragment function reads
    /// ([`set_viewport`](Self::set_viewport)), on every device: the twin's vertex function stores
    /// `znear * w + (zfar - znear) * z`, which the device divides by `w`, where Metal's viewport
    /// transform computes `znear + z / w * (zfar - znear)`, so the depth may differ from Metal's in
    /// its last bits ([`PrecisionNote::DeviceArithmetic`], which the twin's modules carry too).
    pub const DEPTH_RANGE_NOTE: PrecisionNote = PrecisionNote::DeviceArithmetic;

    /// The static precision note of a draw through a viewport twin, under a viewport Vulkan takes
    /// no form of ([`set_viewport`](Self::set_viewport)), on every device: the twin's vertex
    /// function scales and offsets its position's x and y into the clip space of the viewport the
    /// draw records, which the device's viewport transform then maps, where Metal's maps them once,
    /// so a vertex may land a last bit off Metal's ([`PrecisionNote::DeviceArithmetic`], which the
    /// twin's modules carry too).
    pub const VIEWPORT_NOTE: PrecisionNote = PrecisionNote::DeviceArithmetic;

    /// The static precision note of a draw of triangles under a depth bias
    /// ([`set_depth_bias`](Self::set_depth_bias)).
    pub const DEPTH_BIAS_NOTE: PrecisionNote = PrecisionNote::DeviceDepthBias;

    /// `setDepthBias:slopeScale:clamp:`: the constant bias, the slope scale and the clamp, as
    /// given. A draw of triangles is biased where the bias or the slope scale is not zero, and a
    /// draw of lines or points never, a mesh function's alike, as Metal biases triangles alone.
    /// Metal's default is no bias. A positive clamp bounds the bias from above and a negative one
    /// from below, and a clamp of 0 bounds nothing, as Metal's and Vulkan's `depthBiasClamp` alike.
    /// The slope measure, and a fixed-point attachment's unit, are the device's; Apple states
    /// neither ([`DEPTH_BIAS_NOTE`](Self::DEPTH_BIAS_NOTE)). A biased depth past the viewport's
    /// depth range is undefined in Vulkan.
    ///
    /// A bias equal to the one set already records nothing.
    pub fn set_depth_bias(&mut self, depth_bias: f32, slope_scale: f32, clamp: f32) {
        if [depth_bias, slope_scale, clamp] != self.depth_bias {
            self.depth_bias = [depth_bias, slope_scale, clamp];
            self.dirty |= BIAS;
        }
    }

    /// The static precision note of a draw of lines or a line strip, of a draw of triangles
    /// under the `Lines` fill mode ([`set_triangle_fill_mode`](Self::set_triangle_fill_mode)), and
    /// of a mesh draw whose mesh function emits lines (`topology::line`), on every device and at
    /// every line width ([`set_line_width`](Self::set_line_width)): the line's pixels, across its
    /// width too, are the device's line rule's ([`PrecisionNote::DeviceLineRasterization`]).
    pub const LINE_NOTE: PrecisionNote = PrecisionNote::DeviceLineRasterization;

    /// `setTriangleFillMode:` for the encoder's later draws: `Fill`, Metal's default, `Lines`,
    /// each triangle's edges drawn as lines of the encoder's line width, by the rule its
    /// lines are ([`LINE_NOTE`](Self::LINE_NOTE)), or `Points`, the raw value 2 that no SDK header
    /// declares and Apple's OpenGL sends, each triangle's vertices drawn as points of one pixel,
    /// whatever `[[point_size]]` its function writes, each fragment reading the triangle's flat
    /// inputs and primitive ID. Both cull the triangle first, and each draws through a `VkPipeline`
    /// of the draw's class made for it by the content's first draw under it. Draws of lines and
    /// points take no fill mode, as in Metal. On a device without it
    /// ([`Device::supports_triangle_fill_mode`](crate::Device::supports_triangle_fill_mode))
    /// `Points` is taken as `Fill`, which Metal draws under it on some Macs
    /// (docs/ACCEPTED-DIFFERENCES.md).
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::FillMode`] for `Lines` on a device without
    /// `fillModeNonSolid` (`floor`'s fill modes); the encoder's mode is unchanged.
    pub fn set_triangle_fill_mode(&mut self, mode: TriangleFillMode) -> Result<(), Error> {
        let profile = self.core.translator.profile();
        let taken = state::polygon_mode(mode, profile).is_ok();
        let polygon = match (mode, taken) {
            (TriangleFillMode::Fill, _) | (TriangleFillMode::Points, false) => Polygon::Fill,
            (TriangleFillMode::Lines, true) => Polygon::Edges,
            (TriangleFillMode::Points, true) => Polygon::Vertices,
            _ => {
                return Err(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::FillMode,
                }))
            }
        };
        self.set_raster(Raster {
            polygon,
            ..self.raster
        });
        Ok(())
    }

    /// The static precision note of a `Boolean` or `Counting` visibility result
    /// ([`set_visibility_result_mode`](Self::set_visibility_result_mode)).
    pub const VISIBILITY_NOTE: PrecisionNote = PrecisionNote::DeviceOcclusionCount;

    /// `setVisibilityResultMode:offset:`: from the next draw, the encoder's draws count the
    /// samples that pass the depth and stencil tests into the 8 bytes at `offset` of the pass's
    /// visibility result buffer, until the next mode set or the encoder's end; `Disabled`, Metal's
    /// default, counts none, at any offset, with or without a buffer. Each `Boolean` or `Counting`
    /// mode set counts its draws in occlusion queries, a `Counting` mode's precise
    /// (`crate::visibility`): one begun in the rendering before its first draw and ended there as
    /// the next mode set or the encoder's end ends it, and where a command ends the rendering while
    /// it counts (a memory barrier after
    /// draws that wrote memory, a draw that moves an attachment to the feedback layout or copies
    /// first), that query ended before it and the next begun at the mode's next draw
    /// ([`Metrics::visibility_queries_split`](crate::Metrics::visibility_queries_split)), as
    /// before a by-region barrier inside the rendering that a read at the fragments' own pixels
    /// takes, so no query spans a barrier inside the rendering. Where no memory is left for such a
    /// split, the call that needed it answers the error once its own work is recorded, and the
    /// mode ends there: its result holds the draws before it. On a
    /// device without `VK_EXT_shader_stencil_export`, the rendering ends before a draw whose
    /// fragment function writes `[[stencil]]` and behind it, and no query counts the draws that
    /// store its outputs, nor a run of the draw beside its own
    /// ([`Metrics::stencil_bit_draws`](crate::Metrics::stencil_bit_draws)). Its
    /// result, 64 bits, is the sum of its queries' counts, written at the offset after the
    /// rendering ends; a mode with no draw counts 0. A `Boolean` mode's is nonzero exactly where a
    /// sample passed, and is no count ([`VisibilityResultMode::Boolean`]). Which samples a device
    /// counts is its own ([`VISIBILITY_NOTE`](Self::VISIBILITY_NOTE)). In a pass whose
    /// `visibilityResultType` is `Reset` the result replaces the word; in an `Accumulate` pass a
    /// `Counting` result is added to the word's low 32 bits, which wrap, its high 32 bits kept, and
    /// a `Boolean` one is ORed into the word
    /// ([`VisibilityResultType::Accumulate`]). The first
    /// such mode of the encoder records the copies a texture over the buffer in an image of its
    /// own owes before the buffer is written (`crate::over`), ending the rendering to record them.
    ///
    /// Err, for `Boolean` and `Counting`, the encoder's mode unchanged:
    /// [`Refusal::NoVisibilityResultBuffer`]; [`Refusal::VisibilityResultOffset`] for an offset
    /// that is not a multiple of 8 or whose 8 bytes run past the buffer;
    /// [`Refusal::ArgumentPlace`] for an offset at a byte of the buffer's allocation that is not a
    /// multiple of 8; [`Refusal::VisibilityResultOffsetTaken`]; [`Error::Vulkan`] where the device
    /// makes no query pool, the ring takes no page for an `Accumulate` pass's sum or the command
    /// buffer cannot record; [`Error::Translation`] or [`Error::Vulkan`] where an `Accumulate`
    /// pass's sum kernel cannot be made.
    pub fn set_visibility_result_mode(
        &mut self,
        mode: VisibilityResultMode,
        offset: u64,
    ) -> Result<(), Error> {
        if mode == VisibilityResultMode::Disabled {
            // A mode's query ends inside the rendering, begun for it where no draw began it.
            if self.results.open() {
                self.rendering();
            }
            // SAFETY: the command buffer is inside the pass's rendering where a segment is open,
            // and keeps the query's pool until it retires.
            unsafe { self.results.end(&self.core.device, self.command) };
            return Ok(());
        }
        {
            let Some(buffer) = &self.visibility else {
                return Err(Error::Refused(Refusal::NoVisibilityResultBuffer));
            };
            let length = buffer.length();
            if !offset.is_multiple_of(8) || offset.checked_add(8).is_none_or(|end| end > length) {
                return Err(Error::Refused(Refusal::VisibilityResultOffset {
                    offset,
                    length,
                }));
            }
            buffer.argument_place(offset, 8)?;
        }
        if self.results.taken(offset) {
            return Err(Error::Refused(Refusal::VisibilityResultOffsetTaken {
                offset,
            }));
        }
        if self.results.is_empty() {
            self.results_owed()?;
        }
        let query = self.building().take_query()?;
        // The mode before ends inside the rendering, begun for it where no draw began it.
        if self.results.open() {
            self.rendering();
        }
        let building = recording(&mut self.building);
        let counted = mode == VisibilityResultMode::Counting;
        // SAFETY: as above.
        unsafe {
            (self.results).start(building, &self.core, self.command, (offset, query, counted))
        }
    }

    /// Before the encoder's first `Boolean` or `Counting` mode, while no query counts its draws:
    /// the copies that the visibility result buffer's write at the pass's end needs first, of
    /// textures over it in images of their own and over its device copy (`crate::over`), each
    /// recorded between the rendering's end and its new beginning; nothing where none is owed. The
    /// write is noted here for the textures over its device copy.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    fn results_owed(&mut self) -> Result<(), Error> {
        match self.visibility.clone() {
            Some(buffer) => self.buffer_owed(&*buffer, self.results_access()),
            None => Ok(()),
        }
    }

    /// Before a command of the pass that is no draw reaches `buffer`: the copies it needs first, of
    /// textures over the buffer in images of their own and over its device copy
    /// ([`overs_between`](Self::overs_between)); nothing where none is owed.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    fn buffer_owed(&mut self, buffer: &impl BufferObject, access: Access) -> Result<(), Error> {
        let Some(building) = self.building.as_deref_mut() else {
            return Ok(());
        };
        let reached = [(Reached::Buffer(buffer.span()), access)];
        let copies = building.overs_owed(reached, Outside::Nothing);
        let mut sides = over::Sides::default();
        building.managed_reach(buffer, access, &mut sides.backs);
        if access.writes() {
            building.device_written(buffer);
        }
        self.overs_between(copies, sides)
    }

    /// Records `copies` and `sides`, those a command of the pass needs first of textures over
    /// buffers in images of their own (`crate::over`), between the rendering's end and its new
    /// beginning, or before it; nothing where there are none. One whose image the pass renders
    /// takes it from the layout the pass holds it in and leaves it there ([`Pass::hold`]).
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    fn overs_between(
        &mut self,
        mut copies: over::Copies,
        mut sides: over::Sides,
    ) -> Result<(), Error> {
        if copies.is_empty() && sides.is_empty() {
            return Ok(());
        }
        self.shadows_written();
        let took = !copies.back.is_empty() || !sides.backs.is_empty();
        let loaded = self.copies_load(&copies, &sides);
        let done = self.interrupt(loaded, |building, _, pass| {
            let owned = copies.back.iter_mut().chain(&mut copies.into);
            let backs = sides.backs.iter_mut().map(|(_, copy, _)| copy);
            pass.hold(owned.chain(backs).chain(&mut sides.into));
            building.record_overs(copies)?;
            building.managed_sides(sides)
        });
        self.took_back |= took;
        done
    }

    /// How the pass's visibility results reach its buffer: written, and in an `Accumulate` pass
    /// read first, each result added or ORed into its word.
    fn results_access(&self) -> Access {
        match self.results.accumulates() {
            true => Access::ReadWrite,
            false => Access::Write,
        }
    }

    /// After the pass's rendering ends: each visibility result written into the buffer
    /// (`crate::visibility`), as a blit's copy writes it, for textures over it in images of their
    /// own, and for the host where it is Shared; before the pass's
    /// second barrier, which orders the writes before every later command. Behind a barrier of
    /// every stage first where the passes before may still run (`beside`): one may read the words.
    ///
    /// The pass's other writes after its rendering need no such barrier here. A pass that resolves,
    /// or that stores a stand-in or an image of floats, never begins beside another
    /// ([`beside`](Self::beside)); the copies of a texture over a buffer have a barrier of their
    /// own (`crate::over`).
    fn copy_results(&self, building: &mut Building, beside: bool) {
        let Some(buffer) = &self.visibility else {
            return;
        };
        if self.results.is_empty() {
            return;
        }
        let (range, at) = buffer.device_range();
        let address = BufferObject::gpu_address(&**buffer);
        // A write of the heap memory it lies in, which leaves each texture over the same bytes
        // stale (`crate::alias`). A buffer moves nothing.
        if building.aliased() {
            let result = std::iter::once((buffer.placement(), self.results_access()));
            let uses = building.heap_uses(result);
            if !uses.is_empty() {
                building.alias_marks(&uses);
            }
        }
        if beside && building.order(self.command, &[], Metric::OtherBarriers) {
            building.reached();
        }
        // SAFETY: every segment ended; the command buffer is the current segment's, records
        // outside any rendering and keeps the buffer until it retires; each offset was checked a
        // multiple of 8 in its allocation, its 8 bytes in the buffer
        // (`set_visibility_result_mode`).
        unsafe { (self.results).write(building, &self.core, self.command, (range, at, address)) };
        building.overs_after(
            [(Reached::Buffer(buffer.span()), self.results_access())],
            false,
        );
        if buffer.is_shared() {
            building.wrote_host();
        }
        building.wrote_buffer(&**buffer);
    }

    /// `setDepthClipMode:` for the encoder's later draws: `Clip`, Metal's default, or `Clamp`,
    /// which keeps what lies past the near and far planes and clamps its depth to the viewport's
    /// range, the device's own depth clamp (`depthClamp`, Floor), through a `VkPipeline` of the
    /// draw's class made for it by the content's first draw under it.
    ///
    /// Err: [`Error::Translation`] where the translator maps no depth clamp for the device, which
    /// the floor's `depthClamp` leaves to no device.
    pub fn set_depth_clip_mode(&mut self, mode: DepthClipMode) -> Result<(), Error> {
        let profile = self.core.translator.profile();
        let clamp = state::depth_clamp_enable(mode, profile).map_err(Error::translation)?;
        self.set_raster(Raster {
            clip: DepthClip::of(clamp, self.raster.clip.open_gl()),
            ..self.raster
        });
        self.route_draws();
        // A depth range twin's draws push and record another range in the other mode.
        if self.fold.depth() {
            self.push_filled = false;
            self.dirty |= VIEWPORT;
        }
        Ok(())
    }

    /// `setViewports:count:`: 1 to 16 viewports, each as [`set_viewport`](Self::set_viewport)
    /// takes it. A vertex function's `[[viewport_array_index]]` selects one per primitive (the
    /// floor's `multiViewport` and `shaderOutputViewportIndex`), viewport 0 for an index at or past
    /// the count, as Metal draws it; a draw of any other function takes viewport 0. Each viewport's
    /// scissor is the rectangle of its index, the one rectangle where one is set, and none past the
    /// rectangles set where several are, each cut to the pixels its viewport covers. Metal requires
    /// one index at every vertex of a primitive; where a function writes several, the viewport is
    /// the device's choice.
    ///
    /// Err: as [`set_viewport`](Self::set_viewport) for any of them, the encoder's viewports
    /// unchanged; [`Gap::Draw`] of [`DrawKind::Viewports`] for none or more than 16.
    pub fn set_viewports(&mut self, viewports: &[Viewport]) -> Result<(), Error> {
        if viewports.is_empty() || viewports.len() > MAX_VIEWPORTS {
            return Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::Viewports,
            }));
        }
        let mut mapped = 0;
        let mut checked = Vec::with_capacity(viewports.len());
        for (at, viewport) in viewports.iter().enumerate() {
            let (viewport, maps) = self.checked(*viewport)?;
            checked.push(viewport);
            mapped |= u16::from(maps) << at;
        }
        if *self.viewports == *checked {
            self.building().count(Metric::RepeatedStateSets);
            return Ok(());
        }
        self.viewports_set(Several::of(checked), mapped);
        Ok(())
    }

    /// `setScissorRects:count:`: 1 to 16 rectangles, each cut as
    /// [`set_scissor_rect`](Self::set_scissor_rect) cuts it, the scissors of the viewports of
    /// their indices ([`set_viewports`](Self::set_viewports)).
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::Viewports`] for none or more than 16.
    pub fn set_scissor_rects(&mut self, rects: &[ScissorRect]) -> Result<(), Error> {
        if rects.is_empty() || rects.len() > MAX_VIEWPORTS {
            return Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::Viewports,
            }));
        }
        let cut: Vec<_> = rects.iter().map(|rect| self.cut(*rect)).collect();
        if *self.scissors == *cut {
            self.building().count(Metric::RepeatedStateSets);
            return Ok(());
        }
        self.scissors = Several::of(cut);
        self.dirty |= SCISSOR;
        Ok(())
    }

    /// `setColorStoreAction:atIndex:`: the store action of the colour attachment at `index`, which
    /// its pass left `Unknown`. The pass keeps the texels even for a `DontCare`, one of the
    /// outcomes Metal allows. An attachment with a resolve texture still resolves into it.
    /// A late change also keeps the samples of a transient colour across its final resolve.
    /// An index with no attachment is nothing to store.
    ///
    /// Err: [`Refusal::ResolveTexture`] for an action that
    /// resolves an attachment with no resolve texture; [`Gap::RenderPass`] of
    /// [`RenderPassKind::LateStore`] for one that does not, of
    /// an attachment with one; of [`RenderPassKind::StoreAction`]
    /// for `CustomSampleDepthStore`.
    pub fn set_color_store_action(
        &mut self,
        action: StoreAction,
        index: usize,
    ) -> Result<(), Error> {
        later_store(action, self.pass.colors.get(index).and_then(Option::as_ref))?;
        // A late override can request StoreAndMultisampleResolve even after a draw.
        self.discard = false;
        Ok(())
    }

    /// `setDepthStoreAction:`: the store action of the depth attachment, as
    /// [`set_color_store_action`](Self::set_color_store_action)'s.
    ///
    /// Err: as [`set_color_store_action`](Self::set_color_store_action).
    pub fn set_depth_store_action(&mut self, action: StoreAction) -> Result<(), Error> {
        later_store(action, self.pass.depth.as_ref())?;
        if self.pass.depth.is_some() {
            self.discard = false;
        }
        Ok(())
    }

    /// `setStencilStoreAction:`: the store action of the stencil attachment, as
    /// [`set_color_store_action`](Self::set_color_store_action)'s.
    ///
    /// Err: as [`set_color_store_action`](Self::set_color_store_action).
    pub fn set_stencil_store_action(&mut self, action: StoreAction) -> Result<(), Error> {
        later_store(action, self.pass.stencil.as_ref())?;
        if self.pass.stencil.is_some() {
            self.discard = false;
        }
        Ok(())
    }

    /// `memoryBarrierWithScope:afterStages:beforeStages:` and
    /// `memoryBarrierWithResources:count:afterStages:beforeStages:`: after a draw of the encoder
    /// that wrote memory, the rendering ends, one global memory barrier is recorded, and the
    /// rendering begins again, loading what it stored. After draws that wrote none, the next draw
    /// whose functions write memory does so before it, as those draws may read what it writes, and
    /// so does the next that writes a colour one of them read through the feedback loop beyond its
    /// fragments' own pixels; where no such draw comes, nothing is recorded for it. After draws that only rendered, where the
    /// pass moved an image to the feedback layout, the barrier is owed to the next draw that reads
    /// an attachment through the loop, which records it first: by region inside the rendering
    /// for a read at its fragments' own pixels alone, else the rendering ended around a global
    /// one (the module's documentation); otherwise nothing is recorded, as everything before the
    /// pass is ordered before it and no draw reads an attachment before a move that orders
    /// everything before it. On a device without the feedback loop, after draws, what each
    /// shadow holds is out of date where the draws rendered since the last barrier, or, where one
    /// may have written the image other than as its attachment, it holds nothing, so the next
    /// draw that reads an attachment copies what it reads of that again (`crate::shadow`), and
    /// the next that reads one in place records a by-region barrier first.
    ///
    /// The next draw that reads through an address outside its slots and declared resources first
    /// takes each attachment over a Shared buffer in an image of its own back into its buffer
    /// (`crate::over`).
    ///
    /// Where a visibility result's query counts the draws, the rendering's end ends it, and the
    /// mode's next draw begins the next (`crate::visibility`).
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record, or where the device makes no
    /// query pool or the ring takes no page for a split query; [`Error::Translation`] or
    /// [`Error::Vulkan`] where the visibility results' sum kernel cannot be made.
    pub fn memory_barrier(&mut self) -> Result<(), Error> {
        self.planes_late |= self.planes_drawn();
        self.order_draws()
    }

    /// `memoryBarrierWithScope:afterStages:beforeStages:`, which takes no stages here: a
    /// [`memory_barrier`](Self::memory_barrier), which orders every access of the encoder's draws
    /// so far before its later ones, whatever `scope` names. Metal orders the writes to resources
    /// of the types in the scope alone, so a program whose scope leaves out what a later draw
    /// reads has no order Metal promises, though this barrier gives one. The scope tells one thing
    /// apart: a later draw's read of planes that hold what the pass rendered only after its end
    /// ([`AttachmentReadCause::StoredPlane`], [`AttachmentReadCause::StandIn`]) is refused behind a
    /// scope with [`BarrierScope::RENDER_TARGETS`] after a draw of the pass, and behind any other
    /// reads what they held before the pass, as with no barrier. The deprecated `textureBarrier` is
    /// a barrier of that scope.
    ///
    /// Err: as [`memory_barrier`](Self::memory_barrier).
    pub fn memory_barrier_with_scope(&mut self, scope: BarrierScope) -> Result<(), Error> {
        self.planes_late |= self.planes_drawn() && scope.contains(BarrierScope::RENDER_TARGETS);
        self.order_draws()
    }

    /// `memoryBarrierWithResources:count:afterStages:beforeStages:`, which takes no stages here: as
    /// [`memory_barrier_with_scope`](Self::memory_barrier_with_scope), where a texture of
    /// `resources` over bytes an attachment of the pass renders stands for the render targets of a
    /// scope.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's resource, with no barrier; else as
    /// [`memory_barrier`](Self::memory_barrier).
    pub fn memory_barrier_with_resources(
        &mut self,
        resources: &[Resource<'_>],
    ) -> Result<(), Error> {
        let mut rendered = false;
        for resource in resources {
            let of_device = match *resource {
                Resource::Buffer(buffer) => buffer.is_of(&self.core),
                Resource::Texture(texture) => {
                    let bytes = texture.texel_bytes_in();
                    rendered |= self.pass.targets().any(|t| bytes.meet(&t.texture));
                    texture.is_of(&self.core)
                }
                Resource::IndirectCommandBuffer(commands) => commands.is_of(&self.core),
            };
            if !of_device {
                return Err(Error::Refused(Refusal::OtherDevice));
            }
        }
        self.planes_late |= self.planes_drawn() && rendered;
        self.order_draws()
    }

    /// Whether a draw of the pass so far may have rendered an attachment whose planes its end alone
    /// writes: one of this rendering, or of a piece ahead of it.
    fn planes_drawn(&self) -> bool {
        self.pass_drew || self.pass.ahead
    }

    /// Orders the encoder's draws so far before its later ones, as
    /// [`memory_barrier`](Self::memory_barrier) states.
    fn order_draws(&mut self) -> Result<(), Error> {
        self.building().overs_attachments_ordered();
        self.contents_ordered = true;
        self.undefined = vk::ImageAspectFlags::empty();
        if self.drew {
            for shadowed in &mut self.shadowed {
                shadowed.barrier();
            }
            self.pixel_owed = true;
            let beyond = std::mem::replace(&mut self.read_beyond, 0);
            self.read_alone |= std::mem::take(&mut self.sampled_alone) | beyond;
            self.beyond_owed |= beyond != 0;
        }
        if self.wrote {
            self.ordered()?;
            // Told to the shadows above, and ordered.
            self.drew = false;
            return Ok(());
        }
        self.read_before |= self.drew;
        self.owed |= self.drew && !self.moved.is_empty();
        Ok(())
    }

    /// Whether the pass can read a colour in place through an input attachment,
    /// including where the first such read changes the rendering's form.
    fn own_inputs(&self) -> bool {
        (self.pass.objects.as_ref()).is_some_and(|objects| objects.inputs())
    }

    /// A draw that reads no attachment, or none in place or through a shadow: its push bytes name
    /// every texture's own element.
    #[inline]
    fn clear_attachment_reads(&mut self) {
        if !self.shadow_slots.is_empty() || self.in_place.reads() {
            self.shadow_slots.clear();
            self.in_place = InPlace::default();
            self.push_filled = false;
        }
    }

    /// Before a draw whose pipeline takes set 3 (`Draws::inputs`): the pass's set 3 written where
    /// it is not yet. Every such draw binds it, whether or not its reads go in place, as its
    /// fragment function uses the set statically (`VUID-vkCmdDraw-None-08600`).
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool for set 3.
    fn inputs_written(&mut self) -> Result<(), Error> {
        let core = &*self.core;
        let building = recording(&mut self.building);
        if self.inputs.is_none() {
            let set = building.input_set(core)?;
            // Keep the holes in the pass's colours, including through its second planes.
            let views = self
                .pass
                .input_colors(core.capabilities.in_place_colors)
                .map(|target| {
                    target
                        .filter(|t| crate::render_pass::own_input(t))
                        .map(|t| t.attachment.view)
                });
            with_input_writes(set, views, |writes| {
                // SAFETY: the set is the command buffer's, which no pending work names. It keeps
                // the pass's attachments and their views until it retires.
                unsafe { core.device.update_descriptor_sets(writes, &[]) };
            });
            self.inputs = Some(set);
            self.inputs_bound = false;
        }
        Ok(())
    }

    /// Whether a by-region barrier orders a read at a fragment's own pixel after every earlier
    /// write of the pass at that pixel: in a pass of one layer and one sample, whose framebuffer
    /// regions are each one pixel. In a layered pass the layer a texture's read reaches is not its
    /// fragment's alone, and in a multisampled one the sample a read reaches is not its own
    /// alone, so a read there orders as one beyond its pixel does.
    fn pixel_regions(&self) -> bool {
        self.pass.layers == 1 && self.fetch_regions()
    }

    /// Whether a by-region barrier orders a colour read (`[[color(n)]]`) after every earlier write
    /// of the pass at its pixel: in a pass of one sample, layered or not. Such a read reaches its
    /// fragment's own layer, and "each region in that dependency covers a single (x,y,layer)
    /// position" (vkspec 1.4.366, 7.1.4, Framebuffer Region Dependencies).
    fn fetch_regions(&self) -> bool {
        self.pass.samples == vk::SampleCountFlags::TYPE_1
    }

    /// Before a draw that reads at its fragments' own pixels alone what draws Metal orders before
    /// it rendered: where such draws came since the last barrier (`pixel_owed`), one barrier inside
    /// the rendering from the colour attachments' writes to the fragment shader's `read`s, by
    /// region, and before a read in place the same after the clear the rendering began with. So
    /// Vulkan orders an earlier draw's writes of a pixel, or the clear's, before a later draw's
    /// reads of it, and the rendering goes on. In a render pass object's subpass, the subpass's
    /// dependency on itself allows it (`crate::render_pass`), before a read in place through an
    /// input attachment. In a dynamic rendering, on a device with the attachment feedback loop,
    /// `dynamicRenderingLocalRead`, enabled with the loop, allows it, before a read through the
    /// loop: a global memory barrier, never an image barrier, as the image the draw reads is in the
    /// feedback layout. Counted in [`Metrics::in_pass_barriers`](crate::Metrics::in_pass_barriers).
    /// It orders every pixel of the pass, so what draws rendered before it
    /// (`drawn_since`) is told to no later read.
    ///
    /// A visibility result's query that counts the draws ends before the barrier, its result
    /// summed, and the draw begins the mode's next query after it
    /// ([`Metrics::visibility_queries_split`](crate::Metrics::visibility_queries_split)), so no
    /// query spans a barrier inside the rendering. Vulkan's query counts across one ("When an
    /// occlusion query begins, the count of passing samples always starts at zero. For each
    /// drawing command, the count is incremented as described in Sample Counting.", vkspec
    /// 1.4.366, Occlusion Queries). On the Apple M3 Max under KosmicKrisp (Mesa 26.3.1), whose
    /// `kk_CmdPipelineBarrier2` (`kk_cmd_buffer.c`, read) ends its Metal render encoder at a
    /// barrier inside a rendering from attachment writes to texture reads and begins another, a
    /// query across two such barriers reported 64 samples where Metal writes 192, the last of
    /// three draws' alone (the Metal conformance suite's `visibility-across-fetches`). The split
    /// exists for that alone; it is deleted, not switched, once the KosmicKrisp the tests run
    /// counts across such a barrier.
    ///
    /// Err: [`Error::Translation`] or [`Error::Vulkan`] where the visibility results' sum kernel
    /// cannot be made; [`Error::Vulkan`] where the ring takes no page for the sum.
    fn pixel_ordered(&mut self, read: vk::AccessFlags2) -> Result<(), Error> {
        if !self.pixel_owed {
            return Ok(());
        }
        self.region_barrier(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(read),
        )?;
        self.pixel_owed = false;
        self.cleared = 0;
        self.unordered = 0;
        self.drawn_since.clear();
        Ok(())
    }

    /// Notes where a draw that writes the colours of `written` renders in a pass that moved an image
    /// to the feedback layout: the bounds of the encoder's scissors, or nothing where the draw is
    /// `hidden`.
    // Out of line: as `region_barrier`, no part of a draw in a pass that moved none.
    #[inline(never)]
    fn drew_colors(&mut self, written: u8, hidden: bool) {
        if self.moved.is_empty() || written == 0 || hidden {
            return;
        }
        let [x, y] = self.drawn_over(self.viewports.len());
        let area = Area {
            level: 0,
            layers: [0, 1],
            x,
            y,
        };
        if !area.is_empty() {
            shadow::add(&mut self.drawn_since, area);
        }
    }

    /// Whether the draw being recorded, one that reads at its fragments' own pixels, may read one a
    /// draw since the pass's last barrier rendered. Vulkan's feedback loop holds a read and a write
    /// of an attachment apart pixel by pixel ("the overlap is defined to occur at a per-pixel
    /// granularity", vkspec 1.4.366, 8.10.2), so a draw whose fragments lie elsewhere needs no
    /// barrier. The rectangle read is the draw's, a pixel wider each way for its helper
    /// invocations, which run at "neighboring framebuffer locations" (9.27.9).
    fn near_drawn(&self) -> bool {
        let drawn = self.drawn_over(self.viewports.len());
        let read = shadow::own_pixel(0, 0, self.pass.area, drawn);
        (self.drawn_since.iter()).any(|area| !area.meet(&read).is_empty())
    }

    /// Records `barrier`, between the colour attachments' output and the fragment shader, by region
    /// inside the pass's rendering, a visibility result's query that counts the draws split around
    /// it.
    ///
    /// Err: as [`pixel_ordered`](Self::pixel_ordered).
    fn region_barrier(&mut self, barrier: vk::MemoryBarrier2<'_>) -> Result<(), Error> {
        let core = &*self.core;
        let building = recording(&mut self.building);
        if self.results.counting() {
            self.results.split(building, core)?;
            // SAFETY: the command buffer is inside the pass's rendering (below), and keeps the
            // query's pool until it retires.
            unsafe { self.results.pause(building, &core.device, self.command) };
        }
        let barrier = [barrier];
        let dependency = vk::DependencyInfo::default()
            .dependency_flags(vk::DependencyFlags::BY_REGION)
            .memory_barriers(&barrier);
        // SAFETY: the command buffer is inside the pass's rendering: an earlier draw, which a
        // memory barrier or a colour read followed, or that read a colour this one writes, began
        // it, or, before a read in place, this one did, and nothing ended it since without
        // beginning it again. In a render pass object's subpass, one of its dependencies on itself
        // has these scopes, by region
        // (`VUID-vkCmdPipelineBarrier2-None-07889`). In a dynamic rendering the device enabled
        // `dynamicRenderingLocalRead` (`VUID-vkCmdPipelineBarrier2-None-09553`,
        // `-None-09586`), both stages are framebuffer-space stages (`-srcStageMask-09556`,
        // `-None-07890`) and the dependency is by region (`-dependencyFlags-07891`). The barrier is
        // a global memory barrier: an image barrier inside a rendering begun with
        // `vkCmdBeginRendering` must name an attachment of it in the general or the local read
        // layout (`VUID-vkCmdPipelineBarrier2-image-09555`), and the read attachment is in the
        // feedback layout; Vulkan's feedback loop lets a barrier inside the rendering order its
        // writes before a read other than as an attachment ("Synchronization Options").
        unsafe { core.device.cmd_pipeline_barrier2(self.command, &dependency) };
        building.count(Metric::OtherBarriers);
        building.count(Metric::InPassBarriers);
        Ok(())
    }

    /// Before a draw that writes the Metal colours of `written`, bit `c` for colour `c`: where a
    /// draw that wrote no colour read one of them at its fragments' own pixels, in place or
    /// through the feedback loop, and Metal orders that read first (`read_alone`), one barrier
    /// inside the rendering from the fragment shader to the colour attachments' writes, by region:
    /// an execution dependency alone, which is all a write after a read needs. In a layered or a
    /// multisampled pass, whose regions order no such read
    /// ([`pixel_regions`](Self::pixel_regions)), the rendering ended around a global one; and so
    /// where a draw, whatever it wrote, read one of the pass's colours through the loop other than
    /// there and a memory barrier followed it (`beyond_owed`).
    ///
    /// A draw that writes a colour owes none. Its fragment's shader runs before the fragment's own
    /// colour writes, and rasterization order puts those before a later fragment's at the pixel,
    /// whichever attachment each writes ("Blending, logic operations, and color writes" are in
    /// that order for each primitive, vkspec 1.4.366, 34.3, Rasterization Order). A draw that
    /// writes none has no such operation, and "Most operations in the fragment shader are not
    /// performed in rasterization order" (Fragment Shader Interlock): on a Radeon RX 7900 XTX (Mesa
    /// 26.3.2) a later draw's writes reached such a draw's reads. One that writes depth or
    /// stencil alone owes the barrier too: the specification orders those writes among
    /// primitives, and does not name a depth write before another primitive's colour write.
    ///
    /// The barrier splits a visibility result's query and is counted as
    /// [`pixel_ordered`](Self::pixel_ordered)'s is.
    ///
    /// Err: as [`pixel_ordered`](Self::pixel_ordered).
    fn writes_ordered(&mut self, written: u8) -> Result<(), Error> {
        if self.read_alone & written == 0 {
            return Ok(());
        }
        if self.beyond_owed || !self.pixel_regions() {
            return self.ordered();
        }
        // The subpass's second dependency on itself (`crate::render_pass`), or a dynamic
        // rendering's local reads, allow it.
        self.region_barrier(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
        )?;
        self.read_alone = 0;
        Ok(())
    }

    /// The pass writes memory outside its draws, a copy of a texture over a buffer or of a
    /// Managed buffer (`crate::over`) or a move of a heap texture an alias left stale
    /// (`crate::alias`), which may reach an image a draw reads through its shadow: every shadow
    /// holds nothing from the next memory barrier (`crate::shadow`).
    fn shadows_written(&mut self) {
        for shadowed in &mut self.shadowed {
            shadowed.held.written();
        }
    }

    /// Where a copy back the encoder's work took before or inside its rendering left the pass's
    /// attachments and resolve textures behind (`took_back`), the command that writes them next
    /// marks them written again ([`attachments_written`](Self::attachments_written)): a draw that
    /// rasterizes, the rendering's begin where its load clears an attachment or does not care
    /// for one, and its end where it resolves. An encoder whose work writes none of them after
    /// the copy back owes none again: its images are as the copy back left its buffers.
    #[inline]
    fn written_again(&mut self) {
        if self.took_back {
            self.took_back = false;
            self.attachments_written();
        }
    }

    /// After copies back the encoder's work took, at the next command that writes the pass's
    /// attachments ([`written_again`](Self::written_again)): the rendering writes its attachments
    /// and resolve textures again, so each over a buffer in an image of its own is ahead of its
    /// buffer once more and owes its copy back at the segment's end (`crate::over`), as the pass's
    /// begin marked it, and each over a Managed buffer's device copy owes its copy back again. A
    /// copy back that took one leaves it so no longer.
    fn attachments_written(&mut self) {
        let pass = &self.pass;
        let building = recording(&mut self.building);
        let resolves = || (pass.resolving.then(|| pass.resolves()).into_iter()).flatten();
        let textures = || {
            (pass
                .targets()
                .filter(|t| t.ycbcr.is_none())
                .map(|t| &t.texture))
            .chain(resolves().map(|r| &r.texture))
        };
        let reached = textures().map(|texture| {
            let reached = area(TextureObject::object(texture), pass.reach);
            (reached, Access::ReadWrite)
        });
        building.overs_attached(reached);
        for texture in textures() {
            building.wrote_texture_managed(texture);
        }
    }

    /// Changes to the own inputs form once, before the first draw that needs it. Where
    /// rendering has already begun, store and load across a global barrier. No attachment
    /// changes layout. Make the new objects first so a failure leaves the old ones usable.
    fn use_inputs(&mut self) -> Result<(), Error> {
        let objects = crate::render_pass::begun(&self.core, &self.pass, false, None)?;
        if self.begun {
            objects.resume(&self.core)?;
        }
        self.building().keep_render_pass(objects.held());
        if !self.begun {
            self.pass.objects = Some(objects);
            return Ok(());
        }
        self.interrupt(false, |building, _, pass| {
            let command = building.ordered_command()?;
            building.barrier(command, Reach::Commands, Metric::OtherBarriers);
            pass.objects = Some(objects);
            Ok(())
        })
    }

    /// Ends the rendering, records one global memory barrier and begins the rendering again: the
    /// encoder's draws so far are ordered before its later ones.
    fn ordered(&mut self) -> Result<(), Error> {
        self.ordered_by(&[], |_| {})
    }

    /// Ends the rendering, has one barrier order every earlier command before every later one and
    /// make `moves`, layout changes of images, and begins the rendering again as `change` leaves
    /// the pass; before the rendering began, the barrier goes before it.
    fn ordered_by(
        &mut self,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        change: impl FnOnce(&mut Pass),
    ) -> Result<(), Error> {
        let early = self.early.is_some();
        self.interrupt(false, |building, _, pass| {
            let command = building.paying_command()?;
            change(pass);
            if building.order_rendering(command, moves, Metric::OtherBarriers, early) {
                building.reached();
            }
            Ok(())
        })
    }

    /// Before a draw of a pass whose every stage waits (`early`): where the pass's barriers so far
    /// had the fragment stages alone wait for an earlier pass, or the pass began beside one, as its
    /// draws so far needed no more, the rendering ends and one barrier of every stage goes before
    /// the draw, and the next pass that the same state begins waits with every stage from its
    /// start. Where the pass's first barrier is still to come, it is that one.
    fn early_ordered(&mut self) -> Result<(), Error> {
        let to_come = !self.begun && self.away_deferred;
        let unordered = self.building().unordered();
        match to_come || !(unordered.waits() || unordered.beside()) {
            true => Ok(()),
            false => {
                if let Some(began) = &self.began {
                    let after = &began.inner.compiled.early_after;
                    after.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                self.ordered()
            }
        }
    }

    /// Before a mesh draw: a barrier its task stage waits at stands in its command buffer
    /// ([`Building::join_tasks`]). Before the rendering begins it follows the pass's first barrier,
    /// into the primary; behind draws without a task stage the rendering ends for it.
    fn tasks_joined(&mut self) -> Result<(), Error> {
        if self.building().unordered().joined() {
            return Ok(());
        }
        if !self.begun {
            self.flush_away();
            let command = self.command;
            self.building().join_tasks(command);
            return Ok(());
        }
        let early = self.early.is_some();
        self.interrupt(false, |building, _, _| {
            let command = building.paying_command()?;
            if building.order_rendering(command, &[], Metric::OtherBarriers, early) {
                building.reached();
            }
            building.join_tasks(command);
            Ok(())
        })
    }

    /// Moves each image of `moves` whole to the layout it names, the feedback layout or the general
    /// one: the rendering ends, one barrier orders every earlier command before every later one
    /// and moves them, and the rendering begins again with their attachments in that layout.
    /// Before the rendering began, the moves go before it, but where the pass's load clears an
    /// image moved to the feedback layout: the rendering begins first, in the layouts the pass
    /// named, so the barrier orders the clear before the reads. The general layout is the one the
    /// pass renders the attachment in already ([`samples_beside`](Self::samples_beside)), so
    /// that one moves only where the pass's first barrier is still to come; a depth and stencil
    /// attachment moves to it from its own ([`samples_depth_beside`](Self::samples_depth_beside)).
    fn attachment_moves(&mut self, moves: Vec<Moved>) -> Result<(), Error> {
        let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        // Before its attachments' layouts change below, which the next begin names.
        if (moves.iter()).any(|m| m.to == looped && self.pass.clears(m.image)) {
            self.rendering();
        }
        let objects = self.general_depth(&moves)?;
        let mut images: Vec<vk::ImageMemoryBarrier2> = Vec::new();
        // One an earlier pass left in the feedback layout, in which this one renders it, moves
        // nowhere: its first read is ordered behind the pass's draws and its clear, as a move is.
        let mut behind = false;
        for m in &moves {
            if m.to == looped && self.building().loops().read(m.image) {
                behind |= self.pass_drew || self.pass.clears(m.image);
                self.building().count(Metric::FeedbackLayoutsFound);
                continue;
            }
            // By image: an attachment's own alpha plane shares its hazard id and stays where it is.
            // Each attachment of the image leaves the layout the pass renders it in, or home
            // where the pass's first barrier is still to come, and the rest of the image home.
            let mut rest = vec![m.whole];
            for t in (self.pass.each_target_mut()).filter(|t| t.attachment.image == m.image) {
                let from = match t.at_home {
                    true => m.home,
                    false => t.layout,
                };
                (t.at_home, t.layout) = (false, m.to);
                let range = t.range();
                // A stencil attachment is the depth attachment's image, at its level and layers.
                let stated = (images.iter())
                    .any(|b| b.image == m.image && same_range(b.subresource_range, range));
                if from != m.to && !stated {
                    images.push(layout_barrier(m.image, range, from, m.to));
                }
                rest = (rest.into_iter())
                    .flat_map(|rest| around(rest, range))
                    .collect();
            }
            for range in rest {
                images.push(layout_barrier(m.image, range, m.home, m.to));
            }
            // A shadow made before names the layouts its copies leave.
            for s in (self.shadowed.iter_mut()).filter(|s| s.image == m.image) {
                (s.layout, s.home) = (m.to, m.to);
            }
        }
        // A read declaration that covers an attachment now held out of its home layout.
        let held = (self.pass.held()).any(|attachment| self.declared.reads(attachment));
        self.declared.held |= held;
        self.moved.extend(moves);
        self.notes_writes = true;
        self.push_filled = false;
        if images.is_empty() && !behind {
            return Ok(());
        }
        // Each range is in the layout it moves from: the attachment's in the layout the pass
        // rendered it in, or at home where the pass's first barrier is still owed; the rest of
        // the image at home.
        self.ordered_by(&images, |pass| {
            if objects.is_some() {
                pass.objects = objects;
            }
        })
    }

    /// The render pass objects the pass begins with once `moves` have its depth and stencil
    /// attachment in the general layout, on a device without the feedback loop, whose render pass
    /// objects name each attachment's layout: made before anything is recorded, so a failed make
    /// leaves the pass as it was. `None` where the pass has none, or where they name that layout.
    ///
    /// Err: [`Error::Vulkan`] where they cannot be made or the command buffer cannot record.
    fn general_depth(
        &mut self,
        moves: &[Moved],
    ) -> Result<Option<crate::render_pass::Begun>, Error> {
        let Some(inputs) = self.pass.objects.as_ref().map(|old| old.deferred_inputs) else {
            return Ok(None);
        };
        let general = vk::ImageLayout::GENERAL;
        let Some((image, was)) = (self.pass.depth.as_ref())
            .or(self.pass.stencil.as_ref())
            .map(|t| (t.attachment.image, t.layout))
        else {
            return Ok(None);
        };
        if was == general || !(moves.iter()).any(|m| m.to == general && m.image == image) {
            return Ok(None);
        }
        let layout = |pass: &mut Pass, to: vk::ImageLayout| {
            for t in (pass.depth.iter_mut()).chain(&mut pass.stencil) {
                t.layout = to;
            }
        };
        layout(&mut self.pass, general);
        let objects = crate::render_pass::begun(&self.core, &self.pass, inputs, None);
        layout(&mut self.pass, was);
        let objects = objects?;
        objects.resume(&self.core)?;
        self.building().keep_render_pass(objects.held());
        Ok(Some(objects))
    }

    /// For the device tests: where the encoder's textures may be read, whether or not one is.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn elsewhere(&self) -> Elsewhere<'_> {
        Elsewhere {
            moved: &self.moved,
            loops: (self.building.as_ref())
                .expect("an open encoder records")
                .loops_held(),
            shadow_slots: &self.shadow_slots,
            in_place: &self.in_place,
        }
    }

    /// Whether a draw of the facts found asks that an image an earlier pass left in the feedback
    /// layout go home first (`crate::loops`), asked where [`earlier`](Self::earlier) has anything:
    /// it may reach a texture through more than its slots,
    /// or write one ([`Draws::slots_alone`]); or it is an execution's, whose `commands` are not
    /// told apart. The pass's own reads of what it renders are
    /// [`attachment_reads`](Self::attachment_reads)'.
    fn loops_ask(&mut self, commands: bool) -> bool {
        let loops = recording(&mut self.building).loops();
        if loops.is_empty() {
            return false;
        }
        let slots_alone = (self.pipeline.as_ref())
            .is_some_and(|state| state.inner.compiled.draws.slots_alone && !commands);
        !slots_alone && loops.unread()
    }

    /// Moves the images earlier passes left in the feedback layout home before the next draw, but
    /// those a draw of this one read through the loop, which its end leaves or moves: an attachment
    /// of the pass to the layout it renders it in. A later draw that reads one through the loop
    /// moves it again. The push bytes filled name the second element of each a slot holds.
    ///
    /// Err: as [`ordered`](Self::ordered).
    #[cold]
    #[inline(never)]
    fn loops_home(&mut self) -> Result<(), Error> {
        let homes = recording(&mut self.building).loops().take_unread();
        self.loops_moved(homes)
    }

    /// Takes out the images earlier passes left in the feedback layout that this one clears, or
    /// doesn't care what they held, but those its first draw reads, whose `moves` to that layout
    /// name them: they go home ahead of the rendering, which then clears them and draws into them
    /// the driver's fast way. One the pass loads stays, as a later draw may read it.
    #[cold]
    #[inline(never)]
    fn loops_cleared(&mut self, moves: &[Moved]) -> Vec<Loop> {
        let pass = &self.pass;
        recording(&mut self.building)
            .loops()
            .take_rendered(|image| {
                let of = |t: &Target| t.attachment.image == image;
                !moves.iter().any(|m| m.image == image)
                    && (pass.targets()).any(|t| of(t) && t.load != vk::AttachmentLoadOp::LOAD)
            })
    }

    /// Moves `homes`, images earlier passes left in the feedback layout, home.
    ///
    /// Err: as [`ordered`](Self::ordered).
    fn loops_moved(&mut self, homes: Vec<Loop>) -> Result<(), Error> {
        let images = self.loops_moves(homes);
        self.earlier.looped = !self.building().loops().is_empty();
        if images.is_empty() {
            return Ok(());
        }
        let held = (self.pass.held()).any(|attachment| self.declared.reads(attachment));
        self.declared.held = held;
        self.push_filled = false;
        self.ordered_by(&images, |_| {})
    }

    /// Before the rendering of a pass that has no draw: moves home the images earlier passes left
    /// in the feedback layout that it clears ([`loops_cleared`](Self::loops_cleared)).
    #[cold]
    #[inline(never)]
    fn loops_undrawn(&mut self) {
        let homes = self.loops_cleared(&[]);
        let images = self.loops_moves(homes);
        if !images.is_empty() {
            let command = self.command;
            let building = self.building();
            building.order_rendering(command, &images, Metric::OtherBarriers, false);
        }
    }

    /// The moves home of `homes`, images earlier passes left in the feedback layout, which the
    /// caller records: an attachment of the pass to the layout it renders it in from here on.
    fn loops_moves(&mut self, homes: Vec<Loop>) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        let mut images = Vec::new();
        for l in homes {
            let mut rest = vec![l.whole];
            for t in (self.pass.each_target_mut()).filter(|t| t.attachment.image == l.image) {
                t.layout = crate::pass::rendered_in(l.home);
                let range = t.range();
                images.push(layout_barrier(l.image, range, looped, t.layout));
                rest = (rest.into_iter())
                    .flat_map(|rest| around(rest, range))
                    .collect();
            }
            for range in rest {
                images.push(layout_barrier(l.image, range, looped, l.home));
            }
        }
        images
    }

    /// The aspects of the pass's depth and stencil attachment the next draw may write.
    fn written_aspects(&self) -> vk::ImageAspectFlags {
        let mut attached = vk::ImageAspectFlags::empty();
        if self.pass.depth.is_some() {
            attached |= vk::ImageAspectFlags::DEPTH;
        }
        if self.pass.stencil.is_some() {
            attached |= vk::ImageAspectFlags::STENCIL;
        }
        self.tests.writes() & attached
    }

    /// Whether the next draw may write an aspect the rendering attaches read-only, where a write
    /// is lost to the store and unordered with the reads.
    fn writes_still(&self) -> bool {
        let still = self.pass.still();
        !still.is_empty() && self.written_aspects().intersects(still)
    }

    /// Has the rendering attach each aspect of the depth and stencil attachment the next draw
    /// reads (`reads`) read-only, and each it writes to be written; an aspect the draw does
    /// neither with stays as it is. Nothing where it is so already. Before the rendering began the
    /// pass begins so, unless its load clears an aspect the draw reads, for which the rendering
    /// begins first; else the rendering ends, storing what its draws wrote, one barrier orders
    /// every earlier command before every later one and moves the image between the two layouts,
    /// and the rendering begins again. So a pass whose draws write the depth, then read it, ends
    /// its rendering once, and a pass that only reads it never does.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record or, on a device without the
    /// feedback loop, where the render pass objects cannot be made.
    fn render_still(&mut self, reads: vk::ImageAspectFlags) -> Result<(), Error> {
        let was = self.pass.still();
        if reads.is_empty() && was.is_empty() {
            return Ok(());
        }
        let still = was & !self.written_aspects() | reads;
        if still == was {
            return Ok(());
        }
        if self.pass.clears_aspects(still & !was) {
            self.rendering();
        }
        let place = |pass: &Pass| {
            let target = (pass.depth.as_ref()).or(pass.stencil.as_ref());
            let t = target.expect("a draw reads or writes an aspect the pass attaches");
            (t.layout, t.at_home, t.attachment.image, t.range())
        };
        let (from, at_home, image, range) = place(&self.pass);
        // What the pass begins with from here, made before anything is recorded, so a failed make
        // leaves the pass as it was.
        self.pass.set_still(still);
        let (to, ..) = place(&self.pass);
        let objects = self.pass.objects.as_ref().map(|old| {
            crate::render_pass::begun(&self.core, &self.pass, old.deferred_inputs, None)
        });
        self.pass.set_still(was);
        let objects = objects.transpose()?;
        if let Some(objects) = &objects {
            objects.resume(&self.core)?;
            self.building().keep_render_pass(objects.held());
        }
        let changed = |pass: &mut Pass| {
            pass.set_still(still);
            if objects.is_some() {
                pass.objects = objects;
            }
        };
        if !self.begun && (at_home || from == to) {
            // The pass's first barrier, where it is still to come, moves the image to the layout
            // the pass names then.
            changed(&mut self.pass);
            let pass = &mut *self.pass;
            for t in (pass.depth.iter_mut()).chain(&mut pass.stencil) {
                t.at_home &= t.moves();
            }
            return Ok(());
        }
        // The attachment's level and layers are in the layout the pass rendered them in.
        let moves = [layout_barrier(image, range, from, to)];
        let moves = match from == to {
            true => &moves[..0],
            false => &moves[..],
        };
        self.ordered_by(moves, changed)
    }

    /// Copies into each image's shadow what the draw's `reads`, each a texture and what the draw
    /// reads through it, read that the shadow does not hold up to date (`crate::shadow`), each
    /// shadow and each texture's view of it made where none is yet: the rendering ends, one
    /// barrier orders every earlier command before the copies and moves what they copy to the
    /// transfer layouts, the copies are recorded, one region of one copy each, sharing no texel,
    /// one barrier moves it all back, and the rendering begins again; before the rendering began,
    /// the copies go before it, but where one copies a level and layer the pass's load clears,
    /// for which the rendering begins first. Where the shadows hold every read up to date,
    /// nothing is recorded. The copies' bytes count by read and by when they come
    /// (`crate::shadow::Copied`).
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::AttachmentRead`] for a texture with no view of a shadow
    /// ([`AttachmentReadCause::NoShadowView`]); [`Error::Vulkan`] where a shadow or a view cannot
    /// be made or the command buffer cannot record; [`Error::Quiesced`].
    fn shadow_copies(&mut self, reads: &[ShadowRead]) -> Result<(), Error> {
        // A pyramid spans several levels, so the pass can render only one of them
        // (`AttachmentReadCause::SharedImage`). Fixed slices keep no levels across passes.
        let pyramid = !self.pass_drew
            && self.shadowed.is_empty()
            && !self.pass.resolving
            && matches!(reads, [read] if read.pyramid());
        // Every shadow first: a failure leaves what each holds as it was.
        let mut places = Vec::with_capacity(reads.len());
        for read in reads {
            let texture = &read.texture;
            let rendered = read.rendered;
            let Some(shadow) = texture.shadow()? else {
                return Err(attachment_read(AttachmentReadCause::NoShadowView));
            };
            // By its own shadow, which its slot names: two textures over the very same rows have
            // an image and a shadow each.
            let known =
                (self.shadowed.iter()).position(|s| s.shadow == shadow && s.rendered == rendered);
            let place = match known {
                Some(place) => place,
                None => {
                    let bytes = texture.texel_bytes_in();
                    let target = (self.pass.targets())
                        .find(|t| bytes.meet(&t.texture) && t.renders(rendered))
                        .expect("an attachment a draw reads is one of its pass's");
                    let a = &target.attachment;
                    let cleared = target.clear_color().filter(|color| {
                        texture.shadow_format().is_some_and(|shadow_format| {
                            shadow_clear_equivalent(shadow_format, a.format, color)
                        })
                    });
                    let resolved = self.pass.resolving
                        && (self.pass.resolves()).any(|r| r.attachment.image == a.image);
                    let moved = self.moved.iter().find(|m| m.image == a.image);
                    self.shadowed.push(Shadowed {
                        bytes: target.texture.texel_bytes_in(),
                        image: a.image,
                        shadow,
                        rendered,
                        layout: target.layout,
                        home: moved.map_or(a.home, |m| m.to),
                        texel: target.texture.texel_bytes(),
                        base_extent: target.texture.shadow_base_extent(),
                        held: Held::default(),
                        load_clears: target.clear_color().is_some(),
                        cleared,
                        resolved,
                        placement: TextureObject::object(&target.texture)
                            .placement()
                            .map(|p| p.key()),
                    });
                    self.shadowed.len() - 1
                }
            };
            places.push(place);
        }
        // Each shadow's reads, each with whether it is at the fragment's own pixel, planned
        // together: one copy's regions share no texel. Reuse one scratch buffer across shadows.
        let mut reading: Vec<(Area, bool)> = Vec::new();
        let mut planned: Vec<Vec<Planned>> = Vec::with_capacity(self.shadowed.len());
        for (slot, s) in self.shadowed.iter_mut().enumerate() {
            reading.clear();
            for (read, &place) in reads.iter().zip(&places) {
                if place == slot {
                    reading.extend(read.areas.iter().map(|&area| (area, read.own_pixel)));
                }
            }
            planned.push(match reading.is_empty() {
                true => Vec::new(),
                false => s.held.plan(&reading),
            });
        }
        // The first draw plans one whole area per level of the view. A bit
        // names the image's level, so two views need not start or end alike.
        // An image has at most 32 levels (its dimensions are u32, texture::shape).
        let mut kept = 0;
        if pyramid {
            let previous = self.building().shadow_levels;
            let s = &self.shadowed[0];
            if let Some((_, levels, _)) = previous.filter(|&(shadow, _, _)| shadow == s.shadow) {
                kept = levels;
            }
            // This level too is up to date until the pass draws, unless its load
            // clears it. Keep it out of the levels the next pass can trust.
            let rendered = 1 << s.rendered.0;
            let loaded = !s.load_clears && kept & rendered != 0;
            kept &= !rendered;
            planned[0].retain(|p| {
                if p.area.level == s.rendered.0 {
                    return !loaded;
                }
                let bit = 1 << p.area.level;
                let copy = kept & bit == 0;
                kept |= bit;
                copy
            });
        }
        if planned.iter().all(Vec::is_empty) {
            if pyramid {
                self.shadowed[0].held.pyramid = kept;
            }
            return Ok(());
        }
        // The copies' layouts, and the shadows' home (`TextureObject::shadow`): each the general
        // layout under unified image layouts (`Core::home`), where the attachment's image is at
        // home and rendered in it too.
        let core = &*self.core;
        let (source, destination) = (
            core.home(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            core.home(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        );
        let read_only = core.home(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let (mut away, mut back, mut copies) = (Vec::new(), Vec::new(), Vec::new());
        let mut clears = Vec::new();
        let (mut count, mut copied_bytes) = (0, Copied::default());
        let (untouched, render_area) = (!self.pass_drew, self.pass.area);
        // A copy of a level and layer the pass's load clears, before the rendering began, takes
        // the clear: the rendering begins first.
        let mut loaded = false;
        // Both barriers for each rendered subresource copied before the first draw.
        let mut leaving = Vec::new();
        for (s, plan) in self.shadowed.iter().zip(&planned) {
            if plan.is_empty() {
                continue;
            }
            let areas: Vec<Area> = plan.iter().map(|copy| copy.area).collect();
            let range = |(level, [first, end]): (u32, [u32; 2])| vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level,
                level_count: 1,
                base_array_layer: first,
                layer_count: end - first,
            };
            let (level, layer) = s.rendered;
            // At the pass's first draw, the level and layer it cleared holds only its clear
            // colour inside Metal's render area: the shadow's is cleared to it in place of a copy.
            let clear = (s.cleared)
                .filter(|_| untouched && shadow::clears(&areas, s.rendered, render_area));
            if let Some(color) = clear {
                clears.push((s.shadow, color, range((level, [layer, layer + 1]))));
            }
            // What is copied: what reaches no level and layer the clear writes.
            let left = |copy: &&Planned| clear.is_none() || !copy.area.reaches(s.rendered);
            let copied: Vec<Area> = (plan.iter()).filter(left).map(|copy| copy.area).collect();
            let sources = shadow::ranges(&copied);
            let (rendered, rest) = shadow::parted(&sources, s.rendered);
            // Two textures over the very same rows have a shadow each of one image, which moves
            // once.
            let moved = |m: &vk::ImageMemoryBarrier2<'_>| {
                let at = m.subresource_range;
                m.image == s.image && (at.base_mip_level, at.base_array_layer) == s.rendered
            };
            if rendered && !away.iter().any(moved) {
                if !self.begun {
                    loaded |= s.load_clears;
                    leaving.push((away.len(), back.len(), s));
                }
                let at = range((level, [layer, layer + 1]));
                away.push(layout_barrier(s.image, at, s.layout, source));
                back.push(layout_barrier(s.image, at, source, s.layout));
            }
            for at in rest.into_iter().map(range) {
                away.push(layout_barrier(s.image, at, s.home, source));
                back.push(layout_barrier(s.image, at, source, s.home));
            }
            let shadow_ranges = shadow::ranges(&areas);
            if read_only != destination {
                let cleared = clear.map(|_| s.rendered);
                let full = shadow::full_overwrite_ranges(&copied, s.base_extent, cleared);
                for (discard, span) in shadow::away_ranges(&shadow_ranges, &full) {
                    let old = match discard {
                        true => vk::ImageLayout::UNDEFINED,
                        false => read_only,
                    };
                    away.push(layout_barrier(s.shadow, range(span), old, destination));
                }
            } else {
                for &span in &shadow_ranges {
                    away.push(layout_barrier(
                        s.shadow,
                        range(span),
                        read_only,
                        destination,
                    ));
                }
            }
            for at in shadow_ranges.into_iter().map(range) {
                back.push(layout_barrier(s.shadow, at, destination, read_only));
            }
            if copied.is_empty() {
                continue;
            }
            let regions: Vec<vk::ImageCopy> = copied.iter().map(region).collect();
            count += copied.len() as u64;
            for copy in plan.iter().filter(left) {
                copied_bytes.add(copy.area.texels() * s.texel, copy.own_pixel, copy.moment);
            }
            copies.push((s.image, s.shadow, regions));
        }
        // Leave home only for the slice being copied. A layered target has one
        // pending move for all its layers. Put the copied slice back at home so
        // the pass's first barrier can still move the whole range together.
        if !loaded {
            for (out, back_at, s) in leaving {
                let t = self
                    .pass
                    .each_target_mut()
                    .find(|t| t.attachment.image == s.image && t.renders(s.rendered))
                    .expect("a copied attachment belongs to this pass");
                if t.at_home {
                    away[out].old_layout = s.home;
                    if t.attachment.layers == 1 {
                        t.at_home = false;
                    } else {
                        back[back_at].new_layout = s.home;
                    }
                }
            }
        }
        self.interrupt(loaded, |building, core, _| {
            let command = building.ordered_command()?;
            let memory = [memory_barrier(Reach::Commands)];
            let device = &core.device;
            // SAFETY: the command buffer records outside any rendering and keeps each image until
            // it retires (its pass's attachment texture holds it, and it its shadow); each range
            // is in the layout it moves from: the rendered level and layer in the one the pass
            // renders it in, or at home where the pass's first barrier is still to come, the rest of
            // the image and the shadow at home; each region lies in both images, in their transfer
            // layouts between the barriers; each cleared range is a colour level and layer of its
            // shadow, in the transfer destination layout, which no region of the copies reaches.
            unsafe {
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default()
                        .memory_barriers(&memory)
                        .image_memory_barriers(&away),
                );
                for (shadow, color, range) in &clears {
                    device.cmd_clear_color_image(command, *shadow, destination, color, &[*range]);
                }
                for (image, shadow, regions) in &copies {
                    device.cmd_copy_image(command, *image, source, *shadow, destination, regions);
                }
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().image_memory_barriers(&back),
                );
            }
            building.count(Metric::OtherBarriers);
            building.count(Metric::OtherBarriers);
            building.count_by(Metric::HomeMoves, home_moves(&away) + home_moves(&back));
            core.counters.attachment_read_copied(count, &copied_bytes);
            // The copies write the shadows alone, each in the barrier that moved it back.
            building.unordered().clear();
            Ok(())
        })?;
        if pyramid {
            self.shadowed[0].held.pyramid = kept;
        }
        Ok(())
    }

    /// `useResource:usage:stages:` (`useResources:count:usage:stages:` is a loop of it, as are the
    /// deprecated forms without stages): the command buffer keeps the buffer or the texture until
    /// it retires. It records nothing, and the stages are not read: every resource is resident to
    /// every function, and the pass's barriers order its draws after every earlier command and
    /// before every later one. Every later draw of the encoder reaches the resource with the
    /// declared access, as it reaches its bound ones, for the copies a texture over a buffer in an
    /// image of its own takes, and for what the host reads once the command buffer completes. A
    /// later draw that may read beyond its slots while a texture declared read is an attachment of
    /// the pass out of its home layout counts in
    /// [`Metrics::unslotted_attachment_reads`](crate::Metrics::unslotted_attachment_reads), as Vulkan leaves such a read
    /// undefined.
    ///
    /// A `R10UnormX6` or `RG10UnormX12` texture a function reaches through its resource ID needs
    /// the ID's word too, as
    /// [`ComputeCommandEncoder::use_resource`](crate::ComputeCommandEncoder::use_resource) says.
    ///
    /// A usage that writes a texture, or a view of one, made for shader writes with no storage
    /// element (not a multisampled one, which Metal's shaders only read) makes every later draw of
    /// the encoder whose vertex or fragment function may reach a texture through its storage image
    /// beyond its bound slots (an argument buffer's `access::write` or `access::read_write`
    /// texture, a resource ID) [`Gap::StorageElement`], with no slot: Metal writes such a texture
    /// there, and the runtime would drop the writes. A draw whose functions have no such access
    /// draws.
    ///
    /// An indirect command buffer's records are kept and declare no access, as a heap's block
    /// ([`use_heap`](Self::use_heap)). One declared with a usage that writes takes the primitive
    /// types of the draws the encoder's functions encode, and what the CPU set of the commands they
    /// may copy, for every execution encoded after it, as
    /// [`ComputeCommandEncoder::use_resource`](crate::ComputeCommandEncoder::use_resource) says.
    ///
    /// A texture of `Memoryless` storage, of any usage, declares nothing, answers `Ok`, and fails
    /// the command buffer with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's `useResource:` of one does.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's resource; for an indirect command buffer,
    /// as [`draw_primitives`](Self::draw_primitives) of what a function the encoder drew with
    /// before encodes.
    pub fn use_resource(
        &mut self,
        resource: Resource<'_>,
        usage: ResourceUsage,
    ) -> Result<(), Error> {
        let building = recording(&mut self.building);
        if let Resource::IndirectCommandBuffer(commands) = resource {
            let written = self.declared.all.commands_written();
            match usage.access().is_some_and(|access| access.writes()) {
                true => written.declare(building, commands)?,
                false => written.declare_read(building, commands)?,
            }
        }
        let declared = &mut self.declared;
        // SAFETY: the encoder's declarations hold the borrow, and they end before its command
        // buffer commits.
        let Some(added) = (unsafe { declared.all.add(building, resource, usage) })? else {
            return Ok(());
        };
        // A read of an attachment the pass holds out of its home layout: of it, of a view of its
        // image or of the buffer it lies over in place, all of which name its hazard id.
        let (id, access) = added.resource;
        declared.held |=
            access.reads() && (self.pass.held()).any(|attachment| attachment.hazard_id() == id);
        self.facts.placed = None;
        if added.changed {
            self.facts.apart = None;
        }
        // The facts a draw holds take the declared writes, what reaches a Managed buffer's device
        // copy and, where its functions look one up, a texture's levels (`Facts::find`,
        // `overs_after`), and one that adds nothing to those made leaves them as they are; each
        // draw looks at the other declared reads itself.
        let names = || {
            (self.pipeline.as_ref())
                .is_some_and(|state| state.inner.compiled.draws.addresses.levels != 0)
                && matches!(resource, Resource::Texture(texture) if texture.stores_levels())
        };
        if added.changed && (access.writes() || added.managed || names()) {
            self.changed();
        }
        // What a function may read of it through a handle counts as read here, once.
        if added.changed && access.reads() {
            match resource {
                Resource::Texture(texture) => {
                    self.mix(texture);
                    if let (true, Some(texels)) = (self.mixes, texture.texels_span()) {
                        self.declared_beside(Some(texels), None)?;
                    }
                }
                Resource::Buffer(buffer) if self.mixes => {
                    self.declared_beside(None, Some(buffer.span()))?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// `useHeap:stages:` (`useHeaps:count:stages:` is a loop of it, as is the deprecated form
    /// without stages), for the heap whose memory is block `heap`: a
    /// [`HeapRange`](crate::HeapRange)'s block, or the block a placement heap's buffers sit in.
    /// The command buffer keeps the block until it retires, as
    /// [`ComputeCommandEncoder::use_heap`](crate::ComputeCommandEncoder::use_heap) does. It
    /// records nothing and declares no access but the reads below, and the stages are not read: the
    /// pass's barriers
    /// order its draws after every earlier command and before every later one. A later draw that
    /// may read beyond its slots while an attachment of the pass in the heap is out of its home
    /// layout counts in [`Metrics::unslotted_attachment_reads`](crate::Metrics::unslotted_attachment_reads), as Vulkan leaves
    /// such a read undefined. It is a read of each texture of the heap placed over another
    /// resource's bytes and not yet moved from the undefined layout it is made in
    /// (`crate::alias`), which a draw may reach next through an address: its move goes at the
    /// head of the pass's segment, which ends first where an earlier command of it used the same
    /// bytes.
    /// It is a declared read, too, of each texture made before it over a buffer placed in the heap
    /// that takes copies of the buffer's bytes, as in a compute encoder.
    ///
    /// Err: [`Error::NoSuchBlock`] for a number no handle names.
    pub fn use_heap(&mut self, heap: BlockId) -> Result<(), Error> {
        let building = self.building();
        let block = building.device.block(heap)?;
        building.keep_block(&block);
        self.read_heap(heap)?;
        // The next draw looks at the heap placements it uses again, as behind any declaration.
        self.facts.placed = None;
        if !self.declared.heaps.contains(&heap) {
            self.declared.heaps.push(heap);
            // An attachment in the heap that the pass holds out of its home layout.
            self.declared.held |= (self.pass.held())
                .any(|attachment| TextureObject::object(attachment).heap_block() == Some(heap));
        }
        let building = recording(&mut self.building);
        // SAFETY: as in `use_resource`.
        let (changed, managed) = unsafe { self.declared.all.add_heap(building, heap) };
        if changed {
            self.facts.apart = None;
            // An attachment over a buffer of the heap that the pass holds out of its home layout.
            let held = (self.pass.held()).any(|attachment| self.declared.reads(attachment));
            self.declared.held |= held;
            if managed {
                self.changed();
            }
        }
        Ok(())
    }

    /// `updateFence:afterStages:`: encoders that wait on `fence` after this one, of any queue,
    /// see what this encoder and the ones before it wrote. It records nothing ([`Fence`]): the
    /// pass's second barrier, recorded or owed, already reaches every command submitted after it.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's fence.
    pub fn update_fence(&mut self, fence: &Fence) -> Result<(), Error> {
        fence.check(&self.core)?;
        self.building().fences().update(fence);
        Ok(())
    }

    /// `waitForFence:beforeStages:`: this encoder sees what the encoders up to each update of
    /// `fence` submitted before it wrote, of any queue. It records nothing itself ([`Fence`]):
    /// everything submitted before the pass is ordered before it, by its first barrier, which a
    /// pass that waits for a fence never goes without, or the one that ends each earlier segment.
    ///
    /// Err: as [`update_fence`](Self::update_fence).
    pub fn wait_for_fence(&mut self, fence: &Fence) -> Result<(), Error> {
        fence.check(&self.core)?;
        self.building().fences().wait(fence);
        self.waits_for_queue();
        Ok(())
    }

    /// `barrierAfterQueueStages:beforeStages:`, which takes no stages here: the pass's later draws
    /// run after the queue's work encoded before the encoder, whatever its stages. It records
    /// nothing itself: the pass's first barrier, which a pass told so always waits at, runs it
    /// after every earlier command, or, once the rendering began without one, the barrier the
    /// rendering ends for before the next draw. Where the pass opens a Vulkan command buffer with
    /// no attachment to move and records none, every earlier command is in a command buffer whose
    /// end barrier orders it before every later command, of this queue or another (each goes to the
    /// device's one `VkQueue`); the module's documentation has both. Metal's stage masks narrow the
    /// wait; this one never waits for less. A parallel render encoder
    /// (`parallelRenderCommandEncoderWithDescriptor:`, not built) must keep the pass's two
    /// barriers, its first before the first sub-encoder and its second after the last, for the same
    /// to hold of its sub-encoders.
    pub fn barrier_after_queue_stages(&mut self) {
        self.waits_for_queue();
    }

    /// The pass's later draws run behind every earlier pass, whatever they touch.
    fn waits_for_queue(&mut self) {
        (self.earlier.any, self.earlier.queue) = (true, true);
        // A rendering that began beside an earlier pass ends for the barrier before its next draw.
        if self.begun && self.building().unordered().beside() {
            self.changed();
        }
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:` (the shorter forms are
    /// this call with one instance and a base instance of 0): one `vkCmdDraw`. A draw of no
    /// vertices or no instances records nothing.
    ///
    /// The draw pushes its functions' fields (the addresses of their buffer slots plus their
    /// offsets, the resource IDs of their textures and sampler states, and the indices of the
    /// state's constexpr samplers), binds the vertex buffers the pipeline state's vertex
    /// descriptor reads, and sets the dynamic state that changed. A draw of lines or of points
    /// first makes its content's line or point `VkPipeline`, where no draw made it before.
    ///
    /// A point is the `[[point_size]]` the vertex function writes wide, at most Metal's 511
    /// pixels, or 1 pixel for a function that writes none under a state whose descriptor names the
    /// point class (`inputPrimitiveTopology`). Under any other class Metal rasterizes no point of
    /// such a function and runs it all the same, and so does this: its points are drawn behind an
    /// empty scissor.
    ///
    /// Err: [`Refusal::NoPipeline`]; [`Refusal::MeshDraw`] for a mesh render pipeline state;
    /// [`Refusal::NoBufferAtIndex`] for a vertex buffer the vertex
    /// descriptor reads that is not bound; [`Refusal::VertexBufferOffset`];
    /// [`Refusal::BufferOffsetAlignment`] for a buffer a function reaches bound off its argument's
    /// alignment, checked before anything is recorded; [`Refusal::StencilAttachment`];
    /// [`Gap::Draw`] for what the runtime does not build, naming
    /// it; [`Gap::SwizzledReadWrite`]; [`Refusal::TextureUsageAtSlot`] for a texture a
    /// function's slot reaches whose usage lacks what the function's access there asks;
    /// [`Error::Vulkan`] where a pipeline cannot be made or the command buffer cannot record.
    pub fn draw_primitives(
        &mut self,
        primitive_type: PrimitiveType,
        vertex_start: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    ) -> Result<(), Error> {
        let call = Call::Direct {
            vertex_start,
            vertex_count,
        };
        let instances = Some([instance_count, base_instance]);
        self.draw_plain::<false>(self.unindexed(primitive_type), call, instances)
    }

    /// The topology of a draw of `primitive_type` without an index buffer, and whether it records
    /// restarts on. They act on indexed draws alone, so a strip keeps those of the indexed ones
    /// beside it, and neither records the state again. Under the last provoking vertex they go off:
    /// KosmicKrisp (Mesa 26.3.1) rewrites such a strip as a list there, and with restarts on it
    /// takes its first vertex for one until the command buffer has bound an index buffer.
    fn unindexed(&self, primitive_type: PrimitiveType) -> (vk::PrimitiveTopology, bool) {
        let (topology, strip) = primitives(primitive_type);
        (topology, strip && !self.raster.last)
    }

    /// `drawPrimitives:indirectBuffer:indirectBufferOffset:`: one `vkCmdDrawIndirect` on the
    /// buffer at `indirect_buffer_offset`, whose `MTLDrawPrimitivesIndirectArguments` (vertex
    /// count, instance count, vertex start, base instance) the GPU reads as Vulkan's own
    /// command. The buffer counts as a read, and the command buffer keeps it until it retires. The
    /// runtime never reads the counts: a draw of no vertices or no instances is recorded and draws
    /// nothing.
    ///
    /// Err: as [`draw_primitives`](Self::draw_primitives); [`Refusal::OtherDevice`] for another
    /// device's buffer; [`Refusal::IndirectOffset`] for an offset not a multiple of 4;
    /// [`Refusal::IndirectArgumentsPastEnd`] for one without 16 bytes after it in the buffer;
    /// [`Refusal::ArgumentPlace`] for arguments at a byte of the buffer's block's allocation that
    /// is not a multiple of 4; [`Gap::Draw`] of [`DrawKind::DividedBaseInstance`] for a state whose
    /// base instance the device takes as 0 alone.
    pub fn draw_primitives_indirect(
        &mut self,
        primitive_type: PrimitiveType,
        indirect_buffer: &Buffer,
        indirect_buffer_offset: u64,
    ) -> Result<(), Error> {
        let call = self.indirect(indirect_buffer, indirect_buffer_offset, None, None)?;
        self.draw_plain::<false>(self.unindexed(primitive_type), call, None)
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:`
    /// (the shorter forms are this call with one instance and bases of 0), its index buffer
    /// arguments in `indices`: one `vkCmdDrawIndexed`. The index buffer counts as a read, and the
    /// command buffer keeps it until it retires. A strip restarts at the all-ones index, as
    /// Metal's, unless [`set_primitive_restart`](Self::set_primitive_restart) says another. A draw
    /// of no indices or no instances records nothing.
    ///
    /// Err: as [`draw_primitives`](Self::draw_primitives); [`Refusal::OtherDevice`] for another
    /// device's index buffer; [`Refusal::IndexBufferOffset`]; [`Refusal::ArgumentPlace`] for
    /// indices at a byte of the buffer's block's allocation that is not a multiple of the index
    /// size, as a buffer placed at such a byte has.
    pub fn draw_indexed_primitives(
        &mut self,
        primitive_type: PrimitiveType,
        index_count: u32,
        indices: IndexBuffer<'_>,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    ) -> Result<(), Error> {
        let call = Call::Indexed {
            index_count,
            indices,
            base_vertex,
        };
        let instances = Some([instance_count, base_instance]);
        self.draw_indexed(primitive_type, indices.index_type, call, instances)
    }

    /// `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:`,
    /// its index buffer arguments in `indices`: one `vkCmdDrawIndexedIndirect` on the buffer at
    /// `indirect_buffer_offset`, whose `MTLDrawIndexedPrimitivesIndirectArguments` (index count,
    /// instance count, index start, base vertex, base instance) the GPU reads as Vulkan's own
    /// command. Both buffers count as reads, and the command buffer keeps them until it retires.
    /// A strip restarts as [`draw_indexed_primitives`](Self::draw_indexed_primitives)'s. The
    /// runtime never reads the counts: an index count past the buffer's end reads what Vulkan's
    /// index fetch reads there.
    ///
    /// Err: as [`draw_primitives_indirect`](Self::draw_primitives_indirect), 20 bytes the
    /// arguments; [`Refusal::OtherDevice`] for another device's index buffer;
    /// [`Refusal::IndexBufferOffset`] for an offset not a multiple of the index size or at or
    /// past the buffer's end; [`Refusal::ArgumentPlace`] for indices at a byte of the buffer's block's
    /// allocation that is not a multiple of the index size.
    pub fn draw_indexed_primitives_indirect(
        &mut self,
        primitive_type: PrimitiveType,
        indices: IndexBuffer<'_>,
        indirect_buffer: &Buffer,
        indirect_buffer_offset: u64,
    ) -> Result<(), Error> {
        let index_type = indices.index_type;
        let call = self.indirect(indirect_buffer, indirect_buffer_offset, Some(indices), None)?;
        self.draw_indexed(primitive_type, index_type, call, None)
    }

    /// An indexed draw of `call`, of indices of `index_type`, of `instances` as
    /// [`draw`](Self::draw) takes them, whose strips and lists restart where the encoder says.
    #[inline]
    fn draw_indexed(
        &mut self,
        primitive_type: PrimitiveType,
        index_type: IndexType,
        call: Call<'_>,
        instances: Option<[u32; 2]>,
    ) -> Result<(), Error> {
        match self.restart {
            PrimitiveRestart::AllOnes => {
                self.draw_plain::<false>(primitives(primitive_type), call, instances)
            }
            restart => self.draw_restarting(restart, (primitive_type, index_type), call, instances),
        }
    }

    /// [`draw_indexed`](Self::draw_indexed) under a restart the encoder set. A draw that restarts
    /// at an index of its own takes [`draw`](Self::draw)'s form that is not plain, the one that
    /// sets it.
    ///
    /// Err: as [`draw`](Self::draw); [`Gap::Draw`] of [`DrawKind::PrimitiveRestartIndex`].
    #[inline(never)]
    fn draw_restarting(
        &mut self,
        restart: PrimitiveRestart,
        (primitive_type, index_type): (PrimitiveType, IndexType),
        call: Call<'_>,
        instances: Option<[u32; 2]>,
    ) -> Result<(), Error> {
        let (topology, strip) = primitives(primitive_type);
        let restarts = restart.restarts(strip);
        if !restarts || restart.own(index_type).is_none() {
            return self.draw_plain::<false>((topology, restarts), call, instances);
        }
        if self.core.restart_index.is_none() {
            return Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::PrimitiveRestartIndex,
            }));
        }
        self.draw::<false>((topology, true), call, instances)
    }

    /// `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:` of a mesh
    /// render pipeline state
    /// ([`Device::new_mesh_render_pipeline_state`](crate::Device::new_mesh_render_pipeline_state)):
    /// `threadgroups_per_grid` object threadgroups of `threads_per_object_threadgroup` threads,
    /// each launching the mesh grid its object function sets, of mesh threadgroups of
    /// `threads_per_mesh_threadgroup` threads; or, without an object function, that many mesh
    /// threadgroups, Metal drawing none of a grid past its limits on a mesh grid (65,535 along an
    /// axis, 1,048,575 in all, as an M3 Max draws them), and reading no object threadgroup size.
    /// A grid with an empty axis records nothing.
    ///
    /// The draw writes the group counts into the parameter ring and pushes their address, with
    /// each stage's threadgroup size (`crate::mesh_draw`): an object grid within the device's task
    /// limits is one `vkCmdDrawMeshTasksEXT` of the counts, and one past them is one
    /// `vkCmdDrawMeshTasksIndirectEXT` of pieces whose records the ring holds; a state without an
    /// object function draws one task workgroup, `vkCmdDrawMeshTasksEXT(1, 1, 1)`, its launcher's,
    /// which reads the counts and launches the mesh grid. Nothing ends the pass, and the runtime
    /// reads nothing back. It binds the state's functions' fields as a draw of primitives does
    /// ([`draw_primitives`](Self::draw_primitives)), the object and mesh functions' from the
    /// object and mesh tables (`set_object_*`, `set_mesh_*`). Each recorded draw is counted by its
    /// form: [`Metrics::mesh_draws_launched`](crate::Metrics::mesh_draws_launched),
    /// [`Metrics::mesh_object_grids_whole`](crate::Metrics::mesh_object_grids_whole) or
    /// [`Metrics::mesh_object_grids_in_pieces`](crate::Metrics::mesh_object_grids_in_pieces).
    ///
    /// Err: [`Refusal::NoPipeline`]; [`Refusal::MeshDraw`] for a state of a vertex function;
    /// [`Refusal::ThreadgroupSize`] for a threadgroup of no threads or past Metal's maximum for its
    /// stage; [`Limit::MeshThreadgroupThreads`] for one within it and past the state's on this
    /// device; [`Limit::ThreadgroupMemory`] for object threadgroup memory lengths
    /// ([`set_object_threadgroup_memory_length`](Self::set_object_threadgroup_memory_length)) past
    /// what the device's object stage holds; [`Limit::MeshOutputLayers`] for a mesh function that writes
    /// `[[render_target_array_index]]` in a pass of more layers than the device's mesh stage
    /// chooses among; [`Limit::ObjectThreadgroups`] for an object grid past the pieces one draw
    /// launches; as [`draw_primitives`](Self::draw_primitives) for the rest.
    pub fn draw_mesh_threadgroups(
        &mut self,
        threadgroups_per_grid: [u32; 3],
        threads_per_object_threadgroup: [u32; 3],
        threads_per_mesh_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let grid = MeshGrid::Threadgroups(threadgroups_per_grid);
        let sizes = [threads_per_object_threadgroup, threads_per_mesh_threadgroup];
        self.draw_mesh(grid, sizes, None)
    }

    /// `drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`: as
    /// [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups) over `threads_per_grid` threads.
    /// With an object function they fill object threadgroups, rounded up, the last along an axis
    /// running only the threads left, as Metal runs them (an M3 Max, macOS 27.0.1); without one,
    /// the mesh grid is the threads over `threads_per_mesh_threadgroup` along each axis, rounded
    /// down, as an M3 Max draws it.
    ///
    /// Err: as [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups).
    pub fn draw_mesh_threads(
        &mut self,
        threads_per_grid: [u32; 3],
        threads_per_object_threadgroup: [u32; 3],
        threads_per_mesh_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let grid = MeshGrid::Threads(threads_per_grid);
        let sizes = [threads_per_object_threadgroup, threads_per_mesh_threadgroup];
        self.draw_mesh(grid, sizes, None)
    }

    /// `drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`:
    /// as [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups) of the threadgroups per grid the
    /// GPU reads at `indirect_buffer_offset` into `indirect_buffer`, Metal's
    /// `MTLDispatchThreadgroupsIndirectArguments` (three `u32`s). The draw pushes their address as
    /// the counts': the state's launcher reads them, one task workgroup
    /// (`vkCmdDrawMeshTasksEXT(1, 1, 1)`), and launches the mesh grid where Metal draws it. With an
    /// object function the draw is one `vkCmdDrawMeshTasksIndirectEXT` of the arguments, whose
    /// counts are not checked: Vulkan leaves an object grid past the device's task limits
    /// undefined. The buffer counts as a read, and the command buffer keeps it until it retires.
    /// The runtime never reads the counts, and the draw ends no pass.
    ///
    /// Err: as [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups);
    /// [`Refusal::OtherDevice`] for another device's buffer; [`Refusal::IndirectOffset`] for an
    /// offset not a multiple of 4; [`Refusal::IndirectArgumentsPastEnd`] for one without 12 bytes
    /// after it in the buffer; [`Refusal::ArgumentPlace`] for arguments at a byte of the buffer's
    /// block's allocation that is not a multiple of 4.
    pub fn draw_mesh_threadgroups_indirect(
        &mut self,
        indirect_buffer: &Buffer,
        indirect_buffer_offset: u64,
        threads_per_object_threadgroup: [u32; 3],
        threads_per_mesh_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let sizes = [threads_per_object_threadgroup, threads_per_mesh_threadgroup];
        let arguments = Some((indirect_buffer, indirect_buffer_offset));
        self.draw_mesh(MeshGrid::Indirect, sizes, arguments)
    }

    /// A mesh draw of `grid` at the object and mesh threadgroup sizes `[object, mesh]`, an
    /// indirect one's `arguments` at an offset into a buffer, its sizes and arguments checked
    /// before anything is recorded (`mesh_draw::MeshCall::of`).
    fn draw_mesh(
        &mut self,
        grid: MeshGrid,
        [object, mesh]: [[u32; 3]; 2],
        arguments: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let Some(threads) = state.inner.compiled.mesh else {
            return Err(Error::Refused(Refusal::MeshDraw));
        };
        let call = MeshCall::of(&threads, grid, object, mesh)?;
        let layers = self.pass.layers;
        if let Some(max) = threads.layers.filter(|&max| layers > max && !call.empty) {
            return Err(Error::Limit(Limit::MeshOutputLayers { layers, max }));
        }
        if let Some((buffer, offset)) = arguments {
            check_arguments(&self.core, buffer, offset, u64::from(mesh_draw::RECORD))?;
        }
        // The form a recorded draw takes, counted once it is recorded; an empty grid records
        // nothing.
        let form = match (threads.object, call.launch) {
            _ if call.empty => None,
            (None, _) => Some(Metric::MeshDrawsLaunched),
            (Some(_), Launch::Direct(_) | Launch::Arguments) => Some(Metric::MeshObjectGridsWhole),
            (Some(_), Launch::Pieces { .. }) => Some(Metric::MeshObjectGridsInPieces),
        };
        // A mesh pipeline has no input assembly: the topology is not recorded
        // (`record_state`), and its class picks the content's one `VkPipeline`.
        let triangles = (vk::PrimitiveTopology::TRIANGLE_LIST, false);
        self.draw::<false>(triangles, Call::Mesh(call, arguments), Some([1, 0]))?;
        if let Some(metric) = form {
            self.building().count(metric);
        }
        Ok(())
    }

    /// `setTessellationFactorBuffer:offset:instanceStride:`. `None` unbinds it. A draw of
    /// patches pushes the buffer's address plus `offset`, from which the pipeline state's control
    /// stage reads each patch's factors; under a per-instance factor step function it reads those
    /// of the instance, the draw's base instance counted, `instance_stride` bytes apart, the low
    /// 32 bits of it, and under any other step it reads no stride. The
    /// command buffer keeps the buffer until it retires. An offset 2 past a multiple of 4, which
    /// Metal's validation refuses, is read at that byte, as plain Metal reads it.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's buffer;
    /// [`Refusal::TessellationFactorOffset`] for factors at an odd byte.
    pub fn set_tessellation_factor_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        instance_stride: u64,
    ) -> Result<(), Error> {
        let factors = match buffer {
            Some(buffer) => {
                if let Some((held, at)) = &self.factors {
                    let stride = self.factor_stride == instance_stride;
                    if held.address() == buffer.address() && *at == offset && stride {
                        return Ok(());
                    }
                }
                let building = self.building();
                if !buffer.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                if BufferObject::gpu_address(buffer).wrapping_add(offset) % 2 != 0 {
                    return Err(Error::Refused(Refusal::TessellationFactorOffset { offset }));
                }
                // SAFETY: the encoder holds the borrow, and it ends before its command buffer
                // commits.
                Some((unsafe { building.lend_buffer(buffer) }, offset))
            }
            None => None,
        };
        self.factors = factors;
        self.factor_stride = instance_stride;
        // The push bytes alone hold them: no fact of a draw is of the factors.
        self.push_filled = false;
        Ok(())
    }

    /// `setTessellationFactorScale:`: what a patch draw through a state with
    /// `tessellationFactorScaleEnabled` multiplies each factor by, rounded to `half` first, before
    /// the factor is clamped to the state's range; a state that does not enable it reads none.
    /// Every scale is accepted, as on Metal. Under 0, a scale that rounds to it, a negative one and
    /// a NaN, and until the encoder sets one, such a state's patch draws draw nothing, and record
    /// nothing; an infinite one draws every patch at its largest level (measured on an Apple M3
    /// Max, macOS 27.0.1).
    pub fn set_tessellation_factor_scale(&mut self, scale: f32) {
        let scale = tessellation_factor_scale(scale).unwrap_or(0.0);
        if scale != self.factor_scale {
            self.factor_scale = scale;
            self.push_filled = false;
        }
    }

    /// `drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:`
    /// (the shorter form is this call with one instance and base instance 0), with a pipeline
    /// state whose vertex function is post-tessellation: one `vkCmdDraw` of `patch_count` patches
    /// from `patch_start`, each one vertex of the state's patch list. The pipeline's control stage
    /// reads each patch's factors from the tessellation factor buffer at the patch's position
    /// (`patch_start` plus its place in the draw), and, with a patch index buffer, the patch's
    /// `[[patch_id]]` from the `uint` at that position there, its control points the vertices of
    /// that patch; without one, `[[patch_id]]` is the position. Each is read through the buffer's
    /// address plus its offset, unchecked, as the factors are, and each buffer counts as a read
    /// that the command buffer keeps until it retires. A fragment function's `[[primitive_id]]` is
    /// the position either way. `number_of_patch_control_points` is the count of each patch of a
    /// function that states none (`[[patch(quad)]]`), taken as 1 below 1 and as 32, Metal's most,
    /// above it; it does not change the draw of any other: the function's own `[[patch(_, N)]]` count
    /// is what Metal draws, whatever the draw names. A draw of no patches or no instances records
    /// nothing.
    ///
    /// Err: as [`draw_primitives`](Self::draw_primitives); [`Refusal::PatchDraw`] for a state
    /// whose vertex function is not post-tessellation; [`Refusal::NoTessellationFactorBuffer`];
    /// [`Refusal::PatchDrawWithIndexType`] for a state with a control-point index type;
    /// [`Refusal::PatchIndexBufferOffset`] for a patch index buffer offset that is not a multiple
    /// of 4; [`Refusal::OtherDevice`] for another device's patch index buffer;
    /// [`Refusal::ArgumentPlace`] for patch indices at a byte of the buffer's allocation that is
    /// not a multiple of 4.
    pub fn draw_patches(
        &mut self,
        number_of_patch_control_points: u32,
        patch_start: u32,
        patch_count: u32,
        patch_index_buffer: Option<(&Buffer, u64)>,
        instance_count: u32,
        base_instance: u32,
    ) -> Result<(), Error> {
        self.count_control_points(number_of_patch_control_points);
        let call = Call::Patches {
            patch_start,
            patch_count,
            reads: PatchReads {
                patches: patch_index_buffer,
                control_points: None,
            },
        };
        let patches = (vk::PrimitiveTopology::PATCH_LIST, false);
        self.draw_plain::<true>(patches, call, Some([instance_count, base_instance]))
    }

    /// `drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:`,
    /// with a pipeline state whose vertex function is post-tessellation: one `vkCmdDrawIndirect`
    /// on the buffer at `indirect_buffer_offset`, whose `MTLDrawPatchIndirectArguments` (patch
    /// count, instance count, patch start, base instance) the GPU reads as Vulkan's own command,
    /// each patch one vertex of the state's patch list as in
    /// [`draw_patches`](Self::draw_patches), so Metal's patch count is the draw's vertex count
    /// unchanged, and its patch index buffer, where it has one, read as that call's. The buffer
    /// counts as a read, and the command buffer keeps it until it retires.
    ///
    /// Err: as [`draw_patches`](Self::draw_patches) and
    /// [`draw_primitives_indirect`](Self::draw_primitives_indirect).
    pub fn draw_patches_indirect(
        &mut self,
        number_of_patch_control_points: u32,
        patch_index_buffer: Option<(&Buffer, u64)>,
        indirect_buffer: &Buffer,
        indirect_buffer_offset: u64,
    ) -> Result<(), Error> {
        self.count_control_points(number_of_patch_control_points);
        let reads = PatchReads {
            patches: patch_index_buffer,
            control_points: None,
        };
        let call = self.indirect(indirect_buffer, indirect_buffer_offset, None, Some(reads))?;
        let patches = (vk::PrimitiveTopology::PATCH_LIST, false);
        self.draw_plain::<true>(patches, call, None)
    }

    /// `drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:`
    /// (the shorter form is this call with one instance and base instance 0), with a pipeline
    /// state whose vertex function is post-tessellation and whose control-point index type
    /// (`tessellationControlPointIndexType`) is `UInt16` or `UInt32`: a draw as
    /// [`draw_patches`](Self::draw_patches)'s, but control point `j` of the patch `[[patch_id]]`
    /// names is the vertex the index at `patch_id * N + j` of `indices.control_points` names, `N`
    /// the function's control points per patch, or the draw's where it states none. The control stage reads each index through the
    /// buffer's address plus its offset, unchecked, as it reads the factors, and the buffer counts
    /// as a read that the command buffer keeps until it retires.
    ///
    /// Err: as [`draw_patches`](Self::draw_patches), but
    /// [`Refusal::IndexedPatchDrawWithoutIndexType`] for a state whose control-point index type is
    /// `None`; [`Refusal::ControlPointIndexBufferOffset`] for a control-point index buffer offset
    /// that is not a multiple of the index size; [`Refusal::OtherDevice`] for another device's
    /// index buffer; [`Refusal::ArgumentPlace`] for indices at a byte of the buffer's allocation
    /// that is not a multiple of their size.
    pub fn draw_indexed_patches(
        &mut self,
        number_of_patch_control_points: u32,
        patch_start: u32,
        patch_count: u32,
        indices: PatchIndexBuffers<'_>,
        instance_count: u32,
        base_instance: u32,
    ) -> Result<(), Error> {
        self.count_control_points(number_of_patch_control_points);
        let call = Call::Patches {
            patch_start,
            patch_count,
            reads: PatchReads {
                patches: indices.patches,
                control_points: Some(indices.control_points),
            },
        };
        let patches = (vk::PrimitiveTopology::PATCH_LIST, false);
        self.draw_plain::<true>(patches, call, Some([instance_count, base_instance]))
    }

    /// `drawIndexedPatches:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:indirectBuffer:indirectBufferOffset:`:
    /// one `vkCmdDrawIndirect` as [`draw_patches_indirect`](Self::draw_patches_indirect)'s, its
    /// patches' control points read through `indices` as
    /// [`draw_indexed_patches`](Self::draw_indexed_patches) reads them.
    ///
    /// Err: as [`draw_indexed_patches`](Self::draw_indexed_patches) and
    /// [`draw_primitives_indirect`](Self::draw_primitives_indirect).
    pub fn draw_indexed_patches_indirect(
        &mut self,
        number_of_patch_control_points: u32,
        indices: PatchIndexBuffers<'_>,
        indirect_buffer: &Buffer,
        indirect_buffer_offset: u64,
    ) -> Result<(), Error> {
        self.count_control_points(number_of_patch_control_points);
        let reads = PatchReads {
            patches: indices.patches,
            control_points: Some(indices.control_points),
        };
        let call = self.indirect(indirect_buffer, indirect_buffer_offset, None, Some(reads))?;
        let patches = (vk::PrimitiveTopology::PATCH_LIST, false);
        self.draw_plain::<true>(patches, call, None)
    }

    /// The control points `count` of each patch of the draw that follows, which a function that
    /// states no count reads: held to Metal's 1 to 32, which the elements the control stage hands
    /// hold.
    fn count_control_points(&mut self, count: u32) {
        let count = count.clamp(1, 32);
        if count != self.patch_control_points {
            self.patch_control_points = count;
            self.push_filled = false;
        }
    }

    /// An indirect draw's call: its arguments `offset` into `arguments`, checked as
    /// [`draw_primitives_indirect`](Self::draw_primitives_indirect) says.
    fn indirect<'a>(
        &self,
        arguments: &'a Buffer,
        offset: u64,
        indices: Option<IndexBuffer<'a>>,
        patches: Option<PatchReads<'a>>,
    ) -> Result<Call<'a>, Error> {
        check_arguments(
            &self.core,
            arguments,
            offset,
            indirect_bytes(indices.is_some()),
        )?;
        Ok(Call::Indirect {
            arguments,
            offset,
            indices,
            patches,
        })
    }

    /// A draw of `call` at `topology`, with primitive restart or not, of `instances` (the count
    /// and the base instance) where the call is direct. `PLAIN` where the call is neither an
    /// execution of commands nor a mesh draw: what those two alone ask is compiled out of the path
    /// every other draw takes, which pays nothing for them.
    fn draw<const PLAIN: bool>(
        &mut self,
        (topology, restart): (vk::PrimitiveTopology, bool),
        call: Call<'_>,
        instances: Option<[u32; 2]>,
    ) -> Result<(), Error> {
        self.unsettle(Unsettles::Draw);
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let compiled = &state.inner.compiled;
        let mesh = !PLAIN && matches!(call, Call::Mesh(..) | Call::MeshCommand(_));
        if compiled.mesh.is_some() != mesh {
            return Err(Error::Refused(Refusal::MeshDraw));
        }
        let draws = &compiled.draws;
        let gap = |kind| Err(Error::Unsupported(Gap::Draw { kind }));
        let patches = draws.patches;
        // The kinds of draw an execution runs over each command: those of the buffer's the state
        // draws, which answers for the state's patches.
        let kinds = match call {
            Call::Commands {
                buffer, indices, ..
            } if !PLAIN => {
                let stages = (self.core.indirect.as_ref())
                    .is_some_and(|indirect| indirect.limits.tessellation_stages);
                let state = (patches, draws.control_point_index_type);
                let kinds = executed(buffer, state, stages, indices)?;
                if kinds.is_empty() {
                    return Ok(());
                }
                Some(kinds)
            }
            _ => None,
        };
        // An execution's commands carry their own factors' addresses.
        let executes = !PLAIN && matches!(call, Call::Commands { .. });
        let reads = call.patches();
        if patches != (reads.is_some() || executes && patches) {
            return Err(Error::Refused(Refusal::PatchDraw));
        }
        // And their own buffers, unless the buffer's commands inherit the encoder's.
        let binds = !PLAIN
            && match call {
                Call::Commands { buffer, .. } => !buffer.inherits_buffers(),
                Call::MeshCommand(command) => !command.buffer.inherits_buffers(),
                _ => false,
            };
        if patches && !executes && self.factors.is_none() {
            return Err(Error::Refused(Refusal::NoTessellationFactorBuffer));
        }
        if draws.factor_stride && !self.factor_stride.is_multiple_of(2) {
            let stride = self.factor_stride;
            return Err(Error::Refused(Refusal::TessellationFactorStride { stride }));
        }
        // A patch draw's patch index buffer and control-point index buffer, each with its offset.
        // An execution's commands carry their indices' addresses, and its state's control-point
        // index type was checked against the buffer's kinds as a direct draw's against the call
        // (`CommandDraws::executed`).
        let patch_reads = match reads {
            Some(reads) => patch_reads(&self.core, reads, draws.control_point_index_type)?,
            None => [None; 2],
        };
        let patch_buffers = patch_reads.map(|read| read.map(|(buffer, _)| buffer));
        // Found when the state or the viewports were set (`route`).
        if let Some(kind) = self.refused {
            return gap(kind);
        }
        if self.tests.stencil && self.pass.stencil.is_none() {
            return Err(Error::Refused(Refusal::StencilAttachment));
        }
        // The index buffer: its `VkBuffer`, the offset there, and the index type. An indirect
        // draw's count is the GPU's, so its indices are checked to start inside the buffer: one
        // index there.
        let indexed = match call {
            Call::Direct { .. }
            | Call::Patches { .. }
            | Call::Commands { .. }
            | Call::Mesh(..)
            | Call::MeshCommand(_) => None,
            Call::Indexed {
                index_count,
                indices,
                ..
            } => Some((indices, index_count)),
            Call::Indirect { indices, .. } => indices.map(|indices| (indices, 1)),
        };
        let index = match indexed {
            None => None,
            Some((indices, index_count)) => {
                let place = index_place(&self.core, indices, index_count)?;
                Some((indices.buffer, place))
            }
        };
        let index_buffer = index.map(|(buffer, _)| buffer);
        // The scale culls every patch: no function of the draw's runs.
        if draws.factor_scale && self.factor_scale == 0.0 {
            return Ok(());
        }
        // A function of the draw's that uses a texture slot holding a texture of `Memoryless`
        // storage: plain Metal fails the command buffer, and the draw records nothing.
        if self.memoryless
            && (draws.usages.iter())
                .any(|&(table, slot, _)| self.tables[table].memoryless >> slot & 1 == 1)
        {
            recording(&mut self.building).invalid_resource();
            return Ok(());
        }
        // Offsets moved and buffers replaced since the last draw change the push bytes and the
        // vertex buffers alone. The facts are of the buffers, whole: a Managed one's device copy,
        // what the commit names of it and of a Shared one, and the copies its textures owe reach
        // every offset, a buffer bound was kept at its bind, and what a draw looks at again it
        // looks at below. A slot the draw writes finds its again; one behind another (`draw_again`) is
        // none of those. So does one that may need a barrier for what it reads (`crate::beside`).
        if self.dirty_offsets != [0; TABLES]
            && (self.mixes && !self.moved_apart() || !(PLAIN && self.take_offsets()))
        {
            self.changed();
        }
        // A state that may reach a 4:2:2 texture through a handle draws through its content for
        // one while one lives in its queue's program, and so for a texture held in two planes, one of
        // `BGR10_XR_sRGB`, one of another extended-range format and, where it may write one too, a
        // padded 10-bit plane: a change of any binds its content again. But the last extended-range
        // one's end leaves a content with their map, which reads every texture right, until
        // something else binds one again. So does a declared write of a texture written through its
        // storage alias. A draw whose content is bound again anyway asks it there.
        let past = (self.base.as_ref()).filter(|base| base.inner.compiled.past_slots);
        if let (true, Some(base)) = (self.facts.held, past) {
            let draws = &base.inner.compiled.draws;
            let through = draws.through_handles().at_border(self.border);
            let aliased = self.declared.all.alias_write.is_some();
            let reached = Kinds::reached(&self.program, through, aliased);
            if through.any() && !reached.reads_under(self.chroma.kinds, false) {
                let asked = Chroma::handles(reached.extended(reached.maps() || base.extended()));
                match base.serving(asked) == Some(self.chroma) {
                    true => recording(&mut self.building).count(Metric::KeptAskingRuns),
                    false => self.facts.held = false,
                }
            }
        }
        // The buffers bound, looked at again, may ask the state's content that holds some of
        // them to 4: the draw draws through it from here.
        match self.facts.held {
            false => self.bind_content(binds)?,
            true if self.samples_away => self.asks_away()?,
            true => {}
        }
        // A draw of a content lowered for a 4:2:2 texture, or for one held in two planes.
        let of_kinds = self.chroma.any();
        if of_kinds {
            // The samplers bound since may ask another filter of a `BGR10_XR_sRGB` texture's
            // texels, whose content the draw then draws through.
            let held = self.chroma.kinds;
            if held.samples()
                && !self.push_filled
                && held != held.sampled(self.xr_srgb_states(self.chroma))
            {
                self.facts.held = false;
                self.bind_content(binds)?;
            }
            if self.chroma.four_two_two() {
                self.building().count(Metric::ChromaLaunches);
            }
            if self.chroma.two_plane() {
                self.building().count(Metric::TwoPlaneLaunches);
            }
        }
        #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
        if std::mem::take(&mut self.patched) && self.facts.held && self.push_filled && PLAIN {
            self.check_patched(binds);
        }
        if !self.facts.held {
            self.find_facts()?;
            let commands = executes || matches!(call, Call::MeshCommand(_));
            if self.earlier.any && self.loops_ask(commands) {
                self.loops_home()?;
            }
            // An execution has every stage wait (`early_ordered`) and counts as a write of memory.
            if !commands {
                self.behind()?;
            }
            if self.mixes {
                self.reads_beside()?;
            }
        }
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let compiled = &state.inner.compiled;
        let draws = &compiled.draws;
        // Metal orders a colour attachment's read (`[[color(n)]]`) after every earlier fragment of
        // the pass, with no barrier from the program: after a draw of the pass, a draw that reads
        // one pays a barrier, by region where the pass's regions order that read
        // (`fetch_regions`), through the feedback loop, else, through the loop, the
        // global one a memory barrier owes; without the loop it copies again what it reads of
        // what the earlier draws left out of date in the shadow. In place, through an input
        // attachment, it pays one where a draw wrote a colour it reads (`unordered`, below).
        if (!draws.fetched.is_empty() || !draws.in_place_colors.is_empty()) && self.drew {
            self.pixel_owed |= !self.own_inputs();
            self.owed |= !self.fetch_regions();
            if !self.shadowed.is_empty() {
                for shadowed in &mut self.shadowed {
                    let hit = draws
                        .fetched
                        .iter()
                        .chain(&draws.in_place_colors)
                        .any(|&color| {
                            self.pass
                                .colors
                                .get(color as usize)
                                .and_then(Option::as_ref)
                                .is_some_and(|target| shadowed.bytes.meet(&target.texture))
                        });
                    if hit {
                        shadowed.barrier();
                    }
                }
            }
        }
        let reads = match self.facts.attachments {
            true => Some(self.attachment_reads(compiled)?),
            false => None,
        };
        self.planes_read |= reads.as_ref().is_some_and(|reads| reads.planes);
        let still = (reads.as_ref()).map_or(vk::ImageAspectFlags::empty(), |reads| reads.still);
        // Whether the draw reads an attachment through the feedback loop, which sets the loop's
        // enable to the colour aspect, and every other draw to none.
        let looped = reads.as_ref().is_some_and(|reads| reads.looped);
        if !self.facts.held {
            // The first draw says whether the pass reads what an earlier one left in the feedback
            // layout and this one clears.
            if !self.begun && self.earlier.looped {
                let homes = self.loops_cleared(reads.as_ref().map_or(&[], |reads| &reads.moves));
                if !homes.is_empty() {
                    self.loops_moved(homes)?;
                }
            }
            let holds = !executes;
            self.check_facts(binds)?;
            self.facts.held = holds;
        }
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let compiled = &state.inner.compiled;
        let draws = &compiled.draws;
        let count = match call {
            Call::Direct { vertex_count, .. } => Some(vertex_count),
            Call::Indexed { index_count, .. } => Some(index_count),
            Call::Patches { patch_count, .. } => Some(patch_count),
            Call::Indirect { .. } => None,
            Call::Commands { sequences, .. } => Some(sequences),
            Call::Mesh(call, _) => Some(u32::from(!call.empty)),
            Call::MeshCommand(_) => Some(1),
        };
        let [instance_count, base_instance] = instances.unwrap_or([1, 0]);
        if count == Some(0) || instance_count == 0 {
            return Ok(());
        }
        // An indirect draw's base instance is the GPU's to read.
        if draws.first_instance_zero && (instances.is_none() || base_instance != 0) {
            return gap(DrawKind::DividedBaseInstance);
        }
        // A fragment function's stencil output the rendering takes as a colour, and the run of the
        // draw this is, where its tests ask several: each comes here again.
        let values = match (draws.stencil_values, self.run) {
            (None, _) => None,
            (Some(output), Some(run)) => Some((output, run)),
            (Some(output), None) => match Runs::of(&self.tests, output.again) {
                None => return gap(DrawKind::StencilOutput),
                Some(runs) => match runs.as_slice() {
                    [run] => Some((output, *run)),
                    runs => {
                        return self.draw_runs::<PLAIN>((topology, restart), call, instances, runs)
                    }
                },
            },
        };
        // A mode's query counts the draw itself, and no run beside it.
        let counted = values.is_none_or(|(_, run)| run.own);
        // Points Metal does not rasterize: the vertex function runs, behind an empty scissor.
        let hidden = topology == vk::PrimitiveTopology::POINT_LIST && !compiled.rasterizes_points();
        let tables = &self.tables;
        let run = compiled.binds_words(
            &self.program,
            !self.declared.heaps.is_empty(),
            |table, slot| {
                tables[table]
                    .texture(slot)
                    .is_some_and(|t| t.held_as_words())
            },
        );
        // Both pipelines of a draw recorded with its words twin take the same form.
        // An execution takes the same form here and in `execution_part`, where its
        // commands' reads are not known. A direct draw knows what it reads in place.
        let deferred = self
            .pass
            .objects
            .as_ref()
            .is_some_and(|p| p.deferred_inputs);
        let own_inputs = self.own_inputs()
            && (!deferred
                || executes
                || compiled.needs_inputs()
                || reads.as_ref().is_some_and(|r| r.in_place.reads()));
        // Where only a heap may come to hold a texture buffer held as words, a draw that states its
        // counts, and that is one draw, is recorded with its words twin too, this one, else null.
        let mut twin = vk::Pipeline::null();
        if run == WordsRun::Heap {
            let building = recording(&mut self.building);
            building.count(Metric::HeapWordRuns);
            let stated = call.stated([instance_count, base_instance]);
            match stated.is_some() {
                true => {
                    let raster = self.raster.drawn(executes);
                    twin = compiled.pipeline(topology, raster, true, own_inputs)?;
                }
                false => building.count(Metric::TestedWordRuns),
            }
        }
        let words = run.twin(twin != vk::Pipeline::null());
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if words {
            self.core.counters.ran_twin();
        }
        let taken = (topology, words, own_inputs);
        // An execution under the last provoking vertex draws under another raster state than the
        // encoder's draws, whose pipeline the last draw's is.
        let apart = executes && self.raster.last;
        let building = recording(&mut self.building);
        let raster = (self.raster.drawn(executes), apart);
        let pipeline = taken_pipeline(&mut building.last_draw, compiled, taken, raster)?;
        let discards = compiled.discards();
        let writes_memory = draws.writes_memory;
        let reaches_unbound = draws.reaches_unbound;
        let strides = draws.strides;
        let pushes_levels = draws.pushes_levels;
        let planes = draws.planes;
        let lasts = draws.lasts;
        let inputs = draws.inputs && own_inputs;
        // How an execution draws its commands, with a generated one's preprocess region, before
        // anything is recorded: its own, or that of the run a command drawn apart is of.
        let mut made = None;
        let (execution, part) = match (call, kinds) {
            (
                Call::Commands {
                    buffer,
                    sequences,
                    apart,
                    ..
                },
                Some(kinds),
            ) if !PLAIN => {
                let core = building.device.core();
                let of = (&**compiled, pipeline);
                match apart {
                    None => {
                        let commands = (buffer, sequences, buffer.size());
                        made = Some(Execution::of(core, of, commands, kinds)?);
                        (made.as_ref(), 0)
                    }
                    Some(apart) => {
                        if apart.execution.get().is_none() {
                            let first = Execution::of(core, of, (buffer, apart.of, 1), kinds)?;
                            _ = apart.execution.set(first);
                        }
                        (apart.execution.get(), apart.at)
                    }
                }
            }
            _ => (None, 0),
        };
        let of_meshes = !PLAIN && matches!(call, Call::MeshCommand(_));
        let commands = execution.is_some() || of_meshes;
        // A command drawn apart writes and reads what its state does, as a direct draw.
        let several = commands && made.is_some();
        // What a draw reaches that each draw looks at again: an attachment of its pass through a
        // texture, a Managed buffer's device copy or a texture over one, or, while a texture over
        // a buffer in an image of its own lives (`crate::over`), such a texture bound or declared,
        // or buffers read, or memory reached through an address outside its resources, while such a
        // texture the segment used has its image ahead of its buffer.
        // An indirect draw's arguments, an execution's range buffer and a patch draw's factor
        // buffer are its reads as an index buffer is an indexed draw's.
        let arguments = match call {
            Call::Indirect { arguments, .. } => Some(arguments),
            Call::Commands { range, .. } if !PLAIN => range.map(|(buffer, _)| buffer),
            Call::Mesh(_, arguments) if !PLAIN => arguments.map(|(buffer, _)| buffer),
            _ => None,
        };
        let factors = (self.factors.as_ref()).filter(|_| patches && !commands);
        let building = &*recording(&mut self.building);
        let overs = looks_over(building, &self.tables, &self.declared);
        // What a draw that reaches memory through an address would look at, it need not: no slot
        // and no declaration names such a texture.
        #[cfg(debug_assertions)]
        assert!(
            overs
                || !building.copies_over()
                || (slots(
                    draws,
                    &self.tables,
                    &self.declared.all.each,
                    true,
                    (false, true)
                ))
                .all(|(reached, _)| match reached {
                    Reached::Texture(texture) => !over::copied(texture),
                    _ => true,
                },),
            "a texture over a buffer the draw's encoder did not mark"
        );
        let asks = reads.is_some()
            || looks_managed(building, &self.facts, || {
                index_buffer.is_some_and(|buffer| buffer.managed_overs().is_some())
                    || arguments.is_some_and(|buffer| buffer.managed_overs().is_some())
                    || factors.is_some_and(|(buffer, _)| buffer.managed_overs().is_some())
                    || (patch_buffers.iter().flatten())
                        .any(|buffer| buffer.managed_overs().is_some())
            });
        // The colours the draw writes, where a draw that wrote none read them before it. An
        // execution's commands may each set a pipeline of their own: it may write every colour,
        // and may write none.
        let written = match several {
            true => u8::MAX,
            false => compiled.written_colors(),
        };
        self.early = self.early.or(match commands {
            true => Some(Early::Execution),
            false => draws.early,
        });
        if self.early.is_some() {
            self.early_ordered()?;
        }
        if mesh && self.begun {
            self.tasks_joined()?;
        }
        // Generated commands execute in a primary command buffer alone
        // (`VUID-vkCmdExecuteGeneratedCommandsEXT-bufferlevel`), and a rendering takes its commands
        // from secondaries or inline, not both: an execution ends a transient resolve's secondary,
        // and what follows it records inline.
        let generated = matches!(execution, Some(Execution::Generated(..)));
        if generated && self.secondary {
            self.ordered()?;
        }
        if deferred && own_inputs {
            self.use_inputs()?;
        }
        if self.core.heap_ids.any_linked() {
            let [patch_indices, control_points] = patch_buffers;
            let reads = [index_buffer, arguments, patch_indices, control_points];
            self.draw_aliases(reads, commands)?;
        }
        if self.samples_away || self.declared.all.samples_away {
            self.sampled_away()?;
        }
        let beyond = reads.as_ref().map_or(0, |reads| reads.colors_beyond);
        let (fetched, sampled) = (reads.as_ref())
            .filter(|_| several || written == 0)
            .map_or((0, 0), |reads| (reads.fetched, reads.sampled));
        if written == 0
            && (reads.as_ref()).is_some_and(|r| r.fetched | r.sampled != 0 || r.in_place.reads())
        {
            self.building().count(Metric::ColorlessAttachmentReads);
        }
        match asks || overs {
            true => {
                let [patch_indices, control_points] = patch_buffers;
                let index = [index_buffer, arguments, patch_indices, control_points];
                self.draw_reaches(reads, index, overs, commands)?
            }
            false => {
                self.clear_attachment_reads();
                self.overs_after(commands);
            }
        }
        self.render_still(still)?;
        self.writes_ordered(written)?;
        // An execution writes what the functions of the state set here write: a run of commands with
        // a state of their own sets it first, and no function can give a command one.
        if self.follows && (writes_memory || commands) || self.read_before && writes_memory {
            self.ordered()?;
        }
        // After every step above that can begin the rendering for this draw, and ahead of the
        // draw's own reads, which an interruption forgets.
        if mesh {
            self.tasks_joined()?;
        }
        if values.is_some() || self.pass.values.is_some() {
            self.stencil_values(values.map(|(output, run)| (output.color, run)))?;
        }
        self.read_alone |= fetched;
        self.sampled_alone |= sampled;
        self.read_beyond |= beyond;
        if inputs {
            self.inputs_written()?;
        }
        // The rendering begins at the encoder's first draw, after what that draw records outside
        // it first. Only a draw can need a secondary. An early interruption, a pass
        // that only clears and resolves and one whose first draw is a generated execution stay
        // inline, and so does one whose first draw leaves stencil values, whose rendering ends
        // early.
        if !self.begun && self.discard && !generated && values.is_none() {
            // The pass's first barrier goes into the primary, ahead of the rendering.
            self.flush_away();
            let objects = self.pass.objects.as_ref().expect("a transient resolve");
            let inheritance = objects.inheritance();
            if let Some(secondary) = self.building().secondary(&inheritance)? {
                self.command = secondary;
                self.secondary = true;
            }
        }
        self.rendering();
        // A read in place through input attachments pays its barrier inside the rendering, which
        // the pass's first draw began here, where something wrote what it reads with no barrier
        // since: a colour the load cleared, or a colour attachment's read (`[[color(n)]]`, or the
        // shader's own blend) of a colour a draw wrote (`unordered`). A colour nothing wrote holds
        // what the pass loaded, which is ordered before the pass. A texture's read Metal orders
        // after a memory barrier alone, so it pays what that barrier owes, whatever the draws
        // before it wrote. Where the device orders such reads
        // (`floor::Capabilities::raster_order`), the reading pipeline's blend flag is
        // itself the dependency on the draws before it, its first scope the colour writes "by all
        // previous fragments (as defined by primitive order)" at the pixel (vkspec 1.4.366,
        // `VkPipelineColorBlendStateCreateFlagBits`), so the clear alone, which is no fragment's,
        // owes one; and, on a driver that misses the writes of a pipeline without the flag, a
        // colour such a draw wrote. A read that needs none leaves what is owed owed.
        // A tile-image read is coherent, in rasterization order after the colour writes of every
        // earlier fragment, and through the attachment itself, which the load goes before, so none
        // goes before it.
        if self.in_place.reads() && !self.core.capabilities.tile_image_color_read {
            let wrote =
                self.in_place.reads_any(self.cleared) || self.in_place.colors & self.unordered != 0;
            let every = !self.core.capabilities.raster_order;
            if wrote || every || self.in_place.reads_any(self.unordered) {
                self.pixel_owed |= wrote;
                self.pixel_ordered(vk::AccessFlags2::INPUT_ATTACHMENT_READ)?;
            }
        }
        if self.notes_writes {
            // Where the device orders reads in place, only a pipeline that reads input attachments
            // takes the flag, and an execution's commands may each set a pipeline of their own.
            // Where it does not, no pipeline takes it.
            let flagged = self.core.capabilities.raster_order && inputs && !commands;
            if self.keeps_unordered && !flagged {
                self.unordered |= written;
            }
            self.drew_colors(written, hidden);
        }
        // The draw writes the pass's attachments, where it rasterizes: an execution's commands
        // may each set a pipeline of their own.
        if !discards || commands {
            self.written_again();
            // A converted attachment's loaded pass stores the box its draws cover: the bounds of
            // the scissors this draw records (none where it hides its points). A pass with no
            // such attachment takes no box.
            if self.pass.boxes_draws && !hidden {
                let drawn = self.drawn_over(self.viewports.len());
                for t in self.pass.colors.iter_mut().flatten() {
                    if let Some(y) = t.ycbcr.as_deref_mut() {
                        y.drew(drawn);
                    }
                }
            }
        }
        // What the draw renders of each image a draw of the pass reads through its shadow, the
        // bounds of the scissors it records (none where it hides its points), and whether it may
        // write the image other than as its attachment (`crate::shadow`). A pass whose draws read
        // no attachment so keeps nothing.
        if !self.shadowed.is_empty() {
            let [x, y] = match hidden {
                true => [[0, 0], [0, 0]],
                false => self.drawn_over(self.viewports.len()),
            };
            for s in &mut self.shadowed {
                let (level, layer) = s.rendered;
                let layers = [layer, layer + 1];
                s.held.drew(Area {
                    level,
                    layers,
                    x,
                    y,
                });
                if writes_memory || commands {
                    s.held.written();
                }
            }
        }
        // A draw that may read beyond its slots while a read declaration covers an attachment the
        // pass holds out of its home layout, the draw's own moves included: such a read names the
        // texture's own element, whose layout is the home one
        // (`Metrics::unslotted_attachment_reads`). The declarations settle the fact as they and
        // the moves are made, so a draw tests it alone.
        let unslotted = self.declared.held
            && (commands
                || (self.pipeline.as_ref())
                    .is_some_and(|state| state.inner.compiled.draws.reads_unbound));
        self.push_patch_indices(patch_reads);
        let building = recording(&mut self.building);
        if unslotted {
            building.count(Metric::UnslottedAttachmentReads);
        }
        if self.facts.host {
            building.wrote_host();
        }
        // A state whose functions may reach a resource no encoder call named, and an execution
        // of an indirect command buffer's commands, hold every release committed after this
        // command buffer until it retires.
        if reaches_unbound || commands {
            building.reaches_unbound();
        }
        if commands {
            building.note_reads_unbound();
            building.note_writes_unbound();
            // Its preprocess writes memory too.
            building.wrote_memory();
        }
        // The command buffer keeps the index buffer, the arguments' buffer and a patch draw's
        // index buffers until it retires, as it keeps a buffer bound to a slot: the GPU reads them
        // as the draw runs.
        if let Some(buffer) = index_buffer {
            building.keep_index(buffer);
        }
        let [patch_indices, control_points] = patch_buffers;
        for buffer in [arguments, patch_indices, control_points]
            .into_iter()
            .flatten()
        {
            building.keep(buffer);
        }
        self.wrote |= writes_memory;
        (self.drew, self.pass_drew) = (true, true);
        if !matches!(self.drawn, Drawn::More) {
            self.drawn = match (call, self.drawn) {
                (
                    Call::Direct {
                        vertex_start,
                        vertex_count,
                    },
                    Drawn::Nothing,
                ) => Drawn::Once([vertex_start, vertex_count]),
                _ => Drawn::More,
            };
        }
        // Set 2 before the first draw of the command buffer whose pipeline reads it.
        if planes {
            let point = vk::PipelineBindPoint::GRAPHICS;
            // SAFETY: the command buffer is the current segment's, recording inside the pass's
            // rendering.
            if unsafe { building.bind_planes(&self.core, self.command, point) }? {
                self.inputs_bound = false;
            }
        }
        // A mesh draw's push bytes and blocks hold its own counts and regions: each fills them.
        if !self.push_filled || commands || mesh {
            building.last_draw.push = None;
            self.fill();
            let building = recording(&mut self.building);
            if let Some(state) = &self.pipeline {
                // What an execution, a mesh draw or a draw of patches alone adds.
                let draws = &state.inner.compiled.draws;
                if commands || mesh || draws.patch_records {
                    let places = (&mut self.push, &mut self.blocks);
                    let factors = (self.factors.as_ref()).map_or(0, |(buffer, offset)| {
                        buffer.gpu_address().wrapping_add(*offset)
                    });
                    let [patches, control_points] = self.patch_indices;
                    let patches = [factors, patches, control_points];
                    call_push(
                        building,
                        places,
                        draws,
                        (call, kinds),
                        (self.facts.nil.2, patches, self.patch_control_points),
                    )?;
                }
            }
            self.place_blocks()?;
            // An execution's push bytes are its own, and a mesh draw's: the next draw fills its
            // own again.
            self.push_filled = !commands && !mesh;
        }
        let building = recording(&mut self.building);
        // What each face leaves of a stencil output.
        if let Some((output, run)) = values {
            let (at, word) = (output.at as usize, run.faces.to_le_bytes());
            if self.push[at..at + 4] != word {
                self.push[at..at + 4].copy_from_slice(&word);
                building.last_draw.pushes(at, 4);
            }
        }
        // A mesh draw's pieces' records into the ring, which its multi-draw reads (at most one
        // chunk, `mesh_draw::launch`).
        let pieces = match call {
            Call::Mesh(
                MeshCall {
                    launch: Launch::Pieces { piece, pieces },
                    ..
                },
                _,
            ) if !PLAIN => Some(building.write_ring_placed(&mesh_draw::records(piece, pieces))?),
            _ => None,
        };
        // A mode whose last query the rendering's end ended takes its next for this draw, which
        // begins it below: nothing that can fail comes between.
        if counted && self.results.paused() {
            let query = building.take_query()?;
            self.results.resume(building, &self.core, query)?;
        }
        // A draw that writes stencil values is recorded with their tests, and the next draw with
        // the encoder's again.
        let tests = self.tests;
        if let Some((_, run)) = values {
            self.tests = run.tests;
            self.dirty |= DEPTH | STENCIL;
        }
        let core = &*self.core;
        let command = self.command;
        // Marked bound only here: nothing past this can fail before both are recorded.
        let (bind, first) =
            building.bind_graphics(pipeline, (strides, core.capabilities.feedback_loop));
        // The commands an execution runs may set states of their own.
        let state = self.pipeline.as_ref();
        let blends = commands || state.is_some_and(|state| state.inner.compiled.blends());
        building.unordered().draws(blends);
        // SAFETY: the command buffer is inside the pass's rendering, which the pipeline renders
        // into (its formats are the attachments'), and keeps the pipeline state, every bound
        // resource and set 1 until it retires; the layout and set 1 are the device's, set 1 of
        // that layout and update-after-bind.
        unsafe {
            if first {
                core.device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    core.layout,
                    1,
                    &[core.arrays.set()],
                    &[],
                );
                self.inputs_bound = false;
            }
            // Set 3 after sets 1 and 2, whose binds may leave it unbound, for every pipeline
            // that takes it, with the device's layout of those pipelines, whose sets 0 to 2 and
            // push range are those of the device's other layouts (`Core::inputs_layout`).
            if let (true, false, Some(set), Some(layout)) =
                (inputs, self.inputs_bound, self.inputs, core.inputs_layout)
            {
                core.device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    INPUT_ATTACHMENT_SET,
                    &[set],
                    &[],
                );
                self.inputs_bound = true;
            }
            if bind {
                core.device
                    .cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                // A discarding pipeline's one dynamic state of its own, which a bind of any other
                // pipeline leaves undefined.
                if discards {
                    core.device.cmd_set_rasterizer_discard_enable(command, true);
                }
                // The width of the lines the pipeline draws, where the command buffer holds
                // another, or none since its begin or a bind of a pipeline that takes none. One
                // set since the last draw through a pipeline that stays bound is recorded with the
                // other states (below).
                if building.last_draw.line_width {
                    record_line_width(core, building, command, self.line_width);
                }
            }
            // The attachment feedback loop's enable, where the device has the loop: the colour
            // aspect for a draw that reads an attachment through it, none for any other, recorded
            // before the command buffer's first draw and after that where it changes.
            if let Some(enable) = &core.loop_enable {
                let aspects = match looped {
                    true => vk::ImageAspectFlags::COLOR,
                    false => vk::ImageAspectFlags::NONE,
                };
                let building = recording(&mut self.building);
                if building.loop_needed(aspects) {
                    (enable.fp().cmd_set_attachment_feedback_loop_enable_ext)(command, aspects);
                }
            }
            // Nothing set since the last draw, and that one's primitives: every state is held.
            // A mesh draw's topology is what its mesh function emits.
            let primitives = match &self.pipeline {
                Some(state) if mesh => {
                    let threads = state.inner.compiled.mesh;
                    (threads.map_or(topology, |mesh| mesh.drawn()), None)
                }
                _ => (topology, Some(restart)),
            };
            if self.dirty != 0 || hidden != self.hidden || primitives != self.primitives {
                self.record_state(primitives, hidden);
            }
            if values.is_some() {
                self.tests = tests;
                self.dirty |= DEPTH | STENCIL;
            }
            // A mode's query begins at its first draw, after what that draw ended the rendering
            // to record first: the command buffer is inside the pass's rendering, and keeps the
            // query's pool until it retires. No query counts as a run beside the draw's own
            // comes: the rendering it ended ended that.
            if counted {
                self.results.draw(&self.core.device, command);
            } else {
                debug_assert!(
                    !self.results.counting(),
                    "a run beside the draw's is counted"
                );
            }
        }
        // An optimised build, whose draws the budgets count, takes the encoder's word for it: the
        // walk over the state's fields is no part of a draw.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let named = match cfg!(debug_assertions) {
            true => self.names_looped(),
            false => looped,
        };
        let core = &*self.core;
        let device = &core.device;
        let building = recording(&mut self.building);
        // For the device tests, on every draw they make: the enable the command buffer holds is
        // the colour aspect exactly where the elements the draw's push bytes name hold an
        // attachment in the feedback layout, a read through the loop found apart from the
        // encoder's decision; a draw that reads through the loop with none set reads what Vulkan
        // leaves undefined.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            building.loop_log.push(crate::command::LoopEvent::Draw {
                decided: looped,
                named,
            });
            if core.capabilities.feedback_loop {
                let held = building.loop_held();
                let bits = held.map(vk::ImageAspectFlags::as_raw);
                assert_eq!(
                    held == Some(vk::ImageAspectFlags::COLOR),
                    named,
                    "the loop's enable {bits:?} at a draw whose push bytes name an element in the \
                     feedback layout: {named}"
                );
            }
        }
        // SAFETY: as above; the push bytes lie in the layout's one push range, of `PUSH_STAGES`;
        // every vertex binding the pipeline reads is bound inside its buffer, the ones the
        // command buffer holds already as they are. An execution's sequences lie in its records,
        // at most the shape's capacity, and the command buffer keeps the records, the command
        // layout and the preprocess region, which holds the shape's bytes at their alignment,
        // until it retires (below).
        unsafe {
            bind_vertex(building, device, command, (&self.facts.vertex, strides));
            building.push_draw(core, command, &self.push);
            if let Some((_, (buffer, offset, ty))) = index {
                // A draw that restarts at an index of its own, set after its buffer's bind, which
                // takes away the one set before.
                let own = match (PLAIN, indexed) {
                    (false, Some((indices, _))) if restart => self.restart.own(indices.index_type),
                    _ => None,
                };
                match (own, core.restart_index) {
                    (Some(at), Some(set_restart_index)) => {
                        let [bind, set] = building.restart_needed((buffer, offset, ty), at);
                        if bind {
                            device.cmd_bind_index_buffer(command, buffer, offset, ty);
                        }
                        if set {
                            set_restart_index(command, at);
                        }
                    }
                    _ => {
                        if building.index_needed((buffer, offset, ty)) {
                            device.cmd_bind_index_buffer(command, buffer, offset, ty);
                        }
                    }
                }
            }
            let stated = (twin != vk::Pipeline::null())
                .then(|| call.stated([instance_count, base_instance]))
                .flatten();
            if let Some(stated) = stated {
                let stated = (stated, index.is_some());
                let state = (strides, core.capabilities.feedback_loop, discards);
                draw_either(core, building, command, stated, (twin, state))?;
            } else {
                match call {
                    Call::Commands {
                        buffer,
                        first,
                        sequences,
                        indices,
                        counts,
                        ..
                    } if !PLAIN => {
                        let execution =
                            execution.expect("an execution of commands is found before it records");
                        let indices = indices.and_then(StripIndices::bound);
                        execution.record(
                            (building, core, command),
                            (pipeline, indices),
                            &mut self.push,
                            (buffer, first..first + sequences, counts),
                            part,
                        );
                    }
                    Call::Mesh(drawn, arguments) if !PLAIN => {
                        let tasks = (core.mesh.as_ref()).expect(
                            "a mesh state is made only on a device that enabled VK_EXT_mesh_shader",
                        );
                        match (drawn.launch, pieces) {
                            (Launch::Direct([x, y, z]), _) => {
                                tasks.cmd_draw_mesh_tasks(command, x, y, z)
                            }
                            (Launch::Pieces { pieces: count, .. }, Some(placed)) => tasks
                                .cmd_draw_mesh_tasks_indirect(
                                    command,
                                    placed.buffer,
                                    placed.offset,
                                    count,
                                    mesh_draw::RECORD,
                                ),
                            (Launch::Arguments, _) => {
                                let (buffer, offset) =
                                    (arguments).expect("an indirect mesh draw has its arguments");
                                let (reached, at) = buffer.device_range();
                                tasks.cmd_draw_mesh_tasks_indirect(
                                    command,
                                    reached,
                                    at + offset,
                                    1,
                                    mesh_draw::RECORD,
                                )
                            }
                            (Launch::Pieces { .. }, None) => {}
                        }
                    }
                    Call::MeshCommand(of) if !PLAIN => {
                        let tasks = (core.mesh.as_ref())
                            .expect("a buffer of mesh draws is made only on a device with them");
                        let (records, at) = of.counts();
                        let stride = mesh_draw::RECORD;
                        tasks.cmd_draw_mesh_tasks_indirect(command, records, at, 1, stride)
                    }
                    Call::Commands { .. } | Call::Mesh(..) | Call::MeshCommand(_) => {}
                    _ => launch(
                        device,
                        command,
                        call,
                        ([instance_count, base_instance], index.is_some()),
                    ),
                }
            }
        }
        // An execution holds its records until the command buffer retires, a generated one its
        // layout and region too, which leaves the push bytes and the index buffer undefined.
        // The run's keeps what a command drawn apart uses (`draw_run`).
        if let (false, Call::Commands { buffer, .. }) = (PLAIN, call) {
            building.keep_commands(buffer);
            if let Some(execution) = made {
                execution.kept(building);
            }
            building.executed_commands();
        }
        if pushes_levels {
            building.count(Metric::LevelFieldCommands);
        }
        // The rendering ended for this draw's writes where earlier draws may read what they reach.
        debug_assert!(!(self.follows || self.read_before) || !writes_memory);
        debug_assert!(
            !self.writes_still(),
            "a draw writes what is attached read-only"
        );
        // A draw through a content made for the kind of a texture has the next ask all it asks too:
        // it counts such draws, and asks the content of the samplers set since.
        if PLAIN && lasts && !asks && run == WordsRun::Plain && !of_kinds {
            self.settled = Settled::Asks;
        }
        Ok(())
    }

    /// Finds the facts of a draw with what is bound ([`Facts::find`]), and notes once for them what
    /// the pipeline state's functions may reach past their slots and the memory they write.
    ///
    /// Err: as [`Facts::find`]; [`Refusal::NoPipeline`].
    // Inlined, as `check_facts` and `fill` are: both draws call the three, and as hints alone they
    // cost the one that asks everything 32 to 56 instructions more, of 2,900 and 8,680 (lavapipe).
    #[inline(always)]
    fn find_facts(&mut self) -> Result<(), Error> {
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let draws = &state.inner.compiled.draws;
        // Once for a state that copies commands or encodes draws.
        if draws.reaches_commands {
            let building = self.building.as_deref_mut();
            reached_commands(draws, building, &mut self.declared.all)?;
        }
        // The run of level elements of each texture declared, which a function may reach through a
        // handle at a level other than the constant 0.
        if draws.addresses.levels != 0 {
            for views in LevelViews::of(draws.addresses.levels) {
                self.declared.all.name_levels(views)?;
            }
        }
        if let Some(building) = self.building.as_deref_mut() {
            building.last_draw.vertex = None;
        }
        (self.facts).find(
            draws,
            &self.tables,
            &self.pass,
            &self.declared,
            &self.aliases,
        )?;
        let building = recording(&mut self.building);
        building.again.overs = None;
        // What its functions may reach past their bound slots, once for the facts: the state
        // is the same until it changes, which finds the facts again, and an encoder records
        // into one command buffer (`CommandBuffer::reads_unbound`, `writes_unbound`).
        if draws.reads_unbound {
            building.note_reads_unbound();
        }
        if draws.writes_unbound {
            building.note_writes_unbound();
        }
        // The Shared memory and the device copies its bound slots write, once for the facts: the
        // bindings are the same until they change, which finds the facts again
        // (`crate::coherence`, `crate::capture`).
        if self.facts.host || self.facts.managed {
            let textures = draws.textures.iter().copied();
            building.wrote_through(through(draws, &self.tables, textures));
        }
        Ok(())
    }

    /// Whether a draw of the facts found may touch what an earlier pass wrote with no barrier since
    /// (`crate::unordered`): it samples an image such a pass wrote, or it reaches more than its
    /// slots hold, which the passes after this one are told.
    fn reads(&mut self) -> bool {
        let Some(state) =
            (self.pipeline.as_ref()).filter(|state| state.inner.compiled.draws.slots_alone)
        else {
            recording(&mut self.building).unordered().read_any();
            return true;
        };
        self.earlier.any
            && self
                .earlier
                .meets(&state.inner.compiled.draws.texture_slots)
    }

    /// Before a draw whose facts were found: where it has to run behind an earlier pass that no
    /// barrier ordered, the pass's first barrier is recorded as the rendering begins, or, in a
    /// rendering that began without one, the rendering ends and one goes before the draw. What a
    /// stage before the fragments touches is [`early_ordered`](Self::early_ordered)'s there.
    ///
    /// Err: as [`ordered`](Self::ordered).
    fn behind(&mut self) -> Result<(), Error> {
        let behind = self.reads();
        if !self.begun {
            self.first = match behind {
                true => First::Behind,
                false => First::Beside,
            };
            return Ok(());
        }
        // One a stage of which waits before the fragments ends it for a barrier of every stage.
        let early = (self.pipeline.as_ref())
            .is_some_and(|state| state.inner.compiled.draws.early.is_some());
        match behind && !early && self.building().unordered().beside() {
            true => {
                self.ordered()?;
                self.earlier.ordered();
                Ok(())
            }
            false => Ok(()),
        }
    }

    /// [`behind`](Self::behind) for a draw after another, in the rendering: whether it has to run
    /// behind an earlier pass that no barrier ordered. Asked where
    /// [`earlier`](Self::earlier) has anything; [`past_slots_again`](Self::past_slots_again) asks of
    /// a state that reaches textures past its slots. Or whether an image an earlier pass left in the
    /// feedback layout has to go home before it ([`loops_ask`](Self::loops_ask)).
    #[inline(never)]
    fn behind_again(&mut self) -> bool {
        self.loops_ask(false) || self.reads() && self.building().unordered().beside()
    }

    /// Whether the pass, whose first barrier would move nothing, needs none though earlier passes
    /// wrote images no barrier ordered: it touches none of them (`Unordered::apart`). A pass whose first draw was
    /// not asked ([`behind`](Self::behind)) is not known to, and so is not.
    fn beside(&mut self) -> bool {
        let asked = match self.first {
            First::None => self.pipeline.is_none(),
            First::Beside => true,
            First::Behind => false,
        };
        if !asked || self.earlier.queue || self.pass.resolving {
            return false;
        }
        let unordered = recording(&mut self.building).unordered();
        unordered.beside()
            && (self.pass.targets())
                .all(|t| t.stand_in.is_none() && t.ycbcr.is_none() && t.texture.memory_alone())
            && unordered.apart(self.pass.targets().map(|t| t.attachment.image))
    }

    /// Whether the pass's load clears a colour of one sample where a blended draw of an earlier
    /// pass may still run, on a driver of the row [`DriverBug::UnblendedBetweenBlends`]: one that
    /// may clear by an unblended draw of its own, which a blended draw of this pass can then miss.
    fn clears_behind_a_blend(&mut self) -> bool {
        self.pass.cleared_colors() != 0
            && self.pass.samples == vk::SampleCountFlags::TYPE_1
            && self.building().unordered().blended()
            && self.core.has_bug(DriverBug::UnblendedBetweenBlends)
    }

    /// Checks the addresses the facts found name, and makes what a draw reads where nothing is
    /// bound; not the slots an execution's commands bind (`binds`).
    ///
    /// Err: [`Refusal::BufferOffsetAlignment`]; [`Error::Vulkan`] where the ring or the constant
    /// data takes no memory.
    // Inlined: as `find_facts`.
    #[inline(always)]
    fn check_facts(&mut self, binds: bool) -> Result<(), Error> {
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let draws = &state.inner.compiled.draws;
        // A buffer argument bound to nothing reads the nil buffer (`Ring::nil`), and a checked
        // load outside its buffer the zero range (`Ring::zero`); the functions' constant data
        // is in memory from here (`crate::constants`). The slots an
        // execution's commands bind themselves are neither read nor checked for it, and the
        // next draw checks them.
        let (mut nil, mut zero, mut whole) = (0, 0, 0);
        let addresses = &draws.addresses;
        for &(table, slot, mask) in &addresses.slots {
            match self.tables[table].buffers.get(slot as usize) {
                Some(Bound::Buffer { buffer, offset, .. }) if !binds => {
                    check_alignment(slot, mask, buffer, *offset)?
                }
                Some(Bound::Buffer { .. } | Bound::Bytes(..)) => {}
                Some(Bound::Empty) | None => nil = self.core.ring.nil(&self.core)?,
            }
        }
        if addresses.zero {
            zero = self.core.ring.zero(&self.core)?;
        }
        if addresses.whole {
            whole = self.core.ring.whole(&self.core)?;
        }
        // The device's tables the functions look up are made from here, as the push names them.
        if addresses.tables != 0 {
            index_tables::hold(&self.core, addresses.tables)?;
        }
        for (_, constants) in &draws.constant_data {
            constants.hold(&self.core)?;
        }
        self.facts.nil = (nil, zero, whole);
        Ok(())
    }

    /// Fills the push bytes and the functions' parameter blocks from what is bound
    /// ([`fill_push`]).
    // Inlined: as `find_facts`.
    #[inline(always)]
    fn fill(&mut self) {
        let Some(state) = &self.pipeline else {
            return;
        };
        let factors = (self.factors.as_ref()).map_or(0, |(buffer, offset)| {
            buffer.gpu_address().wrapping_add(*offset)
        });
        let [patches, control_points] = self.patch_indices;
        debug_assert!(
            self.facts.attachments || self.shadow_slots.is_empty() && !self.in_place.reads(),
            "a draw that reads no attachment left what one before it read"
        );
        let held;
        let elsewhere = match self.earlier.any || self.facts.attachments || !self.moved.is_empty() {
            true => {
                held = Elsewhere {
                    moved: &self.moved,
                    loops: (self.building.as_ref())
                        .expect("an open encoder records")
                        .loops_held(),
                    shadow_slots: &self.shadow_slots,
                    in_place: &self.in_place,
                };
                Some(&held)
            }
            false => None,
        };
        // What a twin folds of a viewport: its depth range, and its map where the twin folds one.
        let range = |at: usize| depth_range(&self.viewports[at], self.raster.clip.clamps());
        let map = |at: usize| {
            let sides = self.core.limits.viewport_sides();
            mapped(&self.viewports[at], self.pass.area, sides).1
        };
        fill_push(
            (&mut self.push, &mut self.blocks),
            (
                &self.tables,
                (self.facts.nil, &self.core.arrays.tables),
                [factors, patches, control_points],
            ),
            (
                [
                    self.alpha_test,
                    self.viewports.len() as u32,
                    self.factor_stride as u32,
                    self.factor_scale.to_bits(),
                    self.patch_control_points,
                ],
                &self.blend_color,
            ),
            (range, map),
            (&self.pass, elsewhere),
            state,
        );
    }

    /// Writes each spilled function's parameter block into the ring, and its address into the push
    /// bytes, once [`fill`](Self::fill) made both.
    ///
    /// Err: as [`Building::write_ring`].
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn place_blocks(&mut self) -> Result<(), Error> {
        let Some(state) =
            (self.pipeline.as_ref()).filter(|state| state.inner.compiled.draws.spills)
        else {
            return Ok(());
        };
        let building = recording(&mut self.building);
        for (block, made) in (self.blocks.iter()).zip(&state.inner.compiled.draws.blocks) {
            if let Some((_, at)) = *made {
                let address = building.write_ring(block)?;
                let at = at as usize;
                self.push[at..at + 8].copy_from_slice(&address.to_le_bytes());
            }
        }
        Ok(())
    }

    /// Finds the facts of a draw, one of `patches` or not, again after the pipeline state or a
    /// binding changed, where they are all that changed: the draw goes on as one of the last one's
    /// kind. False where the state
    /// or what is bound may ask more of the pass, the segment or the device, and
    /// [`draw`](Self::draw) finds them.
    ///
    /// Err: as [`draw`](Self::draw).
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn facts_again(&mut self, patches: bool) -> Result<bool, Error> {
        // An odd texture at a slot that no function of the state names asks nothing. Of one over a
        // buffer the facts say whether an attachment of the pass lies over the same bytes, and the
        // copies between the two are asked for after.
        let bound = self.tables.iter().any(|table| table.odd != 0);
        let draws = (self.base.as_ref()).map(|base| &base.inner.compiled.draws);
        // Of a content that reads no texture as storage, so none of its slots is asked where no odd
        // texture is bound.
        let short = draws.is_some_and(|draws| draws.taken.is_some());
        let odd = (bound || !short)
            && draws.is_some_and(|draws| {
                odd_slots(draws, &self.tables).any(|(table, slot, _)| {
                    !(self.tables[table].texture(slot)).is_some_and(|t| t.plain() || t.plain_over())
                })
            });
        if self.primitives.0 == vk::PrimitiveTopology::POINT_LIST || odd {
            return Ok(false);
        }
        if short {
            if let Some(again) = self.look_once(patches, bound) {
                return Ok(again);
            }
        }
        self.bind_content(false)?;
        let Some(state) = &self.pipeline else {
            return Ok(false);
        };
        let compiled = &state.inner.compiled;
        // Such a content reads no input attachment, so the pass begins no other form for it, and
        // plain textures ask it no map of theirs. A state of patches refuses a draw of another
        // kind, and any other one of patches.
        if !compiled.draws.plain || compiled.draws.patches != patches {
            return Ok(false);
        }
        let past = compiled.looks_again && compiled.past_slots;
        if compiled.looks_again && !self.past_slots_again() {
            return Ok(false);
        }
        self.find_facts()?;
        if self.facts.attachments || self.earlier.any && self.behind_again() {
            return Ok(false);
        }
        self.check_facts(false)?;
        self.facts.held = true;
        if self.facts.host {
            self.building().wrote_host();
        }
        // Behind such a state's draws, those of another were settled anew already (`settled_first`).
        if past {
            self.settled = Settled::Past;
            return Ok(self.handles_stand());
        }
        Ok(true)
    }

    /// The facts and the push bytes of a draw of the pipeline state set, one of `patches` or not,
    /// found in one look at each slot it takes ([`Bindings`](crate::render::Bindings)): what
    /// [`bind_content`](Self::bind_content), [`find_facts`](Self::find_facts),
    /// [`check_facts`](Self::check_facts) and [`fill`](Self::fill) would find, where they would
    /// draw through the state's own content; and whether the draw goes on as one of the last
    /// one's kind ([`facts_again`](Self::facts_again)). The caller found whether an odd texture is
    /// `bound`, and that none the state takes asks more than its ID but one over a buffer with no
    /// device copy, which asks whether an attachment lies over the same bytes.
    ///
    /// None where those are to find them: what the encoder holds may ask more, such an attachment
    /// does, a buffer is bound where the state does not take it, which they refuse or draw through
    /// another content, or the ring takes no memory. What was written by then they write anew.
    // Out of line, with no error of its own: `draw_again` holds nothing for it.
    #[inline(never)]
    fn look_once(&mut self, patches: bool, bound: bool) -> Option<bool> {
        let (Some(state), Some(base)) = (&self.pipeline, &self.base) else {
            return None;
        };
        let compiled = &state.inner.compiled;
        let draws = &compiled.draws;
        let (Some(taken), Some(layout)) = (&draws.taken, &draws.offsets) else {
            return None;
        };
        // The content held is the state's own, which is made for nothing bound, and nothing the
        // encoder holds asks for another or sends a texture's ID elsewhere: no texture the device
        // holds that a handle may reach asks for a content of its own.
        let lives = || {
            let through = draws.through_handles().at_border(self.border);
            let aliased = self.declared.all.alias_write.is_some();
            Kinds::reached(&self.program, through, aliased) != Kinds::default()
        };
        let own = state.is(base)
            && self.fold == Fold::default()
            && draws.patches == patches
            && !self.earlier.any
            && self.moved.is_empty()
            && !(compiled.past_slots && lives())
            && !(bound && meets_target(draws, &self.tables, &self.pass));
        debug_assert!(
            !self.unsized_memory,
            "an object function's memory of no length set"
        );
        if !own {
            return None;
        }
        debug_assert!(
            self.chroma == Chroma::own(base.extended()) && self.folded == self.fold,
            "a state's own content made for what is bound"
        );
        let past = compiled.looks_again && compiled.past_slots;
        let building = recording(&mut self.building);
        let (facts, push) = (&mut self.facts, &mut self.push);
        self.push_filled = false;
        facts.vertex.clear();
        for binding in &draws.bindings {
            let BindingStride::Static(stride) = binding.stride else {
                return None;
            };
            let unset = (binding.binding, vk::Buffer::null(), 0, u64::from(stride));
            facts.vertex.push(unset);
        }
        push.clear();
        push.extend_from_slice(&taken.push);
        let mut managed = self.declared.all.managed;
        let mut nil = 0;
        for &(table, slot) in &taken.buffers {
            let (table, slot) = (usize::from(table), u32::from(slot));
            let tables = &self.tables[table];
            let held = &tables.buffers[slot as usize];
            let address = match held {
                Bound::Buffer { buffer, offset, .. } => {
                    managed |= buffer.held().1.is_some();
                    buffer.gpu_address().wrapping_add(*offset)
                }
                Bound::Bytes(placed, ..) => placed.address,
                Bound::Empty => 0,
            };
            for &used in layout.uses(table, slot) {
                match (used, held) {
                    (OffsetUse::Address { at, mask }, _) => {
                        let address = match held {
                            Bound::Empty => {
                                nil = self.core.ring.nil(&self.core).ok()?;
                                nil
                            }
                            Bound::Buffer { .. } if address & mask != 0 => return None,
                            _ => address,
                        };
                        let word = address_word(address).to_le_bytes();
                        push[at..at + 8].copy_from_slice(&word);
                    }
                    (OffsetUse::Bounds(at), _) => {
                        push[at..at + 8].copy_from_slice(&tables.bounds(slot));
                    }
                    (OffsetUse::Vertex { binding, mask }, Bound::Buffer { buffer, offset, .. }) => {
                        let range = vertex_place(buffer, (*offset, mask))?;
                        (facts.vertex[binding].1, facts.vertex[binding].2) = range;
                    }
                    (OffsetUse::Vertex { binding, .. }, Bound::Bytes(placed, ..)) => {
                        let range = (placed.buffer, placed.offset);
                        (facts.vertex[binding].1, facts.vertex[binding].2) = range;
                    }
                    (OffsetUse::Vertex { .. }, Bound::Empty) => return None,
                }
            }
        }
        let zero = match taken.zero.is_empty() {
            true => 0,
            false => self.core.ring.zero(&self.core).ok()?,
        };
        let ids = &state.inner.numbered.ids;
        let mut put = |at: u16, word: &[u8]| {
            push[usize::from(at)..][..word.len()].copy_from_slice(word);
        };
        for &at in &taken.zero {
            put(at, &zero.to_le_bytes());
        }
        for &(at, which) in &taken.constexprs {
            let index = ids.get(usize::from(which)).copied().unwrap_or(0);
            put(at, &index.to_le_bytes());
        }
        for &(at, table, slot) in &taken.textures {
            let id = (self.tables[usize::from(table)].texture(slot.into()))
                .map_or(0, |t| t.gpu_resource_id().to_bits());
            put(at, &id.to_le_bytes());
        }
        for &(at, table, slot) in &taken.sizes {
            put(
                at,
                &self.tables[usize::from(table)]
                    .texture_size(slot.into())
                    .to_le_bytes(),
            );
        }
        for &(at, table, slot) in &taken.samplers {
            put(
                at,
                &self.tables[usize::from(table)]
                    .sampler_id(slot.into())
                    .to_le_bytes(),
            );
        }
        // The state writes no memory, and neither it nor a texture bound reads an attachment.
        (facts.placed, facts.apart, facts.turn) = (None, None, None);
        (facts.managed, facts.images) = (managed, self.declared.all.images);
        (facts.attachments, facts.host) = (false, self.declared.all.host_write);
        facts.nil = (nil, zero, 0);
        (building.last_draw.vertex, building.last_draw.push) = (None, None);
        building.again.overs = None;
        if draws.reads_unbound {
            building.note_reads_unbound();
        }
        if compiled.looks_again && !self.past_slots_again() {
            return Some(false);
        }
        (self.facts.held, self.push_filled) = (true, true);
        if self.facts.host {
            self.building().wrote_host();
        }
        if past {
            self.settled = Settled::Past;
            return Some(self.handles_stand());
        }
        Some(true)
    }

    /// The index buffers `reads` names of a draw of patches behind another, whose addresses the push
    /// bytes hold beside the encoder's factors': others fill them again. None where the draw asks
    /// all: the state set draws no patches, or the encoder's factors, their stride or their scale
    /// have it refused or draw nothing.
    ///
    /// Err: as [`patch_reads`].
    #[inline(never)]
    fn patches_again<'a>(
        &mut self,
        reads: PatchReads<'a>,
    ) -> Result<Option<[Option<&'a Buffer>; 2]>, Error> {
        let Some(state) = &self.pipeline else {
            return Ok(None);
        };
        let draws = &state.inner.compiled.draws;
        if !draws.patches
            || self.factors.is_none()
            || (draws.factor_stride && !self.factor_stride.is_multiple_of(2))
            || (draws.factor_scale && self.factor_scale == 0.0)
        {
            return Ok(None);
        }
        let reads = patch_reads(&self.core, reads, draws.control_point_index_type)?;
        self.push_patch_indices(reads);
        Ok(Some(reads.map(|read| read.map(|(buffer, _)| buffer))))
    }

    /// [`overs_stand`](Self::overs_stand) and [`placed_apart`](Self::placed_apart), each where it is
    /// asked (`overs`, `linked`), of what a draw of patches alone reads: its index buffers `patched`
    /// and the encoder's factors.
    #[inline(never)]
    fn patches_stand(
        &mut self,
        patched: [Option<&Buffer>; 2],
        (overs, linked): (bool, bool),
    ) -> bool {
        let factors = self.factors.as_ref().map(|(buffer, _)| &**buffer);
        let named = patched.into_iter().flatten().map(BufferObject::object);
        let named = named.chain(factors);
        let building = recording(&mut self.building);
        let read = |buffer: &Arc<BufferInner>| (Reached::Buffer(buffer.span()), Access::Read);
        if overs
            && building.overs_ahead()
            && !building.overs_stand(named.clone().map(read), Outside::Nothing)
        {
            return false;
        }
        if linked {
            let now = building.number();
            for place in named.filter_map(|buffer| buffer.placement()) {
                place.used_by(now, false);
            }
        }
        true
    }

    /// Takes the index buffers `reads` of a draw of patches, or none of any other: the push bytes
    /// hold their addresses, and others than the last draw's fill them again.
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn push_patch_indices(&mut self, reads: [Option<(&Buffer, u64)>; 2]) {
        let addresses = reads.map(|read| {
            read.map_or(0, |(buffer, offset)| {
                buffer.gpu_address().wrapping_add(offset)
            })
        });
        if addresses != self.patch_indices {
            self.patch_indices = addresses;
            self.push_filled = false;
        }
    }

    /// Notes what the state set, one that may reach more than its slots hold, may reach. False
    /// where it asks a full draw: its content is one made for what its handles may reach, its pass
    /// waits with every stage from here, or it may touch what an earlier pass wrote with no barrier
    /// since.
    #[inline(never)]
    fn past_slots_again(&mut self) -> bool {
        let Some(state) = &self.pipeline else {
            return false;
        };
        let compiled = &state.inner.compiled;
        let draws = &compiled.draws;
        if !draws.slots_alone {
            let unordered = recording(&mut self.building).unordered();
            unordered.read_any();
            if unordered.beside() {
                return false;
            }
        }
        if !compiled.past_slots {
            return true;
        }
        if self.chroma.any() || (draws.early.is_some() && self.early.is_none()) {
            return false;
        }
        if draws.reaches_unbound {
            recording(&mut self.building).reaches_unbound();
        }
        true
    }

    /// The Metal colours the draws of the pipeline state set write.
    fn written_colors(&self) -> u8 {
        (self.pipeline.as_ref()).map_or(0, |state| state.inner.compiled.written_colors())
    }

    /// Takes and binds the `VkPipeline` of the content whose facts were found again
    /// ([`facts_again`](Self::facts_again)), or whose raster state changed, for the last draw's
    /// topology, of the pass's form.
    ///
    /// Err: as [`RenderCompiled::pipeline`](crate::render::RenderCompiled::pipeline).
    fn pipeline_again(&mut self) -> Result<(), Error> {
        // The colours a draw of this content writes, which the full draw before it did not note,
        // and where. The draws that follow write no other, and nowhere else until a scissor
        // changes: between two of them comes no barrier inside the rendering, which a draw that
        // asks everything records.
        if self.notes_writes {
            let written = self.written_colors();
            if self.keeps_unordered {
                self.unordered |= written;
            }
            self.drew_colors(written, self.hidden);
        }
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let compiled = &state.inner.compiled;
        let (core, command) = (&*self.core, self.command);
        let building = recording(&mut self.building);
        let own_inputs = (self.pass.objects.as_ref()).is_some_and(|pass| {
            pass.inputs() && (!pass.deferred_inputs || compiled.needs_inputs())
        });
        let taken = (self.primitives.0, false, own_inputs);
        let raster = (self.raster.drawn(false), false);
        let pipeline = taken_pipeline(&mut building.last_draw, compiled, taken, raster)?;
        let dynamic = (compiled.draws.strides, core.capabilities.feedback_loop);
        let (bind, first) = building.bind_graphics(pipeline, dynamic);
        building.unordered().draws(compiled.blends());
        debug_assert!(!first, "a draw before this one bound set 1");
        if bind {
            // SAFETY: as [`draw`](Self::draw)'s: the command buffer is inside the pass's rendering,
            // which the pipeline renders into, and keeps the pipeline state until it retires.
            unsafe {
                (core.device).cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                if building.last_draw.line_width {
                    record_line_width(core, building, command, self.line_width);
                }
            }
        }
        Ok(())
    }

    /// Whether the encoder, as its last draw left it, has nothing for another draw of the same
    /// topology to ask, to pay or to order first: with what [`draw`](Self::draw) says of the draw
    /// itself, the one place that decides [`settled`](Self::settled). The second draw asks it, once
    /// for all that follow.
    ///
    /// It names every field of the encoder, so a new one does not compile until it stands with the
    /// fields of its kind: one the next draw looks at however short its path is, one whose every
    /// change [`unsettle`](Self::unsettle)s the encoder, or one that draws, barriers and the
    /// rendering's end alone change.
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn settles(&self) -> bool {
        let Self {
            // The next draw looks at these itself, whatever was called since (`draw_again`): the
            // facts and the push bytes, patched in place or found again; the vertex buffers and the
            // dynamic state that moved; the topology; the open mode's query. Tests that write what
            // the rendering attaches read-only have the next draw ask all as they are set.
            command_buffer: _,
            core: _,
            program: _,
            building: _,
            command: _,
            tables: _,
            facts: _,
            push: _,
            push_filled: _,
            #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
                patched: _,
            dirty: _,
            dirty_offsets: _,
            viewports: _,
            mapped: _,
            scissors: _,
            cull_mode: _,
            winding: _,
            stencil_reference: _,
            blend_color: _,
            alpha_test: _,
            line_width: _,
            depth_bias: _,
            tests: _,
            run: _,
            declared: _,
            hidden: _,
            primitives: _,
            restart: _,
            visibility: _,
            results: _,
            drawn: _,
            settled: _,
            // A change of these, too: the facts are found again (`facts_again`), or the full draw
            // finds them, where the state set or what is bound may ask more than its slots.
            pipeline: _,
            raster: _,
            base: _,
            words: _,
            aliases: _,
            chroma,
            // A sampler bound that reads a border has the full draw find the facts again.
            borderless: _,
            border: _,
            folded: _,
            // A texture such a draw refuses or moves is odd, which `facts_again` leaves to the full
            // draw, and that one refused, or moved, what is bound.
            memoryless: _,
            samples_away: _,
            // Each draw of such an encoder looks at the buffers it reads where they changed
            // (`settled_first`), and one that may need a barrier for them is left to the full draw
            // (`reads_beside`).
            mixes: _,
            // The pass's fit and the viewports' (`route`): the next draw looks at `refused`, and a
            // twin's draws find their facts again.
            renders_into: _,
            set_failed: _,
            past: _,
            past_open_gl: _,
            refused: _,
            fold: _,
            // Draws, barriers and what ends the rendering (`interrupt`) change these alone. An end
            // unsettles the encoder. A barrier that ends none changes `read_alone`, which the next
            // draw looks at (`asks_more`), and what a draw that reads an attachment looks at, which
            // settles nothing. A draw leaves each as another of its kind finds it, but for those
            // asked here.
            // A new one asks too whether an encoder that goes on in the rendering takes it over
            // (`leave_open`), or `stays_open` keeps the rendering from staying open where it holds
            // anything.
            pass,
            discard: _,
            secondary: _,
            wrote: _,
            drew: _,
            pass_drew: _,
            follows: _,
            read_before: _,
            begun: _,
            away_deferred: _,
            leaves: _,
            early: _,
            began: _,
            first: _,
            earlier: _,
            // A copy back left the target's bytes in its buffer, and no draw drew since: the first
            // that rasterizes marks them written (`written_again`), whatever state it has.
            took_back,
            fresh_pass: _,
            planes_read: _,
            planes_late: _,
            contents_ordered: _,
            undefined: _,
            owed: _,
            moved: _,
            away: _,
            shadowed,
            shadow_slots: _,
            in_place: _,
            pixel_owed: _,
            drawn_since: _,
            cleared: _,
            keeps_unordered: _,
            notes_writes: _,
            unordered: _,
            read_alone: _,
            sampled_alone: _,
            read_beyond: _,
            beyond_owed: _,
            inputs: _,
            inputs_bound: _,
            listed: _,
            // A patch draw's, which the next one looks at itself (`patches_again`).
            factors: _,
            factor_stride: _,
            factor_scale: _,
            patch_indices: _,
            patch_control_points: _,
            // A mesh draw's, which does too.
            object_lengths: _,
            unsized_memory: _,
            blocks: _,
        } = self;
        // But for an encoder that a test keeps from asking.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let kept = self.core.stands.leaves_any();
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        let kept = false;
        debug_assert!(
            kept || !chroma.any(),
            "a draw of a texture's kind has the next ask all"
        );
        !took_back && shadowed.is_empty() && !pass.boxes_draws
    }

    /// What a draw behind another looks at before the rest, where the encoder is not settled for a
    /// state of its slots alone: once, whether it settles ([`settles`](Self::settles)); beside linear
    /// images over buffers, the buffers it reads (`crate::beside`); and, for a state that may reach
    /// more, what lives. A state set since, or a binding, is asked as its facts are found
    /// ([`facts_again`](Self::facts_again)).
    #[inline(never)]
    fn settled_first(&mut self) -> bool {
        if self.settled == Settled::Asks && !self.settles() {
            return false;
        }
        if self.settled == Settled::Asks || !self.facts.held {
            let past =
                (self.pipeline.as_ref()).is_some_and(|state| state.inner.compiled.past_slots);
            self.settled = match past || self.mixes {
                true => Settled::Past,
                false => Settled::Yes,
            };
        }
        self.settled == Settled::Yes
            || (!self.mixes || self.changed_apart()) && (!self.facts.held || self.handles_stand())
    }

    /// Whether what the draw may reach through a handle asks the last draw's content and its plain
    /// `VkPipeline` still ([`RenderCompiled::stands`](crate::render::RenderCompiled::stands)).
    ///
    /// A texture declared written through its storage alias is asked for as the content is bound
    /// ([`bind_content`](Self::bind_content)): the first such declaration has the next draw find its
    /// facts ([`use_resource`](Self::use_resource)), and none is taken back.
    fn handles_stand(&self) -> bool {
        let heaps = !self.declared.heaps.is_empty();
        (self.pipeline.as_ref()).is_some_and(|state| {
            (state.inner.compiled).stands(&self.program, (self.chroma.kinds, self.border), heaps)
        })
    }

    /// Takes the offsets moved and the buffers replaced since the last draw into the push bytes and
    /// the vertex buffers of the facts held. False where they do not hold: the draw finds its facts
    /// and fills its push bytes again.
    #[inline]
    fn take_offsets(&mut self) -> bool {
        let last = &mut recording(&mut self.building).last_draw;
        let layout = (self.pipeline.as_ref())
            .and_then(|state| state.inner.compiled.draws.offsets.as_ref())
            .filter(|_| self.facts.held && self.push_filled);
        let taken = layout.is_some_and(|layout| {
            !layout.writes(self.dirty_offsets)
                && update_offsets(
                    layout,
                    self.dirty_offsets,
                    &self.tables,
                    &mut self.facts.vertex,
                    &mut self.push,
                    last,
                )
        });
        self.dirty_offsets = [0; TABLES];
        taken
    }

    /// [`draw`](Self::draw) of a call that is neither an execution of commands nor a mesh draw:
    /// through [`draw_again`](Self::draw_again) where the last draw left it nothing to find.
    // Inlined: as `taken_pipeline`.
    #[inline(always)]
    fn draw_plain<const PATCHES: bool>(
        &mut self,
        (topology, restart): (vk::PrimitiveTopology, bool),
        call: Call<'_>,
        instances: Option<[u32; 2]>,
    ) -> Result<(), Error> {
        let again = self.settled != Settled::No && self.primitives == (topology, Some(restart));
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let again =
            again && !(self.core.stands.draws_ask).load(std::sync::atomic::Ordering::Relaxed);
        if again && self.draw_again::<PATCHES>(call, instances.unwrap_or([1, 0]))? {
            #[cfg(m2v_draws_checked)]
            self.check_drawn_again((topology, restart), call, instances);
            return Ok(());
        }
        self.draw::<true>((topology, restart), call, instances)
    }

    /// Records a draw of the last one's topology and pass, which owes no copy, no move and no
    /// barrier ([`settled`](Self::settled)): the `VkPipeline`, push bytes, vertex buffers and dynamic
    /// state that moved since, the index buffer, and the draw. False, with nothing recorded, where it
    /// is another kind of draw, or what changed may ask more than its bound resources
    /// ([`facts_again`](Self::facts_again)): [`draw`](Self::draw) records it.
    ///
    /// Err: as [`draw`](Self::draw).
    fn draw_again<const PATCHES: bool>(
        &mut self,
        call: Call<'_>,
        [instance_count, base_instance]: [u32; 2],
    ) -> Result<bool, Error> {
        if self.settled != Settled::Yes && !self.settled_first() {
            return Ok(false);
        }
        // Vertices, indices or patches none, an index buffer, and the buffer of an indirect draw's
        // arguments.
        let (none, indexed, arguments) = match call {
            Call::Direct { vertex_count, .. } => (vertex_count == 0, None, None),
            Call::Indexed {
                index_count,
                indices,
                ..
            } => (index_count == 0, Some((indices, index_count)), None),
            Call::Indirect {
                arguments, indices, ..
            } => (false, indices.map(|indices| (indices, 1)), Some(arguments)),
            Call::Patches { patch_count, .. } if PATCHES => (patch_count == 0, None, None),
            _ => return Ok(false),
        };
        if self.asks_more() {
            return Ok(false);
        }
        // The index buffers of a draw of patches, which any other has none of.
        let mut patched = [None; 2];
        if let Some(reads) = call.patches().filter(|_| PATCHES) {
            match self.patches_again(reads)? {
                None => return Ok(false),
                Some(read) => patched = read,
            }
        }
        // Once a pass's every stage waits, each of its barriers does (`order_rendering`), and the
        // draw that settled the encoder found none before it that does not (`early_ordered`).
        debug_assert!(self.early.is_none() || !self.building().unordered().waits());
        debug_assert!(
            !self.writes_still(),
            "a draw writes what is attached read-only"
        );
        let index = match indexed {
            Some((indices, count)) => {
                Some((indices.buffer, index_place(&self.core, indices, count)?))
            }
            None => None,
        };
        if self.dirty_offsets != [0; TABLES] && !self.take_offsets() {
            self.facts.held = false;
            self.push_filled = false;
        }
        // Nothing to record, and nothing to note of facts that are to be found again.
        if none || instance_count == 0 {
            return Ok(self.facts.held);
        }
        if !self.facts.held && !self.facts_again(PATCHES)? {
            return Ok(false);
        }
        if self.core.tracks_no_copies() {
            self.building().overs_untracked();
        } else {
            let building = &*recording(&mut self.building);
            let overs = looks_over(building, &self.tables, &self.declared);
            if looks_managed(building, &self.facts, || {
                (index.is_some_and(|(buffer, _)| buffer.managed_overs().is_some()))
                    || arguments.is_some_and(|buffer| buffer.managed_overs().is_some())
                    || PATCHES && patches_managed(patched, self.factors.as_ref())
            }) {
                return Ok(false);
            }
            let linked = self.core.heap_ids.any_linked();
            if overs || linked {
                let named = [index.map(|(buffer, _)| buffer), arguments];
                if overs && !self.overs_stand(named) || linked && !self.placed_apart(named) {
                    return Ok(false);
                }
                if PATCHES && !self.patches_stand(patched, (overs, linked)) {
                    return Ok(false);
                }
            }
            self.overs_after(false);
        }
        if !self.push_filled {
            recording(&mut self.building).last_draw.push = None;
            self.fill();
            self.place_blocks()?;
            self.push_filled = true;
        }
        if recording(&mut self.building).last_draw.pipeline.is_none() {
            self.pipeline_again()?;
        }
        #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
        {
            self.patched = false;
            self.check_patched(false);
        }
        self.drawn = Drawn::More;
        if self.dirty != 0 {
            // SAFETY: the last draw recorded inside the pass's rendering, which nothing ended since.
            unsafe { self.record_state(self.primitives, self.hidden) };
            // Where the scissors lie now. A draw with the last one's renders where it did.
            if self.notes_writes {
                self.drew_colors(self.written_colors(), self.hidden);
            }
        }
        // SAFETY: as above; the command buffer keeps the open mode's query.
        unsafe { self.results.draw(&self.core.device, self.command) };
        let (core, command) = (&*self.core, self.command);
        let device = &core.device;
        let building = recording(&mut self.building);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            building.draws_again += 1;
            (building.loop_log).push(crate::command::LoopEvent::Draw {
                decided: false,
                named: false,
            });
        }
        if let Some((buffer, _)) = index {
            building.keep_index(buffer);
        }
        if let Some(arguments) = arguments {
            building.keep(arguments);
        }
        // The factors the command buffer keeps since they were set.
        if PATCHES {
            for buffer in patched.into_iter().flatten() {
                building.keep(buffer);
            }
        }
        // SAFETY: as [`draw`](Self::draw)'s: the command buffer is inside the pass's rendering, with
        // the last draw's pipeline and sets bound, and keeps every buffer named until it retires;
        // the push bytes lie in the layout's one push range.
        unsafe {
            let strides = !building.vertex_held()
                && (self.pipeline.as_ref()).is_some_and(|state| state.inner.compiled.draws.strides);
            bind_vertex(building, device, command, (&self.facts.vertex, strides));
            building.push_draw(core, command, &self.push);
            if let Some((_, (buffer, offset, ty))) = index {
                if building.index_needed((buffer, offset, ty)) {
                    device.cmd_bind_index_buffer(command, buffer, offset, ty);
                }
            }
            launch(
                device,
                command,
                call,
                ([instance_count, base_instance], index.is_some()),
            );
        }
        Ok(true)
    }

    /// `executeCommandsInBuffer:withRange:`: commands `range` of `buffer`, each drawn as its own
    /// primitive type, or,
    /// with a post-tessellation state, as patches (each one vertex of the state's patch list, as
    /// [`draw_patches`](Self::draw_patches) draws them, its factors and patch indices read at the
    /// addresses the command holds, unchecked), with the encoder's pipeline state and every
    /// render state it set, each command with the buffers its encoding bound, or, of a buffer made
    /// with `inherit_buffers` ([`IndirectCommandBufferDescriptor`](crate::IndirectCommandBufferDescriptor)),
    /// with the encoder's as a direct draw reads them (the command buffer keeps `buffer`'s records
    /// until it retires): one
    /// `vkCmdExecuteGeneratedCommandsEXT` for each part from the range's first, in order, a part
    /// the most commands whose preprocess bytes (`vkGetGeneratedCommandsMemoryRequirementsEXT`)
    /// stay at or under 2 MiB, each command a sequence of the content's command layout
    /// ([`IndirectCommandBuffer`]), each part its own preprocess in the execution's region and its
    /// first command pushed before it. A buffer of plain and indexed draws, with a state that is
    /// not post-tessellation, runs each command as a part of its own through each kind's layout,
    /// plain first, two executions a command, of which only the command's own kind draws. Metal
    /// runs one execution; each part past the first, and the second kind's execution, costs GPU
    /// and recording time (the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md). The buffers
    /// a command binds are read through its vertex and fragment slots unchecked: an access of one
    /// reads and writes at the address the kernel's encoding wrote plus its offset, as an access
    /// through a pointer loaded from memory does (`docs/API.md`, section 5). An execution leaves
    /// the encoder's state as it was: the next draw pushes its own fields again. Of a buffer made
    /// without `inherit_pipeline_state`, each run of neighbouring commands of one state draws with
    /// that state
    /// ([`IndirectRenderCommand::set_render_pipeline_state`](crate::IndirectRenderCommand::set_render_pipeline_state)),
    /// the one each command has as the call is made: an execution a run, in order, counted in
    /// [`Metrics::indirect_state_runs`](crate::Metrics::indirect_state_runs), where Metal runs one
    /// (the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md). The encoder's own state, which
    /// it needs none of, is as it was after them, and a command with no state, which Metal requires
    /// of one that draws, ends no run. Neighbouring commands of different primitive types are runs
    /// of their own too, of any buffer, and a command with a barrier
    /// ([`IndirectRenderCommand::set_barrier`](crate::IndirectRenderCommand::set_barrier)) begins
    /// one, after a [`memory_barrier`](Self::memory_barrier). Commands whose fragment function
    /// reads a colour of the pass (`[[color(n)]]`) each read what the ones before them left: where
    /// the device does not order such a read after an earlier draw's writes, each is an execution
    /// of its own, after the barrier or the copy a direct draw of the state records
    /// (the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md). A function names a draw's
    /// primitive type too, and which command it gives one only the GPU knows: a command that may be
    /// of several, by what the CPU gave it and what the functions that may write the buffer encode,
    /// is an execution of its own under each, of which the one of its draw's type draws
    /// (the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md). An empty range records
    /// nothing. Each call that answers `Ok`, an empty range's included, is an execution in
    /// [`Metrics::indirect_executions`](crate::Metrics::indirect_executions), and the range's
    /// length is added to
    /// [`Metrics::indirect_execution_commands`](crate::Metrics::indirect_execution_commands); Metal
    /// counts neither.
    ///
    /// Err: [`Refusal::NoPipeline`] for commands that inherit the encoder's state, where it has
    /// none; [`Refusal::OtherDevice`]; [`Refusal::CommandRange`] for a
    /// range past the buffer's commands; [`Refusal::CommandKind`] for a buffer of dispatches;
    /// [`Refusal::MeshDraw`] for a mesh render pipeline state;
    /// [`Refusal::PatchDraw`] for a state whose vertex function
    /// is post-tessellation with a buffer of no patch draws, or is not with a buffer of no plain or
    /// indexed draws; [`Refusal::PatchDrawWithIndexType`] for a state of a control-point index type
    /// with a buffer of patch draws and no indexed patch draws,
    /// [`Refusal::IndexedPatchDrawWithoutIndexType`] for a state of none with a buffer of indexed
    /// patch draws and no patch draws; [`Gap::IndirectCommandBuffers`] of
    /// [`IndirectCommandsKind::TessellationStages`] for patch draws on a device whose executions do
    /// not run the tessellation stages, of
    /// [`IndirectCommandsKind::UnflaggedState`] for a state made without
    /// `supportIndirectCommandBuffers`, of [`IndirectCommandsKind::Tokens`] for one whose slots
    /// take more tokens than the device does, of [`IndirectCommandsKind::DrawInput`] for one that
    /// reads what a command cannot carry; as [`draw_primitives`](Self::draw_primitives)
    /// otherwise. What the state of one run is refused for leaves the runs before it recorded.
    pub fn execute_commands_in_buffer(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range: std::ops::Range<u32>,
    ) -> Result<(), Error> {
        buffer.check_range(self.building().device.core(), &range)?;
        let commands = range.end - range.start;
        self.execute(buffer, range, None)?;
        self.count_execution(commands);
        Ok(())
    }

    /// Draws commands `range` of `buffer`, or, where a buffer holds the range (`held`, its offset
    /// beside it), those of `range` in it.
    ///
    /// Err: as [`execute_commands_in_buffer_with_range`](Self::execute_commands_in_buffer_with_range).
    fn execute(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range: Range<u32>,
        held: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        if buffer.meshes().is_err() {
            buffer.check_draws()?;
        }
        if !range.is_empty() && buffer.states().read_first(&range) {
            return self.execute_chosen(buffer, range, held);
        }
        let runs = (buffer.states()).runs(self.building().uncommitted(), range);
        self.execute_runs(buffer, &runs, held)
    }

    /// [`execute`](Self::execute) of the commands of `runs`.
    fn execute_runs(
        &mut self,
        buffer: &IndirectCommandBuffer,
        runs: &[Run],
        held: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        match (buffer.meshes(), held) {
            (Ok(layout), _) => self.execute_meshes((buffer, layout), runs, held)?,
            (Err(_), Some(held)) => self.execute_held(buffer, runs, held)?,
            (Err(_), None) => {
                self.keep_indices(runs);
                self.each_run(runs, |encoder, _, run| match encoder.types_of(run) {
                    [] => {
                        let apart = encoder.draws_apart(buffer, run)?;
                        encoder.draw_run(buffer, run, None, apart)
                    }
                    types => encoder.draw_types(buffer, run, types, None),
                })?;
            }
        }
        self.count_runs(buffer, runs);
        Ok(())
    }

    /// Calls `run` for each of `runs`, with its place and its commands' own state set, where they
    /// have one, then sets the encoder's own state again, or none.
    ///
    /// Err: the first of [`set_render_pipeline_state`](Self::set_render_pipeline_state)'s and
    /// `run`'s, which ends them.
    fn each_run(
        &mut self,
        runs: &[Run],
        mut run: impl FnMut(&mut Self, usize, &Run) -> Result<(), Error>,
    ) -> Result<(), Error> {
        // The runs of a buffer have each a state of their own, or none does.
        if runs.first().is_none_or(|run| run.state.is_none()) {
            return (runs.iter().enumerate()).try_for_each(|(at, of)| run(self, at, of));
        }
        let (own, renders_into) = (self.base.clone(), self.renders_into);
        let set_failed = self.set_failed;
        let done = (runs.iter().enumerate()).try_for_each(|(at, of)| {
            if let Some(state) = &of.state {
                self.set_render_pipeline_state(state)?;
            }
            run(self, at, of)
        });
        self.set_failed |= set_failed;
        match (own, &self.base) {
            (Some(own), Some(set)) if own.is(set) => {}
            (Some(own), _) => {
                self.renders_into = renders_into;
                self.set_base(own);
            }
            (None, Some(_)) => {
                (self.pipeline, self.base) = (None, None);
                self.dirty |= BLEND;
                self.renders_into = renders_into;
                self.route_draws();
                self.changed();
            }
            (None, None) => {}
        }
        done
    }

    /// Keeps the blocks of `runs`' strips' indices until the command buffer retires, before any of
    /// them is asked for: each lives through the execution's encoding, or is gone for all of it.
    fn keep_indices(&mut self, runs: &[Run]) {
        for indices in runs
            .iter()
            .filter_map(|run| run.primitives.indices.as_ref())
        {
            if let Some(block) = indices.block() {
                self.building().keep_block(&block);
            }
        }
    }

    /// Counts the runs of an execution of `buffer`'s commands, of commands that inherit the
    /// encoder's state where there is more than one
    /// ([`Metrics::indirect_state_runs`](crate::Metrics::indirect_state_runs)).
    fn count_runs(&mut self, buffer: &IndirectCommandBuffer, runs: &[Run]) {
        let alone = runs.first().is_none_or(|run| run.other.is_none());
        if buffer.states().inherits() && runs.len() <= 1 && alone {
            return;
        }
        // A command of several types is an execution under each.
        let of = |run: &Run| match run.types().len() as u64 {
            0 => 1,
            types => types * run.commands.len() as u64,
        };
        let executions = runs.iter().map(of).sum();
        (self.building()).count_by(Metric::IndirectStateRuns, executions);
    }

    /// Counts an execution of `commands` commands
    /// ([`Metrics::indirect_executions`](crate::Metrics::indirect_executions),
    /// [`Metrics::indirect_execution_commands`](crate::Metrics::indirect_execution_commands)).
    fn count_execution(&mut self, commands: u32) {
        let building = self.building();
        building.count(Metric::IndirectExecutions);
        building.count_by(Metric::IndirectExecutionCommands, u64::from(commands));
    }

    /// `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`: the commands of `buffer` in
    /// the range (`MTLIndirectCommandBufferExecutionRange`: a `u32` location, then a `u32`
    /// length) `range_buffer` holds at `offset` when the command runs, as
    /// [`execute_commands_in_buffer`](Self::execute_commands_in_buffer) draws them. The rendering
    /// ends, the device's count kernel (`metal2vulkan::pipeline::OwnKernel::ExecutionCounts`)
    /// reads the range and writes each part's count, one global barrier follows, and the
    /// rendering begins again, loading what it stored. The execution's parts from command 0 (of
    /// commands of more than one run, each run's from its first command, the kernel run
    /// once a run) then
    /// each run their commands through the range's last, and none past it or wholly before its
    /// location; in the part that holds the location, the vertex function of each command before
    /// it returns before its body, drawing nothing. A range past the buffer's commands is clamped
    /// to them. The range buffer counts as a read, and the command buffer keeps it until it
    /// retires. Each call that answers `Ok` is an execution in
    /// [`Metrics::indirect_executions`](crate::Metrics::indirect_executions), and the buffer's size,
    /// the most the range runs, is added to
    /// [`Metrics::indirect_execution_commands`](crate::Metrics::indirect_execution_commands): only
    /// the GPU reads the range. Metal counts neither.
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer);
    /// [`Refusal::OtherDevice`] for another device's range buffer; [`Refusal::CommandRange`]
    /// for an offset that is not a multiple of 4 or a range whose 8 bytes leave the buffer;
    /// [`Refusal::ArgumentPlace`] for a range at a byte of its block that is no multiple of 4;
    /// [`Error::Translation`] or [`Error::Vulkan`] where the count kernel, or the visibility
    /// results' sum kernel for a visibility result's query the count kernel splits, cannot be
    /// made.
    pub fn execute_commands_in_buffer_with_range(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range_buffer: &Buffer,
        offset: u64,
    ) -> Result<(), Error> {
        let device = self.building().device.core();
        if !buffer.is_of(device) || !range_buffer.is_of(device) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if buffer.meshes().is_err() {
            buffer.check_draws()?;
        }
        if offset % 4 != 0
            || offset
                .checked_add(8)
                .is_none_or(|end| end > range_buffer.length())
        {
            return Err(Error::Refused(Refusal::CommandRange));
        }
        range_buffer.argument_place(offset, 4)?;
        // The range is the GPU's to read: the buffer's commands are the most it runs.
        if buffer.size() != 0 {
            self.execute(buffer, 0..buffer.size(), Some((range_buffer, offset)))?;
        }
        self.count_execution(buffer.size());
        Ok(())
    }

    /// Draws the draws of `runs`, of `buffer`, that lie in the range `range_buffer` holds at `offset`.
    ///
    /// Err: as [`execute_commands_in_buffer_with_range`](Self::execute_commands_in_buffer_with_range).
    fn execute_held(
        &mut self,
        buffer: &IndirectCommandBuffer,
        runs: &[Run],
        (range_buffer, offset): (&Buffer, u64),
    ) -> Result<(), Error> {
        let range = BufferObject::gpu_address(range_buffer).wrapping_add(offset);
        // The parts of every run first, so that the rendering ends once for all their counts.
        self.keep_indices(runs);
        let mut counted = Vec::with_capacity(runs.len());
        // By run: whether its commands are draws of their own, and its place in `counted`.
        let mut parts = Vec::with_capacity(runs.len());
        self.each_run(runs, |encoder, _, run| {
            // Each execution of a command of several types has its count in the command's record,
            // and the vertex function returns outside the range.
            if !encoder.types_of(run).is_empty() {
                parts.push((false, None));
                return Ok(());
            }
            let part = encoder.execution_part(buffer, &run.primitives)?;
            let apart = encoder.draws_apart(buffer, run)?;
            parts.push((apart, Some(counted.len())));
            counted.push((run.commands.clone(), if apart { 1 } else { part }, None));
            Ok(())
        })?;
        if !runs.is_empty() {
            // The count kernel reads the range ahead of every draw, and stays recorded where a draw
            // is refused.
            self.building().keep(range_buffer);
            self.buffer_owed(range_buffer, Access::Read)?;
        }
        if !counted.is_empty() {
            self.execution_counts(range, &mut counted)?;
        }
        self.each_run(runs, |encoder, at, run| {
            let (apart, place) = parts[at];
            let range = (range_buffer, offset);
            match encoder.types_of(run) {
                [] => {
                    let held = (range, place.and_then(|at| counted[at].2));
                    encoder.draw_run(buffer, run, Some(held), apart)
                }
                types => encoder.draw_types(buffer, run, types, Some(range)),
            }
        })
    }

    /// Whether each command of `run`, of `buffer`, is a draw of its own: its fragment function reads
    /// a colour of the pass (`[[color(n)]]`), which Metal orders after every earlier fragment, those
    /// of the commands before it among them, and the device orders the read after an earlier draw's
    /// writes by what the encoder records between them alone. Read in place through a tile image or
    /// in rasterization order, the commands are ordered in one execution.
    ///
    /// Err: as [`draw`](Self::draw) for the state's content and what it reads.
    fn draws_apart(&mut self, buffer: &IndirectCommandBuffer, run: &Run) -> Result<bool, Error> {
        let reads = |draws: &Draws| !draws.fetched.is_empty() || !draws.in_place_colors.is_empty();
        if run.commands.len() < 2
            || !(self.base.as_ref()).is_some_and(|state| {
                state.inner.compiled.mesh.is_none() && reads(&state.inner.compiled.draws)
            })
        {
            return Ok(false);
        }
        // The content the commands draw through: their draw finds the facts of it again.
        self.facts.held = false;
        self.bind_content(!buffer.commands().inherits_buffers)?;
        let Some(state) = &self.pipeline else {
            return Ok(false);
        };
        let compiled = &state.inner.compiled;
        let draws = &compiled.draws;
        let ordered =
            self.core.capabilities.tile_image_color_read || self.core.capabilities.raster_order;
        let in_place = self.attachment_reads(compiled)?.in_place;
        Ok((draws.fetched.iter().chain(&draws.in_place_colors))
            .any(|&color| !(ordered && in_place.reads_color(color))))
    }

    /// The primitive types the commands of `run` may each be of under the encoder's pipeline state
    /// ([`Run::types`]); none where they are of one, as patches are.
    fn types_of<'r>(&self, run: &'r Run) -> &'r [Primitives] {
        let types = run.types();
        let patches = !types.is_empty()
            && (self.base.as_ref()).is_some_and(|state| state.inner.compiled.draws.patches);
        match patches {
            true => &[],
            false => types,
        }
    }

    /// Draws the commands of `run`, of `buffer`, each of the run's one primitive type, over the
    /// range the CPU gave or that a buffer holds (`held`: the buffer with the range's offset, and
    /// where the count kernel wrote the parts' counts): in one execution, or, `apart`
    /// ([`draws_apart`](Self::draws_apart)), each as a draw of its own, before which the encoder
    /// records what it does before a direct draw that reads the colour. The run is one execution's
    /// all the same, of one command a part, with one preprocess region.
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer).
    fn draw_run(
        &mut self,
        buffer: &IndirectCommandBuffer,
        run: &Run,
        held: Option<((&Buffer, u64), Option<PartCounts>)>,
        apart: bool,
    ) -> Result<(), Error> {
        if run.barrier {
            self.memory_barrier()?;
        }
        let Range { start, end } = run.commands;
        let range = held.map(|(range, _)| range);
        let counts = (held.and_then(|(_, counts)| counts)).map_or(Counted::Whole, Counted::Range);
        if apart {
            let types = std::slice::from_ref(&run.primitives);
            return self.draw_each((buffer, start..end, range), types, Some(counts));
        }
        if let (Counted::Range(_), true) = (counts, self.executes_over_records()) {
            return self.draw_counted(buffer, run, range, counts);
        }
        let whole = Call::Commands {
            buffer,
            first: start,
            sequences: end - start,
            indices: run.primitives.indices.as_ref(),
            range,
            counts,
            apart: None,
        };
        let topology = self.executed_topology(run.primitives.primitive_type);
        self.draw::<false>(topology, whole, Some([1, 0]))
    }

    /// Whether the device draws an execution's commands as multi-draws over their records
    /// ([`Indirect::reads_records`](crate::indirect::Indirect::reads_records)).
    fn executes_over_records(&self) -> bool {
        (self.core.indirect.as_ref()).is_some_and(|indirect| indirect.reads_records())
    }

    /// Draws the commands of `run`, of `buffer`, over the `range` a buffer holds, as multi-draws over
    /// their records of as many commands as the parts' `counts` say: in one execution, or, where its
    /// parts are more than a Vulkan command buffer takes such multi-draws, in several, one after
    /// another, each of whole parts ([`room_for_counted`](Self::room_for_counted)).
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer).
    #[inline(never)]
    fn draw_counted(
        &mut self,
        buffer: &IndirectCommandBuffer,
        run: &Run,
        range: Option<(&Buffer, u64)>,
        counts: Counted,
    ) -> Result<(), Error> {
        let part = self.execution_part(buffer, &run.primitives)?;
        let parts = COUNTED_DRAWS / KIND_DRAWS;
        let most = part.saturating_mul(parts);
        let topology = self.executed_topology(run.primitives.primitive_type);
        let Range { start, end } = run.commands;
        for (at, first) in (0..).zip((start..end).step_by(most as usize)) {
            let sequences = (end - first).min(most);
            self.room_for_counted(sequences.div_ceil(part))?;
            let some = Call::Commands {
                buffer,
                first,
                sequences,
                indices: run.primitives.indices.as_ref(),
                range,
                counts: counts.past(at * parts),
                apart: None,
            };
            self.draw::<false>(topology, some, Some([1, 0]))?;
        }
        Ok(())
    }

    /// Before a draw of `parts` parts of commands whose counts a buffer holds, on a device that
    /// draws over the records: room for their multi-draws in the Vulkan command buffer, at most
    /// [`COUNTED_DRAWS`] in all. Where it has none, the pass goes on in the next segment's
    /// ([`split_pass`](Self::split_pass)).
    ///
    /// Err: as `split_pass`.
    fn room_for_counted(&mut self, parts: u32) -> Result<(), Error> {
        let (draws, begun) = (parts * KIND_DRAWS, self.begun);
        match self.building().has_room_for_counted(draws, begun) {
            true => Ok(()),
            false => self.split_pass(),
        }
    }

    /// Draws the commands of `run`, of `buffer`, over the range the CPU gave or that a buffer holds
    /// at an offset (`range`), each a draw of its own under each of the `types` it may be of, in
    /// order, of which that of its own type draws: those of a type are of one execution.
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer).
    #[inline(never)]
    fn draw_types(
        &mut self,
        buffer: &IndirectCommandBuffer,
        run: &Run,
        types: &[Primitives],
        range: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        if run.barrier {
            self.memory_barrier()?;
        }
        self.draw_each((buffer, run.commands.clone(), range), types, None)
    }

    /// Draws each of `commands` of `buffer` as a draw of its own under each of `types`, in order,
    /// over the CPU's range or that of a buffer: as many as `counts` says of them from the first
    /// on, or, with none, those whose record names the type.
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer).
    #[inline(never)]
    fn draw_each(
        &mut self,
        (buffer, commands, range): (&IndirectCommandBuffer, Range<u32>, Option<(&Buffer, u64)>),
        types: &[Primitives],
        counts: Option<Counted>,
    ) -> Result<(), Error> {
        let Range { start, end } = commands;
        let executions: Vec<OnceCell<Execution>> = types.iter().map(|_| OnceCell::new()).collect();
        let counted = self.executes_over_records() && !matches!(counts, Some(Counted::Whole));
        let drew = (start..end).try_for_each(|first| {
            let at = first - start;
            (types.iter().zip(&executions)).try_for_each(|(primitives, execution)| {
                if counted {
                    self.room_for_counted(1)?;
                }
                let one = Call::Commands {
                    buffer,
                    first,
                    sequences: 1,
                    indices: primitives.indices.as_ref(),
                    range,
                    counts: match counts {
                        Some(counts) => counts.past(at),
                        None => Counted::Typed(primitives.primitive_type),
                    },
                    apart: Some(Apart {
                        execution,
                        at,
                        of: end - start,
                    }),
                };
                let topology = self.executed_topology(primitives.primitive_type);
                self.draw::<false>(topology, one, Some([1, 0]))
            })
        });
        // What the commands drawn use, those before a refused one too.
        for execution in executions.into_iter().filter_map(OnceCell::into_inner) {
            execution.kept(self.building());
        }
        drew
    }

    /// The topology an execution of commands draws under the encoder's pipeline state: a patch
    /// list for a post-tessellation vertex function, whose commands are patch draws of either
    /// kind, each patch one vertex; else that of the commands' `primitive_type`.
    fn executed_topology(&self, primitive_type: PrimitiveType) -> (vk::PrimitiveTopology, bool) {
        let patches = (self.base.as_ref()).is_some_and(|state| state.inner.compiled.draws.patches);
        match patches {
            true => (vk::PrimitiveTopology::PATCH_LIST, false),
            false => primitives(primitive_type),
        }
    }

    /// The part of an execution of `buffer`'s commands of `primitives` with the encoder's
    /// pipeline state ([`Drawn::part`](crate::indirect::Drawn::part)), as [`draw`](Self::draw)
    /// takes it.
    ///
    /// Err: as [`execute_commands_in_buffer`](Self::execute_commands_in_buffer) for the state and
    /// its content.
    pub(crate) fn execution_part(
        &mut self,
        buffer: &IndirectCommandBuffer,
        primitives: &Primitives,
    ) -> Result<u32, Error> {
        let Some(state) = &self.base else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        if state.inner.compiled.mesh.is_some() {
            return Err(Error::Refused(Refusal::MeshDraw));
        }
        // The content the execution draws through, whose pipeline may take other preprocess bytes:
        // its draw finds the facts of it again.
        self.facts.held = false;
        self.bind_content(!buffer.commands().inherits_buffers)?;
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let compiled = &state.inner.compiled;
        let Some(indirect) = &self.core.indirect else {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::Extension,
            }));
        };
        let draws = &compiled.draws;
        let state = (draws.patches, draws.control_point_index_type);
        let stages = indirect.limits.tessellation_stages;
        let kinds = executed(buffer, state, stages, primitives.indices.as_ref())?;
        if kinds.is_empty() {
            return Ok(1);
        }
        let (topology, _) = self.executed_topology(primitives.primitive_type);
        let tables = &self.tables;
        let words = compiled.binds_words(
            &self.program,
            !self.declared.heaps.is_empty(),
            |table, slot| {
                tables[table]
                    .texture(slot)
                    .is_some_and(|t| t.held_as_words())
            },
        );
        let raster = self.raster.drawn(true);
        let pipeline = compiled.pipeline(topology, raster, words.twin(false), self.own_inputs())?;
        let of = (&**compiled, pipeline);
        let drawn = indirect.drawn(&self.core, of, (buffer, buffer.size()), kinds)?;
        Ok(drawn.part())
    }

    /// Ends the rendering, runs the device's count kernel over the range at device address
    /// `range` for each of `runs`, an execution of its commands in parts of its second, records one
    /// global barrier and begins the rendering again, loading what it stored. Each run's third is
    /// then where its parts' counts lie, in the command buffer's ring. A run of more parts than the
    /// device's `maxComputeWorkGroupCount` takes a dispatch, with a parameter block of its own, for
    /// each [`PartCounts::block`] of them.
    ///
    /// Err: [`Error::Translation`] or [`Error::Vulkan`] where the kernel cannot be made;
    /// [`Error::Vulkan`] where the command buffer cannot record.
    fn execution_counts(
        &mut self,
        range: u64,
        runs: &mut [(Range<u32>, u32, Option<PartCounts>)],
    ) -> Result<(), Error> {
        use metal2vulkan::pipeline::{ExecutionCounts, OwnKernel};
        let pipeline = (self.core.own).pipeline(&self.core, OwnKernel::ExecutionCounts)?;
        let each = PartCounts::block(self.core.limits.max_group_count[0]);
        let parts =
            |commands: &Range<u32>, part: u32| (commands.end - commands.start).div_ceil(part);
        // Each run's blocks, written before the rendering ends: the ring may have no more room, and
        // the rendering that begins again waits for the one before it by the barrier after the
        // kernels alone.
        for (commands, part, counts) in runs.iter_mut() {
            let parts = parts(commands, *part);
            let mut bytes = Vec::new();
            for first in (0..parts).step_by(each as usize) {
                let block = bytes.len();
                let counts = 4 * (parts - first).min(each) as usize;
                bytes.resize(block + ExecutionCounts::COUNTS_AT as usize + counts, 0);
                for (at, word) in [
                    (ExecutionCounts::RANGE_AT, range as u32),
                    (ExecutionCounts::RANGE_AT + 4, (range >> 32) as u32),
                    (ExecutionCounts::CAPACITY_AT, commands.end),
                    (ExecutionCounts::PART_AT, *part),
                    (ExecutionCounts::FIRST_AT, commands.start + first * *part),
                ] {
                    bytes[block + at as usize..][..4].copy_from_slice(&word.to_le_bytes());
                }
            }
            let placed = self.building().write_ring_placed(&bytes)?;
            *counts = Some(PartCounts::new(placed, each));
        }
        let dispatches = (runs.iter())
            .filter_map(|(commands, part, counts)| Some((parts(commands, *part), (*counts)?)))
            .flat_map(|(parts, at)| {
                (0..parts).step_by(each as usize).map(move |first| {
                    let block: u64 = at.block_of(first);
                    (block, (parts - first).min(each))
                })
            });
        let dispatches: Vec<_> = dispatches.collect();
        self.counts_ahead(pipeline, &dispatches)
    }

    /// Ends the rendering, runs the compute `pipeline`, a kernel of the device's own that writes the
    /// counts of the commands an execution draws, over each of `dispatches`, its parameter block's
    /// address in the ring and its workgroups, records one global barrier and begins the rendering
    /// again, loading what it stored.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    fn counts_ahead(
        &mut self,
        pipeline: vk::Pipeline,
        dispatches: &[(u64, u32)],
    ) -> Result<(), Error> {
        // The commands fetch what the draws before them left of a colour, which the first of them
        // would find by `drew`: what a shadow holds of it is out of date from here.
        if self.drew {
            for shadowed in &mut self.shadowed {
                shadowed.barrier();
            }
        }
        self.drew = false;
        // The kernel records no barrier before it: before the rendering began, the pass's first
        // barrier orders its read of the range after every earlier command, of every stage, as the
        // execution that follows needs it.
        self.early = self.early.or(Some(Early::Execution));
        self.flush_away();
        self.interrupt(false, |building, core, _| {
            let command = building.ordered_command()?;
            for &(block, groups) in dispatches {
                // SAFETY: the command buffer is the current segment's and records outside any
                // rendering; the pipeline is the device's, of its layout, the kernel's push field
                // lies in the layout's one push range, of `PUSH_STAGES`, and its block in the
                // ring, which the command buffer keeps until it retires.
                unsafe {
                    building.bind_compute(core, command, (pipeline, Size::Whole, false));
                    let push = block.to_le_bytes();
                    if building.push_needed(&push) {
                        let (layout, stages) = (core.layout, PUSH_STAGES);
                        (core.device).cmd_push_constants(command, layout, stages, 0, &push);
                    }
                    core.device.cmd_dispatch(command, groups, 1, 1);
                }
            }
            building.barrier(command, Reach::Commands, Metric::OtherBarriers);
            Ok(())
        })
    }

    /// Whether every read through `texture`, of the image `target` renders, is of one level and
    /// slice, which an input attachment or a shadow's copy isolates from the rest of the image: a
    /// view of one level and slice of any type that is no cube and no volume, on a device without
    /// the feedback loop.
    fn fixed_slice(texture: &Arc<TextureInner>, target: &Target) -> bool {
        use crate::TextureType::{Cube, CubeArray, Type3D};
        let d = texture.descriptor();
        !matches!(d.texture_type, Cube | CubeArray | Type3D)
            && d.array_length == 1
            && d.mipmap_level_count == 1
            && !texture.looped()
            && !texture.texels()
            && texture.image() == target.attachment.image
            && !target.attachment.volume
            && target.attachment.aspects == vk::ImageAspectFlags::COLOR
            && texture.read_elsewhere().is_none()
    }

    /// Whether the pass's attachments whose texels lie in `bytes` all render one image,
    /// no two of them a level and layer in common: the feedback layout, which the whole image moves
    /// to, then holds each of them beside a read of any part of it.
    fn rendered_apart(&self, bytes: TexelBytes) -> bool {
        let rendered = || (self.pass.targets()).filter(move |t| bytes.meet(&t.texture));
        rendered().enumerate().all(|(at, t)| {
            let a = &t.attachment;
            rendered().skip(at + 1).all(|other| {
                let b = &other.attachment;
                a.image == b.image
                    && !a.volume
                    && (a.level != b.level
                        || a.layer + a.layers <= b.layer
                        || b.layer + b.layers <= a.layer)
            })
        })
    }

    /// Whether the pass moved `image` from home, or the draw does by `moves`.
    fn moves(&self, moves: &[Moved], image: vk::Image) -> bool {
        self.moved.iter().chain(moves).any(|m| m.image == image)
    }

    /// Has each texture a draw reads of an image that is out of home in the general layout, by its
    /// own moves (`found`) or an earlier draw's, take the element that names it there
    /// ([`TextureObject::element_beside`]), a texture of a slot before the one that moves it among
    /// them; not one read through a shadow.
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::AttachmentRead`] for a texture with no such element;
    /// [`Error::Vulkan`] where its view cannot be made.
    fn named_general(&self, found: &AttachmentReads, draws: &Draws) -> Result<(), Error> {
        let general = |image| {
            let mut moves = self.moved.iter().chain(&found.moves);
            moves.any(|m| m.to == vk::ImageLayout::GENERAL && m.image == image)
        };
        if self.moved.is_empty() && found.moves.is_empty() {
            return Ok(());
        }
        for &(table, slot, _) in &draws.textures {
            let Some(texture) = self.tables[table].texture(slot) else {
                continue;
            };
            if texture.texels()
                || !general(texture.image())
                || found.shadow_slots.contains(&(table, slot))
                || draws.queried.binary_search(&(table, slot)).is_ok()
            {
                continue;
            }
            if texture.element_beside()?.is_none() {
                return Err(attachment_read(match texture.depth_stencil_read() {
                    Some(_) => AttachmentReadCause::DepthStencil,
                    None => AttachmentReadCause::NoShadowView,
                }));
            }
        }
        Ok(())
    }

    /// Whether a draw samples `texture`, of the image whose level and layers `target` renders,
    /// from the image itself, with nothing copied, on a device that reads attachments through
    /// shadows. Vulkan bars a draw from the subresource its pass renders alone ("it must not be
    /// accessed in any way other than as an attachment", `VUID-vkCmdDraw-None-10795`;
    /// vkspec 1.4.366, 8.10.2) and asks one layout of every subresource the view reaches
    /// (`VUID-vkCmdDraw-imageLayout-00344`): the general layout, which the pass renders the
    /// attachment in and the image's other levels and layers move to
    /// ([`Moved::beside`]). So a texture that reaches the attachment and more is sampled so where
    /// Metal leaves what the attachment holds undefined to the draw: the pass's load wrote it
    /// whole, and nothing in the pass orders the load and the draws before this one ahead of it
    /// ([`contents_ordered`](Self::contents_ordered)). A function that reads the attachment there
    /// all the same races it under Metal and Vulkan alike. Once the pass `moved` the image, a
    /// texture of its other levels and layers alone is sampled so too. A slot read only at its
    /// fragment's `own` pixel reads its texture's first level and layer alone.
    ///
    /// Not where another attachment or a resolve of the pass lies in the image's bytes, where the
    /// pass renders the attachment in another layout, as one whose image takes no input attachment
    /// usage, nor, before the move, where a read declaration covers the image: a read beyond the
    /// draw's slots names its home layout.
    fn samples_beside(
        &self,
        texture: &Arc<TextureInner>,
        target: &Target,
        own: bool,
        moved: bool,
    ) -> bool {
        let a = &target.attachment;
        if !texture.reaches(a.level, a.layer, a.layers) {
            return moved;
        }
        let bytes = texture.texel_bytes_in();
        let alone = (self.pass.targets())
            .filter(|t| bytes.meet(&t.texture))
            .count()
            == 1
            && !(self.pass.resolving && (self.pass.resolves()).any(|r| bytes.meet(&r.texture)));
        // What is read is the attachment's alone: its own level and layers, or, at the
        // fragments' own pixels, the texture's first.
        let [level, layer] = texture.base();
        let within = match own {
            true => target.renders((level, layer)),
            false => texture.reaches_alone(a.level, a.layer, a.layers),
        };
        !self.contents_ordered
            && alone
            && !within
            && texture.image() == a.image
            && target.layout == vk::ImageLayout::GENERAL
            && target.writes_whole(self.pass.reach)
            && (moved || !self.declared.reads(&target.texture))
    }

    /// Whether a draw that writes `aspect` of the depth and stencil attachment `target` samples
    /// `texture`, of the same image and that aspect, from the image itself, with nothing copied:
    /// a level of a pyramid of depths drawn from another one. Vulkan bars the draw from the
    /// subresource it writes alone (`VUID-vkCmdDraw-None-10796` and `-12339`, `-10797` and
    /// `-12340` for the stencil; vkspec 1.4.366, 8.10.2), and asks one layout of every
    /// subresource the view reaches, the general one, as [`samples_beside`](Self::samples_beside)
    /// says of a colour. So it does where the texture reaches more than the attachment, and Metal
    /// leaves what the attachment holds undefined to the draw: the pass's load wrote it whole and
    /// no memory barrier of the pass ordered it ([`undefined`](Self::undefined)). A function that reads
    /// the attachment there all the same races it under Metal and Vulkan alike.
    ///
    /// Not where a resolve of the pass lies in the image's bytes, nor, before the pass `moved` the
    /// image from a home that is not the general layout, where a read declaration covers it: a
    /// read beyond the draw's slots names its home.
    fn samples_depth_beside(
        &self,
        texture: &Arc<TextureInner>,
        target: &Target,
        aspect: vk::ImageAspectFlags,
        moved: bool,
    ) -> bool {
        let a = &target.attachment;
        let bytes = texture.texel_bytes_in();
        let resolved =
            self.pass.resolving && (self.pass.resolves()).any(|r| bytes.meet(&r.texture));
        self.undefined.contains(aspect)
            && !resolved
            && !texture.reaches_alone(a.level, a.layer, a.layers)
            && texture.image() == a.image
            && (moved
                || a.home == vk::ImageLayout::GENERAL
                || !self.declared.reads(&target.texture))
    }

    /// Whether a fragment function's read of the pass's colour attachment `target` can be in
    /// place: of its own input attachment (`crate::render_pass::own_input`), or, on a device with
    /// coherent tile-image reads (`floor::Capabilities::tile_image_color_read`), of the tile image of an
    /// attachment of one plane that the pass renders itself, not through a stand-in.
    fn reads_in_place(&self, target: &Target) -> bool {
        (self.own_inputs() && crate::render_pass::own_input(target))
            || (self.core.capabilities.tile_image_color_read
                && target.stand_in.is_none()
                && target.attachment.aspects == vk::ImageAspectFlags::COLOR)
    }

    /// Whether a draw of `draws` reads colour `color` of the pass, `target`, which its fragment
    /// function fetches, in place. Without the loop, a colour the pass renders as its own input
    /// attachment, which the function reads through that input where its word says so, is read
    /// so: where its image holds the format itself, so the input, an attachment view, reads what
    /// the element reads. The shader moves an alpha held in red, reads an
    /// RGBX format's alpha as one, or exchanges red and blue when
    /// decoding single-plane XR codes, keeping alpha on `BGRA10_XR` and supplying one on either
    /// `BGR10_XR` format. A two-plane XR10 fetch decodes the colour codes and may take alpha from
    /// its own input. A tile image is read so too, which needs no usage and no layout of its
    /// image, but where the fetch reads a second plane. Either is read at the fragment's own
    /// layer, whatever slices of its texture the pass renders. Fixed for a pass, so the state set
    /// in it takes no content for a read of an array (`RenderCompiled::layered_fetches`).
    fn fetches_in_place(&self, draws: &Draws, color: u32, target: &Target) -> bool {
        let format = target.texture.descriptor().pixel_format;
        let held = target.texture.emulation();
        self.reads_in_place(target)
            && (self.own_inputs() || draws.planes_fetched.binary_search(&color).is_err())
            && draws.in_place_colors.binary_search(&color).is_ok()
            && (crate::texture::fetched_in_place(format, held)
                || (self.own_inputs()
                    && held == FormatEmulation::ExtendedRangeUnorm
                    && format == crate::PixelFormat::RGB10A82PXR10))
    }

    /// What a draw of `draws` reads of its pass's attachments through textures. A texture of the
    /// pass's depth or stencil attachment reads it in a rendering that attaches the aspect
    /// read-only ([`render_still`](Self::render_still)). Of a colour one, a texture whose image the
    /// pass renders and that reaches the level and layer of one of the image's attachments reads
    /// the attachment from any function of the draw, never writing it. Other attachments may
    /// render the image at other levels and layers, each apart from the others: any of them through
    /// the feedback loop, and without it only beside a view of one level and slice
    /// ([`fixed_slice`](Self::fixed_slice)). Through the feedback loop, one that
    /// reaches none reads its image at home, or, once the pass moved the image, in the feedback
    /// layout, never written, and the pass's first draw that reads an attachment moves its image.
    /// Without the loop, one that reaches the attachment and more of an image whose attachment
    /// Metal leaves undefined to the draw samples the image itself, in the general layout
    /// ([`samples_beside`](Self::samples_beside)); any other that reaches the attachment reads the
    /// image's shadow, into which the draw copies what it reads first; and one that reaches none
    /// reads its image at home, or in the general layout once the pass moved it. A slot
    /// the function only queries (`Draws::queried`) reads no texel and is none of these, in every
    /// stage: its element is the one a slot that reaches none names.
    ///
    /// A colour attachment the fragment function reads (`Draws::fetched`) is read so through its
    /// texture or its input attachment at the fragment's own pixel. An `RGB10A8_2P_XR10`
    /// colour's alpha comes from the plane's set-2 element at home in the feedback layout
    /// (`Draws::planes_fetched`), or from the plane's own input where the pass takes both.
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::AttachmentRead`] for a read the device cannot make, its
    /// [`AttachmentReadCause`] naming why, and of [`DrawKind::FetchedAttachment`] for a colour
    /// attachment the fragment function cannot read through its texture.
    fn attachment_reads(&self, compiled: &RenderCompiled) -> Result<AttachmentReads, Error> {
        let draws = &compiled.draws;
        let drawn = self.drawn(draws);
        let tables = &self.tables;
        let mut found = AttachmentReads {
            reads: false,
            looped: false,
            still: vk::ImageAspectFlags::empty(),
            planes: false,
            moves: Vec::new(),
            shadow_reads: Vec::new(),
            shadow_slots: Vec::new(),
            fetched: 0,
            sampled: 0,
            in_place: InPlace::default(),
            colors_beyond: 0,
            beyond: false,
        };
        let regions = self.pixel_regions();
        for &(table, slot, access) in &draws.textures {
            // A slot the function only queries reads no texel ("Query operations do not access
            // any texels in the image", vkspec 1.4.366, SPIR-V Image Query Instructions): no read
            // of an attachment. Its element names the texture's home, or the feedback layout once
            // the pass moved the image (`fill_push`); a query performs no memory access through
            // it, so the descriptor is not dynamically used ("A descriptor is dynamically used if
            // any shader invocation executes an instruction that performs any memory access using
            // the descriptor", VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT).
            if draws.queried.binary_search(&(table, slot)).is_ok() {
                continue;
            }
            let Some(texture) = tables[table].texture(slot) else {
                continue;
            };
            let bytes = texture.texel_bytes_in();
            let shared = || (self.pass.targets()).filter(move |t| bytes.meet(&t.texture));
            // A plane the pass renders in its stand-in (`crate::pass::StandIn`) holds what the
            // pass rendered only at its end, and so do a two-plane attachment's planes, which the
            // pass's store writes as it ends (`crate::pass::YCbCrTarget`). Until then they hold
            // what they held before the pass, and a draw reads that: Metal orders no draw's read of
            // a render target after another draw's writes of it but by a memory barrier, so what a
            // draw before one rendered is not the read's to see. After a barrier over render
            // targets it is, and the read is refused. A read of another of the surface's planes
            // (which share one hazard id) does not reach what the stand-in renders.
            let image = (!texture.texels()).then(|| texture.image());
            let stored = |t: &Target| {
                let planes = t.ycbcr.as_deref().map_or(&[][..], |y| &y.planes[..]);
                planes.iter().any(|p| Some(p.image) == image)
            };
            let stands = |t: &Target| t.stand_in.as_ref().is_some_and(|s| Some(s.plane) == image);
            let late = match (shared().any(stands), shared().any(stored)) {
                (true, _) => Some(AttachmentReadCause::StandIn),
                (_, true) => Some(AttachmentReadCause::StoredPlane),
                _ => None,
            };
            if let Some(cause) = late {
                if self.planes_late {
                    return Err(attachment_read(cause));
                }
                found.planes = true;
                continue;
            }
            let rendered = || shared().filter(|t| t.stand_in.is_none() && t.ycbcr.is_none());
            let Some(first) = rendered().next() else {
                continue;
            };
            // The first attachment of the image whose level and layer the texture reaches, of
            // every attachment of it the pass renders; else the first, which stands for the image
            // the pass moved.
            let reached = rendered().find(|t| {
                let a = &t.attachment;
                texture.reaches(a.level, a.layer, a.layers)
            });
            let reaches = reached.is_some();
            let target = reached.unwrap_or(first);
            let a = &target.attachment;
            // A texture buffer has no image to move.
            let moved = image.is_some_and(|image| self.moves(&found.moves, image));
            // One whose element names another layout than the image's home, in which the pass
            // renders it, is read through the loop whatever it reaches (`crate::away`).
            if !reaches && !moved && texture.read_elsewhere().is_none() {
                continue;
            }
            // A depth or stencil attachment is read from any function where the pass attaches the
            // aspect read-only, which every draw that does not write it lets it; and one the draw
            // writes, beside the level and layers it writes (`samples_depth_beside`). A texture
            // that reaches none reads the image in the general layout the pass moved it to, and
            // asks nothing of what the pass attaches; none names another layout than its image's
            // home (`TextureObject::read_elsewhere`), as a colour's alone may.
            if let Some(aspect) = texture.depth_stencil_read() {
                if !reaches {
                    continue;
                }
                if !self.written_aspects().intersects(aspect) {
                    found.still |= aspect;
                    continue;
                }
                if !self.samples_depth_beside(texture, target, aspect, moved) {
                    return Err(attachment_read(AttachmentReadCause::DepthStencil));
                }
                if !moved && a.home != vk::ImageLayout::GENERAL {
                    found.moves.push(Moved::beside(texture));
                }
                continue;
            }
            // Without the loop, only an attachment of the same image, disjoint from this fixed
            // view, can be ignored. Other images may alias the same storage.
            let conflicts = |other: &Target| {
                let b = &other.attachment;
                !std::ptr::eq(other, target)
                    && (b.image != a.image
                        || texture.reaches(b.level, b.layer, b.layers)
                        || !Self::fixed_slice(texture, target))
            };
            let shares = || match texture.looped() {
                true => rendered().nth(1).is_some() && !self.rendered_apart(bytes),
                false => {
                    let own = texture.image() != a.image && !bytes.same_rows(&target.texture);
                    own || rendered().any(conflicts)
                }
            };
            if let Some(color) = self
                .in_place_color(draws, (table, slot, access), texture, target)
                .filter(|_| !shared().any(conflicts))
            {
                found.in_place.slots.push((slot, color));
                found.sampled |= 1 << color;
                continue;
            }
            let cause = (texture.attachment_read_cause())
                .or_else(|| access.writes().then_some(AttachmentReadCause::Written))
                .or_else(|| shares().then_some(AttachmentReadCause::SharedImage));
            if let Some(cause) = cause {
                return Err(attachment_read(cause));
            }
            if !texture.looped() {
                // Track one rendered layer per read. Copies of a 3D image would
                // always address plane 0 (`region`).
                if a.layers > 1 && !Self::fixed_slice(texture, target) {
                    return Err(attachment_read(AttachmentReadCause::LayeredShadow));
                }
                if target.texture.descriptor().texture_type == crate::TextureType::Type3D {
                    return Err(attachment_read(AttachmentReadCause::DepthPlaneShadow));
                }
                // What the slot reads: at the fragment's own pixel, or all its texture reaches.
                let own = (table == FRAGMENT && draws.own_pixel.binary_search(&slot).is_ok())
                    .then_some(drawn);
                if self.samples_beside(texture, target, own.is_some(), moved)
                    && texture.element_beside()?.is_some()
                {
                    if !moved && a.home != vk::ImageLayout::GENERAL {
                        found.moves.push(Moved::beside(texture));
                    }
                    continue;
                }
                found
                    .shadow_reads
                    .push(ShadowRead::new(texture, target, own));
                found.shadow_slots.push((table, slot));
                continue;
            }
            found.reads |= reaches;
            found.looped = true;
            // Beyond the fragments' own pixels: a slot that reaches the attachment but the
            // fragment function's slots it reads only at its own pixel (`Draws::own_pixel`, the
            // fragment table's alone), in a pass whose regions order such a read. A slot of the
            // same index of another function is beyond them: no barrier inside a rendering
            // reaches a stage before the fragments'.
            let own_pixel = table == FRAGMENT && draws.own_pixel.binary_search(&slot).is_ok();
            // Nor is a pixel of another texture over other rows of the attachment's buffer the
            // attachment's at that place.
            let placed = texture.image() == a.image || bytes.same_rows(&target.texture);
            let beyond = !(regions && own_pixel && placed);
            found.beyond |= reaches && beyond;
            if reaches {
                let mut read = 0;
                for (color, t) in self.pass.colors.iter().enumerate() {
                    let reached = t.as_ref().is_some_and(|t| {
                        let b = &t.attachment;
                        b.image == a.image && texture.reaches(b.level, b.layer, b.layers)
                    });
                    read |= u8::from(reached) << color;
                }
                found.sampled |= if own_pixel { read } else { 0 };
                found.colors_beyond |= if beyond { read } else { 0 };
            }
            // The attachment's image, and the texture's own where it is another over the same
            // bytes of a buffer: its second element names the feedback layout too.
            for of in [TextureObject::object(&target.texture), texture] {
                if !self.moves(&found.moves, of.image()) {
                    found.moves.push(Moved::of(of));
                }
            }
        }
        self.named_general(&found, draws)?;
        let color_of = |color| (self.pass.colors.get(color as usize)).and_then(Option::as_ref);
        let fetched = || {
            Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::FetchedAttachment,
            }))
        };
        // Each colour attachment the fragment function reads (`[[color(n)]]`), at the fragment's own
        // pixel: a 2D texture (a 2D multisample one in a multisampled pass), a 2D array texture (a
        // multisampled one) or a cube's faces, which the function fetches at the layer its fragment
        // renders, counted from the first the pass renders (`RenderCompiled::layered`), and one face
        // as a 2D texture, or a 3D texture's planes, past the pass's first. A shader reaches it and
        // the device reads attachments through it, and no other attachment of the pass shares its
        // image (a surface's planes share one hazard id) but at another level or layer, and without the loop only for a texture of one level and
        // slice. The texture's second element reads it where the pass renders the texture's first
        // level from its first slice; through the loop another level or first slice, or a cube's
        // faces, is read through a view of its own (`PartFetches`), and an alpha plane has none. An
        // `RGB10A8_2P_XR10` attachment's own alpha plane (`Pass::planes`) shares its texture's
        // hazard id and not the image the read reaches, its colour plane's.
        for &color in &draws.fetched {
            let Some(target) = color_of(color) else {
                return fetched();
            };
            if self.fetches_in_place(draws, color, target) {
                found.in_place.read_color(color);
                // A tile image's read is in rasterization order with the attachment's writes.
                if !self.core.capabilities.tile_image_color_read {
                    found.fetched |= 1 << color;
                }
                continue;
            }
            let texture = &target.texture;
            let a = &target.attachment;
            let bytes = texture.texel_bytes_in();
            let planes = (self.pass.planes.iter())
                .filter(|p| bytes.meet(&p.texture))
                .count();
            let layered = compiled.layered();
            let arrayed = layered.arrays & 1 << color != 0;
            let shaped = match texture.descriptor().texture_type {
                crate::TextureType::Type2D | crate::TextureType::Type2DMultisample => !arrayed,
                crate::TextureType::Type2DArray
                | crate::TextureType::Type2DMultisampleArray
                | crate::TextureType::Cube
                | crate::TextureType::CubeArray => arrayed == texture.fetched_arrayed(a.layers),
                // Through the loop alone: Vulkan takes no depth plane as an input attachment.
                crate::TextureType::Type3D => texture.looped() && layered.volumes & 1 << color != 0,
                _ => false,
            };
            let whole = texture.fetched_part(a).is_none();
            let placed =
                whole || texture.looped() && draws.planes_fetched.binary_search(&color).is_err();
            let readable = shaped
                && target.stand_in.is_none()
                && target.ycbcr.is_none()
                && texture.attachment_reads()
                && placed
                && texture.second_resource_id().index != 0
                && ((self.pass.targets())
                    .filter(|t| bytes.meet(&t.texture))
                    .count()
                    == 1 + planes
                    || self.rendered_apart(bytes)
                        && (texture.looped()
                            || Self::fixed_slice(TextureObject::object(texture), target)));
            if !readable {
                return fetched();
            }
            // Its alpha plane, read through set 2 in the feedback layout: its texture's own
            // element, where the pass renders the plane in that layout, its home, as the device's
            // image format query made it (`Plan::plane_loop`); or, for one over a surface's bytes,
            // an element the texture takes for such reads, the draw moving the plane there with
            // its colour plane (`Move`).
            let mut plane_move = None;
            if draws.planes_fetched.binary_search(&color).is_ok() {
                if !texture.looped() {
                    return fetched();
                }
                let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
                match TextureObject::object(texture).alpha_plane() {
                    None => {
                        let plane = (self.pass.planes.iter()).find(|p| bytes.meet(&p.texture));
                        if plane.is_none_or(|p| p.layout != looped) {
                            return fetched();
                        }
                    }
                    Some(alpha) => {
                        let image = alpha.image();
                        let plane = (self.pass.planes.iter()).find(|p| p.attachment.image == image);
                        let element = TextureObject::object(texture).ensure_plane_fetch()?;
                        let (Some(p), Some(_)) = (plane, element) else {
                            return fetched();
                        };
                        plane_move =
                            (p.layout != looped).then(|| Moved::of(TextureObject::object(alpha)));
                    }
                }
            }
            if texture.ensure_fetched_element_at(a)?.is_none() {
                return fetched();
            }
            if !texture.looped() {
                let texture = TextureObject::object(texture);
                (found.shadow_reads).extend(ShadowRead::fetched(texture, target, drawn));
                continue;
            }
            found.reads = true;
            found.looped = true;
            found.fetched |= 1 << color;
            found.beyond |= !self.fetch_regions();
            if !self.moves(&found.moves, a.image) {
                found.moves.push(Moved::of(TextureObject::object(texture)));
            }
            // After its colour plane's.
            found.moves.extend(plane_move);
        }
        // In-place-only colour reads (such as 32-bit float shader blends) have no pushed sampled
        // fallback and must read the pass's own input attachment or coherent tile image.
        for &color in &draws.in_place_colors {
            if draws.fetched.binary_search(&color).is_ok() {
                continue;
            }
            let Some(target) = color_of(color) else {
                return fetched();
            };
            if !self.reads_in_place(target) || target.texture.emulation() != FormatEmulation::Direct
            {
                return fetched();
            }
            found.in_place.read_color(color);
            if !self.core.capabilities.tile_image_color_read {
                found.fetched |= 1 << color;
            }
        }
        Ok(found)
    }

    /// The colour of the pass a texture slot of `draws` reads in place, on a device without the
    /// feedback loop: a slot of the fragment function it reads only at its own pixel, through
    /// the input attachment of the colour its word names where the word says so
    /// (`Draws::in_place_textures`), that does not write, bound to a texture whose image, first
    /// level and layer, format held as itself (`FormatEmulation::Direct`, so its sampled view's
    /// components are an attachment view's), identity components, 2D type and single sample are
    /// those of a
    /// colour, one of the first `floor::Capabilities::in_place_colors`, that the pass renders as its
    /// own input attachment
    /// (`crate::render_pass::own_input`). The caller checks the other attachments for conflicts.
    /// Such a slot's every texel
    /// read is a fetch at level 0 of its fragment's own pixel, which is that attachment's texel at
    /// the pixel (`docs/RESOURCE-ID.md`). `None` for any other.
    fn in_place_color(
        &self,
        draws: &Draws,
        (table, slot, access): (usize, u32, Access),
        texture: &Arc<TextureInner>,
        target: &Target,
    ) -> Option<u32> {
        if table != FRAGMENT
            || access.writes()
            || draws.in_place_textures.binary_search(&slot).is_err()
        {
            return None;
        }
        let inputs = self.core.capabilities.in_place_colors as usize;
        let color = (self.pass.colors.iter().take(inputs))
            .position(|t| t.as_ref().is_some_and(|t| std::ptr::eq(t, target)))?;
        let a = &target.attachment;
        let d = texture.descriptor();
        // An input follows the fragment's layer. A 2D view always reads its own slice.
        let same = self.own_inputs()
            && crate::render_pass::own_input(target)
            && a.layers == 1
            && !texture.texels()
            && texture.image() == a.image
            && texture.base() == [a.level, a.layer]
            && texture.format() == a.format
            && texture.emulation() == FormatEmulation::Direct
            && !texture.swizzled()
            && d.texture_type == crate::TextureType::Type2D
            && d.sample_count == 1;
        same.then_some(color as u32)
    }

    /// The part of a draw that each draw that reaches an attachment of its pass through a texture,
    /// a Managed buffer's device copy or a texture over one, or, with `overs`, binds a texture
    /// over a buffer in an image of its own, reaches memory outside its resources or reads while
    /// such an image is ahead of its buffer, works out again: the attachments it reads (`reads`,
    /// [`attachment_reads`](Self::attachment_reads)), their images moved, which orders everything
    /// before, or the barrier owed paid, and without the feedback loop what their shadows do not
    /// hold copied; then the copies it needs first, its textures over a buffer in an image of
    /// their own (`crate::over`), where `overs`, and the textures over a Managed buffer's device
    /// copy it reaches (`crate::over::ManagedOvers`), each recorded between the rendering's end
    /// and its new beginning. `index` is its index buffer, its indirect arguments' buffer, an
    /// execution's range buffer among them, and a patch draw's patch and control-point index
    /// buffers; a patch draw reads the tessellation factor buffer as such, but for an execution
    /// (`commands`), whose commands carry their own factors' addresses. An execution reaches
    /// memory outside its resources through its commands' slots.
    fn draw_reaches(
        &mut self,
        reads: Option<AttachmentReads>,
        index: [Option<&Buffer>; 4],
        overs: bool,
        commands: bool,
    ) -> Result<(), Error> {
        match reads {
            Some(found) => {
                // A move orders everything before it. Else a read beyond the fragments' own pixels
                // pays the barrier a memory barrier owes by ending the rendering, and a read at
                // them alone pays it by region, which orders no other pixel, so a later read beyond
                // them still owes it. One that reads no pixel a draw rendered since the last
                // barrier leaves it owed.
                if !found.moves.is_empty() {
                    self.attachment_moves(found.moves)?;
                } else if found.reads && found.beyond && self.owed {
                    self.ordered()?;
                } else if found.reads && self.near_drawn() {
                    self.pixel_ordered(vk::AccessFlags2::SHADER_SAMPLED_READ)?;
                }
                if !found.shadow_reads.is_empty() {
                    self.shadow_copies(&found.shadow_reads)?;
                }
                self.shadow_slots = found.shadow_slots;
                self.in_place = found.in_place;
                self.push_filled = false;
                if found.reads {
                    recording(&mut self.building).count(Metric::AttachmentLoopReads);
                }
                if self.in_place.reads() {
                    self.building().count(Metric::AttachmentInPlaceReads);
                }
            }
            None => self.clear_attachment_reads(),
        }
        let Some(state) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let draws = &state.inner.compiled.draws;
        let tables = &self.tables;
        let factors = (self.factors.as_ref())
            .filter(|_| draws.patches && !commands)
            .map(|(buffer, _)| &**buffer);
        let building = recording(&mut self.building);
        let vertex_reads = (draws.bindings.iter())
            .filter_map(|&DrawBinding { index, .. }| tables[VERTEX].buffer(index))
            .chain(index.into_iter().flatten().map(BufferObject::object))
            .chain(factors);
        let copies = match overs {
            false => over::Copies::default(),
            true => {
                // The buffers it reads owe copies back only where it reaches memory outside its
                // resources or such an image is ahead of its buffer.
                let outside = outside(draws, commands);
                let buffers = outside != Outside::Nothing || building.overs_ahead();
                let vertex = (vertex_reads.clone())
                    .filter(|_| buffers)
                    .map(|buffer| (Reached::Buffer(buffer.span()), Access::Read));
                let reached = slots(
                    draws,
                    tables,
                    &self.declared.all.each,
                    buffers,
                    (false, true),
                );
                building.overs_owed(reached.chain(vertex), outside)
            }
        };
        let read = vertex_reads.map(|buffer| (Through::Buffer(buffer), Access::Read));
        let bound = through(draws, tables, draws.textures.iter().copied());
        // What it declared, as its functions reach memory past their slots; an execution's commands
        // may each reach any of it.
        let past = [
            commands || draws.reads_unbound,
            commands || draws.writes_unbound,
            draws.writes_handles,
        ];
        let named = declared_through(&self.declared.all.each, past);
        self.facts.turn = Some(building.managed_turn);
        let sides = building.managed_before(bound.chain(read).chain(named));
        self.overs_between(copies, sides)?;
        self.overs_after(commands);
        Ok(())
    }

    /// Asks again the usage of each texture the draw may sample out of its home layout, of a draw
    /// whose facts hold: another texture placed over one since they were found takes away the read
    /// its usage does not ask (`crate::away`), the one thing they hold that no call of the encoder
    /// changes.
    #[cold]
    fn asks_away(&self) -> Result<(), Error> {
        let Some(state) = &self.pipeline else {
            return Ok(());
        };
        for &(table, slot, asked) in &state.inner.compiled.draws.usages {
            let table_of = &self.tables[table];
            if table_of.samples_away >> slot & 1 == 1 {
                if let Some(texture) = table_of.texture(slot) {
                    check_usage(stage_of(table), slot, asked, texture)?;
                }
            }
        }
        Ok(())
    }

    /// The images the draw samples out of their home layout, through its slots or a read
    /// declaration, move first, between the rendering's end and its new beginning, or before it
    /// (`crate::away`). One that is an attachment of the pass is the feedback loop's to move
    /// ([`attachment_reads`](Self::attachment_reads)), and one the pass resolves into stays.
    fn sampled_away(&mut self) -> Result<(), Error> {
        let Some(state) = &self.pipeline else {
            return Ok(());
        };
        let tables = &self.tables;
        let pass = &self.pass;
        let attached = |texture: &Arc<TextureInner>| {
            let bytes = texture.texel_bytes_in();
            pass.targets().any(|t| bytes.meet(&t.texture))
                || (pass.resolving && pass.resolves().any(|r| bytes.meet(&r.texture)))
        };
        let mut owed = Vec::new();
        let slots = (state.inner.compiled.draws.textures.iter()).filter(|(table, slot, access)| {
            tables[*table].samples_away >> slot & 1 == 1 && access.reads()
        });
        for &(table, slot, _) in slots {
            // Another thread placed a texture over it since the draw asked its usage.
            if let Some(texture) = tables[table].texture(slot).filter(|&t| !attached(t)) {
                if !self.away.owes(texture, &mut owed) {
                    return Err(usage_refused(stage_of(table), slot, texture));
                }
            }
        }
        let declared = (self.declared.all.each.iter())
            .filter(|(_, access, ..)| access.reads())
            .filter_map(|(_, _, texture, ..)| texture.as_deref());
        for texture in declared.filter(|&t| !attached(t)) {
            self.away.owes(texture, &mut owed);
        }
        if owed.is_empty() {
            return Ok(());
        }
        let moves = away::barriers(&owed);
        // A count that cannot be split fails the draw though the moves are recorded: the encoder
        // keeps the images it moved, and no others.
        let mut moved = false;
        let answer = self.interrupt(false, |building, _, _| {
            building.move_images(&moves)?;
            moved = true;
            Ok(())
        });
        if moved {
            self.away.moved(owed);
        }
        answer
    }

    /// Records `moves`, layout changes of images that are no attachment of the pass, before the
    /// next draw: between the rendering's end and its new beginning, or before it. Nothing where
    /// there are none.
    fn move_images(&mut self, moves: &[vk::ImageMemoryBarrier2<'static>]) -> Result<(), Error> {
        if moves.is_empty() {
            return Ok(());
        }
        self.interrupt(false, |building, _, _| building.move_images(moves))
    }

    /// Whether the pass wrote a heap placement with links other than by its draws' functions, once
    /// a draw copied into the shadow of the attachment of hazard id `shadowed`, a heap texture:
    /// another attachment, which its draws render, or the visibility result buffer, which its end
    /// writes. Either may lie over the shadowed attachment's bytes. Every other attachment over a
    /// buffer counts, its placement not asked: its buffer has none where the program placed it in
    /// the heap's block and not in the heap. The next pass's uses do not
    /// always show it: they owe the shadowed attachment a move only where the other was marked
    /// written after it (`crate::alias`), and one pass marks its attachments in their order,
    /// whichever is over which.
    fn wrote_over(&self, shadowed: u32) -> bool {
        let linked = |place: Option<&Arc<alias::Placement>>| place.is_some_and(|p| p.linked());
        let results = (self.visibility.as_ref()).filter(|_| !self.results.is_empty());
        results.is_some_and(|buffer| linked(buffer.placement()))
            || (self.pass.targets()).any(|t| {
                t.texture.hazard_id() != shadowed
                    && (t.texture.backing() != crate::TextureBacking::Texture
                        || linked(TextureObject::object(&t.texture).placement()))
            })
    }

    /// [`draw_aliases`](Self::draw_aliases) of a draw that reads the buffers `named` beside what is
    /// bound and declared: nothing where the last draw's look at that stands, and the number of each
    /// of `named`, a read of which owes nothing else. False where the draw writes a placement that
    /// takes part, reads one whose check a segment ends for, or owes an image a move home. A write's
    /// look never stands: what another command buffer's encoder noted since of a texture under the
    /// bytes may have it take a barrier ([`alias::takes_over`]).
    #[inline(never)]
    fn placed_apart(&mut self, named: [Option<&Buffer>; 2]) -> bool {
        let building = recording(&mut self.building);
        let now = building.number();
        if self.facts.placed != Some(now) {
            let Some(state) = (self.pipeline.as_ref()).filter(|_| !self.away.meets()) else {
                return false;
            };
            let every = &self.declared.all.each[..];
            let looks = self.declared.all.apart.looks(every, building);
            let declared = if looks { every } else { &[] };
            let all = placements(&state.inner.compiled.draws, &self.tables, declared, false);
            let uses = building.heap_uses(all);
            if uses.iter().any(|(_, how)| !how.reads()) {
                return false;
            }
            if !uses.is_empty() {
                if needs_render_split(building, &uses, &self.pass, false) {
                    return false;
                }
                let moves = building.alias_marks(&uses);
                debug_assert!(moves.is_empty(), "a read moves nothing in place");
            }
            self.facts.placed = Some(now);
        }
        for buffer in named.into_iter().flatten() {
            if let Some(place) = BufferObject::object(buffer).placement() {
                place.used_by(now, false);
            }
        }
        true
    }

    /// Whether a draw that reads the buffers `named` beside what is bound and declared owes no
    /// copy of a texture over a buffer in an image of its own (`crate::over`): asked of what is
    /// bound and declared once, while neither it nor what the segment did to such textures changes.
    #[inline(never)]
    fn overs_stand(&mut self, named: [Option<&Buffer>; 2]) -> bool {
        let building = &*recording(&mut self.building);
        let read = |buffer: &Arc<BufferInner>| (Reached::Buffer(buffer.span()), Access::Read);
        let ahead = building.overs_ahead();
        if ahead {
            let named =
                (named.into_iter().flatten()).map(|buffer| read(BufferObject::object(buffer)));
            if !building.overs_stand(named, Outside::Nothing) {
                return false;
            }
        }
        let turn = building.overs_turn();
        if turn.is_some() && self.facts.apart == turn {
            return true;
        }
        let Some(state) = &self.pipeline else {
            return false;
        };
        let (draws, tables) = (&state.inner.compiled.draws, &self.tables);
        let outside = outside(draws, false);
        let buffers = outside != Outside::Nothing || ahead;
        let vertex = (draws.bindings.iter())
            .filter(|_| buffers)
            .filter_map(|&DrawBinding { index, .. }| tables[VERTEX].buffer(index))
            .map(read);
        let declared = &self.declared.all.each;
        let reached = slots(draws, tables, declared, buffers, (false, true));
        let stands = building.overs_stand(reached.chain(vertex), outside);
        if stands {
            self.facts.apart = turn;
        }
        stands
    }

    /// A draw's uses of heap placements with links (`crate::alias`): its marks, the segment ended
    /// first where the move of a texture it is the first to use would go ahead of an earlier
    /// command that used the same bytes ([`split_pass`](Self::split_pass)), and the
    /// moves of the heap textures it writes that an alias's write left stale, recorded between the
    /// rendering's end and its new beginning. Beside its functions' slots and the encoder's
    /// declarations it reads the buffers of `reads`, those its call names (its indices', its
    /// arguments' and a patch draw's indices'), its vertex descriptor's streams and a patch draw's
    /// factors, but an execution's (`commands`), whose commands name their own.
    // Apart from the draw it is called in: inlined there, it costs the draws that do not call it.
    #[inline(never)]
    fn draw_aliases(&mut self, reads: [Option<&Buffer>; 4], commands: bool) -> Result<(), Error> {
        self.facts.placed = None;
        let met = self.away.met();
        self.move_images(&met)?;
        let mut split = false;
        let (mut moves, over, copies) = loop {
            let Some(state) = &self.pipeline else {
                return Ok(());
            };
            let draws = &state.inner.compiled.draws;
            let tables = &self.tables;
            let building = recording(&mut self.building);
            let now = building.number();
            let every = &self.declared.all.each[..];
            let looks = self.declared.all.apart.looks(every, building);
            let factors = (self.factors.as_ref())
                .filter(|_| draws.patches && !commands)
                .map(|(buffer, _)| &**buffer);
            let all = |looks: bool| {
                let read = (reads.into_iter().flatten().map(BufferObject::object))
                    .chain(factors)
                    .map(|buffer| (buffer.placement(), Access::Read.into()));
                let declared = if looks { every } else { &[] };
                placements(draws, tables, declared, commands).chain(read)
            };
            let uses = building.heap_uses(all(looks));
            if !commands && uses.iter().all(|(_, how)| how.reads()) {
                self.facts.placed = Some(now);
            }
            if uses.is_empty() {
                return Ok(());
            }
            if !split
                && needs_render_split(
                    building,
                    &uses,
                    &self.pass,
                    self.fresh_pass && !self.pass_drew,
                )
            {
                drop(uses);
                self.split_pass()?;
                // Rebuild with the new segment number. Overlap within this draw cannot
                // require another split.
                split = true;
                continue;
            }
            let moves = building.alias_marks(&uses);
            let copies = building.overs_taken(&uses, &moves);
            // A buffer's write over a texture's, in the pass: the barrier between them, which reaches
            // every command, interrupts it as a move does (`alias::takes_over`).
            let over = building.takes_over(&uses);
            if over {
                building.heap_uses_moved(all(true));
            }
            break (moves, over, copies);
        };
        // Ahead of the moves: what a texture over a heap's buffer holds goes back to bytes that a
        // texture the draw writes takes (`crate::over::Overs::taken`).
        self.overs_between(copies, over::Sides::default())?;
        // An attachment of the pass is in the layout the pass renders it in, which a move from
        // undefined would leave: it stays as the pass's begin left it.
        let pass = &self.pass;
        moves.retain(|m| !pass.targets().any(|t| t.attachment.image == m.image));
        if moves.is_empty() && !over {
            return Ok(());
        }
        self.shadows_written();
        self.interrupt(false, |building, core, _| {
            let command = building.current()?;
            // SAFETY: the rendering ended, and the command buffer keeps each texture it uses
            // until it retires.
            unsafe {
                alias::record(
                    &core.device,
                    command,
                    &moves,
                    Metric::OtherBarriers,
                    &mut |m| building.count(m),
                )
            };
            building.unordered().clear();
            Ok(())
        })
    }

    /// After a draw of the pipeline state: what it wrote, for the textures over a buffer in an
    /// image of their own (`crate::over`). An execution's (`commands`) writes where its commands'
    /// slots reach, outside its resources, where the state writes memory.
    // Inlined, with `Building::overs_after_again`: out of line the two cost a draw about 20 instructions
    // more, of about 290, while a texture over a buffer lives (lavapipe).
    #[inline(always)]
    fn overs_after(&mut self, commands: bool) {
        let Some(state) = &self.pipeline else {
            return;
        };
        let building = recording(&mut self.building);
        let draws = &state.inner.compiled.draws;
        let written = || {
            let declared = self.declared.all.written();
            slots(
                draws,
                &self.tables,
                declared,
                true,
                (true, draws.writes_handles),
            )
        };
        match commands {
            true if !building.copies_over() => building.overs_untracked(),
            true => building.overs_after(written(), draws.writes_unbound || draws.writes_memory),
            false => building.overs_after_again(written, draws.writes_unbound),
        }
    }

    /// Records the dynamic state that changed since the last draw, and the draw's topology and
    /// primitive restart (`primitives`) where they changed; the scissor empty where the draw is
    /// `hidden`, and the encoder's again at the next draw that is not. A mesh draw's topology is
    /// what its mesh function emits, with no restart (`None`): its pipeline holds no input
    /// assembly, which leaves the encoder's recorded topology as it was (the specification's
    /// dynamic state rules).
    ///
    /// # Safety
    ///
    /// The encoder's command buffer is inside its pass's rendering.
    unsafe fn record_state(
        &mut self,
        primitives: (vk::PrimitiveTopology, Option<bool>),
        hidden: bool,
    ) {
        let command = self.command;
        let dirty = self.dirty;
        self.dirty = 0;
        self.primitives = primitives;
        // As many scissors as viewports, as Vulkan's with-count states require.
        let cut = dirty & (VIEWPORT | SCISSOR) != 0 || hidden != self.hidden;
        let scissors = cut.then(|| {
            self.viewports.map(|at, _| match hidden {
                true => vk::Rect2D::default(),
                false => rect(self.drawn_through(at)),
            })
        });
        self.hidden = hidden;
        let device = &self.core.device;
        let viewports = (dirty & VIEWPORT != 0).then(|| {
            self.viewports.map(|i, viewport| {
                let mut at = match self.mapped >> i & 1 {
                    0 => vk_viewport(viewport, self.raster.clip.open_gl()),
                    // A viewport twin's vertex function folds the map into its position.
                    _ => vk_viewport(&self.mapped(i).0, self.raster.clip.open_gl()),
                };
                // A depth range twin's folds the range.
                if self.folded.depth() {
                    let clamps = self.raster.clip.clamps();
                    [at.min_depth, at.max_depth] = depth_fold(viewport, clamps).1;
                }
                at
            })
        });
        let held = recording(&mut self.building).dynamic();
        // SAFETY: the command buffer records; each state is dynamic in every render pipeline, but
        // the line width, which the draw's takes where its `line_width` says so.
        unsafe {
            if let Some(viewports) = viewports {
                if held.viewports_needed(&viewports) {
                    device.cmd_set_viewport_with_count(command, &viewports);
                }
            }
            if let Some(scissors) = scissors {
                if held.scissors_needed(&scissors) {
                    device.cmd_set_scissor_with_count(command, &scissors);
                }
            }
            if dirty & CULL != 0 {
                let mode = match self.cull_mode {
                    CullMode::None => vk::CullModeFlags::NONE,
                    CullMode::Front => vk::CullModeFlags::FRONT,
                    CullMode::Back => vk::CullModeFlags::BACK,
                };
                if needed(&mut held.cull, mode) {
                    device.cmd_set_cull_mode(command, mode);
                }
            }
            if dirty & FRONT != 0 {
                let face = match self.winding {
                    Winding::Clockwise => vk::FrontFace::CLOCKWISE,
                    Winding::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
                };
                if needed(&mut held.front, face) {
                    device.cmd_set_front_face(command, face);
                }
            }
            // Of the tests, the fields that differ from the ones last recorded. A draw whose
            // tests are not dirty copies none of them.
            if dirty & (DEPTH | STENCIL) != 0 && held.tests != Some(self.tests) {
                record_tests(device, command, self.tests, held.tests);
                held.tests = Some(self.tests);
            }
            if dirty & REFERENCE != 0 && needed(&mut held.reference, self.stencil_reference) {
                record_reference(device, command, self.stencil_reference);
            }
            if dirty & BLEND != 0 {
                let mut color = self.blend_color;
                let order =
                    |of: &Lent<RenderPipelineState>| of.inner.compiled.draws.blend_color_order;
                match self.pipeline.as_ref().map(order) {
                    Some(BlendColorOrder::Rotated) => color.rotate_right(1),
                    Some(BlendColorOrder::Exchanged) => color.swap(0, 2),
                    _ => {}
                }
                if needed(&mut held.blend, color.map(f32::to_bits)) {
                    device.cmd_set_blend_constants(command, &color);
                }
            }
            // Metal biases triangles alone, where the bias or the slope scale is not zero, and
            // Vulkan may bias lines and points too ("Depth bias may also be applied to line and
            // point topology primitives received by the rasterizer").
            let [constant, slope, clamp] = self.depth_bias;
            let (topology, restart) = primitives;
            let triangles = !matches!(
                topology,
                vk::PrimitiveTopology::LINE_LIST
                    | vk::PrimitiveTopology::LINE_STRIP
                    | vk::PrimitiveTopology::POINT_LIST
            );
            let biased = triangles && (constant != 0.0 || slope != 0.0);
            if dirty & BIAS != 0 && needed(&mut held.bias, self.depth_bias.map(f32::to_bits)) {
                device.cmd_set_depth_bias(command, constant, clamp, slope);
            }
            if needed(&mut held.biased, biased) {
                device.cmd_set_depth_bias_enable(command, biased);
            }
            if let Some(restart) =
                restart.filter(|&restart| needed(&mut held.topology, (topology, restart)))
            {
                device.cmd_set_primitive_topology(command, topology);
                device.cmd_set_primitive_restart_enable(command, restart);
            }
            // A draw through a pipeline that draws no lines records no width: the next one that
            // does binds its pipeline, and records the width there.
            if dirty & LINE_WIDTH != 0 {
                let building = recording(&mut self.building);
                if building.last_draw.line_width {
                    record_line_width(&self.core, building, command, self.line_width);
                }
            }
            // A pass's own sample locations, once, before its first draw: the dynamic state of
            // every pipeline its draws take (`Raster::positions`), which no other pipeline's bind
            // disturbs between them. The command buffer records on a device that enabled the
            // extension, as the pass's positions are there.
            if let Some(positions) =
                (self.pass.positions.as_ref()).filter(|_| dirty & LOCATIONS != 0)
            {
                positions.record(command);
            }
        }
    }

    /// The pixels a draw covers through viewport `at`, per axis `[first, end)`: its scissor
    /// rectangle (the one rectangle where one is set, and none past those set where several are)
    /// cut to the pixels the viewport covers.
    fn drawn_through(&self, at: usize) -> [[u32; 2]; 2] {
        let pixels = viewport_pixels(&self.viewports[at], self.pass.area);
        let scissor = match &self.scissors {
            Several::One(scissor) => *scissor,
            Several::Many(scissors) => scissors.get(at).copied().unwrap_or_default(),
        };
        [0, 1].map(|axis| {
            let first = scissor[axis][0].max(pixels[axis][0]);
            let end = scissor[axis][1].min(pixels[axis][1]);
            [first, end.max(first)]
        })
    }

    /// The pixels a draw of `draws` covers, per axis `[first, end)`: those through viewport 0, or
    /// through every viewport set where its vertex function selects one, their bounds.
    fn drawn(&self, draws: &Draws) -> [[u32; 2]; 2] {
        self.drawn_over(match draws.selects_viewport {
            true => self.viewports.len(),
            false => 1,
        })
    }

    /// The bounds of the pixels a draw covers through the first `used` viewports, per axis
    /// `[first, end)`: of the scissors [`record_state`](Self::record_state) records for them.
    fn drawn_over(&self, used: usize) -> [[u32; 2]; 2] {
        let mut through = (0..used).map(|at| self.drawn_through(at));
        let first = through.next().unwrap_or([[0, 0], [0, 0]]);
        through
            .filter(|[x, y]| x[0] < x[1] && y[0] < y[1])
            .fold(first, |[x, y], [nx, ny]| match x[0] < x[1] && y[0] < y[1] {
                true => [
                    [x[0].min(nx[0]), x[1].max(nx[1])],
                    [y[0].min(ny[0]), y[1].max(ny[1])],
                ],
                false => [nx, ny],
            })
    }

    /// The pass's first barrier, where it is still to come: every earlier command before the pass,
    /// and each attachment and resolve texture still at home to the layout the pass names. Called
    /// as the rendering begins, and before what the encoder records ahead of the rendering with no
    /// barrier of its own first. None where nothing is left to move and every earlier command is
    /// ordered already ([`Building::order`]).
    fn flush_away(&mut self) {
        if !self.away_deferred {
            return;
        }
        self.away_deferred = false;
        let mut away = InlineBarriers::new();
        if self.leaves {
            self.leaves = false;
            away.extend(
                (self.pass.targets())
                    .filter(|t| t.at_home)
                    .map(|t| t.barrier(t.attachment.home, t.layout)),
            );
            if self.pass.resolving {
                away.extend(
                    (self.pass.resolves())
                        .filter(|r| r.at_home)
                        .map(|r| r.barrier(r.from(), r.layout)),
                );
            }
            for t in self.pass.each_target_mut() {
                t.at_home = false;
            }
            if self.pass.resolving {
                for r in self.pass.resolves_mut() {
                    r.at_home = false;
                }
            }
        }
        debug_assert!(
            !(self.pass.each_target_mut()).any(|t| t.at_home)
                && !(self.pass.resolves_mut()).any(|r| r.at_home),
            "the pass's first barrier leaves none at home"
        );
        if let Some(state) = &self.pipeline {
            let after = &state.inner.compiled.early_after;
            let after = after.load(std::sync::atomic::Ordering::Relaxed);
            self.early = self.early.or(after.then_some(Early::Remembered));
            self.began = Some(state.clone());
        }
        let (command, early) = (self.command, self.early);
        let building = self.building();
        if let Some(waits) = early.and_then(Early::metric) {
            building.count(waits);
        }
        if away.is_empty() && early.is_none() && self.beside() {
            // Of the clears that may be lost, those the pass draws itself need no barrier.
            let lost = self.clears_behind_a_blend()
                && drawn_clears::drawn(&drawn_clears::clears(&self.core, &self.pass))
                    != self.pass.cleared_colors();
            match lost {
                true => self.building().order_colors(command),
                false => self.building().count(Metric::PassesApart),
            }
            return;
        }
        let building = self.building();
        // Each attachment and resolve texture marked `at_home` until now is in its home layout,
        // which no copy or move ahead of the rendering left.
        building.order_rendering(
            command,
            away.as_slice(),
            Metric::PassStartBarriers,
            early.is_some(),
        );
        building.count_by(Metric::HomeMoves, home_moves(away.as_slice()));
        self.earlier.ordered();
    }

    /// Begins the pass's rendering, with its load actions, where it has not begun: at the
    /// encoder's first draw, the first command that records into it, at a visibility result
    /// mode's end, whose query the rendering holds, before work recorded outside it that reads
    /// what its load clears ([`interrupt`](Self::interrupt)), and at the encoder's end where it
    /// owes one. Until then the encoder's work records ahead of it, and an encoder that owes none
    /// records none (`Metrics::renderings_not_begun`).
    fn rendering(&mut self) {
        if self.begun {
            return;
        }
        // Asked before the pass's first barrier, behind which no blended draw is known to run. The
        // draws are looked up behind it: one that is made stays, so each that spared the pass the
        // row's barrier is found.
        let behind = self.clears_behind_a_blend();
        self.flush_away();
        let clears = behind
            .then(|| drawn_clears::clears(&self.core, &self.pass))
            .filter(|clears| drawn_clears::drawn(clears) != 0);
        self.begun = true;
        // A secondary inherits the rendering. Its primary begins it in execute_secondary.
        if !self.secondary {
            let drawn = clears.as_ref().map_or(0, drawn_clears::drawn);
            // SAFETY: the command buffer records outside any rendering and keeps each texture
            // until it retires. The first barrier or a move to the feedback layout placed
            // each attachment and stand-in in the layout the pass names.
            unsafe { (self.pass).begin(&self.core.device, self.command, false, drawn) };
            if let Some(clears) = &clears {
                let building = recording(&mut self.building);
                // SAFETY: the rendering began just now, those colours of it undefined.
                unsafe {
                    drawn_clears::record(building, &self.core, self.command, &self.pass, clears)
                };
                self.reset_draw_state();
            }
            if self.pass.clears_apart {
                let building = recording(&mut self.building);
                building.count(Metric::OtherBarriers);
                let depth = self.pass.depth.as_ref().expect("a depth it clears apart");
                building.clears_depth(TextureObject::object(&depth.texture).depth_zeroed());
            }
        }
        // A clear writes its attachment as a colour attachment (vkspec 1.4.366, 8.5, Render Pass
        // Load Operations). Vulkan orders it before the accesses of the sample "via that attachment
        // or an alias", and names no access it is made visible to; "a vkCmdPipelineBarrier inside a
        // subpass can synchronize prior attachment writes in the subpass with subsequent input
        // attachment reads" (8.10.5, Synchronization Options). So a clear owes the barrier an
        // earlier draw's writes do. A load writes nothing, and what an attachment the pass does not
        // care for holds is undefined. A rendering begun again loads (`interrupt`).
        if self.own_inputs() {
            self.cleared = self.pass.cleared_colors();
        }
        // Its load writes what it clears or does not care for.
        if self.pass.loads_write() {
            self.written_again();
        }
    }

    /// Whether `copies` and `sides`, before the rendering began, reach an image the rendering's
    /// begin or end writes: an attachment its load clears, or a resolve texture.
    fn copies_load(&self, copies: &over::Copies, sides: &over::Sides) -> bool {
        if self.begun {
            return false;
        }
        let images = (copies.back.iter())
            .chain(&copies.into)
            .chain(sides.backs.iter().map(|(_, copy, _)| copy))
            .chain(&sides.into)
            .map(|copy| copy.image);
        let pass = &self.pass;
        let resolves =
            |image| pass.resolving && pass.resolves().any(|r| r.attachment.image == image);
        let mut images = images;
        images.any(|image| pass.clears(image) || resolves(image))
    }

    /// Finish the first rendering's draws, then begin the primary's render pass with the
    /// stores they need. An interruption reloads the samples, so it must keep them all.
    fn execute_secondary(&mut self, finished: bool) {
        if !self.secondary {
            return;
        }
        let secondary = self.command;
        let (primary, ready) = self.building().end_secondary(secondary);
        self.command = primary;
        self.secondary = false;
        let device = &self.core.device;
        if ready {
            let objects = self.pass.objects.as_ref().expect("a transient resolve");
            // SAFETY: the primary is outside rendering. The secondary inherited this pass
            // and framebuffer. The command buffer keeps the objects until retirement.
            unsafe {
                objects.execute(
                    device,
                    primary,
                    &self.pass,
                    secondary,
                    finished && self.discard,
                )
            };
        } else {
            // SAFETY: the same primary, recording inline. Commit will report the failed end.
            unsafe { self.pass.begin(device, primary, false, 0) };
        }
        // A resume records inline. Executing the secondary left the primary's state undefined.
        self.reset_draw_state();
    }

    /// The encoder's commands go on in another command buffer, which holds none of the state its
    /// draws recorded.
    fn reset_draw_state(&mut self) {
        self.inputs_bound = false;
        self.dirty = ALL;
        self.push_filled = false;
    }

    /// A `useHeap:` of the heaps in block `heap`: a read of each texture there not yet moved from
    /// the undefined layout it is made in, whose check leads the segment, a new one where an
    /// earlier command of this one used the same bytes ([`split_pass`](Self::split_pass)).
    ///
    /// Err: as `split_pass`.
    fn read_heap(&mut self, heap: BlockId) -> Result<(), Error> {
        let unmoved = self.building().reads_unmoved(heap);
        if !unmoved.is_empty() {
            let uses: Vec<_> = unmoved
                .iter()
                .map(|place| (place, alias::Use::Heap))
                .collect();
            let building = recording(&mut self.building);
            if needs_render_split(
                building,
                &uses,
                &self.pass,
                self.fresh_pass && !self.pass_drew,
            ) {
                self.split_pass()?;
            }
            self.building().alias_marks(&uses);
        }
        Ok(())
    }

    /// Ends the segment inside the pass: for a heap texture's first use, whose move goes at the
    /// head of a segment, where an earlier command of this one used the same bytes, and where the
    /// segment's command buffer has no room for a multi-draw whose count a buffer holds
    /// ([`room_for_counted`](Self::room_for_counted)). The rendering ends, its samples and
    /// attachments stored, and goes on in the next segment's command buffer, loading them
    /// ([`interrupt`](Self::interrupt)). Before the rendering began, the segment alone ends.
    ///
    /// Err: as `interrupt`, and [`Error::Vulkan`] where the next command buffer cannot begin, the
    /// pass then as it was, or the ended one's end fails, which the commit answers too.
    #[cold]
    fn split_pass(&mut self) -> Result<(), Error> {
        // Begun first: a failure leaves the rendering open in the command buffer it is in.
        self.loops_home()?;
        let next = self.building().next_command()?;
        self.shadows_written();
        let result = self.interrupt_inner(false, |building, _, pass, command| {
            *command = next;
            building.resume_rendering(pass, next)
        });
        if self.command == next {
            self.reset_draw_state();
            // The ended segment's copies back may have taken what the attachments hold.
            self.took_back = true;
            // The bytes its draws read are listed for the segment it began in alone.
            self.listed = None;
        }
        result
    }

    /// The draw `call` as `runs` (`crate::stencil_values`), one of which is its own.
    ///
    /// Err: as [`draw`](Self::draw).
    #[cold]
    fn draw_runs<const PLAIN: bool>(
        &mut self,
        topology: (vk::PrimitiveTopology, bool),
        call: Call,
        instances: Option<[u32; 2]>,
        runs: &[StencilRun],
    ) -> Result<(), Error> {
        for run in runs {
            self.run = Some(*run);
            let drawn = self.draw::<PLAIN>(topology, call, instances);
            self.run = None;
            drawn?;
            if !run.own {
                self.building().count(Metric::StencilBitDraws);
            }
        }
        Ok(())
    }

    /// Before a draw that writes the stencil values `asked` (`crate::stencil_values`: their colour
    /// location and the draw's run), or none, in a pass whose rendering takes some or is to: the
    /// rendering takes those of the draw. Where it takes others, or the draw's join none, it ends,
    /// which stores them, and begins again with the draw's. Those that take the place of an
    /// attachment of the pass have the rendering begin first, whose load is that attachment's.
    ///
    /// Err: [`DrawKind::StencilOutput`] where the device has no place for their image; as
    /// [`Values::of`] and [`interrupt`](Self::interrupt).
    #[cold]
    fn stencil_values(&mut self, asked: Option<(u32, StencilRun)>) -> Result<(), Error> {
        let held = self.pass.values.as_ref();
        let held = held.map(|v| (v.color, v.bits));
        let same = held == asked.map(|(color, run)| (color, run.bits))
            && asked.is_none_or(|(_, run)| run.joins);
        // Before the rendering begins, those held are of a draw that did not come, and what the
        // pass begins with may have changed since.
        if same && (self.begun || held.is_none()) {
            return Ok(());
        }
        let core = Arc::clone(&self.core);
        let begun = self.begun;
        let over = !begun && asked.is_some_and(|(color, _)| self.pass.attaches(color));
        let values = match asked {
            None => None,
            Some(asked) => {
                let building = recording(&mut self.building);
                let made = Values::of(&self.pass, building, &core, asked, begun || over)?;
                Some(made.ok_or(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::StencilOutput,
                }))?)
            }
        };
        if !begun {
            // Nothing was drawn into those the rendering was to take.
            self.pass.values = None;
        }
        let command = self.command;
        self.interrupt(over, |building, core, pass| {
            match values {
                Some(values) => {
                    values.begin(building, core, (command, begun || over));
                    pass.values = Some(Box::new(values));
                }
                None if begun => {
                    building.barrier(command, Reach::Commands, Metric::OtherBarriers);
                }
                None => {}
            }
            Ok(())
        })
    }

    /// Ends the pass's rendering, has `record` record into the command buffer, and begins the
    /// rendering again, loading what it stored; the rendering's draws since it began are
    /// unwritten again. Counted in
    /// [`Metrics::rendering_interrupts`](crate::Metrics::rendering_interrupts); the rendering's end
    /// resolves each resolve of the pass, each counted in
    /// [`Metrics::resolves`](crate::Metrics::resolves). Before the
    /// rendering began there is nothing to end: `record` records ahead of it, but where what it
    /// records reads or writes what the rendering's begin or end writes (`loaded`: an image the
    /// pass's load clears, or one it resolves into), for which the rendering begins first. A
    /// visibility result's query that counts the draws ends before the rendering does
    /// ([`Results::pause`]).
    ///
    /// `record` orders every earlier command before every later one, their writes visible to
    /// them. So where it answers Ok nothing the pass owed between two draws is owed any longer:
    /// the barrier a read of an attachment or a write after a read waits on, and the one a clear
    /// or a draw's write owes a read in place. That draws came (`drew`) is the callers' to
    /// strike off, as what the shadows hold is out of date all the same.
    ///
    /// Err: [`Error::Vulkan`] where the ring takes no page for the query's count, where `record`
    /// fails, or, on a device without the loop, where the render pass object the begin again names
    /// cannot be made; [`Error::Translation`] or [`Error::Vulkan`] where the visibility results'
    /// sum kernel cannot be made. But for that object, all is recorded and the pass goes on: a
    /// caller marks what `record` does as done before it calls this, or in `record`. A mode whose
    /// count cannot be split ends here: its word holds the draws so far, and it counts no later
    /// one.
    fn interrupt(
        &mut self,
        loaded: bool,
        record: impl FnOnce(&mut Building, &Core, &mut Pass) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.interrupt_inner(loaded, |building, core, pass, _| {
            record(building, core, pass)
        })
    }

    /// [`interrupt`](Self::interrupt), whose `record` may leave another command buffer in place of
    /// the encoder's, for the rendering to begin again in.
    fn interrupt_inner(
        &mut self,
        loaded: bool,
        record: impl FnOnce(
            &mut Building,
            &Core,
            &mut Pass,
            &mut vk::CommandBuffer,
        ) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.unsettle(Unsettles::Interrupt);
        if !self.begun && !loaded {
            let building = recording(&mut self.building);
            return record(building, &self.core, &mut self.pass, &mut self.command);
        }
        // Without the loop, the begin again names the twin that loads every attachment, made
        // before the rendering begins or ends here, so a failed make leaves the pass as it was.
        if let Some(objects) = &self.pass.objects {
            objects.resume(&self.core)?;
        }
        if !self.begun {
            self.rendering();
        }
        self.execute_secondary(false);
        let building = recording(&mut self.building);
        let core = &*self.core;
        // A visibility result's query that counts the draws ends with the rendering: its result
        // is summed, and the mode's next draw begins the next query (`crate::visibility`).
        let mut split = Ok(());
        if self.results.counting() {
            split = self.results.split(building, core);
            // SAFETY: the command buffer is inside the pass's rendering, and keeps the query's
            // pool until it retires.
            unsafe {
                match split {
                    Ok(()) => (self.results).pause(building, &core.device, self.command),
                    Err(_) => self.results.end(&core.device, self.command),
                }
            };
        }
        // SAFETY: the command buffer is inside the pass's rendering, which nothing else records
        // into while the encoder holds it.
        unsafe {
            loop_ends(core, building, self.command);
            self.pass.end(&core.device, self.command);
        }
        building.count(Metric::RenderingInterrupts);
        // The rendering's end resolved each resolve of the pass, as the encoder's end does again.
        if self.pass.resolving {
            building.count_by(Metric::Resolves, self.pass.resolves().count() as u64);
        }
        // A rendering that holds no draw: the encoder's first draw is still to come.
        if !self.pass_drew {
            building.count(Metric::RenderingsBeforeFirstDraw);
        }
        // The stencil values its draws wrote go into the stencil attachment behind it.
        if let Some(values) = self.pass.values.take() {
            values.store(&self.pass, building, core, self.command);
            (self.inputs_bound, self.push_filled) = (false, false);
            self.dirty = ALL;
        }
        rendered(building, &self.pass, self.wrote);
        let recorded = record(building, core, &mut self.pass, &mut self.command);
        // SAFETY: the command buffer records outside any rendering and keeps each attachment's
        // texture until it retires; each attachment stays in the layout the pass renders it in,
        // and what `record` recorded orders itself after the rendering and before the next by
        // barriers of its own.
        unsafe { self.pass.begin(&core.device, self.command, true, 0) };
        if recorded.is_ok() {
            (self.owed, self.pixel_owed, self.wrote) = (false, false, false);
            (self.read_alone, self.sampled_alone) = (0, 0);
            (self.read_beyond, self.beyond_owed) = (0, false);
            (self.cleared, self.unordered) = (0, 0);
            (self.follows, self.read_before) = (false, false);
            self.drawn_since.clear();
        }
        split.and(recorded)
    }

    /// For the device tests: whether the push bytes of its last draw hold `texture`'s own element,
    /// and whether they hold its second one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn reads_for_test(&self, texture: &Texture) -> [bool; 2] {
        let ids = [texture.gpu_resource_id(), texture.second_resource_id()];
        ids.map(|id| {
            let id = id.to_bits().to_le_bytes();
            self.push.windows(8).any(|held| held == id)
        })
    }

    /// For the device tests: the barriers inside a rendering its command buffer recorded so far.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn in_pass_barriers_for_test(&mut self) -> u64 {
        self.building().counted_for_test(Metric::InPassBarriers)
    }

    /// For the device tests: the room of the lists its draws fill, the vertex buffers' and the push
    /// bytes'.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn draw_room_for_test(&self) -> [usize; 2] {
        [self.facts.vertex.capacity(), self.push.capacity()]
    }

    /// For the device tests: what its last command left of its writes over buffers
    /// (`crate::command`'s `Again`), the segment and how often its commands looked at or changed
    /// what it keeps of them.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn overs_left_for_test(&mut self) -> Option<(usize, u64)> {
        self.building().again.overs
    }

    /// For the device tests: the numbers its uses of heap placements take, and how many of them its
    /// command buffer notes a use of (`crate::alias`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn aliases_for_test(&mut self) -> ([u64; 2], usize) {
        self.building().aliases_for_test()
    }

    /// For the device tests: how many buffers its command buffer keeps.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn buffers_kept_for_test(&mut self) -> usize {
        self.building().buffers_kept_for_test()
    }

    /// For the device tests: whether a command of its command buffer since the last barrier that
    /// reaches the host wrote memory the host may read.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn wrote_host_for_test(&mut self) -> bool {
        self.building().wrote_host_for_test()
    }

    /// For the device tests: whether its last draw's look at the heap placements it uses stands for
    /// the next draw.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn heap_look_stands_for_test(&self) -> bool {
        self.facts.placed.is_some()
    }

    /// For the device tests: how many resources it declared, and how many of them written.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn declared_for_test(&self) -> (usize, usize) {
        let each = &self.declared.all.each;
        let written = each.iter().filter(|(_, access, ..)| access.writes());
        (each.len(), written.count())
    }

    /// For the device tests: the slots of the encoder's argument tables that hold something, and
    /// where the tables lie.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn tables_for_test(&self) -> (usize, usize) {
        let tables: &[Tables; TABLES] = &self.tables;
        (
            tables.iter().map(Tables::bound).sum(),
            std::ptr::from_ref(tables) as usize,
        )
    }

    /// `endEncoding`: ends the pass, writes its visibility results and records the
    /// second barrier, owed where no attachment moves home. A pass that drew
    /// nothing begins a rendering here for clears, resolves or an open visibility
    /// query. On drivers that drop a drawless resolve, a pass that only loads and
    /// resolves colour can resolve its images directly instead. Loads and stores
    /// alone need no rendering (`Metrics::renderings_not_begun`).
    pub fn end_encoding(mut self) {
        self.end();
    }

    /// A driver can drop the resolve when nothing draws. For a pass that only
    /// loads and resolves colours, use an image resolve there. Check the whole
    /// pass before changing any layout. The normal begin and end still own the
    /// textures, any copies back and the barriers around the work.
    fn resolve_loaded(&mut self) -> bool {
        if !self.pass.resolving
            || !(self.core).has_bug(crate::floor::DriverBug::DrawlessResolve)
            || self.results.open()
            || self.pass.loads_write()
            || self.pass.stands_in
            || !self.pass.planes.is_empty()
            || self
                .pass
                .depth
                .iter()
                .chain(&self.pass.stencil)
                .any(|t| t.resolve.is_some())
        {
            return false;
        }
        for t in self.pass.colors.iter().flatten() {
            if t.ycbcr.is_some() {
                return false;
            }
            let Some(r) = &t.resolve else { continue };
            // A resolve into a 3D texture's planes names them by offset, and one a draw makes is
            // no transfer (`resolve_behind`).
            if r.attachment.volume || r.behind.is_some() {
                return false;
            }
            // A move already recorded for a rendering must stay paired with
            // that rendering. A move still owed can take the transfer layout.
            if (t.moves() && !t.at_home)
                || (r.moves() && !r.at_home)
                || !TextureObject::object(&t.texture).can_transfer_resolve(
                    &t.attachment,
                    vk::ImageUsageFlags::TRANSFER_SRC,
                    false,
                )
                || !TextureObject::object(&r.texture).can_transfer_resolve(
                    &r.attachment,
                    vk::ImageUsageFlags::TRANSFER_DST,
                    r.copy.is_some(),
                )
            {
                return false;
            }
        }

        // Keep GENERAL, in particular on a linear image that aliases its buffer.
        // Use the pass's first and last barriers for the other layouts, including
        // a resolve image's move from UNDEFINED and back for the copy out.
        for t in self.pass.colors.iter_mut().flatten() {
            let Some(r) = &mut t.resolve else { continue };
            if t.layout != vk::ImageLayout::GENERAL {
                t.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            }
            if r.layout != vk::ImageLayout::GENERAL {
                r.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            }
            r.at_home = r.moves();
            t.at_home = t.moves();
        }
        (self.away_deferred, self.leaves) = (true, true);
        // The resolves are transfers, which a barrier of the fragment stages alone leaves out.
        self.early = Some(Early::Resolve);
        self.flush_away();
        let [width, height] = self.pass.reach;
        let layers = |a: &crate::texture::Attachment| vk::ImageSubresourceLayers {
            aspect_mask: a.aspects,
            mip_level: a.level,
            base_array_layer: a.layer,
            layer_count: a.layers,
        };
        for t in self.pass.colors.iter().flatten() {
            let Some(r) = &t.resolve else { continue };
            let region = vk::ImageResolve::default()
                .src_subresource(layers(&t.attachment))
                .dst_subresource(layers(&r.attachment))
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            // SAFETY: pass::resolve checked sample counts, equal formats and
            // extents, and the same layer count. Both images take the transfer
            // usage in the checked format. The pass holds them in these layouts
            // and its reach fits both. No rendering has begun.
            unsafe {
                self.core.device.cmd_resolve_image(
                    self.command,
                    t.attachment.image,
                    t.layout,
                    r.attachment.image,
                    r.layout,
                    &[region],
                );
            }
        }
        // No rendering ran, whose end notes the images it wrote.
        self.building().wrote_memory();
        true
    }

    /// Makes each resolve the pass makes behind its rendering ([`Resolve::behind`]): into planes of
    /// a 3D texture by the resolve command, both images moved from home to the transfer layouts and
    /// back around it; and of samples no device averages by the runtime's own draws, the samples
    /// moved to the layout those read, the resolve texture to the attachment layout. The barrier
    /// that orders them before later commands is owed.
    fn resolve_behind(&self, building: &mut Building) {
        let (mut out, mut back) = (InlineBarriers::new(), InlineBarriers::new());
        let away = |home, transfer| match home {
            vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
            _ => transfer,
        };
        let pairs = || {
            let colors = self.pass.colors.iter().flatten();
            colors.filter_map(|t| {
                let r = t.resolve.as_deref()?;
                let behind = r.behind.as_ref()?;
                let (from, into) = match behind {
                    Behind::Planes(_) => (
                        away(t.attachment.home, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                        away(r.attachment.home, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                    ),
                    Behind::Drawn(_) => (
                        crate::texture::resolved_in(t.attachment.home),
                        away(r.attachment.home, vk::ImageLayout::ATTACHMENT_OPTIMAL),
                    ),
                };
                Some((t, from, r, into, behind))
            })
        };
        for (t, from, r, into, _) in pairs() {
            out.push(t.barrier(t.attachment.home, from));
            back.push(t.barrier(from, t.attachment.home));
            if !r.follows {
                out.push(r.barrier(r.attachment.home, into));
                back.push(r.barrier(into, r.attachment.home));
            }
        }
        if out.is_empty() {
            return;
        }
        let device = &self.core.device;
        let barrier = |moves: &InlineBarriers| {
            let moves = vk::DependencyInfo::default().image_memory_barriers(moves.as_slice());
            // SAFETY: the command buffer records outside any rendering and keeps both textures
            // until it retires; each image is in the layout its barrier moves it from: at home as
            // the pass ended, or as the first barrier left it.
            unsafe { device.cmd_pipeline_barrier2(self.command, &moves) }
        };
        barrier(&out);
        let [width, height] = self.pass.reach;
        for (t, from, r, into, behind) in pairs() {
            let plane = match behind {
                Behind::Planes(plane) => *plane,
                Behind::Drawn(drawn) => {
                    for (layer, block) in &drawn.layers {
                        building.hold_attachment_view(layer);
                        let attachments = [vk::RenderingAttachmentInfo::default()
                            .image_view(layer.view)
                            .image_layout(into)
                            .load_op(vk::AttachmentLoadOp::DONT_CARE)
                            .store_op(vk::AttachmentStoreOp::STORE)];
                        // SAFETY: the command buffer records outside any rendering and keeps both
                        // textures until it retires; the barrier above moved the resolve texture
                        // to the attachment layout and the samples to the one their element
                        // names; the pass's reach fits both; the pipeline reads no set 2.
                        unsafe {
                            record_ycbcr_rendering(
                                &self.core,
                                building,
                                self.command,
                                Some((drawn.pipeline, *block)),
                                &attachments,
                                [width, height],
                            );
                        }
                    }
                    continue;
                }
            };
            let (samples, planes) = (&t.attachment, &r.attachment);
            for at in 0..planes.layers {
                let layers = |a: &crate::texture::Attachment, layer| vk::ImageSubresourceLayers {
                    aspect_mask: a.aspects,
                    mip_level: a.level,
                    base_array_layer: layer,
                    layer_count: 1,
                };
                let region = vk::ImageResolve::default()
                    .src_subresource(layers(samples, samples.layer + at))
                    .dst_subresource(layers(planes, 0))
                    .dst_offset(vk::Offset3D {
                        x: 0,
                        y: 0,
                        z: (plane + at) as i32,
                    })
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    });
                // SAFETY: `pass::resolve` checked the sample counts, equal formats and extents and
                // the transfer usages, and the pass's planes against the level's depth; the
                // barrier above moved both images to these layouts, and the pass's reach fits both.
                unsafe {
                    device.cmd_resolve_image(
                        self.command,
                        samples.image,
                        from,
                        planes.image,
                        into,
                        &[region],
                    );
                }
            }
        }
        barrier(&back);
        building.count_by(Metric::OtherBarriers, 2);
        building.count_by(
            Metric::HomeMoves,
            home_moves(out.as_slice()) + home_moves(back.as_slice()),
        );
        building.wrote_memory();
        building.owe_pass();
    }

    fn end(&mut self) {
        if self.building.is_none() {
            return;
        }
        // The stencil values of its last draws go into the stencil behind the rendering, below, but
        // ahead of its end where that resolves the stencil, or a colour whose place they take.
        let resolves = |t: &Target| t.resolve.is_some();
        let over = (self.pass.values.as_ref()).is_some_and(|v| self.pass.attaches(v.color));
        if self.pass.values.is_some()
            && (!self.begun || over || self.pass.stencil.as_ref().is_some_and(resolves))
        {
            // Its store records nothing that can fail (`Values::of`); a query of the pass's results
            // that no memory is left for ends with the rendering, as anywhere.
            _ = self.stencil_values(None);
        }
        if !self.begun {
            let counts = self.results.open() && !self.results.paused();
            let owes = self.pass.clears_any() || self.pass.resolving || counts;
            if owes && !self.resolve_loaded() {
                if self.earlier.looped {
                    self.loops_undrawn();
                }
                self.rendering();
            }
        }
        // Ending the rendering or resolving the images writes the resolve textures.
        if self.pass.resolving {
            self.written_again();
        }
        self.execute_secondary(true);
        let Some(mut building) = self.building.take() else {
            return;
        };
        building.overs_attachments_ordered();
        // The passes before may still run beside this one's later stages, which waited for them
        // with its fragment stages alone, or beside all of it.
        let unordered = building.unordered();
        let beside = unordered.waits() || unordered.beside();
        unordered.pass_ended();
        if self.stays_open(&mut building) {
            self.leave_open(building);
            return;
        }
        if !self.begun {
            building.count(Metric::RenderingsNotBegun);
        }
        let core = &*self.core;
        let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        // The images its draws read through the loop stay in that layout for the next pass, but one
        // it renders beside images of the runtime's own.
        let stays = |m: &Moved| {
            m.stays
                && m.to == looped
                && (self.pass.colors.iter().flatten()).any(|t| {
                    t.attachment.image == m.image && t.stand_in.is_none() && t.ycbcr.is_none()
                })
        };
        self.moved.retain(|m| {
            let left = building.loops().holds(m.image)
                || stays(m) && building.loops().leave(m.image, m.whole, m.home);
            !left || m.to != looped
        });
        let unread = building.loops_ended(self.pass_drew);
        let moved = &self.moved;
        // A two-plane RGB attachment whose image of floats the store below draws into its planes
        // takes its barrier home whether or not it moves: of the general layout alone under
        // unified image layouts, it orders the pass's writes before the store's reads, each of
        // its renderings' for `RGB8_420_2P` (luma, then chroma).
        let begun = self.begun;
        // The last piece of a parted pass stores what the ones ahead rendered, begun or not.
        let stores = (begun || self.pass.ahead) && !self.pass.behind;
        let stored = |t: &Target| stores && t.ycbcr.as_deref().is_some_and(|y| y.store);
        let mut back = InlineBarriers::new();
        // The same walk notes what the rendering wrote, as `rendered` does. It ends below, and no
        // barrier is recorded before it does.
        let mut any = false;
        for t in self.pass.targets() {
            any = true;
            if begun {
                rendered_into(building.unordered(), t);
            }
            // By image: a two-plane attachment's alpha plane shares its hazard id.
            if !t.at_home
                && (t.moves() || stored(t))
                // Its image moves whole, below, or stays there.
                && t.layout != looped
                && !moved.iter().any(|m| m.image == t.attachment.image)
            {
                back.push(t.barrier(t.layout, t.attachment.home));
            }
        }
        let homes = (moved.iter()).map(|m| layout_barrier(m.image, m.whole, m.to, m.home));
        back.extend(homes.chain(unread).chain(self.away.back()));
        if self.pass.resolving {
            for r in self.pass.resolves() {
                if begun {
                    resolved_into(building.unordered(), r);
                }
                if !r.at_home && r.moves() {
                    back.push(r.barrier(r.layout, r.attachment.home));
                }
                // The texture's own depth image moves from home for the copy into it, below.
                if let Some(ResolveCopy::Depth(into)) = &r.copy {
                    back.push(into.barrier(true));
                }
            }
        }
        if begun && (self.wrote || !any) {
            building.wrote_memory();
        }
        // Each stand-in the pass stores from moves to the transfer source layout, for its copy
        // into the plane: a barrier of the general layout alone under unified image layouts.
        let out = |s: &StandIn| s.copy_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let copies_out = |s: &&StandIn| s.copy_out && !self.pass.behind;
        back.extend(
            (self.pass.stand_ins())
                .filter(copies_out)
                .map(|s| s.barrier(s.layout, out(s))),
        );
        let device = &core.device;
        if self.begun {
            // SAFETY: the command buffer is inside the pass's rendering, which nothing else
            // records into while the encoder holds it, and keeps the query's pool until it
            // retires.
            unsafe {
                self.results.end(device, self.command);
                loop_ends(core, &mut building, self.command);
                self.pass.end(device, self.command);
            }
        }
        if let Some(values) = &self.pass.values {
            values.store(&self.pass, &mut building, core, self.command);
        }
        self.copy_results(&mut building, beside);
        if self.pass.resolving {
            for _ in self.pass.resolves() {
                building.count(Metric::Resolves);
            }
        }
        ended(&mut building, self.command, &back);
        if self.pass.resolving {
            self.resolve_behind(&mut building);
        }
        // A resolve into a resolve image copies its render area into the texture's own depth image,
        // into its planes, or into the buffer's bytes at the texture's pitch, after the barrier
        // that moved the image home; the barrier that orders the copy before later commands, and
        // their reads of the bytes through the texture's linear image, is owed.
        let [width, height] = self.pass.reach;
        let copies = (self.pass.resolving.then(|| self.pass.resolves()))
            .into_iter()
            .flatten()
            .filter_map(|r| Some((r.attachment.image, r.attachment.home, r.copy.as_ref()?)));
        for (image, source, copy) in copies {
            let copy = match copy {
                ResolveCopy::Bytes(copy) => copy,
                ResolveCopy::Planes(into) => {
                    let reach = self.pass.reach;
                    // SAFETY: the command buffer records outside any rendering and keeps both
                    // textures until it retires; the resolve image is in its home layout.
                    let moves = unsafe { into.copy(device, self.command, (image, source), reach) };
                    building.count_by(Metric::OtherBarriers, 2);
                    building.count_by(Metric::HomeMoves, home_moves(&moves));
                    core.counters.resolve_copied(into.bytes(reach));
                    building.wrote_memory();
                    building.owe_pass();
                    continue;
                }
                ResolveCopy::Depth(into) => {
                    let reach = self.pass.reach;
                    let home = [into.barrier(false)];
                    // SAFETY: the command buffer records outside any rendering and keeps the
                    // texture, and so both images, until it retires; the resolve image is in its
                    // home layout and the texture's in the one the barrier above moved it to; the
                    // region, the render area of the resolved aspects, lies in both, which are of
                    // one format. The texture's image then moves home.
                    unsafe {
                        device.cmd_copy_image(
                            self.command,
                            image,
                            source,
                            into.image(),
                            into.written_in(),
                            &[into.region(reach)],
                        );
                        device.cmd_pipeline_barrier2(
                            self.command,
                            &vk::DependencyInfo::default().image_memory_barriers(&home),
                        );
                    }
                    building.count(Metric::OtherBarriers);
                    building.count_by(Metric::HomeMoves, home_moves(&home));
                    core.counters.resolve_copied(into.bytes(reach));
                    building.wrote_memory();
                    building.owe_pass();
                    continue;
                }
            };
            let region = vk::BufferImageCopy {
                image_extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                ..copy.region
            };
            // SAFETY: the command buffer records outside any rendering and keeps the texture, and
            // so the image and the buffer, until it retires; the image is in its home layout, and
            // the region lies in the level and in the buffer, at a whole texel.
            unsafe {
                device.cmd_copy_image_to_buffer(self.command, image, source, copy.buffer, &[region])
            };
            (core.counters).resolve_copied(u64::from(width) * u64::from(height) * copy.texel);
            building.wrote_memory();
            building.owe_pass();
        }
        // What the pass's end writes below, a draw read as it was before the pass.
        if self.planes_read {
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            // SAFETY: the command buffer records outside any rendering.
            unsafe {
                device.cmd_pipeline_barrier2(
                    self.command,
                    &vk::DependencyInfo::default().memory_barriers(&after),
                )
            };
            building.count(Metric::OtherBarriers);
        }
        // Each stand-in the pass stores from copies its render area into the plane, after the
        // barrier that moved it: a copy Metal does not make. The barrier that orders the copy
        // before later commands is owed.
        for s in self.pass.stand_ins().filter(copies_out) {
            // SAFETY: the command buffer records outside any rendering and keeps the plane's
            // texture, which holds the stand-in, until it retires; the stand-in is in the
            // transfer source layout and the plane in its home layout, general; the region, the
            // render area, lies in both, which are of one format.
            unsafe {
                device.cmd_copy_image(
                    self.command,
                    s.image,
                    out(s),
                    s.plane,
                    vk::ImageLayout::GENERAL,
                    &[s.region(self.pass.reach, false)],
                )
            };
            (core.counters).plane_copied(false, s.bytes(self.pass.reach));
            building.wrote_memory();
            building.owe_pass();
        }
        // Each two-plane RGB attachment the pass stores: the store draws its image of floats,
        // home since the barrier above, which ordered the pass's writes before it, into its two
        // planes as attachments, each channel the device's conversion of its `float` to the
        // plane's code, over the render area, keeping the planes past it; a plane at home in the
        // shader-read-only layout moves to the attachment layout and back around it. A copy Metal
        // does not make (`Metrics::ycbcr_store_draws`); the barrier that orders it before later
        // commands is owed. A pass that never began its rendering, whose loads and stores change
        // nothing Metal defines (`Metrics::renderings_not_begun`), stores nothing: its image of
        // floats holds what a `Load` loaded, the planes' own texels, and a `Clear` always begins
        // the rendering.
        if stores {
            let shader = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let attachment = vk::ImageLayout::ATTACHMENT_OPTIMAL;
            for t in self.pass.colors.iter().flatten() {
                let Some(y) = t.ycbcr.as_deref().filter(|y| y.store) else {
                    continue;
                };
                if let Some(planes) = y.converted {
                    store_converted(core, &mut building, self.command, t, y, planes);
                    continue;
                }
                let whole = y.reach == y.planes[0].extent;
                let load = match whole {
                    true => vk::AttachmentLoadOp::DONT_CARE,
                    false => vk::AttachmentLoadOp::LOAD,
                };
                let moved = || (y.planes.iter()).filter(|a| a.home == shader);
                let into: Vec<_> = moved()
                    .map(|a| layout_barrier(a.image, crate::pass::range(a), shader, attachment))
                    .collect();
                let back: Vec<_> = moved()
                    .map(|a| layout_barrier(a.image, crate::pass::range(a), attachment, shader))
                    .collect();
                let planes = y.planes.each_ref().map(|a| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(a.view)
                        .image_layout(crate::pass::rendered_in(a.home))
                        .load_op(load)
                        .store_op(vk::AttachmentStoreOp::STORE)
                });
                // SAFETY: the command buffer records outside any rendering and keeps the texture,
                // its planes and its image of floats until it retires; the image is at home,
                // shader-read-only, the layout of its element, and each plane in the layout its
                // attachment names once the barrier moved it.
                unsafe {
                    if !into.is_empty() {
                        device.cmd_pipeline_barrier2(
                            self.command,
                            &vk::DependencyInfo::default().image_memory_barriers(&into),
                        );
                        building.count(Metric::OtherBarriers);
                    }
                    record_ycbcr_rendering(
                        core,
                        &mut building,
                        self.command,
                        Some((y.stored, y.blocks[1])),
                        if y.halved { &planes[..1] } else { &planes },
                        y.reach,
                    );
                    if let Some(chroma) = y.chroma_store {
                        record_ycbcr_rendering(
                            core,
                            &mut building,
                            self.command,
                            Some((chroma, y.blocks[1])),
                            &planes[1..],
                            y.reach.map(|n| n.div_ceil(2)),
                        );
                        building.count(Metric::YCbCrStoreDraws);
                    }
                    if !back.is_empty() {
                        device.cmd_pipeline_barrier2(
                            self.command,
                            &vk::DependencyInfo::default().image_memory_barriers(&back),
                        );
                        building.count(Metric::OtherBarriers);
                    }
                }
                building.count_by(Metric::HomeMoves, home_moves(&into) + home_moves(&back));
                building.count(Metric::YCbCrStoreDraws);
                planes_stored(&mut building, t, y, whole);
            }
        }
        // Read off the pass, which goes back below.
        building.shadow_levels = match self.shadowed.as_slice() {
            [s] if s.held.pyramid != 0
                && !(s.placement.is_some() && self.wrote_over(s.bytes.hazard)) =>
            {
                Some((s.shadow, s.held.pyramid, s.placement))
            }
            _ => None,
        };
        self.pass.clear();
        let pass = self.give_back(&mut building);
        building.gpu_kept().pass = Some(pass);
        self.command_buffer.close_encoder(building);
    }

    /// Gives the encoder's tables and lists back to the recording, for its next encoder, and
    /// answers its pass: at its end, once.
    fn give_back(&mut self, building: &mut Building) -> Box<Pass> {
        self.tables.iter_mut().for_each(Tables::clear);
        let kept = building.gpu_kept();
        kept.draw_lists = Some(DrawLists {
            vertex: std::mem::take(&mut self.facts.vertex),
            push: std::mem::take(&mut self.push),
        });
        // SAFETY: an encoder ends once, its recording taken, and uses neither after it.
        unsafe {
            kept.tables = Some(self.tables.give_back());
            self.pass.give_back()
        }
    }

    /// Whether the encoder's end leaves its rendering open for a render encoder that goes on in it
    /// (`crate::joined`): the rendering's end would do no more than store its attachments, which
    /// its draws wrote and nothing else, and no image its draws read waits to move back.
    fn stays_open(&self, building: &mut Building) -> bool {
        self.begun
            && !self.wrote
            && !(self.read_beyond != 0 || self.beyond_owed)
            && self.visibility.is_none()
            && self.moved.is_empty()
            && !building.loops().rendered()
            && self.shadowed.is_empty()
            && self.away.back().next().is_none()
            && self.pass.left_open()
            // Stored behind it.
            && self.pass.values.is_none()
            && building.owed().is_none()
            && !building.unordered().is_memory()
    }

    /// Ends the encoder and leaves its rendering open, with what its draws read of buffers listed.
    fn leave_open(&mut self, mut building: Box<Building>) {
        let (uses, kept) = building.uses();
        if self.listed == Some(uses.taken()) {
            let ranges = match self.drawn {
                Drawn::Nothing => true,
                Drawn::Once(vertices) => self.list_draw(vertices, uses, &mut kept.ranges),
                Drawn::More => false,
            };
            uses.listed(ranges);
        }
        building.loops_ended(false);
        building.shadow_levels = None;
        let state = PassState {
            drew: self.drew,
            pass_drew: self.pass_drew,
            took_back: self.took_back,
            // As after a memory barrier ([`memory_barrier`](Self::memory_barrier)).
            pixel_owed: self.pixel_owed || self.drew,
            cleared: self.cleared,
            unordered: self.unordered,
            read_alone: self.read_alone | self.sampled_alone,
            early: self.early,
            began: self.began.take(),
            inputs: self.inputs,
        };
        let command = self.command;
        let pass = self.give_back(&mut building);
        building.leave_open(OpenPass {
            pass,
            command,
            state,
        });
        self.command_buffer.close_encoder(building);
    }

    /// Lists in `ranges` the bytes of buffers the encoder's one draw read, of `count` vertices from
    /// `first`: those of its vertices in each buffer the vertex descriptor alone reads once a
    /// vertex, whether vertex input fetches them or the shader, and every other buffer bound,
    /// whole. False, and nothing is listed, where what is bound is not what the draw found, or a
    /// declaration names more.
    fn list_draw(&self, [first, count]: [u32; 2], uses: &mut Uses, ranges: &mut Ranges) -> bool {
        let Some(state) = (self.pipeline.as_ref()).filter(|_| {
            self.facts.held
                && self.dirty_offsets == [0; TABLES]
                && self.declared.all.each.is_empty()
                && self.declared.heaps.is_empty()
        }) else {
            return false;
        };
        let draws = &state.inner.compiled.draws;
        let stepped = |table: usize, slot: u32| {
            let pulled = (draws.pulled.iter()).find(|pulled| pulled.index == slot);
            table == VERTEX
                && (draws.bindings.iter()).all(|b| b.index != slot || b.per_vertex)
                && match pulled {
                    Some(pulled) => pulled.per_vertex,
                    None => {
                        (draws.bindings.iter()).any(|b| b.index == slot)
                            && !(draws.buffers.iter()).any(|&(of, at, _)| (of, at) == (table, slot))
                    }
                }
        };
        for (table, tables) in self.tables.iter().enumerate() {
            for (slot, buffer) in tables.buffers_bound() {
                if !stepped(table, slot) {
                    uses.add(ranges, crate::joined::whole(buffer), false);
                }
            }
        }
        let table = &self.tables[VERTEX];
        // Of the records of `stride` bytes from `at` of `buffer`, those of the vertices, up to
        // `end`.
        let mut records = |(buffer, at): (vk::Buffer, u64), stride: u64, end: u32| {
            let place = |vertex: u64| at.saturating_add(stride.saturating_mul(vertex));
            let last = u64::from(first) + u64::from(count.max(1)) - 1;
            let end = place(last).saturating_add(end.into());
            uses.add(ranges, (buffer, place(first.into()), end), false);
        };
        // The facts hold a binding's place in the bindings' order.
        for (binding, &(_, buffer, at, stride)) in draws.bindings.iter().zip(&self.facts.vertex) {
            if stepped(VERTEX, binding.index) && table.buffer(binding.index).is_some() {
                records((buffer, at), stride, binding.end);
            }
        }
        for pulled in (draws.pulled.iter()).filter(|pulled| pulled.per_vertex) {
            let bound = table.buffers.get(pulled.index as usize);
            if let Some(Bound::Buffer { buffer, offset, .. }) = bound {
                let stride = pulled.stride.map_or(table.stride(pulled.index), u64::from);
                // A fetch from an offset past the buffer reads zero, and none of its bytes.
                if let Ok(at) = vertex_range(pulled.index, buffer, (*offset, pulled.mask)) {
                    records(at, stride, pulled.end);
                }
            }
        }
        true
    }
}

/// After a rendering's end in `command`: `back`, the moves of its images home, in the barrier that
/// orders it before later commands; where nothing moves, that barrier is the segment's next
/// command's, or its end's.
fn ended(building: &mut Building, command: vk::CommandBuffer, back: &InlineBarriers) {
    if back.is_empty() {
        building.owe_pass();
        return;
    }
    // Each attachment the barrier moves is in the layout the pass used it in.
    if building.order(command, back.as_slice(), Metric::PassHomeBarriers) {
        building.reached();
    }
    building.count_by(Metric::HomeMoves, home_moves(back.as_slice()));
}

/// Ends the rendering of `pass` in `command` that its encoder's end left open (`crate::joined`), as
/// that end does every other.
pub(crate) fn end_open(building: &mut Building, pass: &Pass, command: vk::CommandBuffer) {
    let core = Arc::clone(building.device.core());
    let mut back = InlineBarriers::new();
    for t in pass.targets() {
        rendered_into(building.unordered(), t);
        if t.moves() {
            back.push(t.barrier(t.layout, t.attachment.home));
        }
    }
    // SAFETY: the command buffer is inside the pass's rendering, which nothing recorded into since
    // the encoder's end.
    unsafe {
        loop_ends(&core, building, command);
        pass.end(&core.device, command);
    }
    ended(building, command, &back);
}

/// Notes in `unordered` that the pass being encoded reads `texture`, its second plane too, and
/// answers whether an earlier rendering wrote either with no barrier since. A texture buffer's
/// bytes are a buffer's, whose writes order themselves.
#[inline]
fn reads_texture(unordered: &mut Unordered, texture: &Arc<TextureInner>) -> bool {
    // Such a one has an image and no second plane.
    match texture.plain() {
        true => unordered.reads(texture.hazard_id(), texture.image()),
        false => reads_odd_texture(unordered, texture),
    }
}

/// [`reads_texture`] of one that is not [`plain`](TextureObject::plain).
#[inline(never)]
fn reads_odd_texture(unordered: &mut Unordered, texture: &Arc<TextureInner>) -> bool {
    if texture.texels() {
        return false;
    }
    let mut reads = |of: &Arc<TextureInner>| unordered.reads(of.hazard_id(), of.image());
    let own = reads(texture);
    let plane = (texture.plane_texture()).is_some_and(reads);
    own || plane
}

/// The store of converted attachment `y` of target `t`, `planes`, as its pass ends, after the
/// barrier that moved its image of floats home and ordered the pass's writes before it: one
/// dispatch of its store kernel over the box the pass wrote (`YCbCrTarget::store_box`), which
/// reads the image through its element and writes the planes through their run of level
/// elements, each plane at home in the general layout, as every plane made for the store is
/// (`Buffer::new_ycbcr_texture`); a box of no texel stores nothing. Work Metal does not do (`Metrics::ycbcr_store_dispatches`); the
/// barrier that orders it before later commands is owed.
fn store_converted(
    core: &Core,
    building: &mut Building,
    command: vk::CommandBuffer,
    t: &Target,
    y: &YCbCrTarget,
    planes: ConvertedPlanes,
) {
    let Some((run, reserved)) = y.store_at.as_ref() else {
        return;
    };
    let [[x0, x1], [y0, y1]] = y.store_box();
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let words = [y.element, *run, x0, y0, x1, y1];
    let block: [u8; YCbCrStoreBlock::BYTES as usize] =
        std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]);
    // SAFETY: the block's bytes were reserved as the pass began, and the command buffer still
    // records.
    unsafe { reserved.write(0, &block) };
    // One invocation a chroma pair of the box, rounded out to whole groups where a pair is a
    // group's.
    let pairs = |halved: bool, first: u32, end: u32| match halved {
        true => end.div_ceil(2) - first / 2,
        false => end - first,
    };
    let [across, down] = planes.layout.halved();
    let (across, down) = (pairs(across, x0, x1), pairs(down, y0, y1));
    let groups = |n: u32| n.div_ceil(YCbCrStoreBlock::WORKGROUP);
    let push = reserved.placed.address.to_le_bytes();
    let device = &core.device;
    // SAFETY: the command buffer records outside any rendering and keeps the texture, its
    // planes, their storage views and its image of floats until it retires; the image is at
    // home, the layout of its element, and each plane at home in the general layout, its storage
    // views' layout; the pipeline is the device's, of its layout, its push field in the layout's
    // one push range, its block in the ring.
    unsafe {
        building.bind_compute(core, command, (y.stored, Size::Whole, true));
        if building.push_needed(&push) {
            device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
        }
        device.cmd_dispatch(command, groups(across), groups(down), 1);
    }
    building.count(Metric::YCbCrStoreDispatches);
    let whole = [x0, y0] == [0, 0] && [x1, y1] == y.planes[0].extent;
    planes_stored(building, t, y, whole);
    building.wrote_memory();
}

/// Notes the store of attachment `y` of target `t` into its two planes, every texel of them where
/// `whole`: each goes back to its buffer where it is in an image of its own, the texture's Managed
/// marks are the store's, and the barrier that orders the store before later commands is owed.
fn planes_stored(building: &mut Building, t: &Target, y: &YCbCrTarget, whole: bool) {
    let planes = [&t.texture, &y.chroma];
    let reached = planes.map(|texture| {
        let texture = TextureObject::object(texture);
        let reached = match whole {
            true => Reached::Whole(texture),
            false => Reached::Texture(texture),
        };
        (reached, Access::ReadWrite)
    });
    building.overs_after(reached, false);
    for texture in planes {
        building.wrote_texture_managed(texture);
    }
    building.owe_pass();
}

#[cfg(m2v_draws_checked)]
pub(crate) mod checked;
mod chosen_states;
pub(crate) use chosen_states::Chosen;
mod pass_cut;

mod mesh_commands;
use mesh_commands::MeshCommand;
pub use pass_cut::{KeptWhole, PassCut};

#[cfg(test)]
#[path = "tests/render_offsets.rs"]
mod offset_tests;

#[cfg(test)]
#[path = "tests/input_writes.rs"]
mod input_tests;

/// Set 3, binding `c` for colour `c` where the pass renders it as its own input, in the general
/// layout it renders it in. Leave the other bindings unwritten. `Pass::input_colors` yields at
/// most `IN_PLACE_COLORS` entries, holes included. The image infos live through `update`.
fn with_input_writes(
    set: vk::DescriptorSet,
    views: impl Iterator<Item = Option<vk::ImageView>>,
    update: impl FnOnce(&[vk::WriteDescriptorSet<'_>]),
) {
    let mut infos = [vk::DescriptorImageInfo::default(); IN_PLACE_COLORS as usize];
    let mut writes = [vk::WriteDescriptorSet::default(); IN_PLACE_COLORS as usize];
    let mut count = 0;
    for (color, (view, info)) in views.zip(&mut infos).enumerate() {
        let Some(view) = view else { continue };
        *info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL);
        writes[count] = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(color as u32)
            .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
            .image_info(std::slice::from_ref(info));
        count += 1;
    }
    update(&writes[..count]);
}

impl Drop for RenderCommandEncoder {
    fn drop(&mut self) {
        self.end();
    }
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl RenderCommandEncoder {
    /// For the device tests: whether the push bytes and parameter blocks the draw being recorded
    /// reads name an element that holds an attachment in the feedback layout, on a device with
    /// the loop: the second element of a texture, or of a fetched colour's texture, whose image
    /// takes the feedback usage (a shadow's second element, of an image without it, does not).
    /// Read from the bytes and the textures they name, apart from the encoder's decision
    /// (`AttachmentReads::looped`).
    fn names_looped(&self) -> bool {
        let Some(state) = &self.pipeline else {
            return false;
        };
        if !self.core.capabilities.feedback_loop {
            return false;
        }
        // Whether `word` names `texture`'s second element, in the feedback layout.
        fn second(texture: &impl TextureObject, word: u32) -> bool {
            let index = texture.second_resource_id().index;
            texture.looped() && index != 0 && word == index
        }
        let draws = &state.inner.compiled.draws;
        (draws.fields.iter()).any(|&(place, table, value)| {
            let (bytes, at) = match place {
                DrawPlace::Push(offset) => (&self.push[..], offset as usize),
                DrawPlace::Block(of, offset) => (&self.blocks[of][..], offset as usize),
            };
            let word = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("a word"));
            match value {
                // Of an image an earlier pass left in the feedback layout, a texture that reaches
                // none of this pass's attachments is read there with none set, until a draw of this
                // pass reads an attachment of it through the loop.
                FieldValue::TextureId(slot) => {
                    (self.tables[table].texture(slot)).is_some_and(|texture| {
                        let left = || {
                            (self.building.as_ref()).is_some_and(|building| {
                                building.loops_held().holds(texture.image())
                            })
                        };
                        let attached = |t: &Target| {
                            let a = &t.attachment;
                            a.image == texture.image()
                                && texture.reaches(a.level, a.layer, a.layers)
                        };
                        let read = || self.moves(&[], texture.image());
                        second(texture, word)
                            && (!left() || read() || self.pass.targets().any(attached))
                    })
                }
                FieldValue::FetchedColor(color) => (self.pass.colors.get(color as usize))
                    .and_then(Option::as_ref)
                    .is_some_and(|target| {
                        let fetched = target.texture.fetched_element_at(&target.attachment);
                        target.texture.looped() && fetched != 0 && word == fetched
                    }),
                _ => false,
            }
        })
    }

    /// The push bytes the encoder's last draw filled, which `tests::bicubic` reads its fields'
    /// words from.
    pub(crate) fn pushed(&self) -> &[u8] {
        &self.push
    }

    /// The dynamic states set since the encoder's last draw that its next draw records
    /// (`record_state`'s bits): none where each setter since set the value it replaced, which
    /// `tests::draw` reads.
    pub(crate) fn unrecorded(&self) -> u32 {
        self.dirty
    }
}

/// Records the fields of `t` that differ from `was`, the tests last recorded: every field where
/// none were.
///
/// # Safety
///
/// `command` records; each state is dynamic in every render pipeline.
unsafe fn record_tests(
    device: &ash::Device,
    command: vk::CommandBuffer,
    t: Tests,
    was: Option<Tests>,
) {
    let both = [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK];
    // SAFETY: by the caller.
    unsafe {
        if was.is_none_or(|w| w.depth_test != t.depth_test) {
            device.cmd_set_depth_test_enable(command, t.depth_test);
        }
        if was.is_none_or(|w| w.depth_write != t.depth_write) {
            device.cmd_set_depth_write_enable(command, t.depth_write);
        }
        if was.is_none_or(|w| w.depth_compare != t.depth_compare) {
            device.cmd_set_depth_compare_op(command, t.depth_compare);
        }
        if was.is_none_or(|w| w.stencil != t.stencil) {
            device.cmd_set_stencil_test_enable(command, t.stencil);
        }
        for (at, face) in both.iter().enumerate() {
            let f = &t.faces[at];
            let old = was.map(|w| w.faces[at]);
            let ops = |f: &Face| (f.fail, f.pass, f.depth_fail, f.compare);
            if old.is_none_or(|o| ops(&o) != ops(f)) {
                device.cmd_set_stencil_op(command, *face, f.fail, f.pass, f.depth_fail, f.compare);
            }
            if old.is_none_or(|o| o.compare_mask != f.compare_mask) {
                device.cmd_set_stencil_compare_mask(command, *face, f.compare_mask);
            }
            if old.is_none_or(|o| o.write_mask != f.write_mask) {
                device.cmd_set_stencil_write_mask(command, *face, f.write_mask);
            }
        }
    }
}

/// Records `reference`, each face's stencil reference.
///
/// # Safety
///
/// As [`record_tests`].
unsafe fn record_reference(device: &ash::Device, command: vk::CommandBuffer, reference: [u32; 2]) {
    let both = [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK];
    for (face, reference) in both.iter().zip(reference) {
        // SAFETY: by the caller.
        unsafe { device.cmd_set_stencil_reference(command, *face, reference) };
    }
}

/// Whether a Managed buffer with a texture over it is among `patched`, a patch draw's index buffers,
/// or is the encoder's `factors`.
#[inline(never)]
fn patches_managed(patched: [Option<&Buffer>; 2], factors: Option<&(Lent<Buffer>, u64)>) -> bool {
    let factors = factors.map(|(buffer, _)| &**buffer);
    (patched.into_iter().flatten()).any(|buffer| buffer.managed_overs().is_some())
        || factors.is_some_and(|buffer| buffer.managed_overs().is_some())
}

/// A patch draw's patch index buffer and control-point index buffer, each with its offset, as
/// Metal's validation takes them for a state of the control-point index type `index_type`: a
/// control-point index buffer where the type is not `None` and none where it is, a patch index
/// buffer's offset a multiple of 4, and a control-point index buffer's a multiple of the index
/// size. Each is the device's, its indices at such a multiple of its allocation.
fn patch_reads<'a>(
    core: &Arc<Core>,
    reads: PatchReads<'a>,
    index_type: TessellationControlPointIndexType,
) -> Result<[Option<(&'a Buffer, u64)>; 2], Error> {
    let index_size = match (index_type, reads.control_points) {
        (TessellationControlPointIndexType::None, None) => 0,
        (TessellationControlPointIndexType::None, Some(_)) => {
            return Err(Error::Refused(Refusal::IndexedPatchDrawWithoutIndexType));
        }
        (index_type, None) => {
            return Err(Error::Refused(Refusal::PatchDrawWithIndexType {
                index_type,
            }));
        }
        (TessellationControlPointIndexType::UInt16, Some(_)) => 2,
        (_, Some(_)) => 4,
    };
    if let Some((_, offset)) = reads.patches {
        if offset % 4 != 0 {
            return Err(Error::Refused(Refusal::PatchIndexBufferOffset { offset }));
        }
    }
    if let Some((_, offset)) = reads.control_points {
        if offset % index_size != 0 {
            return Err(Error::Refused(Refusal::ControlPointIndexBufferOffset {
                offset,
                index_size,
            }));
        }
    }
    let sized = [
        reads.patches.map(|(buffer, offset)| (buffer, offset, 4)),
        (reads.control_points).map(|(buffer, offset)| (buffer, offset, index_size)),
    ];
    for (buffer, offset, size) in sized.into_iter().flatten() {
        if !buffer.is_of(core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        buffer.argument_place(offset, size)?;
    }
    Ok([reads.patches, reads.control_points])
}

/// What the find of the facts of a draw gives the buffers the encoder declares written, where
/// `draws`' functions copy render commands or encode draws: what the commands they may copy hold,
/// and the types of the draws they encode, once for the state. A buffer declared later takes them as
/// it is.
///
/// Err: as [`Written::copies_draws`](crate::command_functions::Written::copies_draws) and
/// [`Written::encode`](crate::command_functions::Written::encode).
#[inline(never)]
fn reached_commands(
    draws: &Draws,
    building: Option<&mut Building>,
    declared: &mut DeclaredResources,
) -> Result<(), Error> {
    let Some(building) = building else {
        return Ok(());
    };
    let written = declared.commands_written();
    if draws.copies_commands {
        written.copies_draws(building)?;
    }
    match draws.encodes.is_empty() {
        true => Ok(()),
        false => written.encode(building, &draws.encodes),
    }
}

/// The kinds of draw an execution of `buffer`'s commands with `state` runs over each
/// ([`CommandDraws::executed`](crate::indirect::CommandDraws::executed)), where they are indexed
/// strips of `indices` through the index buffer it binds: none where they draw nothing.
///
/// Err: as `CommandDraws::executed`.
fn executed(
    buffer: &IndirectCommandBuffer,
    state: (bool, TessellationControlPointIndexType),
    tessellation_stages: bool,
    indices: Option<&StripIndices>,
) -> Result<&'static [CommandDraw], Error> {
    let kinds = buffer.draws().executed(state, tessellation_stages)?;
    Ok(match indices {
        Some(indices) => of_strips(kinds, indices.bound().is_some()),
        None => kinds,
    })
}

/// The topology of a draw of `primitive_type`, and whether it restarts strips.
fn primitives(primitive_type: PrimitiveType) -> (vk::PrimitiveTopology, bool) {
    let (topology, restart) = input_assembly(primitive_type);
    (vk::PrimitiveTopology::from_raw(topology.as_raw()), restart)
}

/// The addresses of the runtime's own memory a draw's parameters hold, each 0 where they hold none:
/// the nil buffer's (`Ring::nil`), the zero range's (`Ring::zero`) and the whole
/// execution range's (`Ring::whole`).
type Owns = (u64, u64, u64);

/// What sends a slot's texture to another element than its own ([`fill_push`]).
struct Elsewhere<'a> {
    /// The images the pass moved.
    moved: &'a [Moved],
    /// Those earlier passes left in the feedback layout.
    loops: &'a Loops,
    /// The slots that read a shadow.
    shadow_slots: &'a [(usize, u32)],
    /// The slots and colours that read a colour in place.
    in_place: &'a InPlace,
}

/// Fills `push`, the push bytes of a draw of `state`, and `blocks`, each function's parameter block
/// where its fields spill (`Draws::blocks`; their addresses the caller writes once they are in the
/// ring), from the `tables`, a buffer argument bound to nothing taking `nil`, the nil buffer's
/// address, and bounds of 0 and 0, a checked load's zero range at `zero`, the device's tables as
/// `named`: a texture whose image the pass `moved` to the feedback layout, or an earlier pass left
/// there (`loops`), reads through its second element in that layout, one of an image moved to the
/// general layout through its element there, and one in `shadow_slots`, which reads a shadow,
/// through its second element, the shadow's; a colour attachment of `pass` the fragment function
/// reads is read through its texture's second element; a slot or colour of `in_place` reads its
/// colour's input attachment, or a colour its tile image, its word's bit 31 set; the sample
/// positions are the pass's; the alpha test's code, the blend color and the encoder's viewport
/// count are the encoder's; a patch draw's addresses are those of its tessellation factors, its
/// patch indices and its control-point indices, `[factors, patches, control_points]`, each 0 where
/// it has none, and its factors' instance stride and scale the encoder's, with its count of control
/// points a patch.
///
/// Out of line: a draw whose push bytes are held never calls it, and pays nothing for it.
#[inline(never)]
fn fill_push(
    (push, blocks): (&mut Vec<u8>, &mut [Vec<u8>; TABLES]),
    (tables, ((nil, zero, whole), named), [factors, patches, control_points]): (
        &[Tables; TABLES],
        (Owns, &IndexTables),
        [u64; 3],
    ),
    ([alpha_test, viewports, stride, scale, points], blend_color): ([u32; 5], &[f32; 4]),
    (range, map): (impl Fn(usize) -> [u32; 4], impl Fn(usize) -> [f32; 4]),
    (pass, elsewhere): (&Pass, Option<&Elsewhere<'_>>),
    state: &RenderPipelineState,
) {
    let draws = &state.inner.compiled.draws;
    let ids = &state.inner.numbered.ids;
    push.clear();
    push.resize(draws.push_len.next_multiple_of(4) as usize, 0);
    if draws.spills {
        for (block, made) in blocks.iter_mut().zip(&draws.blocks) {
            block.clear();
            block.resize(made.map_or(0, |(len, _)| len as usize), 0);
        }
    }
    for &(place, table, value) in &draws.fields {
        let tables = &tables[table];
        let (bytes, at) = match place {
            DrawPlace::Push(offset) => (&mut *push, offset as usize),
            DrawPlace::Block(of, offset) => (&mut blocks[of], offset as usize),
        };
        match value {
            // At a multiple of the argument's alignment, which the draw checked first.
            FieldValue::BufferAddress { slot, .. } => {
                write_buffer_address(bytes, at, tables, slot, nil);
            }
            FieldValue::BufferBounds(slot) => {
                bytes[at..at + 8].copy_from_slice(&tables.bounds(slot));
            }
            FieldValue::ZeroAddress => bytes[at..at + 8].copy_from_slice(&zero.to_le_bytes()),
            // What few functions read.
            FieldValue::TexelSwizzles
            | FieldValue::HandleLevels
            | FieldValue::HandleWords
            | FieldValue::TextureLevelBase(_)
            | FieldValue::TextureWordBase(_)
            | FieldValue::TexelBufferMemory(_) => {
                // By value: a borrow of the loop's `table` would have every field store it.
                let read = move |slot| draws.storage_reads.contains(&(table, slot));
                tables.write_seldom(named, value, read, &mut bytes[at..]);
            }
            FieldValue::ConstantData => {
                let data = (draws.constant_data.iter()).find(|&&(of, _)| of == table);
                let address = data.map_or(0, |(_, constants)| constants.address());
                bytes[at..at + 8].copy_from_slice(&address.to_le_bytes());
            }
            FieldValue::TextureId(slot) => {
                let id = (tables.texture(slot)).map_or(0, |t| {
                    let Some(Elsewhere {
                        moved,
                        loops,
                        shadow_slots,
                        in_place,
                    }) = elsewhere
                    else {
                        return t.gpu_resource_id().to_bits();
                    };
                    // An in-place slot's word: bit 31, its colour, and its own element's index,
                    // which its queries read (`docs/RESOURCE-ID.md`).
                    let place = (table == FRAGMENT)
                        .then(|| in_place.slots.iter().find(|&&(at, _)| at == slot))
                        .flatten();
                    if let Some(&(_, color)) = place {
                        let mut id = t.gpu_resource_id();
                        id.index = in_place_word(id.index, color);
                        return id.to_bits();
                    }
                    let moved = (moved.iter()).find(|m| !t.texels() && m.image == t.image());
                    // Moved, or where an earlier pass left it (`crate::loops`).
                    let looped = || !t.texels() && loops.holds(t.image());
                    let id = match (shadow_slots.contains(&(table, slot)), moved) {
                        (false, None) if !looped() => t.gpu_resource_id(),
                        (false, Some(m)) if m.to == vk::ImageLayout::GENERAL => t.id_beside(),
                        _ => t.second_resource_id(),
                    };
                    id.to_bits()
                });
                bytes[at..at + 8].copy_from_slice(&id.to_le_bytes());
            }
            FieldValue::SamplerId(slot) => {
                bytes[at..at + 8].copy_from_slice(&tables.sampler_id(slot).to_le_bytes());
            }
            FieldValue::IntegerChannels(slot) => {
                let word = tables.integer_channels(slot);
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
            FieldValue::BicubicTexels(slot) => {
                let word = tables.bicubic_texels(slot);
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
            FieldValue::TextureLevels(slot) => {
                let count = tables.level_count(slot);
                bytes[at..at + 4].copy_from_slice(&count.to_le_bytes());
            }
            FieldValue::TextureSize(slot) => {
                let size = tables.texture_size(slot);
                bytes[at..at + 4].copy_from_slice(&size.to_le_bytes());
            }
            FieldValue::ConstexprSampler(place) => {
                let index = ids.get(place).copied().unwrap_or(0);
                bytes[at..at + 4].copy_from_slice(&index.to_le_bytes());
            }
            FieldValue::Word(word) => bytes[at..at + 4].copy_from_slice(&word.to_le_bytes()),
            // The bind's stride, its low 32 bits, as the pulled fetch reads it:
            // `MTLAttributeStrideStatic` as 2^32 - 1, which reads the element at the bind offset
            // and zeros past it, as plain Metal reads it.
            FieldValue::VertexStride(slot) => {
                let stride = tables.stride(slot) as u32;
                bytes[at..at + 4].copy_from_slice(&stride.to_le_bytes());
            }
            FieldValue::TessellationFactors => {
                bytes[at..at + 8].copy_from_slice(&factors.to_le_bytes());
            }
            FieldValue::TessellationFactorStride => {
                bytes[at..at + 4].copy_from_slice(&stride.to_le_bytes());
            }
            // A draw under no scale records nothing (`draw`).
            FieldValue::TessellationFactorScale => {
                bytes[at..at + 4].copy_from_slice(&scale.to_le_bytes());
            }
            FieldValue::CommandFactorScale => {
                let word = IndirectDrawLayout::patch_word(1.0, points);
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
            FieldValue::PatchControlPoints => {
                bytes[at..at + 4].copy_from_slice(&points.to_le_bytes());
            }
            FieldValue::PatchIndices => bytes[at..at + 8].copy_from_slice(&patches.to_le_bytes()),
            FieldValue::ControlPointIndices => {
                bytes[at..at + 8].copy_from_slice(&control_points.to_le_bytes());
            }
            FieldValue::AlphaTestReference => {
                bytes[at..at + 4].copy_from_slice(&alpha_test.to_le_bytes());
            }
            FieldValue::BlendColor => blend_color_push(&mut bytes[at..], blend_color),
            FieldValue::SamplePositions => {
                let words = crate::positions::words(&pass.set_positions, pass.samples);
                for (to, word) in bytes[at..at + 16]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(words)
                {
                    *to = word.to_le_bytes();
                }
            }
            // The pass's attachment's texture's second element, which the draw's attachment reads
            // checked (`attachment_reads`), or, where it reads the colour in place, bit 31.
            FieldValue::FetchedColor(color) => {
                let in_place = elsewhere.is_some_and(|e| e.in_place.reads_color(color));
                let index = match in_place {
                    true => IN_PLACE,
                    false => (pass.colors.get(color as usize))
                        .and_then(Option::as_ref)
                        .map_or(0, |target| {
                            target.texture.fetched_element_at(&target.attachment)
                        }),
                };
                bytes[at..at + 4].copy_from_slice(&index.to_le_bytes());
            }
            // The pass's attachment's texture's own index, whose set-2 element is its alpha
            // plane, or, of one over a surface's two planes, the element it took for such reads:
            // which the draw's attachment reads checked (`attachment_reads`).
            FieldValue::FetchedPlane(color) => {
                let index = (pass.colors.get(color as usize))
                    .and_then(Option::as_ref)
                    .map_or(0, |target| {
                        let object = TextureObject::object(&target.texture);
                        match object.alpha_plane() {
                            Some(_) => object.plane_fetch(),
                            None => TextureObject::gpu_resource_id(&target.texture).index,
                        }
                    });
                bytes[at..at + 4].copy_from_slice(&index.to_le_bytes());
            }
            FieldValue::RenderTargetArrayLength => {
                bytes[at..at + 4].copy_from_slice(&pass.layers.to_le_bytes());
            }
            FieldValue::ViewportCount => {
                bytes[at..at + 4].copy_from_slice(&viewports.to_le_bytes());
            }
            FieldValue::DepthRangeFold => {
                bytes[at..at + 16].copy_from_slice(range(0).map(u32::to_le_bytes).as_flattened());
            }
            FieldValue::ViewportFold => {
                bytes[at..at + 16].copy_from_slice(map(0).map(f32::to_le_bytes).as_flattened());
            }
            FieldValue::ViewportFolds => folds_push(&mut bytes[at..], viewports, &range, &map),
            // A direct draw is every command's: the whole range, and command 0.
            FieldValue::IndirectRange => bytes[at..at + 8].copy_from_slice(&whole.to_le_bytes()),
            FieldValue::IndirectSequence
            | FieldValue::IndirectBase
            | FieldValue::IndirectLayout => bytes[at..at + 4].fill(0),
            // The record a direct draw's functions read in place of a command's is the zeros past
            // the whole range's bytes; patches' and an execution's are written after (`call_push`).
            // As is the header its vertex function looks for a command's strides and its spilled
            // slots' words by.
            FieldValue::IndirectRecords
            | FieldValue::CommandStrides
            | FieldValue::CommandHeader => {
                bytes[at..at + 8].copy_from_slice(&(whole + DIRECT_RECORD).to_le_bytes());
            }
            // A mesh draw's region and group counts, which it writes after (`call_push`).
            FieldValue::DispatchRegion | FieldValue::GroupCounts => {}
            // A render content has none of these (`crate::render`): no stage-in region, and its
            // stages reach every buffer at its address.
            FieldValue::StageInRegion
            | FieldValue::StageInStride(_)
            | FieldValue::PrivateArena
            | FieldValue::BindOffset { .. } => {}
            // No render content is lowered under `LoweringInputs::texture_rows`
            // (docs/runtime/TEXTURE-GAPS.md): its draws reach every texture's image.
            FieldValue::TextureRows(_) => {}
        }
    }
    // Vertex input fetches from the bind's offset rounded down to the component
    // ([`vertex_range`]), and so does a vertex function that fetches the attributes itself.
    for &PulledBuffer { index, mask, .. } in &draws.pulled {
        let Some(Bound::Buffer { buffer, offset, .. }) = tables[VERTEX].buffers.get(index as usize)
        else {
            continue;
        };
        let from = offset & !mask;
        if from == *offset {
            continue;
        }
        for &(place, table, value) in &draws.fields {
            let word = match value {
                FieldValue::BufferAddress { slot, .. } if (table, slot) == (VERTEX, index) => {
                    address_word(buffer.gpu_address().wrapping_add(from)).to_le_bytes()
                }
                FieldValue::BufferBounds(slot) if (table, slot) == (VERTEX, index) => {
                    bounds(buffer.length(), from)
                }
                _ => continue,
            };
            let (bytes, at) = match place {
                DrawPlace::Push(offset) => (&mut *push, offset as usize),
                DrawPlace::Block(of, offset) => (&mut blocks[of], offset as usize),
            };
            bytes[at..at + 8].copy_from_slice(&word);
        }
    }
}

/// Writes what a content folds of each of the `viewports` set, one at least, at the start of
/// `bytes`: its depth range, then its map, as [`fill_push`] has them.
///
/// Out of line: a draw of any other content pays nothing for it.
#[cold]
#[inline(never)]
fn folds_push(
    bytes: &mut [u8],
    viewports: u32,
    range: &impl Fn(usize) -> [u32; 4],
    map: &impl Fn(usize) -> [f32; 4],
) {
    let places = bytes.as_chunks_mut::<32>().0.iter_mut();
    for (of, folds) in places.enumerate().take(viewports.max(1) as usize) {
        let (range, map) = (range(of), map(of).map(f32::to_bits));
        let words = [range, map].map(|fold| fold.map(u32::to_le_bytes));
        folds.copy_from_slice(words.as_flattened().as_flattened());
    }
}

/// Patches `push` and `blocks`, as [`fill_push`] filled them for `draws`, for a `call` that reads
/// more: an execution of `kinds`, whose commands' own slots go unchecked and whose range lies where
/// the call says, or at `whole` ([`commands_push`]); a mesh draw, whose group counts go into
/// `building`'s ring, but an indirect draw's, which are its arguments ([`mesh_push`]); and a direct
/// draw of patches whose functions read a command's record, which holds the addresses `patches` of
/// its factors, its patch indices and its control-point indices and its count `points` of control
/// points, in the ring.
///
/// Err: as [`Building::write_ring`].
#[inline(never)]
fn call_push(
    building: &mut Building,
    places: (&mut Vec<u8>, &mut [Vec<u8>; TABLES]),
    draws: &Draws,
    (call, kinds): (Call<'_>, Option<&[CommandDraw]>),
    (whole, patches, points): (u64, [u64; 3], u32),
) -> Result<(), Error> {
    match call {
        Call::Commands {
            buffer,
            first,
            range,
            ..
        } => {
            let range = range.map_or(whole, |(buffer, offset)| {
                BufferObject::gpu_address(buffer).wrapping_add(offset)
            });
            let indexed = kinds.is_some_and(|kinds| kinds[0] == CommandDraw::Indexed);
            commands_push(places, draws, (buffer, first, indexed), range);
        }
        Call::Mesh(call, arguments) => {
            // A state made for indirect command buffers reads a command's record, of this draw.
            if draws.records {
                return mesh_record(building, places, draws, (&call, arguments));
            }
            let counts = match arguments {
                Some((buffer, offset)) => buffer.gpu_address().wrapping_add(offset),
                None => building.write_ring(&mesh_draw::count_bytes(call.counts))?,
            };
            mesh_push::<false>(places, draws, &call.regions, (counts, 0));
        }
        Call::MeshCommand(command) => command.push(places, draws),
        _ if draws.patch_records => {
            let record = building.write_ring(&direct_record(patches, points))?;
            let (push, blocks) = places;
            for &(place, _, value) in &draws.fields {
                if matches!(value, FieldValue::IndirectRecords) {
                    let (bytes, at) = match place {
                        DrawPlace::Push(offset) => (&mut *push, offset as usize),
                        DrawPlace::Block(block, offset) => (&mut blocks[block], offset as usize),
                    };
                    bytes[at..at + 8].copy_from_slice(&record.to_le_bytes());
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Patches `push` and `blocks`, as [`fill_push`] filled them for `draws`, for a mesh draw of the
/// encoder's own with a state made for indirect command buffers, whose functions read their regions
/// where a command's record holds them: one of the draw's own, in `building`'s ring, its counts
/// behind its regions.
///
/// Err: as [`Building::write_ring`].
// Apart: a mesh draw of another state pays nothing for it.
#[inline(never)]
fn mesh_record(
    building: &mut Building,
    places: (&mut Vec<u8>, &mut [Vec<u8>; TABLES]),
    draws: &Draws,
    (call, arguments): (&MeshCall, Option<(&Buffer, u64)>),
) -> Result<(), Error> {
    const REGIONS: usize = IndirectMeshLayout::REGION_BYTES as usize;
    let mut bytes = [0; REGIONS + mesh_draw::RECORD as usize];
    let (regions, counts) = bytes.split_at_mut(REGIONS);
    regions.copy_from_slice(&IndirectMeshLayout::region_bytes(call.regions));
    counts.copy_from_slice(&mesh_draw::count_bytes(call.counts));
    let record = building.write_ring(&bytes)?;
    let counts = match arguments {
        Some((buffer, offset)) => buffer.gpu_address().wrapping_add(offset),
        None => record + REGIONS as u64,
    };
    mesh_push::<true>(places, draws, &call.regions, (counts, record));
    Ok(())
}

/// Writes the encoder's blend color at the start of `bytes`, red first ([`fill_push`]).
///
/// Out of line: a draw of any other content pays nothing for it.
#[cold]
#[inline(never)]
fn blend_color_push(bytes: &mut [u8], color: &[f32; 4]) {
    bytes[..16].copy_from_slice(color.map(f32::to_le_bytes).as_flattened());
}

/// Patches `push` and `blocks`, as [`fill_push`] filled them for `draws`, for an execution of
/// `buffer`'s commands from command `first`: the bounds of each slot a command binds itself are
/// unchecked ([`UNCHECKED_BOUNDS`]), as its address is the command's own, the execution range is read at
/// `range`, the first part's first command is `first`, and the functions that read their
/// command's record find it by the buffer's records and their layout, of `indexed` draws or of
/// others. A slot a command binds itself has the stride its record holds, 0 where the buffer's hold
/// none.
fn commands_push(
    (push, blocks): (&mut Vec<u8>, &mut [Vec<u8>; TABLES]),
    draws: &Draws,
    (buffer, first, indexed): (&IndirectCommandBuffer, u32, bool),
    range: u64,
) {
    let commands = buffer.commands();
    let layout = commands.layout;
    for &(place, table, value) in &draws.fields {
        let (bytes, at) = match place {
            DrawPlace::Push(offset) => (&mut *push, offset as usize),
            DrawPlace::Block(of, offset) => (&mut blocks[of], offset as usize),
        };
        match value {
            FieldValue::BufferBounds(slot) if slot < commands.own_slots(table) => {
                bytes[at..at + 8].copy_from_slice(&UNCHECKED_BOUNDS);
            }
            FieldValue::VertexStride(slot) if slot < commands.own_slots(table) => {
                bytes[at..at + 4].fill(0);
            }
            FieldValue::CommandStrides if layout.holds_strides() && !commands.inherits_buffers => {
                bytes[at..at + 8].copy_from_slice(&buffer.gpu_resource_id().to_le_bytes());
            }
            FieldValue::CommandHeader if !commands.inherits_buffers => {
                bytes[at..at + 8].copy_from_slice(&buffer.gpu_resource_id().to_le_bytes());
            }
            FieldValue::IndirectRange => bytes[at..at + 8].copy_from_slice(&range.to_le_bytes()),
            FieldValue::IndirectBase => bytes[at..at + 4].copy_from_slice(&first.to_le_bytes()),
            FieldValue::IndirectRecords => {
                let records = buffer.gpu_resource_id() + layout.command(0);
                bytes[at..at + 8].copy_from_slice(&records.to_le_bytes());
            }
            FieldValue::IndirectLayout => {
                let word = layout.push_word(commands.inherits_buffers, indexed);
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
            _ => {}
        }
    }
}

/// Writes a mesh draw's regions and group counts into `push` and `blocks`, as [`fill_push`]
/// filled them for `draws`: each `DispatchRegion` its stage's region of `regions` (the object's,
/// then the mesh's, `crate::mesh_draw`), each `GroupCountsAddress` the counts' address
/// `counts`, and, of a draw with a `RECORD`, each `IndirectRecords` its address `record`.
fn mesh_push<const RECORD: bool>(
    (push, blocks): (&mut Vec<u8>, &mut [Vec<u8>; TABLES]),
    draws: &Draws,
    regions: &[[u8; 32]; 2],
    (counts, record): (u64, u64),
) {
    for &(place, table, value) in &draws.fields {
        let (bytes, at) = match place {
            DrawPlace::Push(offset) => (&mut *push, offset as usize),
            DrawPlace::Block(of, offset) => (&mut blocks[of], offset as usize),
        };
        match value {
            FieldValue::DispatchRegion => {
                let region = &regions[usize::from(table == MESH)];
                bytes[at..at + 32].copy_from_slice(region);
            }
            FieldValue::GroupCounts => bytes[at..at + 8].copy_from_slice(&counts.to_le_bytes()),
            FieldValue::IndirectRecords if RECORD => {
                bytes[at..at + 8].copy_from_slice(&record.to_le_bytes());
            }
            _ => {}
        }
    }
}

/// The copy of `area` from a colour image into its shadow, at the same place in both.
fn region(area: &Area) -> vk::ImageCopy {
    let layers = vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: area.level,
        base_array_layer: area.layers[0],
        layer_count: area.layers[1] - area.layers[0],
    };
    // Each bound lies in the level, which fits an `i32`.
    let offset = vk::Offset3D {
        x: area.x[0] as i32,
        y: area.y[0] as i32,
        z: 0,
    };
    vk::ImageCopy {
        src_subresource: layers,
        src_offset: offset,
        dst_subresource: layers,
        dst_offset: offset,
        extent: vk::Extent3D {
            width: area.x[1] - area.x[0],
            height: area.y[1] - area.y[0],
            depth: 1,
        },
    }
}

/// Whether two ranges name the same level, layers and aspects.
fn same_range(a: vk::ImageSubresourceRange, b: vk::ImageSubresourceRange) -> bool {
    let key = |r: vk::ImageSubresourceRange| {
        (
            r.aspect_mask,
            [r.base_mip_level, r.level_count],
            [r.base_array_layer, r.layer_count],
        )
    };
    key(a) == key(b)
}

/// `whole` but `rendered`, one level and its layers: at most four ranges, and `whole` where
/// `rendered` lies outside it.
fn around(
    whole: vk::ImageSubresourceRange,
    rendered: vk::ImageSubresourceRange,
) -> Vec<vk::ImageSubresourceRange> {
    let (level, layer) = (rendered.base_mip_level, rendered.base_array_layer);
    let inside = (whole.base_mip_level..whole.base_mip_level + whole.level_count).contains(&level)
        && layer < whole.base_array_layer + whole.layer_count
        && whole.base_array_layer < layer + rendered.layer_count;
    if !inside {
        return vec![whole];
    }
    let levels = |first: u32, end: u32| {
        (first < end).then_some(vk::ImageSubresourceRange {
            base_mip_level: first,
            level_count: end - first,
            ..whole
        })
    };
    let layers = |first: u32, end: u32| {
        (first < end).then_some(vk::ImageSubresourceRange {
            base_mip_level: level,
            level_count: 1,
            base_array_layer: first,
            layer_count: end - first,
            ..whole
        })
    };
    [
        levels(whole.base_mip_level, level),
        levels(level + 1, whole.base_mip_level + whole.level_count),
        layers(whole.base_array_layer, layer),
        layers(
            layer + rendered.layer_count,
            whole.base_array_layer + whole.layer_count,
        ),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The refusal of a draw's read of an attachment of its own pass through a texture, for `cause`
/// ([`DrawKind::AttachmentRead`]).
fn attachment_read(cause: AttachmentReadCause) -> Error {
    Error::Unsupported(Gap::Draw {
        kind: DrawKind::AttachmentRead { cause },
    })
}

/// A store action an encoder sets for an attachment its pass left unknown, `target` where the
/// pass has that attachment. Late actions keep the texels. The resolve is fixed by whether
/// the pass names a resolve texture.
///
/// Err: [`Refusal::ResolveTexture`] for an action that resolves an attachment that does not;
/// [`Gap::RenderPass`] of [`RenderPassKind::LateStore`] for one that does not resolve an
/// attachment that does; as [`ops`].
fn later_store(action: StoreAction, target: Option<&Target>) -> Result<(), Error> {
    let Some(target) = target else {
        return Ok(());
    };
    ops(LoadAction::Load, action)?;
    match (resolving(action, true)?, target.resolve.is_some()) {
        (true, false) if action != StoreAction::Unknown => {
            Err(Error::Refused(Refusal::ResolveTexture))
        }
        (false, true) => Err(Error::Unsupported(Gap::RenderPass {
            kind: RenderPassKind::LateStore,
        })),
        _ => Ok(()),
    }
}

/// The slot of buffer index `index`.
///
/// Err: [`Refusal::BufferIndex`] for an index of 31 or more.
fn slot(index: u32) -> Result<usize, Error> {
    match index < BUFFER_SLOTS {
        true => Ok(index as usize),
        false => Err(Error::Refused(Refusal::BufferIndex { index })),
    }
}

/// The depth `v` gives clip space's `z = -w` in a pass in OpenGL mode, which maps `z / w` of 0 to
/// `znear` and of 1 to `zfar`.
fn open_gl_near(v: &Viewport) -> f64 {
    2.0 * v.znear - v.zfar
}

/// The Vulkan viewport of `v`: its height negated, from `y + height`, so the draw follows Metal's
/// clip space; a viewport of no width or height takes one pixel, behind an empty scissor. Its
/// depths are cut to `[0, 1]`, as Vulkan takes them: a range past it is drawn through only where
/// nothing reads the depth, or through the depth range twin, whose viewports the encoder records
/// at `[0, 1]` (`RenderCommandEncoder::route`). In OpenGL mode (`open_gl`) its least depth is that
/// mode's ([`open_gl_near`]).
pub(crate) fn vk_viewport(v: &Viewport, open_gl: bool) -> vk::Viewport {
    let width = if v.width == 0.0 { 1.0 } else { v.width };
    let height = if v.height == 0.0 { 1.0 } else { v.height };
    let near = if open_gl { open_gl_near(v) } else { v.znear };
    vk::Viewport {
        x: v.origin_x as f32,
        y: (v.origin_y + height) as f32,
        width: width as f32,
        height: (-height) as f32,
        min_depth: near.clamp(0.0, 1.0) as f32,
        max_depth: v.zfar.clamp(0.0, 1.0) as f32,
    }
}

/// What a depth range twin's vertex function folds into its position for the depth range of `v`
/// (`PushField::DepthRangeFold`'s first two words, `n` and `s`: it stores `n * w + s * z`), and the
/// depths of the viewport the draw records, each within `[0, 1]`: the two map clip space's z to
/// Metal's depth, `znear + z / w * (zfar - znear)`.
///
/// Under the `Clip` depth clip mode (`clamps` false) the viewport's are `[0, 1]`, to which the
/// device clamps the depth as Metal does. Under `Clamp` Metal clamps it to the range as well, so
/// they are the range's part in `[0, 1]`; a range that has none, all of it past one end, clamps
/// every depth to that end, and maps every z to it, so a fragment function that reads
/// `[[position]].z` there is refused (`RenderCommandEncoder::route`).
fn depth_fold(v: &Viewport, clamps: bool) -> ([f32; 2], [f32; 2]) {
    let span = v.zfar - v.znear;
    let [low, high] = match clamps {
        true => [v.znear, v.zfar].map(|depth| depth.clamp(0.0, 1.0)),
        false => [0.0, 1.0],
    };
    let size = high - low;
    let fold = match size == 0.0 {
        true => [0.0, 0.0],
        false => [(v.znear - low) / size, span / size],
    };
    (fold.map(|word| word as f32), [low as f32, high as f32])
}

/// The words the draw pushes of it (`PushField::DepthRangeFold`): [`depth_fold`]'s two as bits, and
/// whether the depth clip mode clips.
fn depth_range(v: &Viewport, clamps: bool) -> [u32; 4] {
    let [near, span] = depth_fold(v, clamps).0;
    [near.to_bits(), span.to_bits(), u32::from(!clamps), 0]
}

/// Whether Vulkan takes `v` as it is along x and along y, on a device whose viewports reach
/// `sides`: `VkViewport`'s valid usage, a positive width, and the extent and corners within
/// `maxViewportDimensions` and `viewportBoundsRange`, which is at least twice them on each side of
/// the origin (VUID-VkViewport-width-01771, -height-01773, -x-01774, -x-01232, -y-01775, -y-01776,
/// -y-01777 and -y-01233). Its depths within `[0, 1]` (the runtime enables no
/// `VK_EXT_depth_range_unrestricted`) are `vk_viewport`'s, which cuts them there: a range past it
/// is kept, and the draws it would show in are refused or folded (`route`).
fn fits(v: &Viewport, sides: [f64; 2]) -> [bool; 2] {
    let vk = vk_viewport(v, false);
    let axis = |origin: f32, size: f32, side: f64| {
        let (origin, size) = (f64::from(origin), f64::from(size));
        let within = |at: f64| (-2.0 * side..=2.0 * side - 1.0).contains(&at);
        size.abs() <= side && within(origin) && within(origin + size)
    };
    [
        v.width >= 0.0 && axis(vk.x, vk.width, sides[0]),
        axis(vk.y, vk.height, sides[1]),
    ]
}

/// The viewport a draw through `v` records, `v` one Vulkan takes no form of on a device whose
/// viewports reach `sides` that covers a pixel of a render area of `area`, and the map
/// `[sx, tx, sy, ty]` its vertex function folds into its position (`PushField::ViewportFold`), so
/// that the draw lands where `v` puts it.
///
/// Each axis Vulkan takes keeps its extent, and the map of 1 and 0. A mirrored one takes the
/// same pixels from their other end. One past `sides` is cut to the render area and as much on
/// each side of it as the device's viewport holds, past which nothing of the draw shows but a
/// point's far half.
fn mapped(v: &Viewport, area: [u32; 2], sides: [f64; 2]) -> (Viewport, [f32; 4]) {
    let fits = fits(v, sides);
    // An axis' extent recorded, and the scale and offset from `v`'s clip space to its own.
    let axis = |origin: f64, size: f64, at: usize| {
        if fits[at] {
            return ((origin, size), (1.0, 0.0));
        }
        let (low, high) = match size < 0.0 {
            true => (origin + size, origin),
            false => (origin, origin + size),
        };
        let (area, side) = (f64::from(area[at]), sides[at]);
        let past = high - low > side || low < -2.0 * side || high > 2.0 * side - 1.0;
        let (low, high) = match past {
            true => {
                let room = (side - area).max(0.0) / 2.0;
                (low.max(-room), high.min(area + room))
            }
            false => (low, high),
        };
        let extent = high - low;
        let offset = (2.0 * (origin - low) + size) / extent - 1.0;
        ((low, extent), (size / extent, offset))
    };
    let ((origin_x, width), (sx, tx)) = axis(v.origin_x, v.width, 0);
    let ((origin_y, height), (sy, ty)) = axis(v.origin_y, v.height, 1);
    let recorded = Viewport {
        origin_x,
        origin_y,
        width,
        height,
        ..*v
    };
    // Clip space's y points up and the target's down.
    (recorded, [sx, tx, sy, -ty].map(|word| word as f32))
}

/// The Vulkan rectangle of the pixels `[x, y]`, per axis `[first, end)`, which lie in Metal's
/// render area and so fit an `i32`.
fn rect([x, y]: [[u32; 2]; 2]) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: x[0] as i32,
            y: y[0] as i32,
        },
        extent: vk::Extent2D {
            width: x[1] - x[0],
            height: y[1] - y[0],
        },
    }
}

/// The pixels `v` covers in a render area of `extent`, per axis `[first, end)`: none for a
/// viewport of no width or height.
pub(crate) fn viewport_pixels(v: &Viewport, extent: [u32; 2]) -> [[u32; 2]; 2] {
    // The whole of it, as nearly every viewport is.
    let [width, height] = extent.map(f64::from);
    if [v.origin_x, v.origin_y, v.width, v.height] == [0.0, 0.0, width, height] {
        return extent.map(|size| [0, size]);
    }
    let empty = v.width == 0.0 || v.height == 0.0;
    let axis = |origin: f64, size: f64, limit: u32| {
        let (low, high) = match size < 0.0 {
            true => (origin + size, origin),
            false => (origin, origin + size),
        };
        let limit = f64::from(limit);
        let first = low.floor().clamp(0.0, limit) as u32;
        let end = high.ceil().clamp(0.0, limit) as u32;
        match empty {
            true => [first, first],
            false => [first, end.max(first)],
        }
    };
    [
        axis(v.origin_x, v.width, extent[0]),
        axis(v.origin_y, v.height, extent[1]),
    ]
}

/// Number of leading sRGB-encoded channels when `a` and `b` are 8-bit sRGB/UNORM twins with
/// identical channel layout; `None` for any other pair.
fn srgb_unorm_twin_channels(a: vk::Format, b: vk::Format) -> Option<usize> {
    use vk::Format as F;
    match (a, b) {
        (F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB)
        | (F::R8G8B8A8_SRGB, F::R8G8B8A8_UNORM)
        | (F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB)
        | (F::B8G8R8A8_SRGB, F::B8G8R8A8_UNORM)
        | (F::A8B8G8R8_UNORM_PACK32, F::A8B8G8R8_SRGB_PACK32)
        | (F::A8B8G8R8_SRGB_PACK32, F::A8B8G8R8_UNORM_PACK32) => Some(3),
        (F::R8G8_UNORM, F::R8G8_SRGB) | (F::R8G8_SRGB, F::R8G8_UNORM) => Some(2),
        (F::R8_UNORM, F::R8_SRGB) | (F::R8_SRGB, F::R8_UNORM) => Some(1),
        _ => None,
    }
}

/// Whether `vkCmdClearColorImage` with `color` on a shadow of `shadow_format` writes the exact
/// same bytes as clearing an attachment of `attachment_format` with `color`.
///
/// Same-format clears are always equivalent. For 8-bit sRGB/UNORM twins, Vulkan guarantees exact
/// bit-identical encoding at the clamped endpoints (`<= 0.0` -> `0x00`, `>= 1.0` -> `0xFF`) for
/// every sRGB-encoded channel while keeping alpha linear in both formats (rejecting `NaN` in
/// alpha on 4-channel twins). Intermediate values in `(0.0, 1.0)` and `NaN` stay on the copy path
/// to avoid driver-dependent 1-LSB rounding drift at quantization boundaries.
pub(crate) fn shadow_clear_equivalent(
    shadow_format: vk::Format,
    attachment_format: vk::Format,
    color: &vk::ClearColorValue,
) -> bool {
    if shadow_format == attachment_format {
        return true;
    }
    let Some(srgb_channels) = srgb_unorm_twin_channels(shadow_format, attachment_format) else {
        return false;
    };
    // SAFETY: `srgb_unorm_twin_channels` matches only 8-bit normalized float-cleared formats, for
    // which `pass::clear_color` initializes `color.float32`.
    let rgba = unsafe { color.float32 };
    rgba[..srgb_channels].iter().all(|&c| c <= 0.0 || c >= 1.0)
        && (srgb_channels < 3 || !rgba[3].is_nan())
}
