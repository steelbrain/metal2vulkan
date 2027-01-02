//! Textures: optimal images placed in the device's texture blocks ([`crate::places`]), each
//! written into set 1's texture arrays at the index the consumer names, in one home layout for its
//! life. An image the device requires an allocation of its own for, or one larger than a block, or
//! one the blocks' memory type does not serve, has memory of its own.
//!
//! A texture's image has the descriptor's usage plus transfer source and destination, since Metal
//! lets the CPU and blits reach any texture. Its home layout is the one its descriptors name, and
//! the image leaves it only inside a copy: general where a shader may write it, shader-read-only
//! where shaders only read it, the attachment layout where only render passes use it. A new image
//! moves from undefined to home in the upload of the next commit, ahead of every command buffer
//! committed after [`Device::new_texture`] returns, or ahead of its first copy; nothing
//! holds it until then, so a texture released first is freed at once. A heap texture placed over
//! another resource's bytes is the exception: its first use moves it, in the command stream
//! (`crate::alias`).
//!
//! A texture the runtime places (a new texture of [`Device::new_texture`] or
//! [`Device::new_texture_for_views`]) reads zero until written:
//! that upload clears every subresource of its image between the move from undefined and the
//! move home ([`Zero`]), on every device, its first texture in memory no resource used included.
//! Metal does not say what a new texture holds. The
//! runtime's choice is zero, as an Apple M3 Max answered for new Shared and Managed textures,
//! because programs read textures they never wrote, and the memory's last bytes would follow
//! process history.
//!
//! Shaders under the translator's identity domains read a texture through its view alone, so a
//! texture is made only where its view gives Metal's values: its format directly, or through the
//! view's component mapping. A storage element is written only where the device stores the format
//! through a storage image declared without a format.
//!
//! A texture of ASTC's 8-bit formats, of ETC2 or of EAC on a device that decodes none is held as its
//! blocks, which every copy moves, and an image the GPU unpacks them into, which shaders sample
//! ([`blocks`]).
//!
//! A drawable's texture ([`Device::new_drawable_texture`]) is over an image of the consumer's
//! swapchain, which the runtime never destroys. Its home layout is a texture's of its usage; it
//! moves there only once the consumer acquired it, either in the upload of the next commit as a
//! new texture's image does ([`Texture::drawable_acquired`], after waiting on the acquire's fence)
//! or in a command buffer's segment after a GPU wait on the acquire's binary semaphore
//! ([`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable)), from undefined
//! the first time and from the present layout after a present, which keeps its texels. The command
//! buffer that presents it moves it from home to the present layout at its end
//! ([`CommandBuffer::present_drawable`](crate::CommandBuffer::present_drawable)).

use crate::alias::{Homed, Moved, Placement};
use crate::arrays::{Owner, ResourceId, Sampled};
use crate::blit::{copied, written, TexturePlace};
use crate::buffer::{check_length, check_place, Buffer, BufferInner, BufferObject};
use crate::coherence::Point;
use crate::copy_out;
use crate::counters::{
    home_moves, Counters, Gauge, Metric, OverCause, OverCopyKind, Part, PlaneLayoutCause, Site,
};
use crate::device::{lock, Core, Device};
use crate::error::{
    AttachmentReadCause, AttachmentUsageCause, BufferTextureClass, ChromaPairsGap, ChromaPairsRule,
    Error, Gap, Limit, Refusal, RenderPassKind, StorageElementCase, TextureBacking,
    TextureBytesCause, TextureFormatCause, TextureViewKind, TiledSourceCause, TwoPlaneGap,
    YCbCrPlanesGap,
};
use crate::handed::Aliases;
use crate::hazard::{Access, HeapId};
use crate::host_bytes::HostBytes;
use crate::index_tables::{self, IndexTable};
use crate::last_used::take_idle;
use crate::made::Made;
use crate::memory::{self, Block, BlockId, MemoryClass, Own, Took};
use crate::over::{Reached, Span, TexelBox};
use crate::pass::moved;
use crate::places::{Fits, Place, IMAGE_UNIT};
use crate::program::{Lent, Lives, Program};
use crate::reaper::{Free, Job};
use crate::replaces::{Names, Replace};
use crate::rows_ahead::{Read, RowsAhead};
use crate::shadow::{self, Area};
use crate::staging::{self, Band};
use crate::submit::{Held, Moment};
use crate::surface::{OwnedImage, OwnedMemory};
use crate::tiled::Fill;
use crate::unordered::IMAGE_ACCESSES;
use crate::ImportHandle;
use ash::vk;
use metal2vulkan::device::FormatUsage;
use metal2vulkan::metal::format::{
    self as formats, bicubic_texels_word, ChromaSubsampling, ExtendedRange, FormatEmulation,
    WordAttachment, YCbCrMatrix, YCbCrRange, YCbCrReads,
};
use metal2vulkan::metal::resource_word::{HandleLevels, TexelSwizzle, TextureWord};
use metal2vulkan::metal::{
    PixelFormat, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
};
use metal2vulkan::pipeline::{
    ConvertedLayout, ConvertedPlanes, LevelTexels, PlaneStore, PrecisionNote, SampleAspect,
    StorageImageChoice, StorageImageClass,
};
use metal2vulkan::vk::ComponentMapping;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) mod blocks;
mod contents;

pub use contents::TextureContentsInfo;

use blocks::{Blocks, Unpacking, Unwritten};

/// `MTLStorageMode` of a texture. Shared, Managed, Private and Memoryless textures are all device
/// images; Shared and Managed differ from Private only in that [`Texture::replace_region`] and
/// [`Texture::get_bytes`] take them, and Memoryless from Private only in what Metal refuses of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageMode {
    /// `MTLStorageModeShared`.
    Shared,
    /// `MTLStorageModeManaged`.
    Managed,
    /// `MTLStorageModePrivate`.
    Private,
    /// `MTLStorageModeMemoryless`: a transient lazily allocated attachment where the device offers
    /// a `LAZILY_ALLOCATED` memory type and the descriptor qualifies
    /// ("Textures" in docs/runtime/TEXTURES.md and known gaps of textures), and otherwise a device
    /// image as a Private texture's. As an attachment it loads as its pass's load action says and
    /// is stored at every end of a rendering, as a `DontCare` store is, so its contents last the
    /// whole render encoder across the renderings the encoder ends and begins again inside it, as
    /// Metal keeps a memoryless attachment's contents for its encoder; a `Load` on a non-transient
    /// image reads what it last held, while a `Load` across encoders that switch from a transient
    /// image to its lazy non-transient fallback reads undefined contents as in Metal. A heap's is
    /// an image of its own as well ([`Device::new_heap_texture`]). Metal fails a command buffer
    /// that blits it, that draws or dispatches a function using a texture slot it is bound at,
    /// whose encoder uses it as a resource, or whose pass resolves into it
    /// ([`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource): the
    /// command records nothing, but for the pass, which runs), makes no view of it
    /// ([`Refusal::MemorylessView`]), and the CPU reaches it no more than a Private texture
    /// ([`Refusal::TextureBytesPrivate`]).
    Memoryless,
}

/// `MTLTextureDescriptor`: the fields the runtime reads.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureDescriptor {
    /// `textureType`. A `TextureBuffer` is made over a buffer alone ([`Buffer::new_texture`]).
    pub texture_type: TextureType,
    /// `pixelFormat`.
    pub pixel_format: PixelFormat,
    /// `width`, in texels.
    pub width: u32,
    /// `height`, in texels; 1 for a 1D texture.
    pub height: u32,
    /// `depth`, in texels; 1 for a texture that is not 3D.
    pub depth: u32,
    /// `mipmapLevelCount`.
    pub mipmap_level_count: u32,
    /// `sampleCount`.
    pub sample_count: u32,
    /// `arrayLength`: the slices of an array type (a cube array's cubes); 1 otherwise.
    pub array_length: u32,
    /// `usage`. `Unknown` (no bits) is taken as Metal takes it: shader read, shader write,
    /// render target and pixel-format view. The private bit `BlockWritesOnly` (`0x10000`), which
    /// the public header does not define, is taken as also `ShaderWrite`: a kernel's write to such
    /// a texture lands and Metal's validation passes it (an Apple M3 Max, macOS 27.0.1). The
    /// runtime keeps the field as given and answers no `usage` getter; Metal's texture reports its
    /// usage by three rules (measured on an Apple M3 Max under macOS 27.0.1): no bits report those
    /// four usages (`0x17`), bits that name no usage are dropped (`0x8` reports `0`), and
    /// `ShaderAtomic` is dropped (an `R32Uint` texture of `0x21` reports `0x1`).
    pub usage: TextureUsage,
    /// `storageMode`.
    pub storage_mode: StorageMode,
    /// `swizzle`: each channel's source as shaders read it.
    pub swizzle: TextureSwizzleChannels,
}

impl TextureDescriptor {
    /// `textureDescriptorWithPixelFormat:width:height:mipmapped:NO` of `texture_type`: depth,
    /// levels, samples and array length 1, usage `ShaderRead`, storage Shared, and each channel
    /// from itself, as Metal's defaults are.
    pub fn new(
        texture_type: TextureType,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
    ) -> TextureDescriptor {
        TextureDescriptor {
            texture_type,
            pixel_format,
            width,
            height,
            depth: 1,
            mipmap_level_count: 1,
            sample_count: 1,
            array_length: 1,
            usage: TextureUsage::SHADER_READ,
            storage_mode: StorageMode::Shared,
            swizzle: TextureSwizzleChannels::DEFAULT,
        }
    }
}

/// Where a texture's texels lie in the buffer it is over ([`Buffer::new_texture`]): the offset
/// of its first texel, and its rows and images apart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct BytesPlace {
    /// The first texel's byte in the buffer.
    pub(crate) offset: u64,
    /// The bytes from one row's start to the next's.
    pub(crate) bytes_per_row: u64,
    /// The bytes from one image's start to the next's. Read only where a region has more than
    /// one image.
    pub(crate) bytes_per_image: u64,
}

/// No Metal counterpart: a heap's memory, `len` bytes at `offset` in a block the consumer holds,
/// taken at the heap's creation; [`Device::new_heap_texture`] and
/// [`Device::new_heap_texture_for_views`] place textures in it (in a Private block) and
/// [`Device::new_heap_buffer`] buffers. The heap is the one at `offset` in `block`:
/// every resource placed in it takes one id in the compute encoders' hazard sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HeapRange {
    /// The block.
    pub block: BlockId,
    /// The heap's first byte in the block.
    pub offset: u64,
    /// The heap's bytes.
    pub len: u64,
}

/// `MTLSizeAndAlign`: the bytes a resource takes in a heap, and what its offset there is a
/// multiple of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SizeAndAlign {
    /// `size`.
    pub size: u64,
    /// `align`, a power of two.
    pub align: u64,
}

/// `MTLRegion`: an origin and a size in texels, `[x, y, z]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Region {
    /// The first texel.
    pub origin: [u32; 3],
    /// The texels on each axis.
    pub size: [u32; 3],
}

/// `MTLTexture`: an optimal-tiling `VkImage` in device-local memory, its views, and the elements of
/// set 1 at its index. The image is placed in a Private block the device takes from its pool; it
/// has an allocation of its own only where the device requires one for it
/// (`requiresDedicatedAllocation`), where it is larger than a block, or where the blocks' memory
/// type does not serve it.
///
/// A cheap handle: clones share one texture. A handle holds the texture and the device; what a
/// command buffer keeps of it is the texture alone, which holds no handle of the device. Once its
/// last handle is gone, and with it the last command buffer that used it, its elements of set 1
/// read null again and its index is free; the reaper frees its image once the last upload that
/// moves or copies it has retired too.
#[derive(Clone)]
pub struct Texture {
    inner: Arc<TextureInner>,
    device: Device,
}

/// The texture itself: what a handle, a command buffer that uses it and a view of it hold.
pub(crate) struct TextureInner {
    /// The list that keeps it (`crate::kept`).
    kept_by: crate::kept::KeptBy,
    core: Arc<Core>,
    /// Whose it is: that of the handle it was made through, a view's its maker's (`crate::program`).
    program: Arc<Program>,
    descriptor: TextureDescriptor,
    /// What holds its texels: its image, or a texture buffer's view of its buffer's bytes.
    body: Body,
    /// The format of its views: the texture's own, its image's but where it renders through its
    /// word (whose image is of the word's format, `Plan::image_format`), or a view's own.
    format: vk::Format,
    /// Its views' format reads as storage without a format ([`Plan`]'s `storage_reads`).
    storage_reads: bool,
    /// Its storage alias, for a texture made for shader writes whose own format the device does
    /// not store ([`Plan`]'s `alias`), or a 4:4:4 one held as its two planes, whose write stores
    /// into both ([`planes_alias`]): a function writes it only through a slot of a variant that
    /// declares the alias there ([`TextureObject::alias`]).
    alias: Option<StorageAlias>,
    /// How a function reads it as storage, where its own views' format is not read so without a
    /// format ([`Plan`]'s `read_form`): at a slot of a variant that declares the form there
    /// ([`TextureObject::read_form`]).
    read_form: Option<StorageAlias>,
    /// The usage its views take where their format is not the image's, or the image is extended
    /// for its views' storage ([`Plan`]'s `extended`) (`VkImageViewUsageCreateInfo`): the image's
    /// that the format's features hold. `None` where its views take the image's.
    views_usage: Option<vk::ImageUsageFlags>,
    /// The word its attachment views are of ([`Plan`]'s `attachment_word`), whose format its
    /// image is of or lists; `None` where they are of its own format.
    attachment_word: Option<WordAttachment>,
    /// How bytes move between the image and the CPU or another image; `None` where no copy is
    /// built.
    unit: Option<CopyUnit>,
    /// Its index of the [`IndexClass::Texture`](crate::IndexClass::Texture) class and its owner
    /// word there; `None` for a texture no shader reaches.
    index: Option<(u32, Owner)>,
    word: u32,
    /// Its resource id in the encoders' hazard sets.
    id: u32,
    /// The heap it was placed in ([`Device::new_heap_texture`]), whose id its uses take in the
    /// compute encoders' hazard sets; a view's is its parent's.
    heap: Option<Arc<HeapId>>,
    /// Its image's bytes in its heap, where it was placed in one, which the placements whose
    /// bytes meet them link (`crate::alias`); a view's is its parent's.
    place: Option<Arc<Placement>>,
    /// The bytes the host reaches in a buffer: a texture over a buffer's.
    named: Option<Named>,
    /// Of a tiled texture made before its bytes were at hand ([`Device::new_tiled_texture`]),
    /// shared by its views: the bytes its next fill takes. `None` for any other texture.
    fed: Option<Arc<Fed>>,
    /// A view's parent and place in the image ([`Texture::new_texture_view`]); `None` for a
    /// texture with an image of its own.
    view: Option<View>,
    /// How the image holds the pixel format, which a pass's clear value follows.
    emulation: FormatEmulation,
    /// The layout its sampled element names, where it has one though its usage has no `ShaderRead`
    /// ([`unasked`], `crate::away`): a function that samples or reads it reads its texels, as plain
    /// Metal's does. `None` where its usage has it, and where the element is null.
    unasked: Option<vk::ImageLayout>,
    /// Whether an encoder declared a read of it, where shaders are not made to read it
    /// ([`TextureInner::note_declared_read`]).
    declared: AtomicBool,
    /// The programs that took a handle of it beside its own ([`Texture::in_program`]), one for each:
    /// those gone leave it as the next takes one.
    lent: Mutex<Vec<Lent>>,
    /// The image views render passes rendered into, one for each level, first layer and layer
    /// count of the image a pass rendered into (`Texture::attachment`), kept until the texture is
    /// gone or, past [`attachment_bound`], evicted while idle ([`AttachmentViews`]).
    attachments: AttachmentViews,
    /// Its view of its image's shadow, where a draw may read an attachment through it on a device
    /// without the attachment feedback loop (`crate::shadow`): the sampled view's own type,
    /// mapping and range, and the view once a draw read through it, which its second element
    /// names.
    shadow: Option<ShadowView>,
    /// Its run of set 1's level elements ([`TextureObject::hold_levels`]), once a dispatch or a
    /// draw bound it to a slot written or read at a level other than the constant 0, and given
    /// back with it.
    levels: Made<LevelRun>,
    /// Of an `RG32Uint` texture made for atomics, its run of level elements that holds the 64-bit
    /// view of each of its levels, once a dispatch or a draw bound it to a slot whose `ulong`
    /// texels a texture atomic updates, or may reach it through a handle there; given back with it.
    words: Made<LevelRun>,
    /// Its run of the views its `read_form` names, of another format than its own, once a
    /// dispatch or a draw bound it to a slot read as storage, and given back with it.
    read_levels: Made<LevelRun>,
    /// Whether its index's element of set 2 is its second plane, a texture of a format Metal holds
    /// in two planes, which only the functions the runtime lowers for it read
    /// ([`TextureObject::two_plane`], [`Lives::TwoPlane`]).
    two_plane: bool,
    /// Whether the device converts a clear of its pixel format, a view's own
    /// (`metal::format::clear_converted`), decided at its making: a render pass's `Clear` of it
    /// carries [`PrecisionNote::DeviceColorConversion`]
    /// ([`RenderPassDescriptor::precision_notes`](crate::RenderPassDescriptor::precision_notes)).
    clear_converted: bool,
    /// What a texture over a surface's two planes holds beside its own image
    /// ([`Buffer::new_ycbcr_texture`]); `None` for any other texture.
    planes: Option<Box<Planes>>,
    /// Its rows ([`TexelRows`]): a texture over a buffer in an image of its own whose pitch the
    /// device's linear image does not take, which a kernel may read, write and size as rows of
    /// its buffer; `None` for any other texture, and for a view.
    rows: Option<TexelRows>,
    /// Lazy non-transient fallback state for a standalone transient `Memoryless` colour target
    /// whose index's second element an attachment read past the colours the device reads in place
    /// (`floor::Capabilities::in_place_colors`) or without `own_inputs` may need
    /// (`Pass::floats`).
    transient_fetch: Option<TransientFetch>,
    /// The image its passes take the draws' stencil outputs in, on a device without stencil export
    /// ([`Texture::stencil_values`]), made at the first such draw.
    stencil_values: Mutex<Option<Arc<TextureInner>>>,
    /// A function's sampled image reads it as itself, through its resource ID alone, and binding it
    /// asks nothing of a draw beside that ([`reads_plain`](Self::reads_plain)), decided at its
    /// making: another such texture in its place at a slot a function only reads changes the slot's
    /// eight bytes and nothing else (`crate::render_encoder`).
    plain: bool,
    /// It would be [`plain`](Self::plain) but that it lies over a buffer, in place or in an image of
    /// its own: a draw that samples it asks its ID, and what the bytes under it ask
    /// (`crate::over`).
    plain_over: bool,
    /// Its view as unsigned integers of a texel's bytes, of a multisample colour texture, and the
    /// fetch tail's element that names it: made at the first copy that reads its samples through
    /// it ([`TextureObject::units_element`]), and freed with the texture.
    units: PlacedView,
    /// Its view through which the runtime's own draw reads the samples a pass resolves, of a
    /// format whose codes no device averages ([`drawn_resolve`]), and the fetch tail's element that
    /// names it: made at the first such pass ([`TextureObject::resolved_element`]), and freed with
    /// the texture.
    resolved: PlacedView,
    /// Its views of the levels and slices a pass renders past its first, through which draws read
    /// them as attachments ([`PartFetches`]).
    parts: PartFetches,
    /// Its view of the stencil beside its depth, made and named by its index's second element at the
    /// first copy that reads its samples' stencil ([`TextureObject::stencil_element`]), and freed
    /// with the texture. A depth or stencil image takes no attachment reads, so nothing else names
    /// that element.
    stencil: Made<vk::ImageView>,
}

/// Lazy non-transient fallback state held on a transient `Memoryless` colour target (`Parent`) and
/// its lazily created non-transient fallback (`Fallback`), which borrows the parent's
/// `(index, owner)` for its second element in set 1.
enum TransientFetch {
    Parent(Made<Arc<TextureInner>>),
    Fallback((u32, Owner)),
}

impl TextureInner {
    /// The index and owner whose second element attachment reads use: a transient fallback's
    /// parent's, else the texture's own.
    fn fetch_index(&self) -> Option<(u32, Owner)> {
        match &self.transient_fetch {
            Some(TransientFetch::Fallback(at)) => Some(*at),
            _ => self.index,
        }
    }
}

/// What a texture over a surface's two planes ([`Buffer::new_ycbcr_texture`]) holds beside its
/// own image, which lies over the first plane: its second plane, a texture over the same buffer
/// that no index of its own reaches, whose view is the texture's element of set 2's second-plane
/// array. That plane is a two-plane YCbCr texture's chroma plane, or the alpha plane of a texture
/// of a format with a second plane of its own (`metal::format::second_plane`), which a pass
/// renders as an attachment of its own ([`TextureInner::alpha_plane`]). The command buffers that
/// use the texture hold it, and so hold the plane until they complete: the plane's texture alone,
/// as they hold every texture, with no handle of the device.
struct Planes {
    plane: Arc<TextureInner>,
    /// An alpha plane's view that is the texture's element of set 2, read with its byte in every
    /// lane (the mapping `metal::format::second_plane` names), where shaders read the texture;
    /// `None` for one they do not read, which has no element there, and for a chroma plane, whose
    /// element is its own sampled view (`Device::texture_answered` names the element's readers).
    /// It goes before the plane's image.
    element: Option<vk::ImageView>,
    /// An alpha plane's element for a draw that reads the texture as its own attachment
    /// (`PushField::FetchedPlane`) through the attachment feedback loop; `None` for a chroma
    /// plane.
    fetch: Option<PlaneFetch>,
    /// A two-plane RGB or converted texture's image of floats, where a pass may render the
    /// texture (its `RenderTarget` usage, or Metal's unknown usage): `None` for any other texture.
    floats: Option<Floats>,
    /// A converted texture's layout, range and matrix, where a pass may render it: what its store
    /// kernel and its load draw convert by (`metal2vulkan::pipeline::OwnKernel::YCbCrStore`,
    /// `YCbCrDraw::LoadConverted`). `None` for any other texture.
    converted: Option<ConvertedPlanes>,
    /// A run of set 1's level elements that holds the two planes' storage views, which a converted
    /// texture's store, and a function's write of a 4:4:4 texture, write through: taken at the
    /// first pass that stores it, or the first dispatch or draw that binds it to a slot it writes,
    /// and kept for its life ([`TextureInner::planes_run`]).
    store_run: Made<LevelRun>,
    /// A converted texture of unknown usage whose planes take no store, as the device's linear
    /// tiling of a plane's format lacks what the store's storage view asks of it
    /// ([`linear_stores`]): its planes are made without storage, and a pass into it is refused
    /// (`YCbCrPlanesGap::LinearStorage`). `false` for any other texture.
    unstored: bool,
}

/// The element of set 2 past its textures ([`PLANE_FETCHES`](crate::floor::PLANE_FETCHES)) through
/// which a draw reads the alpha plane over a surface's bytes of its own attachment, taken at the
/// first draw that does and kept for the texture's life: a view of the plane in the attachment
/// feedback layout, which the draw's pass moves it to, as it moves the colour plane's image. The
/// texture's own element there names the plane's home, the general layout, in which the host
/// reaches a linear image's bytes.
struct PlaneFetch {
    /// The mapping of the plane's byte (`metal::format::second_plane`).
    components: vk::ComponentMapping,
    placed: PlacedView,
}

/// A view at an element of a descriptor set, made and placed by the first draw that reads it and
/// kept for its texture's life: the element, then the view. No array gives its element 0 out this
/// way.
type PlacedView = Made<(u32, vk::ImageView)>;

/// The element of `placed`: where none is taken yet, `place`'s of the view `make` makes. `None`
/// where `place` finds none free, the view then destroyed.
///
/// Err: `make`'s and `place`'s.
///
/// # Safety
///
/// The view `make` gives is `core`'s and nothing else's, and where `place` gives no element, no
/// work reads it.
unsafe fn ensure_placed(
    placed: &PlacedView,
    core: &Core,
    make: impl FnOnce() -> Result<vk::ImageView, Error>,
    place: impl FnOnce(vk::ImageView) -> Result<Option<u32>, Error>,
) -> Result<Option<u32>, Error> {
    let made = placed.ensure(|| {
        let view = make().map_err(Some)?;
        match place(view) {
            Ok(Some(element)) => Ok((element, view)),
            unplaced => {
                // SAFETY: the caller's contract.
                unsafe { core.device.destroy_image_view(view, None) };
                Err(unplaced.err())
            }
        }
    });
    match made {
        Ok(&(element, _)) => Ok(Some(element)),
        Err(None) => Ok(None),
        Err(Some(error)) => Err(error),
    }
}

/// How a view of the runtime's own in the fetch tail reads its image.
#[derive(Clone, Copy)]
pub(crate) struct ViewedAs {
    components: vk::ComponentMapping,
    /// The layout work reads the image in; `None` for its home.
    layout: Option<vk::ImageLayout>,
}

impl ViewedAs {
    /// The channels as the format has them, the image at home.
    const HOME: ViewedAs = ViewedAs {
        components: vk::ComponentMapping {
            r: vk::ComponentSwizzle::IDENTITY,
            g: vk::ComponentSwizzle::IDENTITY,
            b: vk::ComponentSwizzle::IDENTITY,
            a: vk::ComponentSwizzle::IDENTITY,
        },
        layout: None,
    };
}

/// The layout the runtime's own draws read an image of home `home` in
/// ([`TextureObject::resolved_element`], [`TextureObject::levels_element`]): the general one stays.
pub(crate) fn resolved_in(home: vk::ImageLayout) -> vk::ImageLayout {
    match home {
        vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
        _ => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    }
}

impl PlaneFetch {
    /// The element, taken where none is yet, of `plane`; `None` where the plane's image did not
    /// take the feedback usage or every element is taken.
    ///
    /// Err: [`Error::Vulkan`] where the view or set 2 cannot be made.
    fn ensure(&self, plane: &TextureInner) -> Result<Option<u32>, Error> {
        if let Some(&(element, _)) = self.placed.get() {
            return Ok(Some(element));
        }
        let (core, image) = (&plane.core, plane.imaged());
        if !image.looped() || !image.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return Ok(None);
        }
        let make = || {
            let usage = sampled_view_usage(image.usage, None, self.components);
            // SAFETY: the plane's image is bound, of its format, of one level and layer, with the
            // sampled usage.
            unsafe {
                let (ty, color) = (vk::ImageViewType::TYPE_2D, vk::ImageAspectFlags::COLOR);
                image_view(
                    core,
                    image.image,
                    ty,
                    image.format,
                    self.components,
                    whole(color),
                    usage,
                )
            }
        };
        let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        // SAFETY: `make`'s view is the device's, and each draw that reads the element moves the
        // plane to the feedback layout first (`crate::render_encoder`).
        let place = |view| unsafe {
            (core.arrays).place_plane_fetch(&core.device, &core.counters, (view, looped))
        };
        // SAFETY: the view is made for the element alone, so no work reads it before it is placed.
        unsafe { ensure_placed(&self.placed, core, make, place) }
    }
}

/// The formats held as their planes that render through a half-float image: the 8-bit RGB
/// formats, whose store draws the planes as attachments, and the converted formats, whose store
/// kernel writes them as storage images (`metal2vulkan::pipeline::ConvertedLayout`).
pub(crate) fn renders_planes(pf: PixelFormat) -> bool {
    matches!(pf, PixelFormat::RGB84442P | PixelFormat::RGB84202P)
        || ConvertedLayout::of(pf).is_some()
}

/// Whether the device's linear tiling of each of a converted texture's plane formats `planes`
/// keeps what an image's storage usage asks of it beside its copies and sampling, of what its
/// optimal tiling has ([`kept_features`]): the storage image, and its reads and writes without a
/// format, the test [`linear_keeps`] takes of a plane made for the store, of its storage alone. One
/// format query per plane at most. Where this fails for a texture of unknown usage, its planes
/// omit storage so they can still be sampled in place ([`Planes`]'s `unstored`).
fn linear_stores(core: &Core, planes: [PixelFormat; 2]) -> bool {
    let storage = vk::ImageUsageFlags::STORAGE;
    planes.into_iter().all(|pf| {
        let Some(format) = formats::direct_format(pf).map(vk::Format::from) else {
            return false;
        };
        let (linear, optimal) = core.format_features(format);
        let asked =
            kept_features(format, storage) & !kept_features(format, vk::ImageUsageFlags::empty());
        linear.contains(optimal & asked)
    })
}

/// A two-plane RGB texture's image of floats ([`Planes`]'s `floats`), which a pass renders in the
/// texture's place ([`Texture::ycbcr_floats`]): an `RGBA16Float` texture of the runtime's, 8 bytes
/// a texel, made at the first pass that renders the texture and kept for its life, whose sampled
/// view is the texture's second element of set 1, `element`.
struct Floats {
    /// The texture's second element: its index plus `TEXTURES`.
    element: u32,
    /// The image's texture alone, which holds no handle of the device, once a pass made it.
    made: Made<Arc<TextureInner>>,
}

impl Drop for Planes {
    fn drop(&mut self) {
        let core = &self.plane.core;
        if let Some(element) = self.element {
            (core.pool).release(core, Free::SideView(element));
        }
        let fetched = (self.fetch.as_mut()).and_then(|fetch| fetch.placed.take());
        if let Some((element, view)) = fetched {
            (core.pool).release(core, Free::PlaneFetched(element, view));
        }
        let made = (self.floats.as_ref())
            .and_then(|floats| (floats.made.get()).map(|texture| texture.imaged().bytes));
        if let Some(bytes) = made {
            core.counters.fall(Gauge::YCbCrFloatImages);
            core.counters.fall_by(Gauge::YCbCrFloatImageBytes, bytes);
        }
    }
}

/// What a texture made over the first plane of a surface's two planes answers in place of its
/// own ([`Buffer::new_ycbcr_texture`]): the texture's descriptor and, where it is not the made
/// texture's own, its word; and its second plane.
struct Answered {
    descriptor: TextureDescriptor,
    word: Option<u32>,
    /// The form of a function's write into both planes ([`planes_alias`]).
    alias: Option<StorageAlias>,
    planes: Box<Planes>,
}

/// A texture's run of set 1's level elements ([`TextureInner`]'s `levels`): its first element,
/// and the single-level storage views made for its elements, one of each of the texture's levels
/// in order, from its second level where its first element holds the texture's own storage view
/// ([`TextureInner::storage_view`]), which goes with its image or its [`Views`]; none where the
/// texture has no storage element, whose run stays null, and none for the run of a texture held as
/// its planes, whose elements hold the planes' own storage views ([`TextureInner::planes_run`]),
/// which go with their images.
pub(crate) struct LevelRun {
    first: u32,
    /// The levels it was taken for (`Arrays::place_levels`).
    levels: u32,
    views: Vec<vk::ImageView>,
    /// Of a texture written through its storage alias, whether its storage element names the
    /// first of the views ([`TextureObject::stores_by_handle`]).
    stored: Made<()>,
    /// Whether the textures' level table names the run ([`TextureObject::name_levels`]).
    named: Made<()>,
}

/// Which views of a texture's levels a run of set 1's level elements holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LevelViews {
    /// The storage views of its levels, its storage alias's where it has one.
    Own = 0,
    /// The 64-bit views (`R64_UINT`) of an `RG32Uint` texture made for atomics ([`WORD_TEXELS`]),
    /// each texel its `ulong`, the red channel's 32 bits low, through which every access of a slot
    /// or a handle goes in a function that updates its texels by a texture atomic.
    Words = 1,
}

impl LevelViews {
    /// Those of `bits`, bit `i` the views `i`.
    pub(crate) fn of(bits: u8) -> impl Iterator<Item = LevelViews> {
        [LevelViews::Own, LevelViews::Words]
            .into_iter()
            .filter(move |&views| bits & 1 << views as u8 != 0)
    }

    /// The table that names a texture's run of them to a function that reaches it through a handle.
    pub(crate) fn table(self) -> IndexTable {
        match self {
            LevelViews::Own => IndexTable::HandleLevels,
            LevelViews::Words => IndexTable::HandleWords,
        }
    }
}

/// The format through which a texture atomic updates an `RG32Uint` texel as one 64-bit word
/// (`shaderImageInt64Atomics`), of the same compatibility class: the image of a texture made for
/// atomics lists it for its views ([`word_views`]).
const WORD_TEXELS: vk::Format = vk::Format::R64_UINT;

/// What holds a texture's texels ([`TextureInner`]'s `body`).
enum Body {
    /// An image: the texture's own, or a view's parent's.
    Image(Arc<Image>),
    /// A texture buffer's buffer view of its buffer's bytes ([`Buffer::new_texture`]).
    Texels(Texels),
}

/// A texture buffer's one buffer view of its buffer's bytes, of the texel-buffer usages the
/// buffer has, so it is the element of each texel-buffer array the texture takes at its index:
/// the uniform one where shaders read it, the storage one where they write it. The reaper frees
/// it once the texture is gone and its elements are null.
struct Texels {
    view: vk::BufferView,
    /// Whether the uniform element and the storage element hold the view.
    elements: [bool; 2],
    /// The format's storage texel buffers are written through an image declared without a
    /// format ([`TexelForm`]'s `writes`).
    writes: bool,
    /// It holds its texels as words ([`TexelForm`]'s `words`), counted live
    /// ([`Gauges::word_texture_buffers`](crate::Gauges::word_texture_buffers)).
    words: bool,
}

/// A texture over a buffer in an image of its own for its pitch ([`OverCause::Pitch`], or
/// [`PlaneLayoutCause::Refused`] or [`PlaneLayoutCause::Misread`] of an explicit layout), which a
/// kernel's content lowered for texture rows (`LoweringInputs::texture_rows`) reads, writes and
/// sizes as rows of the bytes shaders reach of its buffer, where a dispatch takes them for the
/// texture's slot (`crate::encoder`), with no copy: its texel-buffer view of those bytes, from its
/// first texel to its last, which its index's texel-buffer elements hold, and the word such a
/// slot's push carries. Made with the texture where its shape, format and place take it
/// ([`TexelRows::of`]); the reaper frees the view once the texture is gone and its elements are
/// null.
pub(crate) struct TexelRows {
    view: vk::BufferView,
    /// The word a slot that takes the rows pushes (`PushField::TextureRows`): the pitch in texels,
    /// then the width and the height (`width | height << 16`).
    pub(crate) word: [u32; 2],
    /// Whether its index's uniform and storage texel-buffer elements hold the view: the uniform
    /// where shaders read the texture, the storage where they write it.
    elements: [bool; 2],
    /// The format's storage texel buffers are written and read without a format ([`TexelForm`]'s
    /// `writes` and `reads`), as a `write` or `read_write` slot's rows are.
    storage: [bool; 2],
    /// The memory shaders reach of the buffer is device-local, or the device's memory is unified:
    /// any use there takes the rows; elsewhere a write alone does.
    local: bool,
    /// The buffer has a device copy (a Managed buffer's), whose textures in images of their own
    /// take their copies in only at Metal's Managed events (`crate::over::ManagedOvers`): a write
    /// there keeps the image, which a later command of its command buffer may read.
    managed: bool,
    /// Its bytes in the memory the copies over buffers track (`crate::over`): the texture's copy's
    /// ([`OverCopy`]'s `memory`).
    pub(crate) span: Span,
}

/// The view of `range` bytes of texels of `format` from the byte `at` of a buffer.
///
/// # Safety
///
/// The buffer is `core`'s, of both texel-buffer usages, whose features `format` holds; the range
/// lies in it at the alignment both usages take, with no more texels than
/// `maxTexelBufferElements`.
unsafe fn texel_view(
    core: &Core,
    format: vk::Format,
    (buffer, at): (vk::Buffer, u64),
    range: u64,
) -> Result<vk::BufferView, Error> {
    let info = vk::BufferViewCreateInfo::default()
        .buffer(buffer)
        .format(format)
        .offset(at)
        .range(range);
    // SAFETY: the caller's.
    unsafe { core.device.create_buffer_view(&info, None) }
        .map_err(Error::vulkan("vkCreateBufferView"))
}

/// `view` for each of an index's uniform and storage texel-buffer elements that holds it, else
/// null.
fn texel_elements(view: vk::BufferView, elements: [bool; 2]) -> [vk::BufferView; 2] {
    elements.map(|held| match held {
        true => view,
        false => vk::BufferView::null(),
    })
}

impl TexelRows {
    /// The rows of a texture of `d` made over `named` in an image of its own, of `usage`, which
    /// shaders reach at an index: where its copy's cause is its pitch ([`OverCause::Pitch`], or
    /// [`PlaneLayoutCause::Refused`] or [`PlaneLayoutCause::Misread`]); it is a 2D texture of
    /// one level, slice and sample, read through no swizzle; its format and usage make a texture
    /// buffer of the format's own view (`metal::format::texel_buffer_form`); its pitch is whole
    /// texels, its width and height each fit 16 bits and its texels from the first to the last no more than
    /// `maxTexelBufferElements`; and its first texel in the memory shaders reach lies at the
    /// texel-buffer offset alignment, its last within that memory. `None` for any other: its
    /// uses keep the copy.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn of(
        core: &Core,
        d: &TextureDescriptor,
        usage: TextureUsage,
        named: &Named,
    ) -> Result<Option<TexelRows>, Error> {
        let pitched = matches!(
            named.form,
            Form::Copied(
                OverCause::Pitch
                    | OverCause::PlaneLayout(PlaneLayoutCause::Refused | PlaneLayoutCause::Misread)
            )
        );
        let plain = d.texture_type == TextureType::Type2D
            && d.mipmap_level_count == 1
            && d.array_length == 1
            && d.depth == 1
            && d.sample_count == 1
            && d.swizzle == TextureSwizzleChannels::DEFAULT;
        let elements = [
            usage.contains(TextureUsage::SHADER_READ),
            usage.contains(TextureUsage::SHADER_WRITE),
        ];
        if !pitched || !plain || elements == [false; 2] {
            return Ok(None);
        }
        let profile = core.translator.profile();
        let Some(formats::TexelBufferForm::View(format)) =
            formats::texel_buffer_form(d.pixel_format, usage, profile)
        else {
            return Ok(None);
        };
        let Some(block) = format.block() else {
            return Ok(None);
        };
        let texel = u64::from(block.size);
        let place = named.place;
        let (width, height) = (u64::from(d.width), u64::from(d.height));
        let fits = d.width <= 0xFFFF && d.height <= 0xFFFF;
        if !fits || texel == 0 || !place.bytes_per_row.is_multiple_of(texel) {
            return Ok(None);
        }
        let pitch = place.bytes_per_row / texel;
        let texels = (height - 1) * pitch + width;
        let Ok(pitch) = u32::try_from(pitch) else {
            return Ok(None);
        };
        let range = texels * texel;
        let buffer = &named.buffer;
        let (of, base) = buffer.device_range();
        let at = base + place.offset;
        let fits = texels <= u64::from(core.texels.max_elements)
            && at.is_multiple_of(core.texels.alignment(texel))
            && (place.offset.checked_add(range)).is_some_and(|end| end <= buffer.device_tail());
        if !fits {
            return Ok(None);
        }
        let (block, copy) = buffer.held();
        let memory = copy.map_or(&block.memory, |copy| copy.memory());
        let local = core.unified_memory() || memory.device_local();
        let supports = |use_| profile.supports_format(format, use_);
        let storage = [
            supports(FormatUsage::StorageTexelBufferWriteWithoutFormat),
            supports(FormatUsage::StorageTexelBufferReadWithoutFormat),
        ];
        // SAFETY: the buffer is the device's, of both texel-buffer usages, and the format the
        // view of a texture buffer of its usage takes (`texel_form`), whose buffer features it
        // holds; the range lies in the memory shaders reach, at the alignment both usages take,
        // its texels no more than `maxTexelBufferElements`.
        let view = unsafe { texel_view(core, format.into(), (of, at), range) }?;
        core.counters.rise(Gauge::RowsViews);
        let whole = buffer.span();
        Ok(Some(TexelRows {
            view,
            word: [pitch, d.width | d.height << 16],
            elements,
            storage,
            local,
            managed: copy.is_some(),
            span: Span {
                block: whole.block,
                start: whole.start + place.offset,
                end: whole.start + place.offset + range,
            },
        }))
    }

    /// Its index's texel-buffer elements: the view where it holds one, else null.
    fn views(&self) -> [vk::BufferView; 2] {
        texel_elements(self.view, self.elements)
    }

    /// Whether a slot of a kernel that takes texture rows, `storage` where the function declares
    /// it `access::write` or `access::read_write` (which reaches the storage element, else the
    /// uniform one), may take them for a use of `access` there: its element is held, the
    /// format's storage texel buffer writes and reads without a format as the slot does, and
    /// the memory takes the use, any where it is local, a write alone elsewhere; a write over a
    /// buffer with a device copy keeps the image.
    pub(crate) fn takes(&self, access: Access, storage: bool) -> bool {
        let (reads, writes) = (access.reads(), access.writes());
        let element = match storage {
            true => self.elements[1] && (!writes || self.storage[0]) && (!reads || self.storage[1]),
            false => self.elements[0] && !writes,
        };
        element && (self.local || !reads) && !(self.managed && writes)
    }
}

/// A texture's view of its image's shadow (`TextureInner::shadow`).
struct ShadowView {
    view_type: vk::ImageViewType,
    components: vk::ComponentMapping,
    range: vk::ImageSubresourceRange,
    /// Made at the first draw that reads through it, and freed with the texture.
    view: Made<vk::ImageView>,
    /// The view of the image itself in the general layout, for a draw that samples it beside the
    /// level and layers its pass renders ([`TextureObject::element_beside`]).
    beside: PlacedView,
    fetch: Option<UnswizzledFetch>,
}

impl ShadowView {
    /// The view of `image`'s shadow a texture of `plan` and `index` takes, of `view_type` and
    /// `range` (the sampled view's): where its image has a shadow, the texture is read and shaders
    /// reach it.
    fn of(
        image: &Image,
        plan: &Plan,
        index: Option<u32>,
        view_type: vk::ImageViewType,
        range: impl FnOnce(vk::ImageAspectFlags) -> vk::ImageSubresourceRange,
    ) -> Option<ShadowView> {
        let (components, aspect) = plan.sampled?;
        let components = vk::ComponentMapping::from(components);
        index?;
        let can_read = image.attachment_reads && (image.looped() || image.shadowing.is_some());
        let ms_red_changed = !matches!(
            components.r,
            vk::ComponentSwizzle::IDENTITY | vk::ComponentSwizzle::R
        );
        let ms_sample_copy = ms_red_changed
            && plan.samples != vk::SampleCountFlags::TYPE_1
            && plan.aspects != vk::ImageAspectFlags::COLOR
            && image.usage.contains(vk::ImageUsageFlags::SAMPLED);
        let fetch =
            (plan.swizzled_sampled() && (can_read || ms_sample_copy)).then(|| UnswizzledFetch {
                natural: plan.natural.into(),
                placed: PlacedView::default(),
            });
        // A depth or stencil image is read beside the level its pass writes from the image itself,
        // in the general layout, which its own element names where that is its home.
        let beside = plan.aspects != vk::ImageAspectFlags::COLOR
            && image.home != vk::ImageLayout::GENERAL
            && (image.usage).contains(
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            );
        (image.shadowing.is_some() || fetch.is_some() || beside).then(|| ShadowView {
            view_type,
            components,
            range: range(aspect),
            view: Made::default(),
            beside: PlacedView::default(),
            fetch,
        })
    }
}

/// Lazy unswizzled view and [`FETCH_ELEMENTS`](crate::floor::FETCH_ELEMENTS) slot for swizzled `[[color(n)]]` fetches.
struct UnswizzledFetch {
    natural: vk::ComponentMapping,
    placed: PlacedView,
}

impl UnswizzledFetch {
    /// The fetch tail's element holding this texture's view in its natural components, made and
    /// placed at the first ask: of the image itself where it is read in place (the feedback loop,
    /// or a texture with no attachment reads), else of its shadow. `None` where the device has no
    /// fetch tail, the image or shadow has no sampled usage, or the tail is full.
    ///
    /// Err: [`Error::Vulkan`] where the shadow or the view cannot be made; [`Error::Quiesced`].
    fn ensure(&self, at: &ShadowView, inner: &TextureInner) -> Result<Option<u32>, Error> {
        if let Some(&(element, _)) = self.placed.get() {
            return Ok(Some(element));
        }
        let (core, img) = (&inner.core, inner.imaged());
        if core.arrays.fetch_elements == 0 {
            return Ok(None);
        }
        let home = core.home(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let target = match img.attachment_reads {
            true if img.looped() => Some((
                img.image,
                img.usage,
                vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
            )),
            true => img.shadow()?.map(|(s, su)| (s, su, home)),
            false => Some((img.image, img.usage, img.home)),
        };
        let Some((vk_img, usage, layout)) =
            target.filter(|(_, u, _)| u.contains(vk::ImageUsageFlags::SAMPLED))
        else {
            return Ok(None);
        };
        let make = || {
            let role =
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
            let vu = sampled_view_usage(usage, inner.views_usage.map(|u| u & role), self.natural);
            // SAFETY: `vk_img` is live and bound with `usage` holding `SAMPLED` and `at.range`.
            unsafe {
                let (ty, fmt, nat, rng) = (at.view_type, inner.format, self.natural, at.range);
                image_view(core, vk_img, ty, fmt, nat, rng, vu)
            }
        };
        // SAFETY: `make`'s view is live and of `core.device`; `layout` is the layout the image (or
        // its shadow) is in whenever a draw reads the element.
        let place = |view| Ok(unsafe { core.arrays.place_fetched(&core.device, (view, layout)) });
        // SAFETY: the view is made for the element alone, so no work reads it before it is placed.
        unsafe { ensure_placed(&self.placed, core, make, place) }
    }
}

/// A texture's views of one level and the layers a pass renders of its image, through which a draw's
/// `[[color(n)]]` reads its attachment through the feedback loop where the pass renders another level
/// or first slice than the texture's first, or a cube's faces, whose own view Vulkan fetches no texel
/// of; of a 3D texture, of the level. Each is made at the first draw that reads through it, in the format's natural components,
/// takes an element of the fetch tail ([`FETCH_ELEMENTS`](crate::floor::FETCH_ELEMENTS)), which
/// bounds them, and goes with the texture.
struct PartFetches {
    natural: vk::ComponentMapping,
    placed: Mutex<Vec<PartFetch>>,
}

/// One of [`PartFetches`]: its element, and its view of the `layers` layers from `layer` of `level`.
struct PartFetch {
    /// The level, the first layer and the layers.
    part: [u32; 3],
    element: u32,
    view: vk::ImageView,
}

impl PartFetches {
    /// None yet, of a texture whose format's natural components are `natural`.
    fn new(natural: vk::ComponentMapping) -> PartFetches {
        PartFetches {
            natural,
            placed: Mutex::default(),
        }
    }

    /// The element that holds the view of `part`, 0 where none does.
    fn element(&self, part: [u32; 3]) -> u32 {
        (lock(&self.placed).iter())
            .find(|placed| placed.part == part)
            .map_or(0, |placed| placed.element)
    }

    /// The element that holds the view of `part` of `inner`'s image, of the type `of`, made and placed where none does yet; `None` where the image has no sampled usage or the tail
    /// is full.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn ensure(
        &self,
        inner: &TextureInner,
        part: [u32; 3],
        of: vk::ImageViewType,
    ) -> Result<Option<u32>, Error> {
        let mut placed = lock(&self.placed);
        if let Some(placed) = placed.iter().find(|placed| placed.part == part) {
            return Ok(Some(placed.element));
        }
        let (core, image) = (&inner.core, inner.imaged());
        if core.arrays.fetch_elements == 0 || !image.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return Ok(None);
        }
        let [base_mip_level, base_array_layer, layer_count] = part;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level,
            level_count: 1,
            base_array_layer,
            layer_count,
        };
        let role = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        let own = inner.views_usage.map(|usage| usage & role);
        let usage = sampled_view_usage(image.usage, own, self.natural);
        // SAFETY: the image is bound, of the view's format or listing it, with the sampled usage,
        // and the pass renders the level and layers of it.
        let view = unsafe {
            image_view(
                core,
                image.image,
                of,
                inner.format,
                self.natural,
                range,
                usage,
            )
        }?;
        let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        // SAFETY: the view is live and of `core.device`, and a draw reads the element only with the
        // image in the feedback layout.
        let element = unsafe { core.arrays.place_fetched(&core.device, (view, looped)) };
        let Some(element) = element else {
            // SAFETY: the view is no element's, so no work reads it.
            unsafe { core.device.destroy_image_view(view, None) };
            return Ok(None);
        };
        placed.push(PartFetch {
            part,
            element,
            view,
        });
        Ok(Some(element))
    }

    /// The elements and their views, which the caller gives back.
    fn take(&mut self) -> Vec<(u32, vk::ImageView)> {
        let placed = (self.placed.get_mut()).unwrap_or_else(std::sync::PoisonError::into_inner);
        placed.drain(..).map(|p| (p.element, p.view)).collect()
    }
}

/// An image view of one level and layers of a texture's image, for render passes: its texture's
/// list holds it ([`AttachmentViews`]), and so does each command buffer not yet retired whose pass
/// rendered into it, from that pass's begin (`crate::kept::ByKind::attachment_views`). A hold is
/// taken only under the list's lock, so a view the lock finds with the list's count alone is idle,
/// and stays idle while the lock is held. Or the view of a plane's stand-in ([`StandIn`]) or of a
/// resolve image ([`Resolved`]), which lives as long as that does. A framebuffer the device keeps
/// knows each of its views by its allocation here (`crate::render_pass`).
pub(crate) struct AttachmentView {
    /// The list that keeps it (`crate::kept`).
    kept_by: crate::kept::KeptBy,
    level: u32,
    /// Its first layer: a slice, or a 3D image's depth plane.
    layer: u32,
    layers: u32,
    of: AttachmentOf,
    view: vk::ImageView,
}

/// What an attachment view shows of its texture's image.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AttachmentOf {
    /// The texture's texels.
    Texels,
    /// The image's second plane ([`TextureObject::plane_attachment`]).
    Plane,
    /// The texels' bytes as unsigned integers ([`TextureObject::units_attachment`]).
    Units,
}

impl crate::kept::Noting for AttachmentView {
    fn kept_by(&self) -> Option<&crate::kept::KeptBy> {
        Some(&self.kept_by)
    }
}

impl AttachmentView {
    /// `view`, of an image of one level and `layers` layers.
    fn whole(view: vk::ImageView, layers: u32) -> Arc<AttachmentView> {
        Arc::new(AttachmentView {
            kept_by: crate::kept::KeptBy::default(),
            level: 0,
            layer: 0,
            layers,
            of: AttachmentOf::Texels,
            view,
        })
    }

    pub(crate) fn handle(&self) -> vk::ImageView {
        self.view
    }
}

/// A texture's attachment views.
#[derive(Default)]
struct AttachmentViews {
    /// The least recently taken first. At most [`attachment_bound`] of them: a view made past it
    /// first evicts the least recently taken views no command buffer holds, to the reaper, until
    /// the bound has room for it; where command buffers in flight hold every one, it evicts none,
    /// so the list holds the bound and what work not yet retired holds past it.
    kept: Mutex<Vec<Arc<AttachmentView>>>,
    /// The first attachment asked of the texture that rendered, with the place it was asked for:
    /// a later ask for that place, as most textures are only ever asked for one, finds it here,
    /// with no lock and no look through `kept`. Its hold of its view keeps `kept` from evicting
    /// it, so the view lives as long as the texture ([`Attachment::stays`]).
    first: OnceLock<Box<(AttachmentPlace, Attachment)>>,
}

/// The level, the slice, a 3D texture's depth plane and the layers an attachment is asked for
/// ([`TextureObject::attachment_view`]).
type AttachmentPlace = (u32, u32, Option<u32>, u32);

/// A YCbCr texture's chroma plane, and where in it the pairs of a region start and how many they
/// are ([`Texture::chroma_place`]).
type ChromaPlace = (Texture, [u32; 3], [u32; 3]);

/// The most attachment views `d`'s texture keeps: one for each level and slice a pass renders one
/// layer of (each depth plane of a 3D texture's levels), and one more a level, a layered pass's
/// view of its slices or planes. So a cube's faces one by one and its six layered fit, and the
/// views of other first slices and layer counts take the place of the least recently used.
fn attachment_bound(d: &TextureDescriptor) -> usize {
    let levels = d.mipmap_level_count as usize;
    // A 2D texture with a second plane renders each level of it too.
    let planes = match formats::second_plane(d.pixel_format) {
        Some(_) => levels,
        None => 0,
    };
    planes
        + match d.texture_type {
            TextureType::Type3D => (0..d.mipmap_level_count)
                .map(|level| (d.depth >> level).max(1) as usize + 1)
                .sum(),
            _ => levels * (slices(d) as usize + 1),
        }
}

/// A level and slices of a texture as a render pass attachment ([`Texture::attachment`]).
#[derive(Clone)]
pub(crate) struct Attachment {
    /// The image view of the level and layers, every aspect, with the identity swizzle.
    pub(crate) view: vk::ImageView,
    /// The texture's view, `view`, as its list keeps it, a hold taken under the list's lock, or
    /// as its resolve image does: the pass's command buffer keeps it until it retires
    /// ([`AttachmentView`]). `None` where there is no view ([`TextureObject::plane_part`]).
    pub(crate) held: Option<Arc<AttachmentView>>,
    /// The view lives as long as the texture, which the command buffer keeps: it keeps no hold of
    /// the view (`crate::command`'s `hold_attachment_view`).
    pub(crate) stays: bool,
    /// A pass that writes the texture has more to note of it than an image's layout: it lies over
    /// a buffer or in a Shared heap's block (`crate::render_encoder`'s `begin`).
    pub(crate) noted: bool,
    pub(crate) image: vk::Image,
    /// The level and first layer in the image.
    pub(crate) level: u32,
    pub(crate) layer: u32,
    /// The layers the view holds from `layer`: its pass's length (`renderTargetArrayLength`), at
    /// least 1.
    pub(crate) layers: u32,
    /// Every aspect of the image's format.
    pub(crate) aspects: vk::ImageAspectFlags,
    /// The image's home layout.
    pub(crate) home: vk::ImageLayout,
    /// The level's width and height.
    pub(crate) extent: [u32; 2],
    /// The view's format: the image's, or the texture's word's (`word`).
    pub(crate) format: vk::Format,
    /// The word the view is of (`metal::format::WordAttachment`), whose integer format renders
    /// the texture's bits ([`Plan`]'s `attachment_word`): a pass clears it to the word of
    /// Metal's clear (`crate::pass`). `None` for a view of the image's own format.
    pub(crate) word: Option<WordAttachment>,
    /// The image's samples, one bit (`VkSampleCountFlags`).
    pub(crate) samples: vk::SampleCountFlags,
    /// The image renders as a linear colour attachment alone (`Image::stand_ins`): a pass that
    /// mixes it with another attachment renders it through its stand-in
    /// ([`TextureObject::stand_in`]).
    pub(crate) linear: bool,
    /// The image is 3D: a barrier names its one layer ([`barrier_layers`]).
    pub(crate) volume: bool,
    /// The usage the view takes: its image's as made, or its own where it is of another format,
    /// less the input attachment usage on a device with the attachment feedback loop.
    pub(crate) view_usage: vk::ImageUsageFlags,
}

impl Attachment {
    /// The view takes the input attachment usage: a render pass object's subpass takes it as its
    /// own input attachment (`crate::render_pass`). Never a view of a 3D image's depth planes,
    /// which Vulkan writes to no input attachment descriptor
    /// (`VUID-VkDescriptorImageInfo-imageView-07795`, `-06712`).
    pub(crate) fn input(&self) -> bool {
        (self.view_usage).contains(vk::ImageUsageFlags::INPUT_ATTACHMENT) && !self.volume
    }
}

/// A texture's bytes in a buffer, which [`Texture::replace_region`] and [`Texture::get_bytes`]
/// write and read there.
struct Named {
    buffer: Arc<BufferInner>,
    /// Where its one level and slice lies in the buffer.
    place: BytesPlace,
    form: Form,
    /// Of a tiled texture ([`Form::Tiled`]), shared by its views: whether its image owes a fill
    /// from the buffer, as it does from its make and again from each announcement until a
    /// submission takes the fill (`crate::tiled`). `None` for any other.
    owed: Option<Arc<AtomicBool>>,
    /// A plane of an exported surface in the copy form (`crate::surface`), which the CPU reaches as
    /// Metal's does a surface's, though its block is Private: through the staging regions
    /// ([`TextureInner::plane_rows`]).
    surface: bool,
}

/// The bytes a tiled texture made before they were at hand ([`Device::new_tiled_texture`]) takes,
/// as [`Texture::set_tiled_source`] names them.
#[derive(Default)]
struct Fed(Mutex<Feed>);

#[derive(Default)]
struct Feed {
    /// The bytes named last, held until a submission takes the fill they owe (`crate::tiled`).
    owed: Option<Named>,
    /// Bytes were named since its make, or contents given it ([`Texture::import_contents`]).
    given: bool,
}

impl Fed {
    /// Names `named` the bytes of the next fill, in place of those named before it that no
    /// submission took, which go here.
    fn name(&self, named: Named) {
        self.set(Some(named), true);
    }

    /// Owes the fill of `owed`, or none, and is `given` bytes or contents, or as from its make.
    fn set(&self, owed: Option<Named>, given: bool) {
        let before = {
            let mut feed = lock(&self.0);
            feed.given = given;
            match owed {
                Some(named) => feed.owed.replace(named),
                None => feed.owed.take(),
            }
        };
        // Its buffer's last handle may go here, outside the lock.
        drop(before);
    }

    /// The bytes of the fill it owes, taken; `None` where it owes none.
    fn take(&self) -> Option<Named> {
        lock(&self.0).owed.take()
    }

    /// Whether it never was given bytes or contents.
    fn unfed(&self) -> bool {
        !lock(&self.0).given
    }

    /// Whether its image holds nothing, or bytes the next fill writes over.
    fn owes(&self) -> bool {
        let feed = lock(&self.0);
        feed.owed.is_some() || !feed.given
    }
}

impl Named {
    /// The same bytes, for a view of the texture.
    fn again(&self) -> Named {
        Named {
            buffer: Arc::clone(&self.buffer),
            place: self.place,
            form: self.form,
            owed: self.owed.clone(),
            surface: self.surface,
        }
    }

    /// Of a texture over a buffer of `d` and `unit`: the `VkBuffer` of the bytes shaders reach
    /// (the block's, or a Managed buffer's device copy's), and the copy between them and an image
    /// of the texture's whole level at its pitch; `None` where the pitch is past a `u32` of texels.
    fn region(
        &self,
        unit: CopyUnit,
        d: &TextureDescriptor,
    ) -> Option<(vk::Buffer, vk::BufferImageCopy)> {
        let place = self.place;
        let (buffer, at) = self.buffer.device_range();
        let region = vk::BufferImageCopy {
            buffer_offset: at + place.offset,
            buffer_row_length: u32::try_from(place.bytes_per_row / u64::from(unit.bytes)).ok()?,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: unit.aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D {
                width: d.width,
                height: d.height,
                depth: 1,
            },
        };
        Some((buffer, region))
    }
}

/// What a pass compares its attachments with the textures its draws read by
/// ([`TextureObject::texel_bytes_in`]): whether a read of one texture can be a read of another.
/// The textures over one buffer in place share a hazard id, the buffer's, and are the bytes of
/// their rows there: two with no byte of a row in common are apart.
#[derive(Clone, Copy)]
pub(crate) struct TexelBytes {
    /// The texture's hazard id ([`TextureObject::hazard_id`]).
    pub(crate) hazard: u32,
    /// Its rows in the buffer it is over in place; `None` for any other texture, which every
    /// texture of its hazard id meets.
    rows: Option<TexelRowBytes>,
}

impl TexelBytes {
    /// Whether `texture` has a byte of these.
    pub(crate) fn meet(&self, texture: &impl TextureObject) -> bool {
        self.hazard == texture.hazard_id()
            && (self.rows.zip(texture.rows_in_place())).is_none_or(|(rows, other)| rows.meet(other))
    }

    /// Whether `texture`, over the same buffer in place, has the very rows, so its texel at a
    /// place is these bytes' there.
    pub(crate) fn same_rows(&self, texture: &impl TextureObject) -> bool {
        self.hazard == texture.hazard_id() && self.rows == texture.rows_in_place()
    }
}

/// The rows of a texture over a buffer in place: `count` of them, at `start` and each `pitch`
/// bytes after, of texels of `texel` bytes to `len` bytes a row.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct TexelRowBytes {
    start: u64,
    pitch: u64,
    len: u64,
    count: u64,
    texel: u32,
}

impl TexelRowBytes {
    /// Whether a row of these and one of `other` have a byte in common. Where the two spans meet,
    /// each row of the one of fewer is held against the other's rows, which lie apart from each
    /// other: the last to start before the row's end is the one that can reach it.
    fn meet(self, other: TexelRowBytes) -> bool {
        let end = |rows: TexelRowBytes| rows.start + (rows.count - 1) * rows.pitch + rows.len;
        if end(self) <= other.start || end(other) <= self.start {
            return false;
        }
        let (few, many) = match self.count <= other.count {
            true => (self, other),
            false => (other, self),
        };
        (0..few.count).any(|y| {
            let start = few.start + y * few.pitch;
            let Some(before) = (start + few.len - 1).checked_sub(many.start) else {
                return false;
            };
            let last = (before.checked_div(many.pitch).unwrap_or(0)).min(many.count - 1);
            many.start + last * many.pitch + many.len > start
        })
    }
}

/// How a texture's image holds its named bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// A texture over a buffer in place ([`Buffer::new_texture`]): the image lies in them.
    InPlace,
    /// A texture over a buffer the device's linear image does not hold: an image of its own,
    /// which the submissions copy them into and back (`crate::over`), for the cause its copies
    /// count under.
    Copied(OverCause),
    /// A tiled texture ([`Buffer::new_tiled_texture`]): an image of its own, which takes the bytes
    /// at its first use in the command stream and again at each announcement after it
    /// (`crate::tiled`), as Metal's tiled texture does.
    Tiled,
}

/// A texture view's parent, its place in the image, and its own image views.
struct View {
    /// The texture whose image the view reads, which the view keeps: the first in its chain of
    /// parents with an image of its own.
    parent: Arc<TextureInner>,
    /// The view's first level and array layer in the image.
    base: [u32; 2],
    /// The swizzle its texels are sampled and read through: the one it was made with over its
    /// parent's, as Metal combines them, or its parent's where it was made with none.
    reads: TextureSwizzleChannels,
    /// The swizzles of its chain of views alone, combined, without that of the texture under them
    /// ([`Texture::retarget_views`]).
    over: TextureSwizzleChannels,
    views: Views,
    /// The view is of a format the device stores, which its texture, made for shader writes,
    /// lists, but the device's optimal image format query made the image without the storage usage
    /// for it ([`Plan`]'s `extended`): it has no storage element
    /// ([`StorageElementCase::Unextended`]). Over a buffer, a linear image the device makes plain
    /// alone is the counted copy instead ([`OverCause::ViewStorage`]), so only the optimal query
    /// leaves a view so.
    unextended: bool,
    /// The view has a storage element through the storage usage its image took for the view's
    /// format alone ([`Plan`]'s `extended`): the image holds no storage view of its own format.
    extended: bool,
    /// Of a 2D array of a two-plane YCbCr texture's slice, the descriptor it answers, whose texels
    /// are its luma plane's ([`luma_codes`]): the texture's own descriptor is of those.
    luma: Option<Box<TextureDescriptor>>,
}

/// What a texture view places at its index once its image views are made
/// ([`Texture::view_made`]).
struct ViewElements {
    index: Option<u32>,
    /// Its sampled and storage elements and its second plane's, and its sampled view where its
    /// image is read through the feedback loop, as [`Arrays::place_texture`](crate::arrays::Arrays::place_texture) takes them.
    elements: (Option<Sampled>, Option<vk::ImageView>, Option<Sampled>),
    looped: Option<vk::ImageView>,
}

/// An index a view is placed at and its owner word, where it has one.
type PlacedIndex = Option<(u32, Owner)>;

/// A texture view whose image views are made ([`Texture::view_made`]): what it places at its
/// index, and what makes the texture of it from there.
struct MadeView<F> {
    at: ViewElements,
    finish: F,
}

impl<F: FnOnce(PlacedIndex) -> Texture> MadeView<F> {
    /// The view placed at its index.
    ///
    /// Err: as [`ViewElements::place`].
    fn place(self, core: &Core) -> Result<Texture, Error> {
        Ok((self.finish)(self.at.place(core)?))
    }
}

impl ViewElements {
    /// Places the view at its index, where it has one: the index and its owner word.
    ///
    /// Err: as [`Arrays::place_texture`](crate::arrays::Arrays::place_texture).
    fn place(self, core: &Core) -> Result<PlacedIndex, Error> {
        let Some(index) = self.index else {
            return Ok(None);
        };
        // SAFETY: the view's image views are live, held by what makes its texture next; the image,
        // and its second plane, are in their home layouts whenever work uses them; a second plane
        // is made only where the set holds the second-plane array.
        let owner = unsafe {
            (core.arrays).place_texture(
                &core.device,
                &core.counters,
                index,
                self.elements,
                (self.looped, None),
            )
        }?;
        Ok(Some((index, owner)))
    }
}

/// A texture view's image views, which the reaper frees once the view is gone.
struct Views {
    core: Arc<Core>,
    sampled: Option<vk::ImageView>,
    storage: Option<vk::ImageView>,
    /// The view of its texture's second plane, its element of set 2, where it has one.
    plane: Option<vk::ImageView>,
}

impl Drop for Views {
    fn drop(&mut self) {
        let views = [self.sampled, self.storage, self.plane];
        (self.core.pool).release(&self.core, Free::Views(views));
    }
}

/// A texture's Vulkan objects: its image, its memory and its views. The texture and each upload
/// that moves or copies it hold them; the reaper frees them once the last is gone.
pub(crate) struct Image {
    core: Arc<Core>,
    image: vk::Image,
    backing: Backing,
    /// The memory's bytes.
    bytes: u64,
    /// The sampled view: the sampled-texture array's element, where shaders read the texture, and
    /// the view a draw reads an attachment through (`attachment_reads`), which a colour render
    /// target not read has for that alone.
    sampled: Option<vk::ImageView>,
    /// The view of the storage-texture array's element, where shaders write it and the device
    /// stores its format through a storage image without a format.
    storage: Option<vk::ImageView>,
    /// The layout the image is in outside a copy, which its elements name.
    home: vk::ImageLayout,
    /// A draw may read an attachment of its own pass through a texture over the image (a colour
    /// render target not in place over a buffer, on a device that reads attachments; its home is
    /// general where it has a storage view, shader-read-only where shaders read it, else the
    /// attachment layout): each such texture has a second element of the sampled-texture array, at its index plus
    /// [`TEXTURES`](crate::floor::TEXTURES). Through the attachment feedback loop the image has
    /// the feedback usage and the element names the feedback layout, which a pass moves the whole
    /// image to from its home, and back, for a draw that reads it; on a device without the loop
    /// the element names the texture's view of the image's shadow (`shadowing`).
    attachment_reads: bool,
    /// A pass renders the image's depth at sample positions of its own ([`Plan`]'s `positions`).
    positions: bool,
    /// Where a draw reads the image as an attachment on a device without the feedback loop: what
    /// its shadow is made of, and the shadow once made (`crate::shadow`).
    shadowing: Option<Box<Shadowing>>,
    /// The image is another's shadow: its drop lowers the shadow gauges, not the textures gauge.
    shadow: bool,
    /// A linear image in place over a buffer of the runtime's own memory that takes no attachment
    /// usage, of a texture whose plan's optimal image does (`Plan::resolves`): what the image a
    /// pass resolves into in its place is made of, and that image once a pass made it
    /// (`TextureObject::resolve_attachment`). `None` for every other image.
    resolving: Option<Box<Resolving>>,
    /// Of a depth or stencil image that takes no attachment usage: the images passes resolved into
    /// in its place ([`DepthResolved`]), none until one did
    /// (`TextureObject::resolve_attachment`).
    depth_resolved: OnceLock<Box<Mutex<Vec<DepthResolved>>>>,
    /// The blocks its texels are unpacked from, of a texture whose format the device does not
    /// decode ([`blocks`]): the texture's contents, which every copy of it moves in the image's
    /// place. `None` for every other image.
    blocks: Option<Box<Blocks>>,
    /// Every aspect of the image's format, which a change of layout names.
    aspects: vk::ImageAspectFlags,
    /// The image's format, the usage it was made with, and the formats it lists for views of
    /// another format (empty where it is not mutable).
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    view_formats: Vec<vk::Format>,
    /// The image is cube-compatible ([`Plan`]'s `cube`), so a cube view takes six of its layers.
    cube: bool,
    /// Of a surface plane's `LINEAR` image whose format renders only through
    /// `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` (`crate::surface`), marked: Vulkan
    /// renders it as a colour attachment only where every colour attachment of the pass is
    /// `LINEAR`, so a pass that mixes it with another attachment renders or resolves into its
    /// stand-in instead ([`StandIns`]). `None` for every other image.
    stand_ins: Option<Box<StandIns>>,
    /// The layout its move home starts from, the one it is made in: undefined; preinitialized for
    /// a texture over a buffer in place, whose move home keeps the bytes the host wrote. Over an
    /// import, undefined, as an image made with external memory info is, and its move home keeps
    /// the bytes by the import's own means (`imported`, [`homing`](Self::homing)).
    first: vk::ImageLayout,
    /// In place over an import's memory: the import's buffer, the range of it the image's memory
    /// is, and how its move home keeps the bytes there ([`Imported`]). `None` for every other
    /// image.
    imported: Option<Imported>,
    /// An upload recorded its move from `first` to `home`. Read and set under the work lock. A
    /// Direct3D 11 plane is made with it set: it owes no move, as each acquire takes it from the
    /// general layout ([`handed`](Self::handed)). So is a heap texture's image placed over another
    /// resource's bytes: its first use moves it, in the command stream (`crate::alias`). An
    /// exported surface's plane in place is moved by its making's command buffer instead, on the
    /// submit thread ([`making_move`](Self::making_move)).
    homed: AtomicBool,
    /// How the move home zeroes it, for an image the runtime places for a texture of its own
    /// (`Source::Plain`); `None` for every other image.
    zero: Option<Zero>,
    /// Whether its depth may still hold a clear to 0 that a clear to another value must not follow
    /// in the rendering that draws over it ([`TextureInner::clears_depth_apart`]):
    /// [`DEPTH_ZEROED`] and [`DEPTH_CLEARED`], or 0.
    depth_zeros: AtomicU8,
    /// The mark of the last release of a texture over it, its own or a view's ([`TextureInner`]'s
    /// drop): what the work that could reach it through their views and set 1 had committed by
    /// then. Its release waits for that, not for the commits made by the time its last holder,
    /// one that kept it for its own work (an upload, a command buffer), let it go once that work
    /// retired. `None` where no texture let go of it.
    released: Mutex<Option<crate::reaching::Wait>>,
    /// Its texture was released, and it counts in
    /// [`Gauges::releases_waiting`](crate::Gauges::releases_waiting) until its own release does
    /// ([`release_waits`](Self::release_waits)).
    waiting: AtomicBool,
    /// A drawable's image ([`Device::new_drawable_texture`]): whose turn it is between the
    /// consumer's acquires and presents. `None` for every other image.
    drawable: Option<Drawable>,
    /// The second plane of a texture of a format Metal holds in two planes
    /// (`metal::format::second_plane`, `RGB10A8_2P_XR10`'s alpha plane), where shaders read the
    /// texture or a pass renders it: an image of its own, of the texture's extent, levels and
    /// layers ([`Plan::second_plane`]), in memory of the runtime's own, zeroed in its move home
    /// as the texture's own image is, or a heap's texture's in its heap range past its own image
    /// ([`plane_offset`]), moved from undefined where the texture's own image is, to its own home
    /// layout (`crate::alias`).
    /// Its sampled view is the texture's element of set 2 (`crate::arrays`), and a pass renders it
    /// as a color attachment of its own ([`TextureObject::plane_attachment`]). `None` for every
    /// other image.
    plane: Option<Arc<Image>>,
    /// What holds the memory the image lies in, where it is not the image's own, while anything
    /// holds the image.
    _under: Option<Under>,
}

/// A drawable's image's turn, between the consumer's acquires and presents.
struct Drawable {
    turn: Mutex<TurnState>,
    /// The move home the last acquire owes starts in the present layout, which keeps the texels:
    /// the acquire followed a committed present. Else it starts undefined, as a swapchain's new
    /// image is. Decided at the acquire, as the submit thread records the move after the commit
    /// of the command buffer that presents the image again.
    from_present: AtomicBool,
}

/// Turn and monotonic generation so an uncommitted rollback only undoes its own acquisition turn.
#[derive(Clone, Copy)]
struct TurnState {
    turn: Turn,
    generation: u64,
}

/// Whose a drawable's image is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Turn {
    /// The presentation engine's, never acquired by the runtime.
    New,
    /// The presentation engine's, presented since its last acquire.
    Engine,
    /// The runtime's, acquired: in its home layout from the next upload or
    /// `CommandBuffer::acquire_drawable` segment on.
    Acquired,
    /// A command buffer not yet committed presents it.
    Presenting,
}

/// The usage of an image's shadow: sampled through its textures' views of it, and copied into.
const SHADOW_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// What an image's shadow is made of, and the shadow once a draw made it (`crate::shadow`).
struct Shadowing {
    /// The texture's descriptor and shape, and its plan with the shadow's usage and no view.
    made: (TextureDescriptor, Shape, Plan),
    shadow: Made<Arc<Image>>,
}

/// What the image a pass resolves into in place of a linear image that takes no attachment usage
/// is made of, and that image once made (`Image`'s `resolving`).
struct Resolving {
    /// The texture's descriptor and shape, and its plan's optimal image with no view of its own.
    made: (TextureDescriptor, Shape, Plan),
    image: Mutex<Option<Resolved>>,
}

impl Resolving {
    /// An attachment view for each renderable format in the texture's view list, all sharing
    /// the same optimal image. Only a new format needs a device query or a view creation.
    fn attachment(
        &self,
        core: &Arc<Core>,
        format: vk::Format,
    ) -> Result<(vk::Image, Arc<AttachmentView>), Error> {
        let mut kept = lock(&self.image);
        if let Some(made) = &*kept {
            if let Some((_, view)) = made.views.iter().find(|(f, _)| *f == format) {
                return Ok((made.image, Arc::clone(view)));
            }
        }
        let (d, shape, plan) = &self.made;
        if format != plan.format
            && (!plan.view_formats.contains(&format)
                || !core
                    .format_features(format)
                    .1
                    .contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT))
        {
            return Err(Error::Unsupported(Gap::RenderPass {
                kind: RenderPassKind::ResolveUsage,
            }));
        }
        let made = match &mut *kept {
            Some(made) => made,
            None => {
                // SAFETY: the plan checked the optimal image's usage at this shape (Plan::resolves).
                let (image, backing, bytes, ..) =
                    unsafe { make(core, d, shape, plan, Bind::Pooled) }
                        .map_err(|unmade| unmade.error(d))?;
                core.counters.rise(Gauge::ResolveImages);
                core.counters.rise_by(Gauge::ResolveImageBytes, bytes);
                kept.insert(Resolved {
                    core: Arc::clone(core),
                    image,
                    backing,
                    bytes,
                    views: Vec::new(),
                })
            }
        };
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: the bound image is 2D of one level and layer, of this format or mutable
        // with it listed. The view needs only the attachment usage, checked above.
        let view = unsafe {
            image_view(
                core,
                made.image,
                vk::ImageViewType::TYPE_2D,
                format,
                vk::ComponentMapping::default(),
                range,
                Some(vk::ImageUsageFlags::COLOR_ATTACHMENT),
            )
        }?;
        let view = AttachmentView::whole(view, 1);
        made.views.push((format, Arc::clone(&view)));
        Ok((made.image, view))
    }
}

/// The one-sample image a pass resolves into in place of a texture's own, one that takes no
/// attachment usage, and its attachment views, one per format a pass resolves into. The image and
/// its views are made on first use and freed together with the texture. The resolve images gauges
/// count it.
struct Resolved {
    core: Arc<Core>,
    image: vk::Image,
    backing: Backing,
    bytes: u64,
    views: Vec<(vk::Format, Arc<AttachmentView>)>,
}

impl Drop for Resolved {
    fn drop(&mut self) {
        let free = Free::Resolved {
            views: self.views.iter().map(|(_, view)| view.view).collect(),
            image: self.image,
            backing: self.backing,
            bytes: self.bytes,
        };
        self.core.pool.release(&self.core, free);
    }
}

/// An image passes resolve into in place of a level of a depth or stencil texture whose image takes
/// no attachment usage (`Image`'s `depth_resolved`): a one-sample optimal image of the texture's
/// format and the level's size with that usage, of one layer for the passes of one and of as many
/// as the texture has slices for the layered ones, so a texture has at most two a level. Made at
/// the first such pass and freed with the texture.
struct DepthResolved {
    extent: [u32; 2],
    layers: u32,
    image: Resolved,
}

/// A marked plane's stand-ins (`Image`'s `stand_ins`): the optimal images a pass that mixes the
/// plane with another attachment renders or resolves into in its place
/// ([`TextureObject::stand_in`]), one for each format a pass viewed the plane in, made at the
/// first such pass, kept for every later one and freed with the plane. So at most one for each
/// format of the plane's image and its view list, each of the plane's size; the plane stand-ins
/// gauges count them ([`Gauges::plane_stand_ins`](crate::Gauges::plane_stand_ins)).
#[derive(Default)]
pub(crate) struct StandIns {
    made: Mutex<Vec<StandIn>>,
}

/// One stand-in of a marked plane: a 2D optimal image of one level and layer, of the format and
/// size of the plane's attachment, with the colour attachment and both transfer usages, and its
/// attachment view.
struct StandIn {
    core: Arc<Core>,
    format: vk::Format,
    image: vk::Image,
    backing: Backing,
    bytes: u64,
    /// `None` until it is made, just after the image.
    view: Option<Arc<AttachmentView>>,
}

impl Drop for StandIn {
    fn drop(&mut self) {
        let free = Free::StandIn {
            view: (self.view.as_deref()).map_or(vk::ImageView::null(), AttachmentView::handle),
            image: self.image,
            backing: self.backing,
            bytes: self.bytes,
        };
        self.core.pool.release(&self.core, free);
    }
}

/// A pass's resolve into a texture's resolve image (`Resolved`): the copy of what it resolved
/// into the texture.
#[derive(Clone)]
pub(crate) enum ResolveCopy {
    /// Into the bytes shaders reach of the buffer the texture lies over, at the texture's pitch.
    Bytes(ResolvedBytes),
    /// Into the image of a depth or stencil texture ([`DepthResolved`]).
    Depth(ResolvedDepth),
    /// Into planes of a 3D texture ([`Texture::resolve_between`]).
    Planes(ResolvedPlanes),
}

/// The planes of a 3D texture's level a [`ResolveCopy`] writes.
#[derive(Clone)]
pub(crate) struct ResolvedPlanes {
    /// The texture the pass resolves into.
    pub(crate) between: Texture,
    image: vk::Image,
    /// The image's home layout, which the copy moves it from and back to.
    home: vk::ImageLayout,
    level: u32,
    plane: u32,
    planes: u32,
    /// A texel's bytes.
    texel: u64,
}

impl ResolvedPlanes {
    /// Copies the render area `reach` of the resolve image `from`, which is in the layout
    /// `source`, into the planes, whose image moves from home for it and back.
    ///
    /// SAFETY: `command` records outside any rendering and keeps both textures until it retires.
    pub(crate) unsafe fn copy(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        (from, source): (vk::Image, vk::ImageLayout),
        reach: [u32; 2],
    ) -> [vk::ImageMemoryBarrier2<'static>; 2] {
        let written = match self.home {
            vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
            _ => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        };
        let [base_array_layer, layer_count] = barrier_layers(true, 0, 1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: self.level,
            level_count: 1,
            base_array_layer,
            layer_count,
        };
        let moves = [(self.home, written), (written, self.home)]
            .map(|(old, new)| crate::pass::layout_barrier(self.image, range, old, new));
        let layers = |mip_level, layer_count| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level,
            base_array_layer: 0,
            layer_count,
        };
        let region = vk::ImageCopy {
            src_subresource: layers(0, self.planes),
            src_offset: vk::Offset3D::default(),
            dst_subresource: layers(self.level, 1),
            dst_offset: vk::Offset3D {
                x: 0,
                y: 0,
                z: self.plane as i32,
            },
            extent: vk::Extent3D {
                width: reach[0],
                height: reach[1],
                depth: self.planes,
            },
        };
        let moved = |at: usize| {
            let moves = vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&moves[at]));
            // SAFETY: the caller's; the image is at home, then in the layout the copy writes.
            unsafe { device.cmd_pipeline_barrier2(command, &moves) }
        };
        moved(0);
        // SAFETY: the caller's; each image is in the layout named, their texels are of one size,
        // and the region, the render area, lies in the resolve image's layers and in the planes,
        // which the pass's attachment view held to the level's depth.
        unsafe { device.cmd_copy_image(command, from, source, self.image, written, &[region]) };
        moved(1);
        moves
    }

    /// The bytes of that copy.
    pub(crate) fn bytes(&self, reach: [u32; 2]) -> u64 {
        u64::from(reach[0]) * u64::from(reach[1]) * u64::from(self.planes) * self.texel
    }
}

/// The bytes of a [`ResolveCopy`].
#[derive(Clone)]
pub(crate) struct ResolvedBytes {
    /// The `VkBuffer` of those bytes: the block's, or a Managed buffer's device copy's.
    pub(crate) buffer: vk::Buffer,
    /// The copy of the texture's whole level, which the pass cuts to its render area.
    pub(crate) region: vk::BufferImageCopy,
    /// A texel's bytes.
    pub(crate) texel: u64,
}

/// The level and slices of a depth or stencil texture's image a [`ResolveCopy`] writes.
#[derive(Clone, PartialEq)]
pub(crate) struct ResolvedDepth {
    image: vk::Image,
    format: vk::Format,
    /// The image's home layout, which the copy moves it from and back to.
    home: vk::ImageLayout,
    level: u32,
    layer: u32,
    layers: u32,
    /// Every aspect of the image, which its moves name.
    whole: vk::ImageAspectFlags,
    /// The aspects the pass resolved, which the copy writes alone: the texture keeps the other.
    pub(crate) aspects: vk::ImageAspectFlags,
}

impl ResolvedDepth {
    /// The layout the copy writes the image in: its home where that is the general layout.
    pub(crate) fn written_in(&self) -> vk::ImageLayout {
        match self.home {
            vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
            _ => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        }
    }

    /// The barrier that moves its level and slices from home to the layout the copy writes them in
    /// (`out`), or back, after every earlier command and before every later one.
    pub(crate) fn barrier(&self, out: bool) -> vk::ImageMemoryBarrier2<'static> {
        let range = vk::ImageSubresourceRange {
            aspect_mask: self.whole,
            base_mip_level: self.level,
            level_count: 1,
            base_array_layer: self.layer,
            layer_count: self.layers,
        };
        let (old, new) = match out {
            true => (self.home, self.written_in()),
            false => (self.written_in(), self.home),
        };
        crate::pass::layout_barrier(self.image, range, old, new)
    }

    pub(crate) fn image(&self) -> vk::Image {
        self.image
    }

    /// The copy of the render area `reach` of the resolve image.
    pub(crate) fn region(&self, reach: [u32; 2]) -> vk::ImageCopy {
        let layers = |mip_level, base_array_layer| vk::ImageSubresourceLayers {
            aspect_mask: self.aspects,
            mip_level,
            base_array_layer,
            layer_count: self.layers,
        };
        vk::ImageCopy {
            src_subresource: layers(0, 0),
            src_offset: vk::Offset3D::default(),
            dst_subresource: layers(self.level, self.layer),
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D {
                width: reach[0],
                height: reach[1],
                depth: 1,
            },
        }
    }

    /// The bytes of that copy: 2 or 4 a texel of the depth, and 1 of the stencil.
    pub(crate) fn bytes(&self, reach: [u32; 2]) -> u64 {
        let depth = match self.format {
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 2,
            _ => 4,
        };
        let of = |aspect, bytes| match self.aspects.contains(aspect) {
            true => bytes,
            false => 0,
        };
        let texel = of(vk::ImageAspectFlags::DEPTH, depth) + of(vk::ImageAspectFlags::STENCIL, 1);
        u64::from(reach[0]) * u64::from(reach[1]) * u64::from(self.layers) * texel
    }
}

/// What holds the memory an image lies in that is not its own.
enum Under {
    /// A heap texture's block, and the image's first byte there; `None` for one whose image is one
    /// of its own ([`Device::heap_source`]).
    Heap { block: Arc<Block>, at: Option<u64> },
    /// The buffer a texture over a buffer lies over: its block, or its device copy. The buffer
    /// itself, with no handle of the device: a command buffer that uses the texture holds this.
    /// Where the image is bound in a dma-buf's import beneath the block, that import too, as the
    /// block may move to another meanwhile (`Device::move_blocks`, on Unix).
    Buffer {
        _buffer: Arc<BufferInner>,
        _import: Option<Arc<Block>>,
        /// The other API's queue family, where each submission that uses the block hands it over,
        /// and the image over its bytes with it (`crate::handed`).
        family: Option<u32>,
    },
    /// A surface plane's image in place ([`Device::new_exported_surface`]): the opaque
    /// handle's allocation it is bound in, or none for a dma-buf's plane on its own import; or
    /// a Direct3D 11 texture's plane (`d3d11`, `Device::import_d3d11_surface`, on Windows). Its
    /// hand-overs name the other API's queue family `family` (`crate::handed`); an exported
    /// surface's plane's hand over each other plane of the surface with it (`aliases`,
    /// `crate::handed::Aliases`).
    Surface {
        _block: Option<Arc<Block>>,
        d3d11: bool,
        family: u32,
        aliases: Option<Arc<Aliases>>,
    },
}

/// How a new image the runtime places reads zero until written: the commands its move home
/// records between the move from undefined and the move to its home layout, which write every
/// texel of every subresource.
#[derive(Clone, Copy)]
pub(crate) enum Zero {
    /// A colour clear (`vkCmdClearColorImage`) of every level and layer, to zero.
    Color,
    /// A depth-stencil clear (`vkCmdClearDepthStencilImage`) of every aspect, level and layer,
    /// to depth 0 and stencil 0.
    DepthStencil,
    /// Copies from the zero source ([`crate::fill::zero_regions`]) for a single-sampled format no
    /// clear writes: a block-compressed one, or one of texel blocks wider than a texel
    /// (`VUID-vkCmdClearColorImage-image-00007`, `-01545`); and for each plane of a format of depth
    /// and stencil both whose image no pass renders to ([`Zero::of`]).
    Copy {
        units: [Option<CopyUnit>; 2],
        extent: [u32; 3],
        levels: u32,
        layers: u32,
        volume: bool,
    },
    /// The first contents of a texture held as its blocks: the fill of those with zeros, and the
    /// colour clear of the image to what they unpack to.
    Blocks(Unwritten),
}

impl Zero {
    /// The zeroing of an image of `plan`, of `levels` and of `shape`.
    fn of(plan: &Plan, levels: u32, shape: &Shape) -> Zero {
        let copy = |units| Zero::Copy {
            units,
            extent: shape.extent,
            levels,
            layers: shape.layers,
            volume: shape.image_type == vk::ImageType::TYPE_3D,
        };
        if plan
            .aspects
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            // RADV (Mesa 26.3.2) lays an image of depth and stencil both out in another way on a
            // Polaris card where its usage has no attachment, one it cannot render into, and its
            // clear renders into it all the same: texels of either plane were not zero. Its copies
            // from a buffer hold there. A multisample one, which no buffer copies into, has the
            // usage (`plan`).
            let unrendered = !(plan.usage).contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
            return match Zero::planes(plan).filter(|_| unrendered) {
                Some(units) => copy(units.map(Some)),
                None => Zero::DepthStencil,
            };
        }
        match plan.unit {
            Some(unit) if unit.block != [1, 1] => copy([Some(unit), None]),
            _ => Zero::Color,
        }
    }

    /// The units of the copies of each plane of a single-sampled image of depth and stencil both.
    fn planes(plan: &Plan) -> Option<[CopyUnit; 2]> {
        use vk::ImageAspectFlags as A;
        let single = plan.samples == vk::SampleCountFlags::TYPE_1;
        (single && plan.aspects == A::DEPTH | A::STENCIL).then(|| {
            let depth = match plan.format {
                vk::Format::D16_UNORM_S8_UINT => 2,
                _ => 4,
            };
            [(A::DEPTH, depth), (A::STENCIL, 1)].map(|(aspect, bytes)| CopyUnit {
                aspect,
                bytes,
                block: [1, 1],
            })
        })
    }
}

/// The image's depth may still hold the clear to 0 of its making (`Image`'s `depth_zeros`).
const DEPTH_ZEROED: u8 = 1;

/// A pass clears the image's depth to 0 (`Image`'s `depth_zeros`).
const DEPTH_CLEARED: u8 = 2;

/// A new image's move home, as an upload records it ([`Image::homing`]).
pub(crate) struct Homing {
    /// The move from the layout the image is made in: to its home layout, or to the transfer
    /// destination layout where the image is zeroed first.
    pub(crate) first: vk::ImageMemoryBarrier2<'static>,
    /// In place over a dma-buf's import: the acquire of the import's buffer's range under the
    /// image, which goes in the barrier of `first`, the image's own acquire.
    pub(crate) buffer: Option<vk::BufferMemoryBarrier2<'static>>,
    /// Where the image is zeroed: its zeroing, its memory's bytes, and its move home after it.
    pub(crate) zero: Option<Zeroing>,
    /// In place over host memory's import: the save of the texels' bytes before `first`, and
    /// their write-back after it.
    pub(crate) restore: Option<Restoring>,
}

/// The move home of an image in place over host memory's import ([`Homing`]): the texels' bytes,
/// `rows` of the import's `buffer` from `offset`, copied into `scratch` before the image's move out
/// of the undefined layout and back after it, each copy counted for `kind` in the bytes of `class`
/// ([`Counters::over_copied`]). The upload that records it holds `scratch` until it retires.
/// `shared` is its make's ([`Keep::Restore`]).
pub(crate) struct Restoring {
    pub(crate) buffer: vk::Buffer,
    pub(crate) offset: u64,
    pub(crate) rows: RowBytes,
    pub(crate) scratch: Arc<Block>,
    pub(crate) kind: OverCopyKind,
    pub(crate) class: MemoryClass,
    pub(crate) shared: Arc<AtomicBool>,
}

/// The bytes the texels of a texture over a buffer take, from its place: `count` rows of `bytes`
/// each, `pitch` apart. The bytes between two rows, and those behind the last, are not its texels:
/// they are the program's, which its CPU may write while the texture is made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowBytes {
    pub(crate) bytes: u64,
    pub(crate) pitch: u64,
    pub(crate) count: u32,
}

impl RowBytes {
    /// Every texel's bytes, and no other.
    pub(crate) fn len(self) -> u64 {
        self.bytes * u64::from(self.count)
    }

    /// The bytes from the first texel's first to the last one's last.
    fn span(self) -> u64 {
        self.pitch * u64::from(self.count).saturating_sub(1) + self.bytes
    }

    /// The copy of them from `from` in one buffer to `to` in another, both at the texture's pitch:
    /// a region a row, or one where no byte lies between two rows.
    pub(crate) fn regions(self, from: u64, to: u64) -> Vec<vk::BufferCopy> {
        let region = |at: u64, size: u64| vk::BufferCopy {
            src_offset: from + at,
            dst_offset: to + at,
            size,
        };
        match self.pitch == self.bytes {
            true => vec![region(0, self.len())],
            false => (0..u64::from(self.count))
                .map(|row| region(row * self.pitch, self.bytes))
                .collect(),
        }
    }
}

/// An image in place over an import's memory ([`Laid::DmaBuf`], [`Laid::HostMemory`]): the
/// import's buffer and the range of it the image's memory is, `size` bytes from `offset`, and how
/// its move home keeps the bytes there.
pub(crate) struct Imported {
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    keep: Keep,
}

/// How an image made undefined over an import's memory keeps the bytes through its move home.
enum Keep {
    /// A dma-buf's one import (`Device::import_dma_buf`, on Unix): the move is the acquire, from
    /// the foreign queue family (`VK_QUEUE_FAMILY_FOREIGN_EXT`), of the image from the general
    /// layout and of the range under it, in one barrier, so that both keep the bytes.
    Acquire,
    /// Host memory's import (`Device::import_host_memory`), whose memory has no other side to
    /// acquire from: the move is between a copy of the texels, `rows`, into `scratch` and a copy
    /// of them back ([`Restoring`]). `scratch` is a Private block of the runtime's, taken at the
    /// making, which the homing takes and its upload then holds; each copy counts for `kind` in
    /// the bytes of `class`. `shared` is set where the upload went ahead of a group's command
    /// buffers with uploads that use memory another API shares, which then go as a part of their
    /// own, with their own acquire of that memory (`crate::submit`), before the `vkQueueSubmit2`
    /// that carries it
    /// ([`Metrics::restoring_makes_shared`](crate::Metrics::restoring_makes_shared)).
    Restore {
        rows: RowBytes,
        scratch: Mutex<Option<Arc<Block>>>,
        kind: OverCopyKind,
        class: MemoryClass,
        shared: Arc<AtomicBool>,
    },
}

/// A new image's zeroing in its move home ([`Homing`]).
pub(crate) struct Zeroing {
    pub(crate) image: vk::Image,
    pub(crate) aspects: vk::ImageAspectFlags,
    pub(crate) zero: Zero,
    pub(crate) bytes: u64,
    /// The layout the zeroing names the image in: home where that is the general layout, else the
    /// transfer destination layout.
    pub(crate) layout: vk::ImageLayout,
    /// The move from that layout to the image's home layout, after the zeroing's writes: a
    /// barrier of the same layout where it is home.
    pub(crate) home: vk::ImageMemoryBarrier2<'static>,
}

impl Zeroing {
    /// Records the zeroing into `command`: the clear of every subresource, or the copies from the
    /// zero source `zeros` that write every texel.
    ///
    /// # Safety
    ///
    /// `command` is recording, outside a render pass; the image is the device's, live until the
    /// command completes, and in the zeroing's layout (`layout`, its move [`Homing::first`]
    /// recorded); `zeros` is the device's zero source.
    pub(crate) unsafe fn record(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        zeros: vk::Buffer,
    ) {
        let layout = self.layout;
        let range = [whole(self.aspects)];
        // SAFETY: the caller's contract. Every image the runtime makes has transfer-destination
        // usage, which its format query checked.
        unsafe {
            match self.zero {
                Zero::Color => device.cmd_clear_color_image(
                    command,
                    self.image,
                    layout,
                    &vk::ClearColorValue::default(),
                    &range,
                ),
                Zero::DepthStencil => device.cmd_clear_depth_stencil_image(
                    command,
                    self.image,
                    layout,
                    &vk::ClearDepthStencilValue::default(),
                    &range,
                ),
                Zero::Copy {
                    units,
                    extent,
                    levels,
                    layers,
                    volume,
                } => device.cmd_copy_buffer_to_image(
                    command,
                    zeros,
                    self.image,
                    layout,
                    &(units.iter().flatten())
                        .flat_map(|&unit| {
                            crate::fill::zero_regions(unit, extent, levels, layers, volume)
                        })
                        .collect::<Vec<_>>(),
                ),
                Zero::Blocks(unwritten) => {
                    unwritten.fill(device, command, (self.image, layout));
                }
            }
        }
    }

    /// The barrier behind the fill of a texture's blocks ([`Zero::Blocks`]), beside its image's
    /// move home; `None` for any other texture.
    pub(crate) fn filled(&self) -> Option<vk::BufferMemoryBarrier2<'static>> {
        match self.zero {
            Zero::Blocks(unwritten) => Some(unwritten.filled()),
            _ => None,
        }
    }
}

impl Image {
    /// The last segment of a command buffer that clears its depth to another value than 0 in a
    /// rendering of its own is submitted: its making's clear is behind every command encoded from
    /// here on ([`TextureInner::clears_depth_apart`]).
    pub(crate) fn depth_cleared(&self) {
        (self.depth_zeros).fetch_and(!DEPTH_ZEROED, Ordering::Relaxed);
    }

    /// The program released its texture, and a holder of its own work (an upload, a command
    /// buffer) may keep it past that: its release counts as waiting from here until it is given
    /// up ([`Drop`]), which counts until the image is freed. Its second plane's and its shadow's
    /// do with it, which an upload's moves home hold as they hold it.
    pub(crate) fn release_waits(&self) {
        if !self.waiting.swap(true, Ordering::Relaxed) {
            self.core.counters.rise(Gauge::ReleasesWaiting);
        }
        if let Some(plane) = &self.plane {
            plane.release_waits();
        }
        if let Some(shadowing) = &self.shadowing {
            if let Some(shadow) = shadowing.shadow.get() {
                shadow.release_waits();
            }
        }
    }

    /// The resources that alias its memory, where it is an exported surface's plane in place
    /// (`crate::handed::Aliases`).
    pub(crate) fn aliases(&self) -> Option<&Arc<Aliases>> {
        match &self._under {
            Some(Under::Surface { aliases, .. }) => aliases.as_ref(),
            _ => None,
        }
    }

    /// Whether it is a Direct3D 11 texture's plane (`Device::import_d3d11_surface`, on Windows).
    pub(crate) fn d3d11_plane(&self) -> bool {
        matches!(self._under, Some(Under::Surface { d3d11: true, .. }))
    }

    /// A surface plane's hand-over between the other API's queue family
    /// (`VK_QUEUE_FAMILY_EXTERNAL`, or `VK_QUEUE_FAMILY_FOREIGN_EXT` for a dma-buf's plane) and
    /// the runtime's queue family `family`, from and to the general layout, the first acquire
    /// included (for a Direct3D 11 plane, `VUID-VkImageMemoryBarrier-srcQueueFamilyIndex-12332`,
    /// `...-dstQueueFamilyIndex-12331`): its acquire (`acquire`), made visible to every later
    /// command, or its release, after every earlier command's writes. Direct3D 11 made its
    /// planes' memory, so it is the existing owner a first acquire takes it from, in the layout
    /// Vulkan implies for it outside Vulkan, general (section 12.5.2, Table 17); the undefined
    /// layout the image is made in is "a placeholder" (section 12.10.1), and naming it would let
    /// the move discard what Direct3D 11 wrote (section 12.5.1). An exported surface's plane was
    /// moved to the general layout and released at its making ([`making_move`](Self::making_move)), so its
    /// every acquire follows a release of its own. Recorded on the submit thread.
    pub(crate) fn handed(&self, family: u32, acquire: bool) -> vk::ImageMemoryBarrier2<'static> {
        let (stage, access) = crate::handed::masks(acquire);
        let other = match self._under {
            Some(
                Under::Surface { family, .. }
                | Under::Buffer {
                    family: Some(family),
                    ..
                },
            ) => family,
            _ => vk::QUEUE_FAMILY_EXTERNAL,
        };
        let barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(self.home)
            .new_layout(self.home)
            .image(self.image)
            .subresource_range(whole(self.aspects));
        match acquire {
            true => (barrier.src_queue_family_index(other))
                .dst_queue_family_index(family)
                .dst_stage_mask(stage)
                .dst_access_mask(access),
            false => (barrier.src_queue_family_index(family))
                .dst_queue_family_index(other)
                .src_stage_mask(stage)
                .src_access_mask(access),
        }
    }

    /// An exported surface's plane's move at its making (`crate::handed`), where it is still
    /// owed: from the undefined layout it is made in to its home layout, general, within the
    /// runtime's queue family, ahead of every later command, the making's release among them,
    /// which then names the general layout as its old and new layout, as each later hand-over
    /// does: a release's layouts are its acquire's (section 7.7.6). Recorded once, in the command
    /// buffer at the head of the submission that takes its make's upload, over memory rt made
    /// that no other API has touched yet: the other API's first access waits for that submission
    /// ([`Surface::wait_until_ready`](crate::Surface::wait_until_ready)), so the move discards
    /// nothing. `None` where an earlier making moved it. On the submit thread.
    pub(crate) fn making_move(&self) -> Option<vk::ImageMemoryBarrier2<'static>> {
        if self.homed.swap(true, Ordering::Relaxed) {
            return None;
        }
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let barrier = moved(self.image, whole(self.aspects), self.first, self.home)
            .src_stage_mask(all)
            .dst_stage_mask(all)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        Some(barrier)
    }

    /// For the device tests: its move from the layout it is made in to its home layout is still
    /// owed.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn owes_home(&self) -> bool {
        !self.homed.load(Ordering::Relaxed)
    }

    /// The image's move from the layout it is made in to its home layout, where no upload has
    /// recorded it yet: recorded once, by the upload that is to hold the image (a drawable's once
    /// for each acquire, [`Work::home`](crate::submit::Work::home)), with its zeroing between
    /// two moves where it has one ([`Zero`]). Under the work lock.
    pub(crate) fn homing(&self) -> Option<Homing> {
        // A surface's plane is moved, where it owes a move, by its making's command buffer
        // ([`making_move`](Self::making_move)).
        if self.shared() || self.homed.swap(true, Ordering::Relaxed) {
            return None;
        }
        // A drawable's image moves home at each acquire: from the present layout after a present.
        // The consumer waited for the acquire's fence, so the presentation engine's reads are
        // done and nothing earlier needs waiting for.
        let from_present = (self.drawable.as_ref())
            .is_some_and(|drawable| drawable.from_present.load(Ordering::Relaxed));
        let first = match from_present {
            true => vk::ImageLayout::PRESENT_SRC_KHR,
            false => self.first,
        };
        let every = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let barrier = |old, new| moved(self.image, whole(self.aspects), old, new);
        let Some(zero) = self.zero else {
            // Over a buffer's memory the bytes are the buffer's, which a change of layout keeps
            // (section 7.1.1) but a driver may write anew, beside what the host writes. By Mesa
            // 26.3.1's source RADV writes nothing for a linear image, nor does ANV up to Gfx12;
            // what ANV does on Xe2, and NVIDIA's driver, is not read.
            let first = barrier(first, self.home)
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(every);
            // Over a dma-buf's import, the acquire of the image and of the buffer's range under it
            // from the other side, in one barrier. Vulkan makes "the contents of the underlying
            // memory accessible" by an acquire, of which the undefined layout the image is made in
            // is "a placeholder" ("the layout specified as part of this transition will be the
            // true initial layout of the image", section 12.10.1): the general layout, the one a
            // hand-over of the runtime's names (`crate::handed`), in which a linear image and the
            // buffer are host-accessible aliases that read the bytes alike (section 12.11). No
            // image made with external memory info names the preinitialized layout. An acquire of
            // one alone would leave undefined "the contents of any portion of another resource
            // which aliases memory that is bound to" it.
            let Some(imported) = &self.imported else {
                return Some(Homing {
                    first,
                    buffer: None,
                    zero: None,
                    restore: None,
                });
            };
            let (buffer, offset, size) = (imported.buffer, imported.offset, imported.size);
            let Keep::Restore {
                rows,
                scratch,
                kind,
                class,
                shared,
            } = &imported.keep
            else {
                let first = first.old_layout(self.home);
                let family = self.core.family;
                let acquire = vk::BufferMemoryBarrier2::default()
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(every)
                    .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                    .dst_queue_family_index(family)
                    .buffer(buffer)
                    .offset(offset)
                    .size(size);
                return Some(Homing {
                    first: first
                        .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                        .dst_queue_family_index(family),
                    buffer: Some(acquire),
                    zero: None,
                    restore: None,
                });
            };
            // Over host memory's import, which has no other side to acquire from, the move out of
            // the undefined layout "may" discard the bytes (Vulkan 1.4, section 7.1.1): it comes
            // after a copy of the texels into the save block and before the copy of them back
            // (`crate::submit::Upload::home`), so it waits for the save's reads and the
            // write-back for it, in the submission the make runs and waits for
            // (`Device::texture`). From then on the image stays general, a host-accessible alias
            // of the buffer (section 12.11).
            let Some(scratch) = lock(scratch).take() else {
                unreachable!(
                    "an image moves home once, and its move home alone takes its save block"
                )
            };
            return Some(Homing {
                first: first
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE),
                buffer: None,
                zero: None,
                restore: Some(Restoring {
                    buffer,
                    offset,
                    rows: *rows,
                    scratch,
                    kind: *kind,
                    class: *class,
                    shared: Arc::clone(shared),
                }),
            });
        };
        // Cleared or copied over at home where that is the general layout, which every clear and
        // copy takes, and elsewhere in the transfer destination layout, then moved home: the
        // clears and copies are transfers (`VK_PIPELINE_STAGE_2_CLEAR_BIT` is in `ALL_TRANSFER`).
        // Intel's driver for Windows (a UHD Graphics 630 at 101.2140) leaves all samples but the
        // first of a multisample sRGB image as they were where the clear is in the transfer
        // destination layout and the image then moves to the general one.
        let transfer = match self.home {
            vk::ImageLayout::GENERAL => self.home,
            _ => self.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        };
        Some(Homing {
            first: barrier(first, transfer)
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE),
            buffer: None,
            zero: Some(Zeroing {
                image: self.image,
                aspects: self.aspects,
                zero,
                bytes: match zero {
                    Zero::Blocks(unwritten) => self.bytes + unwritten.len,
                    _ => self.bytes,
                },
                layout: transfer,
                home: barrier(transfer, self.home)
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(every),
            }),
            restore: None,
        })
    }

    /// Whether its move home copies from the zero source ([`Zero::Copy`]).
    pub(crate) fn copies_zeros(&self) -> bool {
        matches!(self.zero, Some(Zero::Copy { .. }))
    }

    /// Its move home is owed, recorded by the next upload that holds it ([`homing`](Self::homing)):
    /// a new image's, or a drawable's at each acquire. Under the work lock.
    pub(crate) fn owe_home(&self) {
        self.homed.store(false, Ordering::Relaxed);
    }

    /// The layout a copy names the image in, for `transfer`, its role's transfer layout: home,
    /// general, for an image whose move home starts preinitialized (a linear image over a buffer
    /// in place), which stays in a host-accessible layout through every use, copies included, so
    /// that it and the buffer are aliases that interpret their bytes alike (Vulkan's memory
    /// aliasing), and for an image at home in the general layout under unified image layouts
    /// (`Core::home`), which every copy uses there; `transfer` for any other image.
    pub(crate) fn copy_layout(&self, transfer: vk::ImageLayout) -> vk::ImageLayout {
        let in_place = self.first == vk::ImageLayout::PREINITIALIZED || self.imported.is_some();
        let unified =
            self.core.capabilities.unified_layouts && self.home == vk::ImageLayout::GENERAL;
        match in_place || self.shared() || unified {
            true => self.home,
            false => transfer,
        }
    }

    /// Whether the image's contents are its own, in memory of its own or placed in a heap: not one
    /// in place over a buffer, a surface plane's or an import's, whose bytes another reaches.
    fn contents_own(&self) -> bool {
        self.first == vk::ImageLayout::UNDEFINED && !self.surface() && self.imported.is_none()
    }

    /// Whether the image is a surface plane's in place ([`Device::new_exported_surface`]), which
    /// stays in the general layout through every copy, as the other API reads its bytes linearly.
    pub(crate) fn surface(&self) -> bool {
        matches!(self._under, Some(Under::Surface { .. }))
    }

    /// Whether another API shares its memory, which each submission that uses it hands over with it
    /// in the general layout ([`handed`](Self::handed)): a surface's plane, and an image in place
    /// over a dma-buf of a device's own memory (`crate::import`).
    pub(crate) fn shared(&self) -> bool {
        self.surface()
            || matches!(
                self._under,
                Some(Under::Buffer {
                    family: Some(_),
                    ..
                })
            )
    }

    /// Whether its textures read it as an attachment through the attachment feedback loop: it has
    /// the feedback usage, and each texture's second element names the feedback layout.
    fn looped(&self) -> bool {
        self.attachment_reads && self.shadowing.is_none()
    }

    /// Its shadow, made where it has none yet: an image of its format, extent, levels and layers,
    /// bound as a texture's image is, whose move from undefined to its home layout,
    /// shader-read-only (general under unified image layouts, `Core::home`), the upload of the
    /// next commit records, ahead of every command buffer
    /// committed after this returns. The shadow gauges rise with it. `None` for an image of no
    /// shadow.
    ///
    /// Err: [`Error::Vulkan`] where the image cannot be made or bound; [`Error::Quiesced`].
    fn shadow(&self) -> Result<Option<(vk::Image, vk::ImageUsageFlags)>, Error> {
        let Some(shadowing) = &self.shadowing else {
            return Ok(None);
        };
        let shadow = shadowing.shadow.ensure(|| self.shadowed(&shadowing.made))?;
        Ok(Some((shadow.image, shadow.usage)))
    }

    /// Its shadow of `made`, what [`Shadowing`] says it is made of ([`shadow`](Self::shadow)).
    fn shadowed(
        &self,
        (d, shape, plan): &(TextureDescriptor, Shape, Plan),
    ) -> Result<Arc<Image>, Error> {
        let core = &self.core;
        // SAFETY: the device is live, and the texture's plan checked the shadow's usage against
        // its image format query for the shape (`plan`).
        let (image, backing, bytes, usage, _, _) =
            unsafe { make(core, d, shape, plan, Bind::Pooled) }
                .map_err(|unmade| unmade.error(d))?;
        core.counters.rise(Gauge::Shadows);
        core.counters.rise_by(Gauge::ShadowBytes, bytes);
        let made = Arc::new(Image {
            core: Arc::clone(core),
            image,
            backing,
            bytes,
            sampled: None,
            storage: None,
            home: core.home(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            attachment_reads: false,
            positions: false,
            shadowing: None,
            shadow: true,
            resolving: None,
            aspects: self.aspects,
            format: plan.image_format(),
            usage,
            view_formats: plan.view_formats.clone(),
            cube: plan.cube,
            stand_ins: None,
            depth_resolved: OnceLock::new(),
            blocks: None,
            first: vk::ImageLayout::UNDEFINED,
            homed: AtomicBool::new(false),
            released: Mutex::new(None),
            waiting: AtomicBool::new(false),
            depth_zeros: AtomicU8::new(0),
            zero: None,
            imported: None,
            drawable: None,
            plane: None,
            _under: None,
        });
        core.work.home(core, &made)?;
        Ok(made)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        let released = (self.released.get_mut())
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let free = match self.shadow {
            true => Free::Shadow {
                image: self.image,
                backing: self.backing,
                bytes: self.bytes,
            },
            false => Free::Texture {
                views: [self.sampled, self.storage],
                image: self.image,
                backing: self.backing,
            },
        };
        self.core.pool.release_marked(&self.core, free, released);
        // After the release rose, so the gauge does not dip between the two.
        if *self.waiting.get_mut() {
            self.core.counters.fall(Gauge::ReleasesWaiting);
        }
    }
}

/// The memory an image is bound to.
#[derive(Clone, Copy)]
pub(crate) enum Backing {
    /// A place in a texture block.
    Placed(Place),
    /// An allocation of its own and what it took, counted in the textures' own bytes gauge.
    Own(vk::DeviceMemory, Took),
    /// A place in a block the image holds: a heap's range ([`Device::new_heap_texture`]), or a
    /// buffer's bytes ([`Buffer::new_texture`]).
    InBlock,
    /// The consumer's swapchain's ([`Device::new_drawable_texture`]): neither the image nor its
    /// memory is the runtime's to free.
    Drawable,
    /// A surface plane's own dedicated import: of the surface's dma-buf
    /// ([`Device::new_exported_surface`]), or of a Direct3D 11 texture's handle
    /// (`Device::import_d3d11_surface`, on Windows), of its bytes, counted in the surface imports
    /// gauges.
    Import(vk::DeviceMemory, u64),
    /// A texture over a dma-buf's buffer as an explicit `DRM_FORMAT_MOD_LINEAR` image: its own
    /// dedicated import of the dma-buf ([`explicit_import`]), counted in the over imports gauge
    /// and the blocks gauge, its pages the dma-buf's import's, counted there alone.
    OverImport(vk::DeviceMemory),
}

/// The unit of a copy between an image and bytes or another image: the aspect, an element's
/// bytes and the texels an element covers.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct CopyUnit {
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) bytes: u32,
    pub(crate) block: [u32; 2],
}

/// The texture's shape, from its descriptor.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    image_type: vk::ImageType,
    flags: vk::ImageCreateFlags,
    view_type: vk::ImageViewType,
    extent: [u32; 3],
    pub(crate) layers: u32,
}

impl Drop for TextureInner {
    fn drop(&mut self) {
        let core = &self.core;
        let attachments =
            (self.attachments.kept.get_mut()).unwrap_or_else(std::sync::PoisonError::into_inner);
        if !attachments.is_empty() {
            let views = attachments.drain(..).map(|a| a.view).collect();
            core.reaper.give(Job::Free(Free::AttachmentViews(views)));
        }
        for kind in self.lives() {
            (self.program).fall(&core.counters, kind);
        }
        // Its buffer keeps its image for a copy back.
        let mut kept = false;
        // A view's id and image are its parent's, which it keeps.
        if self.view.is_none() {
            if let Some(block) = self.copied_from() {
                core.copied_by_block.release(block);
            }
            if let Some(named) =
                (self.named.as_ref()).filter(|named| matches!(named.form, Form::Copied(_)))
            {
                core.counters.fall(Gauge::TexturesCopiedOver);
                match named.buffer.held().1 {
                    // Its buffer keeps its image where a copy back is owed, which the next
                    // submission makes (`crate::over::ManagedOvers`).
                    Some(_) => {
                        kept = named.buffer.over_entries().release(self.id);
                        if kept {
                            core.counters.count(Metric::ManagedOverReleases);
                            core.work.owe_back(&named.buffer);
                        }
                    }
                    None => {
                        core.copied_overs.fetch_sub(1, Ordering::Relaxed);
                    }
                }
            }
            core.ids.give_back(self.id);
            // An upload holds the image past the texture: the pending one's bound counts it, and
            // the reaper, off the work lock this drop may run under, has the release looked at
            // where one not yet submitted holds it (`Work::release`).
            if let Body::Image(image) = &self.body {
                if Arc::strong_count(image) > 1 {
                    core.work.released(image.bytes);
                    core.reaper
                        .give(Job::Released(Arc::downgrade(image), image.bytes));
                }
            }
        }
        let stencil = self.stencil.take();
        match (self.index, &self.body) {
            (Some(at), Body::Image(image)) => {
                // A two-plane RGB render target's second element holds its image of floats, once
                // a pass made it; a transient `Memoryless` colour target's holds its fallback.
                let floats = (self.planes.as_ref()).is_some_and(|p| p.floats.is_some());
                let fetched = match &self.transient_fetch {
                    Some(TransientFetch::Parent(fallback)) => fallback.get().is_some(),
                    _ => false,
                };
                let stencil = stencil.is_some();
                let second = image.attachment_reads || floats || fetched || stencil;
                let elements = (second, self.rows.is_some());
                core.pool.release(core, Free::TextureIndex(at, elements));
            }
            (Some(at), Body::Texels(_)) => core.pool.release(core, Free::TexelIndex(at)),
            (None, _) => {}
        }
        // After its elements, as a texture buffer's view goes.
        if let Some(rows) = &self.rows {
            core.pool.release(core, Free::RowsView(rows.view));
        }
        // After its elements: the view goes once nothing reaches it through them.
        if let Body::Texels(texels) = &self.body {
            core.pool.release(core, Free::TexelView(texels.view));
        }
        if let Some(view) = stencil {
            core.pool.release(core, Free::SideView(view));
        }
        // Its element is null, or another texture's: its view of the shadow goes before the
        // shadow, which its image holds.
        let shadow = (self.shadow.as_mut()).and_then(|shadow| shadow.view.take());
        if let Some(view) = shadow {
            core.pool.release(core, Free::SideView(view));
        }
        let beside = (self.shadow.as_mut()).and_then(|s| s.beside.take());
        let fetched = (self.shadow.as_mut())
            .and_then(|s| s.fetch.as_mut())
            .and_then(|f| f.placed.take());
        let placed = (beside.into_iter())
            .chain(fetched)
            .chain(self.units.take())
            .chain(self.resolved.take());
        for (element, view) in placed.chain(self.parts.take()) {
            core.pool.release(core, Free::Fetched(element, view));
        }
        // Its run's elements go null before its views go.
        let levels = (self.levels.take().into_iter())
            .chain(self.read_levels.take())
            .chain(self.words.take());
        // A converted texture's store run likewise, whose elements hold its planes' own storage
        // views: those go with the images, the chroma plane's, which the planes keep, after them.
        let store = (self.planes.as_mut()).and_then(|planes| planes.store_run.take());
        for run in levels.chain(store) {
            let LevelRun {
                first,
                levels,
                views,
                ..
            } = run;
            core.pool.release(core, Free::LevelElements(first, levels));
            if !views.is_empty() {
                core.pool.release(core, Free::LevelViews(views));
            }
        }
        // Last, after its elements and views: its image's release, wherever its last holder lets
        // it go, waits for the work committed by now and goes after these.
        if let Body::Image(image) = &self.body {
            // One its buffer keeps counts in `Gauges::managed_overs_released` until an upload
            // takes it (`crate::over::ManagedOvers`).
            if self.view.is_none() && !kept {
                image.release_waits();
            }
            let noted = Some(core.pool.reaching.noted());
            let mut released = lock(&image.released);
            *released = (*released).max(noted);
        }
    }
}

impl Device {
    /// `newTextureWithDescriptor:`, at `index`: an optimal image of the descriptor in device-local
    /// memory, placed in a texture block ([`Texture`]), which reads zero until written: the
    /// runtime's choice, where Metal does not say what a new texture holds (the module docs).
    /// `index` is given exactly where shaders reach the texture (shader-read or shader-write
    /// usage, or render-target usage of a colour pixel format, which a fragment function reads
    /// through its attachment; [`Refusal::TextureIndex`]), and is then an index of a live
    /// [`IndexClass::Texture`](crate::IndexClass::Texture) grant, whatever the usage. A colour
    /// render target shaders neither read nor write writes only its second element there, the
    /// one a draw reads it through as an attachment, and a slot that binds it reads Metal's nil
    /// texture. The texture's elements of set 1 are written before the call
    /// returns, and its image moved to its home layout ahead of every command buffer committed
    /// after it. Until the submission of the next commit nothing else holds the texture: released
    /// first, it is freed at once.
    ///
    /// An index another texture holds, a live one or one the program released that a command
    /// buffer not yet retired still holds, is taken at once, as Metal's later texture at a
    /// resource ID takes the ID: the new texture owns the index and its elements from then, and
    /// the earlier one's going, at its release or once its command buffers retire, touches
    /// neither. Work in flight must not use the index's elements then: Vulkan does not define
    /// that write. Keeping it away is the consumer's duty, not the program's, as Metal hands a
    /// released ID out again at once (seen on a Radeon Pro 5300M): a consumer keeps a released ID
    /// back from the program until every command buffer committed before the release has retired.
    /// Nothing checks it. Work in flight may read a released texture that still holds its index:
    /// its index, elements, views and image go once every command buffer committed before the release retired
    /// ([`Gauges::releases_waiting`](crate::Gauges::releases_waiting)), the index then on the
    /// block-maker thread's next pass, so that work reads it as it was. Metal leaves that read
    /// undefined: a program that released textures a frame in flight still sampled finished every
    /// run with no command buffer error on two Macs, with the answer it gave with the textures
    /// held on a Radeon Pro 5300M, and one a few channel levels off it, differing from run to run,
    /// on an Apple M3 Max. The runtime gives the first answer.
    ///
    /// A swizzle composes with the view's own component mapping. Shader-write usage writes the
    /// storage element where the device stores the format through a storage image without a
    /// format; elsewhere the texture has none, and a write through its index is dropped as
    /// through a nil texture. A multisampled texture has none on any device, as Metal's shaders
    /// only read one, so its image takes no storage usage and its sample counts are the device's
    /// for its other usages.
    ///
    /// An ASTC format of 8 bits a channel, linear or sRGB, that the device does not sample is made
    /// all the same, in every type Metal makes one in (2D, cube, an array of either, 3D), and so is
    /// an ETC2 or EAC one (2D, cube, an array of either): its blocks in memory of their own, which
    /// every copy moves, and an image the GPU unpacks them into behind each copy
    /// ([`Metrics::texture_unpacks`](crate::Metrics::texture_unpacks)), of 8-bit codes, or of 16-bit
    /// ones for EAC's 11-bit channels.
    ///
    /// Err: what Metal refuses ([`Refusal::TextureZeroExtent`], [`Refusal::TextureExtentForType`],
    /// [`Refusal::TextureCubeNotSquare`], [`Refusal::DepthStencilTextureType`],
    /// [`Refusal::TextureArrayLength`], [`Refusal::TextureLevelCount`],
    /// [`Refusal::TextureSampleCount`],
    /// [`Refusal::TextureSwizzleWithWrites`]); [`Refusal::TextureIndex`];
    /// [`Refusal::IndicesNotGranted`] for an index not granted; [`Limit::TextureSize`] and [`Limit::TextureSamples`] past the device's;
    /// [`Refusal::TextureBufferNotOverBuffer`] for a texture buffer's descriptor;
    /// [`Gap::TextureFormat`];
    /// [`Limit::MemoryAllocations`] where its memory would take the device past its count;
    /// [`Limit::HostMemory`] where its memory of its own, the host's on a device with unified
    /// memory or spilled out of device-local memory, would take the runtime's host memory past
    /// [`DeviceOptions::host_memory_limit`](crate::DeviceOptions::host_memory_limit);
    /// [`Error::Vulkan`] where the image or its memory cannot be made; [`Error::Quiesced`].
    pub fn new_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
    ) -> Result<Texture, Error> {
        self.texture(descriptor, Reach::Index(index), Source::Plain, None)
    }

    /// No Metal counterpart of its own: a texture as [`Device::new_texture`] makes it, of any
    /// usage, with no index of its own. Shaders reach it only through its views
    /// ([`Texture::new_texture_view`]), each with an index and elements of set 1 of its own, as
    /// each Metal texture has a `gpuResourceID` of its own. It is the one image under textures
    /// the consumer makes as its views: the textures Metal makes over one IOSurface plane
    /// (`newTextureWithDescriptor:iosurface:plane:`), for one. Copies, uploads and readbacks reach
    /// it as they reach any texture. Where Metal gives every texture an index, this one has none:
    /// its [`Texture::gpu_resource_id`] answers index 0, which a shader reads as Metal's nil
    /// texture, and where its usage reaches shaders, a bind of it to a function's texture slot is
    /// refused ([`Refusal::TextureWithoutIndex`]).
    ///
    /// Err: as [`Device::new_texture`], but for [`Refusal::TextureIndex`] and
    /// [`Refusal::IndicesNotGranted`].
    pub fn new_texture_for_views(&self, descriptor: &TextureDescriptor) -> Result<Texture, Error> {
        self.texture(descriptor, Reach::Views, Source::Plain, None)
    }

    /// `newTiledTextureWithDescriptor:offset:bytesPerRow:`, as [`Buffer::new_tiled_texture`]
    /// makes it, before the buffer's bytes are at hand on the device: a tiled texture of
    /// `descriptor` at `index` whose bytes [`Texture::set_tiled_source`] names later, before the
    /// commit of the first command buffer that uses it. A consumer that imports a guest's memory
    /// makes the texture when its guest does, and imports the pages of every texture a command
    /// buffer uses first at that commit, together. Its storage mode is Shared, as a tiled texture's
    /// over a Shared buffer is, whatever the descriptor's; its image, its levels and its fills are
    /// those of [`Buffer::new_tiled_texture`].
    ///
    /// What Metal reads and writes in the texture's buffer lies in the consumer's memory, not the
    /// runtime's: [`Texture::get_bytes`] and [`Texture::replace_region`] of the first level, and
    /// [`Texture::did_modify_data`], are refused ([`Refusal::TiledTextureSource`]). The consumer
    /// reads the guest's bytes itself; for a write it writes them, then names them again. A
    /// level past the first is the image's, as [`Buffer::new_tiled_texture`]'s is.
    /// [`Texture::import_contents`] and [`Texture::import_nothing`] serve it as any tiled texture:
    /// after the first it owes nothing and needs no bytes named, after the second it is as from
    /// its make.
    ///
    /// A commit of a command buffer whose encoders name the texture, or a view of it, before any
    /// bytes were named or contents given is refused, naming [`TiledSourceCause::Never`], and
    /// leaves the command buffer as it was: its
    /// [`tiled_textures_without_source`](crate::CommandBuffer::tiled_textures_without_source)
    /// lists them, and a commit after their naming goes. A texture given bytes once is never
    /// refused so. No Metal program causes it; it is the consumer's own order of calls.
    /// Encoders name a texture by binding it, by an attachment, by a copy or by a declaration
    /// ([`ResourceUsage`](crate::ResourceUsage)); a program that reaches one through its
    /// [`Texture::gpu_resource_id`] alone, with no declaration, which Metal asks for, is
    /// not listed, and as for every tiled texture its fill is not taken.
    ///
    /// Err: as [`Buffer::new_tiled_texture`], but for the buffer's and the rows' refusals, which
    /// [`Texture::set_tiled_source`] makes; as [`Device::new_texture`] for the image.
    pub fn new_tiled_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
    ) -> Result<Texture, Error> {
        over_format(descriptor)?;
        let d = TextureDescriptor {
            storage_mode: StorageMode::Shared,
            ..*descriptor
        };
        self.texture(&d, Reach::Index(index), Source::Fed, None)
    }

    /// `heapTextureSizeAndAlignWithDescriptor:`: the bytes and alignment a texture of
    /// `descriptor` takes in a heap ([`Device::new_heap_texture`]) on this device. They are the
    /// device's image's own memory requirements, not Metal's, so they differ by device: the size
    /// rounded up to, and the alignment raised to, the device's buffer-image granularity, so that
    /// a buffer placed by the same answers never shares a granularity page with the texture. The
    /// size is a multiple of 256 too: a device may keep data of its own after an image's texels and
    /// write it by whole lines of memory, past the size it answers (docs/runtime/TEXTURES.md).
    ///
    /// Every answer's alignment is at least the device's `nonCoherentAtomSize`, "the size and
    /// alignment in bytes that bounds concurrent access to host-mapped device memory": two
    /// resources placed by these answers and [`Device::heap_buffer_size_and_align`]'s never lie in
    /// one line of it, so what the CPU writes into one stays while the GPU writes the other
    /// (docs/runtime/MEMORY-GAPS.md).
    ///
    /// The answer is the same for every storage mode. On a device with unified memory
    /// ([`Device::has_unified_memory`]), a texture whose image does not take the Shared memory type
    /// is sized here and refused where it is placed in a Shared heap; elsewhere a Shared heap's
    /// texture is an image of its own, placed in the heap by these answers, as a `Stencil8` one of
    /// any heap is ([`Device::new_heap_texture`]).
    ///
    /// A texture of a compressed format whose blocks the runtime unpacks ([`Device::new_texture`])
    /// takes both of the heap, its image and its blocks behind it, and the answer is the two's.
    ///
    /// A texture buffer ([`TextureType::TextureBuffer`]) has no image: its answer is its texels'
    /// bytes, the width times a texel's, unrounded, at the largest of Metal's alignment of 16, the
    /// device's texel-buffer offset alignment for the format
    /// ([`Device::minimum_texture_buffer_alignment`]) and its `nonCoherentAtomSize`.
    ///
    /// Err: as [`Device::new_texture`], but for the index and allocation errors, and, for a
    /// texture buffer, as [`Buffer::new_texture`], but for the index and the buffer's layout;
    /// [`Gap::HeapTexture`] for an image the device requires an allocation of its own for, or
    /// that does not take the Private memory type.
    pub fn heap_texture_size_and_align(
        &self,
        descriptor: &TextureDescriptor,
    ) -> Result<SizeAndAlign, Error> {
        if descriptor.texture_type == TextureType::TextureBuffer {
            return self.heap_texels_fit(descriptor);
        }
        let (requirements, dedicated) = self.heap_image_requirements(descriptor)?;
        let private = MemoryClass::Private;
        heap_fit(self.core(), descriptor, private, &requirements, dedicated)
    }

    /// The memory requirements of the device's image of `descriptor`, and whether the device
    /// requires an allocation of its own for it.
    ///
    /// Err: as [`Device::heap_texture_size_and_align`], but for [`Gap::HeapTexture`].
    fn heap_image_requirements(
        &self,
        descriptor: &TextureDescriptor,
    ) -> Result<(vk::MemoryRequirements, bool), Error> {
        let (shape, plan, _) = self.prepare_plain(descriptor)?;
        plane_read(descriptor, &plan)?;
        let core = self.core();
        let (own, dedicated) = image_requirements(core, descriptor, &shape, &plan);
        // One held as its blocks lies in the heap with them, behind its image.
        if let Some(how) = plan.unpacked {
            let (both, _) = blocks::behind(core, own, (descriptor, shape.layers), how);
            return Ok((both, dedicated));
        }
        // A texture with a second plane lies in the heap with it, after its own image
        // ([`plane_offset`]).
        let Some(second) = plan.second_of(descriptor) else {
            return Ok((own, dedicated));
        };
        let (plane, apart) = image_requirements(core, descriptor, &shape, &second);
        let both = vk::MemoryRequirements {
            size: plane_offset(&own, &plane) + plane.size,
            alignment: own.alignment.max(plane.alignment),
            memory_type_bits: own.memory_type_bits & plane.memory_type_bits,
        };
        Ok((both, dedicated || apart))
    }

    /// For the device tests: whether the device's image of `d` takes the memory type of `class`
    /// with no allocation of its own, as a texture in a heap of `class` asks.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn heap_image_fits(&self, d: &TextureDescriptor, class: MemoryClass) -> bool {
        self.heap_image_requirements(d)
            .is_ok_and(|(requirements, dedicated)| {
                !dedicated && !requirements.memory_type_bits & self.core().placed_types(class) == 0
            })
    }

    /// For the device tests: the bytes of the device's image of `d` (its memory requirements'
    /// size), and whether the device requires an allocation of its own for it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn image_bytes(&self, d: &TextureDescriptor) -> Result<(u64, bool), Error> {
        let (requirements, dedicated) = self.heap_image_requirements(d)?;
        Ok((requirements.size, dedicated))
    }

    /// `minimumLinearTextureAlignmentForPixelFormat:`: the device's linear row rounding, the
    /// smallest power of two from the format's texel bytes to 4,096 at which the device lays the
    /// rows of a linear image of the format, of every width tried, at the row rounded up to it;
    /// the largest over reading, reading and rendering, and reading and a shader's writes, where
    /// the device makes such an image; Metal's 16 where no candidate holds, so that a texture of
    /// the format over a buffer is never in place. The device answers: each image is made, read
    /// with `vkGetImageSubresourceLayout` and destroyed, never bound, once per format for the
    /// device's life. The answer differs by device, as Metal's does by GPU, and is below Metal's 16
    /// on a device that lays a linear row at the row itself.
    ///
    /// A texture over a buffer ([`Buffer::new_texture`]) whose pitch is its row rounded up to the
    /// answer is in place where its place in the buffer's memory is also a multiple of the linear
    /// image's memory alignment (`VkMemoryRequirements::alignment`), which the answer does not
    /// include; at any other place it is copied.
    ///
    /// Err: [`Gap::TextureFormat`] for a format no texture is made of.
    pub fn minimum_linear_texture_alignment(
        &self,
        pixel_format: PixelFormat,
    ) -> Result<u64, Error> {
        let core = self.core();
        if let Some(&answer) = lock(&core.linear_alignments).get(&pixel_format) {
            return Ok(answer);
        }
        let read = TextureUsage::SHADER_READ;
        let usages = [
            read,
            read | TextureUsage::RENDER_TARGET,
            read | TextureUsage::SHADER_WRITE,
        ];
        let mut answer = None;
        for usage in usages {
            let at = |width| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pixel_format, width, 3);
                d.usage = usage;
                d
            };
            // One plan of the usage serves every width: a plan reads the extent only against the
            // device's limits, and every width here is within the least maximum extent the image
            // format query may answer for a 2D image that is not cube-compatible (Vulkan's
            // "Allowed Extent Values": `maxImageDimension2D`, at least 4,096). The widest is
            // planned.
            let plan = match self.prepare_over(&at(LINEAR_WIDTHS[LINEAR_WIDTHS.len() - 1])) {
                Ok((_, plan, _)) => plan,
                Err(error) if usage == read => return Err(error),
                Err(_) => continue,
            };
            let Some(unit) = plan.unit.filter(|unit| unit.block == [1, 1]) else {
                continue;
            };
            let texel = u64::from(unit.bytes);
            let mut rows = Vec::with_capacity(LINEAR_WIDTHS.len());
            for width in LINEAR_WIDTHS {
                let d = at(width);
                let shape = match own_checks(&d) {
                    Ok((shape, _)) => shape,
                    Err(error) if usage == read => return Err(error),
                    Err(_) => break,
                };
                let Some((layout, _)) = linear_layout(core, &d, &shape, &plan) else {
                    break;
                };
                rows.push((u64::from(width * unit.bytes), layout.row_pitch));
            }
            if rows.len() < LINEAR_WIDTHS.len() {
                continue;
            }
            answer = answer.max(linear_rounding(&rows, texel));
        }
        let answer = answer.unwrap_or(16);
        lock(&core.linear_alignments).insert(pixel_format, answer);
        Ok(answer)
    }

    /// For the device tests: [`Device::minimum_linear_texture_alignment`]'s answer as it was
    /// reached before one plan of a usage served every width, a plan of each width, with no
    /// answer kept: the reference its answer is compared with.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn linear_texture_alignment_by_width(
        &self,
        pixel_format: PixelFormat,
    ) -> Result<u64, Error> {
        let core = self.core();
        let read = TextureUsage::SHADER_READ;
        let usages = [
            read,
            read | TextureUsage::RENDER_TARGET,
            read | TextureUsage::SHADER_WRITE,
        ];
        let mut answer = None;
        for usage in usages {
            let mut rows = Vec::with_capacity(LINEAR_WIDTHS.len());
            let mut texel = 1;
            for width in LINEAR_WIDTHS {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pixel_format, width, 3);
                d.usage = usage;
                let (shape, plan) = match self.prepare_over(&d) {
                    Ok((shape, plan, _)) => (shape, plan),
                    Err(error) if usage == read => return Err(error),
                    Err(_) => break,
                };
                let Some(unit) = plan.unit.filter(|unit| unit.block == [1, 1]) else {
                    break;
                };
                let Some((layout, _)) = linear_layout(core, &d, &shape, &plan) else {
                    break;
                };
                texel = u64::from(unit.bytes);
                rows.push((u64::from(width * unit.bytes), layout.row_pitch));
            }
            if rows.len() < LINEAR_WIDTHS.len() {
                continue;
            }
            answer = answer.max(linear_rounding(&rows, texel));
        }
        Ok(answer.unwrap_or(16))
    }

    /// No Metal counterpart, as Metal makes every texture over a buffer in place:
    /// [`Buffer::texture_copy_cause`] of a buffer that is not made, over memory the runtime does not
    /// hold (`buffer`): whether [`Buffer::new_texture`] of `descriptor` at `offset`, rows
    /// `bytes_per_row` apart, over that buffer would make the texture in place, `None`, or the
    /// cause its copies would count under and [`Buffer::new_texture_in_place`] refuse it for. So a
    /// caller asks before it imports memory for a texture. One code decides both calls' answers. It
    /// imports, binds and records nothing; it makes and destroys unbound linear images, one, or up
    /// to two more while none lies in place, and none where the kind of memory or a query decides.
    ///
    /// The one kind of memory it answers for is an import of host memory
    /// ([`PlannedMemory::HostMemory`]). The buffer is a Shared one ([`Device::new_buffer`]), or a
    /// Managed one where [`Device::has_unified_memory`] is true; a Managed buffer with a device copy
    /// lies in the runtime's own memory, which the call does not answer for. The descriptor's
    /// storage mode is not read, as the texture takes its buffer's.
    ///
    /// What each cause depends on, so that a caller may keep an answer; the descriptor is its pixel
    /// format, usage, width, height and swizzle:
    /// - [`OverCause::HostMemory`], [`OverCause::LinearFeatures`] and [`OverCause::ViewStorage`]:
    ///   the descriptor alone; on a device without unified memory every descriptor is `HostMemory`.
    /// - [`OverCause::Pitch`]: the descriptor and `bytes_per_row`; no offset and no length. Where the
    ///   device lays the image at another pitch without an optional usage of the runtime's own than
    ///   with it, another place may still take the image with it.
    /// - [`OverCause::RenderReach`]: the descriptor, `bytes_per_row` and the buffer's length less
    ///   `offset`; neither the buffer's offset in its block nor the block's length. It is a render
    ///   target's alone (Metal's unknown usage included), whose image's bytes pass its height of
    ///   rows or the buffer's bytes from `offset` on: from a height of rows on, more bytes change
    ///   nothing, and a refusal holds for every fewer.
    /// - [`OverCause::Alignment`]: the descriptor and the buffer's offset plus `offset`, modulo the
    ///   image's memory alignment; no length.
    /// - [`OverCause::ImageMemory`]: the descriptor, the buffer's offset plus `offset`, and the
    ///   block's length.
    ///
    /// The first that holds, in that order, is the answer. No other cause comes back.
    ///
    /// After `None`, [`Buffer::new_texture_in_place`] over the import still refuses for one cause,
    /// [`OverCause::ImageMemory`], where the driver offers that pointer no memory type the image
    /// takes though it may offer another pointer one: the answer takes every type an import of that
    /// length may have. The import itself may fail (its pointer's alignment, or the driver's
    /// refusal of those pages), and so may the make, for want of memory or as
    /// [`Buffer::new_texture_in_place_fenced`] says of its restore.
    ///
    /// Err: as [`Device::import_host_memory`] of the length; as [`Device::new_buffer`] of the
    /// buffer's range; as [`Buffer::new_texture`] of the descriptor and the rows, but for its
    /// index's refusals.
    pub fn texture_copy_cause(
        &self,
        buffer: PlannedBuffer,
        descriptor: &TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Option<OverCause>, Error> {
        let ground = Ground::planned(self.core(), buffer)?;
        let d = TextureDescriptor {
            storage_mode: StorageMode::Shared,
            ..*descriptor
        };
        self.over_cause(&d, &ground, (offset, bytes_per_row))
    }

    /// For the device tests: the memory alignment of the device's linear image of `d`, `None`
    /// where it makes none.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn linear_memory_alignment(&self, d: &TextureDescriptor) -> Option<u64> {
        let (shape, plan, _) = self.prepare_over(d).ok()?;
        linear_layout(self.core(), d, &shape, &plan).map(|(_, needs)| needs.alignment)
    }

    /// For the device tests: the bytes from its first texel that the device's linear image of `d`
    /// advertises for its subresource (`VkSubresourceLayout::size`), `None` where it makes none.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn linear_subresource_size(&self, d: &TextureDescriptor) -> Option<u64> {
        let (shape, plan, _) = self.prepare_over(d).ok()?;
        linear_layout(self.core(), d, &shape, &plan).map(|(layout, _)| layout.size)
    }

    /// For the device tests: does the linear image take the memory type of
    /// the buffer's GPU bytes? A Managed buffer can have a separate copy.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn linear_takes_buffer_memory(
        &self,
        buffer: &Buffer,
        d: &TextureDescriptor,
    ) -> Option<bool> {
        let d = buffer.over_descriptor(d);
        let (shape, plan, _) = self.prepare_over(&d).ok()?;
        let (_, needs) = linear_layout(self.core(), &d, &shape, &plan)?;
        Some(needs.memory_type_bits & Ground::of(self.core(), buffer).memory_types != 0)
    }

    /// For the device tests: the device's image format query of the optimal image of a texture of
    /// `d` that a draw reads as an attachment of its own pass, as [`planned`] asks it, and the same
    /// query changed one part at a time, each named, with whether the device makes the image at
    /// the texture's sample count. On a device with the attachment feedback loop: the image with
    /// the feedback usage (`planned`), without the storage usage (`without storage`), listing its
    /// format and its sRGB twin alone (`two formats`, where the format has a twin), and listing
    /// none, not mutable (`no list`). On one without it: the image (`planned`), and its shadow
    /// (`shadow`, [`SHADOW_USAGE`]). Empty where the device makes no texture of `d`.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn attachment_read_queries(
        &self,
        d: &TextureDescriptor,
    ) -> Vec<(&'static str, bool)> {
        let Ok((shape, plan, _)) = self.prepare(d) else {
            return Vec::new();
        };
        let core = self.core();
        let feedback = vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        // The usage `planned` asks first: the uses' and the sampled usage, without what its
        // answers add or take away.
        let usage = (plan.usage | vk::ImageUsageFlags::SAMPLED)
            & !(feedback | vk::ImageUsageFlags::INPUT_ATTACHMENT);
        let takes = |query: &crate::facts::ImageQuery| {
            (core.image_format_properties(query))
                .is_some_and(|p| p.sample_counts.contains(plan.samples))
        };
        let planned = plan.query(&shape, vk::ImageTiling::OPTIMAL, usage, plan.flags(&shape));
        if !core.capabilities.feedback_loop {
            let shadow = crate::facts::ImageQuery {
                usage: SHADOW_USAGE,
                ..planned.clone()
            };
            return vec![("planned", takes(&planned)), ("shadow", takes(&shadow))];
        }
        let looped = crate::facts::ImageQuery {
            usage: usage | feedback,
            ..planned
        };
        let mut answers = vec![("planned", takes(&looped))];
        let unstored = crate::facts::ImageQuery {
            usage: looped.usage & !vk::ImageUsageFlags::STORAGE,
            ..looped.clone()
        };
        answers.push(("without storage", takes(&unstored)));
        let twin = formats::srgb_sibling(d.pixel_format).and_then(formats::direct_format);
        if let Some(twin) = twin {
            let two = crate::facts::ImageQuery {
                flags: looped.flags | vk::ImageCreateFlags::MUTABLE_FORMAT,
                view_formats: vec![plan.format, twin.into()],
                ..looped.clone()
            };
            answers.push(("two formats", takes(&two)));
        }
        let unlisted = crate::facts::ImageQuery {
            flags: looped.flags & !vk::ImageCreateFlags::MUTABLE_FORMAT,
            view_formats: Vec::new(),
            ..looped
        };
        answers.push(("no list", takes(&unlisted)));
        answers
    }

    /// `MTLHeap`'s `newTextureWithDescriptor:`, at `index`: a texture as [`Device::new_texture`]
    /// makes it, its image bound at `offset` in `heap`, where the consumer's own placement put it
    /// by [`Device::heap_texture_size_and_align`]. Nothing is allocated, and the bytes are those
    /// the heap's memory holds there, as Metal's heap textures are not zeroed. Textures may alias
    /// one another and the heap's buffers, as Metal's aliasable heap resources do; what one reads
    /// after another wrote is undefined, as in Metal. Its uses take the heap's id in the compute
    /// encoders' hazard sets, as a heap buffer's do ([`Device::new_heap_buffer`]). The texture
    /// holds the block.
    ///
    /// The heap's block is Private or Shared, as Metal's heap is: in either, the image is the
    /// device's optimal one. In a Private heap, and in a Shared heap on a device with unified
    /// memory ([`Device::has_unified_memory`]: an integrated GPU or a CPU device), it is bound in
    /// the block's memory. On a device without it, whose Shared memory is system memory the device
    /// reaches across its bus, a Shared heap's texture is an image of its own in device memory, as
    /// [`Device::new_texture`] makes one, and its range in the heap is left unused: it allocates,
    /// it aliases nothing in the heap, and its bytes are its own, not zeroed, as Metal's heap
    /// textures are not; its place in the heap is checked as one in the heap's memory is, and its
    /// uses take the heap's id as one there does (docs/runtime/TEXTURE-GAPS.md). So is a `Stencil8`
    /// texture, in a heap of either class on every device: no stencil image lies on bytes that held
    /// anything else. The host reaches a Shared heap's texture as any texture's, through
    /// [`Texture::replace_region`] and [`Texture::get_bytes`], whose copies go through the GPU;
    /// where it lies in the block, the block's mapping over the image holds the device's own
    /// layout, which Metal's texture states nothing of. A descriptor of `Memoryless` storage, which
    /// Metal's heap takes whatever the heap's own mode, is an image of its own in a heap of either
    /// class, as that Shared heap's texture is, at any `offset`, past the heap's end too: plain
    /// Metal's takes none of its heap and is made at any offset of a placement heap (the consumer's
    /// answers for it, its `heapOffset`, `isAliasable` and the heap's used size, are the crate's
    /// README's).
    ///
    /// A texture buffer ([`TextureType::TextureBuffer`]) is made in place in the heap's bytes, as
    /// Metal's is: a buffer of its texels' bytes is placed at `offset` as
    /// [`Device::new_heap_buffer`] places one, and the texture buffer is made over it as
    /// [`Buffer::new_texture`] makes one at the buffer's first byte, its texels laid one after
    /// another from `offset`. In either heap class, its bytes are the ones the heap's buffers
    /// placed over them read and write. Where Metal answers its `buffer` with nil, the texture
    /// buffer is no buffer of the consumer's ([`TextureBacking::Texture`]); the buffer it is
    /// over counts in [`Gauges::buffers`](crate::Gauges::buffers) while the texture lives.
    ///
    /// Err: as [`Device::new_texture`], but for [`Refusal::TextureBufferNotOverBuffer`], a texture
    /// buffer's errors being [`Buffer::new_texture`]'s; [`Error::NoSuchBlock`] for a block the
    /// consumer does not hold; [`Gap::HeapTexture`] for an image in an exported block
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block)) but a `Stencil8` one's,
    /// or, on a device with unified memory, in an imported one
    /// ([`Device::import_host_memory`](crate::Device::import_host_memory), and on Unix
    /// `Device::import_dma_buf` and `Device::import_dma_bufs`; on a device without it, a texture in
    /// an imported block, a Shared one, is an image of its own as in any Shared heap), or an image
    /// the device requires an allocation of its own for or that does not take the memory type of
    /// the block's class (the Private or the Shared type; for an image of its own, as
    /// [`Device::heap_texture_size_and_align`]); [`Refusal::HeapTexturePlace`] for a heap range
    /// that leaves its block, or a texture that does not fit in the heap at `offset` or is not
    /// aligned there as the device requires ([`Device::heap_texture_size_and_align`]). A
    /// `Memoryless` descriptor's texture, an image of its own whose place is not checked, takes
    /// none of these but [`Error::NoSuchBlock`].
    pub fn new_heap_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        heap: HeapRange,
        offset: u64,
    ) -> Result<Texture, Error> {
        if descriptor.texture_type == TextureType::TextureBuffer {
            return self.heap_texels(descriptor, Reach::Index(index), heap, offset);
        }
        let source = self.heap_source(descriptor, heap, offset)?;
        self.texture(descriptor, Reach::Index(index), source, None)
    }

    /// `MTLHeap`'s `newTextureWithDescriptor:offset:`, for a texture reached through its views
    /// alone: a texture as [`Device::new_texture_for_views`] makes it, its image bound at `offset`
    /// in `heap` as [`Device::new_heap_texture`] binds one, by the same rule. Nothing is allocated,
    /// and the bytes are those the heap's memory holds there, but for a Shared heap's texture on a
    /// device without unified memory and any heap's `Stencil8` one, images of their own as
    /// [`Device::new_heap_texture`] makes them; its uses, and its views', take the heap's id in the
    /// compute encoders' hazard sets, and the texture holds the block. Where Metal's heap texture
    /// has a `gpuResourceID` of its own, this one has none, as [`Device::new_texture_for_views`]
    /// says: shaders reach it through its views ([`Texture::new_texture_view`]) alone. A texture
    /// buffer is made in the heap's bytes as [`Device::new_heap_texture`] makes one; it has no
    /// views, so no shader reaches it.
    ///
    /// Err: as [`Device::new_texture_for_views`]; [`Error::NoSuchBlock`], [`Gap::HeapTexture`]
    /// and [`Refusal::HeapTexturePlace`] as [`Device::new_heap_texture`].
    pub fn new_heap_texture_for_views(
        &self,
        descriptor: &TextureDescriptor,
        heap: HeapRange,
        offset: u64,
    ) -> Result<Texture, Error> {
        if descriptor.texture_type == TextureType::TextureBuffer {
            return self.heap_texels(descriptor, Reach::Views, heap, offset);
        }
        let source = self.heap_source(descriptor, heap, offset)?;
        self.texture(descriptor, Reach::Views, source, None)
    }

    /// The source of a texture placed at `offset` in `heap`: the heap's block, which the consumer
    /// holds and which is a Private or Shared block of the pool's memory. On a device without
    /// unified memory (rule 2's unified-memory query, [`Device::has_unified_memory`]), a Shared
    /// heap's texture is an image of its own, its place in the heap checked against the size
    /// query's answers ([`Device::heap_texture_size_and_align`]) as an image in the heap's memory
    /// is against its own. So is a `Stencil8` one in any heap, on every device: one driver leaves
    /// in a stencil image, through a clear, values that come of what its bytes held before
    /// (docs/runtime/TEXTURE-GAPS.md), and the pool keeps those bytes the stencils' own
    /// (`crate::places::Sides`), which a heap's are not. A `Memoryless` descriptor's is an image of
    /// its own in any heap, at any offset, its place unchecked, as plain Metal's takes none of its
    /// heap.
    ///
    /// Err: [`Error::NoSuchBlock`]; for an image of its own, [`Device::heap_texture_size_and_align`]'s
    /// errors and [`Refusal::HeapTexturePlace`]; else [`Gap::HeapTexture`] for an exported block,
    /// whose memory is dedicated to its buffer (`VUID-vkBindImageMemory-memory-10926`), or an
    /// imported one, a Shared block of memory the consumer brought, which reaches here only on a
    /// device with unified memory.
    fn heap_source(
        &self,
        descriptor: &TextureDescriptor,
        heap: HeapRange,
        offset: u64,
    ) -> Result<Source<'static>, Error> {
        let block = self.heap_block(heap.block)?;
        // A memoryless texture takes none of its heap: plain Metal makes one at any offset of a
        // placement heap, past its end too (probe `memoryless_load_heap.m`).
        if descriptor.storage_mode == StorageMode::Memoryless {
            return Ok(Source::HeapOwn(block, heap));
        }
        let across = block.memory.class == MemoryClass::Shared && !self.core().unified_memory();
        if across || descriptor.pixel_format == PixelFormat::Stencil8 {
            let fit = self.heap_texture_size_and_align(descriptor)?;
            let (base, block_len) = (block.memory.base(), block.memory.len);
            heap_place(heap, offset, fit, base, block_len)?;
            return Ok(Source::HeapOwn(block, heap));
        }
        if block.memory.own.is_some() {
            return Err(Error::Unsupported(Gap::HeapTexture {
                pixel_format: descriptor.pixel_format,
            }));
        }
        Ok(Source::Heap(block, heap, offset))
    }

    /// A descriptor's checks, as Metal makes them, and what its texture is made of: the shape,
    /// the plan, and the usage taken.
    fn prepare(
        &self,
        descriptor: &TextureDescriptor,
    ) -> Result<(Shape, Plan, TextureUsage), Error> {
        let (shape, plan, usage) = self.prepare_plain(descriptor)?;
        Ok((shape, plan.unblocked(descriptor.pixel_format)?, usage))
    }

    /// [`prepare`](Self::prepare) of a texture in memory of the runtime's own or a heap's
    /// ([`Source::Plain`], [`Source::Heap`] and [`Source::HeapOwn`]), which alone may be held as its
    /// blocks (`Plan`'s `unpacked`).
    ///
    /// Err: as [`prepare`](Self::prepare), but for such a texture.
    fn prepare_plain(
        &self,
        descriptor: &TextureDescriptor,
    ) -> Result<(Shape, Plan, TextureUsage), Error> {
        let d = *descriptor;
        let (shape, usage) = own_checks(&d)?;
        let plan = plan(self.core(), &d, usage, &shape)?;
        Ok((shape, plan, usage))
    }

    /// [`prepare`](Self::prepare) of a texture whose image lies over a buffer or is a surface's
    /// plane, with the plan of an image of the texture's own format ([`Plan::own_format`]).
    ///
    /// Err: as [`prepare`](Self::prepare).
    fn prepare_over(
        &self,
        descriptor: &TextureDescriptor,
    ) -> Result<(Shape, Plan, TextureUsage), Error> {
        let (shape, plan, usage) = self.prepare(descriptor)?;
        Ok((shape, plan.own_format(), usage))
    }

    /// [`prepare`](Self::prepare) of a texture of the runtime's own that the samples of `aspect` of
    /// a multisample texture over `held` pass through, into it where `rendered`
    /// ([`Source::Passing`]).
    ///
    /// Err: as [`prepare`](Self::prepare).
    fn prepare_passing(
        &self,
        d: &TextureDescriptor,
        held: &Image,
        aspect: SampleAspect,
        rendered: bool,
    ) -> Result<(Shape, Plan, TextureUsage), Error> {
        let (shape, usage) = own_checks(d)?;
        let plan = Plan::passing(held, aspect, rendered, d.sample_count);
        let properties = (plan.passing_properties(self.core())).ok_or(Error::Unsupported(
            Gap::TextureFormat {
                pixel_format: d.pixel_format,
                cause: TextureFormatCause::ImageQuery,
            },
        ))?;
        size_within(shape.extent, shape.layers, &properties)?;
        if !properties.sample_counts.contains(plan.samples) {
            return Err(Error::Limit(Limit::TextureSamples {
                sample_count: d.sample_count,
                counts: properties.sample_counts.as_raw(),
            }));
        }
        Ok((shape, plan, usage))
    }

    /// No Metal counterpart of its making: the texture a `CAMetalDrawable` answers (`texture`),
    /// at `index`, over `image`, an image of the consumer's swapchain, made with `swapchain` on
    /// this device. The runtime never destroys the image or frees its memory: the consumer does,
    /// with its swapchain, once every command buffer that encoded into, acquired or presented the
    /// image has completed, and the move home of its last acquire with it, as the crate's guide
    /// says (Presenting, Destroying a swapchain); the texture's views may outlive the image. The
    /// texture's descriptor is a 2D texture of one level of the swapchain's image extent, its
    /// image's format the one the runtime holds the pixel format in, and its home layout, views,
    /// elements of set 1 and hazards a texture's of its usage, as [`Device::new_texture`] makes
    /// them. Its other-format views are [`Gap::TextureView`], and a draw that reads it as an
    /// attachment of its own pass is a [`Gap::Draw`], as the swapchain's image has no format list
    /// and no feedback usage.
    ///
    /// The image is the presentation engine's until the consumer acquires it: it is used from
    /// [`Texture::drawable_acquired`] (fence path) or
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) (binary
    /// semaphore path; see its safety contract) to the commit of the command buffer that presents
    /// it ([`CommandBuffer::present_drawable`](crate::CommandBuffer::present_drawable)), and then
    /// again after the next acquire. Encoding into the texture is not a use of the image, the
    /// commit is: encoders may be recorded before [`Texture::drawable_acquired`]. Metal hands a
    /// drawable out from `nextDrawable` and takes it back at its present; here the consumer owns
    /// the swapchain, the acquires and the presents.
    ///
    /// Err: what [`Device::new_texture`] refuses of the descriptor but the device's image format
    /// query, which the swapchain's creation answered; [`Refusal::DrawableDescriptor`] for a
    /// descriptor that is not a 2D texture of one level of the swapchain's image extent, or a
    /// swapchain of more than one array layer; [`Refusal::DrawableFormat`] for a swapchain of
    /// another image format; [`Refusal::DrawableUsage`] for a swapchain whose image usage lacks
    /// some of the texture's; [`Refusal::TextureIndex`], [`Refusal::IndicesNotGranted`] as
    /// [`Device::new_texture`]; [`Error::Vulkan`] where a view cannot be made.
    ///
    /// # Safety
    ///
    /// Vulkan's rules on a swapchain's images, which the runtime cannot check:
    ///
    /// - `image` is one of the images `vkGetSwapchainImagesKHR` gives of the swapchain made on
    ///   this device with `swapchain` (its `pNext` chain is not read), whose sharing takes the
    ///   device's queue family
    ///   ([`RawDevice::queue_family_index`](crate::RawDevice::queue_family_index)), and no
    ///   drawable texture is over it while this one lives. It is not acquired, or acquired and in
    ///   the undefined layout, as `vkGetSwapchainImagesKHR` gives it.
    /// - The image is used only while acquired, via [`Texture::drawable_acquired`] (after waiting
    ///   for the acquire's fence) or
    ///   [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) (following
    ///   its safety contract). On the fence path, encoders may be recorded into the texture before
    ///   the call; every command buffer that uses the texture is committed after it, and every CPU
    ///   copy ([`Texture::replace_region`], [`Texture::get_bytes`]) is made after it.
    /// - The swapchain is destroyed only once every command buffer that encoded into, acquired
    ///   ([`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable)) or
    ///   presented the texture has completed, each present of its image has completed, and (where
    ///   the last acquire used [`Texture::drawable_acquired`] without a committed present since) a
    ///   command buffer with commands committed after that acquire has completed; the texture is
    ///   not used after.
    pub unsafe fn new_drawable_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        image: vk::Image,
        swapchain: &vk::SwapchainCreateInfoKHR<'_>,
    ) -> Result<Texture, Error> {
        let d = *descriptor;
        let (shape, usage) = own_checks(&d)?;
        let extent = swapchain.image_extent;
        if d.texture_type != TextureType::Type2D
            || d.mipmap_level_count != 1
            || [d.width, d.height] != [extent.width, extent.height]
            || swapchain.image_array_layers != 1
        {
            return Err(Error::Refused(Refusal::DrawableDescriptor));
        }
        let core = self.core();
        let mut plan = form(core.translator.profile(), &d, usage)?.unblocked(d.pixel_format)?;
        if !plan.read {
            plan.sampled = None;
        }
        if plan.format != swapchain.image_format {
            return Err(Error::Refused(Refusal::DrawableFormat {
                pixel_format: d.pixel_format,
                held: plan.format.as_raw(),
                swapchain: swapchain.image_format.as_raw(),
            }));
        }
        let missing = plan.usage & !swapchain.image_usage;
        if !missing.is_empty() {
            return Err(Error::Refused(Refusal::DrawableUsage {
                missing: missing.as_raw(),
            }));
        }
        if reached(d.pixel_format, usage) != index.is_some() {
            return Err(Error::Refused(Refusal::TextureIndex { index }));
        }
        // Views of the image's own format take its whole usage, which the swapchain's creation
        // checked against the format (`VUID-VkSwapchainCreateInfoKHR-imageFormat-01778`).
        let mut made = Parts::default();
        // SAFETY: the image is the device's and bound (the caller's contract), of the plan's
        // format, and has the swapchain's usage, which includes the plan's.
        let views = unsafe { made.views(core, image, &shape, &plan, swapchain.image_usage) };
        if views.is_err() {
            // SAFETY: nothing else holds the views; `made` holds no image.
            unsafe { made.destroy(core) };
        }
        let (sampled, storage) = views?;
        // Without the loop, a colour render target whose swapchain gives its images the input
        // attachment usage is its own input in a render pass object's subpass, at home in the
        // general layout, the one such a pass renders it in (`crate::render_pass`).
        let inputs = !core.capabilities.feedback_loop
            && plan.aspects == vk::ImageAspectFlags::COLOR
            && (swapchain.image_usage).contains(
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::INPUT_ATTACHMENT,
            );
        let home = core.home(match plan.home {
            vk::ImageLayout::ATTACHMENT_OPTIMAL if inputs => vk::ImageLayout::GENERAL,
            home => home,
        });
        core.counters.rise(Gauge::Textures);
        let image = Arc::new(Image {
            core: Arc::clone(core),
            image,
            backing: Backing::Drawable,
            bytes: 0,
            sampled,
            storage,
            home,
            attachment_reads: false,
            positions: false,
            shadowing: None,
            shadow: false,
            resolving: None,
            aspects: plan.aspects,
            format: plan.format,
            usage: swapchain.image_usage,
            view_formats: Vec::new(),
            cube: false,
            stand_ins: None,
            depth_resolved: OnceLock::new(),
            blocks: None,
            first: vk::ImageLayout::UNDEFINED,
            // No move home until the consumer acquires it.
            homed: AtomicBool::new(true),
            released: Mutex::new(None),
            waiting: AtomicBool::new(false),
            depth_zeros: AtomicU8::new(0),
            imported: None,
            zero: None,
            drawable: Some(Drawable {
                turn: Mutex::new(TurnState {
                    turn: Turn::New,
                    generation: 0,
                }),
                from_present: AtomicBool::new(false),
            }),
            plane: None,
            _under: None,
        });
        // The texture's elements of set 1, written as it takes its index; a refusal frees the
        // views as `image` drops.
        let index = match index {
            Some(index) => {
                let sampled = sampled.map(|view| (view, home));
                // SAFETY: the texture's views are live; its image is in its home layout whenever
                // work uses it, from the upload after each acquire to its present.
                let owner = unsafe {
                    (core.arrays).place_texture(
                        &core.device,
                        &core.counters,
                        index,
                        (sampled, storage, None),
                        (None, None),
                    )
                }?;
                Some((index, owner))
            }
            None => None,
        };
        // A 4:2:2 texture counts live while it lives ([`Lives::Chroma`]).
        if plan.emulation == FormatEmulation::ChromaPairs {
            (self.program()).rise(&core.counters, Lives::Chroma);
        }
        let clear_converted = formats::clear_converted(d.pixel_format);
        let inner = TextureInner {
            kept_by: crate::kept::KeptBy::default(),
            core: Arc::clone(core),
            program: Arc::clone(self.program()),
            descriptor: d,
            body: Body::Image(image),
            format: plan.format,
            storage_reads: plan.storage_reads,
            alias: plan.alias,
            read_form: plan.read_form,
            views_usage: None,
            attachment_word: None,
            unit: plan.unit,
            index,
            word: plan.word,
            id: core.ids.take(),
            heap: None,
            place: None,
            named: None,
            fed: None,
            view: None,
            emulation: plan.emulation,
            unasked: None,
            declared: AtomicBool::new(false),
            lent: Mutex::default(),
            attachments: AttachmentViews::default(),
            shadow: None,
            levels: Made::default(),
            words: Made::default(),
            read_levels: Made::default(),
            two_plane: false,
            clear_converted,
            plain: false,
            plain_over: false,
            planes: None,
            rows: None,
            transient_fetch: None,
            stencil_values: Mutex::default(),
            stencil: Made::default(),
            units: PlacedView::default(),
            resolved: PlacedView::default(),
            parts: PartFetches::new(plan.natural.into()),
        };
        inner.note_extended();
        Ok(Texture {
            inner: Arc::new(inner),
            device: self.clone(),
        })
    }

    /// The cause a texture of `d` over the buffer of `ground` at `offset`, rows `bytes_per_row`
    /// apart, would count its copies under, as [`texture`](Self::texture) decides it: its checks
    /// ([`check_over`]), then its image's fit, as the making finds it ([`fit_over`],
    /// [`in_place_fit`]); `None` where it lies in place, and for a texture buffer, its descriptor
    /// unchecked but for its format.
    fn over_cause(
        &self,
        d: &TextureDescriptor,
        ground: &Ground,
        rows: (u64, u64),
    ) -> Result<Option<OverCause>, Error> {
        over_format(d)?;
        if d.texture_type == TextureType::TextureBuffer {
            return Ok(None);
        }
        let (shape, mut plan, usage) = self.prepare(d)?;
        let core = self.core();
        let laid = match check_over(core, d, &shape, &mut plan, ground, rows)? {
            Ok(laid) => laid,
            Err(cause) => return Ok(Some(cause)),
        };
        let fit = fit_over(core, (d, usage, &shape), &mut plan, ground, rows, laid, {
            // SAFETY: the device is live, and `plan` was checked against its image format query;
            // no image is bound.
            |plan, bind| unsafe { in_place_fit(core, d, &shape, plan, bind) }
        });
        match fit {
            Ok(_) => Ok(None),
            Err(Unmade::Unfit(cause)) => Ok(Some(cause)),
            Err(Unmade::Failed(error)) => Err(error),
        }
    }

    /// A texture of `descriptor`, reached as `reach` says, its image made as `source` says; over
    /// host memory's import in place, with `fence` around its restore ([`RestoreFence`]).
    fn texture(
        &self,
        descriptor: &TextureDescriptor,
        reach: Reach,
        source: Source<'_>,
        fence: Option<&mut dyn RestoreFence>,
    ) -> Result<Texture, Error> {
        self.texture_answered(descriptor, reach, source, fence, None)
    }

    /// [`Device::texture`]'s texture, answering as `answered` says where it is given: a texture
    /// over the first plane of a surface's two planes, made of that plane's descriptor, answers
    /// the texture's descriptor and word, and its index's second-plane element is its second
    /// plane's ([`Buffer::new_ycbcr_texture`]): a two-plane YCbCr texture's chroma plane, or the
    /// alpha plane of a texture of a format with a second plane of its own, which then holds no
    /// second image of its own.
    fn texture_answered(
        &self,
        descriptor: &TextureDescriptor,
        reach: Reach,
        source: Source<'_>,
        fence: Option<&mut dyn RestoreFence>,
        answered: Option<Answered>,
    ) -> Result<Texture, Error> {
        let d = *descriptor;
        let (shape, mut plan, usage) = match &source {
            Source::Passing(held, aspect, rendered) => {
                self.prepare_passing(&d, held, *aspect, *rendered)?
            }
            Source::Plain | Source::Heap(..) | Source::HeapOwn(..) => self.prepare_plain(&d)?,
            Source::Over(..) | Source::Fed => self.prepare(&d)?,
        };
        let (index, borrowed_index) = match reach {
            Reach::Index(index) if reached(d.pixel_format, usage) != index.is_some() => {
                return Err(Error::Refused(Refusal::TextureIndex { index }));
            }
            Reach::Index(index) => (index, None),
            Reach::Views => (None, None),
            Reach::TransientFallback(at) => (None, Some(at)),
        };
        let core = self.core();
        // A texture of a format with a second plane that shaders read or a pass renders holds the
        // plane in an image of its own ([`Image`]'s `plane`), made first, so that it frees itself
        // where the texture's own image fails: none lies over a buffer's bytes, where the plane is
        // a texture of its own over the surface's second plane (`answered`). In a heap it lies
        // past the texture's own image in its range ([`plane_offset`]), which reaches to its end
        // (`range_end`, from the range's first byte).
        let mut range_end = None;
        plane_read(&d, &plan)?;
        let plane = match plan.second_of(&d) {
            Some(_) if answered.is_some() => None,
            Some(_) if matches!(source, Source::Over(..) | Source::Fed) => {
                return Err(Error::Unsupported(Gap::TextureOverBuffer {
                    pixel_format: d.pixel_format,
                }));
            }
            Some(second) => {
                let bind = match &source {
                    Source::Heap(block, heap, offset) => {
                        let (own, _) = image_requirements(core, &d, &shape, &plan);
                        let (planed, _) = image_requirements(core, &d, &shape, &second);
                        let at = plane_offset(&own, &planed);
                        range_end = Some(at.saturating_add(planed.size));
                        Bind::Heap {
                            memory: block.memory.device_memory(),
                            class: block.memory.class,
                            base: block.memory.base(),
                            block_len: block.memory.len,
                            heap: *heap,
                            offset: offset.saturating_add(at),
                        }
                    }
                    _ => Bind::Pooled,
                };
                let zeroed = matches!(source, Source::Plain);
                Some(second_plane(core, &d, &shape, &second, bind, zeroed)?)
            }
            None => None,
        };
        // The blocks of a texture whose image is unpacked from them (`blocks`): in a heap they lie
        // past the image in its range, whose place is checked for both.
        let blocks = match (plan.unpacked, &source) {
            (None, _) => None,
            (Some(how), Source::Heap(block, heap, offset)) => {
                let of = (&d, shape.layers);
                let (own, dedicated) = image_requirements(core, &d, &shape, &plan);
                let (both, at) = blocks::behind(core, own, of, how);
                let memory = &block.memory;
                let fit = heap_fit(core, &d, memory.class, &both, dedicated)?;
                heap_place(*heap, *offset, fit, memory.base(), memory.len)?;
                range_end = Some(both.size);
                let first = heap.offset + offset + at;
                Some(Blocks::new(
                    core,
                    of,
                    how,
                    Some((Arc::clone(block), first)),
                )?)
            }
            (Some(how), _) => Some(Blocks::new(core, (&d, shape.layers), how, None)?),
        };
        // A heap's texture takes the heap's id in the hazard sets, and its image's first byte in
        // the heap's block is its placement's.
        let (heap_id, heap_at) = match &source {
            Source::Heap(_, heap, offset) => (
                Some(core.heap_ids.of(core, heap)),
                Some(heap.offset.saturating_add(*offset)),
            ),
            Source::HeapOwn(_, heap) => (Some(core.heap_ids.of(core, heap)), None),
            _ => (None, None),
        };
        // Over a buffer in place, the memory its image lies in (`check_over`), and what was read of
        // it for that, which holds a dma-buf's import while the image is made.
        let mut laid = None;
        let mut found = None;
        // Where it would not lie in place, whether it is the counted copy or refused.
        let unplaced = match &source {
            Source::Over(.., unplaced) => *unplaced,
            _ => Unplaced::Copy,
        };
        let fed = matches!(source, Source::Fed).then(Arc::<Fed>::default);
        let (named, first, home) = match &source {
            Source::Plain | Source::Passing(..) | Source::Heap(..) | Source::HeapOwn(..) => {
                (None, vk::ImageLayout::UNDEFINED, plan.home())
            }
            // As a tiled texture over a buffer, but for its rows, which its bytes' naming checks.
            Source::Fed => {
                let first = TextureDescriptor {
                    mipmap_level_count: 1,
                    ..d
                };
                over_texel(&first, &plan)?;
                if d.mipmap_level_count > 1 {
                    tiled_levels(core, &d, &plan)?;
                }
                (None, vk::ImageLayout::UNDEFINED, plan.home())
            }
            Source::Over(buffer, offset, bytes_per_row, _) => {
                let form = match unplaced {
                    // A tiled texture asks nothing of the linear image: its own image holds a copy.
                    // Its buffer's rows hold its first level, from which it makes the rest.
                    Unplaced::Tiled => {
                        let first = TextureDescriptor {
                            mipmap_level_count: 1,
                            ..d
                        };
                        let ground = Ground::of(core, buffer);
                        over_rows(&first, &plan, &ground, (*offset, *bytes_per_row))?;
                        if d.mipmap_level_count > 1 {
                            tiled_levels(core, &d, &plan)?;
                        }
                        Form::Tiled
                    }
                    Unplaced::Copy | Unplaced::Plane | Unplaced::Refuse => {
                        let (ground, rows) = (Ground::of(core, buffer), (*offset, *bytes_per_row));
                        let checked = check_over(core, &d, &shape, &mut plan, &ground, rows)?;
                        if let (Err(cause), Unplaced::Refuse) = (checked, unplaced) {
                            return Err(Error::Refused(Refusal::TextureNotInPlace { cause }));
                        }
                        laid = checked.ok();
                        found = Some(ground);
                        match checked {
                            Ok(_) => Form::InPlace,
                            Err(cause) => Form::Copied(cause),
                        }
                    }
                };
                let named = Named {
                    buffer: Arc::clone(buffer.object()),
                    place: BytesPlace {
                        offset: *offset,
                        bytes_per_row: *bytes_per_row,
                        bytes_per_image: 0,
                    },
                    form,
                    owed: (form == Form::Tiled).then(|| Arc::new(AtomicBool::new(true))),
                    surface: matches!(unplaced, Unplaced::Plane),
                };
                (Some(named), vk::ImageLayout::UNDEFINED, plan.home())
            }
        };
        let (mut named, mut first, mut home) = (named, first, home);
        let compressible = (found.as_ref())
            .filter(|_| laid.is_some())
            .and_then(|ground| ground.compressible);
        // A texture the runtime places reads zero until written ([`Zero`]): not one in a heap's
        // memory or over a buffer's bytes, nor one of its own that samples pass through, whose
        // every texel its first use writes.
        let placed = matches!(source, Source::Plain);
        // Over an import in place, the import's buffer and the image's offset in it, and, for an
        // explicit `DRM_FORMAT_MOD_LINEAR` image, the bytes from there its move home acquires; and
        // its texels' bytes from there.
        let mut acquired = None;
        let mut span = None;
        let mut texels = None;
        let (bind, mut block) = match (source, laid.zip(found.as_ref())) {
            (Source::Plain | Source::Passing(..) | Source::Fed, _) => (Bind::Pooled, None),
            (Source::Heap(block, heap, offset), _) => {
                let bind = Bind::Heap {
                    memory: block.memory.device_memory(),
                    class: block.memory.class,
                    base: block.memory.base(),
                    block_len: block.memory.len,
                    heap,
                    offset,
                };
                let at = heap.offset.saturating_add(offset);
                (
                    bind,
                    Some(Under::Heap {
                        block,
                        at: Some(at),
                    }),
                )
            }
            // An image of its own in device memory (`heap_source`): the texture holds the heap's
            // block, as one in it does.
            (Source::HeapOwn(block, _), _) => (Bind::Pooled, Some(Under::Heap { block, at: None })),
            // The counted copy, or a tiled texture.
            (Source::Over(..), None) => (Bind::Pooled, None),
            (Source::Over(buffer, offset, bytes_per_row, _), Some((laid, ground))) => {
                let over = over_bind(&d, usage, &plan, ground, (offset, bytes_per_row), laid);
                texels = Some(RowBytes {
                    bytes: u64::from(d.width) * over_texel(&d, &plan)?,
                    pitch: bytes_per_row,
                    count: d.height,
                });
                // The host reaches the image's memory too: general, from preinitialized, the
                // layout of bytes the host wrote. Over an import the image is made with the
                // import's handle, so undefined (`VUID-VkImageCreateInfo-pNext-01443`), and its
                // move home keeps the bytes by the import's means: a dma-buf's acquire names the
                // general layout; host memory's move comes between a save and a write-back
                // (`Image::homing`).
                home = vk::ImageLayout::GENERAL;
                if let Bind::InPlace { handle: None, .. } = over.bind {
                    first = vk::ImageLayout::PREINITIALIZED;
                }
                (acquired, span) = (over.acquired, over.span);
                let bound = matches!(over.bind, Bind::InPlace { dma_buf: None, .. });
                let under = Under::Buffer {
                    _buffer: Arc::clone(buffer.object()),
                    _import: ground.import.clone().filter(|_| bound),
                    family: ground.family,
                };
                (over.bind, Some(under))
            }
        };
        let pre_reads = plan.attachment_reads;
        let mut is_transient = false;
        let tr = (placed && answered.is_none() && borrowed_index.is_none())
            .then(|| transient_plan(core, &d, usage, &shape, &plan))
            .flatten();
        // Where the linear image with the feedback usage does not lie as the texture's bytes do,
        // the one without it may: a draw then reads it through its shadow (`Plan::linear_loop`).
        let mut made = match tr {
            Some(t) => match try_transient_then_ordinary(
                // SAFETY: the device is live, and `t` and `plan` were checked against their image
                // format queries; a heap's or a buffer's block is the device's, and the texture
                // holds it.
                || unsafe { make(core, &d, &shape, &t, Bind::Transient) },
                || unsafe { make(core, &d, &shape, &plan, bind) },
            ) {
                Ok((objects, true)) => {
                    (home, plan, is_transient) = (t.home(), t, true);
                    Ok(objects)
                }
                Ok((objects, false)) => Ok(objects),
                Err(error) => Err(error),
            },
            None => {
                // SAFETY: the device is live, and `plan` was checked against its image format query
                // (a retry's without the usages its query was asked with first); a heap's or a
                // buffer's block is the device's, and the texture holds it.
                let make = |plan: &Plan, bind| unsafe { make(core, &d, &shape, plan, bind) };
                match (laid, &found, &named) {
                    (Some(laid), Some(ground), Some(named)) => {
                        let rows = (named.place.offset, named.place.bytes_per_row);
                        let asked = (&d, usage, &shape);
                        let made = fit_over(core, asked, &mut plan, ground, rows, laid, make);
                        made.map(|(made, over)| {
                            span = over.span;
                            // The explicit image lies in an import of its own, and keeps none
                            // beneath the block.
                            let own = matches!(
                                over.bind,
                                Bind::InPlace {
                                    dma_buf: Some(_),
                                    ..
                                }
                            );
                            if let (true, Some(Under::Buffer { _import, .. })) = (own, &mut block) {
                                *_import = None;
                            }
                            made
                        })
                    }
                    _ => make(&plan, bind),
                }
            }
        };
        // Where the device's linear image does not take the texture's layout, an image of its own
        // that the submissions copy the bytes into and back, or, asked in place alone, none.
        if let (Err(Unmade::Unfit(cause)), Some(named)) = (&made, &mut named) {
            if let Unplaced::Refuse = unplaced {
                return Err(Error::Refused(Refusal::TextureNotInPlace { cause: *cause }));
            }
            named.form = Form::Copied(*cause);
            (first, home) = (vk::ImageLayout::UNDEFINED, plan.home());
            block = None;
            acquired = None;
            // SAFETY: as above.
            made = unsafe { make(core, &d, &shape, &plan, Bind::Pooled) };
        }
        let (image, backing, bytes, made_usage, sampled, storage) =
            made.map_err(|unmade| unmade.error(&d))?;
        // The import's range the image's memory is: its bytes from its place.
        let imported = acquired.map(|(buffer, offset)| Imported {
            buffer,
            offset,
            size: span.unwrap_or(bytes),
            keep: match (laid, &named, texels) {
                (Some(Laid::HostMemory), Some(named), Some(rows)) => Keep::Restore {
                    rows,
                    scratch: Mutex::new(None),
                    kind: OverCopyKind {
                        cause: OverCause::HostMemoryRestore,
                        pixel_format: d.pixel_format,
                        width: d.width,
                        height: d.height,
                        usage: d.usage,
                        bytes_per_row: named.place.bytes_per_row,
                    },
                    class: MemoryClass::Shared,
                    shared: Arc::default(),
                },
                _ => Keep::Acquire,
            },
        });
        core.counters.rise(Gauge::Textures);
        // A clear zeroes it in its move home; transient `Memoryless` attachments take no
        // `TRANSFER_DST` usage and owe no home clear.
        let zero = (placed && !is_transient).then(|| match &blocks {
            Some(blocks) => Zero::Blocks(blocks.unwritten()),
            None => Zero::of(&plan, d.mipmap_level_count, &shape),
        });
        // An image in place over a buffer is the buffer's linear image, which keeps its home,
        // general, as any other keeps its own, shader-read-only or general: a pass moves it from
        // there to the feedback layout and back where it took the feedback usage
        // (`Plan::linear_loop`).
        let laid_over = named.as_ref().is_some_and(|n| n.form == Form::InPlace);
        let resolved = laid_over && plan.linear_resolves;
        // A draw reads such an image through the feedback loop where it took the feedback usage,
        // on a device with the loop; else through its shadow, where the device makes one for the
        // linear image in place, as it does for the image of its own of a device without the loop
        // (`plan`).
        let looped = match laid_over {
            true => plan.linear_loop,
            false => core.capabilities.feedback_loop,
        };
        let attachment_reads =
            plan.attachment_reads && (looped || !laid_over || plan.shadow_offered(core, &shape));
        let shadowing = (attachment_reads && !looped).then(|| {
            Box::new(Shadowing {
                made: (d, shape, plan.shadow()),
                shadow: Made::default(),
            })
        });
        // In place in the runtime's own memory with no attachment usage, where the plan's optimal
        // image takes it, a pass resolves into such an image and copies it into the bytes.
        let own = laid_over && matches!(laid, Some(Laid::Own));
        let resolving = (own && !resolved && plan.resolves).then(|| {
            Box::new(Resolving {
                made: (d, shape, plan.resolved()),
                image: Mutex::new(None),
            })
        });
        // A heap's texture's image is placed among its heap's resources, linked with those whose
        // bytes meet its (`crate::alias`). Placed over another's bytes, it is unmoved: its first
        // use in the command stream moves it from undefined, after every command before it, and
        // no upload does.
        // A second plane lies past it in the range, and moves with it, to its own home layout.
        let place = (heap_id.as_ref().zip(heap_at)).map(|(heap, at)| {
            let moved = Moved {
                own: Homed {
                    image,
                    home,
                    aspects: plan.aspects,
                },
                plane: plane.as_ref().map(|plane| Homed {
                    image: plane.image,
                    home: plane.home,
                    aspects: plane.aspects,
                }),
            };
            let end = at.saturating_add(range_end.unwrap_or(bytes).max(bytes));
            // Its writes change the block's bytes unseen by the copies over buffers
            // (`crate::over::PrivateOvers`).
            if let Some(Under::Heap { block, .. }) = &block {
                block.unseen_writer(at, end);
            }
            Placement::new(heap, at, end, Some(moved))
        });
        let unmoved = place.as_ref().is_some_and(|place| place.unmoved());
        if let Some(plane) = plane.as_ref().filter(|_| unmoved) {
            plane.homed.store(true, Ordering::Relaxed);
        }
        let image = Arc::new(Image {
            core: Arc::clone(core),
            image,
            backing,
            bytes,
            sampled,
            storage,
            home,
            attachment_reads,
            positions: plan.positions,
            shadowing,
            shadow: false,
            resolving,
            aspects: plan.aspects,
            format: plan.image_format(),
            usage: made_usage,
            view_formats: plan.view_formats.clone(),
            cube: plan.cube,
            stand_ins: None,
            depth_resolved: OnceLock::new(),
            blocks,
            first,
            imported,
            // Unmoved, it owes the uploads no move (`crate::alias`).
            homed: AtomicBool::new(unmoved),
            released: Mutex::new(None),
            waiting: AtomicBool::new(false),
            depth_zeros: AtomicU8::new(match zero {
                Some(Zero::DepthStencil)
                    if plan.aspects.contains(vk::ImageAspectFlags::DEPTH)
                        && d.mipmap_level_count == 1
                        && shape.layers == 1 =>
                {
                    DEPTH_ZEROED
                }
                _ => 0,
            }),
            zero,
            drawable: None,
            plane,
            _under: block,
        });
        if let Some(place) = &place {
            place.imaged(&image);
        }
        // In place over host memory's import, the block its move home saves its texels in: taken
        // here, on the making's thread, rather than where the upload records the move, and given
        // back once that upload retires.
        if let Some(Imported {
            keep: Keep::Restore { rows, scratch, .. },
            ..
        }) = &image.imported
        {
            let memory = core.take_memory(MemoryClass::Private, rows.span(), Site::Texture)?;
            *lock(scratch) = Some(Arc::new(Block::new(memory, Arc::clone(core))));
        }
        let effective_index = index.or_else(|| borrowed_index.map(|(i, _)| i));
        let shadow = ShadowView::of(&image, &plan, effective_index, shape.view_type, whole);
        // The texture's element of set 2, a view of its second plane in that plane's home layout,
        // where its format is one Metal holds in two planes and a reader of set 2 reads the
        // element; elsewhere none, and the element stays null (`Arrays::place_texture`). The
        // readers, each of which reads the plane in its home layout:
        // - a function lowered for the texture, at a slot or a handle that reaches it
        //   (`LoweringInputs::two_plane_slots`, `two_plane_handles`), where shaders read the
        //   texture: its usage has `ShaderRead`, Metal's unknown usage among them;
        // - a draw's `[[color(n)]]` read of its attachment's alpha (`PushField::FetchedPlane`),
        //   where the plane is at home in the attachment feedback layout, as only the second image
        //   of a texture the device makes is (`Plan::plane_loop`): an alpha plane over a surface's
        //   bytes is read there through an element of its own ([`PlaneFetch`]);
        // - a pass's load of the planes into their image of floats
        //   (`YCbCrDraw::LoadRgb84442p` or `YCbCrDraw::LoadRgb84202p`).
        // The second plane over a surface's bytes is the element where its view is made: a
        // two-plane YCbCr texture's chroma plane through its own sampled view, the plane made with
        // shader-read usage, at home shader-read-only, for the first reader and the third; an
        // alpha plane through the view of its format's mapping (`Planes`'s `element`), made for
        // the first reader alone, of a texture shaders are made to read or read all the same
        // ([`unasked`]), as the second never reads it (`Buffer::new_ycbcr_texture`). A
        // view of that texture in its own format, where shaders read the view, is the first
        // reader through an element of its own, a view of the same alpha plane of the view's
        // levels and slices (`Texture::new_texture_view`). The
        // second image of a texture whose own image holds the first plane ([`Image`]'s `plane`)
        // is the element where it has a sampled view, made for the first reader or the second
        // (`Plan::second_plane`), and is not at home in the attachment layout, which no
        // sampled-image element may name (`VUID-VkWriteDescriptorSet-descriptorType-04149`): a
        // target shaders are not made to read, on a device with neither the attachment feedback
        // loop nor input attachments of the plane's format. A reader added later names itself
        // here, with the view it reads.
        let plane: Option<crate::arrays::Sampled> = (answered.as_ref())
            .and_then(|answered| {
                let planes = &answered.planes;
                let image = planes.plane.imaged();
                let view = match formats::second_plane(d.pixel_format) {
                    Some(_) => planes.element,
                    None => image.sampled,
                };
                view.map(|view| (view, image.home))
            })
            .or_else(|| {
                (image.plane.as_ref())
                    .filter(|plane| plane.home != vk::ImageLayout::ATTACHMENT_OPTIMAL)
                    .and_then(|plane| plane.sampled.map(|view| (view, plane.home)))
            });
        // A YCbCr texture's planes are written by its passes' store and by a function's write at a
        // slot, through their run of level elements (`TextureInner::planes_run`): its luma plane's
        // storage view is no element of its index, where a write through its resource ID would
        // store its red as the luma code (`TextureInner::stores`).
        let element_storage = storage.filter(|_| answered.is_none());
        // Over a buffer in an image of its own for its pitch, its rows, which its index's
        // texel-buffer elements hold ([`TexelRows`]).
        let rows = match (&named, index) {
            (Some(named), Some(_)) if answered.is_none() => TexelRows::of(core, &d, usage, named)?,
            _ => None,
        };
        // Its image is an encoder's to move and move home where nothing else uses it between the
        // encoder's commands. A texture with no index has none for its views.
        let own = image.imported.is_none()
            && fed.is_none()
            && (named.as_ref())
                .is_none_or(|named| named.owed.is_none() && !matches!(named.form, Form::Copied(_)));
        let unasked = sampled.and_then(|_| self::unasked(&plan, &d, home, (own, plane.is_some())));
        // The texture's elements of set 1, written as it takes its index; a refusal frees the
        // image as `image` drops, and the rows' view here.
        let index = match index {
            Some(index) => {
                let element = match plan.read {
                    true => sampled.map(|view| (view, home)),
                    false => sampled.zip(unasked),
                };
                let looped = sampled.filter(|_| image.looped());
                // SAFETY: the texture's views are live; its image, and a chroma plane's or its
                // second plane's, are in their home layouts whenever work uses them, the upload
                // of the next commit going first; a chroma plane is given only where the set
                // holds the second-plane array (`Buffer::new_ycbcr_texture`), and a second plane
                // is made only there (its format's mapping refuses it elsewhere); the rows' view
                // lives until the reaper frees it, once the texture's elements are null or
                // another object's.
                let placed = unsafe {
                    (core.arrays).place_texture(
                        &core.device,
                        &core.counters,
                        index,
                        (element, element_storage, plane),
                        (looped, rows.as_ref().map(TexelRows::views)),
                    )
                };
                match placed {
                    Ok(owner) => Some((index, owner)),
                    Err(error) => {
                        if let Some(rows) = &rows {
                            // SAFETY: no element holds the view, and nothing else has it.
                            unsafe { core.device.destroy_buffer_view(rows.view, None) };
                            core.counters.fall(Gauge::RowsViews);
                        }
                        return Err(error);
                    }
                }
            }
            None => None,
        };
        let views_usage = plan.own_views(image.usage);
        // A 4:2:2 texture counts live while it lives ([`Lives::Chroma`]).
        if plan.emulation == FormatEmulation::ChromaPairs {
            (self.program()).rise(&core.counters, Lives::Chroma);
        }
        // So does one whose second plane is its element of set 2 ([`Lives::TwoPlane`]),
        // where shaders are made to read it; another counts from the first read an encoder
        // declares of it ([`TextureInner::note_declared_read`]).
        let two_plane = index.is_some() && plane.is_some() && (plan.read || unasked.is_some());
        if two_plane && unasked.is_none() {
            (self.program()).rise(&core.counters, Lives::TwoPlane);
        }
        // A two-plane YCbCr texture answers its own descriptor and word, and its writes' form; its
        // copy unit is its luma plane's, which every copy of its bytes moves
        // ([`TextureObject::unit`]).
        let (descriptor, word, alias, planes) = match answered {
            Some(answered) => (
                answered.descriptor,
                answered.word.unwrap_or(plan.word),
                answered.alias,
                Some(answered.planes),
            ),
            None => (d, plan.word, plan.alias, None),
        };
        let clear_converted = formats::clear_converted(descriptor.pixel_format);
        let mut inner = TextureInner {
            kept_by: crate::kept::KeptBy::default(),
            core: Arc::clone(core),
            program: Arc::clone(self.program()),
            descriptor,
            body: Body::Image(image),
            format: plan.format,
            storage_reads: plan.storage_reads,
            alias,
            read_form: plan.read_form,
            views_usage,
            attachment_word: plan.attachment_word,
            unit: plan.unit,
            index,
            word,
            id: core.ids.take(),
            heap: heap_id,
            place,
            named,
            fed,
            view: None,
            emulation: plan.emulation,
            unasked,
            declared: AtomicBool::new(false),
            lent: Mutex::default(),
            attachments: AttachmentViews::default(),
            shadow,
            levels: Made::default(),
            words: Made::default(),
            read_levels: Made::default(),
            two_plane,
            clear_converted,
            plain: false,
            plain_over: false,
            planes,
            rows,
            stencil: Made::default(),
            units: PlacedView::default(),
            resolved: PlacedView::default(),
            parts: PartFetches::new(plan.natural.into()),
            transient_fetch: match borrowed_index {
                Some(at) => Some(TransientFetch::Fallback(at)),
                None if is_transient && index.is_some() && pre_reads => {
                    Some(TransientFetch::Parent(Made::default()))
                }
                None => None,
            },
            stencil_values: Mutex::default(),
        };
        (inner.plain, inner.plain_over) = inner.reads_plain();
        inner.note_extended();
        // Over a buffer of no device copy, the commands track what they write while it lives
        // (`crate::over`).
        let copied = (inner.named.as_ref()).filter(|named| matches!(named.form, Form::Copied(_)));
        if copied.is_some() {
            core.counters.rise(Gauge::TexturesCopiedOver);
        }
        if copied.is_some_and(|named| named.buffer.held().1.is_none()) {
            core.copied_overs.fetch_add(1, Ordering::Relaxed);
        }
        let texture = Texture {
            inner: Arc::new(inner),
            device: self.clone(),
        };
        if let Some(block) = texture.inner.copied_from() {
            core.copied_by_block.hold(block, &texture.inner);
        }
        // In place over host memory's import, its move home, between the save of its texels and
        // their write-back, runs in the submit thread's next submission, the runtime's own or,
        // in a batch of its own ahead of the group's command buffers (a part of its own, where an
        // upload in it uses memory another API shares), a group's, and the make waits for that
        // batch alone (`crate::submit`): Metal's make touches no bytes, and a CPU write to
        // them once the make returns is the program's, which no later submission, from any queue,
        // may revert.
        let shared = match &texture.inner.imaged().imported {
            Some(Imported {
                keep: Keep::Restore { shared, .. },
                ..
            }) => Some(Arc::clone(shared)),
            _ => None,
        };
        let restored = shared.is_some();
        // The waits below, whose making restores the bytes only once they ended, never would.
        if restored && crate::device::on_submit_thread(core) {
            return Err(Error::Refused(Refusal::WaitOnOwnThread));
        }
        // The caller's fence, on a restored make alone ([`RestoreFence`]): once the GPU work
        // already submitted completed, its `before`, ahead of the move home, since a commit from
        // another thread may carry the upload out as soon as the move is in it; its `after` as
        // `fenced` drops, once the write-back completed or the make failed after `before`. That
        // first wait's time counts in `Metrics::restoring_make_drain_nanos`.
        let mut drained = 0;
        let fenced = match fence {
            Some(fence) if restored => {
                let began = crate::host_time();
                core.done.wait(core, core.work.progress())?;
                drained = crate::host_time().saturating_sub(began);
                (fence.before())
                    .map_err(|reason| Error::Refused(Refusal::RestoreFenceRefused { reason }))?;
                Some(Fenced(fence))
            }
            _ => None,
        };
        if !unmoved {
            core.work.home(core, texture.inner.imaged())?;
            if let Some(plane) = &texture.inner.imaged().plane {
                core.work.home(core, plane)?;
            }
        }
        if texture.inner.imaged().imported.is_some() {
            core.counters.count(Metric::TexturesInPlaceOverImports);
        }
        if let Some(cause) = compressible {
            core.counters.count(cause);
        }
        // The wait for the restore, counted with the submissions not yet seen complete as it began
        // and whether the restore went ahead of a group's command buffers with uploads that use
        // memory another API shares, in a part of their own, which the submit thread set before
        // its `vkQueueSubmit2` (`Metrics::restoring_makes`). It returns once the batch completed
        // or the device is lost, a failed call made again (`crate::complete::Done::wait`): the
        // write-back of the host's bytes never runs after the make returns, an error included.
        if let Some(shared) = shared {
            let began = crate::host_time();
            let completed = core.done.completed();
            let value = core.work.flush();
            core.done.wait(core, value)?;
            let waited = crate::host_time().saturating_sub(began);
            let behind = shared.load(Ordering::Acquire);
            let submissions = value.saturating_sub(completed);
            (core.counters).restoring_make(drained, waited, submissions, behind);
        }
        drop(fenced);
        // Over a Managed buffer's device copy, its buffer keeps what Metal's Managed events owe it
        // (`crate::over::ManagedOvers`), once the move to its home layout goes ahead of every
        // later commit, a capture's copy in among them.
        if let (Some(buffer), Some((_, copy))) = (texture.managed_over(), texture.copied_over()) {
            let image = Arc::clone(texture.inner.imaged());
            (buffer.over_entries()).add(texture.inner.id, image, copy);
            core.work.list_over(buffer);
        }
        // Over a block no host write reaches, the submissions keep what changes its bytes
        // (`crate::over::PrivateOvers`).
        if let Some((buffer, copy)) = texture.copied_over().filter(|(_, copy)| copy.on_events) {
            core.work
                .private_over(&texture.inner, &copy, buffer.held().0);
        }
        Ok(texture)
    }
}

/// What a texture is made of, decided before anything is made.
#[derive(Clone)]
#[cfg_attr(test, derive(PartialEq))]
pub(crate) struct Plan {
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    samples: vk::SampleCountFlags,
    /// The sampled view's component mapping and aspect, where shaders read the texture or, for
    /// a colour render target, where a draw may read it as an attachment of its own pass
    /// ([`Plan::reads_attachments`]); `plan` drops it from a colour render target whose draws
    /// read no attachment through it.
    sampled: Option<(ComponentMapping, vk::ImageAspectFlags)>,
    natural: ComponentMapping,
    swizzled: bool,
    /// Whether shaders read the texture: its sampled view is its sampled-texture element. A
    /// colour render target not read has the view for its second element alone, and its element
    /// stays the null one, which a slot that binds it reads as Metal's nil texture.
    read: bool,
    /// Whether the texture has a storage view.
    storage: bool,
    /// The storage alias of a texture made for shader writes whose own format the device does not
    /// store through a storage view ([`stores`]; [`storage_alias`]), which the image lists and is
    /// extended for. The texture has no storage element at its resource ID's index, but for a
    /// padded 10-bit plane, whose own unsigned format is the alias ([`Self::padded_storage`]): its
    /// views of the alias are the run of level elements a slot's variant reads
    /// ([`TextureObject::hold_levels`]).
    alias: Option<StorageAlias>,
    /// How a function reads as storage a texture made for shader reads and writes that has a
    /// storage view of its own, whose format the device does not read without a format
    /// ([`read_form`]): its own view under a declaration of its format, or a view of its format's
    /// storage alias, which the image lists. Its writes at any other slot, and its bytes, are what
    /// they are without it.
    read_form: Option<StorageAlias>,
    /// Whether a storage view of the plan's format reads without a format: the format's
    /// `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`, the format query a translator's
    /// storage read by the formats' own bits takes, which a device without
    /// `shaderStorageImageReadWithoutFormat` answers per format. A shader's read of a storage view
    /// whose format lacks it is outside Vulkan's valid usage
    /// (`VUID-vkCmdDispatch-OpTypeImage-07028`).
    storage_reads: bool,
    /// The home layout of the texture's own views; [`Plan::home`] is the image's.
    home: vk::ImageLayout,
    /// The image takes the storage usage for its views of another format it lists, which store
    /// where its own format does not ([`plan`]): it is made with
    /// `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` (a usage "supported for at least one of the formats a
    /// `VkImageView` created from the image can have"), at home in the general layout, the layout
    /// of a storage view, and its own format's views take the usage that format holds
    /// (`VUID-VkImageViewCreateInfo-usage-02275`).
    extended: bool,
    /// The word a pass renders the texture through (`metal::format::WordAttachment`): a
    /// single-sample colour render target of a format the device samples but does not render,
    /// whose word's unsigned integer format it renders (`WordAttachment::of`, the query the
    /// translator gives a pipeline's attachment the word by). The image is of the word's format
    /// ([`Plan::image_format`]), which holds each of its usages, so it takes no extended usage;
    /// it is mutable and lists the texture's own format, of the same compatibility class
    /// (`VUID-VkImageCreateInfo-pNext-06722`), whose views (sampled, storage) take the usage that
    /// format holds ([`Plan::own_views`]: `VUID-VkImageViewCreateInfo-usage-02274`, `-08931`).
    /// Its attachment views are of the word's format ([`TextureObject::attachment`]), and copies
    /// move its bytes, the two formats' texels being the same size. So is the image of a texture
    /// whose usage lacks `RenderTarget`, which plain Metal renders into too, and whose levels only
    /// a draw through the word makes ([`Plan::passed_word`]). `None` for every other texture, a
    /// multisampled one among them.
    attachment_word: Option<WordAttachment>,
    /// What an image of the texture's own format lists for its views, of a texture whose usage
    /// lacks `RenderTarget` and whose image is its word's (`attachment_word`): the image it is made
    /// with where it lies over a buffer or is a surface's plane ([`Plan::own_format`]). `None` for
    /// every other texture.
    own_formats: Option<Vec<vk::Format>>,
    /// A pass renders the image's depth at sample positions of its own
    /// ([`RenderPassDescriptor::sample_positions`](crate::RenderPassDescriptor::sample_positions)):
    /// the image is made with `VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT`, which
    /// Vulkan asks of such a pass's depth attachment
    /// (`VUID-vkCmdDraw-sampleLocationsEnable-02689`): a multisample depth render target on a
    /// device that offers positions, where its image format query makes it so. A move of such an
    /// image to another layout leaves its depth undefined unless it names the locations the depth
    /// was last rendered at, so a device offers them only under unified image layouts, where a
    /// depth image stays in the general layout from its first use on (`Core::home`).
    positions: bool,
    /// A draw may read an attachment of its own pass through the texture, and each sampled view
    /// has a second element ([`Image`]'s `attachment_reads`): the image has the feedback usage on
    /// a device with the attachment feedback loop, and a shadow on one without it.
    attachment_reads: bool,
    aspects: vk::ImageAspectFlags,
    unit: Option<CopyUnit>,
    /// How the texture's blocks are unpacked into its image, where the device does not decode them
    /// ([`blocks::unpacked`]). `format` is then that of the texels they are unpacked to. No copy of
    /// a program's moves the image's texels: `unit` is `None`.
    unpacked: Option<Unpacking>,
    word: u32,
    emulation: FormatEmulation,
    /// The format's compatibility class, which every format the image lists shares.
    class: &'static str,
    /// The usage a view in the plan's format takes: of sampling, storage and attachments, those
    /// the format's features hold.
    supported: vk::ImageUsageFlags,
    /// The formats the image lists for its views, its own first, where Metal views it as another
    /// format the device holds in the image format's class (`view_formats`); empty where it has no
    /// such view, and the image is not mutable.
    view_formats: Vec<vk::Format>,
    /// The image is made cube-compatible, so Metal's cube view of six of a 2D array's slices
    /// views it ([`Texture::new_texture_view`]): a square 2D array of six slices or more whose
    /// format the device's image format query makes so ([`plan`]). Vulkan takes the flag on such
    /// an image alone (`VUID-VkImageCreateInfo-flags-08865`, `-08866`); a 2D array is never
    /// multisample, which `VUID-VkImageCreateInfo-samples-02257` bars. A cube's own image is
    /// cube-compatible through its shape's flags.
    cube: bool,
    /// The optimal image takes the colour attachment usage beside `usage`, so that a pass resolves
    /// into it as Metal resolves into a texture of any usage ([`RenderPassKind::ResolveUsage`]): a
    /// one-sample colour texture, 2D, a 2D array, a cube or a cube array, made without
    /// `RenderTarget` usage, where the format's features hold the attachment and the device's image
    /// format query makes the image with it at the texture's extent ([`plan`]). So does a 3D
    /// texture of more than one level made for views in other formats, whose levels through such a
    /// view the runtime draws (`crate::blit`'s levels), and a texture whose image is its word's
    /// ([`Plan::passed_word`]). A linear image in place over a
    /// buffer takes it on its own terms (`linear_resolves`).
    resolves: bool,
    /// The linear image of a texture in place over a buffer of the runtime's own memory takes the
    /// colour attachment usage too, so that a pass resolves into it as into the optimal image of
    /// `resolves`: where the plan resolves, the device's linear tiling features hold the
    /// attachment and its image format query makes the linear image with it at the texture's
    /// extent ([`check_over`]). If the attachment cannot fit, [`fit_linear`] tries the image
    /// without that usage so the texture can stay in place.
    linear_resolves: bool,
    /// The linear image of a texture in place over a buffer takes the sampled and feedback usages
    /// too, so that a draw reads it as an attachment of its own pass through the attachment
    /// feedback loop, as it reads an image of its own (`attachment_reads`): where the plan reads
    /// attachments, the device has the loop, its linear tiling's features sample the format and
    /// its image format query makes the linear image with them at the texture's extent
    /// ([`check_over`]). Where the image with them does not lie as the texture's bytes do, it is
    /// made without them, in place, and a draw reads it through its shadow.
    linear_loop: bool,
    /// The linear image of a colour render target in place over a buffer, one shaders are not made
    /// to read, takes the sampled usage too, so that a function that reads it all the same reads
    /// its texels (`crate::away`), as its optimal image does: where the plan samples it, its linear
    /// tiling's features sample the format and its image format query makes the linear image with
    /// it at the texture's extent ([`check_over`]). Where the image with it does not lie as the
    /// texture's bytes do, it is made without it, in place, and such a read is refused.
    linear_samples: bool,
    /// The linear image of a texture in place over a buffer takes the input attachment usage too,
    /// so that a render pass object's subpass of the own inputs form takes it as its own input
    /// attachment (`crate::render_pass`), as it takes an optimal image that has it: on a device
    /// without the loop, where the plan renders a colour format, the device's linear tiling
    /// features hold the colour attachment and its image format query makes the linear image with
    /// it at the texture's extent ([`check_over`]). Where the image with it does not lie as the
    /// texture's bytes do, it is made without it, in place, and a pass that attaches it below
    /// `floor::Capabilities::in_place_colors` takes the no inputs form.
    linear_inputs: bool,
    /// The second plane of a texture a pass renders, `RGB10A8_2P_XR10`'s alpha plane, is at home
    /// in the attachment feedback layout and sampled there through its set-2 element
    /// ([`Plan::second_plane`]), so that a draw's `[[color(n)]]` read of the attachment reads its
    /// alpha there (`PushField::FetchedPlane`): where the texture's own image reads attachments
    /// through the loop (`attachment_reads` on a device with it) and the device's image format
    /// query makes the plane with the sampled and feedback usages at the texture's extent
    /// ([`planned`]).
    plane_loop: bool,
    /// Without the feedback loop, the second plane of a texture a pass renders (`RGB10A8_2P_XR10`'s
    /// alpha plane) takes the input attachment usage where the device's image format query makes it
    /// so at the texture's extent ([`Plan::second_plane`]), so a render pass object of the own
    /// inputs form takes it as its own input attachment too (`crate::render_pass`).
    plane_inputs: bool,
}

impl Plan {
    /// The usage of the plan's optimal image: its uses', and [`own_usage`](Self::own_usage).
    fn image_usage(&self) -> vk::ImageUsageFlags {
        self.usage | self.own_usage()
    }

    /// The colour attachment usage where a pass resolves into the image (`resolves`), and where a
    /// texture's blocks are unpacked into it: some drivers compress no other image in memory, so
    /// without the usage it would sample slower than a texture of the same texels. Not a 3D image,
    /// which the usage would have laid out as an array of planes ([`flags`](Self::flags)), as no
    /// other 3D texture shaders read is, nor one of 16-bit normalized channels, which a device need
    /// not render into.
    fn own_usage(&self) -> vk::ImageUsageFlags {
        match self.resolves || self.unpacked.is_some_and(Unpacking::attached) {
            true => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            false => vk::ImageUsageFlags::empty(),
        }
    }

    /// The usage of a linear image of the plan, over a buffer in place: without the feedback
    /// usage, and without the sampled usage where shaders do not read the texture, as a colour
    /// render target takes it for attachment reads alone, but where the device makes the linear
    /// image with it (`linear_samples`) or a draw reads it through the attachment feedback loop
    /// (`linear_loop`), which takes both; with the colour attachment
    /// usage where a pass resolves into it (`linear_resolves`); with the input attachment usage
    /// where its query takes it (`linear_inputs`), else a pass that attaches it takes the no
    /// inputs form (`crate::render_pass`).
    fn linear_usage(&self) -> vk::ImageUsageFlags {
        let mut usage = self.usage
            & !(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT
                | vk::ImageUsageFlags::INPUT_ATTACHMENT);
        if !self.read && !self.linear_samples {
            usage &= !vk::ImageUsageFlags::SAMPLED;
        }
        if self.linear_resolves {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if self.linear_loop {
            usage |=
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        }
        if self.linear_inputs {
            usage |= vk::ImageUsageFlags::INPUT_ATTACHMENT;
        }
        usage
    }

    /// The word through which a pass renders into a texture of `d` and the plan that is no render
    /// target, and `generate_mipmaps` draws its levels (`crate::blit`'s levels): of a one-sample
    /// texture whose format the device samples as itself and renders as its word alone
    /// (`WordAttachment::of`). `None` for every other texture.
    fn passed_word(&self, core: &Core, d: &TextureDescriptor) -> Option<WordAttachment> {
        let pf = d.pixel_format;
        if d.sample_count != 1 || self.attachment_word.is_some() {
            return None;
        }
        let word = WordAttachment::of(pf, core.translator.profile())?;
        (formats::direct_format(pf).map(vk::Format::from) == Some(self.format)).then_some(word)
    }

    /// Makes the image one of `word`'s format, which its attachment views are of
    /// (`attachment_word`), and keeps what the image of the texture's own format lists
    /// (`own_formats`).
    fn hold_word(&mut self, word: WordAttachment) {
        self.own_formats = Some(self.view_formats.clone());
        list_word(&mut self.view_formats, self.format, word);
        self.attachment_word = Some(word);
    }

    /// The plan with an image of the texture's own format, where [`hold_word`](Self::hold_word)
    /// made it one of the word's: no pass renders or resolves into it.
    fn own_format(mut self) -> Plan {
        self.drop_word();
        self
    }

    /// [`own_format`](Self::own_format), of the plan in place.
    fn drop_word(&mut self) {
        if let Some(own) = self.own_formats.take() {
            self.view_formats = own;
            self.attachment_word = None;
            self.resolves = false;
        }
    }

    /// Gives a texture of `d` made for shader writes and not for reads a sampled view where it has
    /// more than one level: a function that asks an argument buffer's `write` texture for its level
    /// count reads it there, as no storage view has one (VUID-StandaloneSpirv-
    /// OpImageQuerySizeLod-04659). One of a single level needs none: the function takes 1 where its
    /// storage view has a size. Whether it does.
    fn count_levels(&mut self, d: &TextureDescriptor) -> bool {
        let counted = !self.read
            && self.storage
            && d.mipmap_level_count > 1
            && self.supported.contains(vk::ImageUsageFlags::SAMPLED);
        if counted {
            self.usage |= vk::ImageUsageFlags::SAMPLED;
            let view = (d.swizzle.compose(self.natural), vk::ImageAspectFlags::COLOR);
            self.sampled.get_or_insert(view);
        }
        counted
    }

    /// Whether a draw may read an attachment of its own pass through a texture of the plan, where
    /// its image takes the feedback usage or a shadow: a colour render target, read by shaders or
    /// not, with a storage view or not, as Metal reads any render target. Vulkan's feedback layout
    /// asks the attachment and sampled usages beside the feedback usage
    /// (`VUID-VkImageMemoryBarrier2-srcQueueFamilyIndex-07006`) and bars none, the storage usage
    /// included; in it the image is only rendered and sampled. A target not read takes the sampled
    /// usage for the reads alone (`plan`).
    fn reads_attachments(&self) -> bool {
        self.sampled.is_some()
            && self.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            && self.aspects == vk::ImageAspectFlags::COLOR
    }

    fn swizzled_sampled(&self) -> bool {
        self.sampled.is_some() && self.swizzled
    }

    /// Whether the device makes the shadow of an image of the plan over `shape`: its image format
    /// query of an optimal image of the plan's format, flags and view formats, with the shadow's
    /// usage.
    fn shadow_offered(&self, core: &Core, shape: &Shape) -> bool {
        let tiling = vk::ImageTiling::OPTIMAL;
        let query = self.query(shape, tiling, SHADOW_USAGE, self.flags(shape));
        core.image_format_properties(&query).is_some()
    }

    /// The plan of the image's shadow (`crate::shadow`): its format, samples and aspects, with
    /// the shadow's usage and no view of its own.
    fn shadow(&self) -> Plan {
        Plan {
            usage: SHADOW_USAGE,
            sampled: None,
            storage: false,
            alias: None,
            read_form: None,
            attachment_reads: false,
            resolves: false,
            linear_resolves: false,
            linear_loop: false,
            linear_samples: false,
            linear_inputs: false,
            plane_loop: false,
            plane_inputs: false,
            view_formats: self.view_formats.clone(),
            own_formats: self.own_formats.clone(),
            ..*self
        }
    }

    /// The plan of the image a pass resolves into in place of a linear image that takes no
    /// attachment usage (`Image`'s `resolving`): the plan's optimal image, which its image format
    /// query makes with the attachment usage (`resolves`), with no view of its own.
    fn resolved(&self) -> Plan {
        Plan {
            sampled: None,
            storage: false,
            attachment_reads: false,
            linear_resolves: false,
            linear_loop: false,
            linear_samples: false,
            linear_inputs: false,
            plane_loop: false,
            plane_inputs: false,
            ..self.unextended()
        }
    }

    /// The plan of the second plane, of `format` read through `components`, of a texture of the
    /// plan ([`Image`]'s `plane`): its samples; where shaders read the texture, a draw reads its
    /// attachment there (`plane_loop`) or its render target has a sampled view for a function that
    /// reads it though its usage does not ask it (`crate::away`), sampled through a view of that
    /// mapping (an `RGB10A8_2P_XR10` alpha plane's byte in every lane, of which the texture's
    /// sites take those its swizzle reads alpha into, the translator's
    /// `lower::texture::extended_unorm`);
    /// where a pass renders it, of the color attachment usage. It is cleared in its move home.
    /// Its home is the feedback layout under `plane_loop`, else shader-read-only where shaders
    /// read it, else general for an input attachment and the attachment layout otherwise.
    fn second_plane(&self, format: vk::Format, components: ComponentMapping) -> Plan {
        let render = self.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
        let looped = render && self.plane_loop;
        let inputs = render && self.plane_inputs;
        let sampled = self.read || looped || (render && self.sampled.is_some());
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        if sampled {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if render {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if looped {
            usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        }
        if inputs {
            usage |= vk::ImageUsageFlags::INPUT_ATTACHMENT;
        }
        Plan {
            format,
            usage,
            sampled: sampled.then_some((components, vk::ImageAspectFlags::COLOR)),
            natural: components,
            swizzled: false,
            read: self.read,
            storage: false,
            alias: None,
            read_form: None,
            storage_reads: false,
            home: match (looped, self.read, inputs) {
                (true, _, _) => vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
                (false, true, _) => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (false, false, true) => vk::ImageLayout::GENERAL,
                (false, false, false) => vk::ImageLayout::ATTACHMENT_OPTIMAL,
            },
            extended: false,
            attachment_word: None,
            own_formats: None,
            attachment_reads: false,
            aspects: vk::ImageAspectFlags::COLOR,
            unit: None,
            unpacked: None,
            emulation: FormatEmulation::Direct,
            supported: usage,
            view_formats: Vec::new(),
            cube: false,
            resolves: false,
            linear_resolves: false,
            linear_loop: false,
            linear_samples: false,
            linear_inputs: false,
            plane_loop: false,
            plane_inputs: false,
            ..*self
        }
    }

    /// The plan of the second plane of a texture of `d` and the plan ([`Plan::second_plane`]),
    /// where its format has one ([`formats::second_plane`]) and shaders read it or a pass renders
    /// it; `None` else.
    fn second_of(&self, d: &TextureDescriptor) -> Option<Plan> {
        let (format, components) = formats::second_plane(d.pixel_format)?;
        let render = self.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
        (self.read || render).then(|| self.second_plane(format.into(), components))
    }

    /// Whether a padded 10-bit plane whose storage alias is `alias` has a storage element, which a
    /// function lowered under `LoweringInputs::padded_handles` writes through its resource ID: the
    /// alias stores the codes in the image's own unsigned format, and a write through a handle
    /// needs that format's storage write without a format.
    fn padded_storage(
        &self,
        profile: &metal2vulkan::device::DeviceProfile,
        alias: Option<StorageAlias>,
    ) -> bool {
        matches!(alias, Some(StorageAlias { format, form: AliasForm::Codes(codes) })
            if format == self.format && codes.linear_padded_plane())
            && profile.supports_format(
                self.format.into(),
                FormatUsage::StorageImageWriteWithoutFormat,
            )
    }

    /// The plan without the storage usage for its views of another format (`extended`).
    fn unextended(&self) -> Plan {
        let mut usage = self.usage;
        if self.extended {
            usage &= !vk::ImageUsageFlags::STORAGE;
        }
        Plan {
            usage,
            storage: self.storage && usage.contains(vk::ImageUsageFlags::STORAGE),
            extended: false,
            alias: None,
            view_formats: self.view_formats.clone(),
            own_formats: self.own_formats.clone(),
            ..*self
        }
    }

    /// Whether the plan, extended, is `plain`'s with the storage usage alone: the device's image
    /// format query made the image with every other usage, flag and sample count (`plan`).
    fn keeps(&self, plain: &Plan) -> bool {
        self.usage == plain.usage | vk::ImageUsageFlags::STORAGE
            && (self.resolves, self.attachment_reads, self.cube)
                == (plain.resolves, plain.attachment_reads, plain.cube)
    }

    /// The image's home layout: the general one where it is extended (`extended`).
    fn home(&self) -> vk::ImageLayout {
        match self.extended {
            true => vk::ImageLayout::GENERAL,
            false => self.home,
        }
    }

    /// The usage its own format's views take (`VkImageViewUsageCreateInfo`) of the image's
    /// `usage`: the usage that format holds where the image is of extended usage for its views'
    /// storage (`extended`), or of its word's format (`attachment_word`); `None`, the image's,
    /// elsewhere.
    fn own_views(&self, usage: vk::ImageUsageFlags) -> Option<vk::ImageUsageFlags> {
        (self.extended || self.attachment_word.is_some()).then_some(usage & self.supported)
    }

    /// The image's create flags over `shape`'s: mutable where it lists formats for its views,
    /// cube-compatible where the plan makes it so, of extended usage where it is extended, for
    /// custom sample locations where a pass renders its depth at them (`positions`), and
    /// 2D-array-compatible where it is a 3D
    /// image of the colour attachment usage, so that a pass renders into one depth plane of a
    /// level through a 2D view of it ([`TextureObject::attachment`]):
    /// `VUID-VkImageViewCreateInfo-image-06728`.
    fn flags(&self, shape: &Shape) -> vk::ImageCreateFlags {
        let mut flags = shape.flags;
        if !self.view_formats.is_empty() {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        if self.cube {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if self.extended {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        if self.positions {
            flags |= vk::ImageCreateFlags::SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT;
        }
        if shape.image_type == vk::ImageType::TYPE_3D
            && (self.image_usage()).contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        flags
    }

    /// The image's format: its word's where the texture renders through it (`attachment_word`),
    /// else the texture's own.
    fn image_format(&self) -> vk::Format {
        self.attachment_word
            .map_or(self.format, |word| word.word_format().into())
    }

    /// The plan of a texture of `pf` whose image alone holds it: every one but one whose blocks
    /// are unpacked (`unpacked`), which [`Source::Plain`] alone makes.
    ///
    /// Err: [`Gap::TextureFormat`] for that one, as of any format the device does not hold.
    fn unblocked(self, pf: PixelFormat) -> Result<Plan, Error> {
        match self.unpacked {
            Some(_) => Err(unconverted(pf)),
            None => Ok(self),
        }
    }

    /// The image's format list, which its create info and its format queries chain where it is
    /// mutable.
    fn format_list(&self) -> vk::ImageFormatListCreateInfo<'_> {
        vk::ImageFormatListCreateInfo::default().view_formats(&self.view_formats)
    }

    /// The image format query of the plan's image over `shape`, of `tiling`, `usage` and
    /// `flags`, listing its formats where it is mutable.
    fn query(
        &self,
        shape: &Shape,
        tiling: vk::ImageTiling,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
    ) -> crate::facts::ImageQuery {
        crate::facts::ImageQuery {
            format: self.image_format(),
            ty: shape.image_type,
            tiling,
            usage,
            flags,
            view_formats: self.view_formats.clone(),
        }
    }
}

/// The first layer and the layer count a barrier names on a texture's image from `layer`, `count`
/// of them, where `volume` says the image is 3D: a 3D image's one layer as 0 and
/// `VK_REMAINING_ARRAY_LAYERS`. A 3D render target's image is 2D-array-compatible ([`Plan`]'s
/// flags), and a barrier's layers on such an image name every depth slice of its levels while the
/// maintenance9 feature is off, as the runtime leaves it, but one slice each once it is on
/// (`VUID-VkImageMemoryBarrier2-subresourceRange-01488`, `-maintenance9-10798`); the remaining
/// count names the whole level either way.
pub(crate) fn barrier_layers(volume: bool, layer: u32, count: u32) -> [u32; 2] {
    match volume {
        true => [0, vk::REMAINING_ARRAY_LAYERS],
        false => [layer, count],
    }
}

/// The slices of each level of a texture of descriptor `d`: a cube's six faces each a slice, and
/// one for a 3D texture.
pub(crate) fn slices(d: &TextureDescriptor) -> u32 {
    match d.texture_type {
        TextureType::Cube | TextureType::CubeArray => d.array_length * 6,
        TextureType::Type3D => 1,
        _ => d.array_length,
    }
}

/// Checks a texture over the buffer of `ground` at `rows`, its offset and the bytes its rows lie
/// apart: rows a whole number of texels apart and at least a row, an offset a whole number of
/// texels in, and every texel inside the buffer; and that the runtime makes it: 2D of one level, sample and slice, of a color
/// format of one texel an element, its first texel a whole number of texels into the bytes
/// shaders reach. Where the device's linear image may hold it in place, the memory it lies in is
/// the answer: memory that did not spill, of a block of the runtime's own or a dma-buf's one
/// import, for a format and usage the device makes linear images of (for that dma-buf, where the
/// image binds in its memory), with every format feature its optimal image has that the usage
/// uses in each format it lists for its views ([`linear_keeps`]), and, where its image is
/// extended for its views' storage (`Plan::extended`), extended too. Where the texture is the
/// counted copy, why ([`OverCause`]). Where it lies in place in a block of the runtime's own,
/// whether its linear image takes the colour attachment usage for a pass's resolves
/// (`Plan::linear_resolves`). `plan` is left with the image of the texture's own format, in place
/// or copied, where it is no render target ([`Plan::own_format`]).
fn check_over(
    core: &Core,
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &mut Plan,
    ground: &Ground,
    rows: (u64, u64),
) -> Result<Result<Laid, OverCause>, Error> {
    over_rows(d, plan, ground, rows)?;
    plan.drop_word();
    let base = match ground.kind {
        Ok(laid) => laid,
        Err(cause) => return Ok(Err(cause)),
    };
    let spilled = ground.spilled;
    let held = |plan: &Plan, laid: Laid| laid_held(core, d, shape, plan, laid);
    // The in-place image `plan` takes over the buffer's memory `base`, and its answers (`held`).
    // Over a dma-buf's one import whose linear image the device does not make for the texture's
    // format, usage and size, or does not make binding in the import, or whose linear tiling
    // lacks a feature: the explicit `DRM_FORMAT_MOD_LINEAR` image, on the texture's own import of
    // the dma-buf, where the device lists that modifier for each format with one plane and the
    // features, and its external image query offers that modifier's image for the dma-buf. The
    // same question the linear image's, asked of the one other in-place image a dma-buf takes
    // before the copy, for the plan and for its plain form alike. Where the linear image is made
    // but does not lie as the texture's bytes do, [`fit_over`] asks the explicit one.
    let route = |plan: &Plan| {
        let (extent, features) = held(plan, base);
        if let Laid::DmaBuf { explicit: false } = base {
            let explicit = Laid::DmaBuf { explicit: true };
            let modifiers = core.exports.modifiers;
            if !(extent && features) && modifiers && held(plan, explicit) == (true, true) {
                return (explicit, true, true);
            }
        }
        (base, extent, features)
    };
    // The explicit image's own import takes a duplicate of the fd of the dma-buf that the import
    // beneath the block holds (`memory::Block::dma_buf`), none where no fd was to spare for it
    // ([`OverCause::Allocations`]).
    let spent =
        |laid: Laid| matches!(laid, Laid::DmaBuf { explicit: true }) && ground.dma_buf.is_none();
    let (laid, extent, features) = route(plan);
    // An extended plan whose in-place image the device makes plain but not extended (its linear
    // image, or over a dma-buf the explicit one) is the counted copy, whose optimal image the
    // plan's query made extended (`plan`), so that a write through the view it is extended for
    // lands; plain, in place, that view would have no storage element.
    let plain = |plan: &Plan| {
        let (laid, extent, features) = route(plan);
        extent && features && !spent(laid)
    };
    if plan.extended && !(extent && features) && plain(&plan.unextended()) {
        return Ok(Err(match spilled {
            true => OverCause::Spilled,
            false => OverCause::ViewStorage,
        }));
    }
    if !spilled && spent(laid) {
        return Ok(Err(OverCause::Allocations));
    }
    if !spilled && extent && features {
        linear_usages(core, d, shape, plan, laid);
    }
    Ok(if spilled {
        Err(OverCause::Spilled)
    } else if !extent {
        // An import's linear image is asked of its external query for the handle.
        Err(match laid {
            Laid::DmaBuf { .. } => OverCause::DmaBuf,
            Laid::HostMemory => OverCause::HostMemory,
            Laid::Own => OverCause::Linear,
        })
    } else if !features {
        Err(OverCause::LinearFeatures)
    } else {
        Ok(laid)
    })
}

/// Whether the device's image of `plan` in place in the memory `laid` names takes the extent of a
/// texture of `d`, as its query answers ([`laid_extent`]), and whether its tiling keeps the
/// features of each use its optimal tiling holds ([`linear_keeps`]): the linear tiling's, or, for
/// an explicit `DRM_FORMAT_MOD_LINEAR` image, that modifier's (a view's format features are its
/// format's in its image's own tiling, Vulkan's "Image View Format Features").
fn laid_held(
    core: &Core,
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &Plan,
    laid: Laid,
) -> (bool, bool) {
    (
        within(d, laid_extent(core, shape, plan, laid)),
        linear_keeps(plan, |format| tiling_features(core, laid, format)),
    )
}

/// Whether the extent of a texture of `d` lies within `max`, an image format query's answer.
fn within(d: &TextureDescriptor, max: Option<vk::Extent3D>) -> bool {
    max.is_some_and(|max| d.width <= max.width && d.height <= max.height)
}

/// Gives `plan`, in place in the memory `laid` names, the optional usages of the runtime's own that
/// the device makes its linear or explicit image with, each tried without where the image does not
/// lie as the texture's bytes do ([`fit_linear`]).
fn linear_usages(core: &Core, d: &TextureDescriptor, shape: &Shape, plan: &mut Plan, laid: Laid) {
    let (linear, _) = tiling_features(core, laid, plan.format);
    let offered = |plan: &Plan| within(d, laid_extent(core, shape, plan, laid));
    // In a block of the runtime's own, its linear image takes the colour attachment usage where
    // the plan resolves, its tiling's features hold the attachment and the query makes the image
    // with it; else it is made without it, and stays in place.
    let attached = linear.contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT);
    if plan.resolves && attached && matches!(laid, Laid::Own) {
        plan.linear_resolves = true;
        plan.linear_resolves = offered(plan);
    }
    // It takes the sampled and feedback usages where draws read it as an attachment of its own
    // pass, the device has the attachment feedback loop, its tiling's features sample the format
    // and the query makes the image with them; else a draw reads it through its shadow
    // (`Plan::linear_loop`).
    let sampled = linear.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE);
    if plan.attachment_reads && core.capabilities.feedback_loop && sampled {
        plan.linear_loop = true;
        plan.linear_loop = offered(plan);
    }
    // The image of a colour render target that shaders are not made to read takes the sampled
    // usage where the query makes the image with it (`Plan::linear_samples`).
    if !plan.read && plan.sampled.is_some() && sampled {
        plan.linear_samples = true;
        plan.linear_samples = offered(plan);
    }
    // On a device without the loop, it takes the input attachment usage where it renders a colour
    // format, its tiling's features hold the colour attachment and the query makes the image with
    // it, so a render pass object's subpass takes it as its own input attachment
    // (`Plan::linear_inputs`); else a pass that attaches it takes the no inputs form.
    let renders = plan.aspects == vk::ImageAspectFlags::COLOR
        && plan.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
    if !core.capabilities.feedback_loop && renders && attached {
        plan.linear_inputs = true;
        plan.linear_inputs = offered(plan);
    }
}

/// The checks of a tiled texture ([`Buffer::new_tiled_texture`]) of `d`, of more than one level,
/// whose take makes the levels past the first as its pixel format's [`Lower`](crate::tiled::Lower)
/// says (`crate::tiled`): of an integer format by its blits with the nearest filter, of
/// `RGB9E5Float` by a clear, which needs only what the copy into the first level needs, and of any
/// other by its blits with the linear filter, as
/// [`BlitCommandEncoder::generate_mipmaps`](crate::BlitCommandEncoder::generate_mipmaps) makes them.
///
/// Err: [`Gap::MipmapFilter`] for a format of neither kind that `generate_mipmaps` refuses
/// ([`Refusal::MipmapFormat`]: Metal's answer for a tiled texture's levels of one is not recorded),
/// and where the device's blits do not take the image's format with the filter.
fn tiled_levels(core: &Core, d: &TextureDescriptor, plan: &Plan) -> Result<(), Error> {
    // The blits move the image's own format, so an image of a word's format a pass renders it
    // through (`Plan::image_format`), or a format held through a conversion that is not linear,
    // would be filtered or picked as other values.
    use crate::tiled::Lower;
    use vk::FormatFeatureFlags2 as F;
    let blits = match Lower::of(d.pixel_format) {
        Lower::Zeroed => return Ok(()),
        Lower::Picked => F::BLIT_SRC | F::BLIT_DST,
        Lower::Filtered if crate::blit::mipmapped(d.pixel_format) => {
            F::BLIT_SRC | F::BLIT_DST | F::SAMPLED_IMAGE_FILTER_LINEAR
        }
        Lower::Filtered => F::empty(),
    };
    let (held, formats) = (
        (d.pixel_format, plan.emulation),
        [plan.format, plan.image_format()],
    );
    if blits.is_empty() || !crate::blit::makes_levels(core, held, formats, blits) {
        return Err(crate::blit::unfiltered(d));
    }
    Ok(())
}

/// The refusal of a call on a tiled texture whose bytes are named later, or of a naming of them.
fn tiled_source(cause: TiledSourceCause) -> Error {
    Error::Refused(Refusal::TiledTextureSource { cause })
}

/// [`check_over`]'s checks of a texture over a buffer: of `d`, 2D of one level, sample and slice,
/// of a color format of one texel an element, whose rows `bytes_per_row` apart from `offset` lie in
/// whole texels inside the buffer, its first texel a whole number of texels into the bytes shaders
/// reach; its texel's bytes. A tiled texture ([`Buffer::new_tiled_texture`]) takes these for its
/// first level alone.
///
/// Err: [`Gap::TextureOverBuffer`] for any other texture or a first texel off a texel;
/// [`Refusal::BufferTextureLayout`] for rows off texels, closer than a row or past the buffer.
fn over_rows(
    d: &TextureDescriptor,
    plan: &Plan,
    ground: &Ground,
    (offset, bytes_per_row): (u64, u64),
) -> Result<u64, Error> {
    let texel = over_texel(d, plan)?;
    rows_within(
        d,
        texel,
        (ground.base + ground.at, ground.length),
        (offset, bytes_per_row),
    )?;
    Ok(texel)
}

/// [`over_rows`]'s checks of the rows of `d`, of texels of `texel` bytes, in a buffer of `length`
/// bytes whose first byte shaders reach lies `at` bytes into their memory.
fn rows_within(
    d: &TextureDescriptor,
    texel: u64,
    (at, length): (u64, u64),
    (offset, bytes_per_row): (u64, u64),
) -> Result<(), Error> {
    let row = u64::from(d.width) * texel;
    let end = u64::from(d.height - 1)
        .checked_mul(bytes_per_row)
        .and_then(|span| span.checked_add(row))
        .and_then(|span| span.checked_add(offset));
    let laid = bytes_per_row.is_multiple_of(texel)
        && bytes_per_row >= row
        && offset.is_multiple_of(texel)
        && end.is_some_and(|end| end <= length);
    if !laid {
        return Err(Error::Refused(Refusal::BufferTextureLayout {
            offset,
            bytes_per_row,
            len: length,
        }));
    }
    // The copy's offset in the bytes shaders reach is a whole number of texels.
    if !(at + offset).is_multiple_of(texel) {
        return Err(Error::Unsupported(Gap::TextureOverBuffer {
            pixel_format: d.pixel_format,
        }));
    }
    Ok(())
}

/// Whether a linear image of `plan` keeps, in each format it lists for its views (its own where
/// it lists none), every feature that format's optimal tiling has of those the image's usage is
/// used by in a view of that format ([`kept_features`]). A view of a linear image has its own
/// format's linear tiling's features (Vulkan's "Image View Format Features"), not the optimal
/// tiling's the translator's profile answers: a texture atomic through an `R32Uint` view of an
/// `RGBA8Unorm` texture in place takes `R32_UINT`'s linear tiling's
/// `VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT` (`VUID-vkCmdDispatch-None-02691`), and a view's
/// storage usage its linear tiling's `VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT`
/// (`VUID-VkImageViewCreateInfo-usage-02275`). An image extended for its views' storage
/// (`Plan::extended`) has the storage usage, so each format it lists keeps its storage.
/// `features` answers a format's linear tiling's features, then its optimal tiling's
/// ([`Core::format_features`]).
fn linear_keeps(
    plan: &Plan,
    features: impl Fn(vk::Format) -> (vk::FormatFeatureFlags2, vk::FormatFeatureFlags2),
) -> bool {
    let own = [plan.format];
    let listed = match plan.view_formats.is_empty() {
        true => &own[..],
        false => &plan.view_formats[..],
    };
    (listed.iter()).all(|&format| {
        let (linear, optimal) = features(format);
        linear.contains(optimal & kept_features(format, plan.usage))
    })
}

/// For the device tests: each format `texture`'s image lists for its views (its own where it
/// lists none), with the features its device's linear tiling of it lacks of those its optimal
/// tiling has that the image's usage is used by in a view of it ([`kept_features`]); none where it
/// lacks none.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn linear_losses(
    texture: &impl TextureObject,
) -> Vec<(vk::Format, vk::FormatFeatureFlags2)> {
    let inner = texture.object();
    let image = inner.imaged();
    let own = [image.format];
    let listed = match image.view_formats.is_empty() {
        true => &own[..],
        false => &image.view_formats[..],
    };
    (listed.iter())
        .map(|&format| {
            let (linear, optimal) = inner.core.format_features(format);
            (
                format,
                optimal & kept_features(format, image.usage) & !linear,
            )
        })
        .collect()
}

/// For the device tests: whether `texture`'s image lies in place on its own import of a dma-buf,
/// the explicit `DRM_FORMAT_MOD_LINEAR` image ([`Backing::OverImport`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn over_imported(texture: &Texture) -> bool {
    matches!(texture.object().imaged().backing, Backing::OverImport(_))
}

/// The memory a texture lies in place in over an import by `handle`, or why it does not.
///
/// An image bound in imported memory is made for the import's handle
/// (VUID-vkBindImageMemory-memory-02989), so in the undefined layout
/// (VUID-VkImageCreateInfo-pNext-01443), whose move keeps no bytes. Over a dma-buf's one
/// import, in place: the move home acquires the bytes from the foreign queue family, which
/// Vulkan's external resource sharing keeps ("To make the contents of the underlying memory
/// accessible in the destination instance or API, applications must ... Acquire exclusive
/// ownership"). Over host memory, in place too on an integrated or CPU device (rule 2's
/// unified-memory query, Vulkan's device type), restored: Vulkan shares that memory's ownership
/// with the host ("Importing memory from a host pointer shares ownership of the memory between
/// the host and the Vulkan implementation"), whose accesses are host accesses, never a release
/// that an acquire could match, so the move home comes between a save of the bytes and their
/// write-back, one counted pair in the texture's life, run inside the make ([`Image::homing`],
/// [`Device::texture`]). On a discrete or virtual device, the copy at each use: its shaders would
/// read the host's memory across the device's link at each use, slower than the copy
/// (docs/runtime/MEMORY-GAPS.md). Over several dma-bufs, the copy: the block's buffer is sparse,
/// bound to many imports.
fn import_laid(core: &Core, handle: ImportHandle) -> Result<Laid, OverCause> {
    match handle {
        ImportHandle::HostMemory if core.unified_memory() => Ok(Laid::HostMemory),
        ImportHandle::HostMemory => Err(OverCause::HostMemory),
        ImportHandle::DmaBuf if core.exports.foreign => Ok(Laid::DmaBuf { explicit: false }),
        // On a device without the foreign queue family.
        ImportHandle::DmaBuf => Err(OverCause::DmaBuf),
        ImportHandle::DmaBufs => Err(OverCause::DmaBufs),
        // A Direct3D 11 texture's import is dedicated to its image.
        ImportHandle::D3d11Texture => Err(OverCause::Dedicated),
    }
}

/// The memory a texture lies in place in over a buffer in `own`'s memory, or why it is the counted
/// copy there: an import's ([`import_laid`]), or the export's kind.
fn own_laid(core: &Core, own: Own) -> Result<Laid, OverCause> {
    match own {
        Own::Import { handle, .. } => import_laid(core, handle),
        #[cfg(unix)]
        Own::Sparse { .. } | Own::Chunk { .. } => Err(OverCause::DmaBufs),
        // Its memory is dedicated to its buffer, and no image is bound in it
        // (VUID-vkBindImageMemory-memory-10926).
        Own::Export { .. } => Err(OverCause::Dedicated),
    }
}

/// The raw fd `import`, a dma-buf's import beneath a block, holds of it, from which a texture over
/// the block as an explicit `DRM_FORMAT_MOD_LINEAR` image makes its own import
/// (`memory::Block::dma_buf`); `None` where it holds none.
fn dma_buf_fd(import: &memory::Block) -> Option<i32> {
    #[cfg(unix)]
    return (import.dma_buf.as_ref()).map(std::os::fd::AsRawFd::as_raw_fd);
    #[cfg(not(unix))]
    {
        let _ = import;
        None
    }
}

/// No Metal counterpart, as Metal makes every texture over a buffer in place: a buffer that is not
/// made, over memory the runtime does not hold, for [`Device::texture_copy_cause`]: `length` bytes
/// at `offset` in the block `memory` would be, as [`Device::new_buffer`] takes both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedBuffer {
    /// The memory its block would be.
    pub memory: PlannedMemory,
    /// Its offset in that block, in bytes.
    pub offset: u64,
    /// Its length, in bytes.
    pub length: u64,
}

/// No Metal counterpart: the memory of a [`PlannedBuffer`]'s block, by its kind. A kind is here
/// where the answer needs nothing of the memory but its length. A block of the runtime's own is
/// not: its place in its allocation is known once it is taken. Nor is a dma-buf: its memory type
/// comes from its fd.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedMemory {
    /// An import of host memory ([`Device::import_host_memory`]).
    HostMemory {
        /// The bytes imported, as that call takes them.
        len: u64,
    },
}

/// What the decision whether a texture over a buffer lies in place reads of the buffer
/// ([`check_over`], [`over_bind`]): a made one's ([`Ground::of`]), or a planned one's
/// ([`Ground::planned`]).
struct Ground {
    /// The buffer's length.
    length: u64,
    /// The memory a texture over the buffer lies in place in, or why that memory takes none.
    kind: Result<Laid, OverCause>,
    /// Whether the bytes shaders reach are a block that spilled.
    spilled: bool,
    /// Where the driver may keep them compressed under the image and not under the buffer, the
    /// metric that counts the texture ([`Core::compresses_under`]).
    compressible: Option<Metric>,
    /// The allocation of the bytes shaders reach, null for a planned buffer, and the first of the
    /// texture's block's bytes there, with the buffer's in the block.
    memory: vk::DeviceMemory,
    base: u64,
    at: u64,
    /// The bytes from `base` an image may take: the block's, or a dma-buf's import's.
    bytes: u64,
    /// The `VkBuffer` commands reach those bytes through, null for a planned buffer, and the
    /// buffer's first byte there.
    buffer: (vk::Buffer, u64),
    /// The allocation's memory type, as one bit; for a planned buffer, each it may take.
    memory_types: u32,
    /// The dma-buf's import beneath the block (`memory::Block::beneath`), held while the texture is
    /// made, and the fd it holds of the dma-buf ([`dma_buf_fd`]).
    import: Option<Arc<Block>>,
    dma_buf: Option<i32>,
    /// The queue family of the other API that shares those bytes (`Memory::handed_family`).
    family: Option<u32>,
}

impl Ground {
    /// Of `buffer`, in the bytes shaders reach: a Managed buffer's device copy where it has one.
    fn of(core: &Core, buffer: &Buffer) -> Ground {
        let (block, copy) = buffer.held();
        let (memory, class, at) = match copy {
            Some(copy) => (copy.memory(), MemoryClass::Private, copy.offset()),
            None => (&block.memory, block.memory.class, buffer.offset()),
        };
        let own = block.memory.own.filter(|_| copy.is_none());
        let memory_type = match own {
            Some(Own::Import { memory_type, .. }) => memory_type,
            Some(_) => core.memory_type(class),
            None => core.block_type(memory),
        };
        let range = memory.range(at);
        // In a dma-buf's import beneath the block, its first byte is wherever the block lies there.
        let beneath = block.beneath().filter(|_| copy.is_none());
        let (allocation, within) = match &beneath {
            Some((import, within)) => (&import.memory, *within),
            None => (memory, 0),
        };
        let (allocated, base, bytes) = (
            allocation.device_memory(),
            allocation.base(),
            allocation.bytes(),
        );
        let import = beneath.map(|(import, _)| import);
        Ground {
            length: buffer.length(),
            kind: own.map_or(Ok(Laid::Own), |own| own_laid(core, own)),
            spilled: copy.is_none() && memory.spilled(),
            compressible: core.compresses_under(memory, buffer.object().heap().is_some()),
            memory: allocated,
            base,
            at: within + at,
            bytes,
            buffer: range,
            memory_types: 1 << memory_type,
            dma_buf: import.as_deref().and_then(dma_buf_fd),
            import,
            family: memory.handed_family(),
        }
    }

    /// Of `planned`, as [`Ground::of`] of the buffer once it is made, but that its memory type is
    /// each one its import may take ([`crate::import::host_types`]): an import's block starts at
    /// its allocation's first byte, and never spills.
    ///
    /// Err: the import's of its length, and [`Device::new_buffer`]'s of the range.
    fn planned(core: &Core, planned: PlannedBuffer) -> Result<Ground, Error> {
        let PlannedMemory::HostMemory { len } = planned.memory;
        let memory_types = crate::import::host_types(core, len)?;
        check_length(planned.length)?;
        check_place(len, planned.offset, planned.length)?;
        Ok(Ground {
            length: planned.length,
            kind: import_laid(core, ImportHandle::HostMemory),
            spilled: false,
            compressible: None,
            memory: vk::DeviceMemory::null(),
            base: 0,
            at: planned.offset,
            bytes: len,
            buffer: (vk::Buffer::null(), planned.offset),
            memory_types,
            import: None,
            dma_buf: None,
            family: None,
        })
    }
}

/// The format features of `format` in the tiling of the image `laid` makes, and in the optimal
/// tiling: the linear tiling's (`VkFormatProperties3::linearTilingFeatures`), or, for an explicit
/// `DRM_FORMAT_MOD_LINEAR` image, that modifier's tiling features with one memory plane, none
/// where the device lists no such entry for the format
/// ([`crate::surface::mod_linear_features`]).
fn tiling_features(
    core: &Core,
    laid: Laid,
    format: vk::Format,
) -> (vk::FormatFeatureFlags2, vk::FormatFeatureFlags2) {
    let (linear, optimal) = core.format_features(format);
    match laid {
        Laid::DmaBuf { explicit: true } => (
            crate::surface::mod_linear_features(core, format).unwrap_or_default(),
            optimal,
        ),
        _ => (linear, optimal),
    }
}

/// The largest extent of the in-place image `laid` makes of `plan` ([`check_over`]): its linear
/// image's ([`linear_extent`]), or, for an explicit `DRM_FORMAT_MOD_LINEAR` image, the external
/// image query's for the dma-buf's handle of that modifier's image
/// (`VkPhysicalDeviceImageDrmFormatModifierInfoEXT`), importable and compatible. Such an image
/// is always bound in an import of its own, dedicated to it, so an answer of dedicated only is no
/// bar.
fn laid_extent(core: &Core, shape: &Shape, plan: &Plan, laid: Laid) -> Option<vk::Extent3D> {
    let Laid::DmaBuf { explicit: true } = laid else {
        return linear_extent(core, shape, plan, laid.handle());
    };
    // The device tests' stand-ins, as for the linear image ([`linear_extent`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if linear_refused(core, plan) {
        return None;
    }
    let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let tiling = vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
    let (max, features) = imported_extent(core, shape, plan, handle, tiling)?;
    (features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)).then_some(max)
}

/// The largest extent of an image of `plan`'s format and linear usage of `shape`'s type, of
/// `tiling` (linear, or the explicit `DRM_FORMAT_MOD_LINEAR`'s), made for memory of the import
/// `handle`, with what its external query (`VkPhysicalDeviceExternalImageFormatInfo`) answers of
/// that memory, where the device makes one and answers the handle compatible.
fn imported_extent(
    core: &Core,
    shape: &Shape,
    plan: &Plan,
    handle: vk::ExternalMemoryHandleTypeFlags,
    tiling: vk::ImageTiling,
) -> Option<(vk::Extent3D, vk::ExternalMemoryFeatureFlags)> {
    let query = plan.query(shape, tiling, plan.linear_usage(), plan.flags(shape));
    let (memory, made) = query.external(core, handle, 0).ok()?;
    (memory.compatible_handle_types.contains(handle))
        .then_some((made.max_extent, memory.external_memory_features))
}

/// The memory a texture over a buffer in place lies in ([`check_over`]).
#[derive(Clone, Copy)]
enum Laid {
    /// A block of the runtime's own, or a Managed buffer's device copy: the image is made
    /// preinitialized, and its move home keeps the bytes.
    Own,
    /// A dma-buf's one import (`Device::import_dma_buf`, on Unix): the image is made for the
    /// dma-buf, undefined, and its move home acquires the bytes from the foreign queue family, from the general layout ([`Image::homing`]). `explicit`: the image is an
    /// explicit `DRM_FORMAT_MOD_LINEAR` one, its one plane at the texture's place in the dma-buf
    /// at its pitch, bound at the start of the texture's own import of the dma-buf, where the
    /// device makes no linear image for the dma-buf that binds in its import ([`check_over`]), or
    /// lays that image at another pitch or alignment ([`fit_over`]); else a linear image bound in
    /// the import.
    DmaBuf { explicit: bool },
    /// Host memory's import (`Device::import_host_memory`): the image is made for host memory's
    /// handle, undefined, and its move home comes between a save of the bytes
    /// under it and their write-back ([`Image::homing`]).
    HostMemory,
}

impl Laid {
    /// The handle of the import the image is made for.
    fn handle(self) -> Option<vk::ExternalMemoryHandleTypeFlags> {
        match self {
            Laid::Own => None,
            Laid::DmaBuf { .. } => Some(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
            Laid::HostMemory => Some(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT),
        }
    }
}

/// The bytes of a texel of a texture over a buffer that the runtime makes: 2D of one level,
/// sample and slice, of a color format of one texel an element.
///
/// Err: [`Gap::TextureOverBuffer`] for any other.
fn over_texel(d: &TextureDescriptor, plan: &Plan) -> Result<u64, Error> {
    let gap = || {
        Error::Unsupported(Gap::TextureOverBuffer {
            pixel_format: d.pixel_format,
        })
    };
    let one = d.mipmap_level_count == 1 && d.sample_count == 1 && d.array_length == 1;
    if d.texture_type != TextureType::Type2D || !one {
        return Err(gap());
    }
    let unit = (plan.unit)
        .filter(|unit| unit.aspect == vk::ImageAspectFlags::COLOR && unit.block == [1, 1])
        .ok_or_else(gap)?;
    Ok(u64::from(unit.bytes))
}

/// The format features an image of `usage` is used by in a view of `format`, which a linear image
/// is to keep where the device's optimal image of that format has them: copies (a blit encoder's
/// copies and fills are transfers; the runtime records no image blit); sampling and its linear
/// filter; a shader's reads and writes without a format; its atomics, in `R32_UINT`, `R32_SINT` and
/// `R64_UINT` alone; rendering and blending. A texture atomic reaches an image only through a view
/// of one of those three formats: Metal's texture atomics need an `R32Uint` or `R32Sint` texture,
/// or an `RG32Uint` one, whose `ulong` texels they reach through its 64-bit view ([`WORD_TEXELS`]),
/// and the translator refuses an atomic on a texture of any other texel type (`atomic_format` in
/// its `lower::texture::slot`), so no other format's optimal atomic is asked of its linear tiling.
/// A texture over a buffer takes this test in each format its image lists ([`linear_keeps`]), as
/// a surface plane in place does in its own (`crate::surface::held_usage`).
pub(crate) fn kept_features(
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> vk::FormatFeatureFlags2 {
    type F = vk::FormatFeatureFlags2;
    let mut kept = F::TRANSFER_SRC | F::TRANSFER_DST;
    if usage.contains(vk::ImageUsageFlags::SAMPLED) {
        kept |= F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR;
    }
    if usage.contains(vk::ImageUsageFlags::STORAGE) {
        kept |= F::STORAGE_IMAGE | F::STORAGE_READ_WITHOUT_FORMAT | F::STORAGE_WRITE_WITHOUT_FORMAT;
        if matches!(
            format,
            vk::Format::R32_UINT | vk::Format::R32_SINT | WORD_TEXELS
        ) {
            kept |= F::STORAGE_IMAGE_ATOMIC;
        }
    }
    if usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        kept |= F::COLOR_ATTACHMENT | F::COLOR_ATTACHMENT_BLEND;
    }
    kept
}

/// Whether an image of `extent` in `layers` layers is within what an image format query answered
/// (`properties`), its `maxExtent` and `maxArrayLayers` (`VUID-VkImageCreateInfo-extent-02252`,
/// `...-arrayLayers-02256`).
///
/// Err: [`Limit::TextureSize`] where it is past either.
pub(crate) fn size_within(
    extent: [u32; 3],
    layers: u32,
    properties: &vk::ImageFormatProperties,
) -> Result<(), Error> {
    let max = properties.max_extent;
    let max_extent = [max.width, max.height, max.depth];
    if extent.iter().zip(max_extent).any(|(&e, m)| e > m) || layers > properties.max_array_layers {
        return Err(Error::Limit(Limit::TextureSize {
            extent,
            layers,
            max_extent,
            max_layers: properties.max_array_layers,
        }));
    }
    Ok(())
}

/// Whether a surface plane of `d`, one 2D layer, is within what the image format query answered
/// of its image with its import's handle type (`import`): a Direct3D 11 plane's
/// (`Device::import_d3d11_surface`, on Windows), whose import can make a smaller image than the
/// query without the handle answers (`VUID-VkImageCreateInfo-extent-02252`).
///
/// Err: [`Limit::TextureSize`] carrying the import's `maxExtent` where the plane is past it.
#[cfg(any(windows, test))]
pub(crate) fn plane_within(
    d: &TextureDescriptor,
    import: &vk::ImageFormatProperties,
) -> Result<(), Error> {
    size_within([d.width, d.height, 1], 1, import)
}

/// Whether a device test has the linear query refuse `plan`'s image: extended for its views'
/// storage, with the input attachment usage, or with the sampled usage of a render target shaders
/// are not made to read.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
fn linear_refused(core: &Core, plan: &Plan) -> bool {
    [
        (plan.extended, &core.stands.extended_linear_refused),
        (plan.linear_inputs, &core.stands.linear_inputs_refused),
        (plan.linear_samples, &core.stands.linear_samples_refused),
    ]
    .iter()
    .any(|(asked, refused)| *asked && refused.load(std::sync::atomic::Ordering::Relaxed))
}

/// The largest extent of a linear image of `plan`'s format and usage of `shape`'s type, where the
/// device makes one; made for memory of the import `handle`, where the device makes one that such
/// memory binds at any place: its external query (`VkPhysicalDeviceExternalImageFormatInfo`)
/// answers the handle importable and compatible (`VUID-VkImageCreateInfo-pNext-00990`), and not
/// dedicated only.
fn linear_extent(
    core: &Core,
    shape: &Shape,
    plan: &Plan,
    handle: Option<vk::ExternalMemoryHandleTypeFlags>,
) -> Option<vk::Extent3D> {
    // The device tests' stand-ins for a device whose linear query refuses such an image.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if linear_refused(core, plan) {
        return None;
    }
    // The device tests' stand-in for a device whose external image query refuses a linear image
    // made for a dma-buf.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if handle == Some(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
        && (core.stands.linear_dma_buf_refused).load(std::sync::atomic::Ordering::Relaxed)
    {
        return None;
    }
    let tiling = vk::ImageTiling::LINEAR;
    let Some(handle) = handle else {
        let query = plan.query(shape, tiling, plan.linear_usage(), plan.flags(shape));
        return core
            .image_format_properties(&query)
            .map(|properties| properties.max_extent);
    };
    let (max, features) = imported_extent(core, shape, plan, handle, tiling)?;
    let binds = features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        && !features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY);
    binds.then_some(max)
}

/// The widths of the linear images [`Device::minimum_linear_texture_alignment`] lays, 3 rows
/// each.
const LINEAR_WIDTHS: [u32; 9] = [1, 3, 17, 64, 65, 100, 129, 1000, 1920];

/// The smallest power of two from `texel` (a texel's bytes, rounded up to one) to 4,096 at which
/// every `(row, pitch)`, a linear image's row bytes and the pitch the device lays it at, has its
/// pitch at the row rounded up to it; `None` where none has. A device that lays a row at the row
/// itself answers the texel's bytes: a texture over a buffer at any pitch of whole texels is then
/// its linear image.
pub(crate) fn linear_rounding(rows: &[(u64, u64)], texel: u64) -> Option<u64> {
    let first = texel.next_power_of_two().trailing_zeros();
    (first..=12).map(|power| 1u64 << power).find(|&candidate| {
        (rows.iter()).all(|&(row, pitch)| pitch == row.next_multiple_of(candidate))
    })
}

/// The bytes from its first texel that a render target over a buffer may reach in place: its own
/// `rows` (its height times its pitch) or the buffer's `rest` from it, the fewer. A store, a clear
/// or a resolve of an attachment may read and write back any byte of the subresource bound for it
/// (Vulkan's load and store operations), the bytes of its rows that are not texels among them, so
/// the attachment's backing must fit within both the texture's own rows and the buffer.
pub(crate) fn render_reach(rows: u64, rest: u64) -> u64 {
    rows.min(rest)
}

/// An attachment may have padding beyond the advertised subresource. Measure both ends from
/// the first texel. A linear image starts at its binding, an explicit dma-buf plane at its
/// offset in the import. Other usages (`None`) write only texels.
pub(crate) fn in_reach(layout: &vk::SubresourceLayout, required: u64, reach: Option<u64>) -> bool {
    let backing = required.saturating_sub(layout.offset);
    reach.is_none_or(|reach| layout.size.max(backing) <= reach)
}

/// The subresource layout (its offset, size and row pitch among them) and memory requirements
/// of a linear image of `d`, `shape` and `plan`, where the device makes one: the image is made,
/// read and destroyed, never bound.
fn linear_layout(
    core: &Core,
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &Plan,
) -> Option<(vk::SubresourceLayout, vk::MemoryRequirements)> {
    let max = linear_extent(core, shape, plan, None)?;
    if d.width > max.width || d.height > max.height {
        return None;
    }
    let mut list = plan.format_list();
    let info = image_info(d, shape, plan, &mut list)
        .tiling(vk::ImageTiling::LINEAR)
        .usage(plan.linear_usage())
        .initial_layout(vk::ImageLayout::PREINITIALIZED);
    let device = &core.device;
    // SAFETY: the device is live, and makes a linear image of the format, usage and extent.
    let image = unsafe { device.create_image(&info, None) }.ok()?;
    let color = vk::ImageSubresource {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        array_layer: 0,
    };
    // SAFETY: the image is the device's, linear, of one level and layer of a color format; it is
    // destroyed once read, never bound.
    let (layout, requirements) = unsafe {
        let layout = device.get_image_subresource_layout(image, color);
        let requirements = device.get_image_memory_requirements(image);
        device.destroy_image(image, None);
        (layout, requirements)
    };
    Some((layout, requirements))
}

/// The checks a texture's descriptor and a view's both take, with the shape and the usage taken:
/// an unknown usage is every usage, as Metal takes it.
fn checked(d: &TextureDescriptor) -> Result<(Shape, TextureUsage), Error> {
    let shape = shape(d)?;
    Ok((shape, usage_taken(d)))
}

/// The usage a descriptor takes: its own, every usage for Metal's unknown usage, and
/// `ShaderWrite` beside the private bit `BlockWritesOnly` (`0x10000`), as Metal takes them. The
/// public `MTLTexture.h` of macOS 27.0.1 does not define that bit. On an Apple M3 Max under macOS
/// 27.0.1, a kernel's write through an `access::write` slot to an `RGBA8Unorm` texture of
/// `ShaderRead | RenderTarget | BlockWritesOnly` (`0x10005`) lands, Shared and Private, and Metal's
/// validation passes it, where it stops the same write to a texture of `0x5`. So the texture takes
/// the storage element and the writes of a `ShaderWrite` one.
fn usage_taken(d: &TextureDescriptor) -> TextureUsage {
    match d.usage.is_empty() {
        true => {
            TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE
                | TextureUsage::RENDER_TARGET
                | TextureUsage::PIXEL_FORMAT_VIEW
        }
        false if d.usage.contains(TextureUsage::BLOCK_WRITES_ONLY) => {
            d.usage | TextureUsage::SHADER_WRITE
        }
        false => d.usage,
    }
}

/// The checks a texture's own descriptor takes: [`checked`]'s, and no shader-write usage stated with
/// a swizzle (render targets store unswizzled through identity attachment views). Metal makes a
/// swizzled texture of its unknown usage, which states none, and it takes every use as a swizzled
/// view of an unswizzled one does. A 4:2:2 texture's
/// usage is of its reads alone: Metal makes one of any usage and reads it as one made to be read,
/// and its image, which holds its bytes, takes no storage or attachment use. A function's write of
/// it finds no storage element ([`Gap::StorageElement`]), and a pass that attaches it is refused
/// where it does ([`ChromaPairsGap::RenderTarget`]).
fn own_checks(d: &TextureDescriptor) -> Result<(Shape, TextureUsage), Error> {
    let (shape, usage) = checked(d)?;
    let writes = usage.contains(TextureUsage::SHADER_WRITE) && !d.usage.is_empty();
    if d.swizzle != TextureSwizzleChannels::DEFAULT && writes {
        return Err(Error::Refused(Refusal::TextureSwizzleWithWrites));
    }
    let taken = match d.pixel_format {
        PixelFormat::GBGR422 | PixelFormat::BGRG422 => {
            match usage.contains(TextureUsage::SHADER_READ) {
                true => TextureUsage::SHADER_READ,
                false => TextureUsage::UNKNOWN,
            }
        }
        _ => usage,
    };
    Ok((shape, taken))
}

/// The texture whose image holds the stencil outputs of a pass's draws (`crate::stencil_values`):
/// an array of `layers` slices, of `samples` samples.
pub(crate) fn stencil_values(
    [width, height]: [u32; 2],
    [layers, samples]: [u32; 2],
) -> TextureDescriptor {
    let ty = match samples {
        1 => TextureType::Type2DArray,
        _ => TextureType::Type2DMultisampleArray,
    };
    let mut d = TextureDescriptor::new(ty, PixelFormat::R8Unorm, width, height);
    d.array_length = layers;
    d.sample_count = samples;
    d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Private;
    d
}

/// The image passes resolve a level of `texture`, a depth or stencil one whose image takes no
/// attachment usage, into ([`DepthResolved`]): of the texture's format, `extent` and `layers`, the
/// image a Private render target of them is made with, and its one view of every layer.
///
/// Err: what that render target refuses as [`Device::new_texture`] makes it; [`Gap::RenderPass`] of
/// [`RenderPassKind::ResolveUsage`] where its image is of another format; [`Error::Vulkan`] where
/// the image or its view cannot be made.
fn depth_resolve_image(
    texture: &TextureInner,
    extent: [u32; 2],
    layers: u32,
) -> Result<Resolved, Error> {
    let core = &texture.core;
    let (kind, view_type) = match layers {
        1 => (TextureType::Type2D, vk::ImageViewType::TYPE_2D),
        _ => (TextureType::Type2DArray, vk::ImageViewType::TYPE_2D_ARRAY),
    };
    let pixel_format = texture.root().descriptor.pixel_format;
    let mut d = TextureDescriptor::new(kind, pixel_format, extent[0], extent[1]);
    d.array_length = layers;
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Private;
    let (shape, usage) = own_checks(&d)?;
    // It is resolved into and copied out of alone: no shader's view.
    let plan = Plan {
        sampled: None,
        storage: false,
        alias: None,
        ..plan(core, &d, usage, &shape)?
    };
    if plan.format != texture.format {
        return Err(Error::Unsupported(Gap::RenderPass {
            kind: RenderPassKind::ResolveUsage,
        }));
    }
    // SAFETY: the device is live, and the plan was checked against its image format query.
    let (image, backing, bytes, ..) = unsafe { make(core, &d, &shape, &plan, Bind::Pooled) }
        .map_err(|unmade| unmade.error(&d))?;
    core.counters.rise(Gauge::ResolveImages);
    core.counters.rise_by(Gauge::ResolveImageBytes, bytes);
    let mut made = Resolved {
        core: Arc::clone(core),
        image,
        backing,
        bytes,
        views: Vec::new(),
    };
    let range = vk::ImageSubresourceRange {
        aspect_mask: plan.aspects,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: layers,
    };
    let (identity, usage) = (
        vk::ComponentMapping::default(),
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    // SAFETY: the image is bound, of one level and these layers, of the plan's format, with the
    // attachment usage that a render target's plan gives it; a refusal frees it as `made` drops.
    let view = unsafe {
        image_view(
            core,
            image,
            view_type,
            plan.format,
            identity,
            range,
            Some(usage),
        )
    }?;
    made.views
        .push((plan.format, AttachmentView::whole(view, layers)));
    Ok(made)
}

/// `swizzle` over `parent`'s, as Metal combines a view's swizzle with its parent texture's: each
/// channel the view takes from red, green, blue or alpha is that channel of the parent as the
/// parent's swizzle reads it, and zero and one stay (Apple's example: `[R, G, A, B]` over
/// `[R, 1, 1, G]` is `[R, 1, G, 1]`).
pub(crate) fn combined(
    parent: TextureSwizzleChannels,
    swizzle: TextureSwizzleChannels,
) -> TextureSwizzleChannels {
    let of = |source| match source {
        TextureSwizzle::Red => parent.red,
        TextureSwizzle::Green => parent.green,
        TextureSwizzle::Blue => parent.blue,
        TextureSwizzle::Alpha => parent.alpha,
        other => other,
    };
    TextureSwizzleChannels {
        red: of(swizzle.red),
        green: of(swizzle.green),
        blue: of(swizzle.blue),
        alpha: of(swizzle.alpha),
    }
}

/// Metal's rule for the type of a texture of a depth or stencil format: a 2D or a cube one, of
/// samples and slices too.
///
/// A view and a texture over a buffer never reach the refusal: a view keeps its texture's
/// dimension, and [`over_format`] refuses the format before its type is read.
///
/// Err: [`Refusal::DepthStencilTextureType`] for a 1D, 1D array or 3D one and a texture buffer.
fn depth_stencil_type(d: &TextureDescriptor) -> Result<(), Error> {
    use TextureType as T;
    let other = matches!(
        d.texture_type,
        T::Type1D | T::Type1DArray | T::Type3D | T::TextureBuffer
    );
    match other && formats::is_depth_stencil(d.pixel_format) {
        true => Err(Error::Refused(Refusal::DepthStencilTextureType {
            pixel_format: d.pixel_format,
            texture_type: d.texture_type,
        })),
        false => Ok(()),
    }
}

/// Checks a descriptor's shape as Metal does.
pub(crate) fn shape(d: &TextureDescriptor) -> Result<Shape, Error> {
    use TextureType as T;
    // A texture buffer has no image: its texels are a buffer's bytes ([`Buffer::new_texture`]).
    let not_over = || Error::Refused(Refusal::TextureBufferNotOverBuffer);
    let (image_type, flags) = formats::image_type(d.texture_type).ok_or_else(not_over)?;
    let view_type = formats::image_view_type(d.texture_type).ok_or_else(not_over)?;
    depth_stencil_type(d)?;
    let refused = |refusal| Err(Error::Refused(refusal));
    if d.width == 0 || d.height == 0 || d.depth == 0 {
        return refused(Refusal::TextureZeroExtent);
    }
    let (one_d, three_d) = (
        matches!(d.texture_type, T::Type1D | T::Type1DArray),
        d.texture_type == T::Type3D,
    );
    if (one_d && d.height != 1) || (!three_d && d.depth != 1) {
        return refused(Refusal::TextureExtentForType);
    }
    let cube = matches!(d.texture_type, T::Cube | T::CubeArray);
    if cube && d.width != d.height {
        return refused(Refusal::TextureCubeNotSquare);
    }
    let array = matches!(
        d.texture_type,
        T::Type1DArray | T::Type2DArray | T::CubeArray | T::Type2DMultisampleArray
    );
    if d.array_length == 0 || (!array && d.array_length != 1) {
        return refused(Refusal::TextureArrayLength {
            array_length: d.array_length,
        });
    }
    let multisample = multisampled(d.texture_type);
    if d.sample_count == 0 || (!multisample && d.sample_count != 1) {
        return refused(Refusal::TextureSampleCount {
            sample_count: d.sample_count,
        });
    }
    // Metal's rules for a 4:2:2 texture: 2D, of an even width and one level.
    if matches!(d.pixel_format, PixelFormat::GBGR422 | PixelFormat::BGRG422) {
        let rule = if d.texture_type != T::Type2D {
            Some(ChromaPairsRule::TextureType)
        } else if !d.width.is_multiple_of(2) {
            Some(ChromaPairsRule::OddWidth)
        } else if d.mipmap_level_count != 1 {
            Some(ChromaPairsRule::Levels)
        } else {
            None
        };
        if let Some(rule) = rule {
            return refused(Refusal::ChromaPairs {
                pixel_format: d.pixel_format,
                rule,
            });
        }
    }
    let max = match multisample || one_d {
        true => 1,
        false => 32 - d.width.max(d.height).max(d.depth).leading_zeros(),
    };
    if d.mipmap_level_count == 0 || d.mipmap_level_count > max {
        return refused(Refusal::TextureLevelCount {
            levels: d.mipmap_level_count,
            max,
        });
    }
    let layers =
        match cube {
            true => d.array_length.checked_mul(6).ok_or(Error::Refused(
                Refusal::TextureArrayLength {
                    array_length: d.array_length,
                },
            ))?,
            false => d.array_length,
        };
    Ok(Shape {
        image_type: image_type.into(),
        flags: flags.into(),
        view_type: view_type.into(),
        extent: [d.width, d.height, d.depth],
        layers,
    })
}

/// Decides the image, its views and its home layout, and checks them against the device's image
/// format query. A texture shaders write whose own format the device does not store, where a
/// format it lists for its views does, is extended for those views' storage (`Plan::extended`)
/// where the device's image format query makes the extended image with every usage, flag and
/// sample count it makes the plain one with; else it is made plain, and its views of another
/// format have no storage element (`Gap::StorageElement`). The device's answers come from what it
/// keeps (`crate::facts`): each query and each profile-decided form asked once for the device's
/// life, the texture's extent, levels and layers compared at each plan. Timed as one
/// [`Metrics::texture_plans`](crate::Metrics::texture_plans).
fn plan(
    core: &Core,
    d: &TextureDescriptor,
    usage: TextureUsage,
    shape: &Shape,
) -> Result<Plan, Error> {
    let kept = Kept {
        facts: &core.facts,
        counters: Some(&core.counters),
    };
    let planned = (core.counters).time(Part::TexturePlan, 0, || {
        plan_from(core, kept, d, usage, shape)
    });
    // The device tests compare every plan made from the kept answers with one made from answers
    // asked now.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    {
        let fresh = crate::facts::Facts::new();
        let fresh = Kept {
            facts: &fresh,
            counters: None,
        };
        let asked = plan_from(core, fresh, d, usage, shape);
        assert!(
            planned.as_ref().ok() == asked.as_ref().ok(),
            "a plan of {d:?} from the kept answers is not the one asked now"
        );
    }
    planned
}

/// Where a plan takes the device's answers from (`crate::facts`): the device's own maps, whose
/// entries count in its gauges, or, for the device tests' comparison, maps of their own.
#[derive(Clone, Copy)]
struct Kept<'a> {
    facts: &'a crate::facts::Facts,
    counters: Option<&'a Counters>,
}

impl Kept<'_> {
    /// The part of a plan the device profile alone decides, from the descriptor's format, type,
    /// swizzle and sample count and the usage, and kept by those (`crate::facts::FormKey`):
    /// [`form`]'s, with what [`listed`] adds for an image of its own that `extend` states, or
    /// `None` for a view of another texture's image. The key holds no level count, which [`form`]
    /// reads of a linear padded plane ([`padded_plane`]): a caller asks one of a single level only.
    fn form(
        self,
        core: &Core,
        d: &TextureDescriptor,
        usage: TextureUsage,
        extend: Option<bool>,
    ) -> Result<Plan, Error> {
        let key = crate::facts::FormKey {
            pixel_format: d.pixel_format,
            texture_type: d.texture_type,
            usage,
            swizzle: d.swizzle,
            sample_count: d.sample_count,
            extend,
        };
        let profile = core.translator.profile();
        self.facts.form(key, self.counters, || {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            if self.counters.is_some() {
                (core.stands.forms_made).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let plan = form(profile, d, usage)?;
            Ok(match extend {
                Some(extend) => listed(profile, d, usage, plan, extend),
                None => plan,
            })
        })
    }
}

/// [`form`]'s plan of a view of `d` and `usage` over another texture's image, from what the device
/// keeps ([`Kept::form`]): a view of a class made before walks no profile.
fn view_form(core: &Core, d: &TextureDescriptor, usage: TextureUsage) -> Result<Plan, Error> {
    if d.mipmap_level_count != 1 && padded_plane(d.pixel_format).is_some() {
        return form(core.translator.profile(), d, usage);
    }
    let kept = Kept {
        facts: &core.facts,
        counters: Some(&core.counters),
    };
    let taken = kept.form(core, d, usage, None);
    // The device tests compare every view's form from the kept answers with one made now.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    assert!(
        taken.as_ref().ok() == form(core.translator.profile(), d, usage).as_ref().ok(),
        "a view of {d:?} from the kept answers is not the one made now"
    );
    taken
}

/// [`plan`]'s plan, its answers from `kept`.
fn plan_from(
    core: &Core,
    kept: Kept<'_>,
    d: &TextureDescriptor,
    usage: TextureUsage,
    shape: &Shape,
) -> Result<Plan, Error> {
    match planned(core, kept, d, usage, shape, true) {
        Ok(plan) if !plan.extended => Ok(plan),
        extended => {
            let plain = planned(core, kept, d, usage, shape, false)?;
            Ok(match extended {
                Ok(extended) if extended.keeps(&plain) => extended,
                _ => plain,
            })
        }
    }
}

/// [`plan`]'s plan, extended where `extend` and the texture takes it, its answers from `kept`.
fn planned(
    core: &Core,
    kept: Kept<'_>,
    d: &TextureDescriptor,
    usage: TextureUsage,
    shape: &Shape,
    extend: bool,
) -> Result<Plan, Error> {
    let pf = d.pixel_format;
    let gap = |cause| {
        Error::Unsupported(Gap::TextureFormat {
            pixel_format: pf,
            cause,
        })
    };
    // FormKey omits levels. Check even on a cache hit.
    if d.mipmap_level_count != 1 && padded_plane(pf).is_some() {
        return Err(gap(TextureFormatCause::Conversion));
    }
    let mut plan = kept.form(core, d, usage, Some(extend))?;
    let counted = plan.count_levels(d);
    // A texture of a format with a second plane that shaders read or a pass renders holds the
    // plane in an image of its own ([`Image`]'s `plane`): one of a type but 2D, or that shaders
    // read on a device that holds no set 2 layout (`crate::arrays`), whose element the plane's
    // sampled view is, a 2D image's, is not made. The formats `listed` adds and its storage usage
    // change neither what this reads of the plan.
    if plan.second_of(d).is_some()
        && ((plan.read && core.arrays.planes_layout().is_none())
            || d.texture_type != TextureType::Type2D)
    {
        return Err(gap(TextureFormatCause::SecondPlane));
    }
    // A square 2D array of six slices or more is made cube-compatible where the device's image
    // format query takes the flag (`Plan::cube`).
    let mut cube =
        d.texture_type == TextureType::Type2DArray && d.width == d.height && d.array_length >= 6;
    let cube_flag = |cube: bool| match cube {
        true => vk::ImageCreateFlags::CUBE_COMPATIBLE,
        false => vk::ImageCreateFlags::empty(),
    };
    // A draw may read an attachment of its own pass through such a texture
    // (`crate::render_encoder`): in the feedback layout where the device has the attachment
    // feedback loop, else through a copy into the image's shadow. The image takes the sampled
    // usage for it where shaders do not read the texture.
    let mut attachment_reads = plan.reads_attachments();
    let looped = attachment_reads && core.capabilities.feedback_loop;
    let mut image_usage = plan.usage;
    if attachment_reads {
        image_usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if looped {
        image_usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
    }
    // A one-sample colour texture that Metal does not render into takes the attachment usage
    // too, where its format's features hold it, so that a pass resolves into it
    // (`Plan::resolves`). It is no render target: it reads no attachment of its own pass. A 3D
    // texture takes it for the levels the runtime draws of its views in other formats alone.
    let volume = d.texture_type == TextureType::Type3D
        && d.mipmap_level_count > 1
        && usage.contains(TextureUsage::PIXEL_FORMAT_VIEW);
    let layered = matches!(
        d.texture_type,
        TextureType::Type2D | TextureType::Type2DArray | TextureType::Cube | TextureType::CubeArray
    );
    // One whose format the device renders as its word alone is an image of the word's format, which
    // takes the usage (`Plan::passed_word`), and so is a 3D texture of more than one level, for its
    // levels.
    let word = (plan.passed_word(core, d)).filter(|_| layered || d.mipmap_level_count > 1);
    if let Some(word) = word {
        plan.hold_word(word);
    }
    plan.resolves = plan.samples == vk::SampleCountFlags::TYPE_1
        && plan.aspects == vk::ImageAspectFlags::COLOR
        && !image_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        && (word.is_some()
            || ((plan.supported).contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                && (volume || layered)));
    let ask =
        |query: &crate::facts::ImageQuery| core.kept_image_format(kept.facts, kept.counters, query);
    let mut query = plan.query(
        shape,
        vk::ImageTiling::OPTIMAL,
        image_usage | plan.own_usage(),
        plan.flags(shape) | cube_flag(cube),
    );
    let mut properties = ask(&query);
    // Where the query does not make the image with the attachment usage at the texture's
    // samples, extent and layers, it is made without it, of its own format, and a pass does not
    // resolve into it.
    let samples = plan.samples;
    let fits = |properties: &Option<vk::ImageFormatProperties>| {
        properties.is_some_and(|p| {
            let max = [p.max_extent.width, p.max_extent.height, p.max_extent.depth];
            p.sample_counts.contains(samples)
                && shape.extent.iter().zip(max).all(|(&e, m)| e <= m)
                && shape.layers <= p.max_array_layers
        })
    };
    if plan.resolves && !fits(&properties) {
        plan.resolves = false;
        plan.drop_word();
        let flags = plan.flags(shape) | cube_flag(cube);
        query = plan.query(shape, vk::ImageTiling::OPTIMAL, image_usage, flags);
        properties = ask(&query);
    }
    // A square 2D array whose format the device does not make cube-compatible is made without
    // the flag, and a cube view of it is `TextureViewKind::CubeOfArray`.
    if properties.is_none() && cube {
        cube = false;
        query.flags = plan.flags(shape);
        properties = ask(&query);
    }
    // The query with another usage, of the same format, flags and listed formats.
    let with = |usage| crate::facts::ImageQuery {
        usage,
        ..query.clone()
    };
    // Whether the query makes the image at the texture's sample count. The query intersects the
    // counts of each usage, and the sampled usage's can be fewer than the attachment's (a
    // sampled integer format's need be one alone, any other format's one and four).
    let takes = |properties: &Option<vk::ImageFormatProperties>| {
        properties.is_some_and(|p| p.sample_counts.contains(samples))
    };
    // A format the device makes, at its sample count, without the usages the attachment reads
    // add alone is made so, and its draws read no attachment of their own pass through it.
    if attachment_reads && !takes(&properties) {
        attachment_reads = false;
        image_usage = plan.usage;
        properties = ask(&with(image_usage));
    }
    // Likewise a format the device makes no shadow of at its sample count: a target shaders do
    // not read is then made without the sampled usage.
    if properties.is_some() && attachment_reads && !looped {
        attachment_reads = takes(&ask(&with(SHADOW_USAGE)));
        if !attachment_reads && image_usage != plan.usage {
            image_usage = plan.usage;
            properties = ask(&with(image_usage));
        }
    }
    // Without the loop, a pass whose colours are each their own input renders through a render
    // pass object whose one subpass takes each as its input attachment too (`crate::render_pass`,
    // the own inputs form): a colour render target's image takes the input attachment usage where
    // its query makes the image with it, at home in the general layout, the one such a pass
    // renders it in, in place of the attachment layout. Else a pass that attaches it takes the no
    // inputs form.
    let input = vk::ImageUsageFlags::INPUT_ATTACHMENT;
    let inputs = !core.capabilities.feedback_loop
        && properties.is_some()
        && plan.aspects == vk::ImageAspectFlags::COLOR
        && image_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        && plan.supported.contains(input)
        && takes(&ask(&with(image_usage | input)));
    if inputs {
        image_usage |= input;
        if plan.home == vk::ImageLayout::ATTACHMENT_OPTIMAL {
            plan.home = vk::ImageLayout::GENERAL;
        }
    }
    // Under unified image layouts every image is at home in the general layout (`Core::home`).
    plan.home = core.home(plan.home);
    let properties = properties.ok_or_else(|| gap(TextureFormatCause::ImageQuery))?;
    size_within(shape.extent, shape.layers, &properties)?;
    if !d.sample_count.is_power_of_two() || !properties.sample_counts.contains(plan.samples) {
        return Err(Error::Limit(Limit::TextureSamples {
            sample_count: d.sample_count,
            counts: properties.sample_counts.as_raw(),
        }));
    }
    plan.usage = image_usage;
    // A multisample depth target a pass renders at positions of its own (`Plan::positions`).
    if samples != vk::SampleCountFlags::TYPE_1
        && plan.aspects.contains(vk::ImageAspectFlags::DEPTH)
        && image_usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        && core.sample_locations.is_some()
    {
        let mut query = with(image_usage);
        query.flags |= vk::ImageCreateFlags::SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT;
        plan.positions = fits(&ask(&query));
    }
    plan.attachment_reads = attachment_reads;
    plan.cube = cube;
    let plane_fits = |second: Plan| {
        let query = crate::facts::ImageQuery {
            format: second.format,
            ty: shape.image_type,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: second.usage,
            flags: second.flags(shape),
            view_formats: Vec::new(),
        };
        fits(&ask(&query))
    };
    // The second plane of a render target whose own image reads attachments through the loop is
    // at home in the feedback layout, where the device's image format query makes it so at the
    // texture's extent (`Plan::plane_loop`).
    if attachment_reads && looped {
        plan.plane_loop = true;
        plan.plane_loop = plan.second_of(d).is_none_or(plane_fits);
    }
    // Without the loop, the second plane of a colour render target takes the input attachment
    // usage where the device's image format query makes it so at the texture's extent
    // (`Plan::plane_inputs`), so an own-inputs render pass can read it in place via `subpassLoad`.
    if inputs && formats::second_plane(d.pixel_format).is_some() {
        plan.plane_inputs = true;
        plan.plane_inputs = plan.second_of(d).is_some_and(plane_fits);
    }
    if !plan.read && !attachment_reads && !counted {
        plan.sampled = None;
    }
    Ok(plan)
}

/// Adds `word`'s format to `list`, the formats an image lists for its views, with `own`, the
/// texture's, where the image was not mutable.
fn list_word(list: &mut Vec<vk::Format>, own: vk::Format, word: WordAttachment) {
    let word: vk::Format = word.word_format().into();
    if list.is_empty() {
        list.push(own);
    }
    if !list.contains(&word) {
        list.push(word);
    }
}

/// `form`'s `plan` of a texture of `d` and `usage`, with the formats its image lists for its views
/// ([`view_formats`], and its word's where it renders through it, `Plan::attachment_word`), and
/// extended for their storage where `extend` and the texture takes it (`Plan::extended`): the
/// parts of [`planned`]'s plan that the device profile alone decides.
fn listed(
    profile: &metal2vulkan::device::DeviceProfile,
    d: &TextureDescriptor,
    usage: TextureUsage,
    mut plan: Plan,
    extend: bool,
) -> Plan {
    // What the views of its texels are of, whose own format is none of the device's.
    if plan.unpacked.is_some() {
        plan.view_formats = blocks::listed(plan.format);
        return plan;
    }
    let pf = d.pixel_format;
    let words = !multisampled(d.texture_type);
    let (mut view_formats, stored) = view_formats(profile, (pf, usage), &plan, words);
    // A texture that renders through its word is an image of the word's format that lists its
    // own (`Plan::attachment_word`).
    if let Some(word) = plan.attachment_word {
        list_word(&mut view_formats, plan.format, word);
    }
    if word_views(profile, (pf, usage), &plan) {
        if view_formats.is_empty() {
            view_formats.push(plan.format);
        }
        view_formats.push(WORD_TEXELS);
    }
    let written = usage.contains(TextureUsage::SHADER_WRITE) && !multisampled(d.texture_type);
    // A texture made for shader writes whose own format the device does not store is written
    // through a view of its format's storage alias, which the image lists (`Plan::alias`).
    let alias = (extend && written && !plan.storage)
        .then(|| storage_alias(profile, pf, plan.format))
        .flatten();
    if let Some(alias) = alias.filter(|alias| alias.format != plan.format) {
        if view_formats.is_empty() {
            view_formats.push(plan.format);
        }
        if !view_formats.contains(&alias.format) {
            view_formats.push(alias.format);
        }
    }
    // One read as storage through a view of another format lists that (`Plan::read_form`).
    plan.read_form = (written && usage.contains(TextureUsage::SHADER_READ) && plan.storage)
        .then(|| read_form(profile, pf, &plan))
        .flatten();
    if let Some(form) = plan.read_form.filter(|form| form.format != plan.format) {
        if view_formats.is_empty() {
            view_formats.push(plan.format);
        }
        if !view_formats.contains(&form.format) {
            view_formats.push(form.format);
        }
    }
    plan.view_formats = view_formats;
    plan.extended = extend && written && !plan.storage && (stored || alias.is_some());
    if plan.extended {
        plan.usage |= vk::ImageUsageFlags::STORAGE;
        plan.alias = alias;
        plan.storage = plan.padded_storage(profile, alias);
    }
    plan
}

/// Whether an image of `plan`, of a texture of `pf` and `usage`, lists the 64-bit format a texture
/// atomic updates a `ulong` texel through ([`WORD_TEXELS`]): Metal's texture atomics take a `ulong`
/// texture of `RG32Uint` with `ShaderAtomic` usage alone, and the device takes them where it enables
/// `shaderImageInt64Atomics`, whose optimal tiling of the format has them. No other texture is made
/// so, nor any on a device without the feature: the list makes the image mutable, which may cost it
/// its compression.
fn word_views(
    profile: &metal2vulkan::device::DeviceProfile,
    (pf, usage): (PixelFormat, TextureUsage),
    plan: &Plan,
) -> bool {
    pf == PixelFormat::RG32Uint
        && usage.contains(TextureUsage::SHADER_ATOMIC)
        && plan.storage
        && profile.image_int64_atomics()
}

/// Whether a format held so gives Metal's values through its view, with no conversion in the
/// shader but the one every identity function makes where a texture's word names it: an
/// extended-range format held as the UNORM codes of its bits (`ExtendedRangeUnorm`), whose
/// `float` sample, gather and read map the codes to Metal's values; or the one a function
/// lowered for the texture makes: a 4:2:2 format held as its bytes (`ChromaPairs`), whose reads,
/// samples and gathers a function lowered under `LoweringInputs::chroma_pairs` or
/// `chroma_handles` decodes.
fn viewed(emulation: FormatEmulation) -> bool {
    matches!(
        emulation,
        FormatEmulation::Direct
            | FormatEmulation::SwizzledView
            | FormatEmulation::ExtendedRangeUnorm
            | FormatEmulation::ChromaPairs
            | FormatEmulation::AlphaInRed
            | FormatEmulation::RotatedView
            | FormatEmulation::XChannel
            | FormatEmulation::DepthInCombined
            | FormatEmulation::StencilInCombined
    )
}

/// The formats an image of `plan`, of a texture of `pf` and `usage`, lists for its views, its own
/// first: those Metal views such a texture as (its sRGB sibling, and with `PixelFormatView` usage
/// every format `metal::format::views_with_usage` takes) that the device holds for the usage in a
/// viewed form of the image format's class, a render target's `words` among them, which the device
/// samples and renders through their word's format (`WordAttachment::of`), as [`form`] has it.
/// Empty where there is none but its own: the image is then not mutable. With whether the device
/// stores one of the others ([`stores`]).
fn view_formats(
    profile: &metal2vulkan::device::DeviceProfile,
    (pf, usage): (PixelFormat, TextureUsage),
    plan: &Plan,
    words: bool,
) -> (Vec<vk::Format>, bool) {
    let others: Vec<PixelFormat> = match usage.contains(TextureUsage::PIXEL_FORMAT_VIEW) {
        true => (PixelFormat::ALL.iter().copied())
            .filter(|&view| view != pf && formats::views_with_usage(pf, view))
            .collect(),
        false => formats::srgb_sibling(pf).into_iter().collect(),
    };
    let mut list = vec![plan.format];
    let mut stored = false;
    for view in others {
        let mut usages = formats::texture_usages(view, usage);
        if words && WordAttachment::of(view, profile).is_some() {
            usages.remove(&FormatUsage::ColorAttachment);
        }
        let Ok(mapping) = formats::vk_format(view, &usages, profile) else {
            continue;
        };
        let class = mapping.format.block().map(|block| block.class);
        let format: vk::Format = mapping.format.into();
        if viewed(mapping.emulation) && class == Some(plan.class) && !list.contains(&format) {
            list.push(format);
            stored |= stores(profile, &mapping);
        }
    }
    if list.len() == 1 {
        list.clear();
    }
    (list, stored)
}

/// Whether the device stores a texture held as `mapping` through a storage image declared without
/// a format: the format held directly, with the storage image and its writes without a format,
/// and no sRGB format on any device, whatever its features: an 8-bit sRGB texture is stored
/// through its UNORM twin's view ([`storage_alias`]), one form on every device. A depth or stencil
/// format is never one, though a device may offer it as a storage image: no Metal shader writes one.
fn stores(profile: &metal2vulkan::device::DeviceProfile, mapping: &formats::FormatMapping) -> bool {
    let color = (mapping.format.block())
        .and_then(|block| block.color)
        .is_some_and(|color| color != metal2vulkan::vk::NumericFormat::Srgb);
    mapping.emulation == FormatEmulation::Direct
        && color
        && profile.supports_format(mapping.format, FormatUsage::StorageImage)
        && profile.supports_format(mapping.format, FormatUsage::StorageImageWriteWithoutFormat)
}

/// How a texture made for shader writes whose own format the device does not store through a
/// storage view ([`stores`]) is written ([`Plan`]'s `alias`): through a view of its format's
/// storage alias, in the run of level elements a slot reads ([`TextureObject::hold_levels`]).
/// A padded plane can also expose its unsigned element to compute handles ([`Plan::padded_storage`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct StorageAlias {
    /// The format of the alias's views: the choice's, or, for a choice declared without a format,
    /// the image's own.
    pub(crate) format: vk::Format,
    /// How a function's variant declares and converts a slot bound to the texture.
    pub(crate) form: AliasForm,
}

impl StorageAlias {
    /// The alias of a view in `pf` of the texture of this one, which is held as its two planes over
    /// a surface whose range and matrix its form holds.
    fn of_planes(self, pf: PixelFormat) -> Option<StorageAlias> {
        let AliasForm::Choice(choice) = self.form else {
            return None;
        };
        let conversion = match choice.class {
            StorageImageClass::Planes(PlaneStore::Converted(range, matrix))
            | StorageImageClass::Planes(PlaneStore::Encoded(range, matrix)) => (range, matrix),
            // The codes themselves, which no twin encodes.
            StorageImageClass::Planes(_) => return Some(self),
            _ => return None,
        };
        let choice = formats::plane_store_choice(pf, conversion)?;
        Some(StorageAlias {
            form: AliasForm::Choice(choice),
            ..self
        })
    }
}

/// What a variant of a function lowers a slot bound to a texture written through its storage
/// alias under. The key of such a variant holds it ([`crate::kernel_map::Aliases`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AliasForm {
    /// The format's storage choice (`metal::format::storage_image_choice`,
    /// `LoweringInputs::storage_images`), whose class converts the slot's texels or whose view is
    /// of another format.
    Choice(StorageImageChoice),
    /// The raw form of a format held as the UNORM codes of its bits
    /// (`metal::format::ExtendedRange::of_codes`, `LoweringInputs::extended_range`): the slot is
    /// declared of the form's raw format, whose texels its reads decode and its writes encode.
    Codes(ExtendedRange),
}

/// A photo plane holds the ten significant bits at the top of each 16-bit word.
/// Both sampled and storage slots need the translator's raw-code variant.
fn padded_plane(pf: PixelFormat) -> Option<ExtendedRange> {
    ExtendedRange::of(pf).filter(|form| form.linear_padded_plane())
}

/// The storage alias of a texture of `pf` whose image is of `image` ([`StorageAlias`]): for
/// `BGR10_XR` and `BGRA10_XR`, held as the UNORM codes of their bits, their raw texels through
/// `R32_UINT` and `R16G16B16A16_UINT` (`ExtendedRange::of_codes`), where the device stores that
/// format; else the format's storage choice for a slot that reads and writes it
/// (`metal::format::storage_image_choice`), where the slot holds the texture through it
/// (`StorageImageChoice::through_alias`): `BGRA8Unorm` and `BGR10A2Unorm` through
/// `R8G8B8A8_UNORM` and `A2B10G10R10_UNORM_PACK32` with red and blue exchanged, an 8-bit sRGB
/// format through its UNORM twin, encoded, `RGB9E5Float` through `R32_UINT` holding Metal's
/// word, `A8Unorm` held in red, an RGBX format through its RGBA twin. `None` for a format with no
/// such form on the device (a format it stores only through its declared format, whose slot the
/// identity domains refuse).
fn storage_alias(
    profile: &metal2vulkan::device::DeviceProfile,
    pf: PixelFormat,
    image: vk::Format,
) -> Option<StorageAlias> {
    if let Some(codes) = ExtendedRange::of_codes(pf).or_else(|| padded_plane(pf)) {
        let raw = codes.raw_format();
        return profile
            .supports_format(raw, FormatUsage::StorageImage)
            .then(|| StorageAlias {
                format: raw.into(),
                form: AliasForm::Codes(codes),
            });
    }
    let choice = (formats::storage_image_choice(pf, profile).ok())
        .filter(|choice| choice.through_alias())?;
    let format = match choice.vk_format {
        metal2vulkan::vk::Format::UNDEFINED => image,
        format => format.into(),
    };
    Some(StorageAlias {
        format,
        form: AliasForm::Choice(choice),
    })
}

/// The form of a function's write of a texture of `pf` held as its two planes over a surface of
/// `conversion`'s range and matrix: into both planes, through the run of level elements that holds
/// their storage views ([`TextureInner::planes_run`]), its luma plane an image of `luma`. `None`
/// for a format whose texels a write leaves as they are, or whose write is not built
/// (`metal::format::plane_store_choice`).
fn planes_alias(
    pf: PixelFormat,
    conversion: (YCbCrRange, YCbCrMatrix),
    luma: PixelFormat,
) -> Option<StorageAlias> {
    let choice = formats::plane_store_choice(pf, conversion)?;
    let format = formats::direct_format(luma)?.into();
    Some(StorageAlias {
        format,
        form: AliasForm::Choice(choice),
    })
}

/// How a slot reads as storage a texture of `pf` that `plan` stores through a view of its own
/// format, where the device does not read that format without one (`Plan`'s `storage_reads`): the
/// format's storage choice for a slot that reads and writes it
/// (`metal::format::storage_image_choice`), which declares a format: its own (`RG11B10Float`,
/// `RGB10A2Unorm`), or that of its storage alias where no SPIR-V image format names its own
/// (`BGRA8Unorm`, `BGR10A2Unorm`). `None` for one read without a format, and for one with no such
/// choice (`B5G6R5Unorm`).
fn read_form(
    profile: &metal2vulkan::device::DeviceProfile,
    pf: PixelFormat,
    plan: &Plan,
) -> Option<StorageAlias> {
    if plan.storage_reads || plan.emulation != FormatEmulation::Direct {
        return None;
    }
    let choice = formats::storage_image_choice(pf, profile).ok()?;
    (choice.vk_format != metal2vulkan::vk::Format::UNDEFINED).then(|| StorageAlias {
        format: choice.vk_format.into(),
        form: AliasForm::Choice(choice),
    })
}

/// Whether textures of `texture_type` are multisampled, which Metal's shaders only read (the
/// Metal Shading Language: "Multisampled textures only support the read attribute"). Such a
/// texture has no storage view, so its image takes no storage usage, whose sample counts are the
/// device's `storageImageSampleCounts` (one alone without `shaderStorageImageMultisample`).
fn multisampled(texture_type: TextureType) -> bool {
    matches!(
        texture_type,
        TextureType::Type2DMultisample | TextureType::Type2DMultisampleArray
    )
}

/// Whether shaders reach a texture of `pf` and `usage` (Metal's unknown usage already its four
/// bits, and the private bit `BlockWritesOnly` its `ShaderWrite`: [`usage_taken`]), which takes an
/// index exactly where they do ([`Refusal::TextureIndex`]): it is read or written, or it is a
/// colour render target (a pixel format with no depth or stencil), which a
/// fragment function reads through its attachment, as Metal gives every texture a
/// `gpuResourceID`. A depth or stencil target shaders neither read nor write is not reached.
fn reached(pf: PixelFormat, usage: TextureUsage) -> bool {
    usage.intersects(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE)
        || (usage.contains(TextureUsage::RENDER_TARGET) && !formats::is_depth_stencil(pf))
}

/// The layout the sampled element of a texture of `plan` and `d` names where its usage has no
/// `ShaderRead` and it has a sampled view all the same, for the draws that read an attachment of
/// their own pass (`crate::away`): a colour texture of one sample whose image, at home in `home`,
/// holds its format as itself or as an extended-range format's codes, which a function maps as it
/// maps those of a texture shaders are made to read. One of a format with a second plane
/// ([`formats::second_plane`]) has it only where that plane is its element of set 2 too (`plane`),
/// so that no function reads one plane of the two, and unswizzled, as one shaders are made to read
/// is ([`plane_read`]). Home, but where that is the attachment layout, which no element may
/// name: the shader-read-only layout, where an encoder that samples the texture may move the image
/// there and back (`own`: no other use of the image comes between an encoder's commands, as a
/// copy over a buffer's or a tiled texture's fill may).
fn unasked(
    plan: &Plan,
    d: &TextureDescriptor,
    home: vk::ImageLayout,
    (own, plane): (bool, bool),
) -> Option<vk::ImageLayout> {
    if formats::second_plane(d.pixel_format).is_some()
        && !(plane && d.swizzle == TextureSwizzleChannels::DEFAULT)
    {
        return None;
    }
    let held = !plan.read
        && plan.aspects == vk::ImageAspectFlags::COLOR
        && matches!(
            plan.emulation,
            FormatEmulation::Direct | FormatEmulation::ExtendedRangeUnorm
        )
        && plan.attachment_word.is_none()
        && d.sample_count == 1
        && d.storage_mode != StorageMode::Memoryless;
    match home {
        _ if !held => None,
        vk::ImageLayout::ATTACHMENT_OPTIMAL => {
            own.then_some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        }
        home => Some(home),
    }
}

/// What a texture of `d` and `usage` holds in its views, as its own image or as a view of
/// another's: the format and how it holds Metal's, the aspects, the sampled view's components and
/// aspect, whether it has a storage view, the image usage its uses ask, its home layout, the copy
/// unit and the word, and where its format is one the device does not decode, how its blocks are
/// unpacked. An image's own parts, its format list, the feedback usage and the format
/// query's checks, are `plan`'s.
///
/// A single-sample colour render target of a format the device samples but does not render,
/// whose word's integer format it renders (`WordAttachment::of`), renders through a view of its
/// word ([`Plan`]'s `attachment_word`), in an image of the word's format: its own format is asked
/// for its other usages, and must hold the texels directly, as its views read the word's bits.
fn form(
    profile: &metal2vulkan::device::DeviceProfile,
    d: &TextureDescriptor,
    usage: TextureUsage,
) -> Result<Plan, Error> {
    let pf = d.pixel_format;
    let gap = |cause| {
        Error::Unsupported(Gap::TextureFormat {
            pixel_format: pf,
            cause,
        })
    };
    // A 4:2:2 texture's image holds the bytes, which only the functions lowered for it read as
    // Metal's texels, and they read them through no swizzle.
    if matches!(pf, PixelFormat::GBGR422 | PixelFormat::BGRG422)
        && d.swizzle != TextureSwizzleChannels::DEFAULT
    {
        let cause = ChromaPairsGap::Swizzle;
        return Err(Error::Unsupported(Gap::ChromaPairsUse { cause }));
    }
    let word = (TextureWord::of(pf, d.swizzle))
        .ok_or_else(|| gap(TextureFormatCause::Word))?
        .0;
    // Use the same attachment requirement for the format query, image flags and home layout.
    // A compressed texture can declare RenderTarget without ever being attached.
    let mut usages = formats::texture_usages(pf, usage);
    let render = usages.contains(&FormatUsage::ColorAttachment)
        || usages.contains(&FormatUsage::DepthStencilAttachment);
    let attachment_word = (render && !multisampled(d.texture_type))
        .then(|| WordAttachment::of(pf, profile))
        .flatten();
    if attachment_word.is_some() {
        usages.remove(&FormatUsage::ColorAttachment);
    }
    // Whether the device samples its format says whether its blocks are unpacked, whatever the
    // usage: of a texture no shader reads the format query would ask nothing.
    let unpacked = blocks::unpacked(d);
    if unpacked.is_some() {
        usages.insert(FormatUsage::SampledImage);
    }
    let mapping = (formats::vk_format(pf, &usages, profile))
        .map_err(|_| gap(TextureFormatCause::FormatQuery))?;
    let unpacked = unpacked.filter(|_| mapping.emulation == FormatEmulation::Decoded);
    if mapping.emulation == FormatEmulation::ExtendedRange && padded_plane(pf).is_some() {
        // A runtime sampler of a linear padded plane reads level zero in the shader.
        if d.texture_type != TextureType::Type2D || d.mipmap_level_count != 1 {
            return Err(gap(TextureFormatCause::Conversion));
        }
        if d.swizzle != TextureSwizzleChannels::DEFAULT {
            return Err(gap(TextureFormatCause::Swizzle));
        }
    } else if !viewed(mapping.emulation) && unpacked.is_none() {
        return Err(gap(TextureFormatCause::Conversion));
    }
    let direct = mapping.emulation == FormatEmulation::Direct
        && formats::direct_format(pf) == Some(mapping.format);
    if attachment_word.is_some() && !direct {
        return Err(gap(TextureFormatCause::WordOwnFormat));
    }
    let block = (mapping.format.block()).ok_or_else(|| gap(TextureFormatCause::FormatQuery))?;
    let format: vk::Format = mapping.format.into();
    let metal_aspects: vk::ImageAspectFlags = mapping.aspects.into();
    let mut aspects = vk::ImageAspectFlags::empty();
    if block.depth.is_some() {
        aspects |= vk::ImageAspectFlags::DEPTH;
    }
    if block.stencil.is_some() {
        aspects |= vk::ImageAspectFlags::STENCIL;
    }
    if aspects.is_empty() {
        aspects = vk::ImageAspectFlags::COLOR;
    }
    let read = usage.contains(TextureUsage::SHADER_READ);
    // A multisampled texture has no storage view on any device, whatever its usage: Metal's
    // shaders only read one (`multisampled`).
    let storage = usage.contains(TextureUsage::SHADER_WRITE)
        && !multisampled(d.texture_type)
        && stores(profile, &mapping);
    let storage_reads =
        profile.supports_format(mapping.format, FormatUsage::StorageImageReadWithoutFormat);
    let supports = |use_| profile.supports_format(mapping.format, use_);
    let mut supported = vk::ImageUsageFlags::empty();
    for (use_, flag) in [
        (FormatUsage::SampledImage, vk::ImageUsageFlags::SAMPLED),
        (FormatUsage::StorageImage, vk::ImageUsageFlags::STORAGE),
        (
            FormatUsage::ColorAttachment,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
        (
            FormatUsage::DepthStencilAttachment,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ),
    ] {
        if supports(use_) {
            supported |= flag;
        }
    }
    // A format that renders takes the feedback usage, and the input attachment usage, which
    // Vulkan gives a view of a format with the colour attachment feature
    // (`VUID-VkImageViewCreateInfo-usage-08932`).
    if supported.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        supported |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT;
    }
    let mut image_usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if read {
        image_usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if storage {
        image_usage |= vk::ImageUsageFlags::STORAGE;
    }
    if render {
        image_usage |= match metal_aspects
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            true => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            false => vk::ImageUsageFlags::COLOR_ATTACHMENT,
        };
    }
    // A resolve of its samples by the runtime's own draw reads them ([`drawn_resolve`]).
    if render && drawn_resolve(d) {
        image_usage |= vk::ImageUsageFlags::SAMPLED;
    }
    // A multisample image of depth and stencil both is renderable whatever the texture's usage, for
    // its zeroing ([`Zero::of`]).
    let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    if aspects == both && d.sample_count > 1 {
        image_usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT & supported;
    }
    let depth_stencil = image_usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
    let home = match (storage, read, render) {
        (true, _, _) => vk::ImageLayout::GENERAL,
        // A layout an attachment takes too, so a pass that leaves its depth and stencil as they
        // are renders it at home while its draws read it (`crate::pass::Pass::set_still`).
        (false, true, _) if depth_stencil => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        (false, true, _) => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        (false, false, true) => vk::ImageLayout::ATTACHMENT_OPTIMAL,
        (false, false, false) => vk::ImageLayout::GENERAL,
    };
    // No pass renders or resolves into the image of a texture's blocks, and no copy reaches it.
    if unpacked.is_some() {
        supported = vk::ImageUsageFlags::SAMPLED;
        image_usage = blocks::usage();
    }
    let samples = vk::SampleCountFlags::from_raw(d.sample_count);
    // A sampled view selects one aspect: depth where the format has it, else stencil.
    let view_aspect = if metal_aspects.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else if metal_aspects.contains(vk::ImageAspectFlags::STENCIL) {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::COLOR
    };
    let unit = match unpacked {
        Some(_) => None,
        None => copy_unit(pf, format, metal_aspects, block.size, d.sample_count),
    };
    let swizzled = !formats::swizzle_reads_unchanged(pf, d.swizzle);
    // A colour render target has a sampled view where shaders read it or a draw may read it as an
    // attachment of its own pass; `plan` gives an image the sampled usage for the second.
    let color_target = image_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
    let sampled = match read || color_target {
        true => Some((d.swizzle.compose(mapping.components), view_aspect)),
        false => None,
    };
    Ok(Plan {
        format,
        usage: image_usage,
        samples,
        sampled,
        natural: mapping.components,
        swizzled,
        read,
        storage,
        alias: None,
        read_form: None,
        storage_reads,
        home,
        extended: false,
        attachment_word,
        own_formats: None,
        positions: false,
        attachment_reads: false,
        aspects,
        unit,
        unpacked,
        word,
        emulation: mapping.emulation,
        class: block.class,
        supported,
        view_formats: Vec::new(),
        cube: false,
        resolves: false,
        linear_resolves: false,
        linear_loop: false,
        linear_samples: false,
        linear_inputs: false,
        plane_loop: false,
        plane_inputs: false,
    })
}

/// The unit of a copy of `pf`'s bytes, held in `format`: a color format's element (its texel, or
/// a compressed format's block), a depth format's depth, a stencil format's byte. `None` for a
/// format of depth and stencil both, a depth the device holds in other bits, and a multisample
/// texture.
pub(crate) fn copy_unit(
    pf: PixelFormat,
    format: vk::Format,
    metal_aspects: vk::ImageAspectFlags,
    element: u32,
    samples: u32,
) -> Option<CopyUnit> {
    use vk::ImageAspectFlags as A;
    if samples != 1 {
        return None;
    }
    let (aspect, bytes) = match metal_aspects {
        A::COLOR => (A::COLOR, element),
        A::DEPTH => match format {
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => (A::DEPTH, 4),
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => (A::DEPTH, 2),
            _ => return None,
        },
        A::STENCIL => (A::STENCIL, 1),
        _ => return None,
    };
    Some(CopyUnit {
        aspect,
        bytes,
        block: formats::block_extent(pf).unwrap_or([1, 1]),
    })
}

/// Whether Metal views a two-plane YCbCr texture of `pf` ([`Buffer::new_ycbcr_texture`]) as `view`:
/// its own format, or of a converted one its sRGB twin and the reverse. It ends the process for the
/// format of the same planes whose texels are the codes (a `YCBCR8_420_2P` texture as
/// `RGB8_420_2P`: "not castable", an Apple M3 Max under macOS 27.0.1).
// Never inlined: `TextureInner::surface_plane` says why.
#[inline(never)]
fn views_ycbcr(pf: PixelFormat, view: PixelFormat) -> bool {
    use metal2vulkan::metal::format::YCbCrReads as R;
    let converted = |pf| {
        let format = formats::ycbcr_format(pf)?;
        let converted = matches!(format.reads, R::Converted | R::Srgb);
        converted.then_some((format.bits, format.packed, format.subsampling))
    };
    pf == view || converted(pf).is_some_and(|codes| converted(view) == Some(codes))
}

/// The format whose texels a 2D array of the slice of a two-plane YCbCr texture of `pf` reads: its
/// luma plane's codes, with the swizzle that reads them in their channel: `(Y, 0, 0, 1)`, and of an
/// `RGB8_*` format, whose codes are not converted and whose luma is its green, `(0, Y, 0, 1)`, as
/// Metal reads them on an Apple M3 Max (macOS 27.0.1, the conformance case `ycbcr-plane-views`), a
/// 4:2:0 and a 4:4:4 texture's alike (a 4:2:2 one's is read so too, not recorded there); an `_sRGB`
/// format's too, whose luma Metal does not decode
/// there, its green and blue then stray. `None` for a texture of 10-bit codes, which a function
/// decodes from their words in a 2D texture alone (`form`), and for a format that is not one of
/// [`Buffer::new_ycbcr_texture`]'s.
fn luma_codes(pf: PixelFormat) -> Option<(PixelFormat, TextureSwizzleChannels)> {
    use TextureSwizzle::{One, Red, Zero};
    let [luma, _] = formats::plane_formats(pf)?;
    let reads = match pf {
        PixelFormat::RGB84202P | PixelFormat::RGB84442P => TextureSwizzleChannels {
            red: Zero,
            green: Red,
            blue: Zero,
            alpha: One,
        },
        _ => TextureSwizzleChannels::DEFAULT,
    };
    (luma == PixelFormat::R8Unorm).then_some((luma, reads))
}

/// The view type of the storage element of a texture viewed as `view_type`: a cube's or a cube
/// array's is the 2D array of its faces, layer `6 · cube + face`, the image the translator's
/// identity domains declare a storage cube as and read and write by face; any other texture's is
/// its own. Vulkan views every layer of a cube-compatible image as a 2D array, so this is one
/// form on every device.
fn storage_view_type(view_type: vk::ImageViewType) -> vk::ImageViewType {
    match view_type {
        vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => vk::ImageViewType::TYPE_2D_ARRAY,
        other => other,
    }
}

/// Whether two component mappings read the same channels, an identity component counting as its
/// own channel.
fn same_components(a: vk::ComponentMapping, b: vk::ComponentMapping) -> bool {
    use vk::ComponentSwizzle as C;
    let n = |c, own| if c == C::IDENTITY { own } else { c };
    n(a.r, C::R) == n(b.r, C::R)
        && n(a.g, C::G) == n(b.g, C::G)
        && n(a.b, C::B) == n(b.b, C::B)
        && n(a.a, C::A) == n(b.a, C::A)
}

/// `VkImageViewUsageCreateInfo` override for a sampled view: intersects `own` with `made_usage`
/// and narrows non-identity `components` over attachment/storage usage to `SAMPLED` + feedback.
fn sampled_view_usage(
    made_usage: vk::ImageUsageFlags,
    own: Option<vk::ImageUsageFlags>,
    components: vk::ComponentMapping,
) -> Option<vk::ImageUsageFlags> {
    use vk::ImageUsageFlags as U;
    if !made_usage.contains(U::SAMPLED) {
        return None;
    }
    let bad = U::COLOR_ATTACHMENT | U::DEPTH_STENCIL_ATTACHMENT | U::TRANSIENT_ATTACHMENT;
    let bad = bad | U::INPUT_ATTACHMENT | U::STORAGE;
    let own = own.map(|own| own & made_usage);
    let eff = own.unwrap_or(made_usage);
    let samp = eff & (U::SAMPLED | U::ATTACHMENT_FEEDBACK_LOOP_EXT);
    if !same_components(components, Default::default()) && eff.intersects(bad) {
        samp.contains(U::SAMPLED).then_some(samp)
    } else {
        own.filter(|own| own.contains(U::SAMPLED))
    }
}

/// An image view of `range` of `image`, of `view_type` and `format`, with `components`, and with
/// `usage` where its format is another than the image's (`VkImageViewUsageCreateInfo`: the image's
/// usage that the format's features hold), else the image's. Timed in
/// [`Metrics::image_view_creates`](crate::Metrics::image_view_creates).
///
/// # Safety
///
/// `image` is the device's and bound, and takes such a view: its format, usage and range.
unsafe fn image_view(
    core: &Core,
    image: vk::Image,
    view_type: vk::ImageViewType,
    format: vk::Format,
    components: vk::ComponentMapping,
    range: vk::ImageSubresourceRange,
    usage: Option<vk::ImageUsageFlags>,
) -> Result<vk::ImageView, Error> {
    let mut usage_info = vk::ImageViewUsageCreateInfo::default();
    let mut info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(view_type)
        .format(format)
        .components(components)
        .subresource_range(range);
    if let Some(usage) = usage {
        usage_info = usage_info.usage(usage);
        info = info.push_next(&mut usage_info);
    }
    // SAFETY: the caller's contract.
    let made = (core.counters).time(Part::ImageViewCreate, 0, || unsafe {
        core.device.create_image_view(&info, None)
    });
    made.map_err(Error::vulkan("vkCreateImageView"))
}

/// Destroys `views`.
///
/// # Safety
///
/// Each is of `device`, and no work uses it.
unsafe fn destroy_views(device: &ash::Device, views: Vec<vk::ImageView>) {
    for view in views {
        // SAFETY: the caller's contract.
        unsafe { device.destroy_image_view(view, None) };
    }
}

/// Every level and layer of an image of `aspects`.
pub(crate) fn whole(aspects: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspects,
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: vk::REMAINING_ARRAY_LAYERS,
    }
}

/// The image, its memory, bytes, usage, and views (sampled and storage).
type Objects = (
    vk::Image,
    Backing,
    u64,
    vk::ImageUsageFlags,
    Option<vk::ImageView>,
    Option<vk::ImageView>,
);

/// Why [`make`] made no image.
enum Unmade {
    /// The device's linear image of a texture over a buffer does not lie in the buffer's memory
    /// as the texture's bytes do ([`Bind::InPlace`]): the cause its copies count under.
    Unfit(OverCause),
    Failed(Error),
}

impl From<Error> for Unmade {
    fn from(error: Error) -> Unmade {
        Unmade::Failed(error)
    }
}

impl Unmade {
    /// The error of a make of `d` that binds no linear image there: an unfit one is the gap of a
    /// texture over a buffer.
    fn error(self, d: &TextureDescriptor) -> Error {
        match self {
            Unmade::Failed(error) => error,
            Unmade::Unfit(_) => Error::Unsupported(Gap::TextureOverBuffer {
                pixel_format: d.pixel_format,
            }),
        }
    }
}

/// Memory types carrying `LAZILY_ALLOCATED` without `HOST_VISIBLE` or `PROTECTED`.
pub(crate) fn lazily_allocated_memory_types(memory: &vk::PhysicalDeviceMemoryProperties) -> u32 {
    let forbidden = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::PROTECTED;
    memory::types_where(memory.memory_types_as_slice(), |kind| {
        (kind.property_flags).contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
            && !kind.property_flags.intersects(forbidden)
    })
}

/// Picks a lazily allocated memory type allowed by `bits`, preferring `local`.
pub(crate) fn choose_lazily_allocated_memory_type(bits: u32, lazy: u32, local: u32) -> Option<u32> {
    let mask = bits & lazy;
    (mask != 0).then(|| memory::local_first(mask, local))
}

/// Effective lazily allocated memory type bitmask: `core.lazily_allocated`, or `core.device_local`
/// under device tests when `Stands::simulate_lazily_allocated` is enabled on a device without lazy
/// memory types.
fn effective_lazily_allocated(core: &Core) -> u32 {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if core.lazily_allocated == 0
        && core
            .stands
            .simulate_lazily_allocated
            .load(Ordering::Relaxed)
    {
        return core.device_local;
    }
    core.lazily_allocated
}

/// Whether a fragment function's in-place read of a colour attachment of `pf`, held as
/// `emulation`, answers what a read through its texture's element does: the image holds the format
/// itself, an alpha in red, Metal's channels rotated, an RGBX format's X in alpha, or the codes of
/// a single-plane extended-range format, whose alpha and channel order the shader gives.
pub(crate) fn fetched_in_place(pf: PixelFormat, emulation: FormatEmulation) -> bool {
    matches!(
        emulation,
        FormatEmulation::Direct
            | FormatEmulation::AlphaInRed
            | FormatEmulation::RotatedView
            | FormatEmulation::XChannel
    ) || ExtendedRange::of_codes(pf).is_some()
}

/// Whether `pf` is `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, the single-plane extended-range formats
/// whose colour codes are sRGB-encoded.
pub(crate) fn srgb_codes(pf: PixelFormat) -> bool {
    ExtendedRange::of_codes(pf).is_some_and(ExtendedRange::srgb)
}

/// What the runtime's own draw reads and writes the texels of `pf` as
/// (`metal2vulkan::pipeline::own_level_draw`), where a device's average of them would be one of
/// sRGB codes ([`srgb_codes`]); `None` for any other format.
pub(crate) fn srgb_texels(pf: PixelFormat) -> Option<LevelTexels> {
    match pf {
        PixelFormat::BGR10XRSRGB => Some(LevelTexels::Bgr10Srgb),
        PixelFormat::BGRA10XRSRGB => Some(LevelTexels::Bgra10Srgb),
        _ => None,
    }
}

/// Whether a pass resolves a colour attachment of `d` by a draw of the runtime's own that reads its
/// samples (`crate::pass::Behind::Drawn`), which its image is made for.
fn drawn_resolve(d: &TextureDescriptor) -> bool {
    d.sample_count > 1 && srgb_texels(d.pixel_format).is_some()
}

/// Candidate `(usage, home)` pairs for backing a standalone `Memoryless` render-target texture as
/// a transient attachment in lazily allocated memory, in preference order.
pub(crate) fn transient_usage_candidates(
    d: &TextureDescriptor,
    usage: TextureUsage,
    lazily_allocated: u32,
    (feedback_loop, tile_image_color_read): (bool, bool),
    plan: &Plan,
) -> [Option<(vk::ImageUsageFlags, vk::ImageLayout)>; 2] {
    let plain_memless = d.storage_mode == StorageMode::Memoryless && lazily_allocated != 0;
    let render_only =
        usage == TextureUsage::RENDER_TARGET && d.swizzle == TextureSwizzleChannels::DEFAULT;
    let direct_views = !plan.read
        && !plan.storage
        && !plan.extended
        && plan.alias.is_none()
        && plan.attachment_word.is_none()
        && plan.second_of(d).is_none()
        && !drawn_resolve(d);
    if !(plain_memless && render_only && direct_views) {
        return [None, None];
    }
    let transient = vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
    let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    if plan.aspects.intersects(ds) && !plan.aspects.contains(vk::ImageAspectFlags::COLOR) {
        let u = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | transient;
        return [Some((u, vk::ImageLayout::ATTACHMENT_OPTIMAL)), None];
    }
    if plan.aspects != vk::ImageAspectFlags::COLOR {
        return [None, None];
    }
    let in_place = fetched_in_place(d.pixel_format, plan.emulation);
    let color = vk::ImageUsageFlags::COLOR_ATTACHMENT | transient;
    if feedback_loop {
        let ok = !plan.attachment_reads
            || (tile_image_color_read
                && in_place
                && d.texture_type == TextureType::Type2D
                && d.sample_count == 1);
        return [
            ok.then_some((color, vk::ImageLayout::ATTACHMENT_OPTIMAL)),
            None,
        ];
    }
    let input = vk::ImageUsageFlags::INPUT_ATTACHMENT;
    let two_d = matches!(
        d.texture_type,
        TextureType::Type2D | TextureType::Type2DMultisample
    );
    let can_input =
        plan.supported.contains(input) && (!plan.attachment_reads || (in_place && two_d));
    let with_input = can_input.then_some((color | input, vk::ImageLayout::GENERAL));
    let bare = (!plan.attachment_reads).then_some((color, vk::ImageLayout::ATTACHMENT_OPTIMAL));
    match with_input {
        Some(first) => [Some(first), bare],
        None => [bare, None],
    }
}

/// Whether `e` is a memory-pressure or allocation-count failure for which transient creation
/// retries on the ordinary pooled allocation path.
fn transient_oom(e: &Error) -> bool {
    let host_oom = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    e.is_out_of_device_memory()
        || matches!(e, Error::Limit(Limit::MemoryAllocations { .. }))
        || matches!(e, Error::Vulkan { result, .. } if *result == host_oom)
}

/// Tries `transient`, falling back to `ordinary` on unfit memory types or OOM/allocation-limit
/// errors while surfacing unrelated errors directly. Returns `(value, true)` when `transient`
/// succeeded and `(value, false)` when `ordinary` ran.
fn try_transient_then_ordinary<T>(
    transient: impl FnOnce() -> Result<T, Unmade>,
    ordinary: impl FnOnce() -> Result<T, Unmade>,
) -> Result<(T, bool), Unmade> {
    match transient() {
        Ok(objects) => Ok((objects, true)),
        Err(Unmade::Unfit(_)) => ordinary().map(|objects| (objects, false)),
        Err(Unmade::Failed(ref e)) if transient_oom(e) => {
            ordinary().map(|objects| (objects, false))
        }
        Err(error) => Err(error),
    }
}

/// Plans a transient `Memoryless` attachment for `d`, checking the device's image format query
/// for each candidate from [`transient_usage_candidates`].
fn transient_plan(
    core: &Core,
    d: &TextureDescriptor,
    usage: TextureUsage,
    shape: &Shape,
    plan: &Plan,
) -> Option<Plan> {
    let lazy = effective_lazily_allocated(core);
    let reads = (
        core.capabilities.feedback_loop,
        core.capabilities.tile_image_color_read,
    );
    for (usage, home) in transient_usage_candidates(d, usage, lazy, reads, plan)
        .into_iter()
        .flatten()
    {
        let c = Plan {
            usage,
            read: false,
            storage_reads: false,
            home: core.home(home),
            extended: false,
            view_formats: Vec::new(),
            cube: false,
            ..plan.shadow()
        };
        let opt = vk::ImageTiling::OPTIMAL;
        let q = c.query(shape, opt, c.image_usage(), c.flags(shape));
        let fits = core.image_format_properties(&q).is_some_and(|p| {
            d.mipmap_level_count <= p.max_mip_levels
                && p.sample_counts.contains(c.samples)
                && size_within(shape.extent, shape.layers, &p).is_ok()
        });
        if fits {
            return Some(c);
        }
    }
    None
}

/// Makes the image, binds it to a place in a texture block or to memory of its own, and makes its
/// views.
///
/// # Safety
///
/// `core`'s device is live, and `plan` was checked against its image format query for `shape`; a
/// heap's memory is the device's, and lives while the image does.
unsafe fn make(
    core: &Core,
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &Plan,
    bind: Bind,
) -> Result<Objects, Unmade> {
    let mut made = Parts::default();
    // SAFETY: the caller's contract; what was made is destroyed where a later step fails.
    let objects = unsafe { made.make(core, d, shape, plan, bind) };
    if objects.is_err() {
        // SAFETY: nothing else holds what was made: no descriptor and no command names it.
        unsafe { made.destroy(core) };
    }
    objects
}

/// Whether a texture of `d` and `plan` that holds a second plane ([`Plan::second_of`]) and that
/// shaders read is one whose plane the functions the runtime lowers read: they read it at a
/// `float` 2D image's sites, into the texel's alpha lane (`LoweringInputs::two_plane_slots`).
///
/// Err: [`Gap::TwoPlaneUse`] of [`TwoPlaneGap::Swizzle`] for a swizzle other than each channel
/// from itself. A type other than 2D is refused before, where the plan is made (`planned`).
fn plane_read(d: &TextureDescriptor, plan: &Plan) -> Result<(), Error> {
    if plan.second_of(d).is_none() || !plan.read {
        return Ok(());
    }
    if d.swizzle != TextureSwizzleChannels::DEFAULT {
        let cause = TwoPlaneGap::Swizzle;
        return Err(Error::Unsupported(Gap::TwoPlaneUse { cause }));
    }
    Ok(())
}

/// Makes the second plane of a texture of `d` and `shape`, of `plan` ([`Plan::second_plane`],
/// [`Image`]'s `plane`): an optimal image bound as `bind` says, in memory of the runtime's own or,
/// for a heap's texture, in the texture's heap range past its own image ([`plane_offset`]),
/// zeroed in its move home where `zeroed`, as the texture's own image is. The caller has its move
/// home recorded as the texture's own image's is. The textures gauge counts it beside the
/// texture's own image.
///
/// Err: [`Gap::TextureFormat`] of the texture's pixel format where the device's image format
/// query does not make the plane at the texture's extent and layers; [`Gap::HeapTexture`] and
/// [`Refusal::HeapTexturePlace`] as for the texture's own image in a heap; [`Error::Vulkan`] where
/// it cannot be made or bound; [`Error::Quiesced`].
fn second_plane(
    core: &Arc<Core>,
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &Plan,
    bind: Bind,
    zeroed: bool,
) -> Result<Arc<Image>, Error> {
    let format = plan.format;
    let query = crate::facts::ImageQuery {
        format,
        ty: shape.image_type,
        tiling: vk::ImageTiling::OPTIMAL,
        usage: plan.usage,
        flags: plan.flags(shape),
        view_formats: Vec::new(),
    };
    let properties =
        (core.image_format_properties(&query)).ok_or(Error::Unsupported(Gap::TextureFormat {
            pixel_format: d.pixel_format,
            cause: TextureFormatCause::SecondPlane,
        }))?;
    size_within(shape.extent, shape.layers, &properties)?;
    // SAFETY: the device is live, and its image format query makes the plan's image over the
    // shape.
    let (image, backing, bytes, usage, sampled, _) =
        unsafe { make(core, d, shape, plan, bind) }.map_err(|unmade| unmade.error(d))?;
    core.counters.rise(Gauge::Textures);
    let plane = Arc::new(Image {
        core: Arc::clone(core),
        image,
        backing,
        bytes,
        sampled,
        storage: None,
        home: core.home(plan.home),
        attachment_reads: false,
        positions: plan.positions,
        shadowing: None,
        shadow: false,
        resolving: None,
        aspects: plan.aspects,
        format,
        usage,
        view_formats: Vec::new(),
        cube: false,
        stand_ins: None,
        depth_resolved: OnceLock::new(),
        blocks: None,
        first: vk::ImageLayout::UNDEFINED,
        homed: AtomicBool::new(false),
        released: Mutex::new(None),
        waiting: AtomicBool::new(false),
        depth_zeros: AtomicU8::new(0),
        zero: zeroed.then(|| Zero::of(plan, d.mipmap_level_count, shape)),
        imported: None,
        drawable: None,
        plane: None,
        _under: None,
    });
    Ok(plane)
}

/// Retry a linear image without optional attachment usages before copying. A resolve-only
/// attachment can use a separate image (`Resolving`), leaving the original sampled in place.
fn fit_linear<T>(
    plan: &mut Plan,
    mut bind: Bind,
    mut attempt: impl FnMut(&Plan, Bind) -> Result<T, Unmade>,
) -> Result<T, Unmade> {
    let mut made = attempt(plan, bind);
    if matches!(made, Err(Unmade::Unfit(_))) && (plan.linear_loop || plan.linear_inputs) {
        plan.linear_loop = false;
        plan.linear_inputs = false;
        made = attempt(plan, bind);
    }
    if matches!(made, Err(Unmade::Unfit(_))) && plan.linear_samples {
        plan.linear_samples = false;
        made = attempt(plan, bind);
    }
    if matches!(made, Err(Unmade::Unfit(_))) && plan.linear_resolves {
        plan.linear_resolves = false;
        if let Bind::InPlace { reach, .. } = &mut bind {
            *reach = None;
        }
        made = attempt(plan, bind);
    }
    made
}

/// The image of a texture of `d`, `usage` and `shape` over the buffer of `ground` at `rows`, its
/// offset and the bytes its rows lie apart, in place in the memory `laid` names ([`check_over`]):
/// what `attempt` makes of it ([`fit_linear`]), and where it lies. Over a dma-buf's one import, a
/// linear image the device makes but lays at another pitch than the rows', or needs at another
/// alignment than the texture's place has, leaves the explicit `DRM_FORMAT_MOD_LINEAR` image to
/// ask, of that place and pitch, where the block holds the dma-buf's fd and the device offers the
/// image with the features the texture's uses use ([`laid_held`]). It is asked after the miss
/// alone, so a texture whose linear image fits makes no other. Where it does not lie there either,
/// the linear image's cause stands: with [`OverCause::Pitch`], a kernel's use may still take the
/// texture's rows with no copy ([`TexelRows::of`]).
fn fit_over<T>(
    core: &Core,
    (d, usage, shape): (&TextureDescriptor, TextureUsage, &Shape),
    plan: &mut Plan,
    ground: &Ground,
    rows: (u64, u64),
    laid: Laid,
    mut attempt: impl FnMut(&Plan, Bind) -> Result<T, Unmade>,
) -> Result<(T, OverBind), Unmade> {
    let over = over_bind(d, usage, plan, ground, rows, laid);
    let cause = match fit_linear(plan, over.bind, &mut attempt) {
        Ok(made) => return Ok((made, over)),
        Err(Unmade::Unfit(cause)) => cause,
        Err(failed) => return Err(failed),
    };
    let explicit = Laid::DmaBuf { explicit: true };
    let asked = matches!(laid, Laid::DmaBuf { explicit: false })
        && matches!(cause, OverCause::Pitch | OverCause::Alignment)
        && core.exports.modifiers
        && ground.dma_buf.is_some()
        && laid_held(core, d, shape, plan, explicit) == (true, true);
    if asked {
        linear_usages(core, d, shape, plan, explicit);
        let over = over_bind(d, usage, plan, ground, rows, explicit);
        match fit_linear(plan, over.bind, attempt) {
            Err(Unmade::Unfit(_)) => {}
            made => return made.map(|made| (made, over)),
        }
    }
    Err(Unmade::Unfit(cause))
}

/// The linear image of a texture over a buffer in place, from `info`: linear, of the plan's linear
/// usage, made preinitialized; made for `handle`, where the memory is an import's
/// (`VUID-vkBindImageMemory-memory-02989`), through `external`, so undefined
/// (`VUID-VkImageCreateInfo-pNext-01443`).
fn linear_info<'a>(
    info: vk::ImageCreateInfo<'a>,
    plan: &Plan,
    handle: Option<vk::ExternalMemoryHandleTypeFlags>,
    external: &'a mut vk::ExternalMemoryImageCreateInfo<'a>,
) -> vk::ImageCreateInfo<'a> {
    let info = info
        .tiling(vk::ImageTiling::LINEAR)
        .usage(plan.linear_usage());
    match handle {
        Some(handle) => {
            external.handle_types = handle;
            info.initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(external)
        }
        None => info.initial_layout(vk::ImageLayout::PREINITIALIZED),
    }
}

/// Why the device's linear image `made` of `bind`, a [`Bind::InPlace`], does not lie as the
/// texture's bytes do: its rows at another pitch, an attachment's backing past its reach, its place off
/// its memory alignment, or its other memory requirements (another memory type, an allocation of
/// its own, a size past the block); `None` where it lies there.
///
/// # Safety
///
/// `made`'s image is the device's, linear, of one level and layer of a color format.
unsafe fn unfit(device: &ash::Device, made: &Unbound, bind: Bind) -> Option<OverCause> {
    let Bind::InPlace {
        base,
        memory_types,
        block_len,
        at,
        bytes_per_row,
        reach,
        ..
    } = bind
    else {
        return None;
    };
    let color = vk::ImageSubresource {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        array_layer: 0,
    };
    // SAFETY: the caller's contract.
    let layout = unsafe { device.get_image_subresource_layout(made.image, color) };
    let requirements = &made.requirements;
    let memory_fits = !made.own
        && requirements.memory_type_bits & memory_types != 0
        && at
            .checked_add(requirements.size)
            .is_some_and(|end| end <= block_len);
    if layout.offset != 0 || layout.row_pitch != bytes_per_row {
        Some(OverCause::Pitch)
    } else if !in_reach(&layout, requirements.size, reach) {
        Some(OverCause::RenderReach)
    } else if !(base + at).is_multiple_of(requirements.alignment) {
        Some(OverCause::Alignment)
    } else if !memory_fits {
        Some(OverCause::ImageMemory)
    } else {
        None
    }
}

/// Why the device's image of `bind`, a [`Bind::InPlace`], does not lie as the texture's bytes do,
/// as [`make`] finds it ([`unfit`], [`explicit_fit`]): the image is made as `make` makes it
/// ([`Parts::image`]), read and destroyed, never bound. `Ok` where it lies there.
///
/// # Safety
///
/// As [`make`].
unsafe fn in_place_fit(
    core: &Core,
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &Plan,
    bind: Bind,
) -> Result<(), Unmade> {
    let Bind::InPlace { dma_buf, .. } = bind else {
        return Ok(());
    };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    {
        core.stands.fit_images.fetch_add(1, Ordering::Relaxed);
        let failing = &core.stands.fail_fit_image;
        let left = failing.load(Ordering::Relaxed);
        failing.store(left.saturating_sub(1), Ordering::Relaxed);
        if left == 1 {
            let lost = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
            return Err(Error::vulkan("vkCreateImage")(lost).into());
        }
    }
    let mut trial = Parts::default();
    // SAFETY: the caller's contract.
    let made = unsafe { trial.image(core, d, shape, plan, bind) };
    let fit = made.and_then(|made| match dma_buf {
        Some(fd) => explicit_fit(core, &made, bind, fd),
        // SAFETY: the image is the device's, linear, of one level and layer of a color format (a
        // texture over a buffer's, `over_texel`).
        None => match unsafe { unfit(&core.device, &made, bind) } {
            Some(cause) => Err(Unmade::Unfit(cause)),
            None => Ok(()),
        },
    });
    // SAFETY: nothing else holds the image, which is bound to nothing.
    unsafe { trial.destroy(core) };
    fit
}

/// The one plane of the explicit `DRM_FORMAT_MOD_LINEAR` image of `bind`, where it is one
/// ([`Bind::InPlace`] with its `dma_buf`): at the texture's place in the dma-buf, `base + at`,
/// its rows `bytes_per_row` apart; the driver reads no size (`VUID-VkImageDrmFormatModifierExplicitCreateInfoEXT-size-02267`).
fn explicit_planes(bind: Bind) -> Option<[vk::SubresourceLayout; 1]> {
    let Bind::InPlace {
        dma_buf: Some(_),
        base,
        at,
        bytes_per_row,
        ..
    } = bind
    else {
        return None;
    };
    Some([vk::SubresourceLayout {
        offset: base + at,
        size: 0,
        row_pitch: bytes_per_row,
        array_pitch: 0,
        depth_pitch: 0,
    }])
}

/// The explicit `DRM_FORMAT_MOD_LINEAR` image of a texture over a dma-buf in place, from `info`:
/// of that tiling and modifier, its one plane `planes`'s ([`explicit_planes`]), of the plan's
/// linear usage, made for the dma-buf's handle through `external`, so undefined
/// (`VUID-VkImageCreateInfo-pNext-01443`).
fn explicit_info<'a>(
    info: vk::ImageCreateInfo<'a>,
    plan: &Plan,
    planes: &'a Option<[vk::SubresourceLayout; 1]>,
    external: &'a mut vk::ExternalMemoryImageCreateInfo<'a>,
    explicit: &'a mut vk::ImageDrmFormatModifierExplicitCreateInfoEXT<'a>,
) -> vk::ImageCreateInfo<'a> {
    external.handle_types = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    *explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(0)
        .plane_layouts(planes.as_ref().map_or(&[], |planes| &planes[..]));
    info.tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(plan.linear_usage())
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(external)
        .push_next(explicit)
}

/// Whether the explicit `DRM_FORMAT_MOD_LINEAR` image `made` of `bind`, a render target's, has its
/// plane, as the device laid it, end past its `reach` ([`in_reach`]): a store, a clear or a resolve
/// may write back any byte of it ([`OverCause::RenderReach`]).
fn explicit_past_reach(made: &Unbound, bind: Bind) -> bool {
    match (made.laid, bind) {
        (Some(laid), Bind::InPlace { reach, .. }) => {
            !in_reach(&laid, made.requirements.size, reach)
        }
        _ => false,
    }
}

/// The count of live allocations a texture's own import of a dma-buf is held to: the device's
/// `maxMemoryAllocationCount`, or the device tests' lower cap where they set one
/// (`Stands::allocation_cap`). The over imports themselves are held to half of it
/// ([`over_import_bound`]).
fn over_import_max(core: &Core) -> u32 {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    return core.spill_max_allocations();
    #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
    core.max_allocations
}

/// The count of live over imports (`Gauge::OverImports`), textures' own imports of a dma-buf:
/// half the allocation count they are held to ([`over_import_max`]), the device's
/// `maxMemoryAllocationCount`, a share of the limit the device reports that leaves the other half
/// to the runtime's own blocks. It is a safety margin, so that textures over dma-bufs cannot take
/// the allocations the rest of the program needs, not a measured crossover. A texture past it is
/// the counted copy ([`OverCause::Allocations`]).
fn over_import_bound(core: &Core) -> u64 {
    u64::from(over_import_max(core) / 2)
}

/// The explicit `DRM_FORMAT_MOD_LINEAR` image of `bind`, made of `info` ([`explicit_info`]), and
/// its one plane as the driver laid it (`vkGetImageSubresourceLayout` of
/// `VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT`, `VUID-vkGetImageSubresourceLayout-tiling-09433`),
/// read once here, at the image's making, where that plane ([`explicit_planes`]) ends within the
/// dma-buf's import, the driver takes it, and the driver lays it as asked. Checked in that order:
/// - its place plus its height of rows at its pitch, at most the import's length: a plane that
///   ends past it, though the texture's last row ends within it, the driver may take, its rows
///   past the dma-buf's pages in a memory of the import's length; it is refused here
///   ([`PlaneLayoutCause::PastDmaBuf`]);
/// - the driver's create, which answers `VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`
///   for a plane it does not take ([`PlaneLayoutCause::Refused`]);
/// - the plane's offset and row pitch as laid, each the one asked: a driver that does not
///   validate the plane layout, as Vulkan has it do, makes the image at a layout of its own,
///   whose rows are not the texture's bytes ([`PlaneLayoutCause::Moved`]); the image is
///   destroyed;
/// - where the driver-bug row `DriverBug::LinearPlanePitch` applies (`Core::has_bug`),
///   the plane's pitch in elements of `unit` times its rows, no multiple of the slice
///   [`misread_pitch`] names: the driver takes and lays it, and reads its rows at a pitch of its
///   own ([`PlaneLayoutCause::Misread`]); the image is destroyed.
///
/// Err: [`Unmade::Unfit`] of [`OverCause::PlaneLayout`] with its [`PlaneLayoutCause`] there (in
/// the device tests also under their stand-ins `Stands::plane_layout_refused`, for the driver's
/// refusal, `Stands::plane_layout_own_pitch`, for a driver that lays a pitch of its own,
/// `Stands::plane_layout_moved`, for a plane laid 256 bytes of pitch past the one asked, and
/// `Stands::driver_bugs`, for the driver-bug row on any driver); [`Error::Vulkan`] where
/// the create fails otherwise.
///
/// # Safety
///
/// As [`make`]: the device's queries offer the modifier's image.
unsafe fn explicit_image(
    core: &Core,
    info: &vk::ImageCreateInfo,
    bind: Bind,
    unit: Option<CopyUnit>,
) -> Result<(vk::Image, vk::SubresourceLayout), Unmade> {
    let unfit = |cause| Err(Unmade::Unfit(OverCause::PlaneLayout(cause)));
    let asked = explicit_planes(bind);
    if let Bind::InPlace {
        base,
        at,
        bytes_per_row,
        block_len,
        ..
    } = bind
    {
        let end = (u64::from(info.extent.height).checked_mul(bytes_per_row))
            .and_then(|rows| rows.checked_add(base))
            .and_then(|rows| rows.checked_add(at));
        if !end.is_some_and(|end| end <= block_len) {
            return unfit(PlaneLayoutCause::PastDmaBuf);
        }
    }
    // SAFETY: the caller's contract.
    let made = unsafe { core.device.create_image(info, None) };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let made = match made {
        Ok(image)
            if (core.stands.plane_layout_refused).load(std::sync::atomic::Ordering::Relaxed) =>
        {
            // SAFETY: nothing else holds the image, which is bound to nothing.
            unsafe { core.device.destroy_image(image, None) };
            Err(vk::Result::ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT)
        }
        made => made,
    };
    let image = match made {
        Ok(image) => image,
        Err(vk::Result::ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT) => {
            return unfit(PlaneLayoutCause::Refused);
        }
        Err(result) => return Err(Error::vulkan("vkCreateImage")(result).into()),
    };
    let plane = vk::ImageSubresource {
        aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
        mip_level: 0,
        array_layer: 0,
    };
    // SAFETY: the image is the device's, of the modifier tiling, of one plane.
    let laid = unsafe { core.device.get_image_subresource_layout(image, plane) };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let laid = match (core.stands.plane_layout_own_pitch).load(std::sync::atomic::Ordering::Relaxed)
    {
        0 => laid,
        own => vk::SubresourceLayout {
            row_pitch: own,
            ..laid
        },
    };
    // The moving stand-in lays the plane 256 bytes of pitch past the pitch asked, never past the
    // driver's answer, which may lie 256 bytes below the ask.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let laid = match (
        (core.stands.plane_layout_moved).load(std::sync::atomic::Ordering::Relaxed),
        asked,
    ) {
        (true, Some([asked])) => vk::SubresourceLayout {
            row_pitch: asked.row_pitch + 256,
            ..laid
        },
        _ => laid,
    };
    let as_asked = asked
        .is_some_and(|[asked]| (laid.offset, laid.row_pitch) == (asked.offset, asked.row_pitch));
    if !as_asked {
        // SAFETY: nothing else holds the image, which is bound to nothing.
        unsafe { core.device.destroy_image(image, None) };
        return unfit(PlaneLayoutCause::Moved);
    }
    let row = core.has_bug(crate::floor::DriverBug::LinearPlanePitch);
    let misread = unit.is_some_and(|unit| {
        let rows = info.extent.height.div_ceil(unit.block[1].max(1));
        misread_pitch(laid.row_pitch, u64::from(rows), u64::from(unit.bytes))
    });
    if row && misread {
        // SAFETY: nothing else holds the image, which is bound to nothing.
        unsafe { core.device.destroy_image(image, None) };
        return unfit(PlaneLayoutCause::Misread);
    }
    Ok((image, laid))
}

/// The texels a slice of an explicit `DRM_FORMAT_MOD_LINEAR` plane is a multiple of, at least,
/// where the driver-bug row `DriverBug::LinearPlanePitch` applies: Mesa lays a linear surface of
/// the GPUs it lays out as GFX6 to GFX8 so that its pitch in texels times its rows is a multiple of
/// the larger of this and the texels of [`SLICE_BYTES`] (src/amd/addrlib/src/r800/siaddrlib.cpp,
/// `SiLib::HwlGetSizeAdjustmentLinear`), and the Radeon RX 550 (Mesa 26.3.2) reads the rows of a
/// plane laid otherwise at a pitch of its own (the repro
/// `crates/metal2vulkan-devtools/examples/linear_pitch_repro`, and the `dma_buf_modifier` device
/// tests).
pub(crate) const SLICE_TEXELS: u64 = 64;

/// The bytes whose texels a slice of [`SLICE_TEXELS`]'s plane is a multiple of, at least: the
/// GPU's pipe interleave.
pub(crate) const SLICE_BYTES: u64 = 256;

/// Whether the driver-bug row `DriverBug::LinearPlanePitch` misreads a plane of `rows` rows of
/// `texel`-byte elements laid at `row_pitch`: its bytes, its pitch times its rows, are no multiple
/// of `texel` times the larger of [`SLICE_TEXELS`] and [`SLICE_BYTES`] in elements. A pitch times
/// rows past `u64` is misread; an element of 0 bytes (no copy is built for the format) never is.
pub(crate) fn misread_pitch(row_pitch: u64, rows: u64, texel: u64) -> bool {
    if texel == 0 {
        return false;
    }
    let slice = texel * SLICE_TEXELS.max(SLICE_BYTES / texel);
    (row_pitch.checked_mul(rows)).is_none_or(|bytes| !bytes.is_multiple_of(slice))
}

/// Why the explicit `DRM_FORMAT_MOD_LINEAR` image `made` of `bind` would not lie in place over the
/// dma-buf of the open `fd`, as [`Parts::make`] finds it past its making: its plane as laid ends
/// past a render target's reach ([`OverCause::RenderReach`]); its size passes the dma-buf's import,
/// or no memory type both the fd and the image take ([`OverCause::ImageMemory`]); its own import
/// would pass the over imports' bound or the allocation bound, or would find no fd to spare for its
/// duplicate of the dma-buf's fd ([`OverCause::Allocations`], [`over_import_bound`],
/// [`over_import_max`], [`crate::import::duplicate`]), which is made and closed here. `Ok` where it
/// lies there.
fn explicit_fit(core: &Core, made: &Unbound, bind: Bind, fd: i32) -> Result<(), Unmade> {
    let Bind::InPlace { block_len, .. } = bind else {
        return Ok(());
    };
    let requirements = &made.requirements;
    let types = dma_buf_types(core, fd)?;
    let max = u64::from(over_import_max(core));
    let counters = &core.counters;
    let bound = counters.live(Gauge::OverImports) >= over_import_bound(core)
        || counters.live(Gauge::Blocks) >= max;
    if explicit_past_reach(made, bind) {
        Err(Unmade::Unfit(OverCause::RenderReach))
    } else if requirements.size > block_len || types & requirements.memory_type_bits == 0 {
        Err(Unmade::Unfit(OverCause::ImageMemory))
    } else if bound || !spares_fd(core, fd) {
        Err(Unmade::Unfit(OverCause::Allocations))
    } else {
        Ok(())
    }
}

/// Whether the process has an fd to spare for a duplicate of the dma-buf fd `fd`, as a texture's
/// own import takes one ([`crate::import::duplicate`]): one is made and closed. None off Unix,
/// where no block holds a dma-buf.
fn spares_fd(core: &Core, fd: i32) -> bool {
    #[cfg(unix)]
    {
        // SAFETY: the import that holds `fd` holds it open (the callers' contract).
        let borrowed = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) };
        crate::import::duplicate(core, borrowed).is_some()
    }
    #[cfg(not(unix))]
    {
        let _ = (core, fd);
        false
    }
}

/// The memory types the device imports the dma-buf `fd` into (`vkGetMemoryFdPropertiesKHR`);
/// none off Unix, where no block holds a dma-buf.
///
/// Err: [`Error::Vulkan`] where the query fails.
fn dma_buf_types(core: &Core, fd: i32) -> Result<u32, Error> {
    #[cfg(unix)]
    {
        let Some(fds) = &core.imports.dma_buf else {
            return Ok(0);
        };
        crate::import::fd_types(fds, &fd)
    }
    #[cfg(not(unix))]
    {
        let _ = (core, fd);
        Ok(0)
    }
}

/// The explicit `DRM_FORMAT_MOD_LINEAR` image `image`'s own import of the dma-buf `fd` names, of
/// the dma-buf import's `len` bytes, dedicated to the image ([`crate::import::import_fd`]), in one
/// of `memory_types` where the fd's query and the image take it, else the first type both take
/// ([`crate::import::image_type`]): the dma-buf's pages, imported once more, counted in the over
/// imports and blocks gauges and in no bytes gauge (the block's import counts them). The import
/// takes a duplicate of `fd` ([`crate::import::duplicate`]).
///
/// Err: [`Unmade::Unfit`] of [`OverCause::ImageMemory`] where the image's size passes `len` or no
/// type both take, and of [`OverCause::Allocations`] where the import would pass the over
/// imports' bound ([`over_import_bound`]) or the allocation bound ([`over_import_max`]), or the
/// process has no fd to spare for the duplicate; [`Error::Vulkan`] where the query or the import
/// fails.
///
/// # Safety
///
/// `image` is the device's, unbound, made for the dma-buf's handle; `fd` is open.
unsafe fn explicit_import(
    core: &Core,
    image: vk::Image,
    fd: i32,
    len: u64,
    memory_types: u32,
    requirements: &vk::MemoryRequirements,
) -> Result<vk::DeviceMemory, Unmade> {
    #[cfg(unix)]
    {
        if requirements.size > len {
            return Err(Unmade::Unfit(OverCause::ImageMemory));
        }
        let bits = dma_buf_types(core, fd)? & requirements.memory_type_bits;
        let Some(index) = crate::import::image_type(bits, memory_types) else {
            return Err(Unmade::Unfit(OverCause::ImageMemory));
        };
        // The over imports' bound, risen to before the import and fallen again where it fails.
        let counters = &core.counters;
        if !counters.rise_below(Gauge::OverImports, over_import_bound(core)) {
            return Err(Unmade::Unfit(OverCause::Allocations));
        }
        // SAFETY: the import that holds `fd` holds it open (the caller's contract).
        let borrowed = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) };
        let Some(duplicate) = crate::import::duplicate(core, borrowed) else {
            counters.fall(Gauge::OverImports);
            return Err(Unmade::Unfit(OverCause::Allocations));
        };
        let max = over_import_max(core);
        // SAFETY: a type the fd's query and the image take, at least the image's size
        // (`VUID-VkMemoryDedicatedAllocateInfo-image-02964`).
        let imported =
            unsafe { crate::import::import_fd(core, max, duplicate, (len, index), Some(image)) };
        imported.map_err(|error| {
            counters.fall(Gauge::OverImports);
            match error {
                Error::Limit(Limit::MemoryAllocations { .. }) => {
                    Unmade::Unfit(OverCause::Allocations)
                }
                error => Unmade::Failed(error),
            }
        })
    }
    #[cfg(not(unix))]
    {
        let _ = (core, image, fd, len, memory_types, requirements);
        Err(Unmade::Unfit(OverCause::DmaBuf))
    }
}

/// A texture over a buffer in place, as [`over_bind`] lays it.
struct OverBind {
    bind: Bind,
    /// Over an import (a dma-buf's one import, or host memory's), the import's buffer and the
    /// image's offset in it: the range its move home keeps.
    acquired: Option<(vk::Buffer, u64)>,
    /// Of an explicit `DRM_FORMAT_MOD_LINEAR` image ([`Laid::DmaBuf`]), which lies at the start
    /// of an import of its own, the bytes of the import's buffer its move home acquires from its
    /// place: its rows, within the buffer ([`render_reach`]); else its memory requirements' size.
    span: Option<u64>,
}

/// Where a texture of `d` and `usage` over the buffer of `ground` at `offset`, rows
/// `bytes_per_row` apart, lies in place in the memory `laid` names ([`check_over`]): its linear
/// image's [`Bind::InPlace`] in the bytes shaders reach, for the import's handle over an import.
fn over_bind(
    d: &TextureDescriptor,
    usage: TextureUsage,
    plan: &Plan,
    ground: &Ground,
    (offset, bytes_per_row): (u64, u64),
    laid: Laid,
) -> OverBind {
    let at = ground.at + offset;
    let rows = u64::from(d.height) * bytes_per_row;
    let reach = render_reach(rows, ground.length - offset);
    let dma_buf = (ground.dma_buf).filter(|_| matches!(laid, Laid::DmaBuf { explicit: true }));
    OverBind {
        bind: Bind::InPlace {
            memory: ground.memory,
            base: ground.base,
            memory_types: ground.memory_types,
            handle: laid.handle(),
            block_len: ground.bytes,
            at,
            bytes_per_row,
            reach: (usage.contains(TextureUsage::RENDER_TARGET) || plan.linear_resolves)
                .then_some(reach),
            dma_buf,
        },
        acquired: (laid.handle()).map(|_| (ground.buffer.0, ground.buffer.1 + offset)),
        span: dma_buf.map(|_| reach),
    }
}

/// Where shaders reach a texture the device makes.
enum Reach {
    /// At its own index, given exactly where its usage reaches shaders.
    Index(Option<u32>),
    /// Through its views alone ([`Device::new_texture_for_views`]): no index of its own.
    Views,
    /// Lazy non-transient fallback borrowing its parent texture's `(index, owner)`.
    TransientFallback((u32, Owner)),
}

/// What a texture's image is made from.
enum Source<'a> {
    /// A place in a texture block, or memory of its own.
    Plain,
    /// As [`Source::Plain`], of the plan an image takes that samples of the aspect of a texture
    /// of the image pass through ([`Plan::passing`]), into that texture where the flag says so,
    /// else out of it ([`Texture::samples_between`]).
    Passing(&'a Image, SampleAspect, bool),
    /// As [`Source::Plain`], of a tiled texture whose bytes are named later
    /// ([`Device::new_tiled_texture`]): its first use's fill writes every texel.
    Fed,
    /// A block, a heap's range of it, and the texture's offset in the heap.
    Heap(Arc<Block>, HeapRange, u64),
    /// A heap's block and range, for an image of its own in device memory: a Shared heap's on a
    /// device without unified memory, and a `Memoryless` descriptor's and a `Stencil8` one's in any
    /// heap ([`Device::new_heap_texture`]).
    HeapOwn(Arc<Block>, HeapRange),
    /// A buffer, the texture's offset in it, its rows' pitch, and what the making does where the
    /// device's linear image does not take it.
    Over(&'a Buffer, u64, u64, Unplaced),
}

/// What [`Device::texture`] does with a texture over a buffer that it would not make in place.
#[derive(Clone, Copy)]
enum Unplaced {
    /// It makes the counted copy, an image of its own ([`Form::Copied`]):
    /// [`Buffer::new_texture`].
    Copy,
    /// As [`Copy`](Self::Copy), of a plane of an exported surface: [`Buffer::new_plane_texture`].
    Plane,
    /// It refuses ([`Refusal::TextureNotInPlace`]): [`Buffer::new_texture_in_place`].
    Refuse,
    /// It makes none in place: a tiled texture is an image of its own whatever the linear image
    /// would take ([`Form::Tiled`]): [`Buffer::new_tiled_texture`].
    Tiled,
}

/// Where [`make`] binds the image.
#[derive(Clone, Copy)]
enum Bind {
    /// A place in a texture block, or memory of its own.
    Pooled,
    /// Dedicated `LAZILY_ALLOCATED` allocation for a transient `Memoryless` attachment.
    Transient,
    /// A linear image, made preinitialized (made undefined for the import `handle`, where the
    /// memory is an import's), at `at` in a block at `base` in the allocation `memory`, of a type
    /// of `memory_types`, one bit each, and of `block_len` bytes, where the device lays its rows
    /// `bytes_per_row` apart from there. An attachment's backing must end within `reach` bytes of
    /// there ([`in_reach`]). Over a dma-buf's one import, where `dma_buf` names the fd the
    /// import holds of the dma-buf (`memory::Block::dma_buf`), an explicit `DRM_FORMAT_MOD_LINEAR` image
    /// instead, its one plane at `base + at` at `bytes_per_row`, bound at the start of an import
    /// of its own of the dma-buf's `block_len` bytes ([`explicit_import`]).
    InPlace {
        memory: vk::DeviceMemory,
        base: u64,
        memory_types: u32,
        handle: Option<vk::ExternalMemoryHandleTypeFlags>,
        block_len: u64,
        at: u64,
        bytes_per_row: u64,
        reach: Option<u64>,
        dma_buf: Option<i32>,
    },
    /// `offset` in `heap`, whose block of `block_len` bytes and of the memory class `class` lies
    /// at `base` in the allocation `memory`.
    Heap {
        memory: vk::DeviceMemory,
        class: MemoryClass,
        base: u64,
        block_len: u64,
        heap: HeapRange,
        offset: u64,
    },
}

/// The image of a texture of `d`, of `shape`, as `plan` makes it.
fn image_info<'a, 'b: 'a>(
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &Plan,
    list: &'a mut vk::ImageFormatListCreateInfo<'b>,
) -> vk::ImageCreateInfo<'a> {
    let [width, height, depth] = shape.extent;
    let info = vk::ImageCreateInfo::default()
        .flags(plan.flags(shape))
        .image_type(shape.image_type)
        .format(plan.image_format())
        .extent(vk::Extent3D {
            width,
            height,
            depth,
        })
        .mip_levels(d.mipmap_level_count)
        .array_layers(shape.layers)
        .samples(plan.samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(plan.image_usage())
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    match plan.view_formats.is_empty() {
        true => info,
        false => info.push_next(list),
    }
}

/// A heap texture's size and alignment from its image's `requirements`, in a heap of `class`:
/// rounded to the device's buffer-image granularity, so that no buffer shares a granularity page
/// with the image, the alignment at least the device's `nonCoherentAtomSize` ([`Core::atom`]).
/// `dedicated`: the device requires an allocation of its own for the image.
///
/// Err: [`Gap::HeapTexture`] where the image requires an allocation of its own or does not take
/// the memory type of `class`.
fn heap_fit(
    core: &Core,
    d: &TextureDescriptor,
    class: MemoryClass,
    requirements: &vk::MemoryRequirements,
    dedicated: bool,
) -> Result<SizeAndAlign, Error> {
    let taken = core.placed_types(class);
    if dedicated || !requirements.memory_type_bits & taken != 0 {
        return Err(Error::Unsupported(Gap::HeapTexture {
            pixel_format: d.pixel_format,
        }));
    }
    // Both powers of two.
    let unit = core.granularity.max(IMAGE_UNIT);
    Ok(SizeAndAlign {
        size: requirements.size.next_multiple_of(unit),
        align: requirements.alignment.max(core.granularity).max(core.atom),
    })
}

/// The memory requirements of the device's image of `d`, `shape` and `plan`, and whether the device
/// requires an allocation of its own for it.
fn image_requirements(
    core: &Core,
    d: &TextureDescriptor,
    shape: &Shape,
    plan: &Plan,
) -> (vk::MemoryRequirements, bool) {
    let mut list = plan.format_list();
    let info = image_info(d, shape, plan, &mut list);
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut needs = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    let query = vk::DeviceImageMemoryRequirements::default().create_info(&info);
    // SAFETY: the device is live, and `plan` was checked against its image format query.
    unsafe { (core.device).get_device_image_memory_requirements(&query, &mut needs) };
    let requirements = needs.memory_requirements;
    (
        requirements,
        dedicated.requires_dedicated_allocation != vk::FALSE,
    )
}

/// Where a heap texture's second plane ([`Image`]'s `plane`) lies past the texture's own first
/// byte, the two in one heap range: the own image's bytes `own` rounded up to [`IMAGE_UNIT`] and to
/// the plane's alignment, both powers of two. The heap's answers
/// ([`Device::heap_texture_size_and_align`]) are both images'.
fn plane_offset(own: &vk::MemoryRequirements, plane: &vk::MemoryRequirements) -> u64 {
    own.size.next_multiple_of(plane.alignment.max(IMAGE_UNIT))
}

/// The byte in its block's memory where a heap texture of `fit` at `offset` in `heap` lies: its
/// block's memory starts at `base` in the allocation and is `block_len` bytes long.
///
/// Err: [`Refusal::HeapTexturePlace`] for a heap range that leaves its block, or a texture past
/// the heap's end or whose byte is off `fit`'s alignment.
fn heap_place(
    heap: HeapRange,
    offset: u64,
    fit: SizeAndAlign,
    base: u64,
    block_len: u64,
) -> Result<u64, Error> {
    let heap_end = heap.offset.checked_add(heap.len);
    let at = (heap.offset.checked_add(offset)).and_then(|at| base.checked_add(at));
    let end = offset.checked_add(fit.size);
    match at {
        Some(at)
            if heap_end.is_some_and(|heap_end| heap_end <= block_len)
                && end.is_some_and(|end| end <= heap.len)
                && at.is_multiple_of(fit.align) =>
        {
            Ok(at)
        }
        _ => Err(Error::Refused(Refusal::HeapTexturePlace {
            offset,
            size: fit.size,
            align: fit.align,
            heap_len: heap.len,
        })),
    }
}

/// What [`make`] has made so far.
#[derive(Default)]
struct Parts {
    image: Option<vk::Image>,
    backing: Option<Backing>,
    views: Vec<vk::ImageView>,
}

/// An image [`Parts::image`] made, bound to nothing.
struct Unbound {
    image: vk::Image,
    usage: vk::ImageUsageFlags,
    requirements: vk::MemoryRequirements,
    /// The device requires an allocation of its own for it.
    own: bool,
    /// The plane of an explicit `DRM_FORMAT_MOD_LINEAR` image, as the device laid it
    /// ([`explicit_image`]); `None` for any other image.
    laid: Option<vk::SubresourceLayout>,
    /// The nanoseconds its create took.
    created: u64,
}

impl Parts {
    /// The image as `bind` has it, and what the device asks of its memory.
    ///
    /// # Safety
    ///
    /// As [`make`].
    unsafe fn image(
        &mut self,
        core: &Core,
        d: &TextureDescriptor,
        shape: &Shape,
        plan: &Plan,
        bind: Bind,
    ) -> Result<Unbound, Unmade> {
        let device = &core.device;
        let mut list = plan.format_list();
        let info = image_info(d, shape, plan, &mut list);
        let mut external = vk::ExternalMemoryImageCreateInfo::default();
        let planes = explicit_planes(bind);
        let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default();
        let info = match bind {
            Bind::InPlace {
                dma_buf: Some(_), ..
            } => explicit_info(info, plan, &planes, &mut external, &mut explicit),
            Bind::InPlace { handle, .. } => linear_info(info, plan, handle, &mut external),
            Bind::Pooled | Bind::Transient | Bind::Heap { .. } => info,
        };
        let started = crate::host_time();
        let (image, laid) = match planes {
            // SAFETY: the caller's contract: the device's queries offer the modifier's image; its
            // plane is checked against the dma-buf, and the driver judges and lays it.
            Some(_) => unsafe { explicit_image(core, &info, bind, plan.unit) }
                .map(|(image, laid)| (image, Some(laid)))?,
            // SAFETY: the caller's contract: the device makes such an image.
            None => unsafe { device.create_image(&info, None) }
                .map(|image| (image, None))
                .map_err(Error::vulkan("vkCreateImage"))?,
        };
        let created = crate::host_time() - started;
        self.image = Some(image);
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut needs = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let of = vk::ImageMemoryRequirementsInfo2::default().image(image);
        // SAFETY: the image is the device's.
        unsafe { device.get_image_memory_requirements2(&of, &mut needs) };
        let requirements = needs.memory_requirements;
        Ok(Unbound {
            image,
            usage: info.usage,
            requirements,
            own: dedicated.requires_dedicated_allocation != vk::FALSE,
            laid,
            created,
        })
    }

    /// # Safety
    ///
    /// As [`make`].
    unsafe fn make(
        &mut self,
        core: &Core,
        d: &TextureDescriptor,
        shape: &Shape,
        plan: &Plan,
        bind: Bind,
    ) -> Result<Objects, Unmade> {
        let device = &core.device;
        // SAFETY: the caller's contract.
        let made = unsafe { self.image(core, d, shape, plan, bind) }?;
        let Unbound {
            image,
            usage,
            requirements,
            own,
            created,
            ..
        } = made;
        (core.counters).timed(Part::ImageCreate, requirements.size, created, false);
        let bits = requirements.memory_type_bits;
        // A place in a texture block where the image takes the blocks' memory type and the device
        // does not require an allocation of its own for it (preferring one is no reason): one of
        // its own length where it is longer than a block.
        let placed = !own && !bits & core.placed_types(MemoryClass::Private) == 0;
        let fits = Fits {
            len: requirements.size,
            align: requirements.alignment,
            depth_stencil: (plan.aspects)
                .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL),
        };
        // Where the device-local memory has no texture block left, memory of its own.
        let pooled = match placed && matches!(bind, Bind::Pooled) {
            true => match core.places.place(core, fits) {
                Ok(found) => Some(found),
                Err(error) if error.is_out_of_device_memory() => None,
                Err(error) => return Err(error.into()),
            },
            false => None,
        };
        let (backing, memory, offset) = if let Bind::InPlace {
            dma_buf: Some(fd),
            block_len,
            memory_types,
            ..
        } = bind
        {
            if explicit_past_reach(&made, bind) {
                return Err(Unmade::Unfit(OverCause::RenderReach));
            }
            // SAFETY: the image is the device's, unbound, made for the dma-buf's handle; the
            // import that holds `fd` lives while the texture is made (its `Ground` holds it).
            let memory = unsafe {
                explicit_import(core, image, fd, block_len, memory_types, &requirements)
            }?;
            (Backing::OverImport(memory), memory, 0)
        } else if let Bind::InPlace {
            memory, base, at, ..
        } = bind
        {
            // SAFETY: the image is the device's, linear, of one level and layer of a color format.
            if let Some(cause) = unsafe { unfit(device, &made, bind) } {
                return Err(Unmade::Unfit(cause));
            }
            (Backing::InBlock, memory, base + at)
        } else if let Bind::Heap {
            memory,
            class,
            base,
            block_len,
            heap,
            offset,
        } = bind
        {
            let fit = heap_fit(core, d, class, &requirements, own)?;
            let at = heap_place(heap, offset, fit, base, block_len)?;
            (Backing::InBlock, memory, at)
        } else if let Some((place, block)) = pooled {
            (
                Backing::Placed(place),
                block.device_memory(),
                block.base() + place.offset,
            )
        } else {
            let is_transient = matches!(bind, Bind::Transient);
            let (memory_type, allowed) = if is_transient {
                let Some(t) = choose_lazily_allocated_memory_type(
                    bits,
                    effective_lazily_allocated(core),
                    core.device_local,
                ) else {
                    return Err(Unmade::Unfit(OverCause::ImageMemory));
                };
                (t, 1 << t)
            } else {
                // Vulkan gives every non-transient image of no external handle type a non-lazy
                // device-local type.
                let private = core.memory_types.private;
                let mapped = core.maps_private() && bits & 1 << private != 0;
                let first = match mapped {
                    true => private,
                    false => memory::local_first(bits, core.device_local),
                };
                (first, bits)
            };
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let allocate = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type)
                .push_next(&mut dedicated);
            // SAFETY: the type, and each a spill takes, is one the image's requirements allow, and
            // the allocation its own. Its first type is device-local, or lazily allocated for a
            // transient image, which never spills.
            let (memory, took) = unsafe {
                memory::allocate_spilling(
                    core,
                    MemoryClass::Private,
                    allowed,
                    &allocate,
                    requirements.size,
                    Some(Site::Texture),
                )
            }?;
            took.texture_made(&core.counters);
            if memory_type == core.memory_types.private && !took.spilled {
                memory::gather(core, memory);
            }
            (Backing::Own(memory, took), memory, 0)
        };
        self.backing = Some(backing);
        // SAFETY: the place or allocation holds the image's size at its alignment, in memory of a
        // type its requirements allow.
        unsafe { device.bind_image_memory(image, memory, offset) }
            .map_err(Error::vulkan("vkBindImageMemory"))?;
        // SAFETY: the image is bound, of the plan's format, and has `usage`.
        let (sampled, storage) = unsafe { self.views(core, image, shape, plan, usage) }?;
        Ok((image, backing, requirements.size, usage, sampled, storage))
    }

    /// Makes `image`'s views of `plan`: its sampled view, where it has one and the image's
    /// `usage` the sampled usage, and its storage view, where it has one; of the usage its own
    /// format's views take ([`Plan::own_views`]).
    ///
    /// # Safety
    ///
    /// `image` is the device's, bound, of the plan's format, and has `usage`, the storage usage
    /// among it where the plan has a storage view or a storage alias (`Plan::alias`), whose format
    /// the image lists.
    unsafe fn views(
        &mut self,
        core: &Core,
        image: vk::Image,
        shape: &Shape,
        plan: &Plan,
        usage: vk::ImageUsageFlags,
    ) -> Result<(Option<vk::ImageView>, Option<vk::ImageView>), Error> {
        let own = plan.own_views(usage);
        let mut view = |view_type, (format, own), components, aspect| {
            // SAFETY: the caller's contract.
            let range = whole(aspect);
            let view =
                unsafe { image_view(core, image, view_type, format, components, range, own) }?;
            self.views.push(view);
            Ok::<_, Error>(view)
        };
        let sampled = match plan.sampled {
            Some((c, aspect)) if usage.contains(vk::ImageUsageFlags::SAMPLED) => {
                let c = c.into();
                let format = (plan.format, sampled_view_usage(usage, own, c));
                Some(view(shape.view_type, format, c, aspect)?)
            }
            _ => None,
        };
        // A storage alias has its own run of level elements for slots. A padded plane can
        // additionally have a storage view here for a write through a handle.
        let storage = match plan.storage.then_some((plan.format, own)) {
            Some(format) => Some(view(
                storage_view_type(shape.view_type),
                format,
                vk::ComponentMapping::default(),
                vk::ImageAspectFlags::COLOR,
            )?),
            None => None,
        };
        Ok((sampled, storage))
    }

    /// Destroys what was made, the allocation's gauge falling with it.
    ///
    /// # Safety
    ///
    /// Nothing else holds what was made.
    unsafe fn destroy(&self, core: &Core) {
        let device = &core.device;
        // SAFETY: the caller's contract.
        unsafe {
            for &view in &self.views {
                device.destroy_image_view(view, None);
            }
            if let Some(image) = self.image {
                device.destroy_image(image, None);
            }
            match self.backing {
                Some(Backing::Own(memory, took)) => {
                    memory::gathered(core, memory);
                    device.free_memory(memory, None);
                    took.texture_freed(&core.counters);
                }
                Some(Backing::Placed(place)) => core.places.release(core, place),
                Some(Backing::OverImport(memory)) => {
                    device.free_memory(memory, None);
                    core.counters.fall(Gauge::Blocks);
                    core.counters.fall(Gauge::OverImports);
                }
                // A surface's plane images are made by `crate::surface` and `crate::d3d11`,
                // never here.
                Some(Backing::Import(..)) => {}
                Some(Backing::InBlock | Backing::Drawable) | None => {}
            }
        }
    }
}

/// Where the texels of a texture in place over a buffer lie ([`Buffer::new_texture`]): the
/// `VkBuffer` commands reach the buffer's bytes through, which spans their allocation, so that two
/// textures whose bytes meet name one; the first texel's offset there; and the bytes from one
/// row's start to the next's, the row pitch the device reports for the linear image
/// (`vkGetImageSubresourceLayout`, which the image is made only at).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rows {
    pub(crate) buffer: vk::Buffer,
    pub(crate) offset: u64,
    pub(crate) pitch: u64,
}

/// A region of one level and slice of a texture, checked against the texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    pub(crate) level: u32,
    /// The image's array layer: the slice, 0 for a 3D texture.
    pub(crate) layer: u32,
    /// The region's first texel and its size in texels, inside the level.
    pub(crate) origin: [u32; 3],
    pub(crate) size: [u32; 3],
}

impl Placed {
    /// Its first texel, for a copy command.
    pub(crate) fn offset(&self) -> vk::Offset3D {
        // Inside a level, whose extent is a `u32` the image format query bounds far below 2^31.
        let [x, y, z] = self.origin.map(|axis| axis as i32);
        vk::Offset3D { x, y, z }
    }

    /// Its size, for a copy command.
    pub(crate) fn extent(&self) -> vk::Extent3D {
        let [width, height, depth] = self.size;
        vk::Extent3D {
            width,
            height,
            depth,
        }
    }

    /// Its level and layer in `aspect`, for a copy command.
    pub(crate) fn layers(&self, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: self.level,
            base_array_layer: self.layer,
            layer_count: 1,
        }
    }
}

/// Checks `region` of `level` and `slice` of a texture of `d` whose copy unit covers `block`
/// texels: the level and slice are the texture's (a cube's slices are six a cube, a 3D texture
/// has slice 0 alone), and the region lies inside the level, its origin on the block grid and its
/// size whole blocks or reaching the level's edge. A size of whole blocks may also end past the
/// edge inside the level's last block, the one an edge of no whole blocks rounds up to (the one
/// 4 x 4 block of a level of 4 x 2 texels): plain Metal copies that block whole, by every copy
/// that places a region, where Apple's page for the copy asks for the size clamped to the edge
/// (probe `compressed_copies_of_small_levels.m` in the conformance crate, an Apple M3 Max,
/// macOS 27.0.1; Metal's validation layer bounds the region by the level rounded up to the block
/// too, "(origin.x + adjustedSize.width)(8) must be <= paddedWidth(4)", but for a copy from a
/// buffer, which it stops, and a guest's Metal runs without the layer). The place stops at the
/// edge, as a copy command's extent must (`VUID-vkCmdCopyImage-srcOffset-00144`,
/// `VUID-vkCmdCopyImage-dstOffset-00150`, `VUID-vkCmdCopyBufferToImage-imageSubresource-07971`,
/// `VUID-vkCmdCopyImageToBuffer-imageSubresource-07971` and their other axes) and may where it is
/// no whole blocks (`VUID-vkCmdCopyImage-srcImage-01728`,
/// `VUID-vkCmdCopyBufferToImage-dstImage-00207`, `VUID-vkCmdCopyImageToBuffer-srcImage-00207`), so
/// it copies the same blocks. `None` for an empty region. The place is in the image, which the
/// texture starts at `base` of: a view's first level and array layer.
///
/// A size of no whole blocks that stops inside the level is off the grid, though the other side
/// of a copy between textures stops at its own level's edge, as 4 x 2 texels of a compressed
/// level of 4 x 2 into the second block of a level of 8 x 4 do, the size Apple's page asks for.
/// It stays refused for three facts:
/// - Metal's validation layer stops it, "size.height(2) must be a multiple of
///   MTLPixelFormatBC1_RGBA blockHeight(4)", taking a size of no whole blocks only where both
///   places reach their levels' edges, though Apple's page asks for the clamped size;
/// - plain Metal lands the source's block by no one rule: from a level of 4 x 2 at the block the
///   copy names, from a level of 2 x 1 at the level's first block (the same probe, BC1 and BC3);
/// - Vulkan's prose asks a region of no whole blocks to match each image's edge ("Copy regions
///   for each image must be aligned to a multiple of the texel block extent in each dimension,
///   except at the edges of the image, where region extents must match the edge of the image"),
///   though in Vulkan 1.4.366 only the source's extent has a valid usage of that
///   (`VUID-vkCmdCopyImage-srcImage-01728` and `-01729`), the destination's being bounded by its
///   level alone (`VUID-vkCmdCopyImage-dstOffset-00150` and `-00151`, its offset on the grid by
///   `VUID-vkCmdCopyImage-pRegions-07281` and `-07282`).
///
/// Err: [`Refusal::TextureRegion`].
pub(crate) fn place(
    d: &TextureDescriptor,
    base: [u32; 2],
    block: [u32; 2],
    region: Region,
    level: u32,
    slice: u32,
) -> Result<Option<Placed>, Error> {
    let outside = || Error::Refused(Refusal::TextureRegion { level, slice });
    let three_d = d.texture_type == TextureType::Type3D;
    let slices = match d.texture_type {
        TextureType::Cube | TextureType::CubeArray => d.array_length * 6,
        _ => d.array_length,
    };
    if level >= d.mipmap_level_count || slice >= slices {
        return Err(outside());
    }
    let extent = [d.width, d.height, d.depth].map(|e| (e >> level).max(1));
    let [bw, bh] = block;
    let block = [bw, bh, 1];
    let mut size = region.size;
    for axis in 0..3 {
        let (origin, edge, grid) = (region.origin[axis], extent[axis], block[axis]);
        let end = origin.checked_add(size[axis]).ok_or_else(outside)?;
        let whole = size[axis].is_multiple_of(grid);
        let on_grid = origin % grid == 0 && (whole || end == edge);
        // Whole blocks may end in the level's last block past its edge, where the edge is no
        // whole blocks: the block it rounds up to.
        let rounded = whole && origin < edge && end <= edge.next_multiple_of(grid);
        if (end > edge && !rounded) || !on_grid {
            return Err(outside());
        }
        size[axis] = end.min(edge) - origin;
    }
    if region.size.contains(&0) {
        return Ok(None);
    }
    Ok(Some(Placed {
        level: base[0] + level,
        layer: match three_d {
            true => 0,
            false => base[1] + slice,
        },
        origin: region.origin,
        size,
    }))
}

/// A copy between the texture and bytes, checked: the subresource, the region and how its rows
/// lie in the bytes.
struct Transfer {
    unit: CopyUnit,
    placed: Placed,
    /// One row of elements' bytes.
    row: u64,
    /// Rows of elements in an image.
    rows: u64,
    /// Images (a 3D region's depth).
    images: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
}

/// The rows of a band of a copy in the block of an exported surface in the copy form
/// ([`TextureInner::plane_rows`]).
struct PlaneRows<'a> {
    block: &'a Arc<Block>,
    /// The block's `VkBuffer`.
    buffer: vk::Buffer,
    /// The bytes of the block from the first row's first to the last row's last.
    start: u64,
    end: u64,
    /// From the band packed in a staging region into the block, one a row, or one for all where
    /// they lie packed there too.
    copies: Vec<vk::BufferCopy>,
}

impl PlaneRows<'_> {
    /// Records their copy into the span of `stage`, a staging region's buffer: after every
    /// earlier command's writes, and visible to the host.
    ///
    /// # Safety
    ///
    /// `command` is recording under the work lock, and the upload holds the block and the span.
    unsafe fn read(&self, device: &ash::Device, command: vk::CommandBuffer, stage: vk::Buffer) {
        let out: Vec<vk::BufferCopy> = (self.copies.iter())
            .map(|copy| {
                vk::BufferCopy::default()
                    .src_offset(copy.dst_offset)
                    .dst_offset(copy.src_offset)
                    .size(copy.size)
            })
            .collect();
        // SAFETY: the caller's contract.
        unsafe {
            read_out(device, command, || {
                device.cmd_copy_buffer(command, self.buffer, stage, &out)
            });
        }
    }
}

/// Records with `copy` copies between buffers into a span of a staging region's: after every
/// earlier command's writes, and visible to the host.
///
/// # Safety
///
/// `command` is recording under the work lock, outside a rendering, and `copy` records into it.
unsafe fn read_out(device: &ash::Device, command: vk::CommandBuffer, copy: impl FnOnce()) {
    use vk::AccessFlags2 as Access;
    use vk::PipelineStageFlags2 as Stage;
    let ahead = [vk::MemoryBarrier2::default()
        .src_stage_mask(Stage::ALL_COMMANDS)
        .src_access_mask(Access::MEMORY_WRITE)
        .dst_stage_mask(Stage::COPY)
        .dst_access_mask(Access::TRANSFER_READ)];
    let behind = [contents::to_host()];
    // SAFETY: the caller's contract.
    unsafe {
        let ahead = vk::DependencyInfo::default().memory_barriers(&ahead);
        device.cmd_pipeline_barrier2(command, &ahead);
        copy();
        let behind = vk::DependencyInfo::default().memory_barriers(&behind);
        device.cmd_pipeline_barrier2(command, &behind);
    }
}

impl Transfer {
    /// The staged bytes: the region's rows, packed.
    fn len(&self) -> u64 {
        self.row * self.rows * self.images
    }

    /// The copy of `placed`, more of the same slice, into bytes that hold its rows packed.
    fn widened(&self, placed: Placed) -> Transfer {
        let [bw, bh] = self.unit.block;
        let row = u64::from(placed.size[0].div_ceil(bw)) * u64::from(self.unit.bytes);
        let rows = u64::from(placed.size[1].div_ceil(bh));
        Transfer {
            unit: self.unit,
            placed,
            row,
            rows,
            images: self.images,
            bytes_per_row: row,
            bytes_per_image: row * rows,
        }
    }

    /// Takes the copy's rows, which lie `row` bytes apart in `from` from its first byte on, into
    /// `bytes`, the caller's. Of one image.
    fn take(&self, from: &[u8], row: u64, bytes: &mut [u8]) {
        for (to, at, len) in self.runs_to(row, row * self.rows) {
            bytes[to..to + len].copy_from_slice(&from[at..at + len]);
        }
    }

    /// Its bands ([`staging::bands`]), in order, each its offset in the caller's bytes and its own
    /// copy, of whole rows of the region: the copy whole where it is at most
    /// [`staging::BAND_LEN`] bytes.
    fn bands(&self) -> impl Iterator<Item = (usize, Transfer)> + '_ {
        staging::bands(self.row, self.rows, self.images).map(|band| self.band(band))
    }

    /// `band` of the copy: its offset in the caller's bytes, and its copy, of its rows and
    /// images, its region's rows the band's blocks of texels, the last ending where the copy's
    /// region does.
    fn band(&self, band: Band) -> (usize, Transfer) {
        let bh = self.unit.block[1];
        // Rows and images of a region inside one level, whose extent is a `u32`.
        let (first, images) = ((band.row as u32) * bh, band.images as u32);
        let mut placed = self.placed;
        placed.origin[1] += first;
        placed.size[1] = ((band.rows as u32) * bh).min(self.placed.size[1] - first);
        placed.origin[2] += band.image as u32;
        placed.size[2] = images;
        let from = band.image * self.bytes_per_image + band.row * self.bytes_per_row;
        let copy = Transfer {
            unit: self.unit,
            placed,
            row: self.row,
            rows: band.rows,
            images: band.images,
            bytes_per_row: self.bytes_per_row,
            bytes_per_image: self.bytes_per_image,
        };
        (from as usize, copy)
    }

    /// The runs of bytes between the caller's bytes and the stage, which holds the region's rows
    /// packed: each run's offset in the caller's bytes, its offset in the stage and its length.
    /// One run where the caller's rows lie packed too, else one a row.
    fn runs(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.runs_to(self.row, self.row * self.rows)
    }

    /// The runs of bytes between the caller's bytes and bytes that hold the region's rows
    /// `to_row` and its images `to_image` apart: each run's offset in the caller's bytes, its
    /// offset in the others and its length. One run where both lie packed, else one a row.
    fn runs_to(&self, to_row: u64, to_image: u64) -> impl Iterator<Item = (usize, usize, usize)> {
        let image = self.row * self.rows;
        let packed = self.bytes_per_row == self.row
            && to_row == self.row
            && (self.images == 1 || (self.bytes_per_image == image && to_image == image));
        let (images, rows, len) = match packed {
            true => (1, 1, self.len()),
            false => (self.images, self.rows, self.row),
        };
        let (from_row, from_image) = (self.bytes_per_row, self.bytes_per_image);
        (0..images).flat_map(move |image| {
            (0..rows).map(move |row| {
                (
                    (image * from_image + row * from_row) as usize,
                    (image * to_image + row * to_row) as usize,
                    len as usize,
                )
            })
        })
    }

    /// The copy of the region at `offset` in a buffer, its rows and images packed there.
    fn buffer_image_copy(&self, offset: u64) -> vk::BufferImageCopy {
        vk::BufferImageCopy {
            buffer_offset: offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: self.placed.layers(self.unit.aspect),
            image_offset: self.placed.offset(),
            image_extent: self.placed.extent(),
        }
    }
}

impl TextureInner {
    /// A surface's second plane ([`Buffer::new_ycbcr_texture`]): a YCbCr texture's chroma plane or
    /// an alpha plane. A view in the texture's own format, and one of a YCbCr texture in its sRGB
    /// twin, shares it. Even a view of a view keeps the texture that owns both planes as its
    /// parent.
    fn surface_plane(&self) -> Option<&Arc<TextureInner>> {
        let root = self.root();
        // Every texture a command reaches is asked this and nearly every one ends here: what
        // follows is a call, so that this much is part of each caller.
        let planes = root.planes.as_ref()?;
        views_ycbcr(root.descriptor.pixel_format, self.descriptor.pixel_format)
            .then_some(&planes.plane)
    }

    /// The chroma plane a function's write of it at a slot stores into beside its own image: of a
    /// 4:4:4 texture held as its planes, or a view of one in its own format, made for shader writes
    /// ([`planes_alias`]). `None` for any other texture.
    pub(crate) fn stored_plane(&self) -> Option<&Arc<TextureInner>> {
        self.alias?;
        self.surface_plane()
    }

    /// The run of set 1's level elements that holds the storage views of the two planes of a
    /// texture held as them: the luma plane's at its first element, the chroma plane's at the next,
    /// each its image's own, out of every resource ID's reach (`Arrays::place_levels`). A converted
    /// texture's store writes through it, and so does a function's write of a 4:4:4 texture at a
    /// slot. Taken at the first of either and kept for the life of the texture that owns the
    /// planes, a view's parent: its drop gives the run back before its images' views go.
    ///
    /// Err: [`Gap::YCbCrPlanes`] of [`YCbCrPlanesGap::RenderTarget`] for a texture whose planes are
    /// not both made for storage; [`Limit::LevelElements`] where no run of two elements is free.
    fn planes_run(&self) -> Result<&LevelRun, Error> {
        let inner = self.root();
        let gap = || {
            Error::Unsupported(Gap::YCbCrPlanes {
                pixel_format: inner.descriptor.pixel_format,
                cause: YCbCrPlanesGap::RenderTarget,
            })
        };
        let planes = inner.planes.as_ref().ok_or_else(gap)?;
        planes.store_run.ensure(|| {
            // Both planes are made for shader writes, each image so with its storage view, or
            // neither is (`Buffer::new_ycbcr_texture`).
            let views = [inner.imaged().storage, planes.plane.imaged().storage];
            let [Some(luma), Some(chroma)] = views else {
                return Err(gap());
            };
            let (core, planes, levels) = (&inner.core, [luma, chroma], 2);
            // SAFETY: each view is live, of the device and of a plane's image, at home in the
            // general layout, until the texture's drop gives back the run before its images go.
            let first = unsafe {
                (core.arrays).place_levels(&core.device, &core.counters, levels, &planes)?
            };
            Ok(LevelRun {
                first,
                levels,
                views: Vec::new(),
                stored: Made::default(),
                named: Made::default(),
            })
        })
    }

    /// A command that reaches the texture reaches its surface's second plane too.
    pub(crate) fn plane_texture(&self) -> Option<&Arc<TextureInner>> {
        self.surface_plane()
    }

    /// The alpha plane over a surface's second plane of a texture of a format with a second plane
    /// of its own (`metal::format::second_plane`, [`Buffer::new_ycbcr_texture`]), which a pass
    /// renders as an attachment of its own; `None` for any other texture.
    pub(crate) fn alpha_plane(&self) -> Option<&Arc<TextureInner>> {
        self.surface_plane()
            .filter(|_| formats::second_plane(self.descriptor.pixel_format).is_some())
    }

    /// The element of set 2 a draw reads the alpha plane over a surface's bytes of its own
    /// attachment through ([`PlaneFetch`]), of a texture with an
    /// [`alpha_plane`](Self::alpha_plane): the one it has taken, 0 for none.
    pub(crate) fn plane_fetch(&self) -> u32 {
        (self.plane_fetches())
            .and_then(|fetch| fetch.placed.get())
            .map_or(0, |&(element, _)| element)
    }

    /// [`plane_fetch`](Self::plane_fetch), taken where it has none yet; `None` where it can take
    /// none.
    ///
    /// Err: as [`PlaneFetch::ensure`].
    pub(crate) fn ensure_plane_fetch(&self) -> Result<Option<u32>, Error> {
        match (self.plane_fetches(), self.alpha_plane()) {
            (Some(fetch), Some(plane)) => fetch.ensure(plane),
            _ => Ok(None),
        }
    }

    /// Its alpha plane's [`PlaneFetch`], of the texture that holds both planes.
    fn plane_fetches(&self) -> Option<&PlaneFetch> {
        self.root()
            .planes
            .as_ref()
            .and_then(|planes| planes.fetch.as_ref())
    }

    /// Whether it is a two-plane YCbCr texture held as its planes ([`Buffer::new_ycbcr_texture`]),
    /// whose texels its two planes hold, or a view of one: a texture over a surface's two planes
    /// without an alpha plane of its own.
    pub(crate) fn held_as_planes(&self) -> bool {
        self.surface_plane().is_some() && self.alpha_plane().is_none()
    }

    /// Whether it is a converted texture of unknown usage whose planes take no store
    /// ([`Planes`]'s `unstored`), which a pass into it is refused for
    /// (`YCbCrPlanesGap::LinearStorage`).
    pub(crate) fn planes_unstored(&self) -> bool {
        (self.planes.as_ref()).is_some_and(|planes| planes.unstored)
    }

    /// Whether it is a texture buffer held as words
    /// (`metal2vulkan::metal::format::texel_buffer_form` of its format and usage), for which a draw or dispatch that binds
    /// it where a function reaches it runs its words twin.
    pub(crate) fn held_as_words(&self) -> bool {
        matches!(&self.body, Body::Texels(texels) if texels.words)
    }

    /// Checks a copy of `region` of `level` and `slice` with `len` bytes, rows `bytes_per_row`
    /// and images `bytes_per_image` apart. `None` for an empty region, which copies nothing.
    fn copy(
        &self,
        region: Region,
        level: u32,
        slice: u32,
        len: u64,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> Result<Option<Transfer>, Error> {
        let d = &self.descriptor;
        if matches!(
            d.storage_mode,
            StorageMode::Private | StorageMode::Memoryless
        ) && !self.named.as_ref().is_some_and(|named| named.surface)
        {
            return Err(Error::Refused(Refusal::TextureBytesPrivate));
        }
        let unit = (self.unit.or_else(|| self.blocks().map(Blocks::unit))).ok_or(
            Error::Unsupported(Gap::TextureBytes {
                pixel_format: d.pixel_format,
                cause: TextureBytesCause::of_unit(d),
            }),
        )?;
        let Some(placed) = place(d, self.base(), unit.block, region, level, slice)? else {
            return Ok(None);
        };
        let [bw, bh] = unit.block;
        let [width, height, depth] = region.size;
        let row = u64::from(width.div_ceil(bw)) * u64::from(unit.bytes);
        let rows = u64::from(height.div_ceil(bh));
        let images = u64::from(depth);
        let image_span = (rows - 1)
            .checked_mul(bytes_per_row)
            .and_then(|span| span.checked_add(row));
        let span = image_span.and_then(|image_span| {
            (images - 1)
                .checked_mul(bytes_per_image)
                .and_then(|span| span.checked_add(image_span))
        });
        let fits = (rows == 1 || bytes_per_row >= row)
            && (images == 1 || image_span.is_some_and(|image_span| bytes_per_image >= image_span))
            && span.is_some_and(|span| span <= len);
        if !fits {
            return Err(Error::Refused(Refusal::TextureBytesLayout {
                bytes_per_row,
                bytes_per_image,
                len,
            }));
        }
        Ok(Some(Transfer {
            unit,
            placed,
            row,
            rows,
            images,
            bytes_per_row,
            bytes_per_image,
        }))
    }

    /// The barrier that moves `placed`'s level and layer, every aspect, from home to the copy
    /// layout of `layout`, a transfer layout ([`Image::copy_layout`]: home itself for an image
    /// over a buffer in place), for a copy's `access` (its reads or its writes), after every
    /// earlier command's writes.
    fn away(
        &self,
        placed: &Placed,
        layout: vk::ImageLayout,
        access: vk::AccessFlags2,
    ) -> vk::ImageMemoryBarrier2<'static> {
        self.away_of(self.imaged(), placed, layout, access)
    }

    /// [`away`](Self::away) of `image`: the texture's own, or its second plane.
    fn away_of(
        &self,
        image: &Image,
        placed: &Placed,
        layout: vk::ImageLayout,
        access: vk::AccessFlags2,
    ) -> vk::ImageMemoryBarrier2<'static> {
        use vk::AccessFlags2 as Access;
        use vk::PipelineStageFlags2 as Stage;
        self.barrier_of(image, placed, image.home, image.copy_layout(layout))
            .src_stage_mask(Stage::ALL_COMMANDS)
            .src_access_mask(Access::MEMORY_WRITE)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(access)
    }

    /// The barrier that moves `placed`'s level and layer, every aspect, from home to the copy
    /// layout of `TRANSFER_DST_OPTIMAL` for a copy of `aspect` from a buffer into it: `away`'s,
    /// its scopes over every earlier access of the image, from undefined where the copy writes
    /// every texel the barrier names ([`writes_whole`](Self::writes_whole)). Vulkan discards the
    /// contents of that range alone, which the copy then writes whole, so no earlier texel is
    /// left for a program to see.
    fn away_into(
        &self,
        placed: &Placed,
        aspect: vk::ImageAspectFlags,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let away = self.away(
            placed,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        match self.writes_whole(placed, aspect) {
            true => away.old_layout(vk::ImageLayout::UNDEFINED),
            false => away,
        }
    }

    /// Whether a copy of `aspect` into `placed` writes every texel of the range its barrier names
    /// (one level, its one layer, every aspect): `aspect` is every aspect of the image, and the
    /// region starts at the level's first texel and reaches its edge on every axis, a 3D level's
    /// depth included (its barrier names every slice), a compressed level's edge as
    /// [`place`] clamps the region to it. Only an image whose contents are its own
    /// ([`Image::contents_own`]): a copy into any other never discards.
    fn writes_whole(&self, placed: &Placed, aspect: vk::ImageAspectFlags) -> bool {
        let image = self.imaged();
        let own = image.contents_own();
        let Some(level) = placed.level.checked_sub(self.base()[0]) else {
            return false;
        };
        let d = &self.descriptor;
        let extent = [d.width, d.height, d.depth].map(|e| (e >> level).max(1));
        own && aspect == image.aspects && placed.origin == [0; 3] && placed.size == extent
    }

    /// The barrier that moves `placed`'s level and layer back home from the copy layout of
    /// `layout` once a copy has run, its writes (a copy into the image, whose transfer layout is
    /// `TRANSFER_DST_OPTIMAL`, or within one subresource, in `GENERAL`) visible to every later
    /// command.
    fn back(&self, placed: &Placed, layout: vk::ImageLayout) -> vk::ImageMemoryBarrier2<'static> {
        self.back_of(self.imaged(), placed, layout)
    }

    /// [`back`](Self::back) of `image`: the texture's own, or its second plane.
    fn back_of(
        &self,
        image: &Image,
        placed: &Placed,
        layout: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        use vk::AccessFlags2 as Access;
        use vk::PipelineStageFlags2 as Stage;
        let written = match layout {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL | vk::ImageLayout::GENERAL => {
                Access::TRANSFER_WRITE
            }
            _ => Access::NONE,
        };
        self.barrier_of(image, placed, image.copy_layout(layout), image.home)
            .src_stage_mask(Stage::COPY)
            .src_access_mask(written)
            .dst_stage_mask(Stage::ALL_COMMANDS)
            .dst_access_mask(IMAGE_ACCESSES)
    }

    /// A layout change of `placed`'s level and layer, every aspect, with no scopes yet.
    fn barrier(
        &self,
        placed: &Placed,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        self.barrier_of(self.imaged(), placed, old, new)
    }

    /// [`barrier`](Self::barrier) of `image`: the texture's own, or its second plane.
    fn barrier_of(
        &self,
        image: &Image,
        placed: &Placed,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let volume = self.descriptor.texture_type == TextureType::Type3D;
        let [base_array_layer, layer_count] = barrier_layers(volume, placed.layer, 1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: image.aspects,
            base_mip_level: placed.level,
            level_count: 1,
            base_array_layer,
            layer_count,
        };
        moved(image.image, range, old, new)
    }

    /// The buffer a texture over a buffer lies over ([`Buffer::new_texture`]).
    fn over(&self) -> Option<&Arc<BufferInner>> {
        self.named.as_ref().map(|named| &named.buffer)
    }

    /// Where the host reaches `copy`'s region in the buffer a texture over a buffer lies over
    /// ([`Buffer::new_texture`]): the region's first element, and the buffer with the texture's
    /// place in it. `None` for a texture over no buffer, for a surface's plane
    /// ([`plane_rows`](Self::plane_rows)), and for a level of a tiled texture past
    /// its first, which lies in its image alone ([`Buffer::new_tiled_texture`]).
    ///
    /// Err: [`Refusal::TextureBytesPrivate`] for a buffer the host does not reach: the texture
    /// takes the buffer's storage mode, so the copy's check refuses it first;
    /// [`Refusal::TiledTextureSource`] for the first level of a tiled texture whose bytes are the
    /// consumer's to reach ([`Device::new_tiled_texture`]).
    fn named_host(&self, copy: &Transfer) -> Result<Option<(*mut u8, &Named)>, Error> {
        if self.fed.is_some() && copy.placed.level == 0 {
            return Err(tiled_source(TiledSourceCause::Bytes));
        }
        let Some(named) = self.named.as_ref().filter(|named| !named.surface) else {
            return Ok(None);
        };
        // A tiled texture's levels past the first lie in its image alone, made from the first.
        if named.form == Form::Tiled && copy.placed.level > 0 {
            return Ok(None);
        }
        let place = named.place;
        let host = (named.buffer.contents()).ok_or(Error::Refused(Refusal::TextureBytesPrivate))?;
        let [x, y, z] = copy.placed.origin.map(u64::from);
        let [bw, bh] = copy.unit.block.map(u64::from);
        let start = place.offset
            + z * place.bytes_per_image
            + y / bh * place.bytes_per_row
            + x / bw * u64::from(copy.unit.bytes);
        // SAFETY: the texture's creation checked that its texels lie in the buffer at its place,
        // and `copy` that the region lies in its level.
        Ok(Some((unsafe { host.as_ptr().add(start as usize) }, named)))
    }

    /// Of a plane of an exported surface in the copy form: where the rows of `copy`, a band of a
    /// call's, lie in the surface's block, and the copies between them and the band packed at
    /// `stage` of a staging region. `None` for any other texture.
    fn plane_rows(&self, copy: &Transfer, stage: u64) -> Option<PlaneRows<'_>> {
        let named = self.named.as_ref().filter(|named| named.surface)?;
        let place = named.place;
        let (block, offset) = named.buffer.reached();
        let (buffer, base) = block.memory.range(0);
        let [x, y, _] = copy.placed.origin.map(u64::from);
        let [bw, bh] = copy.unit.block.map(u64::from);
        let start = offset
            + place.offset
            + y / bh * place.bytes_per_row
            + x / bw * u64::from(copy.unit.bytes);
        let (rows, size) = match place.bytes_per_row == copy.row {
            true => (1, copy.len()),
            false => (copy.rows, copy.row),
        };
        let staged = |row| {
            vk::BufferCopy::default()
                .src_offset(stage + row * copy.row)
                .dst_offset(base + start + row * place.bytes_per_row)
                .size(size)
        };
        Some(PlaneRows {
            block,
            buffer,
            start,
            end: start + (copy.rows - 1) * place.bytes_per_row + copy.row,
            copies: (0..rows).map(staged).collect(),
        })
    }

    /// The copy of `region` of `buffer` into the image at `copy`'s place, with its moves away from
    /// home and back, for an upload that records it with others' ([`Replace`]). `write` is
    /// [`record`](Self::record)'s.
    fn replace(
        &self,
        copy: &Transfer,
        (buffer, region): (vk::Buffer, vk::BufferImageCopy),
        write: &Placed,
    ) -> Replace {
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let image = self.imaged();
        Replace {
            names: Names {
                buffer,
                image: image.image,
                layout: image.copy_layout(layout),
            },
            region,
            away: self.away_into(write, copy.unit.aspect),
            back: self.back(&copy.placed, layout),
            levels: self.root().descriptor.mipmap_level_count,
        }
    }

    /// Records `copy` between `region` of `buffer` and the image, a replace's where `write`
    /// names a region: the subresource leaves home for the transfer layout and comes back, and a
    /// read's bytes are made visible to the host. Its two barriers are counted in `counters`.
    /// `write` is the region whose write decides whether the barrier discards the subresource
    /// ([`away_into`](Self::away_into)): the call's for its first band, which the later bands
    /// follow, and a later band's own, which writes no subresource whole.
    ///
    /// # Safety
    ///
    /// `command` is recording under the work lock, and the upload holds the image and the
    /// buffer's memory.
    unsafe fn record(
        &self,
        device: &ash::Device,
        counters: &Counters,
        command: vk::CommandBuffer,
        copy: &Transfer,
        (buffer, region): (vk::Buffer, vk::BufferImageCopy),
        write: Option<&Placed>,
    ) {
        use vk::AccessFlags2 as Access;
        let to_image = write.is_some();
        let (layout, access) = match to_image {
            true => (
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                Access::TRANSFER_WRITE,
            ),
            false => (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, Access::TRANSFER_READ),
        };
        // A copy into the image whose call writes its whole subresource moves it from undefined
        // (`away_into`).
        let away = match write {
            Some(whole) => [self.away_into(whole, copy.unit.aspect)],
            None => [self.away(&copy.placed, layout, access)],
        };
        let home = [self.back(&copy.placed, layout)];
        let image = self.imaged();
        let named = image.copy_layout(layout);
        let levels = self.root().descriptor.mipmap_level_count;
        let mut next = None;
        let (named_home, enough) = written(&home, |_| levels, &mut next);
        let memory = [match to_image {
            true => copied(),
            false => contents::to_host(),
        }];
        let back = vk::DependencyInfo::default()
            .memory_barriers(&memory[usize::from(to_image && enough)..])
            .image_memory_barriers(named_home);
        // SAFETY: the caller's contract; the subresource is in `named` between the barriers.
        unsafe {
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&away),
            );
            match to_image {
                true => {
                    device.cmd_copy_buffer_to_image(command, buffer, image.image, named, &[region])
                }
                false => device.cmd_copy_image_to_buffer(
                    command,
                    image.image,
                    named,
                    buffer,
                    copy_out::regions(&copy.unit, region).as_slice(),
                ),
            }
            device.cmd_pipeline_barrier2(command, &back);
        }
        counters.count(Metric::UploadBarriers);
        counters.count(Metric::UploadBarriers);
        counters.count_by(Metric::HomeMoves, home_moves(&away) + home_moves(&home));
    }
}

/// The padded 10-bit formats, each with the kind a handle's textures of it count as.
const PADDED_PLANES: [(PixelFormat, Lives); 2] = [
    (PixelFormat::R10UnormX6, Lives::R10X6),
    (PixelFormat::RG10UnormX12, Lives::Rg10X12),
];

/// The first padded 10-bit format a texture of which lives in `program` where a handle may name
/// it: a function that may reach it runs its content lowered under
/// `LoweringInputs::padded_handles`, whatever made the texture resident (a declaration of this
/// encoder or an earlier one, a heap's, a residency set, a slot).
pub(crate) fn live_padded_plane(program: &Program) -> Option<PixelFormat> {
    (PADDED_PLANES.iter())
        .find(|&&(_, kind)| program.live(kind) > 0)
        .map(|&(format, _)| format)
}

/// The refusal of a function the consumer compiled, which the runtime does not lower to apply the
/// swizzle of a texture buffer it reads: the one bound at its texture slot `slot`, or one it may
/// reach through a handle while one lives.
pub(crate) fn unswizzled(slot: Option<u32>) -> Error {
    Error::Unsupported(Gap::TextureBufferSwizzle { slot })
}

/// The refusal of a function that would read or write a texture of `pixel_format`, held in another
/// format's codes, and was not lowered for one.
pub(crate) fn unconverted(pixel_format: PixelFormat) -> Error {
    Error::Unsupported(Gap::TextureFormat {
        pixel_format,
        cause: TextureFormatCause::Conversion,
    })
}

/// The refusal of a function that would read a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` and
/// was not lowered for one, its reads leaving out the transfer: of `bound`, the format of one at a
/// slot, else of one a handle may name while it lives, answered as `BGR10_XR_sRGB`.
pub(crate) fn undecoded_xr_srgb(bound: Option<PixelFormat>) -> Error {
    unconverted(bound.unwrap_or(PixelFormat::BGR10XRSRGB))
}

impl TextureInner {
    /// Whether shaders read it, its usage asking for it or not ([`unasked`]).
    fn read(&self) -> bool {
        usage_taken(&self.descriptor).contains(TextureUsage::SHADER_READ) || self.unasked.is_some()
    }

    /// Whether it is [`plain`](Self::plain): an image of its own format at an index, of a usage
    /// that lets shaders read it. A swizzle is in the ID's element; that no pass reads one in
    /// place is asked of an attachment, and a function that reads one as storage, whose swizzle a
    /// content lowered for it applies, is asked by its slot. Not one a draw looks at beside its ID:
    /// one only a function lowered for it reads (4:2:2 pairs, two planes, an extended-range
    /// format's codes), one with a storage alias, a texture buffer, one over a buffer or a
    /// surface's memory, one in a Shared heap, a `Memoryless` one, and one whose element names
    /// another layout than its home. And whether it would be but that it lies over a buffer, not a
    /// tiled one, whose memory is no device copy ([`plain_over`](Self::plain_over)).
    fn reads_plain(&self) -> (bool, bool) {
        let own = |image: &Image| match &image._under {
            Some(Under::Heap { block, .. }) => block.memory.class != MemoryClass::Shared,
            _ => image.aliases().is_none(),
        };
        let read = self.index.is_some()
            && usage_taken(&self.descriptor).contains(TextureUsage::SHADER_READ)
            && self.emulation == FormatEmulation::Direct
            && self.descriptor.storage_mode != StorageMode::Memoryless
            && self.image_of().is_some_and(|image| own(image))
            && self.alias.is_none()
            && self.unasked.is_none()
            && self.fed.is_none()
            && !self.two_plane
            && self.surface_plane().is_none()
            && self.transient_fetch.is_none();
        let over = |named: &Named| {
            matches!(named.form, Form::InPlace | Form::Copied(_)) && named.buffer.held().1.is_none()
        };
        match &self.named {
            None => (read, false),
            Some(named) => (false, read && over(named)),
        }
    }

    /// Whether it is an image of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` that shaders may read through
    /// its index, at a slot or a handle, which only a function lowered for one decodes
    /// (`LoweringInputs::xr_srgb_slots`, `LoweringInputs::xr_srgb_handles`).
    fn holds_xr_srgb(&self) -> bool {
        srgb_codes(self.descriptor.pixel_format)
            && self.index.is_some()
            && self.image_of().is_some()
            && self.read()
    }

    /// Whether it is an image held as an extended-range format's UNORM codes in one plane that
    /// shaders may read through its index, whose codes a function maps to Metal's values only in a
    /// content with that map (`Kinds::maps`, `LoweringInputs::no_extended_slots`,
    /// `LoweringInputs::no_extended_handles`): one of `BGRA10_XR`, `BGR10_XR` or, viewed without
    /// its second plane, `RGB10A8_2P_XR10`. One of an `_sRGB` format or held in two planes is read
    /// by a content lowered for it.
    fn holds_codes(&self) -> bool {
        self.emulation == FormatEmulation::ExtendedRangeUnorm
            && !self.two_plane
            && !srgb_codes(self.descriptor.pixel_format)
            && self.index.is_some()
            && self.image_of().is_some()
            && self.read()
    }

    /// Whether shaders read its texels from two planes and through the sRGB curve (an `_sRGB`
    /// two-plane format).
    fn holds_srgb_planes(&self) -> bool {
        self.two_plane
            && formats::ycbcr_format(self.descriptor.pixel_format)
                .is_some_and(|f| f.reads == YCbCrReads::Srgb)
    }

    /// Whether it is held in two planes of which the first is an extended-range format's UNORM
    /// codes (`RGB10A8_2P_XR10`), read by shaders.
    fn holds_extended_planes(&self) -> bool {
        self.two_plane && self.emulation == FormatEmulation::ExtendedRangeUnorm
    }

    /// Every kind it counts live as now.
    fn lives(&self) -> impl Iterator<Item = Lives> + '_ {
        let chroma = self.view.is_none() && self.emulation == FormatEmulation::ChromaPairs;
        let words = matches!(&self.body, Body::Texels(texels) if texels.words);
        let others = [
            chroma.then_some(Lives::Chroma),
            self.texel_swizzle().map(|_| Lives::SwizzledBuffer),
            words.then_some(Lives::WordBuffer),
        ];
        (self.counted_kinds())
            .chain(self.padded_kind())
            .chain(others.into_iter().flatten())
    }

    /// Counts it live for `program` too, which takes a handle of it, until it is gone or the program
    /// has: as what it counts now, and as what the first read of it an encoder declares would count
    /// ([`note_declared_read`](Self::note_declared_read)), as the program reads it in an encoder
    /// whose declaration may name another's handle.
    fn lend(&self, program: &Arc<Program>) {
        if Arc::ptr_eq(program, &self.program) {
            return;
        }
        let mut kinds: Vec<Lives> = self.lives().collect();
        for kind in self.unasked_kinds().into_iter().flatten() {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
        if kinds.is_empty() {
            return;
        }
        let mut lent = lock(&self.lent);
        lent.retain(|lent| !lent.ended());
        if !lent.iter().any(|lent| lent.is_to(program)) {
            lent.extend(Lent::new(program, kinds));
        }
    }

    /// The kinds that count it live as a texture a handle may name whose texels only a content
    /// lowered for them reads as Metal's: held in two planes ([`Lives::TwoPlane`]), and
    /// there of an `_sRGB` format ([`Lives::SrgbPlane`]) or of extended-range codes
    /// ([`Lives::ExtendedPlane`]), of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`
    /// ([`Lives::XrSrgb`]) or of codes that need the map ([`Lives::Coded`]). One
    /// shaders are made to read counts from its making. A render target they are not made to read
    /// counts from the first read an encoder declares of it
    /// ([`note_declared_read`](Self::note_declared_read)), so that while nothing reads one no
    /// other work runs, or waits for, a content lowered for it. Each until its drop.
    fn counted_kinds(&self) -> impl Iterator<Item = Lives> {
        let declared = (self.declared.load(Ordering::Relaxed)).then(|| self.unasked_kinds());
        let asked = self.unasked.is_none();
        let made = [
            (asked && self.two_plane).then_some(Lives::TwoPlane),
            (asked && self.holds_srgb_planes()).then_some(Lives::SrgbPlane),
            (asked && self.holds_xr_srgb()).then_some(Lives::XrSrgb),
            (asked && self.holds_codes()).then_some(Lives::Coded),
            (asked && self.holds_extended_planes()).then_some(Lives::ExtendedPlane),
        ];
        (made.into_iter())
            .chain(declared.into_iter().flatten())
            .flatten()
    }

    /// The kinds that count it once a read of it is declared, where it is an extended-range render
    /// target shaders are not made to read but do ([`unasked`]), or one made for the views that
    /// are so; none for any other.
    fn unasked_kinds(&self) -> [Option<Lives>; 2] {
        if self.unasked.is_none() || self.emulation != FormatEmulation::ExtendedRangeUnorm {
            return [None; 2];
        }
        match self.descriptor.pixel_format {
            format if srgb_codes(format) => [Some(Lives::XrSrgb), None],
            format if formats::second_plane(format).is_some() => {
                [Some(Lives::TwoPlane), Some(Lives::ExtendedPlane)]
            }
            _ => [Some(Lives::Coded), None],
        }
    }

    /// Notes at its making, whichever call makes it, that shaders may read it as an extended-range
    /// texture: counts it live while it lives, its drop ending the count, where a handle may name
    /// it as a padded 10-bit plane ([`padded_kind`](Self::padded_kind)), where it is of
    /// `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` ([`Lives::XrSrgb`]) and where its codes need the map
    /// ([`Lives::Coded`]): a state's content is made with that map while one lives in the state's program
    /// (`Program::extended`).
    fn note_extended(&self) {
        if let Some(kind) = self.padded_kind() {
            (self.program).rise(&self.core.counters, kind);
        }
        for kind in self.counted_kinds() {
            // Its making counted its second plane.
            if kind != Lives::TwoPlane {
                (self.program).rise(&self.core.counters, kind);
            }
        }
    }

    /// Notes that an encoder declares a read of it, which a handle makes: a render target shaders
    /// are not made to read counts live from here ([`counted_kinds`](Self::counted_kinds)).
    fn note_declared_read(&self) {
        let kinds = self.unasked_kinds();
        if kinds[0].is_some() && !self.declared.swap(true, Ordering::Relaxed) {
            for kind in kinds.into_iter().flatten() {
                (self.program).rise(&self.core.counters, kind);
            }
        }
    }

    /// The kind of the padded 10-bit plane it is, where shaders may reach it through its index
    /// ([`PADDED_PLANES`]).
    fn padded_kind(&self) -> Option<Lives> {
        let reached = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        if self.index.is_none()
            || self.emulation != FormatEmulation::ExtendedRange
            || !usage_taken(&self.descriptor).intersects(reached)
        {
            return None;
        }
        (PADDED_PLANES.iter())
            .find(|(format, _)| *format == self.descriptor.pixel_format)
            .map(|&(_, kind)| kind)
    }

    /// The block of the heap its image lies in, where it is a heap's texture: the block a
    /// `use_heap` declaration names.
    pub(crate) fn heap_block(&self) -> Option<BlockId> {
        match &self.image_of()?._under {
            Some(Under::Heap { block, .. }) => Some(block.memory.id),
            _ => None,
        }
    }

    /// Of a texture, not a view, over a buffer placed in a heap, whose texels lie in an image of its
    /// own that copies fill (`crate::over`, `crate::tiled`): the heap's block, by which its
    /// declaration finds the texture (`Core::copied_by_block`).
    fn copied_from(&self) -> Option<BlockId> {
        let named = (self.named.as_ref())
            .filter(|named| matches!(named.form, Form::Copied(_) | Form::Tiled))
            .filter(|named| named.buffer.heap().is_some())?;
        Some(named.buffer.held().0.memory.id)
    }

    /// Its image's placement in its heap, where it was placed in one (`crate::alias`), or, over a
    /// buffer, the buffer's, whose bytes a write through it reaches: in place as it runs, and in
    /// an image of its own as its copy back does. A tiled one has none: no write of it reaches the
    /// buffer.
    pub(crate) fn placement(&self) -> Option<&Arc<Placement>> {
        let over = (self.named.as_ref())
            .filter(|named| matches!(named.form, Form::InPlace | Form::Copied(_)))
            .and_then(|named| named.buffer.placement());
        self.place.as_ref().or(over)
    }

    /// Its image, where it is a surface's plane in memory another API shares (a Direct3D 11
    /// texture's, `Device::import_d3d11_surface` on Windows, or an exported surface's in place),
    /// which each `vkQueueSubmit2` part that reaches it hands over at its start and its end
    /// ([`Image::handed`], `crate::handed`): read from its fields, with no count taken.
    pub(crate) fn handed_image(&self) -> Option<&Arc<Image>> {
        self.image_of().filter(|image| image.shared())
    }

    /// The exported block of the buffer it lies over, where it is a texture over a buffer in one,
    /// whose copies in and back read and write that block (`crate::handed`): read from its
    /// fields, with no count taken.
    pub(crate) fn handed_block(&self) -> Option<&Arc<Block>> {
        let (block, _) = self.over()?.held();
        block.memory.handed_family().is_some().then_some(block)
    }

    /// Of a tiled texture, or a view of one: the copy of the bytes `named` into its image's whole
    /// first level, and the levels past it (`crate::tiled`).
    fn fill(&self, named: &Named) -> Option<Fill> {
        // A view's is its parent's: the image's every level, from the first.
        let inner = self.root();
        let unit = inner.unit?;
        let d = &inner.descriptor;
        let (buffer, region) = named.region(unit, d)?;
        let image = inner.imaged();
        Some(Fill {
            image: image.image,
            aspects: image.aspects,
            home: image.home,
            into_layout: image.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            from_layout: image.copy_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            buffer,
            region,
            extent: [d.width, d.height],
            levels: d.mipmap_level_count,
            lower: crate::tiled::Lower::of(d.pixel_format),
            bytes: u64::from(d.width) * u64::from(d.height) * u64::from(unit.bytes),
        })
    }

    /// The texture itself, or a view's parent, which a view of a view has too.
    fn root(&self) -> &TextureInner {
        (self.view.as_ref()).map_or(self, |view| &view.parent)
    }

    /// A drawable's presentation ([`Device::new_drawable_texture`]); `None` for any other texture.
    fn drawable(&self) -> Option<&Drawable> {
        self.image_of()?.drawable.as_ref()
    }

    /// The block of a heap and the byte of it where its image is placed; `None` for an image of
    /// memory of its own, over a buffer or of another API's.
    fn heap_place(&self) -> Option<(&Arc<Block>, u64)> {
        match &self.image_of()?._under {
            Some(Under::Heap {
                block,
                at: Some(at),
            }) => Some((block, *at)),
            _ => None,
        }
    }

    /// Its image: its own, or a view's parent's; `None` for a texture buffer.
    fn image_of(&self) -> Option<&Arc<Image>> {
        match &self.body {
            Body::Image(image) => Some(image),
            Body::Texels(_) => None,
        }
    }

    /// Whether a pass that clears its whole level to `depth` clears it in a rendering of its own,
    /// ahead of the one that draws (`crate::pass::Pass::clears_apart`): where the image may still
    /// hold a clear to 0, its making's or a pass's, and `depth` is another value. Its making's
    /// counts until a command buffer with such a rendering is submitted
    /// ([`Image::depth_cleared`]), a pass's from then on; only an image of one level and one layer
    /// counts its making's. The commit is too early for that: one held at an event runs behind
    /// command buffers encoded after its commit.
    ///
    /// RADV (Mesa 26.3.2) on Polaris keeps beside a depth image that shaders or copies read whether
    /// its last clear was to 0, by which it sets the precision its hierarchical depth is coded in
    /// (`DB_Z_INFO.ZRANGE_PRECISION`) as a rendering begins. A clear to another value changes what
    /// is beside the image and not the register, so the draws of its rendering are coded one way
    /// and a later rendering reads them the other: its draws lost whole tiles. A rendering that
    /// begins after the clear takes the right one.
    pub(crate) fn clears_depth_apart(&self, depth: f32) -> bool {
        let zeros = &self.imaged().depth_zeros;
        let held = zeros.load(Ordering::Relaxed);
        if depth == 0.0 {
            if held & DEPTH_CLEARED == 0 {
                zeros.fetch_or(DEPTH_CLEARED, Ordering::Relaxed);
            }
            return false;
        }
        held != 0
    }

    /// Whether a pass at sample positions of its own renders its image's depth ([`Plan`]'s
    /// `positions`).
    pub(crate) fn renders_at_positions(&self) -> bool {
        self.imaged().positions
    }

    /// Whether passes may render its image as a depth or stencil attachment.
    pub(crate) fn renders_depth_or_stencil(&self) -> bool {
        let attached = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        self.imaged().usage.contains(attached)
    }

    /// Its image, where its depth may still hold its making's clear to 0
    /// ([`clears_depth_apart`](Self::clears_depth_apart)).
    pub(crate) fn depth_zeroed(&self) -> Option<&Arc<Image>> {
        let image = self.imaged();
        (image.depth_zeros.load(Ordering::Relaxed) & DEPTH_ZEROED != 0).then_some(image)
    }

    /// The blocks its image, its own or a view's parent's, is unpacked from ([`blocks`]); `None`
    /// for every other texture.
    fn blocks(&self) -> Option<&Blocks> {
        self.image_of()?.blocks.as_deref()
    }

    /// Its image, on a path a texture buffer never reaches: each call that would take one there
    /// refuses it first (copies and blits, render pass attachments, views, drawables and the
    /// copies over buffers, whose texture is never one), and a texture buffer takes no upload.
    fn imaged(&self) -> &Arc<Image> {
        self.image_of()
            .expect("an image path reached by a texture buffer, which every such call refuses")
    }

    /// A single-level storage view of each of its `levels` levels, counted from its first, of its
    /// storage element's type, format and layers ([`storage_view_type`]), or, where `form` is
    /// given, of its alias's: the views made for its run of level elements
    /// ([`TextureObject::hold_levels`]), or of its 64-bit format for the run of those (`of`).
    ///
    /// Err: [`Error::Vulkan`] where a view cannot be made; what was made is destroyed.
    fn level_views(
        &self,
        (of, form): (LevelViews, Option<StorageAlias>),
        levels: Range<u32>,
    ) -> Result<Vec<vk::ImageView>, Error> {
        let shape = shape(&self.descriptor)?;
        let view_type = storage_view_type(shape.view_type);
        let [level, layer] = self.base();
        let image = self.imaged().image;
        let storage = vk::ImageUsageFlags::STORAGE;
        let (format, usage) = match (of, form) {
            (LevelViews::Words, _) => (WORD_TEXELS, Some(storage)),
            (LevelViews::Own, Some(alias)) => (alias.format, Some(storage)),
            (LevelViews::Own, None) => {
                (self.format, (self.views_usage).map(|usage| usage & storage))
            }
        };
        let mut views = Vec::with_capacity(levels.len());
        for at in level + levels.start..level + levels.end {
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: at,
                level_count: 1,
                base_array_layer: layer,
                layer_count: shape.layers,
            };
            let components = vk::ComponentMapping::default();
            // SAFETY: the image is bound, of the storage usage its storage element has, lists the
            // view's format, and holds the range: the texture's levels and layers.
            let made = unsafe {
                image_view(
                    &self.core, image, view_type, format, components, range, usage,
                )
            };
            match made {
                Ok(view) => views.push(view),
                Err(error) => {
                    // SAFETY: nothing used the views.
                    unsafe { destroy_views(&self.core.device, views) };
                    return Err(error);
                }
            }
        }
        Ok(views)
    }

    /// The storage view its storage element names from its making, of its first level and every
    /// layer: its image's, or its own where it is a texture view; `None` for a texture without
    /// one, a texture buffer among them. The storage view of the luma plane of a texture held as
    /// its planes is its run's alone ([`planes_run`](Self::planes_run)), no element. It lives until
    /// the texture's drop has given its elements back.
    fn storage_view(&self) -> Option<vk::ImageView> {
        let planes = self.planes.is_some();
        match (&self.view, &self.body) {
            (Some(view), _) => view.views.storage,
            (None, Body::Image(image)) => image.storage.filter(|_| !planes),
            (None, Body::Texels(_)) => None,
        }
    }

    /// Whether it has a storage element: a storage view of its image
    /// ([`storage_view`](Self::storage_view)), or a texture buffer's view in the storage
    /// texel-buffer array.
    fn stores(&self) -> bool {
        match (&self.view, &self.body) {
            (None, Body::Texels(texels)) => texels.elements[1],
            _ => self.storage_view().is_some(),
        }
    }

    /// For the device tests: whether its image has a storage view, its home general.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn has_storage_view(&self) -> bool {
        self.imaged().storage.is_some()
    }

    /// `vkCmdResolveImage` works on the images, without the attachment
    /// views. Check the format and usage of the image it will actually reach,
    /// including the optimal resolve image of a linear texture (`copy`).
    pub(crate) fn can_transfer_resolve(
        &self,
        a: &Attachment,
        usage: vk::ImageUsageFlags,
        copy: bool,
    ) -> bool {
        if a.word.is_some()
            || a.aspects != vk::ImageAspectFlags::COLOR
            || self.placement().is_some_and(|p| p.linked())
        {
            return false;
        }
        let image = self.imaged();
        if copy {
            let Some(resolving) = &image.resolving else {
                return false;
            };
            let plan = &resolving.made.2;
            plan.image_format() == a.format && plan.image_usage().contains(usage)
        } else {
            image.image == a.image && image.format == a.format && image.usage.contains(usage)
        }
    }

    /// For the device tests: its image's usage.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn image_usage(&self) -> vk::ImageUsageFlags {
        self.imaged().usage
    }

    /// For the device tests: the formats its image lists for views of another format, empty where
    /// it is not mutable.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn image_view_formats(&self) -> &[vk::Format] {
        &self.imaged().view_formats
    }

    /// Where the texture starts in its image: a view's first level and array layer, else the
    /// image's first.
    fn base(&self) -> [u32; 2] {
        self.view.as_ref().map_or([0, 0], |view| view.base)
    }

    /// The view of level `level` and the `layers` layers from `layer` (a slice, or a 3D image's
    /// depth plane) of `image`, the texture's own image or its second plane, in `format` with
    /// `usage`, for a render pass, `of` what it shows of the texture, which decides the first
    /// three: the one the texture keeps, taken once more, else one made now and kept
    /// ([`AttachmentViews`]).
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    ///
    /// # Safety
    ///
    /// The image is bound, of `format` or lists it, holds the level and layers, 2D-array-compatible
    /// where they are depth planes, and has `usage` and the attachment usage.
    unsafe fn kept_view(
        &self,
        (image, format, usage): (&Image, vk::Format, Option<vk::ImageUsageFlags>),
        (level, layer, layers): (u32, u32, u32),
        of: AttachmentOf,
    ) -> Result<Arc<AttachmentView>, Error> {
        let mut kept = lock(&self.attachments.kept);
        let found = (kept.iter())
            .position(|a| a.level == level && a.layer == layer && a.layers == layers && a.of == of);
        if let Some(at) = found {
            let held = Arc::clone(&kept[at]);
            kept[at..].rotate_left(1);
            return Ok(held);
        }
        let core = &self.core;
        let room = attachment_bound(&self.descriptor).saturating_sub(1);
        let evicted = take_idle(&mut kept, room, |view| view);
        if !evicted.is_empty() {
            let evicted = evicted.iter().map(|view| view.view).collect();
            core.reaper.give(Job::Free(Free::AttachmentViews(evicted)));
        }
        let range = vk::ImageSubresourceRange {
            aspect_mask: image.aspects,
            base_mip_level: level,
            level_count: 1,
            base_array_layer: layer,
            layer_count: layers,
        };
        let kind = match layers {
            1 => vk::ImageViewType::TYPE_2D,
            _ => vk::ImageViewType::TYPE_2D_ARRAY,
        };
        let identity = vk::ComponentMapping::default();
        // SAFETY: the caller's contract.
        let view = unsafe { image_view(core, image.image, kind, format, identity, range, usage) }?;
        core.counters.rise(Gauge::AttachmentViews);
        let held = Arc::new(AttachmentView {
            kept_by: crate::kept::KeptBy::default(),
            level,
            layer,
            layers,
            of,
            view,
        });
        kept.push(Arc::clone(&held));
        Ok(held)
    }

    /// The swizzle its texels are sampled and read through: a view's over its parent's, else its
    /// descriptor's; each channel's own for a texture buffer, or a view of one, whose swizzle
    /// leaves its format's read unchanged (`metal::format::swizzle_reads_unchanged`).
    fn reads(&self) -> TextureSwizzleChannels {
        match (&self.view, &self.body) {
            (Some(view), _) => view.reads,
            (None, Body::Texels(_)) => self
                .texel_swizzle()
                .unwrap_or(TextureSwizzleChannels::DEFAULT),
            (None, Body::Image(_)) => self.descriptor.swizzle,
        }
    }

    /// The swizzle a function that reads it applies, where it is a texture buffer made or viewed
    /// with one that changes its format's read, past its width included: a texel buffer view maps
    /// none and its resource ID's word is the unswizzled one, so only a content lowered to look the
    /// swizzle up reads it as Metal does (`LoweringInputs::texel_swizzles`,
    /// `crate::index_tables`).
    pub(crate) fn texel_swizzle(&self) -> Option<TextureSwizzleChannels> {
        let d = &self.descriptor;
        (matches!(self.body, Body::Texels(_))
            && !formats::swizzle_reads_unchanged(d.pixel_format, d.swizzle))
        .then_some(d.swizzle)
    }

    /// The swizzle a function that reads it as storage applies, where it has one and its usage
    /// lets one store it.
    pub(crate) fn storage_swizzle(&self) -> Option<TextureSwizzleChannels> {
        let stored = TextureUsage::SHADER_WRITE | TextureUsage::SHADER_ATOMIC;
        let reads = self.reads();
        (reads != TextureSwizzleChannels::DEFAULT
            && usage_taken(&self.descriptor).intersects(stored))
        .then_some(reads)
    }

    /// A layout change of the texture's levels `levels`, counted from its first, over each of its
    /// slices and every aspect, from `old` to `new`, `None` naming the image's home layout, with
    /// no scopes yet.
    fn levels_barrier(
        &self,
        levels: Range<u32>,
        old: Option<vk::ImageLayout>,
        new: Option<vk::ImageLayout>,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let [level, layer] = self.base();
        let image = self.imaged();
        let home = image.home;
        let d = &self.descriptor;
        let [base_array_layer, layer_count] =
            barrier_layers(d.texture_type == TextureType::Type3D, layer, slices(d));
        let range = vk::ImageSubresourceRange {
            aspect_mask: image.aspects,
            base_mip_level: level + levels.start,
            level_count: levels.end - levels.start,
            base_array_layer,
            layer_count,
        };
        moved(image.image, range, old.unwrap_or(home), new.unwrap_or(home))
    }
}

impl Texture {
    /// The same texture, held with `device`: a recording that outlives its command buffer's commit
    /// holds it with one of the runtime's own ([`Device::aside`]).
    pub(crate) fn held_with(&self, device: &Device) -> Texture {
        Texture {
            inner: Arc::clone(&self.inner),
            device: device.clone(),
        }
    }

    /// Of a texture buffer ([`Buffer::new_texture`] of a [`TextureType::TextureBuffer`]): a
    /// handle of the buffer whose bytes its texels are, and its first texel's offset there. `None`
    /// for any other texture.
    pub(crate) fn texel_buffer(&self) -> Option<(Buffer, u64)> {
        if !matches!(self.inner.body, Body::Texels(_)) {
            return None;
        }
        let named = self.inner.named.as_ref()?;
        let bytes = Buffer::of(Arc::clone(&named.buffer), self.device.clone());
        Some((bytes, named.place.offset))
    }

    /// The texture and, where it lies over a surface's two planes ([`Buffer::new_ycbcr_texture`]),
    /// its second plane's: each lies over bytes of its own.
    pub(crate) fn surface_planes(&self) -> impl Iterator<Item = Texture> + '_ {
        let second = self.inner.surface_plane().map(|plane| self.beside(plane));
        std::iter::once(self.clone()).chain(second)
    }

    /// Of a texture over a Managed buffer that keeps a device copy ([`Buffer::new_texture`], in
    /// place or in an image of its own): the buffer, and the bytes of it its texels lie in, from
    /// the texture's offset through the last texel of its last row, within the buffer. `None` for
    /// any other texture.
    pub(crate) fn over_device_copy(&self) -> Option<(Buffer, u64, u64)> {
        let inner = &self.inner;
        let named = inner.named.as_ref()?;
        named.buffer.held().1?;
        let unit = inner.unit?;
        let place = named.place;
        let d = &inner.descriptor;
        let rows = u64::from(d.height.max(1) - 1) * place.bytes_per_row;
        let span = rows + u64::from(d.width) * u64::from(unit.bytes);
        let bytes = Buffer::of(Arc::clone(&named.buffer), self.device.clone());
        let length = span.min(bytes.length().saturating_sub(place.offset));
        Some((bytes, place.offset, length))
    }

    /// The texture for another program of its device ([`Device::for_program`](crate::Device::for_program),
    /// [`Device::for_host`](crate::Device::for_host)): the counterpart of
    /// `newSharedTextureWithHandle:`, by which a process takes a texture another made.
    ///
    /// The answer is a handle of the same texture, with the same
    /// [`gpu_resource_id`](Self::gpu_resource_id). From the call on the texture counts for the
    /// program of `device` too, whose functions read it right through its resource ID, until the
    /// texture is gone, every handle of it dropped. A view made through the answer belongs to that
    /// program.
    ///
    /// Err: [`Refusal::OtherDevice`] for a handle of another device.
    pub fn in_program(&self, device: &Device) -> Result<Texture, Error> {
        if !Arc::ptr_eq(&self.inner.core, device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        self.inner.lend(device.program());
        Ok(Texture {
            inner: Arc::clone(&self.inner),
            device: device.clone(),
        })
    }

    /// `newTextureViewWithPixelFormat:textureType:levels:slices:`: a texture over `levels` and
    /// `slices` of this one's image, of `texture_type`, at `index`, with elements of set 1 of its
    /// own and no copy; `newTextureViewWithPixelFormat:` is the call with the texture's own type,
    /// every level and every slice. The view keeps the texture that owns the image (this one, or
    /// for a view of a view the texture under it); Metal's `parentTexture` answers the texture the
    /// view was made from, which the consumer answers to the guest. Its descriptor is a view's in
    /// Metal: the extent of its first level, `levels.len()` levels
    /// and `slices.len()` slices (a cube's six faces each one). Copies and encoders that name the
    /// view reach the levels and slices under it; its hazards are its parent's own. A view of a
    /// texture over a buffer names the texture's bytes in the buffer, so the CPU's reads and
    /// writes through either reach the same bytes, as Metal's do.
    ///
    /// Built: the texture's own pixel format or another its image lists, over every slice in the
    /// texture's own type, a slice subrange of a 1D or 2D array or of a cube array's cubes,
    /// one slice of a 1D, 2D or 2D multisample array as a 1D, 2D or 2D multisample texture
    /// respectively, a 2D texture as a 2D array of its one slice, a cube's or a cube array's faces as a 2D texture (one face) or a
    /// 2D array (any faces), six of a cube array's faces as a cube, a cube as a cube array of
    /// one cube, and six slices of a square 2D array as a cube, or a multiple of six as a cube
    /// array, its image made cube-compatible where the device's format query takes the flag, each
    /// over any level subrange. A view of an `RGB10A8_2P_XR10` texture in that format takes
    /// the texture's alpha plane of its own levels and slices, including a surface's alpha plane.
    /// Where shaders read the view its element of set 2 is a view of that plane. A pass renders
    /// the plane's level beside the view, as it does for the texture. A texture's image
    /// lists the formats Metal views
    /// it as that the device holds in a viewed form of the image format's compatibility class: its
    /// sRGB sibling whatever its usage, and with `PixelFormatView` usage, or an empty usage
    /// (Metal's `MTLTextureUsageUnknown`, which the runtime takes as every usage), every
    /// uncompressed colour format of the same bytes a texel, or the signed or unsigned form of its
    /// BC4, BC5 or BC6H; such an image is mutable, with that format list. A view
    /// of another format takes the image's usage that its format's features hold: it has no
    /// storage element where the image has no storage usage, and renders where its format holds
    /// an attachment, else [`Gap::TextureFormat`] at the pass. `index` is given exactly where shaders reach the view, as
    /// [`Device::new_texture`] takes it; its usage, storage mode, sample count and swizzle are the
    /// texture's.
    ///
    /// Of a two-plane YCbCr texture ([`Buffer::new_ycbcr_texture`]), a view of its own type is in its
    /// own format or its sRGB twin, over both planes, and one as a 2D array of its slice reads the
    /// luma plane's codes alone, as Metal's does: `(Y, 0, 0, 1)`, and `(0, Y, 0, 1)` of an `RGB8_*`
    /// format.
    ///
    /// Of a texture buffer (`MTLTextureTypeTextureBuffer`, [`Buffer::new_texture`]), Metal makes a
    /// view as a texture buffer, its one level and slice, of its own pixel format or another of the
    /// same bytes a texel, whatever its usage, though its validation layer asks for
    /// `PixelFormatView` there (an Apple M3 Max, macOS 27.0.1, probe `texture_buffer_view_rules.m`
    /// in the conformance crate), and so does this: a second texture buffer over the same bytes, in
    /// the form the view's format takes (its own buffer view, or words where the device holds the
    /// format so), its own buffer view at `index`; nothing is
    /// copied, and its uses take the bytes' buffer in the encoders' hazard sets as the texture
    /// buffer's do. Apple documents no other cast of a texture buffer, and Metal ends the process at
    /// a 1D view of one, the other type that probe asks for.
    ///
    /// Err: [`Refusal::MemorylessView`] for a texture of `Memoryless` storage, of which Metal
    /// makes no view; [`Refusal::TextureViewRange`] for an empty range of levels or slices or one
    /// past the texture's, [`Refusal::TextureViewSlices`] for a slice count the view's type does not take,
    /// and [`Refusal::TextureViewFormat`] for a pixel format of other bytes a texel, and, but of a
    /// texture buffer, for another pixel format of a texture made with a usage that is not empty
    /// and lacks `PixelFormatView`, as Metal's validation stops them, but one
    /// held in the texture image's own Vulkan format, its component mapping alone another (an
    /// `A8Unorm` view of an `R8Unorm` texture), which Metal's validation stops and is made, as
    /// plain Metal makes it;
    /// [`Gap::TextureView`] for another kind Metal makes, naming it, and of a texture buffer
    /// [`TextureViewKind::TextureBuffer`] for one of another texture type;
    /// [`Gap::TwoPlaneUse`] of [`TwoPlaneGap::Swizzle`] for a view of `RGB10A8_2P_XR10` that
    /// shaders read through a swizzle other than each channel from itself, as the texture's own;
    /// [`Refusal::TextureIndex`], [`Refusal::IndicesNotGranted`] as [`Device::new_texture`];
    /// [`Error::Vulkan`] where a view cannot be made.
    pub fn new_texture_view(
        &self,
        pixel_format: PixelFormat,
        texture_type: TextureType,
        levels: Range<u32>,
        slices: Range<u32>,
        index: Option<u32>,
    ) -> Result<Texture, Error> {
        self.view(pixel_format, texture_type, levels, slices, None, index)
    }

    /// `newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:`: the view
    /// [`Texture::new_texture_view`] makes, its texels sampled and read through `swizzle`
    /// combined with this texture's own, as Metal combines them: each channel the view takes from
    /// red, green, blue or alpha is that channel of this texture as its own swizzle reads it. The
    /// view's descriptor holds `swizzle` as given, which is what Metal's `swizzle` answers of the
    /// view, and its resource ID the `TextureWord` of the combined one; a view made without a
    /// swizzle ([`Texture::new_texture_view`]) holds this texture's, and reads as it does. Metal
    /// takes the call whatever the texture's usage (a texture's own descriptor refuses a swizzle
    /// with shader-write usage), and so does this.
    ///
    /// Apple defines the swizzle for sampling and reading. The view's sampled element (`sample`,
    /// and `read` of an `access::read` texture) takes the combined swizzle. Its storage element
    /// and its attachment views map each channel to itself, as Vulkan requires of a storage image
    /// and of an attachment: a render pass and a shader's write store the texels unswizzled. A
    /// function that reads through the storage element, `access::read_write` at a slot, applies the
    /// swizzle itself, in a content lowered for the view; a function the runtime does not lower is
    /// [`Gap::SwizzledReadWrite`].
    ///
    /// A view of a texture buffer reads through `swizzle` in place of the texture buffer's own, as
    /// Metal's does (an Apple M3 Max and an M4: a view's swizzle replaces its parent's on every
    /// read, past the width included). A buffer view maps no swizzle, so the view is built for a
    /// swizzle that leaves the format's read unchanged at every texel: each channel from itself, or
    /// from a source that reads the same constant where the format lacks the channel (for
    /// `R32Sint`, red from red, green and blue each from zero, green or blue, alpha from one or
    /// alpha; for a format of four channels, the identity alone,
    /// `metal::format::swizzle_reads_unchanged`). Such a view reads as the texture buffer does
    /// through either element, so a slot reading through its storage element takes it.
    ///
    /// Err: as [`Texture::new_texture_view`]; [`Gap::TextureFormat`] for a swizzle source this
    /// crate does not know.
    pub fn new_texture_view_with_swizzle(
        &self,
        pixel_format: PixelFormat,
        texture_type: TextureType,
        levels: Range<u32>,
        slices: Range<u32>,
        swizzle: TextureSwizzleChannels,
        index: Option<u32>,
    ) -> Result<Texture, Error> {
        let swizzle = Some(swizzle);
        self.view(pixel_format, texture_type, levels, slices, swizzle, index)
    }

    /// No Metal counterpart: each of `views`, texture views ([`Texture::new_texture_view`]) of one
    /// or more images, made again as a view of `onto`, for a consumer that gives a surface another
    /// image: a new texture for each, in their order. Each is of its old view's pixel format, type
    /// and swizzle, over the levels and slices of `onto` that the old one has of its own image,
    /// with the extent `onto` has there, and takes the old one's index, and so its
    /// `gpuResourceID`, where the two images were made with one swizzle. A view of a view is one
    /// of the image under it, so the views come in any order, and one whose parent view was
    /// released already is taken too.
    ///
    /// All or none: where one is refused, no index is written, and every old view reads as it did.
    /// A view costs the image views and the one write of its index's elements that making it
    /// costs, and no copy.
    ///
    /// The old textures stay valid. A command buffer that uses one as an attachment, or in a blit
    /// or a resolve, holds it with its image and names both itself, so it reads and writes the old
    /// image to its end, whenever it was committed. One whose functions reach it, through a slot, an
    /// argument buffer or an indirect command, reads the index's element: it must have retired
    /// before the call, as before any other texture takes an index in use
    /// ([`Device::new_texture`]), and one still being recorded with an old view bound must have been
    /// committed and have retired. The runtime does not see what an argument buffer's handles
    /// reach, and does not check it. After the call an argument buffer that holds the ID reads
    /// `onto`; binding calls and `use_resource` take the new textures, as the old ones name the old
    /// image to the encoders' hazards.
    ///
    /// Err: [`Refusal::OtherDevice`] for a texture of another device than `onto`'s;
    /// [`Refusal::NotATextureView`] for one that is no view of another texture, as a texture
    /// buffer's is not; as [`Texture::new_texture_view`] of `onto`, [`Refusal::TextureViewRange`]
    /// for levels or slices past its among them.
    pub fn retarget_views(views: &[&Texture], onto: &Texture) -> Result<Vec<Texture>, Error> {
        let core = &onto.inner.core;
        let again = |view: &&Texture| {
            let inner = &view.inner;
            if !view.is_of(core) {
                return Err(Error::Refused(Refusal::OtherDevice));
            }
            let Some(of) = &inner.view else {
                return Err(Error::Refused(Refusal::NotATextureView));
            };
            let d = view.descriptor();
            let [level, layer] = of.base;
            let levels = level..level + d.mipmap_level_count;
            let slices = layer..layer + self::slices(d);
            onto.view_range(&levels, &slices)?;
            let index = inner.index.map(|(index, _)| index);
            let kind = (d.pixel_format, d.texture_type);
            onto.view_made(kind, levels, slices, (of.over, d.swizzle), index)
        };
        let made = (views.iter().map(again)).collect::<Result<Vec<_>, _>>()?;
        // What a placement needs that can fail, before the first: a view's index is granted.
        if made.iter().any(|view| view.at.elements.2.is_some()) {
            // SAFETY: the device is the set's.
            unsafe { core.arrays.plane_set_made(&core.device, &core.counters) }?;
        }
        (made.into_iter()).map(|view| view.place(core)).collect()
    }

    /// What a pass renders a two-plane RGB or converted texture through, where one may
    /// ([`Planes`]'s `floats`): its image of floats' element of set 1, the texture's second
    /// element, its chroma plane, and a converted texture's layout, range and matrix; `None` for
    /// any other texture. The image itself is made at the pass's begin
    /// ([`ycbcr_floats`](Self::ycbcr_floats)).
    pub(crate) fn ycbcr_target(&self) -> Option<(u32, Texture, Option<ConvertedPlanes>)> {
        let planes = self.inner.planes.as_ref()?;
        Some((
            planes.floats.as_ref()?.element,
            self.beside(&planes.plane),
            planes.converted,
        ))
    }

    /// A handle, with this one's device, of a texture its own holds: a surface's second plane or
    /// an image of floats, which are held without one ([`Planes`]).
    pub(crate) fn beside(&self, inner: &Arc<TextureInner>) -> Texture {
        Texture::again(inner, &self.device)
    }

    /// A handle of `inner`, a texture of `device`.
    pub(crate) fn again(inner: &Arc<TextureInner>, device: &Device) -> Texture {
        Texture {
            inner: Arc::clone(inner),
            device: device.clone(),
        }
    }

    /// Whether it is a 2D array of a two-plane YCbCr texture's slice, a view of its luma plane's
    /// codes alone ([`luma_codes`]).
    pub(crate) fn views_luma(&self) -> bool {
        (self.inner.view.as_ref()).is_some_and(|view| view.luma.is_some())
    }

    /// Of a two-plane YCbCr texture held as its planes ([`Buffer::new_ycbcr_texture`]), its chroma
    /// plane and the pairs of `size` texels at `at`: where the pairs start and how many they are.
    /// `None` for any other texture.
    ///
    /// Err: [`Gap::TextureBytes`] of [`TextureBytesCause::YCbCrPlanes`] for a region that covers a
    /// part of a pair's texels, and for a view of the luma plane alone
    /// ([`views_luma`](Self::views_luma)).
    pub(crate) fn chroma_place(
        &self,
        at: [u32; 3],
        size: [u32; 3],
    ) -> Result<Option<ChromaPlace>, Error> {
        if self.views_luma() {
            return Err(Error::Unsupported(Gap::TextureBytes {
                pixel_format: self.descriptor().pixel_format,
                cause: TextureBytesCause::YCbCrPlanes,
            }));
        }
        let Some(chroma) = (self.inner.surface_plane()).filter(|_| self.inner.held_as_planes())
        else {
            return Ok(None);
        };
        let d = &self.inner.descriptor;
        let Some(format) = formats::ycbcr_format(d.pixel_format) else {
            return Ok(None);
        };
        let (mut origin, mut pairs) = (at, size);
        let axes = [d.width, d.height].into_iter().enumerate();
        for (axis, extent) in axes.filter(|&(axis, _)| format.subsampling.halved()[axis]) {
            let ends = at[axis].saturating_add(size[axis]);
            if at[axis] % 2 != 0 || (ends % 2 != 0 && ends != extent) {
                return Err(Error::Unsupported(Gap::TextureBytes {
                    pixel_format: d.pixel_format,
                    cause: TextureBytesCause::YCbCrPlanes,
                }));
            }
            origin[axis] = at[axis] / 2;
            pairs[axis] = size[axis].div_ceil(2);
        }
        Ok(Some((self.beside(chroma), origin, pairs)))
    }

    /// The first of the run of set 1's level elements a converted texture's store writes its
    /// planes through (`metal2vulkan::pipeline::OwnKernel::YCbCrStore`,
    /// [`TextureInner::planes_run`]).
    ///
    /// Err: as [`TextureInner::planes_run`].
    pub(crate) fn ycbcr_store_run(&self) -> Result<u32, Error> {
        self.inner.planes_run().map(|run| run.first)
    }

    /// The image a pass takes its draws' stencil outputs in (`crate::stencil_values`), made on
    /// `device` at the first such draw into this texture, its stencil attachment, and kept with it:
    /// that of [`stencil_values`] for `extent` and `layers`, its slices and samples. A pass over
    /// another level or of other layers makes it anew, and the command buffers that used the one
    /// before keep that.
    ///
    /// Err: what [`Device::new_texture_for_views`] answers of the image.
    pub(crate) fn stencil_values(
        &self,
        device: &Device,
        extent: [u32; 2],
        layers: [u32; 2],
    ) -> Result<Texture, Error> {
        let d = stencil_values(extent, layers);
        let mut held = lock(&self.inner.stencil_values);
        let of = |d: &TextureDescriptor| (d.width, d.height, d.array_length, d.sample_count);
        if let Some(held) = (held.as_ref()).filter(|held| of(&held.descriptor) == of(&d)) {
            return Ok(self.beside(held));
        }
        let made = device.new_texture_for_views(&d)?;
        *held = Some(Arc::clone(&made.inner));
        Ok(made)
    }

    /// The image of floats a pass renders a two-plane RGB texture through, made on `device` at
    /// the first pass that renders the texture and kept for its life: an `RGBA16Float` texture of
    /// the runtime's of the texture's size, its 16-bit floats the pass's values as Metal's tile
    /// holds them (`metal::format::FormatEmulation::YCbCrRendered`), whose sampled view becomes
    /// the texture's second element, which the texture's placement left null or its view through
    /// the feedback loop; a two-plane RGB attachment is read through neither
    /// (`DrawKind::AttachmentRead`, `DrawKind::FetchedAttachment`).
    ///
    /// Err: [`Gap::YCbCrPlanes`] of [`YCbCrPlanesGap::RenderTarget`] for a texture without one
    /// ([`ycbcr_target`](Self::ycbcr_target) answers `None`), and where the image has no sampled
    /// view; what [`Device::new_texture_for_views`] answers of the image.
    pub(crate) fn ycbcr_floats(&self, device: &Device) -> Result<Texture, Error> {
        let d = &self.inner.descriptor;
        let gap = || {
            Error::Unsupported(Gap::YCbCrPlanes {
                pixel_format: d.pixel_format,
                cause: YCbCrPlanesGap::RenderTarget,
            })
        };
        let floats = (self.inner.planes.as_ref()).and_then(|p| p.floats.as_ref());
        let floats = floats.ok_or_else(gap)?;
        let made = floats.made.ensure(|| {
            let mut f = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::RGBA16Float,
                d.width,
                d.height,
            );
            f.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            f.storage_mode = StorageMode::Private;
            let texture = device.new_texture_for_views(&f)?;
            let image = texture.inner.imaged();
            let view = (image.sampled).ok_or_else(gap)?;
            let core = &self.inner.core;
            if let Some(at) = self.inner.index {
                // SAFETY: set 1 holds every index's second element; the view is of the image the
                // texture keeps until its index is vacated with its second element (its drop), at
                // home whenever work reads it there; the element is written where the texture still
                // owns the index.
                unsafe { (core.arrays).place_shadow(&core.device, at, (view, image.home)) };
            }
            core.counters.rise(Gauge::YCbCrFloatImages);
            core.counters
                .rise_by(Gauge::YCbCrFloatImageBytes, image.bytes);
            Ok(texture.inner)
        });
        made.map(|made| self.beside(made))
    }

    /// A texture of the runtime's own that the samples of `aspect` of a region of `width` by
    /// `height` texels of this multisample texture pass through (`crate::blit`'s sample copies): of
    /// this one's format, at its sample count, `rendered` by the runtime's own draw or read by its
    /// kernel. A colour's image is of this one's image's format and lists the unsigned integers of
    /// a texel's bytes, which the work views it as ([`Plan::passing`]).
    ///
    /// Err: as [`Device::new_texture_for_views`], [`Limit::TextureSamples`] among them where the
    /// device takes such an image at fewer samples.
    pub(crate) fn samples_between(
        &self,
        aspect: SampleAspect,
        [width, height, _]: [u32; 3],
        rendered: bool,
    ) -> Result<Texture, Error> {
        let ty = TextureType::Type2DMultisample;
        let pixel_format = self.inner.descriptor.pixel_format;
        let mut d = TextureDescriptor::new(ty, pixel_format, width, height);
        d.sample_count = self.inner.descriptor.sample_count;
        d.storage_mode = StorageMode::Private;
        d.usage = match rendered {
            true => TextureUsage::RENDER_TARGET,
            false => TextureUsage::SHADER_READ,
        };
        let source = match aspect {
            SampleAspect::Color(_) => Source::Passing(self.inner.imaged(), aspect, rendered),
            _ => Source::Plain,
        };
        self.device.texture(&d, Reach::Views, source, None)
    }

    /// A texture of the runtime's own that a copy of `slices` slices of `levels` levels from `first`
    /// on of this texture passes through, into one whose memory meets this one's (`crate::blit`):
    /// of this one's format, usage and sample count, its first level the size of this one's
    /// `first`, in Private memory of its own.
    ///
    /// Err: as [`Device::new_texture_for_views`].
    pub(crate) fn levels_between(
        &self,
        first: u32,
        levels: u32,
        slices: u32,
    ) -> Result<Texture, Error> {
        use TextureType as T;
        let mut d = self.inner.descriptor;
        [d.width, d.height, d.depth] = [d.width, d.height, d.depth].map(|e| (e >> first).max(1));
        d.texture_type = match (d.texture_type, slices) {
            (T::Type3D, _) => T::Type3D,
            (T::Type1D | T::Type1DArray, 1) => T::Type1D,
            (T::Type1D | T::Type1DArray, _) => T::Type1DArray,
            (T::Type2DMultisample | T::Type2DMultisampleArray, 1) => T::Type2DMultisample,
            (T::Type2DMultisample | T::Type2DMultisampleArray, _) => T::Type2DMultisampleArray,
            (_, 1) => T::Type2D,
            _ => T::Type2DArray,
        };
        d.array_length = slices;
        d.mipmap_level_count = levels;
        d.storage_mode = StorageMode::Private;
        // No shader reads it, and Metal makes no swizzled texture that shaders write.
        d.swizzle = TextureSwizzleChannels::DEFAULT;
        self.device.texture(&d, Reach::Views, Source::Plain, None)
    }

    /// Whether it is a 3D texture whose image takes no attachment usage, one made without
    /// `RenderTarget` usage: Metal resolves into its planes all the same.
    pub(crate) fn planes_unrendered(&self) -> bool {
        let renders = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        self.inner.descriptor.texture_type == TextureType::Type3D
            && !self.inner.imaged().usage.contains(renders)
    }

    /// What a pass resolves into in place of the `planes` depth planes from `plane` on of level
    /// `level` of this 3D texture: the layers of a texture of the runtime's own, of this one's
    /// format, and the copy into the planes.
    ///
    /// Err: [`Refusal::AttachmentPlace`] past the texture's levels or the level's depth; as
    /// [`Device::new_texture_for_views`].
    pub(crate) fn resolve_between(
        &self,
        level: u32,
        plane: u32,
        planes: u32,
    ) -> Result<(Attachment, ResolveCopy), Error> {
        let d = &self.inner.descriptor;
        let [width, height, depth] =
            [d.width, d.height, d.depth].map(|e| e.checked_shr(level).unwrap_or(0).max(1));
        if level >= d.mipmap_level_count || plane >= depth || depth - plane < planes {
            let slice = match level < d.mipmap_level_count && plane < depth {
                true => plane + planes - 1,
                false => plane,
            };
            return Err(Error::Refused(Refusal::AttachmentPlace { level, slice }));
        }
        let mut between =
            TextureDescriptor::new(TextureType::Type2DArray, d.pixel_format, width, height);
        between.array_length = planes;
        between.storage_mode = StorageMode::Private;
        between.usage = TextureUsage::RENDER_TARGET;
        let between = (self.device).texture(&between, Reach::Views, Source::Plain, None)?;
        let mut into = between.attachment_view(0, 0, None, planes)?;
        // Where each pass leaves it, for its copy (`pass::Resolve::from`).
        into.home = self.inner.core.home(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let image = self.inner.imaged();
        let copy = ResolvedPlanes {
            image: image.image,
            home: image.home,
            level: self.inner.base()[0] + level,
            plane,
            planes,
            texel: self.inner.texel_bytes(),
            between,
        };
        Ok((into, ResolveCopy::Planes(copy)))
    }

    /// The bytes of its image's memory.
    pub(crate) fn memory_bytes(&self) -> u64 {
        self.inner.imaged().bytes
    }

    /// Whether it still owns the index it was made at: its elements of set 1 and set 2 are its
    /// own, not those of a texture made at the index later.
    pub(crate) fn owns_index(&self) -> bool {
        (self.inner.index).is_some_and(|at| self.inner.core.arrays.owns_texture(at))
    }

    /// The view [`Texture::new_texture_view_with_swizzle`] makes, of `swizzle` where the call
    /// states one, else reading as this texture does ([`Texture::new_texture_view`]).
    fn view(
        &self,
        pixel_format: PixelFormat,
        texture_type: TextureType,
        levels: Range<u32>,
        slices: Range<u32>,
        swizzle: Option<TextureSwizzleChannels>,
        index: Option<u32>,
    ) -> Result<Texture, Error> {
        self.view_range(&levels, &slices)?;
        let inner = &self.inner;
        let luma = texture_type == TextureType::Type2DArray && luma_codes(pixel_format).is_some();
        if inner.held_as_planes()
            && !(luma && views_ycbcr(inner.descriptor.pixel_format, pixel_format))
        {
            return self.planes_view((pixel_format, texture_type), swizzle, index);
        }
        if let Body::Texels(_) = inner.body {
            return self.texel_view(pixel_format, texture_type, swizzle, index);
        }
        let own = (inner.view.as_ref()).map_or(TextureSwizzleChannels::DEFAULT, |view| view.over);
        // The view reads through its swizzle over this texture's, and its descriptor answers the
        // swizzle it was made with.
        let over = swizzle.map_or(own, |swizzle| combined(own, swizzle));
        let swizzles = (over, swizzle.unwrap_or(inner.descriptor.swizzle));
        let kind = (pixel_format, texture_type);
        (self.view_made(kind, levels, slices, swizzles, index)?).place(&inner.core)
    }

    /// The refusals of a view over `levels` and `slices` that its format and type do not decide.
    fn view_range(&self, levels: &Range<u32>, slices: &Range<u32>) -> Result<(), Error> {
        let p = &self.inner.descriptor;
        // Metal answers nil for every view of a memoryless texture.
        if p.storage_mode == StorageMode::Memoryless {
            return Err(Error::Refused(Refusal::MemorylessView));
        }
        let level_count = levels.end.saturating_sub(levels.start);
        let slice_count = slices.end.saturating_sub(slices.start);
        if level_count == 0
            || levels.end > p.mipmap_level_count
            || slice_count == 0
            || slices.end > self::slices(p)
        {
            return Err(Error::Refused(Refusal::TextureViewRange {
                level: levels.start,
                level_count,
                slice: slices.start,
                slice_count,
            }));
        }
        Ok(())
    }

    /// What a view of this texture's image of the pixel format and type `kind` places at `index`,
    /// and what makes the texture of it once it is placed: its image views are made, over `levels`
    /// and `slices` in range ([`view_range`](Self::view_range)). Of `swizzles`, the first is its
    /// chain of views' alone ([`View`]'s `over`), and the second what its descriptor answers.
    fn view_made(
        &self,
        (pixel_format, texture_type): (PixelFormat, TextureType),
        levels: Range<u32>,
        slices: Range<u32>,
        (over, swizzle): (TextureSwizzleChannels, TextureSwizzleChannels),
        index: Option<u32>,
    ) -> Result<MadeView<impl FnOnce(PlacedIndex) -> Texture + use<>>, Error> {
        use TextureType as T;
        let inner = &self.inner;
        let mut own = inner.descriptor;
        let mut pixel_format = pixel_format;
        let gap = |kind| Err(Error::Unsupported(Gap::TextureView { kind }));
        // Of a two-plane YCbCr texture's image, or a view of its luma plane's codes, Metal's view
        // is a 2D array of the slice, in the texture's own format or its sRGB twin, over the luma
        // plane alone ([`luma_codes`]); its views as itself are [`Self::planes_view`]'s.
        let answers = pixel_format;
        let planes = self.descriptor().pixel_format;
        let luma = (luma_codes(answers))
            .filter(|_| texture_type == T::Type2DArray && views_ycbcr(planes, answers));
        if let Some((codes, _)) = luma {
            (own.pixel_format, pixel_format) = (codes, codes);
        } else if formats::plane_formats(planes).is_some() {
            return Err(Error::Unsupported(Gap::YCbCrPlanes {
                pixel_format: planes,
                cause: YCbCrPlanesGap::View,
            }));
        }
        let p = &own;
        let (level_count, slice_count) = (levels.end - levels.start, slices.end - slices.start);
        if let Body::Texels(_) = inner.body {
            return gap(TextureViewKind::TextureBuffer);
        }
        // Metal casts no 4:2:2 texture to a view.
        if matches!(p.pixel_format, PixelFormat::GBGR422 | PixelFormat::BGRG422) {
            return Err(Error::Refused(Refusal::ChromaPairs {
                pixel_format: p.pixel_format,
                rule: ChromaPairsRule::View,
            }));
        }
        let refused = || {
            Err(Error::Refused(Refusal::TextureViewFormat {
                texture: p.pixel_format,
                view: pixel_format,
            }))
        };
        // Without `PixelFormatView` usage Metal's validation stops a view of any other format but
        // the sRGB sibling and a combined format's stencil, and plain Metal makes it of any format
        // the usage would view: such a view is made where its Vulkan format is the image's own.
        let flagged = p.usage.is_empty() || p.usage.contains(TextureUsage::PIXEL_FORMAT_VIEW);
        if !formats::views_with_usage(p.pixel_format, pixel_format) {
            return refused();
        }
        let own_format_only =
            !flagged && !formats::views_without_usage(p.pixel_format, pixel_format);
        let fits = match texture_type {
            T::Type1D | T::Type2D | T::Type2DMultisample => slice_count == 1,
            T::Cube => slice_count == 6,
            T::CubeArray => slice_count.is_multiple_of(6),
            _ => true,
        };
        if !fits {
            return Err(Error::Refused(Refusal::TextureViewSlices {
                texture_type,
                slice_count,
            }));
        }
        // A 1D, 2D or 2D multisample view of one array slice keeps the image dimension and selects
        // the layer in the subresource range.
        // Vulkan views a cube's or a cube array's image, which is cube-compatible, as a
        // 2D texture, a 2D array of its layers, a cube of six of them or a cube array of a multiple
        // of six (`imageCubeArray`, in the floor), and any 1D, 2D or 2D multisample image as an
        // array of one layer, with no query, so each is one form on every device.
        match (p.texture_type, texture_type) {
            (from, to) if from == to => {}
            (T::Type1DArray, T::Type1D) | (T::Type2DArray, T::Type2D) => {}
            (T::Type2DMultisampleArray, T::Type2DMultisample) => {}
            (T::Type1D, T::Type1DArray) | (T::Type2D, T::Type2DArray) => {}
            (T::Type2DMultisample, T::Type2DMultisampleArray) => {}
            (T::Cube | T::CubeArray, T::Type2D | T::Type2DArray | T::Cube | T::CubeArray) => {}
            (T::Type2DArray, T::Cube | T::CubeArray) if inner.imaged().cube => {}
            (T::Type2DArray, T::Cube | T::CubeArray) => return gap(TextureViewKind::CubeOfArray),
            _ => return gap(TextureViewKind::TextureType),
        }
        let mut d = *p;
        d.texture_type = texture_type;
        [d.width, d.height, d.depth] =
            [p.width, p.height, p.depth].map(|extent| (extent >> levels.start).max(1));
        d.mipmap_level_count = level_count;
        d.array_length = match texture_type {
            T::Cube | T::CubeArray => slice_count / 6,
            _ => slice_count,
        };
        d.pixel_format = pixel_format;
        let parent = match luma {
            Some((_, reads)) => reads,
            None => inner.root().descriptor.swizzle,
        };
        let reads = combined(parent, over);
        d.swizzle = reads;
        // A view takes its descriptor's checks but the swizzle's with its usage, which Metal
        // makes of a texture's own descriptor alone.
        let (shape, usage) = checked(&d)?;
        let mut plan = view_form(&inner.core, &d, usage)?;
        plan.count_levels(&d);
        // A view of a format with a second plane, or of a texture holding one, that shaders read
        // or a pass renders: in the texture's own format, over a second plane the texture holds
        // (its image's, or a surface's alpha plane), it takes that plane of its own levels and
        // slices (its element of set 2 below, and a pass's plane attachment: the image's plane
        // through `TextureObject::plane_attachment`, a surface's through
        // `TextureInner::alpha_plane`) and reads it as the texture does (`plane_read`); in another,
        // it would read one plane of the two, which the runtime does not make.
        let reaches = plan.read || plan.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
        let second = formats::second_plane(pixel_format).is_some();
        let image = inner.imaged();
        let alpha = image
            .plane
            .as_ref()
            .or_else(|| inner.alpha_plane().map(|plane| plane.imaged()));
        let own_plane = second && pixel_format == p.pixel_format && alpha.is_some();
        if (second || alpha.is_some()) && reaches && !own_plane {
            return gap(TextureViewKind::SecondPlane);
        }
        plane_read(&d, &plan)?;
        // The texture's own format, which its image is of but where it renders through its word
        // (`Plan::image_format`).
        let root = inner.root();
        if own_format_only && plan.format != root.format {
            return refused();
        }
        // Another format is built where the image lists it; its views take the image's usage
        // that the format's features hold, as do the image format's own views where the texture
        // viewed restricts its views (`Plan`'s `extended`).
        let views_usage = match plan.format == image.format {
            true => (inner.views_usage).map(|_| image.usage & plan.supported),
            false if image.view_formats.contains(&plan.format) => {
                Some(image.usage & plan.supported)
            }
            false if image.surface() => return gap(TextureViewKind::SurfacePixelFormat),
            false => return gap(TextureViewKind::PixelFormat),
        };
        // The view renders through its word where the image is of the word's format or lists it,
        // with the attachment usage (`Plan`'s `attachment_word`); else a pass's attachment of it is
        // the format's gap, as on a device without the word.
        // So is it of a view that is no render target (`Plan::passed_word`).
        let word = (plan.attachment_word).or_else(|| plan.passed_word(&inner.core, &d));
        let attachment_word = word.filter(|word| {
            let format: vk::Format = word.word_format().into();
            image.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                && (image.format == format || image.view_formats.contains(&format))
        });
        let usable = views_usage.unwrap_or(image.usage);
        let stores = plan.storage;
        plan.storage &= usable.contains(vk::ImageUsageFlags::STORAGE);
        // A format the device stores that the image lists, but holds no storage usage for: the
        // device did not make it extended for its views (`Plan`'s `extended`). A surface plane's
        // image is made by its own rule.
        let unextended = stores
            && !plan.storage
            && image.view_formats.contains(&plan.format)
            && !image.surface();
        // Whether this view needs the parent image extended for storage in its own format.
        let extended = plan.storage && (image.storage.is_none() || root.alias.is_some());
        // How a function reads the view as storage, where its own format is not read so without a
        // format (`Plan`'s `read_form`).
        let read = usage.contains(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE);
        let read_form = (read && plan.storage)
            .then(|| read_form(inner.core.translator.profile(), d.pixel_format, &plan))
            .flatten()
            .filter(|form| {
                let format = form.format;
                format == image.format || image.view_formats.contains(&format)
            });
        // A view whose own format the device does not store is written through a view of its
        // format's storage alias, where the image is of the alias's format or lists it and takes
        // the storage usage (`Plan`'s `alias`).
        let profile = inner.core.translator.profile();
        let written = usage.contains(TextureUsage::SHADER_WRITE) && !multisampled(d.texture_type);
        let alias = (written && !stores)
            .then(|| storage_alias(profile, d.pixel_format, plan.format))
            .flatten()
            .filter(|alias| {
                alias.format == image.format || image.view_formats.contains(&alias.format)
            })
            .filter(|_| image.usage.contains(vk::ImageUsageFlags::STORAGE));
        if usable.contains(vk::ImageUsageFlags::STORAGE) && plan.padded_storage(profile, alias) {
            plan.storage = true;
        }
        if !usable.contains(vk::ImageUsageFlags::SAMPLED) {
            plan.sampled = None;
        }
        if reached(d.pixel_format, usage) != index.is_some() {
            return Err(Error::Refused(Refusal::TextureIndex { index }));
        }
        let core = &inner.core;
        let [level, layer] = inner.base();
        let base = [level + levels.start, layer + slices.start];
        let range = |aspect_mask| vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: base[0],
            level_count,
            base_array_layer: base[1],
            layer_count: shape.layers,
        };
        let (made_usage, image) = (image.usage, image.image);
        let make = |(components, aspect, role): (_, _, vk::ImageUsageFlags)| {
            let stored = role == vk::ImageUsageFlags::STORAGE;
            let view_type = match stored {
                true => storage_view_type(shape.view_type),
                false => shape.view_type,
            };
            let own = views_usage.map(|usage| usage & role);
            let (format, usage) = match stored {
                true => (plan.format, own),
                false => (plan.format, sampled_view_usage(made_usage, own, components)),
            };
            // SAFETY: the image is bound, lists the view's format, has the view's usage, and holds
            // the range: the texture's levels and layers hold the view's.
            unsafe {
                image_view(
                    core,
                    image,
                    view_type,
                    format,
                    components,
                    range(aspect),
                    usage,
                )
            }
        };
        let sampled_role =
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        let sampled = (plan.sampled)
            .filter(|_| made_usage.contains(vk::ImageUsageFlags::SAMPLED))
            .map(|(components, aspect)| (components.into(), aspect, sampled_role));
        let storage = plan.storage.then_some((
            vk::ComponentMapping::default(),
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::STORAGE,
        ));
        // Where shaders read it over a second plane, its usage asking for it or not, its element
        // of set 2: a view of the plane of its levels and slices, through the plane's own mapping,
        // as the texture's element is.
        let planes = alpha.filter(|_| own_plane && (plan.read || root.unasked.is_some()));
        let plane = planes.zip(plan.second_of(&d).and_then(|second| second.sampled));
        let plane_view = |(plane, (components, aspect)): (&Arc<Image>, (ComponentMapping, _))| {
            let components = components.into();
            let usage = sampled_view_usage(plane.usage, None, components);
            // SAFETY: the plane is bound, of its format, with the sampled usage where shaders read
            // the texture, and holds the texture's levels and layers, the view's among them.
            let view = unsafe {
                image_view(
                    core,
                    plane.image,
                    shape.view_type,
                    plane.format,
                    components,
                    range(aspect),
                    usage,
                )
            };
            view.map(|view| (view, plane.home))
        };
        let mut views = Views {
            core: Arc::clone(core),
            sampled: None,
            storage: None,
            plane: None,
        };
        let mut plane_element = None;
        let mut made = || {
            views.sampled = sampled.map(make).transpose()?;
            views.storage = storage.map(make).transpose()?;
            plane_element = plane.map(plane_view).transpose()?;
            views.plane = plane_element.map(|(view, _)| view);
            Ok::<_, Error>(())
        };
        let made = made();
        // The textures gauge counts the view from here; the reaper's free of its views lowers it.
        core.counters.rise(Gauge::Textures);
        let (sampled, storage) = (views.sampled, views.storage);
        // A failed view's image views go to the reaper as `views` drops, and so do they where the
        // view is refused its index.
        made?;
        let image = inner.imaged();
        let shadow = ShadowView::of(image, &plan, index, shape.view_type, range);
        // Its image is an encoder's to move where its parent's is.
        let unasked = (sampled.and(root.unasked))
            .and_then(|_| self::unasked(&plan, &d, image.home, (true, plane_element.is_some())));
        let element = match plan.read {
            true => sampled.map(|view| (view, image.home)),
            false => sampled.zip(unasked),
        };
        let at = ViewElements {
            index,
            elements: (element, storage, plane_element),
            looped: sampled.filter(|_| image.looped()),
        };
        let parent = match &inner.view {
            Some(view) => Arc::clone(&view.parent),
            None => Arc::clone(&self.inner),
        };
        // A view names its parent's bytes: a texture over a buffer's, of one level and slice.
        let named = (inner.named.as_ref()).map(Named::again);
        let fed = inner.fed.clone();
        let clear_converted = formats::clear_converted(d.pixel_format);
        let (core, image) = (Arc::clone(core), Arc::clone(image));
        let (id, heap, place) = (inner.id, inner.heap.clone(), inner.place.clone());
        let device = self.device.clone();
        let program = Arc::clone(device.program());
        let finish = move |index: PlacedIndex| {
            // It counts live while it lives where its second plane is its element of set 2
            // ([`Lives::TwoPlane`]), as a texture's own does.
            let two_plane = index.is_some() && plane_element.is_some();
            if two_plane && unasked.is_none() {
                program.rise(&core.counters, Lives::TwoPlane);
            }
            let mut view = TextureInner {
                kept_by: crate::kept::KeptBy::default(),
                core,
                program,
                descriptor: TextureDescriptor { swizzle, ..d },
                body: Body::Image(image),
                format: plan.format,
                storage_reads: plan.storage_reads,
                alias,
                read_form,
                views_usage,
                attachment_word,
                unit: plan.unit,
                index,
                word: plan.word,
                id,
                heap,
                place,
                named,
                fed,
                view: Some(View {
                    parent,
                    base,
                    reads,
                    over,
                    views,
                    unextended,
                    extended,
                    luma: luma.map(|_| {
                        Box::new(TextureDescriptor {
                            pixel_format: answers,
                            swizzle,
                            ..d
                        })
                    }),
                }),
                emulation: plan.emulation,
                unasked,
                declared: AtomicBool::new(false),
                lent: Mutex::default(),
                attachments: AttachmentViews::default(),
                shadow,
                levels: Made::default(),
                words: Made::default(),
                read_levels: Made::default(),
                two_plane,
                clear_converted,
                plain: false,
                plain_over: false,
                planes: None,
                rows: None,
                transient_fetch: None,
                stencil_values: Mutex::default(),
                stencil: Made::default(),
                units: PlacedView::default(),
                resolved: PlacedView::default(),
                parts: PartFetches::new(plan.natural.into()),
            };
            (view.plain, view.plain_over) = view.reads_plain();
            view.note_extended();
            Texture {
                inner: Arc::new(view),
                device,
            }
        };
        Ok(MadeView { at, finish })
    }

    /// The view [`Texture::view`] makes of a two-plane YCbCr texture held as its planes, its one
    /// level and slice in range: of its own type and in its own format or its sRGB twin
    /// ([`views_ycbcr`]), over the same planes, whose own views are the elements of its index too,
    /// and with the word of its format and the surface's range and matrix, so that the functions
    /// lowered for a texture of that format read it alike; nothing is copied. It has no image of
    /// floats: a pass into it is refused at its start ([`YCbCrPlanesGap::RenderTarget`]).
    ///
    /// Err: [`Refusal::TextureViewFormat`] for any other pixel format, which Metal views it in
    /// under no usage; [`Gap::YCbCrPlanes`] of [`YCbCrPlanesGap::View`] for another texture type,
    /// which Metal makes views of, and of [`YCbCrPlanesGap::Swizzle`] for a swizzle other than each
    /// channel's own; [`Refusal::TextureIndex`]; what placing it at `index` answers.
    fn planes_view(
        &self,
        (pixel_format, texture_type): (PixelFormat, TextureType),
        swizzle: Option<TextureSwizzleChannels>,
        index: Option<u32>,
    ) -> Result<Texture, Error> {
        let inner = &self.inner;
        let d = inner.descriptor;
        if !views_ycbcr(d.pixel_format, pixel_format) {
            return Err(Error::Refused(Refusal::TextureViewFormat {
                texture: d.pixel_format,
                view: pixel_format,
            }));
        }
        let gap = |cause| {
            Err(Error::Unsupported(Gap::YCbCrPlanes {
                pixel_format: d.pixel_format,
                cause,
            }))
        };
        if swizzle.is_some_and(|swizzle| swizzle != TextureSwizzleChannels::DEFAULT) {
            return gap(YCbCrPlanesGap::Swizzle);
        }
        let chroma = (inner.surface_plane()).filter(|_| texture_type == d.texture_type);
        let conversion = TextureWord(inner.word).ycbcr_conversion().ok().flatten();
        let word = conversion.and_then(|(range, matrix)| {
            TextureWord::of_ycbcr(pixel_format, d.swizzle, range, matrix)
        });
        let (Some(chroma), Some(word)) = (chroma, word) else {
            return gap(YCbCrPlanesGap::View);
        };
        if reached(d.pixel_format, usage_taken(&d)) != index.is_some() {
            return Err(Error::Refused(Refusal::TextureIndex { index }));
        }
        let core = Arc::clone(&inner.core);
        let element = |image: &Arc<Image>| image.sampled.map(|view| (view, image.home));
        let image = inner.imaged();
        let at = ViewElements {
            index,
            elements: (element(image), None, element(chroma.imaged())),
            looped: image.sampled.filter(|_| image.looped()),
        };
        let index = at.place(&core)?;
        // The textures gauge counts the view from here; the reaper's free of its views, of which
        // it has none of its own, lowers it.
        core.counters.rise(Gauge::Textures);
        let two_plane = index.is_some();
        let program = Arc::clone(self.device.program());
        if two_plane && inner.unasked.is_none() {
            program.rise(&core.counters, Lives::TwoPlane);
        }
        let view = View {
            parent: (inner.view.as_ref())
                .map_or_else(|| Arc::clone(inner), |view| Arc::clone(&view.parent)),
            base: inner.base(),
            reads: TextureSwizzleChannels::DEFAULT,
            over: TextureSwizzleChannels::DEFAULT,
            views: Views {
                core: Arc::clone(&core),
                sampled: None,
                storage: None,
                plane: None,
            },
            unextended: false,
            extended: false,
            luma: None,
        };
        let mut made = TextureInner {
            kept_by: crate::kept::KeptBy::default(),
            program,
            descriptor: TextureDescriptor { pixel_format, ..d },
            body: Body::Image(Arc::clone(image)),
            format: inner.format,
            storage_reads: inner.storage_reads,
            // A function's write of a 4:4:4 one stores into the same planes, by the view's format.
            alias: inner.alias.and_then(|alias| alias.of_planes(pixel_format)),
            read_form: None,
            views_usage: inner.views_usage,
            attachment_word: None,
            unit: inner.unit,
            index,
            word: word.0,
            id: inner.id,
            heap: inner.heap.clone(),
            place: inner.place.clone(),
            named: (inner.named.as_ref()).map(Named::again),
            fed: inner.fed.clone(),
            view: Some(view),
            emulation: inner.emulation,
            unasked: inner.unasked,
            declared: AtomicBool::new(false),
            lent: Mutex::default(),
            attachments: AttachmentViews::default(),
            shadow: None,
            levels: Made::default(),
            words: Made::default(),
            read_levels: Made::default(),
            two_plane,
            clear_converted: inner.clear_converted,
            plain: false,
            plain_over: false,
            planes: None,
            rows: None,
            transient_fetch: None,
            stencil_values: Mutex::default(),
            stencil: Made::default(),
            units: PlacedView::default(),
            resolved: PlacedView::default(),
            parts: PartFetches::new(vk::ComponentMapping::default()),
            core,
        };
        (made.plain, made.plain_over) = made.reads_plain();
        made.note_extended();
        Ok(Texture {
            inner: Arc::new(made),
            device: self.device.clone(),
        })
    }

    /// The view [`Texture::view`] makes of a texture buffer, its one level and slice in range: a
    /// texture buffer of `pixel_format`, read through `swizzle` where the call states one, else
    /// through this one's, at `index`. It is a second texture buffer over the same bytes, in the
    /// form its own format takes (its buffer view or words, `metal::format::texel_buffer_form`),
    /// keeping their buffer as this one does: a buffer view, an index and an id of its own, its
    /// usage and storage mode this one's; nothing is copied.
    ///
    /// Err: [`Refusal::TextureViewFormat`] for a pixel format Metal views it in under no usage;
    /// [`Gap::TextureView`] of [`TextureViewKind::TextureBuffer`] for another texture type;
    /// as [`Buffer::new_texture`] of its descriptor, but for the swizzle's
    /// refusal with writes, which Metal makes of a texture's own descriptor alone.
    fn texel_view(
        &self,
        pixel_format: PixelFormat,
        texture_type: TextureType,
        swizzle: Option<TextureSwizzleChannels>,
        index: Option<u32>,
    ) -> Result<Texture, Error> {
        let inner = &self.inner;
        let p = &inner.descriptor;
        if !formats::views_with_usage(p.pixel_format, pixel_format) {
            return Err(Error::Refused(Refusal::TextureViewFormat {
                texture: p.pixel_format,
                view: pixel_format,
            }));
        }
        let buffer = texture_type == TextureType::TextureBuffer;
        let Some(named) = inner.named.as_ref().filter(|_| buffer) else {
            return Err(Error::Unsupported(Gap::TextureView {
                kind: TextureViewKind::TextureBuffer,
            }));
        };
        let swizzle = swizzle.unwrap_or(p.swizzle);
        let d = TextureDescriptor {
            pixel_format,
            swizzle,
            ..*p
        };
        let place = named.place;
        let bytes = Buffer::of(Arc::clone(&named.buffer), self.device.clone());
        let at = (place.offset, place.bytes_per_row);
        let heaps = inner.heap.is_some();
        let usage = usage_taken(p);
        (self.device).texel_texture(&d, usage, Reach::Index(index), &bytes, at, heaps)
    }

    /// No Metal counterpart: the runtime's part of `CAMetalLayer`'s `nextDrawable`, for a
    /// drawable's texture ([`Device::new_drawable_texture`]) whose swapchain image the consumer has
    /// acquired with a fence. The image moves to its home layout in the upload of the next commit,
    /// ahead of every command buffer committed after the call: from the present layout where a
    /// command buffer presented it, which keeps its texels as Vulkan keeps a presented image's,
    /// else from undefined. The texture is used from here until the commit of the command buffer
    /// that presents it
    /// ([`CommandBuffer::present_drawable`](crate::CommandBuffer::present_drawable)). Encoders may
    /// be recorded into it before the call, as they name only its home layout; a command buffer
    /// that uses it is committed after the call.
    ///
    /// The consumer acquires with a fence and waits for it before the call: the move waits on no
    /// semaphore, so the presentation engine's reads of the image are to be done. Where the
    /// consumer acquires with a binary semaphore instead of waiting on the CPU, use
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable).
    ///
    /// Err: [`Refusal::NotDrawable`] for a texture not over a swapchain's image;
    /// [`Refusal::DrawableAcquired`] for a drawable acquired and not presented since;
    /// [`Error::Quiesced`]; [`Error::Vulkan`] where the upload cannot be begun.
    ///
    /// # Safety
    ///
    /// The consumer acquired the image (`vkAcquireNextImageKHR`) since its texture was made or last
    /// presented, and waited for the acquire's fence before calling. Between that making or present
    /// and this call, no command buffer that uses the texture is committed and no CPU copy of it is
    /// made ([`Texture::replace_region`], [`Texture::get_bytes`]). The swapchain is not destroyed
    /// until every command buffer that uses or presents the texture, each present of its image, and
    /// a command buffer with commands committed after this call (carrying the queued move home)
    /// have completed. These are Vulkan's rules on a swapchain's image, which the runtime cannot
    /// check.
    pub unsafe fn drawable_acquired(&self) -> Result<(), Error> {
        let (from_present, generation) = self.turn_acquire()?;
        let core = &self.inner.core;
        core.work
            .home(core, self.inner.imaged())
            .inspect_err(|_| self.unacquire(from_present, generation))
    }

    /// Advances a drawable's turn from `New` or `Engine` to `Acquired`, returning whether it came
    /// from a committed present (`from_present`) and the acquisition generation.
    ///
    /// Err: [`Refusal::NotDrawable`]; [`Refusal::DrawableAcquired`].
    pub(crate) fn turn_acquire(&self) -> Result<(bool, u64), Error> {
        let drawable = self
            .inner
            .drawable()
            .ok_or(Error::Refused(Refusal::NotDrawable))?;
        let mut state = lock(&drawable.turn);
        let from_present = match state.turn {
            Turn::New => false,
            Turn::Engine => true,
            Turn::Acquired | Turn::Presenting => {
                return Err(Error::Refused(Refusal::DrawableAcquired));
            }
        };
        // Before the move is owed: the submit thread reads it as it records the move.
        drawable.from_present.store(from_present, Ordering::Relaxed);
        state.generation = state.generation.wrapping_add(1);
        state.turn = Turn::Acquired;
        Ok((from_present, state.generation))
    }

    /// Restores a drawable's turn to `Engine` (`from_present`) or `New` after an uncommitted
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) or a failed
    /// upload enqueue, if `generation` still matches the live acquisition turn.
    pub(crate) fn unacquire(&self, from_present: bool, generation: u64) {
        let prev = match from_present {
            true => Turn::Engine,
            false => Turn::New,
        };
        if let Some(drawable) = self.inner.drawable() {
            let mut state = lock(&drawable.turn);
            if state.generation == generation
                && matches!(state.turn, Turn::Acquired | Turn::Presenting)
            {
                state.turn = prev;
                state.generation = state.generation.wrapping_add(1);
            }
        }
    }

    /// The move of a drawable's whole image from `UNDEFINED` (first acquire) or `PRESENT_SRC_KHR`
    /// (after a committed present) to its home layout, chained to the segment's
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) binary
    /// semaphore wait at `COLOR_ATTACHMENT_OUTPUT | TRANSFER`.
    pub(crate) fn acquire_barrier(&self, from_present: bool) -> vk::ImageMemoryBarrier2<'static> {
        let image = self.inner.imaged();
        let old = match from_present {
            true => vk::ImageLayout::PRESENT_SRC_KHR,
            false => vk::ImageLayout::UNDEFINED,
        };
        moved(image.image, whole(image.aspects), old, image.home)
            .src_stage_mask(
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
    }

    /// `gpuResourceID`: its index and the translator's `TextureWord` of its pixel format and
    /// swizzle. The index is 0 for a texture made without one: a texture no shader reaches, and
    /// one shaders reach through its views alone ([`Device::new_texture_for_views`]), where Metal
    /// gives every texture an index of its own. A shader that reads an ID of index 0, from an
    /// argument buffer or any bytes it reads as an ID, reads element 0 of set 1's texture arrays,
    /// the null descriptor, as Metal's nil texture: zeros, sizes of 0, and writes dropped. A bind
    /// of a texture reached through its views alone to a function's texture slot is refused
    /// ([`Refusal::TextureWithoutIndex`]); a texture no shader reaches binds, and a dispatch or
    /// draw whose function uses its slot is [`Refusal::TextureUsageAtSlot`]; nothing refuses its
    /// ID written into bytes, whose read answers zeros, as does one of a texture made without
    /// `ShaderRead` usage but a colour render target of one sample.
    pub fn gpu_resource_id(&self) -> ResourceId {
        TextureObject::gpu_resource_id(self)
    }

    /// `textureType`, `pixelFormat`, `width` and the rest, as made. A view's `usage` is its base
    /// texture's, which is what the view may be used with, where Metal's `usage` answers only
    /// `ShaderRead` and `PixelFormatView` of a base of those, `ShaderWrite` and `RenderTarget`,
    /// for a view made with a swizzle other than the identity and for every view of such a view.
    pub fn descriptor(&self) -> &TextureDescriptor {
        (self.inner.view.as_ref())
            .and_then(|view| view.luma.as_deref())
            .unwrap_or(&self.inner.descriptor)
    }

    /// Whether the device converts a render pass's clear of its pixel format, a view's own, as
    /// decided at its making (`TextureInner::clear_converted`).
    pub(crate) fn clear_converted(&self) -> bool {
        self.inner.clear_converted
    }

    /// No Metal counterpart: the static note of a read, sample or gather of its texels, where its
    /// own pixel format is block-compressed ([`PrecisionNote::CompressedTexelDecode`]: a texel is
    /// the device's decode of its blocks, where Metal interpolates with 6-bit weights), or is
    /// `GBGR422` or `BGRG422` ([`PrecisionNote::BicubicFilterArithmetic`]: a linear or bicubic
    /// sample filters the texels the function lowered for the texture decodes from its bytes, in
    /// the shader's arithmetic, where Metal's sampler filters them; reads, nearest samples and
    /// gathers are Metal's decode exactly), or is `R10Unorm_X6` or `RG10Unorm_X12` (the same note:
    /// a linear sample filters the texels the function decodes from the image's words, in the
    /// shader's arithmetic), or is a two-plane YCbCr format held as its planes
    /// ([`Buffer::new_ycbcr_texture`], [`PrecisionNote::PlaneSampleConversion`]: a linear sample
    /// is the device's sample of each plane, converted; reads and nearest samples are Metal's
    /// texels exactly); `None` for any
    /// other format. Decided by the pixel format alone, on every device: a view answers by its own
    /// format, and its blocks' bytes, copies and sizes are Metal's either way. A render pass's
    /// clear of the texture carries its own note
    /// ([`RenderPassDescriptor::precision_notes`](crate::RenderPassDescriptor::precision_notes)).
    pub fn precision_note(&self) -> Option<PrecisionNote> {
        let pixel_format = self.inner.descriptor.pixel_format;
        if matches!(pixel_format, PixelFormat::GBGR422 | PixelFormat::BGRG422)
            || padded_plane(pixel_format).is_some()
        {
            return Some(PrecisionNote::BicubicFilterArithmetic);
        }
        if metal2vulkan::metal::format::plane_formats(pixel_format).is_some() {
            return Some(PrecisionNote::PlaneSampleConversion);
        }
        let compressed = formats::block_extent(pixel_format).is_some();
        compressed.then_some(PrecisionNote::CompressedTexelDecode)
    }

    /// No Metal counterpart: the static note of an upload into a 32-bit float depth
    /// (`Depth32Float`, or the depth of `Depth32Float_Stencil8`) by [`Texture::replace_region`]
    /// or a blit's copy from a buffer
    /// ([`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer)),
    /// and of an import of its contents ([`Texture::import_contents`]):
    /// the device's copy into the depth aspect, which Vulkan defines for a value within `[0, 1]`
    /// alone (`VUID-vkCmdCopyBufferToImage-pRegions-07931`), where Metal keeps every `float`. The
    /// runtime enables no `VK_EXT_depth_range_unrestricted` and reads no uploaded value, so on
    /// every device a texel uploaded outside `[0, 1]` is the device's, and a denormal or `-0.0`
    /// may be stored as `+0.0` (docs/PRECISION-NOTES.md names what the devices measured keep). A
    /// copy or an import into a multisample texture writes a fragment's depth in the copy's place,
    /// with the same bounds.
    pub const FLOAT_DEPTH_UPLOAD_NOTE: PrecisionNote = PrecisionNote::RestrictedDepthUpload;

    /// No Metal counterpart: the static note of a blit's copy from a buffer into the 16-bit
    /// depth of a multisample texture
    /// ([`BlitCommandEncoder::copy_from_buffer_with_options`](crate::BlitCommandEncoder::copy_from_buffer_with_options)),
    /// which the runtime's own draw writes as `FragDepth`, `(c + 1/4) / 65535` for the code `c`
    /// (1 for 65535): the device converts it to a code, which Vulkan lets be either of the two
    /// codes nearest it. A device that rounds to nearest, as Vulkan says implementations should,
    /// or toward zero stores `c`, Metal's code; one that rounds up would store `c + 1`
    /// (docs/PRECISION-NOTES.md names the devices measured). It is the note of a multisample 16-bit
    /// or 24-bit depth's contents saved and restored too ([`Texture::import_contents`]).
    pub const SAMPLE_DEPTH_COPY_NOTE: PrecisionNote = PrecisionNote::RoundedSampleDepthCopy;

    /// `replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:`: the bytes of
    /// `region` of `level` and `slice` (a 3D texture's slice is 0), rows `bytes_per_row` and
    /// images `bytes_per_image` apart in `bytes`, a compressed format's rows being rows of
    /// blocks; its region may be whole blocks ending inside the level's last block past the
    /// level's edge (the one 4 x 4 block of a level of 4 x 2 texels), which plain Metal copies
    /// whole. The call reads `bytes` in place, each byte of the region's rows once, by raw
    /// copies ([`HostBytes`]): the CPU copies them once, at the call, as Metal's does. The bytes go
    /// to the device's staging regions before the call returns, a copy past 4 MiB in bands of
    /// whole rows of at most 4 MiB, each recorded once written, so the GPU copies earlier bands
    /// while the CPU writes later ones. The upload copies them into the image ahead of every
    /// command buffer committed after the call, so the call is ordered as Metal's CPU write is.
    /// Where the regions made have no room for a band, the call makes a further region of 16 MiB
    /// on its thread, while fewer than four are made; with four, it first waits for the oldest
    /// copy in one to complete. Counted in [`Metrics::bytes_copied`]. An empty region copies
    /// nothing.
    ///
    /// A heap texture ([`Device::new_heap_texture`]) whose bytes another resource of its heap
    /// wrote since its last write moves from undefined ahead of the copy, counted in
    /// [`Metrics::heap_moves`], so its next write keeps the texels the call wrote; the heap's
    /// other textures over its bytes move before their next writes. A call while a command buffer
    /// committed before it, and not yet completed, reads or writes the texture's bytes, or writes
    /// another resource's over them, is the program's race, as Metal's makes it: the upload may run
    /// ahead of that command buffer, and the texture's next write may move it.
    ///
    /// A texture over a buffer ([`Buffer::new_texture`]) takes them in the buffer, which is its
    /// image's memory; nothing is staged, copied or counted. A tiled texture
    /// ([`Buffer::new_tiled_texture`]) takes them in its buffer too, and the first use committed
    /// after the call takes the whole buffer again, as after [`Texture::did_modify_data`]. A plane of
    /// an exported surface in the copy form ([`SurfaceForm::Copy`](crate::SurfaceForm::Copy)) takes
    /// them in the surface's block, from the staging regions. Into a 32-bit float depth it carries
    /// [`Texture::FLOAT_DEPTH_UPLOAD_NOTE`].
    ///
    /// Of a multisample texture a row is the samples of each of its texels, one after another, as a
    /// blit's copy lays them out
    /// ([`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer)): the
    /// call is that copy, in a command buffer of its own that it waits for, with its notes and
    /// refusals.
    ///
    /// Err: [`Refusal::TextureBytesPrivate`]; [`Refusal::TextureRegion`] for a level, slice or
    /// region outside the texture or off its format's block grid;
    /// [`Refusal::TextureBytesLayout`]; [`Refusal::TiledTextureSource`] for the first level of a
    /// tiled texture made with its bytes to come ([`Device::new_tiled_texture`]);
    /// [`Gap::TextureBytes`]; [`Limit::MemoryAllocations`] where
    /// a staging region's memory would take the device past its count; [`Error::Vulkan`] where
    /// it cannot be made, and with `VK_ERROR_DEVICE_LOST` where the device is lost while the call
    /// waits; [`Error::Quiesced`]; over a Managed buffer, what [`Buffer::did_modify_range`]
    /// returns. A call that fails after its first band leaves the bands before it written.
    ///
    /// [`Metrics::bytes_copied`]: crate::Metrics::bytes_copied
    /// [`Metrics::heap_moves`]: crate::Metrics::heap_moves
    pub fn replace_region(
        &self,
        region: Region,
        level: u32,
        slice: u32,
        bytes: HostBytes<'_>,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> Result<(), Error> {
        let inner = &self.inner;
        if inner.descriptor.sample_count > 1 {
            let (origin, strides) = (region.origin, [bytes_per_row, bytes_per_image]);
            let at = TexturePlace {
                slice,
                level,
                origin,
            };
            return self.replace_samples(&self.device, (region, at), bytes, strides);
        }
        let len = bytes.len() as u64;
        let Some(copy) = inner.copy(region, level, slice, len, bytes_per_row, bytes_per_image)?
        else {
            return Ok(());
        };
        if let Some((host, named)) = inner.named_host(&copy)? {
            let place = named.place;
            // SAFETY: `copy` checked that each row lies in `bytes`, and the texture's creation
            // that each row of its place lies in the named buffer.
            unsafe {
                for (from, to, len) in copy.runs_to(place.bytes_per_row, place.bytes_per_image) {
                    bytes.copy_to(from, host.add(to), len)
                }
            }
            // A tiled texture takes the whole buffer again at its next use (`crate::tiled`).
            if named.form == Form::Tiled {
                self.owe();
                return Ok(());
            }
            // The image lies in the bytes shaders reach: a Managed buffer's device copy takes the
            // region's rows; any other buffer is the bytes.
            let [x, y, _] = region.origin.map(u64::from);
            let [width, height, _] = region.size.map(u64::from);
            let texel = u64::from(copy.unit.bytes);
            let start = place.offset + y * place.bytes_per_row + x * texel;
            return (named.buffer).modify_rows(start, width * texel, place.bytes_per_row, height);
        }
        let core = &inner.core;
        for (index, (start, band)) in copy.bands().enumerate() {
            let stage = core.work.stage(core, band.len(), false)?;
            let host = stage.host.get().as_ptr();
            for (from, to, len) in band.runs() {
                // SAFETY: `copy` checked that each row lies in `bytes`, and the band's rows are
                // its rows from `start`; the stage holds every row of the band packed, and it is
                // this call's alone until its copy is recorded.
                unsafe { bytes.copy_to(start + from, host.add(to), len) };
            }
            // The rows written are the GPU's before the copy runs (`crate::coherence`).
            if let Some(coherence) = &core.coherence {
                let written = stage.range(coherence.atom);
                coherence.flush(core, Point::Staging, written.as_slice());
            }
            core.counters.count_by(Metric::BytesStaged, band.len());
            // Into the surface's block, whose other bytes stay; the plane's image takes them again
            // at its next use, as after any change of the block (`crate::over::PrivateOvers`).
            if let Some(rows) = inner.plane_rows(&band, stage.offset) {
                let written = (&**rows.block, rows.start, rows.end);
                let held = [Held::Block(Arc::clone(rows.block))];
                core.work
                    .write(core, Some(&stage), written, held, |device, command| {
                        // SAFETY: recording under the work lock, the upload holding the block and the
                        // stage; `copy` checked the region, whose rows lie in the block at the
                        // plane's place, apart from one another, and packed in the stage's span.
                        unsafe {
                            device.cmd_copy_buffer(command, stage.buffer, rows.buffer, &rows.copies)
                        }
                    })?;
                continue;
            }
            // Into the texture's blocks, its image unpacked from them behind the upload's calls.
            if let Some(blocks) = inner.blocks() {
                let image = inner.imaged();
                let ready = blocks.ready()?;
                let boxed = blocks.boxed(&band.placed, 1);
                let from = boxed.packed(stage.buffer, stage.offset);
                let held = Arc::clone(image);
                let into = std::slice::from_ref(&boxed);
                (core.work).blocks(
                    core,
                    &stage,
                    (held, blocks.passing(into)?),
                    (into, inner.placement().map(|place| &**place)),
                    |command, unpacks| {
                        // SAFETY: recording under the work lock, the upload holding the image and the
                        // stage; `copy` checked the region, whose blocks lie packed in the stage's
                        // span; `unpacks` is the upload's, and meets no block of them; what read or
                        // wrote these blocks before is behind its own barrier, or completed (the
                        // module's text).
                        unsafe { blocks.copy_in(command, (image, ready), boxed, &from, unpacks) }
                    },
                )?;
                continue;
            }
            // The first band's barrier discards the subresource where the call writes it whole.
            let write = match index {
                0 => &copy.placed,
                _ => &band.placed,
            };
            let image = Arc::clone(inner.imaged());
            let region = band.buffer_image_copy(stage.offset);
            // No other resource names the texels: the copy may wait for the ones beside it.
            if inner.placement().is_none() && image.contents_own() {
                let replace = inner.replace(&band, (stage.buffer, region), write);
                core.work.replace(core, &stage, image, replace)?;
                continue;
            }
            core.work.upload(
                core,
                Some(&stage),
                [Held::Texture(image)],
                // SAFETY: recording under the work lock, the upload holding the image and the
                // stage.
                |device, command| unsafe {
                    // A heap texture an alias's write left stale moves from undefined before the
                    // copy, and the textures over its bytes are left stale (`crate::alias`).
                    if let Some(place) = inner.placement() {
                        crate::alias::host_write(core, command, place);
                    }
                    inner.record(
                        device,
                        &core.counters,
                        command,
                        &band,
                        (stage.buffer, region),
                        Some(write),
                    )
                },
            )?;
        }
        Ok(())
    }

    /// `didModifyData`, a method of Metal's texture that is not in Metal's public headers: the
    /// program changed the bytes under the texture. A tiled texture
    /// ([`Buffer::new_tiled_texture`]) takes its buffer's bytes again, whole, and makes its levels
    /// past the first again from them, as the first use committed after the call runs, wherever
    /// that use was encoded: the CPU's writes made before
    /// the call, and those made after it and before that use runs, are in it. The call copies
    /// nothing; the take counts in [`Metrics::tiled_fills`](crate::Metrics::tiled_fills). Metal's
    /// answers are the ones the conformance crate's probe `linear_texture_pitches.m` records on an
    /// Intel Mac (an AMD Radeon Pro 5300M and an Intel UHD Graphics 630, macOS 26.7.1). Of a
    /// texture over a Managed buffer ([`Buffer::new_texture`]) the call is
    /// [`Buffer::did_modify_range_only`] of its rows' span, as Metal's call brings the CPU's writes to
    /// such a texture (the same probe, on the 5300M), and of one over a surface's two planes
    /// ([`Buffer::new_ycbcr_texture`]) of each plane's rows' span; of any other texture it does
    /// nothing.
    ///
    /// A tiled texture made with its bytes to come ([`Device::new_tiled_texture`]) is told by
    /// [`Texture::set_tiled_source`] instead, which names the bytes again.
    ///
    /// Err: over a Managed buffer, what [`Buffer::did_modify_range_only`] returns;
    /// [`Refusal::TiledTextureSource`] for a tiled texture made with its bytes to come.
    pub fn did_modify_data(&self) -> Result<(), Error> {
        if self.inner.fed.is_some() {
            return Err(tiled_source(TiledSourceCause::Modified));
        }
        for plane in self.surface_planes() {
            plane.modified()?;
        }
        Ok(())
    }

    /// No Metal counterpart of its own: names the bytes a tiled texture made with them to come
    /// ([`Device::new_tiled_texture`]), or a view of one, takes: those of `buffer` from `offset`,
    /// its first level's rows `bytes_per_row` apart, as [`Buffer::new_tiled_texture`] takes them.
    /// The call owes the fill, as that call does at the make and [`Texture::did_modify_data`]
    /// after a change, so it is also this texture's `didModifyData`: the consumer names the bytes
    /// again, in the same buffer or another. It may come at any time and from any thread; it makes
    /// no Vulkan call and copies nothing.
    ///
    /// The fill is the one every tiled texture's is: taken by the first command buffer in the
    /// device's queue order that keeps the texture, ahead of the commands since its last event wait
    /// before the use, after that wait. All the fills of one such stretch go into one command
    /// buffer, so many textures may name one buffer: a view of scattered pages imported once
    /// ([`Device::import_host_memory`], or on Unix `Device::import_dma_bufs`), of which each names
    /// its own rows. The runtime holds `buffer` from the call until the command buffer that took
    /// the fill has retired, and then lets it go: the consumer may drop its own handles, its
    /// block's too, as the call returns, and the import's release runs once the last holder went.
    ///
    /// Bytes named again before a submission took the last ones replace them: those are let go at
    /// the call, unread. A command buffer committed earlier that still waits for an event takes the
    /// bytes named last, by whichever call, so every call for one texture names the bytes of the
    /// guest's one buffer, as Metal has one, wherever they are mapped.
    ///
    /// The bytes may lie in more than one buffer of the consumer's, two imports of the same pages
    /// say. The fill sees every write to them by a command buffer that went before it, whichever
    /// buffer it wrote them through, as each ends with a barrier over all memory. The writes of
    /// the fill's own command buffer are not in it, as on Metal, but for those ahead of an event
    /// wait before the use. `VK_EXT_external_memory_host` leaves it to the device whether it takes
    /// two imports of one host address range at once; a block the consumer holds takes further
    /// buffers of its own ([`Device::new_buffer`]), with no second import.
    ///
    /// Err: [`Refusal::TiledTextureSource`] for any other texture, one made over a buffer
    /// among them; [`Refusal::OtherDevice`] for another device's buffer;
    /// [`Refusal::TiledTextureNotShared`] for a Private buffer or a Managed one with a device copy;
    /// [`Refusal::BufferTextureLayout`] and [`Gap::TextureOverBuffer`] as
    /// [`Buffer::new_tiled_texture`] for the rows. A refused call names nothing: what was named
    /// before stays.
    pub fn set_tiled_source(
        &self,
        buffer: &Buffer,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<(), Error> {
        let inner = self.inner.root();
        let (Some(fed), Some(unit)) = (&inner.fed, inner.unit) else {
            return Err(tiled_source(TiledSourceCause::Texture));
        };
        if !buffer.is_of(&inner.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        // Shared, or Managed with unified memory: never in an exported block, which is Private, so
        // no submission owes its memory's hand-over (`crate::handed`), which only encodes note.
        buffer.shared_for_tiled()?;
        let d = &inner.descriptor;
        let (_, at) = buffer.object().device_range();
        let length = buffer.length();
        rows_within(d, unit.bytes.into(), (at, length), (offset, bytes_per_row))?;
        let named = Named {
            buffer: Arc::clone(buffer.object()),
            place: BytesPlace {
                offset,
                bytes_per_row,
                bytes_per_image: 0,
            },
            form: Form::Tiled,
            owed: None,
            surface: false,
        };
        // A pitch no copy's region holds, which one row alone may have.
        if named.region(unit, d).is_none() {
            return Err(Error::Refused(Refusal::BufferTextureLayout {
                offset,
                bytes_per_row,
                len: length,
            }));
        }
        fed.name(named);
        Ok(())
    }

    /// [`did_modify_data`](Self::did_modify_data) of the texture's own rows.
    fn modified(&self) -> Result<(), Error> {
        let inner = &self.inner;
        let (Some(named), Some(unit)) = (inner.named.as_ref(), inner.unit) else {
            return Ok(());
        };
        if named.form == Form::Tiled {
            self.owe();
            return Ok(());
        }
        if named.buffer.held().1.is_none() {
            return Ok(());
        }
        // Over a Managed buffer's device copy: its rows' span, from its first texel to its last.
        let d = &inner.descriptor;
        let place = named.place;
        let span = u64::from(d.height - 1) * place.bytes_per_row
            + u64::from(d.width) * u64::from(unit.bytes);
        (named.buffer).modify_only(place.offset, place.offset + span)
    }

    /// `getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:`: the image's bytes of
    /// `region` of `level` and `slice`, laid out in `bytes` as [`Texture::replace_region`] takes
    /// them. The upload copies them to the device's staging regions, the call submits it at once
    /// and waits for it, and copies them out; a read past 4 MiB goes in bands of whole rows of at
    /// most 4 MiB, each submitted, waited for and copied out before the next. Metal's contract
    /// holds: the program has waited for the work that writes the texture. A call that reads beside
    /// the last one's texels copies more than it asks for, at most 4 MiB, and the calls after it
    /// take theirs from there while the device is given nothing (`crate::rows_ahead`), with no
    /// submission or wait, on a device lost since too. Counted in [`Metrics::bytes_copied`], what is
    /// copied ahead too, and the bytes kept in
    /// [`Gauges::read_ahead_bytes`](crate::Gauges::read_ahead_bytes).
    ///
    /// A texture over a buffer ([`Buffer::new_texture`]) reads them in
    /// the buffer, with no submission or wait: the GPU's writes are there once the work that
    /// wrote them completed. So does a tiled texture ([`Buffer::new_tiled_texture`]), before its
    /// first use and after it, as Metal's `getBytes` reads its buffer (the conformance crate's
    /// probe `linear_texture_pitches.m`): a GPU write into the tiled texture is not in them.
    ///
    /// Of a two-plane YCbCr texture they are its luma plane's, a code a texel, as Metal's are.
    ///
    /// Err: as [`Texture::replace_region`]; [`Error::Vulkan`] with `VK_ERROR_DEVICE_LOST` where
    /// the device is lost first and the call copies.
    ///
    /// [`Metrics::bytes_copied`]: crate::Metrics::bytes_copied
    pub fn get_bytes(
        &self,
        bytes: &mut [u8],
        bytes_per_row: u64,
        bytes_per_image: u64,
        region: Region,
        level: u32,
        slice: u32,
    ) -> Result<(), Error> {
        let inner = &self.inner;
        if inner.descriptor.sample_count > 1 {
            let (origin, strides) = (region.origin, [bytes_per_row, bytes_per_image]);
            let at = TexturePlace {
                slice,
                level,
                origin,
            };
            return self.sample_bytes(&self.device, (region, at), bytes, strides);
        }
        let len = bytes.len() as u64;
        let Some(copy) = inner.copy(region, level, slice, len, bytes_per_row, bytes_per_image)?
        else {
            return Ok(());
        };
        if let Some((host, named)) = inner.named_host(&copy)? {
            let runs = copy.runs_to(named.place.bytes_per_row, named.place.bytes_per_image);
            // SAFETY: `copy` checked that each row lies in `bytes`, and the texture's creation
            // that each row of its place lies in the named buffer.
            unsafe { crate::readback::texels(host, bytes, runs) };
            return Ok(());
        }
        self.read_beside(bytes, &copy, level)
    }

    /// Reads `copy` of the image, of `level` of the texture, into `bytes`: from the texels a call
    /// before it read ahead, where they are kept and current, else from the image, with more of it
    /// where the call reads beside the last one (`crate::rows_ahead`).
    fn read_beside(&self, bytes: &mut [u8], copy: &Transfer, level: u32) -> Result<(), Error> {
        let inner = &self.inner;
        let core = &inner.core;
        let image = inner.imaged();
        // Texels another name reaches change with no work of the device's, and a band is the most
        // that is read at once.
        let apart = inner.named.is_none() && inner.placement().is_none() && image.contents_own();
        if !apart || copy.images > 1 || copy.len() > staging::BAND_LEN {
            return self.read_image(bytes, copy, None).map(drop);
        }
        let d = &inner.descriptor;
        let extent = [d.width, d.height].map(|edge| (edge >> level).max(1));
        // Taken for the call, so none waits for another's copy: one at the same time finds nothing
        // kept and makes its own, and the last to return leaves its.
        let last = lock(&core.rows_ahead).take();
        let mut ahead = last.unwrap_or_else(|| RowsAhead::new(&core.counters));
        let most = staging::BAND_LEN;
        let now = || core.work.moment();
        let read = ahead.read(image, &copy.placed, &copy.unit, extent, most, now);
        let done = match read {
            Read::Kept { offset, row } => {
                copy.take(&ahead.bytes[offset..], row as u64, bytes);
                Ok(())
            }
            Read::Copy(placed) if placed == copy.placed => {
                let read = self.read_image(bytes, copy, None).map(drop);
                ahead.was_read(image, placed, copy.unit, None);
                read
            }
            Read::Copy(placed) => {
                let more = copy.widened(placed);
                let texels = ahead.room(more.len() as usize);
                let before = core.work.moment();
                let read = self.read_image(texels, &more, Some(before));
                if read.is_ok() {
                    let [x, y] = [0, 1].map(|axis| {
                        let from = copy.placed.origin[axis] - placed.origin[axis];
                        u64::from(from / copy.unit.block[axis])
                    });
                    let offset = y * more.row + x * u64::from(copy.unit.bytes);
                    copy.take(&ahead.bytes[offset as usize..], more.row, bytes);
                }
                let kept = read.as_ref().map_or(None, |kept| *kept);
                ahead.was_read(image, placed, copy.unit, kept);
                read.map(drop)
            }
        };
        *lock(&core.rows_ahead) = Some(ahead);
        done
    }

    /// The image's bytes of `region` of `level` and `slice`, as [`Texture::get_bytes`] reads them
    /// from a texture without named bytes, once a commit whose encoder declares the texture has
    /// taken the named ranges of the buffer it lies over (`crate::capture`) and the uploads not yet
    /// submitted have run: for the tests of one with them.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn image_bytes(
        &self,
        bytes: &mut [u8],
        bytes_per_row: u64,
        region: Region,
        level: u32,
        slice: u32,
    ) -> Result<(), Error> {
        let len = bytes.len() as u64;
        let core = &self.inner.core;
        let queue = self.device.new_command_queue(1)?;
        let command_buffer = queue.command_buffer()?;
        let mut encoder = command_buffer.compute_command_encoder(crate::DispatchType::Serial)?;
        encoder.use_resource(crate::Resource::Texture(self), crate::ResourceUsage::READ)?;
        encoder.end_encoding();
        command_buffer.commit()?;
        command_buffer.wait_until_completed()?;
        drop((command_buffer, queue));
        let value = core.work.flush();
        core.done.wait(core, value)?;
        match (self.inner).copy(region, level, slice, len, bytes_per_row, len)? {
            Some(copy) => self.read_image(bytes, &copy, None).map(drop),
            None => Ok(()),
        }
    }

    /// Reads `copy` of the image into `bytes` through the staging regions, band by band
    /// ([`Transfer::bands`]): each band's upload submitted and waited for, and its rows copied out,
    /// before the next band is staged. For a copy of one band, `before` is when the call began:
    /// the moment whose texels were read comes back, where they are the image's of that moment.
    fn read_image(
        &self,
        bytes: &mut [u8],
        copy: &Transfer,
        before: Option<Moment>,
    ) -> Result<Option<Moment>, Error> {
        let inner = &self.inner;
        let core = &inner.core;
        let mut read = None;
        for (start, band) in copy.bands() {
            let stage = core.work.stage(core, band.len(), true)?;
            let rows = inner.plane_rows(&band, stage.offset);
            let held = match &rows {
                Some(rows) => Held::Block(Arc::clone(rows.block)),
                None => Held::Texture(Arc::clone(inner.imaged())),
            };
            core.work.upload(
                core,
                Some(&stage),
                [held],
                // SAFETY: as in `replace_region`.
                |device, command| unsafe {
                    if let Some(rows) = &rows {
                        return rows.read(device, command, stage.buffer);
                    }
                    if let Some(blocks) = inner.blocks() {
                        let boxed = blocks.boxed(&band.placed, 1);
                        let to = boxed.packed(stage.buffer, stage.offset);
                        return read_out(device, command, || blocks.copy_out(command, &boxed, &to));
                    }
                    // An unmoved heap texture moves from undefined before the copy
                    // (`crate::alias`).
                    if let Some(place) = inner.placement() {
                        crate::alias::host_read(core, command, place);
                    }
                    let region = band.buffer_image_copy(stage.offset);
                    inner.record(
                        device,
                        &core.counters,
                        command,
                        &band,
                        (stage.buffer, region),
                        None,
                    )
                },
            )?;
            let value = match before {
                Some(before) => {
                    let (value, moment) = core.work.flush_copy(before);
                    read = moment;
                    value
                }
                None => core.work.flush(),
            };
            let waited = core.done.wait(core, value);
            if waited.is_ok() {
                // What the copy wrote is the host's before it reads it (`crate::coherence`).
                if let Some(coherence) = &core.coherence {
                    let written = stage.range(coherence.atom);
                    coherence.settle(core, Point::Staging, written.as_slice());
                }
                // SAFETY: the stage holds every row of the band packed, the copy into it completed
                // and its writes are visible to the host, and no other call takes its span while
                // this one reads it; `copy` checked that each row lies in `bytes`, and the band's
                // rows are its rows from `start`.
                unsafe {
                    crate::readback::texels(
                        stage.host.get().as_ptr(),
                        &mut bytes[start..],
                        band.runs(),
                    )
                };
                core.counters.count_by(Metric::BytesStaged, band.len());
            }
            core.work.unread(&stage);
            waited?;
            core.done.give_back_uploads(core, value);
        }
        Ok(read)
    }
}

/// What a function's storage use of a texture lacks ([`TextureObject::storage_gap`]): the
/// texture's pixel format, the case and what holds its texels, which [`Gap::StorageElement`]
/// names with the slot.
#[derive(Clone, Copy)]
pub(crate) struct StorageGap {
    pub(crate) pixel_format: PixelFormat,
    pub(crate) case: StorageElementCase,
    pub(crate) backing: TextureBacking,
}

impl StorageGap {
    /// [`Gap::StorageElement`] at texture slot `slot`, `None` for a texture reached beyond the
    /// slots.
    pub(crate) fn refused(self, slot: Option<u32>) -> Error {
        Error::Unsupported(Gap::StorageElement {
            slot,
            pixel_format: self.pixel_format,
            case: self.case,
            backing: self.backing,
        })
    }
}

/// What the runtime reads of a texture, through the consumer's handle ([`Texture`]) or through
/// the texture as a command buffer, a view of it or the submit thread keeps it
/// ([`TextureInner`]), which holds no handle of the device.
pub(crate) trait TextureObject {
    /// The texture itself.
    fn object(&self) -> &Arc<TextureInner>;

    /// Its resource id in the encoders' hazard sets: a view's is its parent's, so the hazards
    /// between them are one texture's.
    fn id(&self) -> u32 {
        self.object().id
    }

    /// Where the texture starts in its image: a view's first level and array layer.
    fn base(&self) -> [u32; 2] {
        TextureInner::base(self.object())
    }

    /// Whether `core` is the device this texture was made on.
    fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.object().core, core)
    }

    /// Whether it is of `Memoryless` storage, a command that uses which plain Metal fails its
    /// command buffer for
    /// ([`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource)).
    fn memoryless(&self) -> bool {
        self.object().descriptor.storage_mode == StorageMode::Memoryless
    }

    /// Whether shaders reach it through its views alone: its usage reaches shaders and it has no
    /// index of its own ([`Device::new_texture_for_views`]), so no slot reaches it
    /// ([`Refusal::TextureWithoutIndex`]). A texture no shader reaches has no index either.
    fn views_alone(&self) -> bool {
        let d = &self.object().descriptor;
        self.object().index.is_none() && reached(d.pixel_format, usage_taken(d))
    }

    /// Its image. A texture buffer has none: every call that reaches this refuses one first
    /// ([`texels`](Self::texels)).
    fn image(&self) -> vk::Image {
        self.object().imaged().image
    }

    /// Whether it is a texture buffer, whose texels are its buffer's bytes, read through a buffer
    /// view: no copy, blit, pass or view of an image reaches it.
    fn texels(&self) -> bool {
        matches!(self.object().body, Body::Texels(_))
    }

    /// Whether it reaches `level` and one of the `layers` layers from `layer` of its image: a view
    /// reaches its own levels and slices alone.
    fn reaches(&self, level: u32, layer: u32, layers: u32) -> bool {
        let d = &self.object().descriptor;
        let [first_level, first_layer] = TextureInner::base(self.object());
        (first_level..first_level + d.mipmap_level_count).contains(&level)
            && layer < first_layer + slices(d)
            && first_layer < layer + layers
    }

    /// Whether `level` and the `layers` layers from `layer` of its image are all it reaches.
    fn reaches_alone(&self, level: u32, layer: u32, layers: u32) -> bool {
        let d = &self.object().descriptor;
        let [first_level, first_layer] = TextureInner::base(self.object());
        (first_level, d.mipmap_level_count) == (level, 1)
            && layer <= first_layer
            && first_layer + slices(d) <= layer + layers
    }

    /// Whether a draw may read an attachment of its own pass through it ([`Image`]'s
    /// `attachment_reads`): its image in the feedback layout, or, on a device without the
    /// attachment feedback loop, its view of its image's shadow.
    fn attachment_reads(&self) -> bool {
        self.attachment_read_cause().is_none()
    }

    /// Why a draw may not read an attachment of its own pass through it, where
    /// [`attachment_reads`](Self::attachment_reads) says it may not; `None` where it may. An image
    /// that takes neither the feedback usage nor a shadow is a depth or stencil attachment's, by
    /// its aspects, which a draw reads otherwise ([`depth_stencil_read`](Self::depth_stencil_read)),
    /// or a colour one's ([`AttachmentReadCause::DepthStencil`],
    /// [`AttachmentReadCause::ImageWithoutReads`]), and a texture buffer, which has no image, is
    /// the latter; an image read through its shadow needs the texture's view of it
    /// ([`AttachmentReadCause::NoShadowView`]).
    fn attachment_read_cause(&self) -> Option<AttachmentReadCause> {
        let Some(image) = self.object().image_of() else {
            return Some(AttachmentReadCause::ImageWithoutReads);
        };
        if !image.attachment_reads {
            let depth_stencil = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            return Some(match image.aspects.intersects(depth_stencil) {
                true => AttachmentReadCause::DepthStencil,
                false => AttachmentReadCause::ImageWithoutReads,
            });
        }
        (!image.looped() && self.object().shadow.is_none())
            .then_some(AttachmentReadCause::NoShadowView)
    }

    /// The aspect a function reads through it where its image is a depth or stencil one, which its
    /// home layout lets a pass attach read-only (`crate::pass::Pass::set_still`); `None` for a
    /// colour's.
    fn depth_stencil_read(&self) -> Option<vk::ImageAspectFlags> {
        let depth_stencil = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let image = self.object().image_of()?;
        if !image.aspects.intersects(depth_stencil) {
            return None;
        }
        let aspects = formats::aspects(self.object().descriptor.pixel_format)?;
        let aspects = vk::ImageAspectFlags::from(aspects);
        Some(match aspects.contains(vk::ImageAspectFlags::DEPTH) {
            true => vk::ImageAspectFlags::DEPTH,
            false => vk::ImageAspectFlags::STENCIL,
        })
    }

    /// Whether a draw reads an attachment of its own pass through it in the feedback layout
    /// ([`Image`]'s `looped`), where its image has the feedback usage; else through its view of
    /// the image's shadow.
    fn looped(&self) -> bool {
        self.object().image_of().is_some_and(|image| image.looped())
    }

    /// Whether its image takes the input attachment usage: on a device without the feedback
    /// loop, a pass renders its own-format view as its own input attachment
    /// (`crate::render_pass::own_input`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn takes_input(&self) -> bool {
        (self.object().image_of())
            .is_some_and(|image| image.usage.contains(vk::ImageUsageFlags::INPUT_ATTACHMENT))
    }

    /// Whether this texture holds an owned sampled view in set 1 (cheap check without allocating
    /// a lazy fetch-tail slot).
    fn has_sampled_element(&self) -> bool {
        let object = self.object();
        let Some((index, owner)) = object.index else {
            return false;
        };
        let Some(image) = object.image_of() else {
            return false;
        };
        image.usage.contains(vk::ImageUsageFlags::SAMPLED)
            && object.core.arrays.owns_texture((index, owner))
    }

    /// Its element of set 1's sampled-image array: its index, where it holds one, still owns it
    /// and its image has a sampled view (or an unswizzled fetch-tail view when the texture's red
    /// channel is swizzled so `.r` reads the raw depth/stencil sample). The runtime's own kernel
    /// reads a multisample texture's samples through it (`crate::blit`'s sample copies), its image
    /// at home.
    fn sampled_element(&self) -> Result<Option<u32>, Error> {
        if !self.has_sampled_element() {
            return Ok(None);
        }
        let object = self.object();
        let (index, _) = object.index.expect("checked by has_sampled_element");
        if let Some((at, Some(f))) = object.shadow.as_ref().map(|s| (s, &s.fetch)) {
            return f.ensure(at, object);
        }
        Ok(Some(index))
    }

    /// The element of set 1's sampled-image array that reads the stencil beside its depth: its
    /// index's second, which names a view of the stencil from the first ask. `None` as
    /// [`sampled_element`](Self::sampled_element) says. The runtime's own kernel reads a multisample
    /// texture's stencil through it (`crate::blit`'s sample copies), its image at home.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn stencil_element(&self) -> Result<Option<u32>, Error> {
        if !self.has_sampled_element() {
            return Ok(None);
        }
        let object = self.object();
        let (core, image) = (&object.core, object.imaged());
        let at = object.index.expect("checked by has_sampled_element");
        object.stencil.ensure(|| -> Result<_, Error> {
            let shape = shape(&object.descriptor)?;
            let [base_mip_level, base_array_layer] = object.base();
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::STENCIL,
                base_mip_level,
                level_count: object.descriptor.mipmap_level_count,
                base_array_layer,
                layer_count: shape.layers,
            };
            let own = (object.views_usage).map(|usage| usage & vk::ImageUsageFlags::SAMPLED);
            let whole = vk::ComponentMapping::default();
            let usage = sampled_view_usage(image.usage, own, whole);
            // SAFETY: the image is bound, of the view's format or listing it, with the sampled
            // usage, and holds the texture's levels and layers.
            let view = unsafe {
                let (of, format) = (shape.view_type, object.format);
                image_view(core, image.image, of, format, whole, range, usage)
            }?;
            // SAFETY: set 1 holds every index's second element; the view lives until the texture
            // vacates its elements, and the image is at home whenever work reads one.
            unsafe {
                core.arrays
                    .place_shadow(&core.device, at, (view, image.home))
            };
            Ok(view)
        })?;
        Ok(Some(at.0 + crate::floor::TEXTURES))
    }

    /// Whether the runtime's own work may view the image of this multisample colour texture as
    /// `units`, the unsigned integer format of a texel's bytes, with `usage`: the image is of that
    /// format, or lists it among its views' and the device takes it at the image's samples, and
    /// it has the usage.
    fn views_units(&self, units: vk::Format, usage: vk::ImageUsageFlags) -> bool {
        let object = self.object();
        let Some(image) = object
            .image_of()
            .filter(|image| image.usage.contains(usage))
        else {
            return false;
        };
        let samples = vk::SampleCountFlags::from_raw(object.descriptor.sample_count);
        let takes = || {
            let query = crate::facts::ImageQuery {
                format: units,
                ty: vk::ImageType::TYPE_2D,
                tiling: vk::ImageTiling::OPTIMAL,
                usage,
                flags: vk::ImageCreateFlags::empty(),
                view_formats: Vec::new(),
            };
            (object.core.image_format_properties(&query))
                .is_some_and(|made| made.sample_counts.contains(samples))
        };
        image.format == units || (image.view_formats.contains(&units) && takes())
    }

    /// The element of set 1's sampled-image array through which the runtime's own kernel reads the
    /// samples of this multisample colour texture as `units`, the unsigned integer format of a
    /// texel's bytes (`crate::blit`'s sample copies), its image at home: its own, where its view is
    /// of that format and unswizzled, else one of the fetch tail, of a view made at the first ask.
    /// `None` for a texture shaders are not made to read or whose image has no such view
    /// ([`views_units`](Self::views_units)), and where the device has no fetch tail or it is full.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn units_element(&self, units: vk::Format) -> Result<Option<u32>, Error> {
        let (object, sampled) = (self.object(), vk::ImageUsageFlags::SAMPLED);
        // Without `ShaderRead` its image may be at home in a layout no shader reads.
        if !usage_taken(&object.descriptor).contains(TextureUsage::SHADER_READ)
            || !self.views_units(units, sampled)
        {
            return Ok(None);
        }
        if object.format == units && !self.swizzled() && self.has_sampled_element() {
            return Ok(object.index.map(|(index, _)| index));
        }
        let aspect = vk::ImageAspectFlags::COLOR;
        self.tail_element(&self.object().units, (units, aspect), ViewedAs::HOME)
    }

    /// The element of the fetch tail of set 1's sampled-image array through which the runtime's own
    /// kernel reads `aspect` of the samples of this texture of the runtime's own
    /// ([`Texture::samples_between`]), of depth or stencil and made to be read, which has no index:
    /// of a view made at the ask, for one aspect of one such texture. `None` where the device has no
    /// fetch tail or it is full.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn samples_element(&self, aspect: vk::ImageAspectFlags) -> Result<Option<u32>, Error> {
        let object = self.object();
        self.tail_element(&object.units, (object.format, aspect), ViewedAs::HOME)
    }

    /// The element of set 1's sampled-image array through which the runtime's own draws read this
    /// texture's levels (`crate::blit`'s levels), the image in [`resolved_in`] of its home then:
    /// its own, where the image is at home in that layout and the texture's view is unswizzled and
    /// no cube's, else one of the fetch tail, in the format's natural components, a cube's faces a
    /// 2D array's slices. `None` where the image has no sampled usage, and as
    /// [`tail_element`](Self::tail_element) says.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn levels_element(&self) -> Result<Option<u32>, Error> {
        let object = self.object();
        let image = object.imaged();
        if !image.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return Ok(None);
        }
        let layout = resolved_in(image.home);
        let cube = matches!(
            object.descriptor.texture_type,
            TextureType::Cube | TextureType::CubeArray
        );
        if layout == image.home && !cube && !self.swizzled() && self.has_sampled_element() {
            return self.sampled_element();
        }
        let held = (object.format, vk::ImageAspectFlags::COLOR);
        let read = ViewedAs {
            components: object.parts.natural,
            layout: Some(layout),
        };
        self.tail_element(&object.units, held, read)
    }

    /// The element of set 1's sampled-image array through which the runtime's own draw reads the
    /// samples a pass leaves in `attachment`, one of this texture ([`drawn_resolve`]), in the
    /// format's natural components, and the slice there; the image is in [`resolved_in`] of its
    /// home then. `None` where the device has no fetch tail or it is full.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn resolved_element(&self, attachment: &Attachment) -> Result<Option<(u32, u32)>, Error> {
        let object = self.object();
        let image = object.imaged();
        if !image.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return Ok(None);
        }
        let held = (object.format, vk::ImageAspectFlags::COLOR);
        let read = ViewedAs {
            components: object.parts.natural,
            layout: Some(resolved_in(image.home)),
        };
        let element = self.tail_element(&object.resolved, held, read)?;
        let [_, first] = object.base();
        Ok(element.map(|element| (element, attachment.layer - first)))
    }

    /// The texture's element `held` of the fetch tail, of a view of an aspect of its image as a
    /// format, a cube's as a 2D array of its faces, as Vulkan fetches no texel of a cube, made at
    /// the first ask. `None` where the device has no fetch tail or it is full.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn tail_element(
        &self,
        held: &PlacedView,
        (format, aspect): (vk::Format, vk::ImageAspectFlags),
        viewed: ViewedAs,
    ) -> Result<Option<u32>, Error> {
        let (object, sampled) = (self.object(), vk::ImageUsageFlags::SAMPLED);
        let (core, image) = (&object.core, object.imaged());
        if core.arrays.fetch_elements == 0 {
            return Ok(None);
        }
        let make = || {
            let shape = shape(&object.descriptor)?;
            let [base_mip_level, base_array_layer] = object.base();
            let range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level,
                level_count: object.descriptor.mipmap_level_count,
                base_array_layer,
                layer_count: shape.layers,
            };
            let of = match shape.view_type {
                vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => {
                    vk::ImageViewType::TYPE_2D_ARRAY
                }
                of => of,
            };
            let usage = Some(sampled);
            // SAFETY: the image is bound, of the view's format or listing it, with the sampled
            // usage, and holds the texture's levels and layers.
            unsafe {
                image_view(
                    core,
                    image.image,
                    of,
                    format,
                    viewed.components,
                    range,
                    usage,
                )
            }
        };
        let layout = viewed.layout.unwrap_or(image.home);
        // SAFETY: `make`'s view is live and of `core.device`, and the image is in the layout
        // whenever work reads the element.
        let place = |view| Ok(unsafe { core.arrays.place_fetched(&core.device, (view, layout)) });
        // SAFETY: the view is made for the element alone, so no work reads it before it is placed.
        unsafe { ensure_placed(held, core, make, place) }
    }

    /// Slice `slice` of this multisample colour texture as an attachment of `units`, the unsigned
    /// integer format of a texel's bytes, for the runtime's own draws (`crate::blit`'s sample
    /// copies); `None` where its image takes no such attachment
    /// ([`views_units`](Self::views_units)).
    ///
    /// Err: as [`attachment_view`](TextureObject::attachment_view).
    fn units_attachment(&self, slice: u32, units: vk::Format) -> Result<Option<Attachment>, Error> {
        let (object, usage) = (self.object(), vk::ImageUsageFlags::COLOR_ATTACHMENT);
        if !self.views_units(units, usage) {
            return Ok(None);
        }
        if object.format == units {
            return self.attachment_view(0, slice, None, 1).map(Some);
        }
        let (d, image) = (&object.descriptor, object.imaged());
        let [level, first] = object.base();
        let layer = first + slice;
        // SAFETY: the image is bound, of the view's format or listing it, holds the texture's
        // slice, which the caller placed in it, and has the attachment usage.
        let held = unsafe {
            let view = (level, layer, 1);
            object.kept_view((image, units, Some(usage)), view, AttachmentOf::Units)
        }?;
        Ok(Some(Attachment {
            view: held.view,
            held: Some(held),
            stays: false,
            noted: self.notes_writes(),
            image: image.image,
            level,
            layer,
            layers: 1,
            volume: false,
            aspects: image.aspects,
            home: image.home,
            extent: [d.width, d.height],
            format: units,
            word: None,
            samples: vk::SampleCountFlags::from_raw(d.sample_count),
            linear: false,
            view_usage: usage,
        }))
    }

    /// Whether its image takes the depth and stencil attachment usage: the runtime's own draws
    /// write a multisample texture's samples through it (`crate::blit`'s sample copies).
    fn depth_stencil_target(&self) -> bool {
        (self.object().image_of()).is_some_and(|image| {
            image
                .usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        })
    }

    /// Whether its image takes the colour attachment usage: the runtime's own draws make the
    /// levels of a view in another format than its image's through it (`crate::blit`'s levels).
    fn color_target(&self) -> bool {
        (self.object().image_of())
            .is_some_and(|image| image.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT))
    }

    /// The format a pass's attachment of it is of, and the word that format is the unsigned integer
    /// one of, where its image renders through it ([`Plan`]'s `attachment_word`).
    fn attachment_format(&self) -> (vk::Format, Option<WordAttachment>) {
        let object = self.object();
        let word = object.attachment_word;
        let format = word.map_or(object.format, |word| word.word_format().into());
        (format, word)
    }

    /// The barriers that move `placed`'s level and layer, every aspect, from home to `layout` for
    /// the runtime's own work of `stage` and `access` (its reads or its writes), after every
    /// earlier command's writes, and back home once it ran, its writes visible to every later
    /// command.
    fn moved(
        &self,
        placed: &Placed,
        layout: vk::ImageLayout,
        (stage, access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) -> [vk::ImageMemoryBarrier2<'static>; 2] {
        use vk::AccessFlags2 as Access;
        use vk::PipelineStageFlags2 as Stage;
        let object = self.object();
        let home = object.imaged().home;
        let writes = Access::COLOR_ATTACHMENT_WRITE
            | Access::DEPTH_STENCIL_ATTACHMENT_WRITE
            | Access::SHADER_WRITE;
        let away = (object.barrier(placed, home, layout))
            .src_stage_mask(Stage::ALL_COMMANDS)
            .src_access_mask(Access::MEMORY_WRITE)
            .dst_stage_mask(stage)
            .dst_access_mask(access);
        let back = (object.barrier(placed, layout, home))
            .src_stage_mask(stage)
            .src_access_mask(access & writes)
            .dst_stage_mask(Stage::ALL_COMMANDS)
            .dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE);
        [away, back]
    }

    /// Its resource id while a draw reads an attachment through it: its second element's, at its
    /// index plus [`TEXTURES`](crate::floor::TEXTURES), with its own word. Nil for a
    /// texture no shader reaches.
    fn second_resource_id(&self) -> ResourceId {
        match self.object().fetch_index() {
            Some((index, _)) => ResourceId {
                index: index + crate::floor::TEXTURES,
                word: self.object().word,
            },
            None => ResourceId::default(),
        }
    }

    /// The element a draw's `[[color(n)]]` fetch of this attachment reads: its unswizzled view's in
    /// the fetch tail where it is swizzled (0 while none is placed), else its second element.
    fn fetched_element(&self) -> u32 {
        match self.object().shadow.as_ref().and_then(|s| s.fetch.as_ref()) {
            Some(f) => f.placed.get().map_or(0, |&(element, _)| element),
            None => self.second_resource_id().index,
        }
    }

    /// [`Self::fetched_element`], placing the unswizzled view first where the texture is swizzled
    /// and has none yet; `None` where no element can serve the fetch.
    ///
    /// Err: as [`UnswizzledFetch::ensure`].
    fn ensure_fetched_element(&self) -> Result<Option<u32>, Error> {
        let obj = self.object();
        if let Some((at, Some(f))) = obj.shadow.as_ref().map(|s| (s, &s.fetch)) {
            return f.ensure(at, obj);
        }
        let s = self.second_resource_id().index;
        Ok((s != 0).then_some(s))
    }

    /// Whether a draw's `[[color(n)]]` reads the texture, where a pass renders `layers` layers of
    /// it, through a 2D array's view at the fragment's own layer
    /// (`RenderCompiled::layered_fetches`): a 2D array texture's, a multisampled one included, and a
    /// cube's where the pass renders more than one of its faces.
    fn fetched_arrayed(&self, layers: u32) -> bool {
        match self.object().descriptor.texture_type {
            TextureType::Type2DArray | TextureType::Type2DMultisampleArray => true,
            TextureType::Cube | TextureType::CubeArray => layers > 1,
            _ => false,
        }
    }

    /// The part of the texture's image a draw's `[[color(n)]]` reads through a view of its own
    /// ([`PartFetches`]) where the pass renders `at`; `None` where the texture's own view, whose
    /// first level and slice `at` renders, reads it.
    fn fetched_part(&self, at: &Attachment) -> Option<[u32; 3]> {
        let part = match at.volume {
            // Every plane of the level.
            true => [at.level, at.layer, 1],
            false => [at.level, at.layer, at.layers],
        };
        let own = self.object().base() == [at.level, at.layer]
            && !matches!(
                self.object().descriptor.texture_type,
                TextureType::Cube | TextureType::CubeArray
            );
        (!own).then_some(part)
    }

    /// [`Self::fetched_element`] of the texture's attachment `at`, with the first plane the pass
    /// renders of a 3D texture's in the bits above it, as `LoweringInputs::volume_fetches` reads
    /// both.
    fn fetched_element_at(&self, at: &Attachment) -> u32 {
        let element = match self.fetched_part(at) {
            Some(part) => self.object().parts.element(part),
            None => self.fetched_element(),
        };
        match at.held.as_ref().filter(|_| at.volume && element != 0) {
            // Below bit 30: a 3D texture is at most 2,048 texels deep.
            Some(view) => element | view.layer << 18,
            None => element,
        }
    }

    /// [`Self::ensure_fetched_element`] of the texture's attachment `at`, which the pass reads
    /// through the feedback loop where it renders another part of the image than the texture's
    /// first.
    ///
    /// Err: as [`UnswizzledFetch::ensure`] and [`PartFetches::ensure`].
    fn ensure_fetched_element_at(&self, at: &Attachment) -> Result<Option<u32>, Error> {
        let object = self.object();
        match self.fetched_part(at) {
            Some(part) => {
                let of = match (at.volume, self.fetched_arrayed(at.layers)) {
                    (true, _) => vk::ImageViewType::TYPE_3D,
                    (false, true) => vk::ImageViewType::TYPE_2D_ARRAY,
                    (false, false) => vk::ImageViewType::TYPE_2D,
                };
                (object.parts).ensure(object, part, of)
            }
            None => self.ensure_fetched_element(),
        }
    }

    /// Its image's shadow, and its own view of it at its second element, each made where it has
    /// none yet (`crate::shadow`): what a draw reads an attachment through on a device without
    /// the attachment feedback loop. The element is written where the texture still owns its
    /// index. `None` for a texture with no view of a shadow.
    ///
    /// Err: [`Error::Vulkan`] where the shadow or the view cannot be made; [`Error::Quiesced`].
    fn shadow(&self) -> Result<Option<vk::Image>, Error> {
        let (Some(at), Some(index)) = (&self.object().shadow, self.object().fetch_index()) else {
            return Ok(None);
        };
        let Some((shadow, shadow_usage)) = self.object().imaged().shadow()? else {
            return Ok(None);
        };
        at.view.ensure(|| -> Result<_, Error> {
            let core = &self.object().core;
            let own = (self.object().views_usage).map(|_| vk::ImageUsageFlags::SAMPLED);
            // SAFETY: the shadow is bound, of the image's format, levels and layers, which hold
            // the sampled view's range, and of the sampled usage.
            let made = unsafe {
                image_view(
                    core,
                    shadow,
                    at.view_type,
                    self.object().format,
                    at.components,
                    at.range,
                    sampled_view_usage(shadow_usage, own, at.components),
                )
            }?;
            let home = core.home(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            // SAFETY: the set has the second elements (the device reads attachments); the view
            // lives until the texture's elements are vacated, and the shadow is at home
            // (`Image::shadow`) whenever work reads it.
            unsafe { (core.arrays).place_shadow(&core.device, index, (made, home)) };
            Ok(made)
        })?;
        Ok(Some(shadow))
    }

    /// The element of set 1 through which a draw samples its image in the general layout, beside
    /// the level and layers its pass renders (a colour's on a device that reads attachments through
    /// shadows, a depth's or a stencil's on every device):
    /// its own where the image's home is the general layout, else one of the fetch tail, taken at
    /// the first ask and kept for the texture's life. `None` where the texture has no view for
    /// attachment reads, its own element is not that view, or the tail is absent or full.
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn element_beside(&self) -> Result<Option<u32>, Error> {
        let (object, general) = (self.object(), vk::ImageLayout::GENERAL);
        let (core, image) = (&object.core, object.imaged());
        if image.home == general {
            let own = self.has_sampled_element() && self.read_elsewhere().is_none();
            return Ok(own.then(|| self.gpu_resource_id().index));
        }
        let Some(at) = &object.shadow else {
            return Ok(None);
        };
        if core.arrays.fetch_elements == 0 || !image.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return Ok(None);
        }
        let make = || {
            let own = object.views_usage.map(|_| vk::ImageUsageFlags::SAMPLED);
            let usage = sampled_view_usage(image.usage, own, at.components);
            // SAFETY: the image is bound, of the format or listing it, with the sampled usage, and
            // holds the sampled view's range.
            unsafe {
                let (ty, components, range) = (at.view_type, at.components, at.range);
                image_view(
                    core,
                    image.image,
                    ty,
                    object.format,
                    components,
                    range,
                    usage,
                )
            }
        };
        // SAFETY: `make`'s view is live and of `core.device`, and each draw that reads the element
        // moves the image to the general layout first (`crate::render_encoder`).
        let place = |view| Ok(unsafe { core.arrays.place_fetched(&core.device, (view, general)) });
        // SAFETY: the view is made for the element alone, so no work reads it before it is placed.
        unsafe { ensure_placed(&at.beside, core, make, place) }
    }

    /// Its resource id while its image is moved to the general layout for a draw that samples it
    /// beside what its pass renders ([`element_beside`](Self::element_beside)): the element it has
    /// taken there. Its own for one that has taken none, which a slot that is only queried reads.
    fn id_beside(&self) -> ResourceId {
        let own = self.gpu_resource_id();
        match self.object().shadow.as_ref().and_then(|at| at.beside.get()) {
            Some(&(index, _)) => ResourceId { index, ..own },
            None => own,
        }
    }

    /// The format its image's shadow is made in, the image's; `None` for an image of no shadow.
    fn shadow_format(&self) -> Option<vk::Format> {
        self.object()
            .image_of()
            .and_then(|image| image.shadowing.as_ref())
            .map(|shadowing| shadowing.made.2.format)
    }

    /// The width and height of level 0 of the root image backing this texture's shadow.
    fn shadow_base_extent(&self) -> [u32; 2] {
        let root = &self.object().root().descriptor;
        [root.width, root.height]
    }

    /// What a draw reads of its image through it (`crate::shadow`): with `own_pixel`, the draw's
    /// scissor (per axis `[first, end)`), the rectangle a fragment function that reads only at its
    /// own pixel reads of its first level and layer; else every level and layer it reaches.
    fn read_areas(&self, own_pixel: Option<[[u32; 2]; 2]>) -> Vec<Area> {
        let d = &self.object().descriptor;
        let [level, layer] = TextureInner::base(self.object());
        match own_pixel {
            Some(scissor) => vec![shadow::own_pixel(
                level,
                layer,
                [d.width, d.height],
                scissor,
            )],
            None => {
                let size = self.shadow_base_extent();
                shadow::whole(level, d.mipmap_level_count, layer, slices(d), size)
            }
        }
    }

    /// The bytes of a texel of its image, which its copies move; 0 where no copy is built.
    fn texel_bytes(&self) -> u64 {
        self.object().unit.map_or(0, |unit| u64::from(unit.bytes))
    }

    /// Its image's home layout, which it is in between the commands that move it.
    fn home(&self) -> vk::ImageLayout {
        self.object().imaged().home
    }

    /// Every level and layer of its image, every aspect.
    fn whole(&self) -> vk::ImageSubresourceRange {
        let root = &self.object().root().descriptor;
        let volume = root.texture_type == TextureType::Type3D;
        let [base_array_layer, layer_count] = barrier_layers(volume, 0, slices(root));
        vk::ImageSubresourceRange {
            aspect_mask: self.object().imaged().aspects,
            base_mip_level: 0,
            level_count: root.mipmap_level_count,
            base_array_layer,
            layer_count,
        }
    }

    /// Its image's format.
    fn format(&self) -> vk::Format {
        self.object().format
    }

    /// The format its image is made in, which a blit of the image filters by: a view in another
    /// format's differs from [`format`](Self::format).
    fn image_format(&self) -> vk::Format {
        self.object().imaged().format
    }

    /// A layout change of its levels `levels`, counted from its first, over each of its slices,
    /// from `old` to `new`, `None` naming its home layout, with no scopes yet
    /// ([`BlitCommandEncoder::generate_mipmaps`](crate::BlitCommandEncoder::generate_mipmaps)).
    fn levels_barrier(
        &self,
        levels: Range<u32>,
        old: Option<vk::ImageLayout>,
        new: Option<vk::ImageLayout>,
    ) -> vk::ImageMemoryBarrier2<'static> {
        TextureInner::levels_barrier(self.object(), levels, old, new)
    }

    /// How its image holds its pixel format.
    fn emulation(&self) -> FormatEmulation {
        self.object().emulation
    }

    /// `level` and the `layers` slices from `slice` of the texture as a render pass attachment:
    /// the image view of that one level and those layers of its image (a 2D view of one layer, a
    /// 2D array view of more), every aspect, with the identity swizzle, made at the first pass
    /// that renders into it and kept with the texture, within its bound ([`AttachmentViews`]). A
    /// 3D texture's attachment, where the attachment takes a depth plane (`plane`, a color
    /// attachment's `depthPlane`), is the `layers` planes of the level from that plane, the
    /// pass's layer `i` its plane `plane + i`, as Metal renders them (an Apple M3 Max, conformance
    /// recording `layered-volume-array-length`): a 2D view of one plane or a 2D array view of
    /// more, which its image's 2D-array compatibility gives (`Plan::flags`); `plane` is read of no
    /// other type, as Metal ignores it. A texture that renders through its word (`Plan`'s
    /// `attachment_word`) is viewed as the word's unsigned integer format, the format the
    /// translator gives a pipeline's attachment of it on the device, so the two agree.
    ///
    /// Err: [`Refusal::AttachmentUsage`] for a texture made without `RenderTarget` usage whose
    /// image no pass renders into ([`unrendered`](Self::unrendered));
    /// [`Gap::ChromaPairsUse`] of [`ChromaPairsGap::RenderTarget`] for a 4:2:2 texture;
    /// [`Gap::RenderPass`] of [`RenderPassKind::TextureType`] for one but a 2D texture, a 2D
    /// array, a cube, a cube array, a 2D multisample texture or array, or a 3D texture where the
    /// attachment takes a depth plane;
    /// [`Refusal::AttachmentPlace`] for a level or slice past the texture's, the last of the
    /// `layers` slices included, or a depth plane past its level's depth, the last of the
    /// `layers` planes included; [`Error::Vulkan`] where the view cannot be made.
    fn attachment(
        &self,
        level: u32,
        slice: u32,
        plane: Option<u32>,
        layers: u32,
    ) -> Result<Attachment, Error> {
        let d = &self.object().descriptor;
        // A 4:2:2 texture's image holds its bytes, whatever its usage names.
        if self.chroma_pairs() {
            let cause = ChromaPairsGap::RenderTarget;
            return Err(Error::Unsupported(Gap::ChromaPairsUse { cause }));
        }
        if !d.usage.is_empty() && !d.usage.contains(TextureUsage::RENDER_TARGET) {
            if let Some(cause) = self.unrendered() {
                return Err(Error::Refused(Refusal::AttachmentUsage {
                    pixel_format: d.pixel_format,
                    cause,
                }));
            }
        }
        self.attachment_view(level, slice, plane, layers)
    }

    /// Why no pass renders into it where its usage has no `RenderTarget`; `None` where one does,
    /// as plain Metal's does: a colour texture of one sample whose image holds its format as
    /// itself, or as its word (`Plan::passed_word`), and has the attachment usage,
    /// which it takes for the passes that resolve into it
    /// ([`resolve_attachment`](Self::resolve_attachment)).
    fn unrendered(&self) -> Option<AttachmentUsageCause> {
        let object = self.object();
        let Some(image) = object.image_of() else {
            return Some(AttachmentUsageCause::Image);
        };
        if image.aspects != vk::ImageAspectFlags::COLOR {
            Some(AttachmentUsageCause::DepthStencil)
        } else if object.descriptor.sample_count != 1 {
            Some(AttachmentUsageCause::Samples)
        } else if object.emulation != FormatEmulation::Direct
            || !(image.usage).contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        {
            Some(AttachmentUsageCause::Image)
        } else {
            None
        }
    }

    /// The texture's one level and slice as a converted texture's store reaches its plane
    /// (`crate::pass::YCbCrTarget`): its image, home, extent and format, with no view, as the
    /// store writes it through its storage view in a run of set 1's level elements
    /// ([`Texture::ycbcr_store_run`]) and never as an attachment.
    fn plane_part(&self) -> Attachment {
        let object = self.object();
        let d = &object.descriptor;
        let image = object.imaged();
        Attachment {
            view: vk::ImageView::null(),
            held: None,
            stays: false,
            noted: self.notes_writes(),
            image: image.image,
            level: 0,
            layer: 0,
            layers: 1,
            volume: false,
            aspects: image.aspects,
            home: image.home,
            extent: [d.width, d.height],
            format: object.format,
            word: None,
            samples: vk::SampleCountFlags::TYPE_1,
            linear: false,
            view_usage: image.usage,
        }
    }

    /// `level` and the `layers` slices from `slice` of the texture, or a 3D texture's depth planes
    /// from `plane`, as a pass's resolve attachment, as [`attachment`]
    /// views them, of any usage, as Metal resolves into a texture of any usage: where its image
    /// has an attachment usage, which `RenderTarget` usage gives it and a one-sample colour
    /// texture takes where its format renders (`Plan::resolves`), its linear image in place over
    /// a buffer of the runtime's own memory included (`Plan::linear_resolves`). A texture in place
    /// over a buffer of the runtime's own memory whose linear image takes none (its linear tiling
    /// does not render its format, or its attachment backing exceeds its own rows or its buffer),
    /// where its plan's optimal image does, resolves into its resolve image (`Resolved`, made at
    /// its first resolve), as do its renderable views, with the copy the pass's end
    /// makes of it into the buffer's bytes, a copy Metal does not make. So does a depth or stencil
    /// texture made without `RenderTarget` usage, into a resolve image of the level
    /// ([`DepthResolved`]) that the pass's end copies into the texture.
    ///
    /// Err: [`Gap::RenderPass`] of [`RenderPassKind::ResolveUsage`] for a texture whose image has
    /// none and that has no resolve image: a colour texture whose format the device's optimal image
    /// does not render, a 3D texture made without `RenderTarget` usage (which a pass resolves into
    /// beside it, [`Texture::resolve_between`]), a texture in place over a dma-buf's import, and a
    /// view whose format cannot render into the resolve image; [`Refusal::AttachmentPlace`] past the texture's levels and
    /// slices, or its depth planes; [`Error::Vulkan`] where its resolve image cannot be made; as
    /// [`attachment`] for the rest.
    ///
    /// [`attachment`]: TextureObject::attachment
    fn resolve_attachment(
        &self,
        level: u32,
        slice: u32,
        plane: Option<u32>,
        layers: u32,
    ) -> Result<(Attachment, Option<ResolveCopy>), Error> {
        let renders =
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        let object = self.object();
        let image = object.image_of();
        if image.is_some_and(|image| image.usage.intersects(renders)) {
            return Ok((self.attachment_view(level, slice, plane, layers)?, None));
        }
        let gap = || {
            Error::Unsupported(Gap::RenderPass {
                kind: RenderPassKind::ResolveUsage,
            })
        };
        let depth = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        if let Some(image) = image.filter(|image| image.aspects.intersects(depth)) {
            return self.depth_resolve_attachment(image, level, slice, layers);
        }
        let resolving = image.and_then(|image| image.resolving.as_deref());
        let (Some(resolving), Some(named), Some(unit)) = (resolving, &object.named, object.unit)
        else {
            return Err(gap());
        };
        let (d, _, _) = &resolving.made;
        let format = object.format;
        let (buffer, region) = named.region(unit, d).ok_or_else(gap)?;
        // As `attachment_view` refuses a place past the texture's one level and slice.
        if level != 0 || slice != 0 || layers != 1 {
            let slice = if level != 0 || slice != 0 {
                slice
            } else {
                layers - 1
            };
            return Err(Error::Refused(Refusal::AttachmentPlace { level, slice }));
        }
        let core = &object.core;
        let (image, view) = resolving.attachment(core, format)?;
        let attachment = Attachment {
            view: view.view,
            held: Some(view),
            stays: false,
            noted: true,
            image,
            level: 0,
            layer: 0,
            layers: 1,
            volume: false,
            aspects: vk::ImageAspectFlags::COLOR,
            // Where each pass leaves it, for its copy (`pass::Resolve::from`): the general layout
            // under unified image layouts.
            home: core.home(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            extent: [d.width, d.height],
            format,
            word: None,
            samples: vk::SampleCountFlags::TYPE_1,
            linear: false,
            view_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
        };
        let texel = u64::from(unit.bytes);
        let copy = ResolveCopy::Bytes(ResolvedBytes {
            buffer,
            region,
            texel,
        });
        Ok((attachment, Some(copy)))
    }

    /// [`resolve_attachment`](Self::resolve_attachment) of a depth or stencil texture whose image,
    /// `image`, takes no attachment usage: the first `layers` layers of its resolve image for the
    /// level ([`DepthResolved`]), made where no pass made it yet, and the copy into the texture's
    /// level and slices.
    fn depth_resolve_attachment(
        &self,
        image: &Image,
        level: u32,
        slice: u32,
        layers: u32,
    ) -> Result<(Attachment, Option<ResolveCopy>), Error> {
        let object = self.object();
        let (d, count) = (&object.descriptor, slices(&object.descriptor));
        if level >= d.mipmap_level_count || slice >= count {
            return Err(Error::Refused(Refusal::AttachmentPlace { level, slice }));
        }
        if count - slice < layers {
            return Err(Error::Refused(Refusal::AttachmentPlace {
                level,
                slice: slice + layers - 1,
            }));
        }
        let core = &object.core;
        let extent = [(d.width >> level).max(1), (d.height >> level).max(1)];
        let held = if layers == 1 { 1 } else { count };
        let mut kept = lock(image.depth_resolved.get_or_init(Box::default));
        let at = (kept.iter()).position(|made| made.extent == extent && made.layers == held);
        let made = match at {
            Some(at) => &kept[at].image,
            None => {
                let image = depth_resolve_image(object, extent, held)?;
                kept.push(DepthResolved {
                    extent,
                    layers: held,
                    image,
                });
                &kept[kept.len() - 1].image
            }
        };
        let (_, view) = (made.views.first()).expect("a depth resolve image is made with its view");
        let attachment = Attachment {
            view: view.view,
            held: Some(Arc::clone(view)),
            stays: false,
            noted: self.notes_writes(),
            image: made.image,
            level: 0,
            layer: 0,
            // Every layer the view holds: each must be in the rendering's layout, resolved into or
            // not (`VUID-vkCmdDraw-None-09600`), and the pass moves the layers named here.
            layers: held,
            volume: false,
            aspects: image.aspects,
            // As a texture over a buffer's resolve image, above.
            home: core.home(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            extent,
            format: object.format,
            word: None,
            samples: vk::SampleCountFlags::TYPE_1,
            linear: false,
            view_usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        };
        let [first_level, first_layer] = TextureInner::base(object);
        let copy = ResolveCopy::Depth(ResolvedDepth {
            image: image.image,
            format: object.format,
            home: image.home,
            level: first_level + level,
            layer: first_layer + slice,
            layers,
            whole: image.aspects,
            aspects: image.aspects,
        });
        Ok((attachment, Some(copy)))
    }

    /// The stand-in of the texture's marked plane image for its attachment `a`, of `a`'s format
    /// and its level's size, and the stand-in's attachment view: the optimal image a pass that
    /// mixes the plane with another attachment renders or resolves into in the plane's place
    /// (`crate::pass`), made at the first such pass in that format (counted in
    /// [`Gauges::plane_stand_ins`](crate::Gauges::plane_stand_ins) and its bytes), kept with the
    /// plane for every later one and freed with it ([`StandIns`]).
    ///
    /// Err: what a 2D Private render target of the texture's pixel format and that size refuses
    /// as [`Device::new_texture`] makes it; [`Gap::RenderPass`] of [`RenderPassKind::TextureType`]
    /// where that render target's image is of another format than the attachment's;
    /// [`Error::Vulkan`] where its image or view cannot be made.
    fn stand_in(&self, a: &Attachment) -> Result<(Arc<AttachmentView>, vk::Image), Error> {
        let object = self.object();
        let stand_ins = (object.image_of())
            .and_then(|image| image.stand_ins.as_deref())
            .expect("a stand-in is asked only of a marked plane's attachment");
        let mut made = lock(&stand_ins.made);
        let kept = made.iter().find(|kept| kept.format == a.format);
        if let Some((view, kept)) = kept.and_then(|kept| Some((kept.view.as_ref()?, kept))) {
            return Ok((Arc::clone(view), kept.image));
        }
        let pixel_format = object.descriptor.pixel_format;
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, pixel_format, a.extent[0], a.extent[1]);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Private;
        let (shape, usage) = own_checks(&d)?;
        let core = &object.core;
        // A stand-in is rendered, resolved into and copied alone: it takes no sampled or storage
        // view, which `make` makes where the plan has one.
        let plan = Plan {
            sampled: None,
            storage: false,
            alias: None,
            ..plan(core, &d, usage, &shape)?
        };
        if plan.format != a.format {
            return Err(Error::Unsupported(Gap::RenderPass {
                kind: RenderPassKind::TextureType,
            }));
        }
        // SAFETY: the device is live, and the plan was checked against its image format query.
        let (image, backing, bytes, ..) = unsafe { make(core, &d, &shape, &plan, Bind::Pooled) }
            .map_err(|unmade| unmade.error(&d))?;
        core.counters.rise(Gauge::PlaneStandIns);
        core.counters.rise_by(Gauge::PlaneStandInBytes, bytes);
        let mut stand_in = StandIn {
            core: Arc::clone(core),
            format: plan.format,
            image,
            backing,
            bytes,
            view: None,
        };
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let identity = vk::ComponentMapping::default();
        let kind = vk::ImageViewType::TYPE_2D;
        // SAFETY: the image is bound, 2D of one level and layer, of the plan's format, with the
        // attachment usage that a render target's plan gives it; a refusal frees it as
        // `stand_in` drops.
        let view = unsafe { image_view(core, image, kind, a.format, identity, range, None) }?;
        let view = AttachmentView::whole(view, 1);
        stand_in.view = Some(Arc::clone(&view));
        made.push(stand_in);
        Ok((view, image))
    }

    /// Level 0 of slice 0 of its image, whatever part of it the texture is, as a render pass
    /// attachment.
    ///
    /// Err: as [`attachment_view`](TextureObject::attachment_view).
    fn first_attachment(&self) -> Result<Attachment, Error> {
        let whole = self.object();
        let whole = whole.view.as_ref().map_or(whole, |view| &view.parent);
        whole.attachment_view(0, 0, None, 1)
    }

    /// `level` and the `layers` slices from `slice` of the texture, or a 3D texture's depth plane
    /// `plane`, as a render pass attachment, as [`attachment`] views them, whatever its usage: the
    /// caller checked that its image has the attachment usage.
    ///
    /// Err: as [`attachment`] but [`Refusal::AttachmentUsage`].
    ///
    /// [`attachment`]: TextureObject::attachment
    fn attachment_view(
        &self,
        level: u32,
        slice: u32,
        plane: Option<u32>,
        layers: u32,
    ) -> Result<Attachment, Error> {
        let place = (level, slice, plane, layers);
        let kept = &self.object().attachments.first;
        if let Some((_, first)) = kept.get().map(|f| &**f).filter(|(at, _)| *at == place) {
            return Ok(first.clone());
        }
        let d = &self.object().descriptor;
        let gap = |kind| Err(Error::Unsupported(Gap::RenderPass { kind }));
        let plane = match (d.texture_type, plane) {
            (
                TextureType::Type2D
                | TextureType::Type2DArray
                | TextureType::Cube
                | TextureType::CubeArray
                | TextureType::Type2DMultisample
                | TextureType::Type2DMultisampleArray,
                _,
            ) => None,
            (TextureType::Type3D, Some(plane)) => Some(plane),
            _ => return gap(RenderPassKind::TextureType),
        };
        if level >= d.mipmap_level_count || slice >= slices(d) {
            return Err(Error::Refused(Refusal::AttachmentPlace { level, slice }));
        }
        // The pass's layers lie in the texture's slices from its own, or in a 3D texture's
        // level's depth from its plane (Vulkan's image mip level sizing:
        // `VUID-VkImageViewCreateInfo-image-02724`, `-subresourceRange-02725`); the last one past
        // them is refused, as Metal's validation layer stops it ("depth plane +
        // renderTargetArrayLength is 5, but the texture has a depth of 4 at mip level 0.").
        let (from, count) = match plane {
            Some(plane) => (plane, (d.depth >> level).max(1)),
            None => (slice, slices(d)),
        };
        if count.saturating_sub(from) < layers {
            return Err(Error::Refused(Refusal::AttachmentPlace {
                level,
                slice: from + layers - 1,
            }));
        }
        let [first_level, first_layer] = TextureInner::base(self.object());
        let (level_in_image, layer) = (first_level + level, first_layer + slice);
        // The view's first layer: the slice's, or a 3D image's depth plane. The attachment's
        // layer stays the slice's, the image's one layer of a 3D level, and its barriers name
        // that layer as `barrier_layers` does: each moves every plane of the level.
        let first = plane.unwrap_or(layer);
        // The type's check above refused a texture buffer.
        let image = self.object().imaged();
        // A view of another format than the image's renders where the format's features hold an
        // attachment. Where the image takes the feedback usage, the view keeps it and the sampled
        // usage too: a pass whose draw reads the attachment renders it in the feedback layout,
        // and Vulkan asks a view of an attachment with the feedback loop enabled for the
        // feedback usage, an attachment usage, and the sampled or input attachment usage
        // (`VUID-VkRenderingAttachmentInfo-imageView-10780`; Vulkan's "Non-Overlapping Access
        // Between Resources": the loop is enabled for an attachment in the feedback layout).
        let renders =
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        let looped = vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        // It keeps the input attachment usage too, where the image takes it: a render pass
        // object's subpass takes it as its own input (`crate::render_pass`).
        let inputs = renders | vk::ImageUsageFlags::INPUT_ATTACHMENT;
        let attachment_usage = |usage: vk::ImageUsageFlags| match usage.contains(looped) {
            true => usage & (inputs | looped | vk::ImageUsageFlags::SAMPLED),
            false => usage & inputs,
        };
        // A texture that renders through its word is viewed as the word's format, its image's
        // own, with the image's attachment usage, and the feedback and sampled usages where the
        // image takes them, each of which that format holds (`Plan`'s `attachment_word`:
        // `VUID-VkImageViewCreateInfo-usage-08931`, `-02274`).
        let word = self.object().attachment_word;
        let usage = match (word, self.object().views_usage) {
            (Some(_), _) => Some(attachment_usage(image.usage)),
            (None, None) => None,
            (None, Some(usage)) if usage.intersects(renders) => Some(attachment_usage(usage)),
            (None, Some(_)) => {
                return Err(Error::Unsupported(Gap::TextureFormat {
                    pixel_format: d.pixel_format,
                    cause: TextureFormatCause::ViewNotRendered,
                }))
            }
        };
        // On a device with the attachment feedback loop no read goes through an input attachment
        // (a device without it takes the render pass objects' own inputs form), so the view takes
        // no input attachment usage, whatever its image's, as a drawable's takes the usage its
        // consumer's swapchain gives it: under `dynamicRenderingLocalRead`, a rendering that does
        // not state its attachments' concurrent accesses takes every attachment whose layout and
        // view usage hold input attachment reads as both read and written in the rendering
        // (Vulkan's `VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR`, implied there),
        // for which a driver may prepare the image as each rendering begins.
        let input = vk::ImageUsageFlags::INPUT_ATTACHMENT;
        let usage = match usage.unwrap_or(image.usage) {
            viewed if self.object().core.capabilities.feedback_loop && viewed.contains(input) => {
                Some(viewed & !input)
            }
            _ => usage,
        };
        let format = word.map_or(self.object().format, |word| word.word_format().into());
        // SAFETY: the image is bound, of the texture's format or mutable with it listed, and lists
        // the word's format where the view is of it, holds the level and layers (the texture's own,
        // which lie in its image), or the level's depth planes (which lie in its depth, the check
        // above), of a 3D image of the attachment usage, which its plan made 2D-array-compatible
        // (`Plan::flags`), and has the attachment usage its render target usage or its resolves
        // gave it (the caller's check).
        let held = unsafe {
            (self.object()).kept_view(
                (image, format, usage),
                (level_in_image, first, layers),
                AttachmentOf::Texels,
            )
        }?;
        let attachment = Attachment {
            view: held.view,
            held: Some(held),
            stays: false,
            noted: self.notes_writes(),
            image: image.image,
            level: level_in_image,
            layer,
            layers,
            volume: plane.is_some(),
            aspects: image.aspects,
            home: image.home,
            extent: [(d.width >> level).max(1), (d.height >> level).max(1)],
            format,
            word,
            samples: vk::SampleCountFlags::from_raw(d.sample_count),
            linear: image.stand_ins.is_some(),
            view_usage: usage.unwrap_or(image.usage),
        };
        if kept.get().is_none() {
            let stays = Attachment {
                stays: true,
                ..attachment.clone()
            };
            // Of two threads the first sets it; the other's view stays in the list alone.
            let _ = kept.set(Box::new((place, stays)));
        }
        Ok(attachment)
    }

    /// Whether a command that writes it has memory to note beside its image: a buffer it lies
    /// over, or the block of the Shared heap it is placed in.
    fn notes_writes(&self) -> bool {
        self.over_buffer().is_some() || self.shared_block().is_some()
    }

    /// The second plane ([`Image`]'s `plane`) of `attachment`, this texture's attachment
    /// ([`attachment`](TextureObject::attachment)), as a render pass attachment of its own: the
    /// image view of the plane's level, of its format, kept with the texture as `attachment`'s
    /// is, within the same bound. `None` for a texture whose image holds no plane, or one whose
    /// plane a pass does not render (no `RenderTarget` usage, which `attachment` refuses).
    ///
    /// Err: [`Error::Vulkan`] where the view cannot be made.
    fn plane_attachment(&self, attachment: &Attachment) -> Result<Option<Attachment>, Error> {
        let object = self.object();
        let image = object.imaged();
        let Some(plane) = image.plane.as_ref() else {
            return Ok(None);
        };
        if !plane.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
            return Ok(None);
        }
        let place = (attachment.level, attachment.layer, attachment.layers);
        // SAFETY: the plane is bound, of its format, holds the texture's levels and layers,
        // `attachment`'s among them, and has the attachment usage.
        let held =
            unsafe { object.kept_view((plane, plane.format, None), place, AttachmentOf::Plane) }?;
        Ok(Some(Attachment {
            view: held.view,
            held: Some(held),
            stays: false,
            image: plane.image,
            aspects: plane.aspects,
            home: plane.home,
            format: plane.format,
            word: None,
            linear: false,
            volume: false,
            view_usage: plane.usage,
            ..*attachment
        }))
    }

    /// The unit its copies move, of its own image's texels; `None` where no copy is built. A
    /// texture of a format with a second plane of its own moves its colour words alone, as Metal's
    /// copies do, over a surface too, and a two-plane YCbCr one its luma plane, as Metal's copies
    /// between one and bytes do ([`Texture::chroma_place`] for those between two).
    fn unit(&self) -> Option<CopyUnit> {
        self.object().unit
    }

    /// The blocks its image is unpacked from, which each of its copies moves, with the image
    /// ([`blocks`]); `None` for a texture whose image is its contents.
    fn in_blocks(&self) -> Option<(&Blocks, &Image)> {
        let inner = self.object();
        inner.blocks().map(|blocks| (blocks, &**inner.imaged()))
    }

    /// The layout a copy names the texture's image in, for its role's transfer `layout`
    /// ([`Image::copy_layout`]): general for a texture over a buffer in place, `layout` for any
    /// other.
    fn copy_layout(&self, layout: vk::ImageLayout) -> vk::ImageLayout {
        self.object().imaged().copy_layout(layout)
    }

    /// The barrier that moves `placed` from home to the copy layout of the transfer `layout` for
    /// a copy's `access`, after every earlier command's writes.
    fn away(
        &self,
        placed: &Placed,
        layout: vk::ImageLayout,
        access: vk::AccessFlags2,
    ) -> vk::ImageMemoryBarrier2<'static> {
        TextureInner::away(self.object(), placed, layout, access)
    }

    /// The barrier that moves `placed` from home to `TRANSFER_DST_OPTIMAL` for a copy of `aspect`
    /// from a buffer into it, after every earlier command's writes: from undefined where the copy
    /// writes the whole subresource (`TextureInner::away_into`).
    fn away_into(
        &self,
        placed: &Placed,
        aspect: vk::ImageAspectFlags,
    ) -> vk::ImageMemoryBarrier2<'static> {
        TextureInner::away_into(self.object(), placed, aspect)
    }

    /// How a copy of `aspect` into `placed`, from another texture or a buffer, reaches the
    /// texture, as the copies over buffers read it (`crate::over`): whole where it writes every
    /// texel (`TextureInner::writes_whole`), but not a texture of two planes, whose second plane
    /// the copy leaves as it is; else its region alone.
    fn copied_into(&self, placed: &Placed, aspect: vk::ImageAspectFlags) -> Reached<'_> {
        let object = self.object();
        let ([x, y, _], [width, height, _]) = (placed.origin, placed.size);
        match object.writes_whole(placed, aspect) && object.plane_texture().is_none() {
            true => Reached::Whole(object),
            false => Reached::Part(object, [x, y, x + width, y + height]),
        }
    }

    /// The barrier that moves `placed` back home from the copy layout of the transfer `layout`
    /// once a copy has run, its writes visible to every later command.
    fn back(&self, placed: &Placed, layout: vk::ImageLayout) -> vk::ImageMemoryBarrier2<'static> {
        TextureInner::back(self.object(), placed, layout)
    }

    /// A command buffer presents the drawable: it is the runtime's, acquired, from now presented
    /// by that command buffer. Returns the acquisition generation.
    ///
    /// Err: [`Refusal::NotDrawable`]; [`Refusal::DrawableNotAcquired`].
    fn present_turn(&self) -> Result<u64, Error> {
        let drawable = self
            .object()
            .drawable()
            .ok_or(Error::Refused(Refusal::NotDrawable))?;
        let mut state = lock(&drawable.turn);
        if state.turn != Turn::Acquired {
            return Err(Error::Refused(Refusal::DrawableNotAcquired));
        }
        state.turn = Turn::Presenting;
        Ok(state.generation)
    }

    /// The command buffer that presents the drawable was dropped uncommitted: it is acquired
    /// again, for another present, if `generation` still matches the pending present.
    fn unpresent(&self, generation: u64) {
        if let Some(drawable) = self.object().drawable() {
            let mut state = lock(&drawable.turn);
            if state.turn == Turn::Presenting && state.generation == generation {
                state.turn = Turn::Acquired;
            }
        }
    }

    /// The command buffer that presents the drawable is committed: the image is the presentation
    /// engine's once that command buffer has run, in the present layout.
    fn presented(&self, generation: u64) {
        if let Some(drawable) = self.object().drawable() {
            let mut state = lock(&drawable.turn);
            if state.turn == Turn::Presenting && state.generation == generation {
                state.turn = Turn::Engine;
                state.generation = state.generation.wrapping_add(1);
            }
        }
    }

    /// The move of its whole image from home to the present layout, after every earlier command's
    /// writes. It delays nothing after it: the present's semaphore wait and its own visibility
    /// operations order the presentation engine's reads (Vulkan's note on `VkPresentInfoKHR`).
    fn present_barrier(&self) -> vk::ImageMemoryBarrier2<'static> {
        let image = self.object().imaged();
        let present = vk::ImageLayout::PRESENT_SRC_KHR;
        moved(image.image, whole(image.aspects), image.home, present)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::NONE)
    }

    /// Its id as bytes, which a pass's attachments and the copies over buffers name it by: a
    /// texture over a buffer in place's is the buffer's, as the two are the same bytes and a use
    /// of either is a use of both.
    fn hazard_id(&self) -> u32 {
        match &self.object().named {
            Some(named) if named.form == Form::InPlace => named.buffer.id(),
            _ => self.object().id,
        }
    }

    /// Of a texture over a buffer in place, its rows there; `None` for any other texture.
    fn rows_in_place(&self) -> Option<TexelRowBytes> {
        let inner = self.object();
        let named = (inner.named.as_ref()).filter(|named| named.form == Form::InPlace)?;
        let (unit, d) = (inner.unit?, &inner.descriptor);
        Some(TexelRowBytes {
            start: named.place.offset,
            pitch: named.place.bytes_per_row,
            len: u64::from(d.width) * u64::from(unit.bytes),
            count: u64::from(d.height),
            texel: unit.bytes,
        })
    }

    /// The bytes its texels lie in, as a pass tells its attachments and the textures its draws
    /// read apart.
    fn texel_bytes_in(&self) -> TexelBytes {
        TexelBytes {
            hazard: self.hazard_id(),
            rows: self.rows_in_place(),
        }
    }

    /// Of a texture in place over a buffer, the bytes from its first texel's to its last one's;
    /// `None` for any other texture.
    fn texels_span(&self) -> Option<Span> {
        let (rows, span) = (self.rows_in_place()?, self.in_place_span()?);
        let start = span.start + rows.start;
        let end = start + rows.pitch * rows.count.saturating_sub(1) + rows.len;
        Some(Span { start, end, ..span })
    }

    /// Of a texture in place over a buffer, the memory a command reaches through it, as the copies
    /// over buffers track it (`crate::over`): its buffer's, whole, as for
    /// [`hazard_id`](Self::hazard_id); `None` for any other texture.
    fn in_place_span(&self) -> Option<Span> {
        let named = self.object().named.as_ref()?;
        (named.form == Form::InPlace).then(|| named.buffer.span())
    }

    /// Its id in the compute encoders' hazard sets: its heap's where the consumer placed it in a
    /// heap ([`Device::new_heap_texture`]), its surface's for an exported surface's plane in place
    /// and its views, its buffer's there for one in place over a
    /// buffer, and [`hazard_id`](Self::hazard_id) elsewhere.
    fn tracked_id(&self) -> u32 {
        match (&self.object().heap, &self.object().named) {
            (Some(heap), _) => heap.get(),
            (None, Some(named)) if named.form == Form::InPlace => named.buffer.tracked_id(),
            _ => self.object().id,
        }
    }

    /// A dispatch may use it from here on: whether the bytes of the buffer it lies over belong to
    /// one a dispatch used before it too ([`Buffer::used`](BufferObject::used)).
    fn used(&self) -> bool {
        self.over_buffer().is_some_and(|buffer| buffer.used())
    }

    /// Of a texture in place over a buffer, the ids of the older buffers its buffer lies over
    /// ([`Buffer::older`](BufferObject::older)).
    fn older(&self) -> &[u32] {
        match &self.object().named {
            Some(named) if named.form == Form::InPlace => named.buffer.older(),
            _ => &[],
        }
    }

    /// Where it is made for shader writes (`ShaderWrite`, `BlockWritesOnly` or Metal's unknown
    /// usage, [`usage_taken`]) but has no storage element at its resource ID's index, which
    /// shaders write it and read it as storage through (`Arrays::place_texture`): none at all, or
    /// its storage alias's views alone ([`alias`](Self::alias)), which only a slot of a variant
    /// that declares the alias reaches: its pixel format, which [`Gap::StorageElement`] names.
    /// Never a multisampled texture, which no shader writes (`multisampled`).
    fn unstored(&self) -> Option<PixelFormat> {
        let d = &self.object().descriptor;
        let written =
            usage_taken(d).contains(TextureUsage::SHADER_WRITE) && !multisampled(d.texture_type);
        (written && !self.object().stores()).then_some(d.pixel_format)
    }

    /// Whether a function's write of it through a slot leaves its texels as they are: a 4:2:0
    /// two-plane YCbCr texture held as its planes, which a kernel on an Apple M3 Max (macOS 27.0.1)
    /// writes nothing to and completes (the conformance cases `two-plane-usage-*`). The storage
    /// element at its index is a null descriptor, whose writes Vulkan discards. An 8-bit 4:4:4
    /// one's write stores into both planes ([`TextureInner::stored_plane`]). A 4:2:2 or 10-bit
    /// 4:4:4 one's is [`Gap::StorageElement`], neither built nor recorded on Metal.
    fn discards_writes(&self) -> bool {
        let inner = self.object();
        let halved = (formats::ycbcr_format(inner.descriptor.pixel_format))
            .is_some_and(|f| f.subsampling == ChromaSubsampling::Chroma420);
        inner.held_as_planes() && halved
    }

    /// Its storage alias, where it is written through one ([`Plan`]'s `alias`): a function's
    /// write, or `read_write` read, at a slot bound to it runs a variant that declares the slot
    /// as the alias and converts there (`LoweringInputs::storage_images`), which reads the
    /// alias's views from the run of level elements the slot's push names.
    fn alias(&self) -> Option<StorageAlias> {
        self.object().alias
    }

    /// How a function's `read_write` read, and its writes there, reach it at a slot, where its own
    /// storage views are not read without a format ([`Plan`]'s `read_form`): a variant declares
    /// the slot by this form's format and, where that is not its own, reads the form's views from
    /// the run of level elements the slot's push names.
    fn read_form(&self) -> Option<StorageAlias> {
        self.object().read_form
    }

    /// Its `read_form` where that is a view of another format than its own.
    fn read_alias(&self) -> Option<StorageAlias> {
        (self.read_form()).filter(|form| form.format != self.object().format)
    }

    /// The raw-code conversion of an integer-backed photo plane. A precompiled function
    /// cannot select this variant.
    fn sampled_codes(&self) -> Option<AliasForm> {
        if self.emulation() != FormatEmulation::ExtendedRange {
            return None;
        }
        padded_plane(self.descriptor().pixel_format).map(AliasForm::Codes)
    }

    fn conversion_gap(&self) -> Error {
        unconverted(self.descriptor().pixel_format)
    }

    /// Whether it is a view with a storage element through the storage usage its image took for
    /// the view's format alone (`View`'s `extended`), which
    /// [`Metrics::extended_view_dispatches`](crate::Metrics::extended_view_dispatches) counts.
    fn extended_view(&self) -> bool {
        (self.object().view.as_ref()).is_some_and(|view| view.extended)
    }

    /// Whether it is a texture of `GBGR422` or `BGRG422`, held as its bytes, which only a
    /// function lowered for it reads as Metal's texels (`LoweringInputs::chroma_pairs`).
    fn chroma_pairs(&self) -> bool {
        self.object().emulation == FormatEmulation::ChromaPairs
    }

    /// Whether it is a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` that shaders may read, whose colours only a
    /// function lowered for it decodes (`LoweringInputs::xr_srgb_slots`).
    fn xr_srgb(&self) -> bool {
        self.object().holds_xr_srgb()
    }

    /// Whether it is a texture held in two planes whose texels go through the sRGB curve, which
    /// only a function lowered for one decodes (`LoweringInputs::two_plane_srgb`).
    fn srgb_planes(&self) -> bool {
        self.object().holds_srgb_planes()
    }

    /// Whether it is an extended-range texture whose codes the map takes to Metal's values
    /// ([`TextureInner::holds_codes`]).
    fn codes(&self) -> bool {
        self.object().holds_codes()
    }

    /// Whether it is an extended-range texture of any form, past whose edge the device blends a
    /// border in as a code, which only a function lowered for it reads as Metal's border
    /// (`LoweringInputs::extended_borders`).
    fn blends_codes(&self) -> bool {
        let object = self.object();
        object.holds_codes() || object.holds_xr_srgb() || object.holds_extended_planes()
    }

    /// Whether it is a texture of a format Metal holds in two planes whose second plane is its
    /// element of set 2, which only a function lowered for it reads
    /// (`LoweringInputs::two_plane_slots`).
    fn two_plane(&self) -> bool {
        self.object().two_plane
    }

    /// Where it has a storage element the device cannot write without a format: a texture buffer
    /// whose format's buffer features lack `VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT`
    /// ([`Texels`]' `writes`). An image has a storage view only where its format has the bit
    /// (`form`). Its pixel format, which [`Gap::StorageElement`] names.
    fn unwritten(&self) -> Option<PixelFormat> {
        let inner = self.object();
        match &inner.body {
            Body::Texels(texels) if texels.elements[1] && !texels.writes => {
                Some(inner.descriptor.pixel_format)
            }
            _ => None,
        }
    }

    /// Where it has a storage element the device cannot read without a format, which shaders read
    /// it as storage through (`access::read_write`): its views' format lacks
    /// `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT` ([`Plan`]'s `storage_reads`, taken at
    /// its make). Its pixel format, which [`Gap::StorageElement`] names.
    fn unread(&self) -> Option<PixelFormat> {
        let inner = self.object();
        (inner.stores() && !inner.storage_reads).then_some(inner.descriptor.pixel_format)
    }

    /// What a write of it through its resource ID lacks. A padded 10-bit plane has both an alias,
    /// which a slot's variant writes through, and, where the device writes its unsigned format
    /// without a format ([`Plan::padded_storage`]), a storage element a function lowered under
    /// `LoweringInputs::padded_handles` reaches; any other texture's is
    /// [`storage_gap`](Self::storage_gap)'s.
    fn handle_write_gap(&self) -> Option<StorageGap> {
        if self.sampled_codes().is_some() && self.object().stores() {
            return None;
        }
        self.storage_gap(true, false)
    }

    /// What a function's storage use of it lacks ([`Gap::StorageElement`] but its slot): an
    /// element its resource ID names, where it is written through its storage alias
    /// ([`alias`](Self::alias)), which only a slot of a variant that declares the alias reaches;
    /// no storage element ([`unstored`](Self::unstored)), a view's for the image the device did not
    /// make extended for it apart (`View`'s `unextended`), or one the device cannot write without a
    /// format where `write` (a write without a format, [`unwritten`](Self::unwritten)), or read
    /// without one where `read` (a storage read without a format, [`unread`](Self::unread)). A
    /// texture held as its two planes, which a slot writes, has none to read
    /// ([`TextureInner::stored_plane`]).
    fn storage_gap(&self, write: bool, read: bool) -> Option<StorageGap> {
        let case = if read && self.object().stored_plane().is_some() {
            StorageElementCase::Absent
        } else if self.alias().is_some() {
            StorageElementCase::SlotAlias
        } else if self.unstored().is_some() {
            match &self.object().view {
                Some(view) if view.unextended => StorageElementCase::Unextended,
                _ => StorageElementCase::Absent,
            }
        } else if write && self.unwritten().is_some() {
            StorageElementCase::WriteWithoutFormat
        } else if read && self.unread().is_some() {
            StorageElementCase::ReadWithoutFormat
        } else {
            return None;
        };
        Some(StorageGap {
            pixel_format: self.object().descriptor.pixel_format,
            case,
            backing: self.backing(),
        })
    }

    /// What holds its texels: a buffer's bytes for a texture buffer and a texture over a buffer
    /// (in place or through the image the runtime copies them into), else what holds its image; a
    /// heap's own texture buffer's are its heap's, as Metal answers its `buffer` with nil; a
    /// view's are its parent's.
    fn backing(&self) -> TextureBacking {
        let inner = self.object().root();
        let over_buffer = inner.named.is_some();
        match &inner.body {
            Body::Texels(_) if inner.heap.is_some() => TextureBacking::Texture,
            _ if over_buffer => TextureBacking::Buffer,
            Body::Texels(_) => TextureBacking::Buffer,
            Body::Image(image) => match (&image._under, image.backing) {
                (Some(Under::Buffer { .. }), _) => TextureBacking::Buffer,
                (Some(Under::Surface { d3d11: true, .. }), _) => TextureBacking::D3d11,
                (Some(Under::Surface { .. }), _) => TextureBacking::SurfacePlane,
                (_, Backing::Drawable) => TextureBacking::Drawable,
                _ => TextureBacking::Texture,
            },
        }
    }

    /// Whether it reads through a swizzle other than each channel's own.
    fn swizzled(&self) -> bool {
        TextureInner::reads(self.object()) != TextureSwizzleChannels::DEFAULT
    }

    /// Whether a draw takes its resource ID from it and nothing else, at a slot a function only
    /// reads ([`TextureInner`]'s `plain`).
    fn plain(&self) -> bool {
        self.object().plain
    }

    /// Whether it would be [`plain`](Self::plain) but that it lies over a buffer, in place or in an
    /// image of its own.
    fn plain_over(&self) -> bool {
        self.object().plain_over
    }

    /// The usage a function's use of it at a texture slot asks of it
    /// (`crate::pipeline::slot_usage`, [`Refusal::TextureUsageAtSlot`]): its descriptor's, Metal's
    /// unknown usage as the four uses Metal answers for it, and `BlockWritesOnly` with
    /// `ShaderWrite` beside it, whose write Metal's validation passes ([`usage_taken`]). A view's descriptor reports its base
    /// texture's usage, a view made with a swizzle included, whose write runs and stores the
    /// texels unswizzled (the runtime's known gap of swizzles), where Metal answers such a view's
    /// usage as `ShaderRead` and `PixelFormatView` alone and its validation stops the write.
    fn metal_usage(&self) -> TextureUsage {
        usage_taken(&self.object().descriptor)
    }

    /// The uses a function's slot may make of it ([`metal_usage`](Self::metal_usage)), a read
    /// among them where its element reads it though its usage does not ask it (`crate::away`).
    fn uses(&self) -> TextureUsage {
        let read = || {
            self.read_elsewhere()
                .is_none_or(|sampled| !sampled.linked())
        };
        match self.object().unasked {
            Some(_) if read() => self.metal_usage() | TextureUsage::SHADER_READ,
            _ => self.metal_usage(),
        }
    }

    /// Its image, where its element names another layout than its home ([`unasked`]).
    fn read_elsewhere(&self) -> Option<crate::away::Sampled> {
        let object = self.object();
        let read = object.unasked?;
        let image = object.image_of()?;
        (read != image.home).then(|| crate::away::Sampled {
            image: image.image,
            whole: self.whole(),
            home: image.home,
            read,
            place: object.place.clone(),
        })
    }

    /// For the device tests: the same, where an encoder that samples it moves the image from home
    /// first (`crate::away`): not in a heap where another placement's bytes meet its, whose write
    /// leaves the image in no layout.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn sampled_away(&self) -> Option<crate::away::Sampled> {
        self.read_elsewhere().filter(|sampled| !sampled.linked())
    }

    /// Notes a `use_resource` declaration of `access`
    /// ([`TextureInner::note_declared_read`]).
    fn declared(&self, access: Access) {
        if access.reads() {
            self.object().note_declared_read();
        }
    }

    /// Whether a `use_resource` declaration of `access` declares a read of it that finds its
    /// sampled element null ([`Metrics::unread_texture_declarations`](crate::Metrics)): it was made
    /// without `ShaderRead` usage and has none all the same, and the declaration is not of a write
    /// it was made for.
    fn declared_unread(&self, access: Access) -> bool {
        let usage = self.uses();
        access.reads()
            && !usage.contains(TextureUsage::SHADER_READ)
            && !(access.writes() && usage.contains(TextureUsage::SHADER_WRITE))
    }

    /// Its level count as a function's `get_num_mip_levels` of a storage texture and the bounds of
    /// its levels read it (`PushField::TextureLevels`): its own where shaders reach it at an
    /// index, else 0, as nil's, whose resource ID it pushes.
    fn level_count(&self) -> u32 {
        let inner = self.object();
        match inner.index {
            Some(_) => inner.descriptor.mipmap_level_count,
            None => 0,
        }
    }

    /// Its first level's width in bits 0-15 and its height in bits 16-31, as a function reads a
    /// slot's size (`PushField::TextureSize`): its own where shaders reach it at an index, else 0,
    /// as nil's, whose resource ID it pushes.
    fn size_word(&self) -> u32 {
        let inner = self.object();
        let [width, height] =
            [inner.descriptor.width, inner.descriptor.height].map(|side| side.min(0xffff));
        match inner.index {
            Some(_) => width | height << 16,
            None => 0,
        }
    }

    /// The first element of the run of set 1's storage-texture array that holds its levels
    /// (`PushField::TextureLevelBase`): its run of level elements where it holds one
    /// ([`hold_levels`](Self::hold_levels)), else its own index, whose storage element is its one
    /// level, and 0, nil's, where shaders reach it at no index. A dispatch or a draw that pushes
    /// it held the texture's run first. Of a slot read as storage (`read`), the run of its
    /// `read_form`'s views where those are of another format.
    fn level_base(&self, read: bool) -> u32 {
        let inner = self.object();
        let run = match inner.stored_plane() {
            Some(_) => (inner.root().planes.as_ref()).and_then(|planes| planes.store_run.get()),
            None if read && self.read_alias().is_some() => inner.read_levels.get(),
            None => inner.levels.get(),
        };
        match run {
            Some(run) => run.first,
            None => inner.index.map_or(0, |(index, _)| index),
        }
    }

    /// The first element of the run of the same array that holds its levels' 64-bit views
    /// (`PushField::TextureWordBase`), 0, nil's, where it holds none
    /// ([`hold_levels`](Self::hold_levels)). A dispatch or a draw that pushes it held the run first.
    fn word_base(&self) -> u32 {
        self.object().words.get().map_or(0, |run| run.first)
    }

    /// The memory of its texels, where it is a texture buffer shaders reach at an index
    /// (`PushField::TexelBufferMemory`): the address of the first in the bytes they reach of its
    /// buffer, low word first, its width in texels and 0; zeros, nil's, for any other texture.
    fn texel_memory(&self) -> [u32; 4] {
        let inner = self.object();
        match (&inner.body, &inner.named, inner.index) {
            (Body::Texels(_), Some(named), Some(_)) => {
                let at = named.buffer.gpu_address() + named.place.offset;
                [at as u32, (at >> 32) as u32, inner.descriptor.width, 0]
            }
            _ => [0; 4],
        }
    }

    /// Its run of set 1's level elements, taken where it has more than one level or is written
    /// through its storage alias ([`StorageAlias`]), shaders reach it at an index, and it holds
    /// none yet (`Arrays::place_levels`): a storage view of each of its levels at the run's
    /// elements, where it has a storage element or an alias (the alias's views); none where it has
    /// neither, so its run reads and writes as nil does. The first element holds the very view its
    /// storage element holds ([`TextureInner::storage_view`]), as a function may reach its first
    /// level through both, and an RTX 2080 reads through one view what a texel held before another
    /// thread of the threadgroup wrote it through another, whatever barrier of the threadgroup
    /// stands between (docs/runtime/TEXTURE-GAPS.md). Made at the first dispatch or draw that binds
    /// it to a slot written or read at a level other than the constant 0, or through its alias, and
    /// given back as it goes; a later bind makes nothing. Of a slot read as storage (`read`), the
    /// run of its `read_form`'s views where those are of another format, whatever its count of
    /// levels. For `views` of 64 bits, the run that holds those ([`word_run`](Self::word_run)),
    /// which texture slot `slot` asks of the texture it holds. A 4:4:4 texture held as its planes
    /// has one level, and its run is its planes' ([`TextureInner::planes_run`]).
    ///
    /// Err: [`Gap::StorageElement`] of `StorageElementCase::WholeWords` where it has no such views,
    /// and of `StorageElementCase::LowerLevelWords` where the driver updates another level through them;
    /// [`Limit::LevelElements`] where no free run holds its levels, or it has 16, as many as
    /// the longest run, whose last element stays null (`crate::arrays::STORAGE_NULL`);
    /// [`Error::Vulkan`] where a view cannot be made.
    fn hold_levels(&self, views: LevelViews, read: bool, slot: u32) -> Result<(), Error> {
        match views {
            LevelViews::Own => self.level_run(self.read_alias().filter(|_| read)).map(drop),
            LevelViews::Words => {
                let gap = StorageGap {
                    pixel_format: self.object().descriptor.pixel_format,
                    case: StorageElementCase::WholeWords,
                    backing: self.backing(),
                };
                let held = self.word_run(Some(slot))?.map(drop);
                held.ok_or_else(|| gap.refused(Some(slot)))
            }
        }
    }

    /// Whether a function lowered under `LoweringInputs::alias_handles` writes it through its
    /// resource ID: it is written through its storage alias and shaders reach it at an index. Its
    /// storage element, null until the first ask, then names the alias's view of its first level,
    /// for the texture's life. A padded plane's codes go through its own element
    /// (`LoweringInputs::padded_handles`), and a texture held as its two planes, which no one
    /// element stores, is written through a slot alone.
    ///
    /// Err: as [`hold_levels`](Self::hold_levels).
    fn stores_by_handle(&self) -> Result<bool, Error> {
        let inner = self.object();
        let (Some(_), Some(at), None) = (inner.alias, inner.index, self.sampled_codes()) else {
            return Ok(false);
        };
        if inner.stored_plane().is_some() {
            return Ok(false);
        }
        let Some(run) = self.level_run(None)? else {
            return Ok(false);
        };
        run.stored.ensure(|| {
            let core = &inner.core;
            // SAFETY: the view is the run's, which lives until the texture's drop vacates the
            // index, and is of the texture's image, in the general layout whenever work uses its
            // storage views; the element is null until here, so no pending work uses it but by a
            // resource ID of a write no program declared.
            unsafe { (core.arrays).place_stored(&core.device, at, run.views[0]) };
            Ok::<_, Error>(())
        })?;
        Ok(true)
    }

    /// Whether functions store at levels of it other than the first through its resource ID: it has
    /// more than one level and a storage element, or a storage alias that holds one, and shaders
    /// reach it at an index.
    fn stores_levels(&self) -> bool {
        let inner = self.object();
        inner.descriptor.mipmap_level_count > 1
            && inner.index.is_some()
            && (inner.stores() || inner.alias.is_some())
    }

    /// Names its run of level elements, taken as [`hold_levels`](Self::hold_levels) takes it, in the
    /// textures' level table (`crate::index_tables`), once, where it stores levels
    /// ([`stores_levels`](Self::stores_levels)): a function that reads or writes a storage texture
    /// through a handle at a level other than the constant 0 finds the run there. Any other
    /// texture's entry is 0, one level. Such a function reaches level 0 through the texture's own
    /// element, which so holds its view by then, a storage alias's too
    /// ([`stores_by_handle`](Self::stores_by_handle)). For `views` of 64 bits, the run that holds
    /// those in their own table: a function that updates a `ulong` texel through a handle finds
    /// every level there, the first too, and none of a texture without them.
    ///
    /// Err: as [`hold_levels`](Self::hold_levels).
    fn name_levels(&self, views: LevelViews) -> Result<(), Error> {
        let run = match views {
            LevelViews::Own if !self.stores_levels() => None,
            LevelViews::Own => self.level_run(None)?,
            LevelViews::Words => self.word_run(None)?,
        };
        let inner = self.object();
        let (Some(at), Some(run)) = (inner.index, run) else {
            return Ok(());
        };
        if views == LevelViews::Own {
            self.stores_by_handle()?;
        }
        run.named.ensure(|| {
            // An entry written where there is no table would be lost.
            index_tables::address(&inner.core, views.table())?;
            // A run holds 15 levels at most.
            let entry = HandleLevels::of(run.first, run.levels as u8);
            inner.core.arrays.name_levels(views.table(), at, entry);
            Ok::<_, Error>(())
        })?;
        Ok(())
    }

    /// Its run of level elements that holds the 64-bit view of each of its levels, taken once, where
    /// its image lists that format ([`word_views`]) and shaders reach it at an index; `None` for any
    /// other texture. Texture slot `slot` asks for it, or a function that takes it from an argument
    /// buffer, `None`.
    ///
    /// Err: as [`hold_levels`](Self::hold_levels). A view that starts at a later level is refused where
    /// the driver-bug row `DriverBug::WordAtomicLevels` applies, whatever the function does with the texture:
    /// what it updates through an argument buffer the runtime cannot tell.
    fn word_run(&self, slot: Option<u32>) -> Result<Option<&LevelRun>, Error> {
        let inner = self.object();
        let held = inner.format == vk::Format::R32G32_UINT
            && inner.descriptor.usage.contains(TextureUsage::SHADER_ATOMIC)
            && (inner.image_of()).is_some_and(|image| image.view_formats.contains(&WORD_TEXELS))
            && inner.storage_view().is_some();
        if !held || inner.index.is_none() {
            return Ok(None);
        }
        let [level, _] = self.base();
        if level > 0
            && inner
                .core
                .has_bug(crate::floor::DriverBug::WordAtomicLevels)
        {
            let gap = StorageGap {
                pixel_format: inner.descriptor.pixel_format,
                case: StorageElementCase::LowerLevelWords,
                backing: self.backing(),
            };
            return Err(gap.refused(slot));
        }
        let run = inner.words.ensure(|| {
            let levels = inner.descriptor.mipmap_level_count;
            let views = inner.level_views((LevelViews::Words, None), 0..levels)?;
            self.place_run(levels, None, views)
        });
        run.map(Some)
    }

    /// Places a run of level elements that holds `own`, the texture's own storage view of its first
    /// level, where it is given, and then `views`, the run's own.
    ///
    /// Err: [`Limit::LevelElements`]; `views` are destroyed.
    fn place_run(
        &self,
        levels: u32,
        own: Option<vk::ImageView>,
        views: Vec<vk::ImageView>,
    ) -> Result<LevelRun, Error> {
        let core = &self.object().core;
        let held: Vec<_> = own.into_iter().chain(views.iter().copied()).collect();
        // SAFETY: each view is live, of the device and of the texture's image, which is in the
        // general layout whenever work uses its storage views, until the texture's drop gives
        // back the run before its views, its own storage view among them.
        let placed = match levels < crate::floor::LEVEL_RUN {
            true => unsafe {
                (core.arrays).place_levels(&core.device, &core.counters, levels, &held)
            },
            false => Err(Error::Limit(Limit::LevelElements {
                max: crate::floor::LEVEL_ELEMENTS,
            })),
        };
        match placed {
            Ok(first) => Ok(LevelRun {
                first,
                levels,
                views,
                stored: Made::default(),
                named: Made::default(),
            }),
            Err(error) => {
                // SAFETY: nothing used the views.
                unsafe { destroy_views(&core.device, views) };
                Err(error)
            }
        }
    }

    /// Its run of level elements ([`hold_levels`](Self::hold_levels)), or that of the views of
    /// `read`, its `read_alias`, `None` where it takes none.
    ///
    /// Err: as [`hold_levels`](Self::hold_levels).
    fn level_run(&self, read: Option<StorageAlias>) -> Result<Option<&LevelRun>, Error> {
        let inner = self.object();
        let levels = inner.descriptor.mipmap_level_count;
        let form = read.or(inner.alias);
        if (levels < 2 && form.is_none()) || inner.index.is_none() {
            return Ok(None);
        }
        if inner.stored_plane().is_some() {
            return inner.planes_run().map(Some);
        }
        let held = match read {
            Some(_) => &inner.read_levels,
            None => &inner.levels,
        };
        let run = held.ensure(|| {
            let own = inner.storage_view().filter(|_| read.is_none());
            // A texture with a storage alias has a view of its own only where the alias's format is
            // its own (`Plan::padded_storage`), so a run holds views of one format.
            debug_assert!(own.is_none() || form.is_none_or(|form| form.format == inner.format));
            let views = match own.is_some() || form.is_some() {
                true => inner.level_views((LevelViews::Own, form), own.map_or(0, |_| 1)..levels)?,
                false => Vec::new(),
            };
            self.place_run(levels, own, views)
        });
        run.map(Some)
    }

    /// How Metal's bicubic filter treats its texels, under the swizzle it is sampled through
    /// (`metal::format::bicubic_texels_word`): `None` for a format with no such treatment.
    fn bicubic_texels(&self) -> Option<u32> {
        let inner = self.object();
        bicubic_texels_word(inner.descriptor.pixel_format, inner.reads())
    }

    /// Of a texture in place over a buffer, where its texels lie in the bytes shaders reach (a
    /// Managed buffer's device copy, where it has one); `None` for any other texture.
    fn in_place(&self) -> Option<Rows> {
        let named = (self.object().named.as_ref()).filter(|named| named.form == Form::InPlace)?;
        let place = named.place;
        let (buffer, at) = named.buffer.device_range();
        Some(Rows {
            buffer,
            offset: at + place.offset,
            pitch: place.bytes_per_row,
        })
    }

    /// Where its image's memory lies in the bytes commands reach a block the consumer holds
    /// through, which other resources there may share: in place over a buffer, from its first
    /// texel ([`in_place`](Self::in_place)); placed in a heap ([`Device::new_heap_texture`]),
    /// its range there, whose texels the device lays out as it chooses. `None` for any other
    /// texture, a texture buffer among them.
    fn bound(&self) -> Option<crate::blit::Span> {
        let image = self.object().image_of()?;
        let (buffer, base) = match &image._under {
            Some(Under::Heap {
                block,
                at: Some(at),
            }) => block.memory.range(*at),
            _ => self.in_place().map(|rows| (rows.buffer, rows.offset))?,
        };
        Some(crate::blit::Span {
            buffer,
            base,
            len: image.bytes,
        })
    }

    /// Whether its image's memory is reached through that image alone: neither placed in a heap,
    /// nor over a buffer in place, nor a surface's plane or another import's or export's.
    fn memory_alone(&self) -> bool {
        (self.object().image_of()).is_some_and(|image| image._under.is_none())
    }

    /// How many levels its image has, a view's parent's, where its memory is reached through that
    /// image alone ([`memory_alone`](Self::memory_alone)).
    fn levels_alone(&self) -> Option<u32> {
        (self.memory_alone()).then(|| self.object().root().descriptor.mipmap_level_count)
    }

    /// The Shared memory of the buffer it lies over or names the bytes of, where it has one
    /// ([`BufferObject::shared_range`]), or of its image's bytes in a heap's block, where it is
    /// placed in a Shared heap's (on a device with unified memory, [`Device::new_heap_texture`]):
    /// what the flushes and invalidates of Shared memory name (`crate::coherence`).
    fn shared_range(&self, atom: u64) -> Option<crate::coherence::Range> {
        if let Some(named) = &self.object().named {
            return named.buffer.shared_range(atom);
        }
        let (block, at) = self.object().heap_place()?;
        let len = self.object().imaged().bytes;
        crate::coherence::Range::of_block(&block.memory, at, len, atom)
    }

    /// The block of the Shared memory a command that writes it writes: the Shared buffer's it
    /// lies over ([`BufferObject::shared_block`]), or the Shared heap's its image is placed in
    /// (`crate::CommandBuffer::wrote_block`).
    fn shared_block(&self) -> Option<crate::memory::BlockId> {
        if let Some(named) = &self.object().named {
            return named.buffer.shared_block();
        }
        let (block, _) = self.object().heap_place()?;
        (block.memory.class == MemoryClass::Shared).then_some(block.memory.id)
    }

    /// Whether the host reads the GPU's writes to it with no copy: a texture in place over a
    /// Shared buffer.
    fn host_reads(&self) -> bool {
        match &self.object().named {
            Some(named) => named.form == Form::InPlace && named.buffer.is_shared(),
            None => false,
        }
    }

    /// Whether it is a texture over a buffer of no device copy in an image of its own, which the
    /// submissions copy into and back by the Shared rules (`crate::over`): its form and its
    /// buffer's, read, nothing worked out.
    fn copied_shared(&self) -> bool {
        (self.object().named.as_ref()).is_some_and(|named| {
            matches!(named.form, Form::Copied(_)) && named.buffer.held().1.is_none()
        })
    }

    /// The buffer it lies over, in any form: a texture made over a buffer, a view of one, a
    /// texture buffer. An encoder that names it names that buffer (`crate::capture::Names`).
    fn over_buffer(&self) -> Option<&Arc<BufferInner>> {
        self.object().named.as_ref().map(|named| &named.buffer)
    }

    /// Its rows, where a kernel may read, write and size it as rows of its buffer ([`TexelRows`]),
    /// and the buffer: a texture over a buffer in an image of its own for its pitch, not a view.
    fn texel_rows(&self) -> Option<(&TexelRows, &Arc<BufferInner>)> {
        let inner = self.object();
        let rows = inner.rows.as_ref()?;
        inner.named.as_ref().map(|named| (rows, &named.buffer))
    }

    /// Of a texture over a Managed buffer's device copy in an image of its own, which Metal's
    /// Managed events owe copies (`crate::over::ManagedOvers`): the buffer.
    fn managed_over(&self) -> Option<&Arc<BufferInner>> {
        let named =
            (self.object().named.as_ref()).filter(|named| matches!(named.form, Form::Copied(_)))?;
        named.buffer.held().1.map(|_| &named.buffer)
    }

    /// Of a texture in place over a Managed buffer's device copy: the buffer, whose copy a command
    /// that uses the texture reaches as one that binds the buffer does (`crate::over::ManagedOvers`).
    fn managed_in_place(&self) -> Option<&Arc<BufferInner>> {
        let named = (self.object().named.as_ref()).filter(|named| named.form == Form::InPlace)?;
        named.buffer.held().1.map(|_| &named.buffer)
    }

    /// Of a texture over a buffer in an image of its own (`crate::over`): the buffer, and the
    /// copy between the bytes shaders reach of it and the image.
    fn copied_over(&self) -> Option<(&Arc<BufferInner>, OverCopy)> {
        let inner = &self.object();
        let named = inner.named.as_ref()?;
        let Form::Copied(cause) = named.form else {
            return None;
        };
        let unit = inner.unit?;
        let place = named.place;
        let d = &inner.descriptor;
        let (buffer, region) = named.region(unit, d)?;
        let (block, device_copy) = named.buffer.held();
        let end = place.offset
            + u64::from(d.height - 1) * place.bytes_per_row
            + u64::from(d.width) * u64::from(unit.bytes);
        let whole = named.buffer.span();
        let image = inner.imaged();
        let copy = OverCopy {
            image: image.image,
            layout: image.home,
            into_layout: image.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            back_layout: image.copy_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            aspects: image.aspects,
            buffer,
            region,
            unit,
            range: (place.offset, end),
            memory: Span {
                block: whole.block,
                start: whole.start + place.offset,
                end: whole.start + end,
            },
            bytes: u64::from(d.width) * u64::from(d.height) * u64::from(unit.bytes),
            shared: named.buffer.is_shared(),
            class: device_copy.is_none().then_some(block.memory.class),
            imported: device_copy.is_none() && block.memory.imported(),
            on_events: device_copy.is_none() && block.memory.host_unwritten(),
            kind: OverCopyKind {
                cause,
                pixel_format: d.pixel_format,
                width: d.width,
                height: d.height,
                usage: d.usage,
                bytes_per_row: place.bytes_per_row,
            },
        };
        Some((&named.buffer, copy))
    }

    /// Whether it is a tiled texture ([`Buffer::new_tiled_texture`],
    /// [`Device::new_tiled_texture`]), or a view of one.
    fn tiled(&self) -> bool {
        let inner = self.object();
        inner.fed.is_some() || (inner.named.as_ref()).is_some_and(|named| named.owed.is_some())
    }

    /// Whether it is a tiled texture made with its bytes to come ([`Device::new_tiled_texture`]),
    /// or a view of one, and was never given any.
    fn unfed(&self) -> bool {
        (self.object().fed.as_ref()).is_some_and(|fed| fed.unfed())
    }

    /// Whether it and `other` are tiled textures of the same bytes to come: one, and its views.
    fn fed_with(&self, other: &TextureInner) -> bool {
        match (&self.object().fed, &other.fed) {
            (Some(fed), Some(other)) => Arc::ptr_eq(fed, other),
            _ => false,
        }
    }

    /// Of a tiled texture: it owes a fill from its buffer again, which the next submission that
    /// carries a command buffer keeping it takes (`crate::tiled`). Nothing for any other texture.
    fn owe(&self) {
        if let Some(owed) = (self.object().named.as_ref()).and_then(|named| named.owed.as_ref()) {
            owed.store(true, Ordering::Release);
        }
    }

    /// Of a tiled texture that owes a fill, the fill, taken: the first caller gets it, and every
    /// later one `None` until the texture owes one again (`crate::tiled::stage`). On the submit
    /// thread, in the device's queue order. With it the buffer of its bytes where they were named
    /// for it alone ([`Texture::set_tiled_source`]), which the texture holds no more. `None` for
    /// any other texture.
    fn take_fill(&self) -> Option<(Fill, Option<Arc<BufferInner>>)> {
        let inner = self.object();
        if let Some(fed) = &inner.fed {
            let named = fed.take()?;
            return Some((inner.fill(&named)?, Some(named.buffer)));
        }
        let named = inner.named.as_ref()?;
        let owed = named.owed.as_ref()?;
        let taken = owed.swap(false, Ordering::AcqRel);
        taken.then(|| Some((inner.fill(named)?, None))).flatten()
    }

    /// For the device tests: the attachment views it keeps, each its level and first layer in the
    /// image and its layer count, in no order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn attachment_views(&self) -> Vec<(u32, u32, u32)> {
        (lock(&self.object().attachments.kept).iter())
            .map(|a| (a.level, a.layer, a.layers))
            .collect()
    }

    /// For the device tests: the `VkImageView`s of the attachment views it keeps, in no order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn attachment_view_handles(&self) -> Vec<vk::ImageView> {
        (lock(&self.object().attachments.kept).iter())
            .map(|a| a.view)
            .collect()
    }

    /// For the device tests: the bytes its image's memory requirements name.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn image_size(&self) -> u64 {
        self.object().imaged().bytes
    }

    /// For the device tests: the texture block its image is placed in and the offset there;
    /// `None` for an image of no place.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn place(&self) -> Option<(BlockId, u64)> {
        match &self.object().imaged().backing {
            Backing::Placed(place) => Some((place.block(), place.offset)),
            _ => None,
        }
    }

    /// For the device tests: the memory its image is placed in, as the allocation and the offset
    /// there; `None` for an image of no place.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn placed_memory(&self) -> Option<(crate::AllocationId, u64)> {
        match &self.object().imaged().backing {
            Backing::Placed(place) => {
                let memory = self.object().core.places.memory_of(*place);
                Some(memory.expect("a placed texture's block is in the set"))
            }
            _ => None,
        }
    }

    /// `gpuResourceID`: its index (0 for a texture made without one) and the translator's
    /// `TextureWord` of its pixel format and swizzle.
    fn gpu_resource_id(&self) -> ResourceId {
        ResourceId {
            index: self.object().index.map_or(0, |(index, _)| index),
            word: self.object().word,
        }
    }

    /// `textureType`, `pixelFormat`, `width` and the rest, as made.
    fn descriptor(&self) -> &TextureDescriptor {
        &self.object().descriptor
    }
}

impl TextureObject for Texture {
    fn object(&self) -> &Arc<TextureInner> {
        &self.inner
    }
}

impl TextureObject for Arc<TextureInner> {
    fn object(&self) -> &Arc<TextureInner> {
        self
    }
}

/// No Metal counterpart: Metal's make of a texture over a buffer touches no bytes, so Metal has
/// no span to fence. The caller's seam on the one make that saves and writes back a buffer's
/// bytes: a texture in place over host memory's import, on an integrated or CPU device
/// ([`Buffer::new_texture`]). Vulkan makes that image undefined and lets its move home discard
/// the bytes, so the make saves the texture's texels into a block of the runtime's, moves the
/// image, and writes them back: its texels alone, no byte between two rows and none behind the
/// last. A host write to a texel between the save and the write-back is lost, and a host read of
/// one then may see it undefined. Vulkan documents no form that keeps a host pointer import's bytes
/// without the write-back: an acquire keeps them only after a release by their other owner (Vulkan
/// 1.4, sections 12.10.1 and 7.7.6), and the other owner of host memory is the host, whose accesses
/// Vulkan leaves to host access synchronization alone (section 11.2.6).
///
/// [`Buffer::new_texture_in_place_fenced`] takes one. On a make that restores, on the make's thread
/// and in this order, the make waits for the GPU work already submitted, calls
/// [`before`](Self::before), adds the image's move home, between the save and the write-back, to
/// the upload of the next commit, has that upload go at once in the submit thread's next submission
/// (its own, or a group's, in a batch of its own ahead of the group's command buffers, with a
/// signal of its own, and where an upload in it uses memory another API shares, a part of its own
/// that acquires that memory), waits for that upload's batch, and calls [`after`](Self::after). The
/// span between the two calls holds the save, the move and the write-back, the uploads of other
/// threads that go with them, and the GPU work submitted ahead of them since the make's first wait,
/// but none of a group's command buffers that go in the same submission behind them. Every save,
/// move and write-back of the make lies between the two calls, so a caller that fences its host
/// writers there loses no write to those bytes; a caller with no such writer gives no fence. A make
/// that restores nothing (any other buffer, a discrete or virtual device, the counted copy, a
/// texture buffer) calls neither, and so does a refusal ahead of the restore
/// (the descriptor's, [`Refusal::TextureNotInPlace`]). The make is
/// the same with a fence or without one.
pub trait RestoreFence {
    /// Opens the span: the runtime records the save only after this returns `Ok`. `Err(reason)`
    /// refuses the make ([`Refusal::RestoreFenceRefused`] with `reason`): nothing is saved, moved
    /// or written back, no texture is made, and [`after`](Self::after) is not called, so this
    /// call undoes whatever it began before refusing.
    fn before(&mut self) -> Result<(), &'static str>;
    /// Closes the span, once the write-back completed and is visible to the host. It is called
    /// on every exit of the make once [`before`](Self::before) returned `Ok`: the texture made,
    /// the make failed after it ([`Error::Quiesced`], [`Error::Vulkan`] where the device is lost
    /// before the submission completes), or a panic unwinding through the make.
    fn after(&mut self);
}

/// A restored make's fence once its `before` returned `Ok`: its `after` is called as this drops,
/// on every exit of the make from there.
struct Fenced<'f>(&'f mut dyn RestoreFence);

impl Drop for Fenced<'_> {
    fn drop(&mut self) {
        self.0.after();
    }
}

impl Buffer {
    /// No Metal counterpart: the static note of
    /// [`new_tiled_texture`](Self::new_tiled_texture)'s levels past the first of an integer format
    /// or of `RGB9E5Float`, which each of Metal's GPUs makes its own way: here the bottom-right
    /// texel of each 2x2 of the one above, by the device's nearest blit, or of `RGB9E5Float` zero.
    /// Decided by the pixel format alone, on every device.
    pub const TILED_LEVELS_NOTE: PrecisionNote = PrecisionNote::GpuDefinedTiledLevels;

    /// `newTextureWithDescriptor:offset:bytesPerRow:`, at `index` as for
    /// [`Device::new_texture`]: a texture whose texels are the buffer's bytes from `offset`,
    /// rows `bytes_per_row` apart, with the buffer's storage mode whatever the descriptor's. Its
    /// image is a linear image in the bytes shaders reach (a Managed buffer's device copy, where
    /// it has one), made preinitialized so that its move home keeps the bytes, in the general
    /// layout, where the device lays such an image's rows at `bytes_per_row` and the place meets
    /// its memory alignment, and, of a texture with render-target usage, where both the
    /// subresource and its required backing fit within the texture's own rows (`height` rows of
    /// `bytes_per_row`) and the buffer: the GPU reaches the buffer's bytes, and nothing is copied
    /// that the buffer does not copy. What differs: the bytes of a render-target texture's rows
    /// that are not texels may be rewritten with their earlier values while a pass renders it, as
    /// an attachment's store, clear or resolve may write back any byte of its subresource.
    /// [`Device::minimum_linear_texture_alignment`] answers the offset and
    /// pitch at which a texture is so. Metal's creator refuses an `offset` or a `bytes_per_row`
    /// that is not a multiple of `minimumLinearTextureAlignmentForPixelFormat:` (nil on a Radeon
    /// Pro 5300M, an abort on a UHD Graphics 630 and under the validation layer, macOS 26.7.1).
    /// This one makes the texture there too, by the counted copy below where the device's linear
    /// image does not take the place or the rows, as a consumer makes a surface's textures with
    /// it at places Metal gives no plain buffer's: the caller answers its program's call Metal
    /// refuses, by [`Device::minimum_linear_texture_alignment`], before it makes one.
    /// [`Texture::replace_region`] writes the buffer's bytes, and
    /// of a Managed buffer's device copy copies the region's rows into it, with the bytes between
    /// them only while no command that may write the device copy was recorded, as
    /// [`Buffer::did_modify_range`] says; [`Texture::get_bytes`] reads the buffer's bytes, of a
    /// Managed buffer the consumer's, as Metal reads a Managed texture's CPU copy. The texture
    /// holds the buffer.
    ///
    /// Over a buffer in an import of one dma-buf (`Device::import_dma_buf`, on Unix) the image lies
    /// in place too where the device's queries take one for the dma-buf, as a linear image or an
    /// explicit `DRM_FORMAT_MOD_LINEAR` one, which takes an import of its own, one more of the
    /// device's allocations while the texture lives
    /// ([`Gauges::over_imports`](crate::Gauges::over_imports)); Metal makes none. Over a buffer in
    /// host memory's import ([`Device::import_host_memory`]) it does on an integrated or CPU device
    /// ([`Device::has_unified_memory`]), where the make copies its texels' bytes out and back
    /// once, since Vulkan lets the image's first move discard them, and returns once that is done
    /// ([`Metrics::over`](crate::Metrics::over) of [`OverCause::HostMemoryRestore`]).
    /// A host write to those bytes from another thread while the make runs may be lost, and a host
    /// read of them then may see them undefined; one before the make or after it returns holds. A
    /// caller that can have such a writer makes the texture with
    /// [`Buffer::new_texture_in_place_fenced`], and the runtime calls the caller's [`RestoreFence`]
    /// around that span; where that call refuses the texture as not in place, this one makes the
    /// counted copy, which needs no fence. A texture in place over either import counts in
    /// [`Metrics::textures_in_place_over_imports`](crate::Metrics::textures_in_place_over_imports).
    /// "Imported blocks" in docs/runtime/SHARED-WITH-OTHERS.md has what each asks of the device.
    ///
    /// Where the device's linear image does not take the texture ([`OverCause`] and
    /// [`PlaneLayoutCause`] name why: another pitch, a place off its memory alignment, a format or
    /// usage its linear tiling lacks, a render target whose backing passes its rows or the buffer,
    /// an import its queries do not take, and the like), over a buffer in an import over several
    /// dma-bufs (`Device::import_dma_bufs` on Unix, whose buffer is sparse), and over a buffer in
    /// an exported block ([`Device::new_exported_block`], whose memory is dedicated to its buffer),
    /// the texture is an optimal image of its own, which the device copies the bytes shaders reach
    /// into and back: over a Shared buffer once a submission; over a Private buffer, or one in an
    /// exported block, whose bytes no host write reaches, once after each event that changes them;
    /// over a Managed buffer's device copy only at Metal's Managed events. Each copy counts in
    /// [`Metrics::over_copies`](crate::Metrics::over_copies).
    /// "Textures" in docs/runtime/TEXTURES.md has every cause and when each copy is made.
    ///
    /// A 4:2:2 texture (`GBGR422`, `BGRG422`) is made over the buffer as any other 2D texture,
    /// its image `R8G8_UNORM` of the bytes at the buffer's pitch, which the functions lowered for
    /// it decode as Metal reads it. Metal itself refuses such a texture over a buffer (asked for its
    /// linear alignment, Metal's validation answers "Linear textures do not support compressed
    /// pixel formats", our probe on an Apple M3 Max under macOS 27.0.1), and makes one over an
    /// IOSurface: the runtime takes it here because a consumer makes a surface's texture
    /// (`newTextureWithDescriptor:iosurface:plane:`) as a texture over a buffer of its bytes.
    ///
    /// A texture buffer (`MTLTextureTypeTextureBuffer`) is one Vulkan buffer view of the bytes
    /// shaders reach, from `offset`, its width's texels long: nothing is copied or allocated, and
    /// its texels are the buffer's bytes, which the host, a blit or a shader writing the buffer
    /// writes and a shader reading the texture reads, as Metal's are. The view is the element of
    /// each texel-buffer array of set 1 its uses take at its index: the uniform one where shaders
    /// read it, the storage one where they write it and the device's storage texel buffers write
    /// its format without a format. Its uses take the buffer's id in the encoders' hazard sets.
    /// Its offset is a multiple of [`Device::minimum_texture_buffer_alignment`], and its
    /// `bytesPerRow`, which no texel reads past its one row, is at least that row. Its storage
    /// mode is the buffer's. Made with a swizzle, it reads through it where the swizzle leaves its
    /// format's read unchanged (`metal::format::swizzle_reads_unchanged`), as a texture buffer
    /// without one; a view of it of its own pixel format as a texture buffer is a second one over
    /// the same bytes ([`Texture::new_texture_view`]). A pass that renders into it is a gap, while [`Texture::replace_region`] and [`Texture::get_bytes`] write and read its
    /// bytes in the buffer, and a blit's copy between it and a buffer or another texture copies
    /// them as bytes of the buffer
    /// ([`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer),
    /// [`BlitCommandEncoder::copy_from_texture`](crate::BlitCommandEncoder::copy_from_texture)).
    ///
    /// Err: [`Refusal::BufferTextureFormat`] first, for a compressed, depth or stencil format, of
    /// a texture buffer too, as Apple's page for the call takes a colour format alone; as
    /// [`Device::new_texture`]; [`Refusal::BufferTextureLayout`] for rows that are not a
    /// whole number of texels apart or are closer than a row, an offset that is not a whole
    /// number of texels, or texels past the buffer; [`Gap::TextureOverBuffer`] for a texture
    /// other than 2D of one level, sample and slice, or of a format of other than one color texel
    /// an element, or whose first texel in the bytes shaders reach is not a whole number of
    /// texels in; for a texture in place over host memory's import, whose make waits for a
    /// submission of the submit thread, [`Error::Vulkan`] where the device is lost before that
    /// submission completes. Of a texture buffer: what Metal refuses of its descriptor
    /// ([`Refusal::TextureZeroExtent`], [`Refusal::TextureExtentForType`] for a height or depth
    /// other than 1, [`Refusal::TextureArrayLength`], [`Refusal::TextureSampleCount`],
    /// [`Refusal::TextureLevelCount`], [`Refusal::TextureSwizzleWithWrites`]);
    /// [`Refusal::TextureBufferAlignment`] for an offset off the device's alignment;
    /// [`Refusal::BufferTextureLayout`] for a `bytesPerRow` below its row or texels past the
    /// buffer; [`Refusal::TextureIndex`] and [`Refusal::IndicesNotGranted`] as
    /// [`Device::new_texture`]; [`Limit::TextureSize`] for a width past the device's
    /// `maxTexelBufferElements`; [`Gap::TextureFormat`] as
    /// [`Device::minimum_texture_buffer_alignment`]; [`Gap::TextureOverBuffer`] where its first texel in the
    /// bytes shaders reach is off the alignment, the buffer's own place there being off it;
    /// [`Error::Vulkan`] where the view cannot be made.
    pub fn new_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Texture, Error> {
        let reach = Reach::Index(index);
        self.texture_over(
            descriptor,
            reach,
            (offset, bytes_per_row),
            Unplaced::Copy,
            None,
        )
    }

    /// `newTextureWithDescriptor:offset:bytesPerRow:`, a texture made from a buffer, in place
    /// alone: [`Buffer::new_texture`] where it makes the texture in place, the device's linear
    /// image bound in the buffer's own bytes, and a refusal where it would make the counted copy,
    /// an image of its own that the device copies the bytes into and back. The one decision is
    /// `new_texture`'s own, made by the same code: its queries, its layout and, over host
    /// memory's import, rule 2's unified-memory query (the device's type). A texture buffer
    /// (`MTLTextureTypeTextureBuffer`), a view of the buffer's bytes, is never copied, and is
    /// made as `new_texture` makes it. Metal makes every texture over a buffer in place; a
    /// consumer that keeps a texture of its own where the runtime would copy asks with this call,
    /// and asks [`Buffer::texture_copy_cause`] for the same answer without making a texture, or
    /// [`Device::texture_copy_cause`] before it imports the buffer's memory.
    ///
    /// `index` is the texture's own, given exactly where shaders reach it, as `new_texture` takes
    /// it; or `None`, for any usage, where shaders reach the texture through its views alone, as
    /// they reach one [`Device::new_texture_for_views`] makes: each view
    /// ([`Texture::new_texture_view`]) takes an index and elements of set 1 of its own. Where
    /// Metal gives every texture made from a buffer a `gpuResourceID` of its own, a texture made
    /// with `None` has none: its [`Texture::gpu_resource_id`] answers index 0, which a shader reads
    /// as Metal's nil texture, and where its usage reaches shaders, a bind of it to a function's
    /// texture slot is refused ([`Refusal::TextureWithoutIndex`]). The consumer answers the
    /// program through a view at the program's index. A texture buffer made with `None` takes no
    /// view ([`Gap::TextureView`]), so no shader reaches it.
    ///
    /// Err: as [`Buffer::new_texture`], but that `None` is never [`Refusal::TextureIndex`];
    /// [`Refusal::TextureNotInPlace`], naming the cause its copies would count under
    /// ([`OverCause`]), where `new_texture` would make the counted copy: another pitch, an offset
    /// off the linear image's memory alignment, a format or usage the linear tiling lacks, a
    /// linear image made plain alone for a texture whose image is extended for its views' storage
    /// ([`OverCause::ViewStorage`]), memory that spilled, a render target whose backing passes
    /// its rows or the buffer, an import the external query does not take, a
    /// dma-buf's on a device without the foreign queue family, host memory's on a discrete or
    /// virtual device, an import over several dma-bufs, and an exported block. Such a refusal makes no texture and counts no copy. In
    /// place over host memory's import, the make runs and waits for its restore as
    /// `new_texture`'s does.
    pub fn new_texture_in_place(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Texture, Error> {
        let reach = match index {
            Some(_) => Reach::Index(index),
            None => Reach::Views,
        };
        self.texture_over(
            descriptor,
            reach,
            (offset, bytes_per_row),
            Unplaced::Refuse,
            None,
        )
    }

    /// `newTextureWithDescriptor:offset:bytesPerRow:` in place alone, as
    /// [`Buffer::new_texture_in_place`] makes it, with the caller's `fence` around the save and
    /// write-back of a texture in place over host memory's import ([`RestoreFence`]). On that make
    /// alone the runtime calls the fence's `before` ahead of the image's move home and its `after`
    /// once the write-back completed, both on this thread; on any other make, and on a refusal of
    /// the texture as not in place, neither is called. Metal's make touches no bytes, so Metal has
    /// no such span and nothing to fence.
    ///
    /// Err: as [`Buffer::new_texture_in_place`]; [`Refusal::RestoreFenceRefused`] where the
    /// fence's `before` refuses the make.
    pub fn new_texture_in_place_fenced(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        offset: u64,
        bytes_per_row: u64,
        fence: &mut dyn RestoreFence,
    ) -> Result<Texture, Error> {
        let reach = match index {
            Some(_) => Reach::Index(index),
            None => Reach::Views,
        };
        let rows = (offset, bytes_per_row);
        self.texture_over(descriptor, reach, rows, Unplaced::Refuse, Some(fence))
    }

    /// `newTiledTextureWithDescriptor:offset:bytesPerRow:`, a form of Metal's buffer that is not
    /// in Metal's public headers: a texture of the buffer's bytes from `offset`, rows
    /// `bytes_per_row` apart (any pitch of whole texels at least a row long), at `index` as for
    /// [`Device::new_texture`], whose texels are a copy of those bytes in an optimal image of its
    /// own. Metal's answers, as the conformance crate's probe `linear_texture_pitches.m` records
    /// them on an Intel Mac (an AMD Radeon Pro 5300M and an Intel UHD Graphics 630, macOS
    /// 26.7.1): the texture follows the buffer's bytes until its first use by the GPU, and from
    /// then on is a copy, which a CPU write to the buffer does not reach; it takes the bytes again
    /// only after [`Texture::did_modify_data`], or a [`Texture::replace_region`], which writes the
    /// region into the buffer and takes the whole buffer again, the CPU's earlier writes
    /// included. Metal makes one over a Shared buffer, with a Managed or a Shared descriptor, and
    /// over a Managed buffer on the UHD 630, whose memory is unified, the texture's storage mode
    /// the buffer's, as here; over a Private buffer, and over a Managed buffer on the 5300M,
    /// which keeps a device copy, it answers nil. An Apple M3 Max's buffers do not answer the
    /// selector.
    ///
    /// The take is a copy on the GPU from the buffer's own bytes into the image, ahead of the
    /// commands of the first command buffer, in the device's queue order, whose encoders name the
    /// texture: after every command submitted before it and every event wait encoded before the
    /// use, and ahead of the commands encoded since the last such wait, so a blit into the buffer
    /// there with no wait before the use is not in it, as on Metal (the same probe). After a
    /// `did_modify_data` or a `replace_region`, the first use committed after the call takes it
    /// again, wherever that use was encoded. The copies count in
    /// [`Metrics::tiled_fills`](crate::Metrics::tiled_fills); none is made at the make or at the
    /// calls. A GPU write into the texture, by a blit, a kernel or a render pass, stays in its
    /// image and never reaches the buffer, as on Metal; Metal's validation layer refuses a render
    /// pass into the texture, while Metal itself runs it.
    ///
    /// The buffer's rows hold the texture's first level. A texture of more levels has each level
    /// past the first made at every take, at the first use and again after each call, as Metal
    /// makes them then (the same probe), recorded with the take. Of a filterable format Metal makes
    /// each a 2x2 mean of the level above, within 1; here each is one `vkCmdBlitImage` with the
    /// linear filter, as
    /// [`BlitCommandEncoder::generate_mipmaps`](crate::BlitCommandEncoder::generate_mipmaps) makes
    /// them: the device's filter, under that call's static note
    /// ([`BlitCommandEncoder::GENERATE_MIPMAPS_NOTE`](crate::BlitCommandEncoder::GENERATE_MIPMAPS_NOTE)).
    /// Of an integer format each GPU makes them its own way (an AMD Radeon Pro 5300M picks the
    /// bottom-right texel of each 2x2 of the level above, an Intel UHD Graphics 630 takes their
    /// mean rounded half up); here each is one `vkCmdBlitImage` with the nearest filter from a
    /// source region one texel in, so each texel is the bottom-right one of its 2x2, the 5300M's
    /// answer, within the rounding errors Vulkan allows a blit's coordinates. Of `RGB9E5Float` the
    /// 5300M leaves them zero and the UHD
    /// 630 makes texels that are neither zero nor a mean; here each is cleared to zero. Both under
    /// [`TILED_LEVELS_NOTE`](Self::TILED_LEVELS_NOTE). [`Texture::get_bytes`] and
    /// [`Texture::replace_region`] of a level past the first reach the image's level, as a plain
    /// texture's do, not the buffer; the next take makes it again. Before the first take such a
    /// level holds no defined bytes; Metal's answer there is not recorded.
    ///
    /// Err: [`Refusal::BufferTextureFormat`] first, for a compressed, depth or stencil format,
    /// whose make Metal's API validation ends (the same probe: `BC1_RGBA`, `Depth32Float`,
    /// `Depth16Unorm` and `Stencil8` over a Shared buffer); as [`Buffer::new_texture`] for the
    /// descriptor, the index and the layout of the first level;
    /// [`Refusal::TiledTextureNotShared`] over a Private buffer or a Managed buffer with a
    /// device copy, where Metal answers nil; [`Gap::TextureOverBuffer`] for a texture other than
    /// 2D of one sample and slice, or of a format of other than one color texel an element; of
    /// more than one level, [`Gap::MipmapFilter`] for a format other than an integer one and
    /// `RGB9E5Float` that
    /// [`BlitCommandEncoder::generate_mipmaps`](crate::BlitCommandEncoder::generate_mipmaps)
    /// refuses or the device's blits do not filter, and for an integer format the device's blits
    /// do not take.
    pub fn new_tiled_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Texture, Error> {
        over_format(descriptor)?;
        let d = self.over_descriptor(descriptor);
        self.shared_for_tiled()?;
        let tiled = Source::Over(self, offset, bytes_per_row, Unplaced::Tiled);
        self.device().texture(&d, Reach::Index(index), tiled, None)
    }

    /// `newTextureWithDescriptor:iosurface:plane:` of plane 0 of a two-plane YCbCr surface whose
    /// bytes this buffer holds: a texture of `descriptor`'s format held as its planes
    /// (`metal::format::plane_formats`: `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`,
    /// `YCBCR10_420_2P`, `YCBCR10_422_2P`, `YCBCR10_444_2P`, the `_sRGB` twins of these,
    /// `RGB8_420_2P`, `RGB8_444_2P` and `RGB10_420_2P`), at `index` as for
    /// [`Device::new_texture`]. Its luma plane lies from `planes[0]`'s offset, rows its bytes per
    /// row apart, one code a texel of `descriptor`'s width and height; its chroma plane from
    /// `planes[1]`'s, a Cb and a Cr code a texel, half the width and height rounded up for a 4:2:0
    /// format, half the width rounded up for a 4:2:2 one and the texture's own for a 4:4:4 one;
    /// `range` and `matrix` are the surface's (its OSType's range, its `IOSurfaceYCbCrMatrix`, none
    /// being BT.601), which Metal reads at the make, and which an `RGB*_2P` texture's texels, its
    /// codes, do not read. Each plane is the image [`Buffer::new_texture`] makes over the buffer of
    /// the plane's own format (`R16Unorm` and `RG16Unorm`, or `R8Unorm` and `RG8Unorm`) at the
    /// plane's place, in place where the device's linear image takes it and the counted copy
    /// elsewhere, for the same causes; nothing else is copied. The texture answers `descriptor`,
    /// and its [`Texture::gpu_resource_id`]'s word carries the range and matrix
    /// (`TextureWord::of_ycbcr`). Its luma plane's view is its element of set 1's sampled-image
    /// array and its chroma plane's its element of the second-plane array, which a function
    /// lowered for the texture reads and converts. A render pass into an `RGB8_444_2P` or
    /// `RGB8_420_2P` texture renders through an `RGBA16Float` image of the runtime's, made
    /// private at the texture's first such pass, which the pass's own draws load from the planes
    /// and store into them, both planes in one draw for `RGB8_444_2P`, and for `RGB8_420_2P` its
    /// luma plane and then its chroma plane, each pair the mean of the codes of its 2 x 2
    /// group's clamped blues and reds, rounded half up: copies Metal does not make, whose tile
    /// renders the planes' texels itself. A render pass into a `YCBCR8_420_2P`, `YCBCR8_422_2P`,
    /// `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P` or `YCBCR10_444_2P` texture of
    /// `RenderTarget` usage (Metal's unknown usage
    /// included), a 4:2:0 one of an even width and height and a 4:2:2 one of an even width, renders
    /// through such an image too: the pass's begin draws the planes into it, each texel as a read
    /// of the texture gives it, where its load action is `Load`, and its end stores it into the
    /// planes by one dispatch of the runtime's store kernel
    /// (`metal2vulkan::pipeline::OwnKernel::YCbCrStore`), each texel's codes
    /// by Metal's rule, through each plane's storage view: such a texture's planes are made for
    /// shader writes, and are never attachments. An explicit render target uses the counted copy
    /// for a plane whose linear tiling lacks storage, as a texture of `ShaderWrite` usage does
    /// whose planes a function writes. For unknown usage, where a plane's
    /// linear tiling lacks storage that its optimal tiling has, the planes are made
    /// without storage, as those of a texture that never renders are, so they lie in place for its
    /// reads where that tiling takes them, and a pass into it is refused
    /// ([`YCbCrPlanesGap::LinearStorage`]). The host's copies of
    /// its bytes ([`Texture::get_bytes`], [`Texture::replace_region`]) and a blit between it and a
    /// buffer move its luma plane's, a code a texel, and a blit between two such textures both
    /// planes', as Metal's do. A view of its own type, in
    /// its own format or its sRGB twin, reads the same planes, and a pass into the view is [`Gap::YCbCrPlanes`]; so is any
    /// other view.
    ///
    /// The texture is made of any usage and answers it, as Metal's is. A render pass into one
    /// whose usage has no `RenderTarget`, into `RGB10_420_2P`
    /// or an `_sRGB` twin of a 4:2:2 format, into a converted 4:2:2 one of an odd width, a 4:2:0
    /// one of an odd width or height or into a converted one whose planes take no store is
    /// [`Gap::YCbCrPlanes`] at the pass's start. A shader's write through a slot leaves the texels
    /// of a 4:2:0 one as they are, as Metal's does, and stores the codes of an 8-bit 4:4:4 one's
    /// texel, or a view's, into both planes
    /// (`metal::format::plane_store_choice`), as a pass's store works them. The texture has no
    /// storage element: any write of a 4:2:2 or a 10-bit 4:4:4 one, a write of an 8-bit 4:4:4 one
    /// of unknown usage whose planes' linear tiling lacks storage, a write by a function the
    /// consumer compiled, an `access::read_write` slot, and a write declared by
    /// [`use_resource`](crate::ComputeCommandEncoder::use_resource), is [`Gap::StorageElement`].
    ///
    /// Of `RGB10A8_2P_XR10` (a `b3a8` surface's), a format with a second plane of its own
    /// (`metal::format::second_plane`), `range` and `matrix` unread: the texture's own image is
    /// the format's over `planes[0]`, a colour word a texel, `BGR10_XR`'s codes, and its alpha
    /// plane an `R8Unorm` texture over `planes[1]`, an alpha byte a texel, both at `descriptor`'s
    /// size, each in place where the device's linear image takes it and the counted copy elsewhere,
    /// as [`Buffer::new_texture`] makes them. Where its usage has `ShaderRead`, the alpha plane's
    /// view, its byte in every lane, is the texture's element of the second-plane array, from which
    /// a function lowered for the texture reads its alpha; one of `RenderTarget` usage alone has
    /// it too, and is read all the same, where both planes are in place or the device has unified
    /// image layouts, and a null element elsewhere. A draw's read of its alpha (`[[color(n)]]`),
    /// on a device with the attachment feedback loop, moves both planes to the feedback layout for
    /// the rest of its pass and reads the alpha plane through an element of set 2 the texture
    /// takes at the first such draw, one of 256: with none free, and where the plane's image did
    /// not take the feedback usage, it is [`Gap::Draw`] of
    /// [`DrawKind::FetchedAttachment`](crate::DrawKind::FetchedAttachment). A pass renders the
    /// texture's colour words and its alpha plane, as two colour attachments, into the buffer's
    /// bytes (or the copies' images, which go back to them).
    /// Its copies move its colour words alone, as Metal's do. A view in its own format reads and
    /// renders both planes. One that shaders read or a pass renders in another format is
    /// [`Gap::TextureView`] of [`TextureViewKind::SecondPlane`].
    ///
    /// Err: [`Gap::TextureFormat`] for a format not held as its planes;
    /// [`Refusal::YCbCrTargetExtent`] for an `RGB8_420_2P` or `RGB10_420_2P` texture of
    /// `RenderTarget` usage, or of Metal's unknown usage, of an odd width or height, which Metal
    /// does not make;
    /// [`Gap::YCbCrPlanes`] on a device whose limits hold no second-plane array
    /// (`DeviceProfile::second_planes`) and for a swizzle other than each channel's own. Also
    /// [`Gap::TextureOverBuffer`] for a texture
    /// other than 2D of one level, sample and slice, and for `RGB10A8_2P_XR10` with `ShaderWrite`
    /// usage (Metal's unknown usage included); for `RGB10A8_2P_XR10`, what [`Device::new_texture`]
    /// answers of a texture of the format ([`Gap::TwoPlaneUse`] among them); and what
    /// [`Buffer::new_texture`] answers of either plane's texture.
    pub fn new_ycbcr_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        planes: [(u64, u64); 2],
        (range, matrix): (YCbCrRange, YCbCrMatrix),
    ) -> Result<Texture, Error> {
        let d = self.over_descriptor(descriptor);
        let pf = d.pixel_format;
        if formats::second_plane(pf).is_some() {
            return self.over_two_planes(&d, index, planes);
        }
        let gap = || {
            Error::Unsupported(Gap::TextureFormat {
                pixel_format: pf,
                cause: TextureFormatCause::NotPlanes,
            })
        };
        let [luma, chroma] = formats::plane_formats(pf).ok_or_else(gap)?;
        let format = formats::ycbcr_format(pf).ok_or_else(gap)?;
        let halved = format.subsampling.halved();
        // Metal makes no render target whose halved chroma would cover half a texel, Metal's
        // unknown usage included: an `RGB8_420_2P` or `RGB10_420_2P` one of an odd width or height
        // (`Refusal::YCbCrTargetExtent`). A converted 4:2:0 or 4:2:2 texture of an odd size is
        // made, and its planes take no store: a pass into it is refused
        // (`YCbCrPlanesGap::RenderTarget`).
        let odd = (halved[0] && d.width % 2 == 1) || (halved[1] && d.height % 2 == 1);
        let layout = ConvertedLayout::of(pf);
        let codes = format.reads == YCbCrReads::Codes;
        if codes && odd && usage_taken(&d).contains(TextureUsage::RENDER_TARGET) {
            return Err(Error::Refused(Refusal::YCbCrTargetExtent {
                pixel_format: pf,
                width: d.width,
                height: d.height,
            }));
        }
        let device = self.device();
        let planes_gap = |cause| {
            Err(Error::Unsupported(Gap::YCbCrPlanes {
                pixel_format: pf,
                cause,
            }))
        };
        if !device.core().translator.profile().second_planes() {
            return planes_gap(YCbCrPlanesGap::SecondPlaneArray);
        }
        // The texture keeps its usage, whatever it is, as Metal makes it of each. Its planes take
        // only the uses they serve; a pass or a shader write that needs what they lack fails
        // at that use.
        let renders =
            renders_planes(pf) && !odd && usage_taken(&d).contains(TextureUsage::RENDER_TARGET);
        // An explicit render target needs the store. Ask for storage on both planes and
        // let Unplaced::Copy give a plane an optimal image and copy its writes back where
        // the linear image lacks storage. Keep unknown usage directly readable in place.
        // So does a function's write at a slot, which stores into both planes of an 8-bit 4:4:4 one
        // and leaves a 4:2:0 one's as they are (`TextureObject::discards_writes`).
        let alias = planes_alias(pf, (range, matrix), luma)
            .filter(|_| usage_taken(&d).contains(TextureUsage::SHADER_WRITE));
        let lost = d.usage == TextureUsage::UNKNOWN
            && ((renders && layout.is_some()) || alias.is_some())
            && !linear_stores(device.core(), [luma, chroma]);
        let unstored = renders && layout.is_some() && lost;
        let renders = renders && !unstored;
        let alias = alias.filter(|_| !lost);
        if d.swizzle != TextureSwizzleChannels::DEFAULT {
            return planes_gap(YCbCrPlanesGap::Swizzle);
        }
        if d.texture_type != TextureType::Type2D
            || d.mipmap_level_count != 1
            || d.sample_count != 1
            || d.array_length != 1
        {
            return Err(Error::Unsupported(Gap::TextureOverBuffer {
                pixel_format: pf,
            }));
        }
        let word = TextureWord::of_ycbcr(pf, d.swizzle, range, matrix).ok_or_else(gap)?;
        // A two-plane RGB texture a pass may render, Metal's unknown usage included, renders
        // through its image of floats, which the pass's end stores into the planes as their
        // attachments; a converted one's store kernel writes them as storage images
        // (`crate::render_encoder`).
        let converted = (layout.filter(|_| renders)).map(|layout| ConvertedPlanes {
            layout,
            range,
            matrix,
        });
        let rendered = match (renders, converted) {
            (true, Some(_)) => TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
            (true, None) => TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET,
            (false, _) => TextureUsage::SHADER_READ,
        };
        let plane_usage = match alias {
            Some(_) => rendered | TextureUsage::SHADER_WRITE,
            None => rendered,
        };
        let chroma = TextureDescriptor {
            pixel_format: chroma,
            width: d.width.div_ceil(1 + u32::from(halved[0])),
            height: d.height.div_ceil(1 + u32::from(halved[1])),
            usage: plane_usage,
            ..d
        };
        let chroma = self.texture_over(&chroma, Reach::Views, planes[1], Unplaced::Copy, None)?;
        let luma = TextureDescriptor {
            pixel_format: luma,
            usage: plane_usage,
            ..d
        };
        // Its image of floats, made at its first pass, at its index's second element: where it
        // has an index, which a texture shaders reach takes (`texture_answered` refuses one
        // without, so no texture without one is made).
        let floats = (index.filter(|_| renders)).map(|at| Floats {
            element: at + crate::floor::TEXTURES,
            made: Made::default(),
        });
        let answered = Answered {
            descriptor: d,
            word: Some(word.0),
            alias,
            planes: Box::new(Planes {
                plane: chroma.inner,
                element: None,
                fetch: None,
                floats,
                converted,
                store_run: Made::default(),
                unstored,
            }),
        };
        let (offset, bytes_per_row) = planes[0];
        let over = Source::Over(self, offset, bytes_per_row, Unplaced::Copy);
        let reach = Reach::Index(index);
        let texture = device.texture_answered(&luma, reach, over, None, Some(answered))?;
        if unstored {
            device.core().counters.count(Metric::YCbCrUnstoredTextures);
        }
        Ok(texture)
    }

    /// [`Buffer::new_ycbcr_texture`] of `d`, of a format with a second plane of its own
    /// (`metal::format::second_plane`, `RGB10A8_2P_XR10`): the texture's own image is `d`'s over
    /// `planes[0]`, its colour words; its alpha plane an `R8Unorm` texture of `d`'s size over
    /// `planes[1]`, its alpha bytes, of `d`'s shader-read and render-target usage, whose view
    /// through the format's mapping (its byte in every lane) is the texture's element of set 2
    /// where shaders read the texture, its usage's `ShaderRead`. A view in the texture's format
    /// makes its own element over the same plane ([`Texture::new_texture_view`]).
    /// A pass renders the plane as the texture's alpha attachment
    /// ([`TextureInner::alpha_plane`]). Each is the image [`Buffer::new_texture`] makes over the
    /// buffer, in place where the device's linear image takes it and the counted copy elsewhere.
    ///
    /// Err: [`Gap::TextureOverBuffer`] for shader-write usage (Metal's unknown usage included) and
    /// for a texture other than 2D of one level, sample and slice; what [`Device::new_texture`]
    /// answers of a texture of the format, and [`Buffer::new_texture`] of either plane's.
    fn over_two_planes(
        &self,
        d: &TextureDescriptor,
        index: Option<u32>,
        planes: [(u64, u64); 2],
    ) -> Result<Texture, Error> {
        let taken = usage_taken(d);
        if taken.contains(TextureUsage::SHADER_WRITE)
            || d.texture_type != TextureType::Type2D
            || d.mipmap_level_count != 1
            || d.sample_count != 1
            || d.array_length != 1
        {
            return Err(Error::Unsupported(Gap::TextureOverBuffer {
                pixel_format: d.pixel_format,
            }));
        }
        let device = self.device();
        // The texture's own refusals come before its alpha plane is made.
        let (shape, plan, _) = device.prepare(d)?;
        plane_read(d, &plan)?;
        let alpha = TextureDescriptor {
            pixel_format: PixelFormat::R8Unorm,
            usage: taken & (TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET),
            swizzle: TextureSwizzleChannels::DEFAULT,
            ..*d
        };
        let alpha = self.texture_over(&alpha, Reach::Views, planes[1], Unplaced::Copy, None)?;
        let image = alpha.inner.imaged();
        // Its element of set 2 where shaders are made to read the texture, or where they are not
        // but the runtime reads it all the same, its plane at home in a layout an element names.
        let read =
            taken.contains(TextureUsage::SHADER_READ) || alpha.inner.unasked == Some(image.home);
        let mapped = (plan.second_of(d).and_then(|second| second.sampled))
            .map(|(components, aspect)| (vk::ComponentMapping::from(components), aspect));
        let fetch = mapped.map(|(components, _)| PlaneFetch {
            components,
            placed: PlacedView::default(),
        });
        let mapped = mapped.filter(|_| read);
        let element = match (mapped, image.sampled) {
            (Some((components, aspect)), Some(_)) => {
                let usage = sampled_view_usage(image.usage, None, components);
                // SAFETY: the alpha plane's image is bound, of its format, of one level and
                // layer, with the sampled usage.
                let view = unsafe {
                    image_view(
                        device.core(),
                        image.image,
                        shape.view_type,
                        image.format,
                        components,
                        whole(aspect),
                        usage,
                    )
                }?;
                Some(view)
            }
            _ => None,
        };
        let answered = Answered {
            descriptor: *d,
            word: None,
            alias: None,
            planes: Box::new(Planes {
                plane: alpha.inner,
                element,
                fetch,
                floats: None,
                converted: None,
                store_run: Made::default(),
                unstored: false,
            }),
        };
        let (offset, bytes_per_row) = planes[0];
        let over = Source::Over(self, offset, bytes_per_row, Unplaced::Copy);
        device.texture_answered(d, Reach::Index(index), over, None, Some(answered))
    }

    /// No Metal counterpart, as Metal makes every texture over a buffer in place: whether
    /// [`Buffer::new_texture`] of `descriptor` at `offset`, rows `bytes_per_row` apart, over this
    /// buffer makes the texture in place, answered as `new_texture` decides it: `None` where it
    /// does, else the cause its copies count under ([`OverCause`], one of
    /// [`Metrics::over_copies`](crate::Metrics::over_copies)'s causes), from the device's queries
    /// and its layout. The call makes and destroys unbound linear images to read the device's
    /// layout: the image `new_texture` would bind, one, or up to three more, each without an
    /// optional usage of the runtime's own, while none lies in place; or over a dma-buf's import
    /// the explicit `DRM_FORMAT_MOD_LINEAR` image it would bind, in place of them or, where they lie
    /// at another pitch or alignment, after them; it makes no texture, binds nothing and records
    /// nothing. The answer is a prediction that holds for the life of the buffer's block, but for
    /// what [`OverCause::Allocations`] depends on: the same call over the same buffer answers the
    /// same, `new_texture` makes the form it answers, and [`Buffer::new_texture_in_place`] makes
    /// the texture where it answers `None` and refuses for the cause it answers elsewhere. A
    /// texture buffer (`MTLTextureTypeTextureBuffer`), a view of the buffer's bytes, is never
    /// copied: `None`, its descriptor unchecked. [`Device::texture_copy_cause`] answers the same
    /// for a buffer over an import of host memory before the import is made.
    ///
    /// What each cause depends on, so that a caller may keep an answer; the descriptor is its pixel
    /// format, usage, width, height and swizzle:
    /// - [`OverCause::HostMemory`], [`OverCause::DmaBuf`], [`OverCause::DmaBufs`],
    ///   [`OverCause::Dedicated`], [`OverCause::Linear`],
    ///   [`OverCause::LinearFeatures`] and [`OverCause::ViewStorage`]: the descriptor and the kind
    ///   of memory the buffer's bytes lie in (an import's or export's kind, or a block of the
    ///   runtime's own), never the buffer or its place. Such a texture over any buffer of that kind
    ///   of memory is copied, so a caller may keep the answer per descriptor and kind of memory and
    ///   import no further buffer to ask it again.
    /// - [`OverCause::Pitch`]: the descriptor, the kind of memory and `bytes_per_row`, never a place
    ///   or a length. Where the device lays the image at another pitch without an optional usage
    ///   than with it, another place may still take the image with it. Over a dma-buf this cause
    ///   and [`OverCause::Alignment`] say that the explicit image did not lie there either, so they
    ///   depend too on what [`OverCause::PlaneLayout`] and [`OverCause::Allocations`] do.
    /// - [`OverCause::RenderReach`]: the descriptor, the kind of memory, `bytes_per_row` and the
    ///   buffer's bytes from `offset` on (its length less `offset`), never the buffer's place in its
    ///   block. It is a render target's alone (Metal's unknown usage included), whose image's bytes
    ///   pass its height of rows or the bytes from `offset` on: from a height of rows on, more bytes
    ///   change nothing, and a refusal holds for every fewer.
    /// - [`OverCause::Alignment`]: the descriptor, the kind of memory, and the texture's place in the
    ///   block's allocation, which the buffer's offset in its block plus `offset` moves, modulo the
    ///   image's memory alignment; never a length.
    /// - [`OverCause::ImageMemory`]: the descriptor, the memory's type, that place and the block's
    ///   length.
    /// - [`OverCause::Spilled`]: the block. [`OverCause::PlaneLayout`], over a dma-buf: the
    ///   descriptor, `bytes_per_row`, that place and the dma-buf's length, on which `RenderReach`
    ///   depends there too.
    /// - [`OverCause::Allocations`]: the device's live allocations and the textures' own imports of
    ///   dma-bufs live when it is asked, and the process's spare fds when it is asked or when the
    ///   buffer's block was imported: the call makes and closes one duplicate of the dma-buf's fd to
    ///   ask it.
    ///
    /// The first that holds is the answer: the first item's causes, [`OverCause::Spilled`], then
    /// `Pitch` (or `PlaneLayout`), `RenderReach`, `Alignment` and `ImageMemory`, each only where
    /// those before it do not hold.
    ///
    /// Err: as [`Buffer::new_texture`], but for its index's refusals.
    pub fn texture_copy_cause(
        &self,
        descriptor: &TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Option<OverCause>, Error> {
        let device = self.device();
        let ground = Ground::of(device.core(), self);
        let d = self.over_descriptor(descriptor);
        device.over_cause(&d, &ground, (offset, bytes_per_row))
    }

    /// A surface plane's texture over this buffer, as [`Buffer::new_texture`] makes it, but that
    /// with no index a plane shaders read or write is reached through its views alone
    /// ([`Device::new_texture_for_views`]).
    pub(crate) fn new_plane_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Texture, Error> {
        let reach = match index {
            Some(_) => Reach::Index(index),
            None => Reach::Views,
        };
        self.texture_over(
            descriptor,
            reach,
            (offset, bytes_per_row),
            Unplaced::Plane,
            None,
        )
    }

    /// A texture of `descriptor` over this buffer at `offset`, rows `bytes_per_row` apart,
    /// reached as `reach` says; where it would not lie in place, as `unplaced` says; where it
    /// lies in place over host memory's import, with `fence` around its restore. A texture buffer
    /// restores nothing.
    fn texture_over(
        &self,
        descriptor: &TextureDescriptor,
        reach: Reach,
        (offset, bytes_per_row): (u64, u64),
        unplaced: Unplaced,
        fence: Option<&mut dyn RestoreFence>,
    ) -> Result<Texture, Error> {
        over_format(descriptor)?;
        let d = self.over_descriptor(descriptor);
        if d.texture_type == TextureType::TextureBuffer {
            let usage = texel_shape(&d)?;
            let at = (offset, bytes_per_row);
            return (self.device()).texel_texture(&d, usage, reach, self, at, false);
        }
        let over = Source::Over(self, offset, bytes_per_row, unplaced);
        self.device().texture(&d, reach, over, fence)
    }

    /// `descriptor` of a texture over this buffer: of the buffer's storage mode, whatever the
    /// descriptor's, as Metal's texture over a buffer takes the buffer's: Managed over a Managed
    /// buffer, with a device copy or, with unified memory, none.
    fn over_descriptor(&self, descriptor: &TextureDescriptor) -> TextureDescriptor {
        TextureDescriptor {
            storage_mode: self.over_mode(),
            ..*descriptor
        }
    }

    /// The buffer's storage mode, which a texture over it takes.
    fn over_mode(&self) -> StorageMode {
        match (BufferObject::managed(self), self.held().0.memory.class) {
            (true, _) => StorageMode::Managed,
            (false, MemoryClass::Shared) => StorageMode::Shared,
            (false, MemoryClass::Private) => StorageMode::Private,
        }
    }

    /// Err: [`Refusal::TiledTextureNotShared`] where Metal makes no tiled texture over it. It makes
    /// one over a Shared buffer, and over a Managed one with unified memory, whose bytes the GPU
    /// reads as a Shared buffer's.
    fn shared_for_tiled(&self) -> Result<(), Error> {
        let storage_mode = self.over_mode();
        match storage_mode {
            StorageMode::Shared => Ok(()),
            StorageMode::Managed if self.held().1.is_none() => Ok(()),
            _ => Err(Error::Refused(Refusal::TiledTextureNotShared {
                storage_mode,
            })),
        }
    }
}

/// Metal's refusal of a texture over a buffer of `descriptor`'s pixel format where it is a
/// compressed, depth or stencil one ([`Refusal::BufferTextureFormat`]): decided by the format
/// alone, the same on every device. A block extent makes it compressed; else a depth aspect makes
/// it depth, a format of both aspects included, and a stencil aspect alone stencil.
fn over_format(descriptor: &TextureDescriptor) -> Result<(), Error> {
    let pixel_format = descriptor.pixel_format;
    let aspects = formats::aspects(pixel_format).map(vk::ImageAspectFlags::from);
    let has = |aspect| aspects.is_some_and(|aspects| aspects.contains(aspect));
    let class = if formats::block_extent(pixel_format).is_some() {
        BufferTextureClass::Compressed
    } else if has(vk::ImageAspectFlags::DEPTH) {
        BufferTextureClass::Depth
    } else if has(vk::ImageAspectFlags::STENCIL) {
        BufferTextureClass::Stencil
    } else {
        return Ok(());
    };
    Err(Error::Refused(Refusal::BufferTextureFormat {
        pixel_format,
        class,
    }))
}

/// What a texture buffer's offset and width take on the device: Vulkan 1.3's texel-buffer
/// alignment properties and `maxTexelBufferElements`, read once at device creation.
#[derive(Clone, Copy)]
pub(crate) struct TexelLimits {
    /// The uniform and then the storage texel buffer's offset alignment in bytes
    /// (`uniformTexelBufferOffsetAlignmentBytes`, `storageTexelBufferOffsetAlignmentBytes`), each
    /// with whether a texel's own size suffices where it is less
    /// (`…TexelBufferOffsetSingleTexelAlignment`).
    pub(crate) alignments: [(u64, bool); 2],
    /// `maxTexelBufferElements`: the most texels a texture buffer holds.
    pub(crate) max_elements: u32,
}

impl TexelLimits {
    /// The alignment of a texture buffer's first texel in its `VkBuffer`, for a texel of `texel`
    /// bytes: for each of the uniform and the storage texel buffer, its alignment in bytes, or
    /// the texel's bytes where those are less and one texel suffices; the larger of the two, as
    /// its one view is of a buffer of both usages (`VUID-VkBufferViewCreateInfo-buffer-02750`,
    /// `-02751`). Vulkan takes a texel of a multiple of three bytes at its component's size; such a
    /// texel, which no Metal texture-buffer format has, takes the alignment in bytes, a multiple
    /// of that.
    pub(crate) fn alignment(&self, texel: u64) -> u64 {
        let effective = |(bytes, single): (u64, bool)| match single && texel.is_power_of_two() {
            true => bytes.min(texel),
            false => bytes,
        };
        effective(self.alignments[0]).max(effective(self.alignments[1]))
    }
}

/// What a texture buffer of a pixel format holds ([`texel_form`]).
struct TexelForm {
    /// Its buffer view's format.
    format: vk::Format,
    /// A texel's bytes.
    bytes: u32,
    /// The bytes of one element of its view: a texel's, or a word's where it is held as words.
    element: u32,
    /// How it holds its texels as words, where it does (`metal::format::texel_buffer_words`).
    words: Option<formats::TexelWords>,
    /// The format's storage texel buffers are written through an image declared without a
    /// format.
    writes: bool,
    /// The format's storage texel buffers are read through an image declared without a format
    /// ([`TextureInner`]'s `storage_reads`).
    reads: bool,
}

/// What a texture buffer of `pf` made with `usage` holds on the device of `core`, as
/// `metal::format::texel_buffer_form` decides for the device, one answer per format and usage: the
/// format's own view, of one color texel an element, which the device holds directly as a uniform
/// texel buffer, a storage texel buffer and a storage texel buffer written without a format, and,
/// made both to be read and to be written (`metal::format::texel_buffer_read_write`), read
/// without a format, as its one view is of a buffer of both usages and its format takes both
/// (`VUID-VkBufferViewCreateInfo-format-08778`, `-08779`); else words, a view of `R32_UINT`, which
/// Vulkan requires as both texel buffers, whose texels shaders convert, and whose storage element
/// is declared with that format, so neither its writes nor its reads ask a format's bits for a
/// storage texel buffer without a format; else, for a format with no word layout, its own view of
/// the two texel buffers alone, whose write or read without a format a dispatch then refuses
/// where the format lacks it ([`TexelForm`]'s `writes` and `reads`).
///
/// Err: [`Gap::TextureFormat`] for any other format.
fn texel_form(core: &Core, pf: PixelFormat, usage: TextureUsage) -> Result<TexelForm, Error> {
    let gap = |cause| {
        Error::Unsupported(Gap::TextureFormat {
            pixel_format: pf,
            cause,
        })
    };
    (TextureWord::of(pf, TextureSwizzleChannels::DEFAULT))
        .ok_or_else(|| gap(TextureFormatCause::Word))?;
    let profile = core.translator.profile();
    match (formats::texel_buffer_form(pf, usage, profile))
        .ok_or_else(|| gap(TextureFormatCause::TexelBuffer))?
    {
        formats::TexelBufferForm::Words(words) => Ok(TexelForm {
            format: words.element_format().into(),
            bytes: words.bytes,
            element: words.element_bytes(),
            words: Some(words),
            writes: true,
            reads: true,
        }),
        formats::TexelBufferForm::View(format) => {
            let block = (format.block()).ok_or_else(|| gap(TextureFormatCause::FormatQuery))?;
            let supports = |use_| profile.supports_format(format, use_);
            Ok(TexelForm {
                format: format.into(),
                bytes: block.size,
                element: block.size,
                words: None,
                writes: supports(FormatUsage::StorageTexelBufferWriteWithoutFormat),
                reads: supports(FormatUsage::StorageTexelBufferReadWithoutFormat),
            })
        }
    }
}

/// The usage a texture buffer of `d` takes, where `d` is Metal's texture buffer: a width of texels
/// in one row, level, sample and slice, read through each channel's own swizzle.
///
/// Err: [`Refusal::TextureZeroExtent`], [`Refusal::TextureExtentForType`],
/// [`Refusal::TextureArrayLength`], [`Refusal::TextureSampleCount`],
/// [`Refusal::TextureLevelCount`] and [`Refusal::TextureSwizzleWithWrites`] for any other,
/// [`Refusal::ChromaPairs`] for a 4:2:2 format, [`Refusal::DepthStencilTextureType`] for a depth or
/// stencil one.
fn texel_shape(d: &TextureDescriptor) -> Result<TextureUsage, Error> {
    depth_stencil_type(d)?;
    let refused = |refusal| Err(Error::Refused(refusal));
    // Metal makes a 4:2:2 texture of the 2D type alone.
    if matches!(d.pixel_format, PixelFormat::GBGR422 | PixelFormat::BGRG422) {
        return refused(Refusal::ChromaPairs {
            pixel_format: d.pixel_format,
            rule: ChromaPairsRule::TextureType,
        });
    }
    if d.width == 0 || d.height == 0 || d.depth == 0 {
        return refused(Refusal::TextureZeroExtent);
    }
    if d.height != 1 || d.depth != 1 {
        return refused(Refusal::TextureExtentForType);
    }
    if d.array_length != 1 {
        return refused(Refusal::TextureArrayLength {
            array_length: d.array_length,
        });
    }
    if d.sample_count != 1 {
        return refused(Refusal::TextureSampleCount {
            sample_count: d.sample_count,
        });
    }
    if d.mipmap_level_count != 1 {
        return refused(Refusal::TextureLevelCount {
            levels: d.mipmap_level_count,
            max: 1,
        });
    }
    let usage = usage_taken(d);
    if d.swizzle != TextureSwizzleChannels::DEFAULT
        && usage.intersects(TextureUsage::SHADER_WRITE | TextureUsage::RENDER_TARGET)
    {
        return refused(Refusal::TextureSwizzleWithWrites);
    }
    Ok(usage)
}

/// The elements of the view of a texture buffer of `d`'s width in `form`: its texels, or where
/// `form` holds the format as words, whole words, the last holding its padding texels
/// (`TextureWord::of_texture_buffer`), and two a texel of eight bytes; no more than the device's
/// `maxTexelBufferElements`.
///
/// Err: [`Limit::TextureSize`] for a wider one, naming the widest in texels.
fn texel_width(core: &Core, d: &TextureDescriptor, form: &TexelForm) -> Result<u32, Error> {
    let max = core.texels.max_elements;
    let elements = match form.words {
        Some(words) => words.elements(d.width).map(|(n, _)| n),
        None => Some(d.width),
    };
    match elements {
        Some(n) if n <= max => Ok(n),
        _ => {
            let max_width = match form.words {
                Some(words) if words.wide() => max / 2,
                Some(words) => max.saturating_mul(words.texels_per_word()),
                None => max,
            };
            Err(Error::Limit(Limit::TextureSize {
                extent: [d.width, 1, 1],
                layers: 1,
                max_extent: [max_width, 1, 1],
                max_layers: 1,
            }))
        }
    }
}

impl Device {
    /// `minimumTextureBufferAlignmentForPixelFormat:`: what a texture buffer's offset in its
    /// buffer is a multiple of ([`Buffer::new_texture`]), the device's texel-buffer offset
    /// alignment for the element of the format's view: for each of the uniform and the storage
    /// texel buffer, Vulkan 1.3's `…TexelBufferOffsetAlignmentBytes`, or the element's bytes where
    /// those are less and the device's `…TexelBufferOffsetSingleTexelAlignment` says one element
    /// suffices; the larger of the two. Metal's query names no usage, and a texture buffer of the
    /// format made both to be read and to be written may be held as words, a 4-byte element,
    /// where one made otherwise is the format's own view (`metal::format::texel_buffer_form`), so
    /// the answer is the larger of those two views' alignments. The answer differs by device, as Metal's does by GPU, and is never more
    /// than 256, Vulkan's bound on both, so it divides the multiple of 256 every buffer the
    /// consumer places by [`Device::heap_buffer_size_and_align`]'s rule starts at. No Vulkan call
    /// is made. Metal documents the alignment for the offset and the row's bytes; the runtime
    /// takes any `bytesPerRow` that covers the row, as a texture buffer's one row reads no other.
    ///
    /// Err: [`Gap::TextureFormat`] for a format the runtime makes no texture buffer of on the
    /// device: one held through a conversion or a component mapping, compressed, of depth or
    /// stencil, or whose buffer features lack the uniform or the storage texel buffer.
    pub fn minimum_texture_buffer_alignment(
        &self,
        pixel_format: PixelFormat,
    ) -> Result<u64, Error> {
        let core = self.core();
        // The larger of the format's two forms' alignments: a texture buffer made both to be read
        // and to be written may be words where one made to be read or written alone is the
        // format's own view.
        let usages = [
            TextureUsage::SHADER_READ,
            TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        ];
        let mut alignment = 0;
        for usage in usages {
            let form = texel_form(core, pixel_format, usage)?;
            alignment = alignment.max(core.texels.alignment(u64::from(form.element)));
        }
        Ok(alignment)
    }

    /// [`Device::heap_texture_size_and_align`] of a texture buffer: its texels' bytes, the width
    /// times a texel's, unrounded, at the largest of Metal's alignment of 16, the device's
    /// texel-buffer offset alignment for the format
    /// ([`Device::minimum_texture_buffer_alignment`]) and its `nonCoherentAtomSize`. No Vulkan
    /// call is made.
    ///
    /// Err: as [`Buffer::new_texture`] of the descriptor, but for the index and the buffer's
    /// layout.
    fn heap_texels_fit(&self, d: &TextureDescriptor) -> Result<SizeAndAlign, Error> {
        let core = self.core();
        texel_shape(d)?;
        let form = texel_form(core, d.pixel_format, d.usage)?;
        texel_width(core, d, &form)?;
        let texel = u64::from(form.bytes);
        Ok(SizeAndAlign {
            size: u64::from(d.width) * texel,
            align: core.texels.alignment(texel).max(16).max(core.atom),
        })
    }

    /// A heap's own texture buffer of `descriptor` at `offset` in `heap`, reached as `reach` says
    /// ([`Device::new_heap_texture`]): a buffer of its texels' bytes placed there as
    /// [`Device::new_heap_buffer`] places one, and the texture buffer over the buffer's bytes from
    /// their first as [`Buffer::new_texture`] makes one, which takes the heap's id and the
    /// buffer's placement in it.
    ///
    /// Err: as [`Device::heap_texture_size_and_align`] and [`Buffer::new_texture`];
    /// [`Error::NoSuchBlock`]; [`Refusal::HeapTexturePlace`] for a heap range that leaves its
    /// block, or texels that do not fit in the heap at `offset` or are not aligned there as
    /// [`Device::heap_texture_size_and_align`] answers.
    fn heap_texels(
        &self,
        descriptor: &TextureDescriptor,
        reach: Reach,
        heap: HeapRange,
        offset: u64,
    ) -> Result<Texture, Error> {
        let fit = self.heap_texels_fit(descriptor)?;
        let block = self.heap_block(heap.block)?;
        let at = heap.offset.checked_add(offset);
        let fits = (heap.offset.checked_add(heap.len)).is_some_and(|end| end <= block.memory.len)
            && offset
                .checked_add(fit.size)
                .is_some_and(|end| end <= heap.len)
            && at.is_some_and(|at| (block.memory.base() + at).is_multiple_of(fit.align));
        if !fits {
            return Err(Error::Refused(Refusal::HeapTexturePlace {
                offset,
                size: fit.size,
                align: fit.align,
                heap_len: heap.len,
            }));
        }
        let bytes = self.new_heap_buffer(heap, offset, fit.size)?;
        let d = bytes.over_descriptor(descriptor);
        let usage = texel_shape(&d)?;
        self.texel_texture(&d, usage, reach, &bytes, (0, fit.size), true)
    }

    /// A texture buffer of `descriptor` over `buffer`'s bytes from `offset`, rows `bytes_per_row`
    /// apart, reached as `reach` says, as [`Buffer::new_texture`] makes it: one buffer view of
    /// the bytes shaders reach. `usage` is the usage its descriptor's checks took
    /// ([`texel_shape`]), or a view's parent's ([`Texture::new_texture_view`]). Where `heaps` (a
    /// heap's own, [`Device::new_heap_texture`]), it takes the buffer's heap and placement as its
    /// own, and so has no buffer of the consumer's ([`TextureBacking::Texture`]).
    fn texel_texture(
        &self,
        descriptor: &TextureDescriptor,
        usage: TextureUsage,
        reach: Reach,
        buffer: &Buffer,
        (offset, bytes_per_row): (u64, u64),
        heaps: bool,
    ) -> Result<Texture, Error> {
        let d = *descriptor;
        let core = self.core();
        let refused = |refusal| Err(Error::Refused(refusal));
        let index = match reach {
            Reach::Index(index) if reached(d.pixel_format, usage) != index.is_some() => {
                return refused(Refusal::TextureIndex { index });
            }
            Reach::Index(index) => index,
            Reach::Views | Reach::TransientFallback(_) => None,
        };
        let form = texel_form(core, d.pixel_format, d.usage)?;
        let alignment = core.texels.alignment(u64::from(form.element));
        if !offset.is_multiple_of(alignment) {
            return refused(Refusal::TextureBufferAlignment {
                pixel_format: d.pixel_format,
                offset,
                alignment,
            });
        }
        let row = u64::from(d.width) * u64::from(form.bytes);
        let len = buffer.length();
        if bytes_per_row < row || offset.checked_add(row).is_none_or(|end| end > len) {
            return refused(Refusal::BufferTextureLayout {
                offset,
                bytes_per_row,
                len,
            });
        }
        let elements = texel_width(core, &d, &form)?;
        let range = match form.words {
            Some(_) => u64::from(elements) * u64::from(form.element),
            None => row,
        };
        // The bytes shaders reach: a Managed buffer's device copy, where it has one. A view of
        // words ends on the word after the last texel's, inside the buffer's block.
        let (of, base) = buffer.device_range();
        let tail = buffer.device_tail();
        if !(base + offset).is_multiple_of(alignment) || offset + range > tail {
            return Err(Error::Unsupported(Gap::TextureOverBuffer {
                pixel_format: d.pixel_format,
            }));
        }
        // A swizzle the format's read shows, which shaders read from the device's table.
        let swizzle = match formats::swizzle_reads_unchanged(d.pixel_format, d.swizzle) {
            true => TexelSwizzle::default(),
            false => TexelSwizzle::of(d.swizzle),
        };
        if swizzle != TexelSwizzle::default() {
            index_tables::address(core, IndexTable::TexelSwizzles)?;
        }
        // SAFETY: the buffer is the device's, of both texel-buffer usages, whose format features
        // the format holds (`texel_form`); the range lies in its block's bytes, at the alignment
        // both usages take, its elements no more than `maxTexelBufferElements`.
        let view = unsafe { texel_view(core, form.format, (of, base + offset), range) }?;
        core.counters.rise(Gauge::Textures);
        // The uniform element where shaders read it, the storage one where they write it: the
        // format holds the storage texel buffer (`texel_form`), which a slot declared with a
        // format, a texture atomic's, writes through whatever its formatless writes take.
        let elements = [
            usage.contains(TextureUsage::SHADER_READ),
            usage.contains(TextureUsage::SHADER_WRITE),
        ];
        let index = match index {
            Some(index) => {
                let views = texel_elements(view, elements);
                // SAFETY: the view lives until the reaper frees it, once the texture buffer's
                // elements are null or another object's.
                let placed = unsafe {
                    (core.arrays).place_texels(
                        &core.device,
                        &core.counters,
                        (index, views),
                        swizzle,
                    )
                };
                match placed {
                    Ok(owner) => Some((index, owner)),
                    Err(error) => {
                        // SAFETY: no element holds the view, and nothing else has it.
                        unsafe { core.device.destroy_buffer_view(view, None) };
                        core.counters.fall(Gauge::Textures);
                        return Err(error);
                    }
                }
            }
            None => None,
        };
        // A storage element at an index reaches the bytes outside every bound slot, as an
        // address does (`crate::over::PrivateOvers`).
        if index.is_some() && elements[1] {
            buffer.address_out();
        }
        let object = buffer.object();
        let (heap, place) = match heaps {
            true => (object.heap().cloned(), object.placement().cloned()),
            false => (None, None),
        };
        let named = Named {
            buffer: Arc::clone(object),
            place: BytesPlace {
                offset,
                bytes_per_row,
                bytes_per_image: 0,
            },
            form: Form::InPlace,
            owed: None,
            surface: false,
        };
        let clear_converted = formats::clear_converted(d.pixel_format);
        let inner = TextureInner {
            kept_by: crate::kept::KeptBy::default(),
            core: Arc::clone(core),
            program: Arc::clone(self.program()),
            descriptor: d,
            body: Body::Texels(Texels {
                view,
                elements,
                writes: form.writes,
                words: form.words.is_some(),
            }),
            format: form.format,
            storage_reads: form.reads,
            alias: None,
            read_form: None,
            views_usage: None,
            attachment_word: None,
            unit: Some(CopyUnit {
                aspect: vk::ImageAspectFlags::COLOR,
                bytes: form.bytes,
                block: [1, 1],
            }),
            index,
            word: TextureWord::of_texture_buffer(d.pixel_format, d.width, d.usage)
                .ok_or(Error::Unsupported(Gap::TextureFormat {
                    pixel_format: d.pixel_format,
                    cause: TextureFormatCause::Word,
                }))?
                .0,
            id: core.ids.take(),
            heap,
            place,
            named: Some(named),
            fed: None,
            view: None,
            emulation: FormatEmulation::Direct,
            unasked: None,
            declared: AtomicBool::new(false),
            lent: Mutex::default(),
            attachments: AttachmentViews::default(),
            shadow: None,
            levels: Made::default(),
            words: Made::default(),
            read_levels: Made::default(),
            two_plane: false,
            clear_converted,
            plain: false,
            plain_over: false,
            planes: None,
            rows: None,
            transient_fetch: None,
            stencil_values: Mutex::default(),
            stencil: Made::default(),
            units: PlacedView::default(),
            resolved: PlacedView::default(),
            parts: PartFetches::new(vk::ComponentMapping::default()),
        };
        if form.words.is_some() {
            (self.program()).rise(&core.counters, Lives::WordBuffer);
        }
        if inner.texel_swizzle().is_some() {
            (self.program()).rise(&core.counters, Lives::SwizzledBuffer);
        }
        Ok(Texture {
            inner: Arc::new(inner),
            device: self.clone(),
        })
    }
}

/// A texture over a buffer in an image of its own: the copy between the bytes shaders reach of
/// the buffer and its image (`crate::over`).
#[derive(Clone, Copy)]
pub(crate) struct OverCopy {
    pub(crate) image: vk::Image,
    /// The image's layout before and after the copy: its home, or, in a pass that renders the
    /// image, the layout the pass holds it in (`crate::pass::Pass::hold`).
    pub(crate) layout: vk::ImageLayout,
    /// The layouts a copy into the image and a copy back name it in ([`Image::copy_layout`] of
    /// the transfer destination and source layouts): home itself under unified image layouts.
    pub(crate) into_layout: vk::ImageLayout,
    pub(crate) back_layout: vk::ImageLayout,
    pub(crate) aspects: vk::ImageAspectFlags,
    /// The `VkBuffer` of the bytes shaders reach: the block's, or a Managed buffer's device copy's.
    pub(crate) buffer: vk::Buffer,
    pub(crate) region: vk::BufferImageCopy,
    /// The texture's copy unit, which a copy back's regions take ([`copy_out::regions`]).
    pub(crate) unit: CopyUnit,
    /// The texels' bytes in the buffer, from its start: `start..end`.
    pub(crate) range: (u64, u64),
    /// The memory the texels lie in: those bytes of the buffer, in its block, which the Shared
    /// rules track (`crate::over`).
    pub(crate) memory: Span,
    /// The texels' bytes.
    pub(crate) bytes: u64,
    /// The buffer is Shared: the host reads what a copy back writes.
    pub(crate) shared: bool,
    /// The class of the memory the bytes shaders reach are in, `None` for a Managed buffer's
    /// device copy (`Metrics::over_copy_bytes_private`, `Metrics::over_copy_bytes_shared`).
    pub(crate) class: Option<MemoryClass>,
    /// The bytes shaders reach are in an imported block (`Metrics::over_copies_imported`).
    pub(crate) imported: bool,
    /// The bytes shaders reach are in a block no host write reaches
    /// (`crate::memory::Memory::host_unwritten`), whose copies in wait for an event that changes
    /// them (`crate::over::PrivateOvers`).
    pub(crate) on_events: bool,
    /// Why the texture is not in place (the pair of [`Metrics`](crate::Metrics) its copies count
    /// in too), and its pixel format, size and usage: the kind its copies name
    /// ([`Counters::over_copy_kinds`]).
    pub(crate) kind: OverCopyKind,
}

impl OverCopy {
    /// The texels it copies: the texture's one level and slice, whole.
    pub(crate) fn texels(&self) -> TexelBox {
        let vk::Extent3D { width, height, .. } = self.region.image_extent;
        [0, 0, width, height]
    }

    /// The copy of the texels in `texels` alone, out to whole blocks of the format, in the level.
    /// Its range and memory stay the whole texture's, which the Shared rules track.
    pub(crate) fn of(mut self, [x, y, right, bottom]: TexelBox) -> OverCopy {
        let vk::Extent3D { width, height, .. } = self.region.image_extent;
        let [across, down] = self.unit.block;
        let (x, y) = (x - x % across, y - y % down);
        let (right, bottom) = (
            right.next_multiple_of(across).min(width),
            bottom.next_multiple_of(down).min(height),
        );
        let row = match self.region.buffer_row_length {
            0 => width,
            length => length,
        };
        let texel = u64::from(self.unit.bytes);
        let blocks = |texels: u32| u64::from(texels.div_ceil(across));
        self.region.buffer_row_length = row;
        self.region.buffer_offset += u64::from(y / down) * blocks(row) * texel + blocks(x) * texel;
        self.region.image_offset.x += x as i32;
        self.region.image_offset.y += y as i32;
        self.region.image_extent.width = right - x;
        self.region.image_extent.height = bottom - y;
        self.bytes = blocks(right - x) * u64::from((bottom - y).div_ceil(down)) * texel;
        self
    }
}

impl crate::kept::Handle for Texture {
    type Kept = Arc<TextureInner>;

    fn object(&self) -> &Arc<TextureInner> {
        &self.inner
    }

    fn address_of(object: &Arc<TextureInner>) -> usize {
        Arc::as_ptr(object) as *const () as usize
    }

    fn kept_by(object: &Arc<TextureInner>) -> Option<&crate::kept::KeptBy> {
        Some(&object.kept_by)
    }
}

/// A surface plane's image in place, made and bound by `crate::surface`, for
/// [`Device::surface_texture`]: its own import, its memory's bytes, its usage and view-format list,
/// and the opaque handle's allocation it is bound in. The image and the import go as this drops,
/// where no texture took them.
pub(crate) struct SurfaceImage<'a> {
    pub(crate) image: OwnedImage<'a>,
    /// The plane's own import, which the image is bound to; `None` for one bound in `block`. After
    /// the image, so that it is freed after it.
    pub(crate) import: Option<OwnedMemory<'a>>,
    pub(crate) bytes: u64,
    pub(crate) usage: vk::ImageUsageFlags,
    /// The image's own format: the texture's, or one its texture views as the texture's, which
    /// `view_formats` then lists with it.
    pub(crate) format: vk::Format,
    pub(crate) view_formats: Vec<vk::Format>,
    pub(crate) block: Option<Arc<Block>>,
    /// A Direct3D 11 texture's (`Device::import_d3d11_surface`, on Windows): no upload moves its
    /// image, made undefined as a placeholder; each acquire takes it from the general layout,
    /// the layout Vulkan implies for it outside Vulkan (section 12.5.2, [`Image::handed`]).
    pub(crate) d3d11: bool,
    /// The other API's queue family, which its hand-overs name (`crate::handed`):
    /// `VK_QUEUE_FAMILY_EXTERNAL`, or `VK_QUEUE_FAMILY_FOREIGN_EXT` for a dma-buf's plane.
    pub(crate) family: u32,
    /// The image is `LINEAR` and its format renders only through
    /// `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` (`crate::surface::Query::plane`):
    /// the image is marked ([`Image`]'s `stand_ins`).
    pub(crate) linear_attachment: bool,
}

impl Device {
    /// A surface plane's texture of `d`, checked as [`Buffer::new_texture`] checks a texture
    /// over a buffer: its image format, the image usage its uses ask, its view formats and its
    /// texel's bytes. The plane's image is made by the surface's rule, never extended for its
    /// views' storage (`Plan`'s `extended`).
    ///
    /// Err: as [`Device::new_texture`]; [`Gap::TextureFormat`] for a plane that would render
    /// through its word (`Plan`'s `attachment_word`), which no surface's image lists.
    pub(crate) fn plane_plan(
        &self,
        d: &TextureDescriptor,
    ) -> Result<crate::surface::PlanePlan, Error> {
        let plan = self.prepare_over(d)?.1.unextended();
        if plan.attachment_word.is_some() {
            return Err(Error::Unsupported(Gap::TextureFormat {
                pixel_format: d.pixel_format,
                cause: TextureFormatCause::PlaneWord,
            }));
        }
        let texel = over_texel(d, &plan)?;
        Ok(crate::surface::PlanePlan {
            format: plan.format,
            usage: plan.linear_usage(),
            looped: plan.reads_attachments() && self.core().capabilities.feedback_loop,
            inputs: !self.core().capabilities.feedback_loop
                && plan.aspects == vk::ImageAspectFlags::COLOR
                && plan.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT),
            view_formats: plan.view_formats.clone(),
            texel,
        })
    }

    /// The texture of a surface plane's image, at `index` as for [`Device::new_texture`]: its
    /// home layout general, from undefined at its making, which the surface's make owes the
    /// submission that takes its upload ([`Image::making_move`]), or, a Direct3D 11 texture's, general
    /// as each acquire takes it, with no move ([`Image::handed`]). Its format is the
    /// descriptor's, a view of the image's own where they differ. The texture holds the image,
    /// which its drop frees with its memory. It takes `unit`'s id in the hazard sets, the
    /// surface's ([`HeapId::unit`]). An exported surface's plane in place takes the surface's
    /// `aliases`, which the caller joins it to (`crate::handed::Aliases`); a Direct3D 11 plane
    /// none.
    ///
    /// Err: [`Refusal::TextureIndex`]; [`Gap::SurfaceUsage`] for a usage the texture's uses ask
    /// that the image lacks; [`Error::Vulkan`] where a view cannot be made; what the texture's
    /// index takes.
    pub(crate) fn surface_texture(
        &self,
        descriptor: &TextureDescriptor,
        index: Option<u32>,
        made: SurfaceImage<'_>,
        unit: Arc<HeapId>,
        aliases: Option<Arc<Aliases>>,
    ) -> Result<Texture, Error> {
        let core = self.core();
        let d = *descriptor;
        let (shape, plan, usage) = self.prepare_over(&d)?;
        // With no index, a plane shaders reach is reached through its views alone.
        if index.is_some() && !reached(d.pixel_format, usage) {
            return Err(Error::Refused(Refusal::TextureIndex { index }));
        }
        // The plane's image is made by the surface's rule ([`Device::plane_plan`]).
        let mut plan = plan.unextended();
        plan.read_form = plan.read_form.filter(|form| {
            [plan.format, made.format].contains(&form.format)
                || made.view_formats.contains(&form.format)
        });
        let missing = plan.linear_usage() & !made.usage;
        if !missing.is_empty() {
            return Err(Error::Unsupported(Gap::SurfaceUsage {
                pixel_format: d.pixel_format,
                missing: missing.as_raw(),
            }));
        }
        let mut views = Parts::default();
        // SAFETY: the image is the device's and bound, of the plan's format or mutable with it
        // listed, with the plan's usage and more, which the plan's format's features hold.
        let made_views = unsafe { views.views(core, made.image.raw, &shape, &plan, made.usage) };
        let (sampled, storage) = match made_views {
            Ok(made_views) => made_views,
            Err(error) => {
                // SAFETY: nothing else holds the views; `views` holds no image.
                unsafe { views.destroy(core) };
                return Err(error);
            }
        };
        core.counters.rise(Gauge::Textures);
        let home = vk::ImageLayout::GENERAL;
        let general = made.d3d11;
        // A view of the image's format as the texture's takes the image's usage that its own
        // format's features hold, as a texture view of another format does.
        let views_usage = (made.format != plan.format).then_some(made.usage & plan.supported);
        // A draw may read an attachment of its own pass through it as through a texture of its
        // own image: in the feedback layout where the plane's image took the feedback usage
        // (`crate::surface`), else through a copy into its shadow, as it reads a Direct3D 11
        // plane, whose image never takes it (`Device::import_d3d11_surface`).
        let looped = made
            .usage
            .contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT);
        let shadowing = (!looped && plan.reads_attachments() && plan.shadow_offered(core, &shape))
            .then(|| {
                Box::new(Shadowing {
                    made: (d, shape, plan.shadow()),
                    shadow: Made::default(),
                })
            });
        let image = Arc::new(Image {
            core: Arc::clone(core),
            image: made.image.kept(),
            backing: made.import.map_or(Backing::InBlock, OwnedMemory::kept),
            bytes: made.bytes,
            sampled,
            storage,
            home,
            attachment_reads: looped || shadowing.is_some(),
            positions: false,
            shadowing,
            shadow: false,
            resolving: None,
            aspects: plan.aspects,
            format: made.format,
            usage: made.usage,
            view_formats: made.view_formats,
            cube: false,
            stand_ins: made.linear_attachment.then(Box::default),
            depth_resolved: OnceLock::new(),
            blocks: None,
            first: vk::ImageLayout::UNDEFINED,
            // A Direct3D 11 plane owes no move: each acquire takes it from the general layout
            // (`Image::handed`). An exported one's is its making's (`Image::making_move`).
            homed: AtomicBool::new(general),
            released: Mutex::new(None),
            waiting: AtomicBool::new(false),
            depth_zeros: AtomicU8::new(0),
            imported: None,
            zero: None,
            drawable: None,
            plane: None,
            _under: Some(Under::Surface {
                _block: made.block,
                d3d11: general,
                family: made.family,
                aliases,
            }),
        });
        let shadow = ShadowView::of(&image, &plan, index, shape.view_type, whole);
        let unasked = sampled.and_then(|_| self::unasked(&plan, &d, home, (false, false)));
        // The texture's elements of set 1, written as it takes its index; a refusal frees the
        // image as `image` drops.
        let index = match index {
            Some(index) => {
                let element = match plan.read {
                    true => sampled.map(|view| (view, home)),
                    false => sampled.zip(unasked),
                };
                let looped = sampled.filter(|_| image.looped());
                // SAFETY: the texture's views are live; its image is in its home layout whenever
                // work uses it: its making's command buffer moves it ahead of that work, or its
                // acquire takes it general.
                let owner = unsafe {
                    (core.arrays).place_texture(
                        &core.device,
                        &core.counters,
                        index,
                        (element, storage, None),
                        (looped, None),
                    )
                }?;
                Some((index, owner))
            }
            None => None,
        };
        // A 4:2:2 texture counts live while it lives ([`Lives::Chroma`]).
        if plan.emulation == FormatEmulation::ChromaPairs {
            (self.program()).rise(&core.counters, Lives::Chroma);
        }
        let clear_converted = formats::clear_converted(d.pixel_format);
        let mut inner = TextureInner {
            kept_by: crate::kept::KeptBy::default(),
            core: Arc::clone(core),
            program: Arc::clone(self.program()),
            descriptor: d,
            body: Body::Image(image),
            format: plan.format,
            storage_reads: plan.storage_reads,
            alias: plan.alias,
            read_form: plan.read_form,
            views_usage,
            attachment_word: None,
            unit: plan.unit,
            index,
            word: plan.word,
            id: core.ids.take(),
            heap: Some(unit),
            place: None,
            named: None,
            fed: None,
            view: None,
            emulation: plan.emulation,
            unasked,
            declared: AtomicBool::new(false),
            lent: Mutex::default(),
            attachments: AttachmentViews::default(),
            shadow,
            levels: Made::default(),
            words: Made::default(),
            read_levels: Made::default(),
            two_plane: false,
            clear_converted,
            plain: false,
            plain_over: false,
            planes: None,
            rows: None,
            transient_fetch: None,
            stencil_values: Mutex::default(),
            stencil: Made::default(),
            units: PlacedView::default(),
            resolved: PlacedView::default(),
            parts: PartFetches::new(plan.natural.into()),
        };
        (inner.plain, inner.plain_over) = inner.reads_plain();
        inner.note_extended();
        let texture = Texture {
            inner: Arc::new(inner),
            device: self.clone(),
        };
        Ok(texture)
    }
}

impl Texture {
    /// The texture's image, for an upload to hold.
    pub(crate) fn held_image(&self) -> Arc<Image> {
        Arc::clone(self.inner.imaged())
    }

    /// Whether this texture is a standalone transient `Memoryless` colour target that lazily
    /// materialises a non-transient fallback when attached past the colours the device reads in place
    /// or without `own_inputs`.
    pub(crate) fn needs_transient_fetch(&self) -> bool {
        matches!(self.inner.transient_fetch, Some(TransientFetch::Parent(_)))
    }

    /// The non-transient Private fallback texture for a standalone transient `Memoryless` colour
    /// target, made once and cached on the parent while borrowing its index's second element in
    /// set 1.
    pub(crate) fn transient_fetch_fallback(&self, device: &Device) -> Result<Texture, Error> {
        let (Some(TransientFetch::Parent(slot)), Some(at)) =
            (&self.inner.transient_fetch, self.inner.index)
        else {
            return Ok(self.clone());
        };
        let made = slot.ensure(|| {
            let reach = Reach::TransientFallback(at);
            let fallback = device.texture(&self.inner.descriptor, reach, Source::Plain, None)?;
            let image = fallback.inner.imaged();
            if let Some(view) = image.sampled.filter(|_| image.looped()) {
                let layout = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
                let core = &self.inner.core;
                // SAFETY: set 1 holds every index's second element; `view` lives on `fallback`
                // until this parent texture vacates `at` with `second = true` in `Drop`.
                unsafe { core.arrays.place_shadow(&core.device, at, (view, layout)) };
            }
            Ok(fallback.inner)
        });
        made.map(|inner| Texture {
            inner: Arc::clone(inner),
            device: device.clone(),
        })
    }

    /// For the device tests: whether this transient `Memoryless` colour target has lazily created
    /// its non-transient fallback.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn has_transient_fallback(&self) -> bool {
        matches!(&self.inner.transient_fetch, Some(TransientFetch::Parent(s)) if s.get().is_some())
    }
}

#[cfg(test)]
#[path = "tests/over_listed.rs"]
mod listed_tests;

#[cfg(test)]
#[path = "tests/word_views.rs"]
mod word_view_tests;

#[cfg(test)]
#[path = "tests/sampled_view.rs"]
mod sampled_view_tests;

#[cfg(test)]
#[path = "tests/memoryless_transient.rs"]
mod memoryless_transient_tests;
