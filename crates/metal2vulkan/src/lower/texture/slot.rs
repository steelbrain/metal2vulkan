//! Texture slots: the one image declaration of each slot, its storage format, and the profile
//! checks of the slot and its uses.

use crate::air::abi::Access as AbiAccess;
use crate::air::intrinsics::{ImageDim, ImageShape};
use crate::device::requirements::{FormatUsage, VkFeature};
use crate::error::{
    ArgumentBufferCause, Capability, Cause, Error, Feature, IdentityCause, LowerFamily, Unsupported,
};
use crate::lower::select::SelectCx;
use crate::memory::contain;
use crate::metal::TextureType;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::{TextureAccess, TextureSlot};
use crate::pipeline::lower_inputs::StorageImageClass;
use crate::pipeline::sym::{
    ImageAccess, ImageDim as SymDim, ImageHandleClass, PushField, SampledType, SlotRef, Stage,
    StorageFormatClass,
};
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::TypeId;
use crate::spirv::ir::{Dim, ImageType, ImageUsage, Type as SType};
use crate::vk;

use super::refuse;

/// The numeric class of a texture's texels (Metal's `T` in `texture2d<T>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TexelClass {
    Float,
    Sint,
    Uint,
    /// `ulong`: an `RG32Uint` texture, declared as an `RG32` unsigned image whose two words the
    /// shader joins and splits.
    Uint64,
}

impl TexelClass {
    /// The interface's numeric type of a slot of this class.
    pub fn sampled_type(self) -> SampledType {
        match self {
            TexelClass::Float => SampledType::Float,
            TexelClass::Sint => SampledType::Sint,
            TexelClass::Uint => SampledType::Uint,
            TexelClass::Uint64 => SampledType::Uint64,
        }
    }
}

/// What the function does with a slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Uses {
    pub read: bool,
    pub write: bool,
    pub query: bool,
    /// Sampled, gathered, or LOD-queried through a combined image sampler.
    pub sample: bool,
    /// Sampled with depth comparison.
    pub compare: bool,
    /// Updated by a texture atomic: it reads and writes texels of an `R32` format.
    pub atomic: bool,
    /// Read, written, or size-queried at a level other than the constant 0: a storage slot is
    /// declared as its level views.
    pub level_views: bool,
    /// One of those levels is not a constant: the views are indexed by a `NonUniform` value.
    pub dynamic_level: bool,
    /// The largest constant level among them (0 for none). A constant at or past the views'
    /// count indexes them as a dynamic level does, clamped and `NonUniform`.
    pub top_level: u64,
    /// Its level count is queried (`get_num_mip_levels` of a storage texture).
    pub levels: bool,
    /// Its size or level count is queried where the texture may be of either access
    /// (`HeapGroups::either`), and so of any format.
    pub either: bool,
    /// Its first level's width or height is read: by a query, or to scale pixel coordinates
    /// ([`super::push_sizes`]).
    pub size: bool,
    /// A cube's texels are fetched by face (an emulated linear cube sample): the slot is declared
    /// as the consumer's 2D-array view of its faces.
    pub faces: bool,
    /// An integer texel's write reads the widths of the bound texture's channels
    /// (`IntRange::SlotWord`): the slot's storage choice declares no format.
    pub int_channels: bool,
    /// Read through a sampler (Metal 4.1 `read(sampler s, ...)`, `super::Through`).
    pub through: bool,
    /// Written an imageblock slice (`super::slice`), a loop of writes to its image.
    pub slice: bool,
}

impl Uses {
    /// These uses and `o`'s.
    fn or(self, o: Uses) -> Uses {
        Uses {
            read: self.read || o.read,
            write: self.write || o.write,
            query: self.query || o.query,
            sample: self.sample || o.sample,
            compare: self.compare || o.compare,
            atomic: self.atomic || o.atomic,
            level_views: self.level_views || o.level_views,
            dynamic_level: self.dynamic_level || o.dynamic_level,
            top_level: self.top_level.max(o.top_level),
            levels: self.levels || o.levels,
            either: self.either || o.either,
            size: self.size || o.size,
            faces: self.faces || o.faces,
            int_channels: self.int_channels || o.int_channels,
            through: self.through || o.through,
            slice: self.slice || o.slice,
        }
    }
}

/// The `OpTypeImage` a slot is declared as, and the conversion a storage image's class needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDecl {
    pub dim: Dim,
    pub arrayed: bool,
    pub multisampled: bool,
    pub depth: bool,
    pub usage: ImageUsage,
    pub format: crate::spv::ImageFormat,
    pub texel: TexelClass,
    /// A cube texture declared as the 2D array the consumer views it as (layer = face + 6 · cube).
    pub cube_as_array: bool,
    /// The storage image's class; `Identity` for sampled images.
    pub class: StorageImageClass,
    /// A storage slot declared as an array of this many single-level views, element `i` the
    /// bound texture's level `i`.
    pub level_views: Option<u32>,
    /// The slot's variant binds a texture of this extended-range format
    /// (`LoweringInputs::extended_range`): the image is declared of the format's raw `uint`
    /// texels (`texel` [`TexelClass::Uint`]), which its reads decode and its writes encode.
    pub extended: Option<crate::metal::format::ExtendedRange>,
    /// The slot's variant binds a texture of an RGBX format (`StorageImageChoice::x_channel`):
    /// after the class's conversion, its reads take alpha 1 and its writes store green in the
    /// fourth channel.
    pub x_channel: bool,
    /// The slot's variant binds a texture that reads through this swizzle
    /// (`LoweringInputs::storage_swizzles`), which its reads apply after the format's conversion.
    pub swizzle: Option<crate::metal::TextureSwizzleChannels>,
}

impl ImageDecl {
    /// The class of the texels the function holds: `float` for an extended-range slot, whose
    /// image holds raw `uint` texels, else the image's own.
    pub fn held_class(&self) -> TexelClass {
        match self.extended {
            Some(_) => TexelClass::Float,
            None => self.texel,
        }
    }

    /// Whether the image holds each `ulong` texel as one 64-bit word (`R64ui`), as a texture atomic
    /// updates it, not as the two words of `RG32`.
    pub(crate) fn whole_words(&self) -> bool {
        self.format == crate::spv::ImageFormat::R64ui
    }

    /// Intern the image type.
    pub fn declare(&self, mb: &mut ModuleBuilder) -> BResult<TypeId> {
        let sampled_type = match self.texel {
            TexelClass::Float => mb.f32_ty()?,
            TexelClass::Sint => mb.ty(SType::Int {
                width: 32,
                signed: true,
            })?,
            TexelClass::Uint64 if self.whole_words() => mb.uint_ty(64)?,
            // A `ulong` slot is an `RG32` unsigned image.
            TexelClass::Uint | TexelClass::Uint64 => mb.uint_ty(32)?,
        };
        mb.ty(SType::Image(ImageType {
            sampled_type,
            dim: self.dim,
            depth: self.depth,
            arrayed: self.arrayed,
            multisampled: self.multisampled,
            usage: self.usage,
            format: self.format,
        }))
    }
}

/// One texture slot of the function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotPlan {
    pub slot: SlotRef,
    /// The parameter's declared access.
    pub access: AbiAccess,
    /// The shape its operations spell (all agree).
    pub shape: Option<ImageShape>,
    /// The texel class its reads and writes spell; `None` when only queries use it.
    pub texel: Option<TexelClass>,
    pub uses: Uses,
    /// What the function does with the slot's texture through the heap groups whose merges take it
    /// beside an argument buffer's (`access::handle::plan_sides`), set by [`finish`]: the groups'
    /// classes reach it, not the slot's declaration.
    pub merged: Uses,
    /// A read whose out-of-bounds texel the shader selects observes its alpha, which the slot's
    /// resource ID's word gives (`TextureWord::OUT_OF_BOUNDS_ALPHA_ONE`): a read the shader checks,
    /// or a level-view read under any check, past the bound level count.
    pub oob_alpha: bool,
    /// The device is left both an out-of-bounds store and an out-of-bounds load of the set-1 array
    /// the slot's class indexes, through any slot or group of any of its classes (`array_of`),
    /// so accesses to that array must be volatile. Set by [`finish`].
    pub volatile: bool,
    /// The declaration, set by [`finish`] for a slot that is read, written, or queried, or
    /// whose faces are fetched.
    pub decl: Option<ImageDecl>,
    /// The slot is bound to a 4:2:2 texture (`LoweringInputs::chroma_pairs`), whose `float` 2D
    /// sampled reads, samples and gathers decode its bytes (`super::chroma`).
    pub chroma: bool,
    /// The slot is bound to a texture held in two planes (`LoweringInputs::two_plane_slots`): where
    /// its word names a format held as its planes, its `float` 2D sampled reads and samples read
    /// Metal's texels from both planes (`super::planes`).
    pub two_plane: bool,
    /// The slot is bound to a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` (`LoweringInputs::xr_srgb_slots`): its
    /// `float` sampled reads, samples and gathers take its colours through the sRGB transfer
    /// (`super::extended_unorm`).
    pub xr_srgb: bool,
    /// The slot may be bound to a texture of an extended-range format held as UNORM codes, whose
    /// fields its `float` sampled reads, samples and gathers map to Metal's values
    /// (`super::extended_unorm`): every slot but where `LoweringInputs::no_extended_slots` holds,
    /// and there those [`two_plane`](Self::two_plane) and [`xr_srgb`](Self::xr_srgb) hold for.
    pub coded: bool,
    /// The slot is rows-capable (`TextureSlot::rows`), set by [`finish`] ([`rows_capable`]).
    pub rows: bool,
}

/// Record an operation of shape `shape` with texel class `texel` in what a slot or heap group holds
/// of both: every operation must agree, since either has one declaration.
fn agree(
    (held, class): (&mut Option<ImageShape>, &mut Option<TexelClass>),
    (shape, texel): (ImageShape, Option<TexelClass>),
) -> Result<(), Error> {
    match *held {
        Some(s) if s != shape => return Err(refuse()),
        _ => *held = Some(shape),
    }
    match (*class, texel) {
        (Some(a), Some(b)) if a != b => return Err(refuse()),
        (None, Some(b)) => *class = Some(b),
        _ => {}
    }
    Ok(())
}

impl SlotPlan {
    /// A slot the function has not used yet.
    pub fn new(slot: SlotRef, access: AbiAccess) -> SlotPlan {
        SlotPlan {
            slot,
            access,
            shape: None,
            texel: None,
            uses: Uses::default(),
            merged: Uses::default(),
            oob_alpha: false,
            volatile: false,
            decl: None,
            chroma: false,
            two_plane: false,
            xr_srgb: false,
            coded: true,
            rows: false,
        }
    }

    /// Whether the slot is a storage image or storage texel buffer.
    pub fn storage(&self) -> bool {
        matches!(self.access, AbiAccess::Write | AbiAccess::ReadWrite)
    }

    /// Record an operation of shape `shape` with texel class `texel` ([`agree`]). A slot some
    /// operations read as a colour texture and others as a depth texture of the same type (a
    /// reference to one made a reference to the other) is one image, declared of depth, as a depth
    /// texture's is whether it is compared or not: it takes the operations of both, and each reads
    /// it as its own type does.
    pub fn observe(
        &mut self,
        mut shape: ImageShape,
        texel: Option<TexelClass>,
    ) -> Result<(), Error> {
        if let Some(held) = &mut self.shape {
            let depth = held.depth || shape.depth;
            (held.depth, shape.depth) = (depth, depth);
        }
        agree((&mut self.shape, &mut self.texel), (shape, texel))
    }

    /// The slot's interface entry, once an operation used it.
    pub fn interface(&self) -> Option<TextureSlot> {
        let shape = self.shape?;
        let u = self.uses.or(self.merged);
        if !(u.read || u.write || u.query || u.sample || u.atomic) {
            return None;
        }
        let texture_type = match (shape.dim, shape.array, shape.ms) {
            (ImageDim::D1, false, _) => TextureType::Type1D,
            (ImageDim::D1, true, _) => TextureType::Type1DArray,
            (ImageDim::D2, false, false) => TextureType::Type2D,
            (ImageDim::D2, true, false) => TextureType::Type2DArray,
            (ImageDim::D2, false, true) => TextureType::Type2DMultisample,
            (ImageDim::D2, true, true) => TextureType::Type2DMultisampleArray,
            (ImageDim::D3, _, _) => TextureType::Type3D,
            (ImageDim::Cube, false, _) => TextureType::Cube,
            (ImageDim::Cube, true, _) => TextureType::CubeArray,
            (ImageDim::Buffer, _, _) => TextureType::TextureBuffer,
        };
        let sampled_type = self.texel.unwrap_or(TexelClass::Float).sampled_type();
        Some(TextureSlot {
            texture_type,
            sampled_type,
            depth_compare: u.compare,
            access: TextureAccess::new(u.sample, u.read || u.atomic, u.write || u.atomic),
            storage: self.storage(),
            declared_format: (self.decl.as_ref()).is_some_and(|d| {
                d.usage == ImageUsage::Storage && d.format != crate::spv::ImageFormat::Unknown
            }),
            rows: self.rows,
        })
    }
}

/// One heap group of the function: the handles loaded from argument-buffer members that merges
/// join, declared as one runtime array of the set-1 heap, like a slot. Handles whose operations
/// spell textures of several types, or state both accesses (an array of handles of every kind, one
/// element read as the kind the run finds it to be), are one such array for each: each operation
/// goes through that of its own type and access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapPlan {
    /// The group of handles (`HeapGroups::group`), which is the array's own number but for the
    /// second array of a group and those after it.
    pub handles: u32,
    /// The members' declared access: a sampled or a storage class.
    pub access: ImageAccess,
    /// The shape its operations spell.
    pub shape: Option<ImageShape>,
    /// The texel class its reads and writes spell; `None` when only queries use it (declared
    /// `Float`).
    pub texel: Option<TexelClass>,
    pub uses: Uses,
    /// The declaration of its heap class, set by [`finish`] for a group that is read, written,
    /// queried, sampled, or updated by a texture atomic.
    pub decl: Option<ImageDecl>,
    /// The `R32ui` / `R32i` class and declaration a texture atomic on the group goes through, set
    /// by [`finish`]: [`HeapPlan::class`] itself where that is the group's `R32` class. The `R64ui`
    /// one of a group of `ulong` textures, whose elements the table at `PushField::HandleWords`
    /// names.
    pub atomic: Option<(ImageHandleClass, ImageDecl)>,
    /// Under `LoweringInputs::padded_handles`, the unsigned class and declaration a padded plane's
    /// texels are reached through, set by [`finish`]: the same binding's.
    pub padded: Option<(ImageHandleClass, ImageDecl)>,
    /// Under `LoweringInputs::alias_handles`, the unsigned class and declaration through which a
    /// write stores the words of a texture held through a view of another format
    /// (`super::alias`), set by [`finish`]: the same binding's.
    pub aliased: Option<(ImageHandleClass, ImageDecl)>,
    /// A storage group whose level count is queried: the sampled class of its shape
    /// and its declaration, set by [`finish`]. A query of a storage image needs a sampled one, so
    /// the count is the level count of the sampled view the set-1 sampled array holds at the same
    /// element.
    pub levels: Option<(ImageHandleClass, ImageDecl)>,
    /// Some group or slot of its set-1 array, through any of the array's classes (`array_of`),
    /// leaves both out-of-bounds stores and loads to the device. Accesses through the group's
    /// class and its `R32` class must both be volatile. Set by [`finish`].
    pub volatile: bool,
}

impl HeapPlan {
    /// The sampler use whose set-1 array's element 0 the group's reads by face sample through, as
    /// [`SlotPlan::face_sampler`].
    pub(crate) fn face_sampler(&self) -> Option<crate::metal::sampler::SamplerUse> {
        read_by_face(self.uses, self.decl.as_ref())
    }

    /// A group the function has not used yet, of members with `access`.
    pub fn new(handles: u32, access: ImageAccess) -> HeapPlan {
        HeapPlan {
            handles,
            access,
            shape: None,
            texel: None,
            uses: Uses::default(),
            decl: None,
            atomic: None,
            padded: None,
            aliased: None,
            levels: None,
            volatile: false,
        }
    }

    /// The heap class of its declaration.
    pub fn class(&self) -> Option<ImageHandleClass> {
        self.decl.as_ref().and_then(identity_class)
    }

    /// Record an operation of shape `shape` with texel class `texel` ([`agree`]).
    pub fn observe(&mut self, shape: ImageShape, texel: Option<TexelClass>) -> Result<(), Error> {
        agree((&mut self.shape, &mut self.texel), (shape, texel))
    }

    /// Whether an operation of shape `shape` and texel class `texel` may go through this array.
    pub(super) fn takes(&self, shape: ImageShape, texel: Option<TexelClass>) -> bool {
        self.shape.is_none_or(|s| s == shape)
            && !matches!((self.texel, texel), (Some(a), Some(b)) if a != b)
    }
}

/// The heap class and declaration of group `h` with shape `shape` (a sampled group's texture
/// sampled through a separate heap sampler), checked on the profile: the descriptor-indexing
/// features the heap array needs (a runtime array, partially bound, indexed non-uniformly, updated
/// after bind), and a storage class's formatless access. What the profile lacks is one
/// `Unsupported{ArgumentBufferTextures}` naming all of it, its cause `HeapFeatures`.
fn declare_heap(cx: &SelectCx<'_>, h: &HeapPlan, shape: ImageShape) -> Result<HeapDecl, Error> {
    if !(h.access == ImageAccess::Storage && h.uses.atomic) {
        return Ok((declare_heap_as(cx, h, shape, false)?, None));
    }
    // A group a texture atomic updates goes through the `R32ui` / `R32i` class of its shape for
    // the atomic. Its reads and writes stay on the formatless class (both arrays hold the member
    // at its handle's element): the descriptor holds the member's own view, which only a
    // formatless access may read in the member's format. Where the device lacks the features of
    // that access, the group is refused by `declare_heap_as`, naming them. So does a query of a texture
    // that need not be the one updated.
    let r32 = declare_heap_as(cx, h, shape, true)?;
    // A `ulong` texture's `R64ui` views are elements of their own, which a texture made for no
    // atomic has none of, so the group's queries stay on its members' own elements.
    let words = r32.1.whole_words();
    if h.uses.read || h.uses.write || h.uses.either || words {
        return Ok((declare_heap_as(cx, h, shape, false)?, Some(r32)));
    }
    Ok((r32, Some(r32)))
}

/// A heap group's class and declaration, and those of its texture atomic's `R32` or `R64` class.
type HeapDecl = (
    (ImageHandleClass, ImageDecl),
    Option<(ImageHandleClass, ImageDecl)>,
);

/// [`declare_heap`]'s class of group `h`: the `R32ui` / `R32i` class of its shape, or its `R64ui`
/// one for `ulong` texels, where `r32`, else the formatless (or sampled) one.
fn declare_heap_as(
    cx: &SelectCx<'_>,
    h: &HeapPlan,
    shape: ImageShape,
    r32: bool,
) -> Result<(ImageHandleClass, ImageDecl), Error> {
    let storage = h.access == ImageAccess::Storage;
    let dim = match shape.dim {
        ImageDim::D1 => Dim::D1,
        ImageDim::D2 => Dim::D2,
        ImageDim::D3 => Dim::D3,
        // A texture buffer group is a texel-buffer class: a uniform texel buffer array where its
        // members are read only, a formatless storage texel buffer array where they are written.
        ImageDim::Buffer => Dim::Buffer,
        // A sampled cube group is the sampled cube class, its members held through their cube
        // views: a size, array-size, or level-count query is the cube view's own, as a slot cube's
        // is (an arrayed cube's size counts cubes), and a read by face samples it
        // ([`samples_cube_element`]). A storage cube group's element is the 2D-array view of its
        // faces, as a storage cube slot's is.
        ImageDim::Cube if storage => Dim::D2,
        ImageDim::Cube => {
            if shape.array && !cx.profile.fields().images.cube_array {
                return Err(Unsupported::needs(
                    Feature::CubeArray,
                    Capability::Feature(VkFeature::ImageCubeArray),
                )
                .into());
            }
            Dim::Cube
        }
    };
    let cube_as_array = storage && shape.dim == ImageDim::Cube;
    let buffer = shape.dim == ImageDim::Buffer;
    // A depth texture read without comparison is a member of the float class of its shape: the
    // consumer holds a depth texture there through its depth-aspect view, whose texel's first
    // component is the depth, and the class is declared without `Depth`, an operand Vulkan ignores.
    // A group compared anywhere is the depth-comparison class of its shape, as a compared slot is
    // (the depth-comparison classes, 2D and cube): the consumer holds only depth formats there,
    // through the same view, and the class is declared `Depth`. Metal has no writable depth
    // texture.
    let compare = shape.depth && h.uses.compare;
    if shape.depth && storage {
        return Err(refuse());
    }
    // No form of a multisampled storage image is built (no runtime enables
    // `shaderStorageImageMultisample`).
    if storage && shape.ms {
        return Err(Unsupported::not_implemented(Feature::StorageImageMultisample).into());
    }
    if compare && !matches!(shape.dim, ImageDim::D2 | ImageDim::Cube) {
        return Err(cx.invariant("a compared depth heap group that is neither 2D nor cube"));
    }
    let d = &cx.profile.fields().descriptors;
    let images = &cx.profile.fields().images;
    let mut missing = Vec::new();
    let mut need = |has: bool, f: VkFeature| {
        if !has {
            missing.push(Capability::Feature(f));
        }
    };
    need(
        d.runtime_descriptor_array,
        VkFeature::RuntimeDescriptorArray,
    );
    need(
        d.partially_bound,
        VkFeature::DescriptorBindingPartiallyBound,
    );
    if storage {
        if buffer {
            need(
                d.non_uniform_storage_texel_buffer,
                VkFeature::ShaderStorageTexelBufferArrayNonUniformIndexing,
            );
            need(
                d.update_after_bind_storage_texel_buffer,
                VkFeature::DescriptorBindingStorageTexelBufferUpdateAfterBind,
            );
        } else {
            need(
                d.non_uniform_storage_image,
                VkFeature::ShaderStorageImageArrayNonUniformIndexing,
            );
            need(
                d.update_after_bind_storage_image,
                VkFeature::DescriptorBindingStorageImageUpdateAfterBind,
            );
        }
        // A heap's storage classes are declared without a format. The features name storage texel
        // buffers too. A read needs `shaderStorageImageReadWithoutFormat`, or the formats' own bits
        // (`DeviceProfile::storage_reads_by_format_bits`), by which a read of a member whose view's
        // format lacks the read bit is outside Vulkan's valid usage
        // (`VUID-vkCmdDispatch-OpTypeImage-07028`): it compiles where no read-write tier format's
        // view lacks it (below).
        need(
            !h.uses.read
                || images.storage_read_without_format
                || cx.profile.storage_reads_by_format_bits(),
            VkFeature::ShaderStorageImageReadWithoutFormat,
        );
        need(
            !h.uses.write || images.storage_write_without_format,
            VkFeature::ShaderStorageImageWriteWithoutFormat,
        );
    } else if buffer {
        need(
            d.non_uniform_uniform_texel_buffer,
            VkFeature::ShaderUniformTexelBufferArrayNonUniformIndexing,
        );
        need(
            d.update_after_bind_uniform_texel_buffer,
            VkFeature::DescriptorBindingUniformTexelBufferUpdateAfterBind,
        );
    } else {
        need(
            d.non_uniform_sampled_image,
            VkFeature::ShaderSampledImageArrayNonUniformIndexing,
        );
        need(
            d.update_after_bind_sampled_image,
            VkFeature::DescriptorBindingSampledImageUpdateAfterBind,
        );
    }
    let texel = h.texel.unwrap_or(TexelClass::Float);
    // The `R32` class (`r32`) is the `R32ui` / `R32i` class of the group's shape: Metal's atomics
    // need an `R32Uint` or `R32Sint` texture (the Metal Shading Language's texture atomic
    // functions), whose storage view is that format, and a Vulkan image atomic needs the declared
    // format (VUID-StandaloneSpirv-OpImageTexelPointer-04658). It is an element of the same set-1
    // storage array as the formatless class.
    let atomic = match (storage && r32, texel) {
        (false, _) => None,
        (true, TexelClass::Uint) => Some((crate::spv::ImageFormat::R32ui, vk::Format::R32_UINT)),
        (true, TexelClass::Sint) => Some((crate::spv::ImageFormat::R32i, vk::Format::R32_SINT)),
        // A `ulong` texel's words are one element of the array, of the 64-bit view the runtime
        // places for it (`PushField::HandleWords`).
        (true, TexelClass::Uint64) => {
            whole_words(cx, buffer)?;
            Some((crate::spv::ImageFormat::R64ui, vk::Format::R64_UINT))
        }
        (true, TexelClass::Float) => return Err(refuse()),
    };
    // The feature a 64-bit texel's update asks requires the format's atomics of optimal images.
    let asked = atomic.filter(|&(_, format)| format != vk::Format::R64_UINT);
    if let Some((_, vk_format)) = asked {
        let usage = match buffer {
            true => FormatUsage::StorageTexelBufferAtomic,
            false => FormatUsage::StorageImageAtomic,
        };
        if !cx.profile.supports_format(vk_format, usage) {
            return Err(Unsupported::needs(
                Feature::Format,
                Capability::Format {
                    format: vk_format,
                    usage,
                },
            )
            .into());
        }
    }
    let decl = ImageDecl {
        dim,
        arrayed: shape.array || cube_as_array,
        multisampled: shape.ms,
        depth: compare,
        usage: if storage {
            ImageUsage::Storage
        } else {
            ImageUsage::Sampled
        },
        format: atomic.map_or(crate::spv::ImageFormat::Unknown, |(f, _)| f),
        texel,
        cube_as_array,
        class: StorageImageClass::Identity,
        level_views: None,
        extended: None,
        x_channel: false,
        swizzle: None,
    };
    let class = identity_class(&decl)
        .ok_or_else(|| cx.invariant("a heap group of a class no set-1 array holds"))?;
    // Where the formats' own bits grant the read, the class's neutral, which a null handle and
    // a flagged member read, must have its format's read bit too, and so must the view of every
    // read-write tier format the class holds, whose read Metal defines. The `R32` class reads
    // through its declared format, which needs no read-without-format bit.
    if storage && atomic.is_none() && h.uses.read && cx.profile.storage_reads_by_format_bits() {
        let format = crate::bind::neutral::storage_neutral(texel.sampled_type());
        let usage = match buffer {
            true => FormatUsage::StorageTexelBufferReadWithoutFormat,
            false => FormatUsage::StorageImageReadWithoutFormat,
        };
        if !cx.profile.supports_format(format, usage) {
            missing.push(Capability::Format { format, usage });
        }
        for gap in crate::bind::heap::tier_read_gaps(cx.profile, &class) {
            if !missing.contains(&gap) {
                missing.push(gap);
            }
        }
    }
    if !missing.is_empty() {
        return Err(Unsupported {
            cause: Some(Cause::ArgumentBuffer(ArgumentBufferCause::HeapFeatures)),
            ..Unsupported::needs_any_of(Feature::ArgumentBufferTextures, vec![missing])
        }
        .into());
    }
    Ok((class, decl))
}

/// The feature a `ulong` texel's update as one 64-bit word needs: `shaderImageInt64Atomics`, whose
/// device takes atomics of an optimally tiled `R64_UINT` image of every type (Vulkan's required
/// formats). A texture buffer's words are its memory's, reached at a slot alone
/// (`PushField::TexelBufferMemory`): through a handle, whose table entry holds an element, it is
/// not built.
fn whole_words(cx: &SelectCx<'_>, buffer: bool) -> Result<(), Error> {
    if buffer {
        return Err(Unsupported::not_implemented(Feature::ImageAtomics).into());
    }
    if !cx.profile.fields().leaf.image_int64_atomics {
        return Err(needs(
            Feature::ImageAtomics,
            VkFeature::ShaderImageInt64Atomics,
        ));
    }
    Ok(())
}

/// The set-1 heap features a function's heap classes need besides the module's own (the layout's
/// binding flags): `descriptorBindingPartiallyBound` and the classes' update-after-bind features.
/// `compile` adds them to the artifact's requirements.
pub fn heap_layout_features(plan: &crate::lower::select::Plan) -> Vec<VkFeature> {
    let mut out = Vec::new();
    for h in plan.families.texture.heap.values() {
        let Some(class) = h.class() else {
            continue;
        };
        out.push(VkFeature::DescriptorBindingPartiallyBound);
        out.push(match (class.access, class.dim == SymDim::Buffer) {
            (ImageAccess::Storage, false) => {
                VkFeature::DescriptorBindingStorageImageUpdateAfterBind
            }
            (ImageAccess::Storage, true) => {
                VkFeature::DescriptorBindingStorageTexelBufferUpdateAfterBind
            }
            (_, false) => VkFeature::DescriptorBindingSampledImageUpdateAfterBind,
            (_, true) => VkFeature::DescriptorBindingUniformTexelBufferUpdateAfterBind,
        });
    }
    out.sort();
    out.dedup();
    out
}

fn needs(feature: Feature, f: VkFeature) -> Error {
    Unsupported::needs(feature, Capability::Feature(f)).into()
}

/// How a read of an image or texel buffer returns Metal's out-of-bounds texel.
///
/// Metal reads the zero texel out of bounds, with the pixel format's missing components at their
/// defaults (alpha 1), when any operand is out of range: the coordinate, the level, the array
/// slice, the cube face, the cube index, or the sample (MSL 4.1 sections 2.9.1 and 6.13; measured).
/// That is Vulkan's out-of-bounds read under `robustImageAccess2` (images) and
/// `robustBufferAccess2` (texel buffers): zero with `(0, 0, 1)` substituted for the view format's
/// missing G, B, and A. `robustImageAccess` alone reads a missing alpha as 0 or 1 and leaves a
/// fetch at a level past the view's undefined, and `robustBufferAccess` may read any value of
/// the buffer, so neither is Metal's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReadCheck {
    /// The device's robustness returns Metal's texel; the access is left to it.
    Device,
    /// The shader clamps every operand into the bound resource, so the access stays inside it,
    /// and selects Metal's out-of-bounds texel where an operand was out of range.
    Shader,
}

/// Whether a read of a texture slot of shape `shape` (`storage`: a storage slot) is a sample of
/// its cube element: a sampled cube's or cube array's element, a depth one's included, is its
/// cube view, whose texels no fetch addresses (SPIR-V's `OpImageFetch` takes no cube), so the
/// read samples it through element 0 of its sampler array ([`SlotPlan::face_sampler`]) at the
/// texel's centre (`emit::cube_face_texel`). A depth cube's element is its depth view, which the
/// plain float sampler samples as any other, its depth the first component. A sample clamps each
/// operand, so such a read is checked in the shader on every device ([`ReadCheck::Shader`]).
pub(super) fn samples_cube_element(storage: bool, shape: ImageShape) -> bool {
    shape.dim == ImageDim::Cube && !storage
}

/// The sampler use of a read of a slot declared `decl`, a sampled cube or cube array
/// ([`samples_cube_element`]): its numeric type's plain use, whose set-1 array's element 0 is the
/// default sampler (nearest, every level; docs/RESOURCE-ID.md).
pub(crate) fn face_sampler_use(decl: &ImageDecl) -> crate::metal::sampler::SamplerUse {
    crate::metal::sampler::SamplerUse::new(false, decl.texel != TexelClass::Float)
}

/// How a read of an image (`buffer`: a texel buffer) returns Metal's out-of-bounds texel on the
/// profile ([`ReadCheck`]).
pub(super) fn read_check(cx: &SelectCx<'_>, buffer: bool) -> ReadCheck {
    if contain::device_reads_texels(cx.profile, buffer) {
        ReadCheck::Device
    } else {
        ReadCheck::Shader
    }
}

/// Whether a write needs the in-shader bounds check: Metal discards an out-of-bounds write, and
/// Vulkan does under `robustImageAccess` (images, either level) or `robustBufferAccess2` (texel
/// buffers). Under `robustBufferAccess` a write past a texel buffer may instead modify any memory
/// bound to the underlying buffer, so it is checked in the shader.
pub(super) fn write_guard(cx: &SelectCx<'_>, buffer: bool) -> bool {
    !contain::device_drops_texel_writes(cx.profile, buffer)
}

/// Whether the device's robustness is left both an out-of-bounds store and an out-of-bounds
/// load of one resource variable with `uses` (`buffer` indicates a texel buffer), so accesses
/// through that variable must be volatile.
///
/// Vulkan's robust image and texel-buffer access discard an out-of-bounds store and read zero out
/// of bounds, but "if a value was previously written to the same out of bounds location in the
/// same shader invocation, that value may be returned instead; using the VolatileTexel image
/// operand, the Volatile memory semantic, or the Volatile decoration to load the value will
/// prevent prior stored values from being returned". Metal reads zero there (measured). A store is
/// left to the device where [`write_guard`] does not guard it, a load where [`read_check`] leaves
/// it to the device, and a texture atomic (which stores and returns the texel) is both where it is
/// not guarded. A load the shader checks reads a clamped coordinate inside the resource, and a
/// guarded store never reaches the device, so neither can meet the other out of bounds.
fn forwards(cx: &SelectCx<'_>, uses: &Uses, buffer: bool) -> bool {
    let atomic = uses.atomic && !write_guard(cx, buffer);
    let store = (uses.write && !write_guard(cx, buffer)) || atomic;
    let load = (uses.read && read_check(cx, buffer) == ReadCheck::Device) || atomic;
    store && load
}

/// The set-1 array whose elements class `class`'s variables index, named by its class without a
/// format: `class` with a storage format (`R32ui` / `R32i`, a texture atomic's at a slot or through
/// a handle, `Rg32ui` a `ulong` slot's) as the formatless class of its shape and numeric type.
/// Every storage-image class is a variable of set 1's one storage-image binding, and every storage
/// texel-buffer class of its one storage texel-buffer binding (`pipeline::link`'s identity set),
/// whose element at an index is the one texture there in its own view. A view's type and numeric
/// type must be its class's, so the classes of one shape and numeric type are the ones whose
/// accesses may meet at an element: a load through one may meet a store through another there.
/// These are the arrays [`forwards`] decides volatile.
fn array_of(class: ImageHandleClass) -> ImageHandleClass {
    let format = match class.format {
        StorageFormatClass::Format(_) => StorageFormatClass::Unknown,
        other => other,
    };
    ImageHandleClass { format, ..class }
}

/// A write from a vertex or fragment function needs the stage's store feature.
pub(super) fn stage_stores(cx: &SelectCx<'_>) -> Result<(), Error> {
    let leaf = &cx.profile.fields().leaf;
    match cx.stage {
        Stage::Vertex if !leaf.vertex_stores_and_atomics => Err(needs(
            Feature::StorageTextureInVertexStage,
            VkFeature::VertexPipelineStoresAndAtomics,
        )),
        Stage::Fragment if !leaf.fragment_stores_and_atomics => Err(needs(
            Feature::Lowering(LowerFamily::Texture),
            VkFeature::FragmentStoresAndAtomics,
        )),
        _ => Ok(()),
    }
}

/// The format a storage slot is declared with and its class: the slot's `StorageImageChoice` from
/// the lowering inputs, or, without one, a formatless `Identity` declaration where the device's
/// `shaderStorageImage{Read,Write}WithoutFormat` grant its accesses without a format, or, under the
/// identity domains, a texture buffer's wherever the profile accesses storage so at all
/// ([`texel_buffer_without_format`]) and another texture's where the formats' own bits grant its
/// read ([`reads_by_format_bits`]); otherwise the format is an input the caller must supply
/// (`NeedsInput`), and under the identity domains, which take no such input, a refusal. A choice
/// whose view SPIR-V names no format for is declared without one wherever the profile accesses
/// storage so at all, by the features or by the formats' own bits
/// (`DeviceProfile::accesses_without_format`; the choice checked the view's bits).
///
/// A slot that is only queried accesses no texel, so it is declared `Unknown` with class
/// `Identity` whatever the choice (queries need no format feature, and no format then pairs with
/// its `float` sampled type). A read or written slot's choice must have the numeric type of the
/// slot's texel class (a formatless choice's kept type, when it keeps one) and a 32-bit component
/// (VUID-StandaloneSpirv-Image-04965); a choice that disagrees is `NotRepresentable(Format)`,
/// never a mismatched declaration.
fn storage_format(
    cx: &SelectCx<'_>,
    s: &SlotPlan,
    texel: TexelClass,
) -> Result<(crate::spv::ImageFormat, StorageImageClass), Error> {
    if s.uses.atomic {
        return atomic_format(cx, s, texel);
    }
    if !(s.uses.read || s.uses.write) {
        return Ok((
            crate::spv::ImageFormat::Unknown,
            StorageImageClass::Identity,
        ));
    }
    if texel == TexelClass::Uint64 {
        return ulong_format(cx, s);
    }
    let images = &cx.profile.fields().images;
    let formatless_ok = (!s.uses.read || images.storage_read_without_format)
        && (!s.uses.write || images.storage_write_without_format);
    let Some(choice) = cx.inputs.storage_images.get(&s.slot) else {
        if formatless_ok {
            return Ok((
                crate::spv::ImageFormat::Unknown,
                StorageImageClass::Identity,
            ));
        }
        // No input names the bound format: a texture buffer's access the profile takes without a
        // format at all ([`texel_buffer_without_format`]), and a read the formats' own bits grant,
        // as a heap storage class's is, are declared without one; any other formatless access the
        // device does not take is not lowered yet.
        if texel_buffer_without_format(cx, s) || reads_by_format_bits(cx, s, texel) {
            return Ok((
                crate::spv::ImageFormat::Unknown,
                StorageImageClass::Identity,
            ));
        }
        return Err(Unsupported::identity(IdentityCause::StorageTextureFormat).into());
    };
    // The view format's numeric type must be the declared sampled type's, whether the format is
    // declared or (without a SPIR-V image format) formatless; a formatless choice states the type
    // it keeps, if any.
    let numeric = if choice.vk_format == vk::Format::UNDEFINED {
        choice.numeric.map(Some)
    } else {
        Some(crate::bind::neutral::numeric_type(choice.vk_format))
    };
    if let Some(numeric) = numeric {
        let class = match numeric {
            Some(SampledType::Float) => TexelClass::Float,
            Some(SampledType::Sint) => TexelClass::Sint,
            Some(SampledType::Uint) => TexelClass::Uint,
            Some(SampledType::Uint64) => TexelClass::Uint64,
            None => return Err(Unsupported::not_representable(Feature::Format).into()),
        };
        if class != texel {
            return Err(Unsupported::not_representable(Feature::Format).into());
        }
    }
    // A view format without a SPIR-V image format is declared `Unknown`.
    let format = crate::metal::format::spirv_image_format(choice.vk_format)
        .unwrap_or(crate::spv::ImageFormat::Unknown);
    // The sampled type is 32-bit; the 64-bit formats need a 64-bit one (`Int64ImageEXT`).
    if matches!(
        format,
        crate::spv::ImageFormat::R64ui | crate::spv::ImageFormat::R64i
    ) {
        return Err(Unsupported::not_representable(Feature::Format).into());
    }
    if format == crate::spv::ImageFormat::Unknown
        && !cx
            .profile
            .accesses_without_format(s.uses.read, s.uses.write)
    {
        let mut missing = Vec::new();
        if s.uses.read && !images.storage_read_without_format {
            missing.push(Capability::Feature(
                VkFeature::ShaderStorageImageReadWithoutFormat,
            ));
        }
        if s.uses.write && !images.storage_write_without_format {
            missing.push(Capability::Feature(
                VkFeature::ShaderStorageImageWriteWithoutFormat,
            ));
        }
        return Err(Unsupported::needs_any_of(Feature::Format, vec![missing]).into());
    }
    if crate::spirv::requirements::extended_format(format) && !images.storage_extended_formats {
        return Err(needs(
            Feature::Format,
            VkFeature::ShaderStorageImageExtendedFormats,
        ));
    }
    // The converting classes exist for 8-bit UNORM color formats, half and small float ones and
    // 1-bit alpha ones only. An `RGB9E5Float` slot stores its words in its `R32_UINT` alias, whose
    // class `declare_slot` gives it.
    let converting = !matches!(
        choice.class,
        StorageImageClass::Identity | StorageImageClass::SharedExponentBits
    );
    if converting && texel != TexelClass::Float {
        return Err(Unsupported::not_representable(Feature::Format).into());
    }
    // A texture held as its two planes is written a texel at a time through a 2D slot of its own,
    // and read through its planes' sampled views alone.
    let flat = (s.shape).is_some_and(|shape| shape.dim == ImageDim::D2 && !shape.array);
    if matches!(choice.class, StorageImageClass::Planes(_))
        && (s.uses.read || s.uses.slice || s.merged.write || !flat)
    {
        return Err(Unsupported::not_representable(Feature::Format).into());
    }
    Ok((format, choice.class))
}

/// Whether texture-buffer storage slot `s`, which no input names the bound format of under the
/// identity domains, is declared without a format: wherever the profile reads and writes storage
/// so at all, as the slot does (`DeviceProfile::accesses_without_format`: the features, or Vulkan
/// 1.3 or `VK_KHR_format_feature_flags2`, which enable the SPIR-V capabilities). Vulkan asks the
/// format's bits of each view the access reaches (`VUID-vkCmdDispatch-OpTypeImage-07029`,
/// `-07030`), and the consumer answers per texture buffer at the draw or dispatch that binds it
/// (the slot's interface states it formatless, `TextureSlot::declared_format`): one held as its own
/// view whose format's buffer features lack the access's bit is refused there, and one held as
/// words (`metal::format::texel_buffer_form`) is reached through the words' `R32ui` array, never
/// through this declaration. A device whose formats' buffer features carry neither bit (Intel's
/// Windows driver 101.2145 on the UHD Graphics 630) so runs such a slot over every texture buffer
/// it holds as words.
fn texel_buffer_without_format(cx: &SelectCx<'_>, s: &SlotPlan) -> bool {
    s.shape.is_some_and(|shape| shape.dim == ImageDim::Buffer)
        && cx
            .profile
            .accesses_without_format(s.uses.read, s.uses.write)
}

/// Whether storage slot `s` of texel class `texel`, which no input names the bound format of, is
/// read without a format by the formats' own bits alone, as a heap storage class is
/// (`DeviceProfile::storage_reads_by_format_bits`: ANV before Gfx12.5): the slot reads, the device
/// writes without a format where the slot writes, and the class's neutral format, which an unbound
/// slot reads, and the view of every read-write tier format the slot can hold, whose reads Metal
/// defines, have the format's read bit (`bind::heap::tier_read_gaps`). A storage cube is the
/// consumer's 2D-array view. A texture buffer's slot is [`texel_buffer_without_format`]'s, which
/// takes every profile this would.
fn reads_by_format_bits(cx: &SelectCx<'_>, s: &SlotPlan, texel: TexelClass) -> bool {
    let profile = cx.profile;
    let Some(shape) = s.shape else {
        return false;
    };
    if !s.uses.read
        || !profile.storage_reads_by_format_bits()
        || (s.uses.write && !profile.fields().images.storage_write_without_format)
    {
        return false;
    }
    let (dim, arrayed) = match shape.dim {
        ImageDim::D1 => (SymDim::D1, shape.array),
        ImageDim::D2 => (SymDim::D2, shape.array),
        ImageDim::D3 => (SymDim::D3, false),
        ImageDim::Cube => (SymDim::D2, true),
        ImageDim::Buffer => return false,
    };
    let class = ImageHandleClass {
        dim,
        arrayed,
        multisampled: shape.ms,
        sampled_type: texel.sampled_type(),
        depth_compare: false,
        access: ImageAccess::Storage,
        format: StorageFormatClass::Unknown,
    };
    let neutral = crate::bind::neutral::storage_neutral(texel.sampled_type());
    profile.supports_format(neutral, FormatUsage::StorageImageReadWithoutFormat)
        && crate::bind::heap::tier_read_gaps(profile, &class).is_empty()
}

/// The format of a `ulong` storage slot that is read or written: Metal binds only an `RG32Uint`
/// texture to a `ulong` texture parameter (its API validation rejects every other format as
/// incompatible with `MTLDataTypeULong`), viewed as `RG32_UINT`, which the profile must support for
/// the slot's storage usage. The slot is declared `Rg32ui` where the profile has
/// `shaderStorageImageExtendedFormats`, or where the slot's choice names that view (the consumer's,
/// for a device that cannot access it without a format); otherwise without a format where the
/// profile reads and writes so (`Unknown`); otherwise it is `Unsupported{Format}` naming either
/// route. A choice of any other view is `NotRepresentable(Format)`.
fn ulong_format(
    cx: &SelectCx<'_>,
    s: &SlotPlan,
) -> Result<(crate::spv::ImageFormat, StorageImageClass), Error> {
    let mut declared = false;
    if let Some(choice) = cx.inputs.storage_images.get(&s.slot) {
        let view = matches!(
            choice.vk_format,
            vk::Format::R32G32_UINT | vk::Format::UNDEFINED
        );
        if !view || choice.class != StorageImageClass::Identity || choice.alias.is_some() {
            return Err(Unsupported::not_representable(Feature::Format).into());
        }
        declared = choice.vk_format == vk::Format::R32G32_UINT;
    }
    let buffer = s.shape.is_some_and(|shape| shape.dim == ImageDim::Buffer);
    let usage = if buffer {
        crate::device::requirements::FormatUsage::StorageTexelBuffer
    } else {
        crate::device::requirements::FormatUsage::StorageImage
    };
    if !cx.profile.supports_format(vk::Format::R32G32_UINT, usage) {
        return Err(Unsupported::needs(
            Feature::Format,
            Capability::Format {
                format: vk::Format::R32G32_UINT,
                usage,
            },
        )
        .into());
    }
    let images = &cx.profile.fields().images;
    if images.storage_extended_formats {
        return Ok((crate::spv::ImageFormat::Rg32ui, StorageImageClass::Identity));
    }
    // Without a format by the device's features, or by `R32G32_UINT`'s own bits.
    let use_ = match buffer {
        true => crate::metal::format::StorageUse::texel_buffer(s.uses.read, s.uses.write),
        false => crate::metal::format::StorageUse::texture(s.uses.read, s.uses.write),
    };
    let formatless = ((!s.uses.read || images.storage_read_without_format)
        && (!s.uses.write || images.storage_write_without_format))
        || crate::metal::format::without_format_gaps(vk::Format::R32G32_UINT, use_, cx.profile)
            .is_empty();
    if formatless && !declared {
        return Ok((
            crate::spv::ImageFormat::Unknown,
            StorageImageClass::Identity,
        ));
    }
    let extended = vec![Capability::Feature(
        VkFeature::ShaderStorageImageExtendedFormats,
    )];
    let mut without = Vec::new();
    if s.uses.read {
        without.push(Capability::Feature(
            VkFeature::ShaderStorageImageReadWithoutFormat,
        ));
    }
    if s.uses.write {
        without.push(Capability::Feature(
            VkFeature::ShaderStorageImageWriteWithoutFormat,
        ));
    }
    let routes = if declared {
        vec![extended]
    } else {
        vec![extended, without]
    };
    Err(Unsupported::needs_any_of(Feature::Format, routes).into())
}

/// The format of a slot a texture atomic updates: Metal's texture atomics need an `R32Uint` or
/// `R32Sint` texture of the texel's numeric type, and a Vulkan image atomic needs the declared
/// `R32ui` / `R32i` format (VUID-StandaloneSpirv-OpImageTexelPointer-04658) with the format's
/// storage-atomic feature (a texel buffer's storage-texel-buffer-atomic one). The slot's choice,
/// when there is one, must be that format; without one, Metal's rule gives it (the consumer's view
/// of an `R32` texture, and the `R32` neutral of an unbound storage slot of that numeric type, have
/// it). A `ulong` texture's atomics take the `R64ui` views of its `RG32Uint` texture
/// ([`whole_words`]), as every other access of the slot then does; a `ulong` texture buffer's take
/// its memory, and its element, `Rg32ui` ([`ulong_format`]), answers the slot's queries alone.
fn atomic_format(
    cx: &SelectCx<'_>,
    s: &SlotPlan,
    texel: TexelClass,
) -> Result<(crate::spv::ImageFormat, StorageImageClass), Error> {
    let buffer = s.shape.is_some_and(|shape| shape.dim == ImageDim::Buffer);
    let (format, vk_format) = match texel {
        TexelClass::Uint => (crate::spv::ImageFormat::R32ui, vk::Format::R32_UINT),
        TexelClass::Sint => (crate::spv::ImageFormat::R32i, vk::Format::R32_SINT),
        TexelClass::Uint64 if buffer => return ulong_format(cx, s),
        TexelClass::Uint64 => {
            whole_words(cx, false)?;
            return Ok((crate::spv::ImageFormat::R64ui, StorageImageClass::Identity));
        }
        TexelClass::Float => return Err(refuse()),
    };
    if let Some(choice) = cx.inputs.storage_images.get(&s.slot) {
        if choice.vk_format != vk_format || choice.class != StorageImageClass::Identity {
            return Err(Unsupported::not_representable(Feature::Format).into());
        }
    }
    let usage = if buffer {
        crate::device::requirements::FormatUsage::StorageTexelBufferAtomic
    } else {
        crate::device::requirements::FormatUsage::StorageImageAtomic
    };
    if !cx.profile.supports_format(vk_format, usage) {
        return Err(Unsupported::needs(
            Feature::Format,
            Capability::Format {
                format: vk_format,
                usage,
            },
        )
        .into());
    }
    Ok((format, StorageImageClass::Identity))
}

/// The most mipmap levels a texture of `dim` can have on `profile`: `⌊log2 d⌋ + 1` for its largest
/// extent `d`, the profile's `maxImageDimension` of that type (a cube's, a 2D array's 2D's), at
/// least 1. A storage slot's level views hold this many elements, so every level of any texture the
/// device can create has its element.
pub fn max_levels(profile: &crate::device::DeviceProfile, dim: ImageDim) -> u32 {
    let l = &profile.fields().limits;
    let d = match dim {
        ImageDim::D1 => l.max_image_dimension_1d,
        ImageDim::D2 => l.max_image_dimension_2d,
        ImageDim::D3 => l.max_image_dimension_3d,
        ImageDim::Cube => l.max_image_dimension_cube,
        ImageDim::Buffer => 1,
    };
    d.max(1).ilog2() + 1
}

/// The level views of storage slot `s`, checked on the profile, with their facts and push fields:
/// `None` for a slot without them. The views are the run of set 1's storage array the slot's
/// `PushField::TextureLevelBase` names, and no fact is stated: the consumer pushes the bound
/// texture's level count and its run's first element. A slot that holds its texture through a
/// view of the texture's storage alias ([`aliased`]) has them whatever its levels: the run is the
/// only place that view is. A texture atomic, which takes no level, points into the run's first
/// element ([`super::emit::first_level`]). So has a `ulong` slot an atomic updates, whose run is of
/// the texture's 64-bit views (`PushField::TextureWordBase`), and its texture buffer has none.
fn level_views(
    cx: &SelectCx<'_>,
    s: &SlotPlan,
    shape: ImageShape,
    push: &mut Vec<PushField>,
) -> Result<Option<u32>, Error> {
    let u = &s.uses;
    let words = u.atomic && s.texel == Some(TexelClass::Uint64);
    if words && shape.dim == ImageDim::Buffer {
        push.push(PushField::TexelBufferMemory(s.slot));
        return Ok(None);
    }
    let views = u.level_views || words || (aliased(cx.inputs, s) && shape.dim != ImageDim::Buffer);
    if u.levels || views {
        push.push(PushField::TextureLevels(s.slot));
    }
    if !views {
        return Ok(None);
    }
    let n = max_levels(cx.profile, shape.dim);
    // A constant at or past `n` is no level of any texture; `emit` indexes it as a dynamic one.
    let non_uniform = u.dynamic_level || u.top_level >= u64::from(n);
    if non_uniform && !cx.profile.fields().descriptors.non_uniform_storage_image {
        return Err(needs(
            Feature::Lowering(LowerFamily::Texture),
            VkFeature::ShaderStorageImageArrayNonUniformIndexing,
        ));
    }
    push.push(match words {
        true => PushField::TextureWordBase(s.slot),
        false => PushField::TextureLevelBase(s.slot),
    });
    Ok(Some(n))
}

/// The class of the image slot `s` is declared as where neither an extended-range nor a YCbCr
/// write variant declares it otherwise: the class the function declares there (`Float` for a slot
/// it only queries).
pub(crate) fn image_class(s: &SlotPlan) -> TexelClass {
    s.texel.unwrap_or(TexelClass::Float)
}

/// Whether storage slot `s` holds its bound texture through a view of the texture's storage
/// alias, which the runtime places in the run of set 1's storage array the slot's
/// `PushField::TextureLevelBase` names and never at the element the texture's resource ID holds
/// (an argument buffer's write of such a texture finds no element there): a storage choice that
/// does so (`StorageImageChoice::through_alias`), or an extended-range format's raw texels
/// (`LoweringInputs::extended_range`).
pub(crate) fn aliased(inputs: &crate::pipeline::LoweringInputs, s: &SlotPlan) -> bool {
    let converts = (inputs.storage_images.get(&s.slot)).is_some_and(|c| c.through_alias());
    s.storage() && (converts || inputs.extended_range.contains_key(&s.slot))
}

/// The declaration of slot `s`, checked on the profile, with the facts, push fields, and
/// descriptors it contributes.
fn declare_slot(
    cx: &SelectCx<'_>,
    s: &SlotPlan,
    shape: ImageShape,
    facts: &mut Vec<RuntimeFact>,
    push: &mut Vec<PushField>,
) -> Result<ImageDecl, Error> {
    let images = &cx.profile.fields().images;
    let storage = s.storage();
    // A slot bound in an extended-range format holds its raw texels in an unsigned integer
    // image.
    let extended = cx.inputs.extended_range.get(&s.slot).copied();
    let float = image_class(s) == TexelClass::Float;
    // A slot that reads and writes an `RGB9E5Float` texture through its `R32_UINT` alias holds
    // each texel's word there (`StorageImageClass::SharedExponentBits`): a `float` slot's reads
    // and writes, as the consumer chooses it (`metal::format::storage_choice`); no atomic.
    let words = storage
        && cx
            .inputs
            .storage_images
            .get(&s.slot)
            .is_some_and(|c| c.class == StorageImageClass::SharedExponentBits);
    if words && (s.uses.atomic || !float) {
        return Err(Unsupported::not_representable(Feature::Format).into());
    }
    let texel = match extended {
        Some(_) => TexelClass::Uint,
        None if words => TexelClass::Uint,
        None => image_class(s),
    };
    if shape.depth && storage {
        // Metal has no writable depth textures.
        return Err(refuse());
    }
    // No form of a multisampled storage image is built (no runtime enables
    // `shaderStorageImageMultisample`).
    if storage && shape.ms {
        return Err(Unsupported::not_implemented(Feature::StorageImageMultisample).into());
    }
    let cube = shape.dim == ImageDim::Cube;
    // A cube that is read or written, or whose faces are fetched, and every storage cube, is the
    // consumer's 2D-array view, or a storage cube's element. A sampled cube's read samples its cube
    // element ([`samples_cube_element`]).
    let read_by_face = s.uses.read && !samples_cube_element(storage, shape);
    let cube_as_array = cube && (storage || read_by_face || s.uses.write || s.uses.faces);
    if cube && shape.array && !cube_as_array && !images.cube_array {
        return Err(needs(Feature::CubeArray, VkFeature::ImageCubeArray));
    }
    let dim = match shape.dim {
        ImageDim::D1 => Dim::D1,
        ImageDim::D2 => Dim::D2,
        ImageDim::D3 => Dim::D3,
        ImageDim::Cube if cube_as_array => Dim::D2,
        ImageDim::Cube => Dim::Cube,
        ImageDim::Buffer => Dim::Buffer,
    };
    // Before the format: a refusal of the views holds whatever format the consumer would supply.
    let views = if storage {
        level_views(cx, s, shape, push)?
    } else {
        None
    };
    let (format, class) = if storage {
        // No input names the bound format: the slot is formatless. The push word is the
        // contract: the consumer writes the bound texture's channel widths there, as for any
        // slot's push field.
        if s.uses.int_channels {
            push.push(PushField::TextureIntegerChannels(s.slot));
        }
        storage_format(cx, s, texel)?
    } else {
        (
            crate::spv::ImageFormat::Unknown,
            StorageImageClass::Identity,
        )
    };
    // An RGBX format's texels, converted around the class's conversion where the slot reads or
    // writes them (an atomic or `ulong` slot's choice is never one: `storage_format` refuses it).
    let x_channel = storage
        && (s.uses.read || s.uses.write)
        && cx
            .inputs
            .storage_images
            .get(&s.slot)
            .is_some_and(|c| c.x_channel);
    // A swizzled texture's reads, in the shader. A merge's reads are of the group's declaration,
    // which holds no slot's swizzle.
    let swizzle = (cx.inputs.storage_swizzles.get(&s.slot).copied()).filter(|_| storage);
    if swizzle.is_some() && s.merged.read {
        return Err(refuse());
    }
    // A storage cube's element is already the 2D-array view of its faces ([`identity_class`]): the
    // consumer chooses no view for it.
    if cube_as_array && !storage {
        facts.push(RuntimeFact::ImageViewShape { slot: s.slot });
    }
    // The runtime makes no texture buffer past `maxTexelBufferElements`: the slot's element is
    // its one view.
    Ok(ImageDecl {
        dim,
        arrayed: shape.array || cube_as_array,
        multisampled: shape.ms,
        depth: shape.depth,
        usage: if storage {
            ImageUsage::Storage
        } else {
            ImageUsage::Sampled
        },
        format,
        texel,
        cube_as_array,
        class,
        level_views: views,
        extended,
        x_channel,
        swizzle,
    })
}

/// The device compares a depth texture's texels (a sample or gather with comparison). Metal's
/// `Depth32Float` texels hold any `float`, which a depth image keeps outside `[0, 1]` only under
/// `VK_EXT_depth_range_unrestricted`, which no runtime enables: without it Vulkan takes no such
/// value into a depth image, by a copy (`VUID-vkCmdCopyBufferToImage-pRegions-07931`) or by a
/// render write (clamped to the viewport's depth range), whatever a driver is measured to keep.
/// The device's comparison reads the texture's depth image, so the function records
/// `PrecisionNote::RestrictedDepthRange` on every device. Its reads, samples and gathers record
/// nothing:
/// the interface's `TextureSlot::access` states them, and the consumer announces an upload into
/// the depth image (`restricted-depth-upload`), which every read of it then reads. No module
/// requires the extension, since every value within `[0, 1]` is exact without it.
pub(crate) fn depth_comparison(cx: &mut SelectCx<'_>) {
    cx.precision.insert(PrecisionNote::RestrictedDepthRange);
}

/// Give each slot whose texture a heap group's merges take beside an argument buffer's
/// (`HeapGroups::slots`) what the group's operations do with it: its shape, numeric type and uses.
/// `StaticAndHeap` where the slot holds its texture through its storage alias ([`aliased`]): the
/// group reaches the texture by its resource ID, whose element holds none of the alias's views. A
/// padded plane's element holds the plane, whose codes the group's operations take themselves in a
/// function lowered for them (`super::padded_shape`).
fn merged_uses(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    let inputs = cx.inputs;
    let t = &mut cx.families.texture;
    let Some(groups) = &t.heap_groups else {
        return Ok(());
    };
    for h in t.heap.values() {
        let Some(shape) = h.shape else {
            continue;
        };
        for index in groups.slots(h.handles) {
            let s = (t.slots.get_mut(&index))
                .ok_or_else(|| crate::error::invariant("a merged texture slot is not planned"))?;
            let padded = (inputs.extended_range.get(&s.slot))
                .is_some_and(|form| form.linear_padded_plane())
                && super::padded_shape(inputs, shape);
            if aliased(inputs, s) && !padded {
                return Err(
                    Unsupported::argument_buffer(ArgumentBufferCause::StaticAndHeap).into(),
                );
            }
            s.observe(shape, h.texel)?;
            s.merged = s.merged.or(h.uses);
        }
    }
    held_uses(inputs, t)
}

/// [`merged_uses`] of the slots whose textures a group's loads of thread memory may read
/// (`HeapGroups::held`). Such a load may be of another member than the slot's texture lies in: one
/// of another access, shape or numeric type reads another texture. `StaticAndHeap` where the slot's
/// own operations do not say which of several it is.
fn held_uses(
    inputs: &crate::pipeline::LoweringInputs,
    t: &mut super::TexturePlan,
) -> Result<(), Error> {
    let Some(groups) = &t.heap_groups else {
        return Ok(());
    };
    let refused = || Err(Unsupported::argument_buffer(ArgumentBufferCause::StaticAndHeap).into());
    let mut taken: std::collections::BTreeMap<u32, (ImageShape, Option<TexelClass>, Uses)> =
        Default::default();
    let arrays = |(group, index): (u32, u32)| {
        (t.heap.values())
            .filter(move |h| h.handles == group)
            .map(move |h| (h, index))
    };
    for (h, index) in groups.held().iter().copied().flat_map(arrays) {
        let (Some(shape), Some(s)) = (h.shape, t.slots.get(&index)) else {
            continue;
        };
        let other =
            |held: Option<TexelClass>| matches!((held, h.texel), (Some(a), Some(b)) if a != b);
        if (s.shape.is_some_and(|s| s != shape) || other(s.texel))
            || s.storage() != (h.access == ImageAccess::Storage)
        {
            continue;
        }
        let padded = (inputs.extended_range.get(&s.slot))
            .is_some_and(|form| form.linear_padded_plane())
            && super::padded_shape(inputs, shape);
        if aliased(inputs, s) && !padded {
            return refused();
        }
        let (held, texel, uses) = (taken.entry(index)).or_insert((shape, h.texel, Uses::default()));
        if *held != shape || other(*texel) {
            return refused();
        }
        *texel = texel.or(h.texel);
        *uses = uses.or(h.uses);
    }
    for (index, (shape, texel, uses)) in taken {
        let s = (t.slots.get_mut(&index))
            .ok_or_else(|| crate::error::invariant("a merged texture slot is not planned"))?;
        s.observe(shape, texel)?;
        s.merged = s.merged.or(uses);
    }
    Ok(())
}

/// Complete the texture family's plan: declare every slot the function reads, writes, or
/// queries, or whose faces it fetches, and contribute its descriptors and runtime facts.
pub fn finish(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    merged_uses(cx)?;
    let mut facts = Vec::new();
    let mut push = Vec::new();
    let mut decls = Vec::new();
    // A slot's format input (`NeedsInput(StorageTextureFormat)`) waits for the heap's classes: a
    // class the device refuses refuses the function whatever format the caller gives, so that
    // refusal is the answer, not an input that would not let the function compile.
    let mut input = None;
    for (index, s) in &cx.families.texture.slots {
        let used = s.uses.read || s.uses.write || s.uses.query || s.uses.atomic || s.uses.faces;
        let Some(shape) = s.shape.filter(|_| used) else {
            continue;
        };
        let d = match declare_slot(cx, s, shape, &mut facts, &mut push) {
            Ok(d) => d,
            Err(needs @ Error::NeedsInput(_)) => {
                input = Some(needs);
                break;
            }
            Err(error) => return Err(error),
        };
        decls.push((*index, d));
    }
    // No variant is chosen by a slot's bound texture (cross-class reads, a texture buffer's
    // parts): the slot reads whatever texture its resource ID names through the plain form.
    let mut heap = Vec::new();
    for (group, h) in &cx.families.texture.heap {
        let used = h.uses.read || h.uses.write || h.uses.query || h.uses.sample || h.uses.atomic;
        let Some(shape) = h.shape.filter(|_| used) else {
            continue;
        };
        let (declared, atomic) = declare_heap(cx, h, shape)?;
        // Only queried: `Float` is a default, not the members' type. The group's element is the
        // texture its resource ID names, whatever its numeric type, as a slot's is: a query reads
        // the element's extent and its level, layer and sample counts, and accesses no texel
        // (Vulkan's image query instructions), so no numeric type of the texture changes its
        // answer.
        let levels = match h.access == ImageAccess::Storage && h.uses.levels {
            true => {
                let mut sampled = HeapPlan::new(*group, ImageAccess::Sampled);
                sampled.shape = Some(shape);
                sampled.uses.query = true;
                Some(declare_heap(cx, &sampled, shape)?.0)
            }
            false => None,
        };
        let padded = if super::padded_shape(cx.inputs, shape) && h.texel == Some(TexelClass::Float)
        {
            let mut raw = h.clone();
            raw.texel = Some(TexelClass::Uint);
            // Metal lists neither plane among its `read_write` formats, so a storage read of one
            // is no program's, and what the device lacks for it refuses nothing here.
            raw.uses.read &= h.access == ImageAccess::Sampled;
            let (class, mut decl) = declare_heap_as(cx, &raw, shape, false)?;
            // A read of `R16_UINT` gives 0 for green, and a write to it drops green's code.
            decl.extended = Some(crate::metal::format::ExtendedRange::Rg10X12);
            Some((class, decl))
        } else {
            None
        };
        let aliased = match super::alias::declares(cx.inputs, h, shape) {
            true => {
                let mut raw = h.clone();
                raw.texel = Some(TexelClass::Uint);
                // No format stored so is one of Metal's `read_write` formats.
                raw.uses.read = false;
                Some(declare_heap_as(cx, &raw, shape, false)?)
            }
            false => None,
        };
        heap.push((*group, declared, atomic, levels, (padded, aliased)));
    }
    if heap
        .iter()
        .any(|(_, _, _, _, (_, aliased))| aliased.is_some())
    {
        let forms = crate::metal::format::stored_forms(cx.profile);
        // The encodings are the device's arithmetic, as a slot's are.
        cx.precision.insert(PrecisionNote::DevicePackConversion);
        for (form, _) in &forms {
            if let crate::metal::format::StoredForm::Codes(codes) = form {
                cx.families.arith.converts(*codes);
            }
        }
        cx.families.texture.aliases = forms;
        cx.families.access.heap_aliased = true;
    }
    if heap
        .iter()
        .any(|(_, _, _, _, (padded, _))| padded.is_some())
    {
        // Both planes' conversion is the two-channel form's, with its precision note.
        cx.families
            .arith
            .converts(crate::metal::format::ExtendedRange::Rg10X12);
        cx.families.access.heap_padded = true;
    }
    if let Some(needs) = input {
        return Err(needs);
    }
    // The groups of one set-1 array (`array_of`) index it: a load through any of them may meet a
    // store through any other at the same element, whichever of the array's classes each goes
    // through (a group's atomic its `R32` class, its reads and writes the formatless one).
    let mut array_uses: std::collections::BTreeMap<ImageHandleClass, Uses> = Default::default();
    // A padded plane's accesses, and a write of an alias's words, go through the unsigned class's
    // array too.
    for (group, (class, _), atomic, _, (padded, aliased)) in &heap {
        if let Some(h) = cx.families.texture.heap.get(group) {
            let words = padded.iter().chain(aliased).map(|(c, _)| *c);
            let whole = atomic.iter().filter(|(_, d)| d.whole_words());
            let words = words.chain(whole.map(|(c, _)| *c));
            for class in std::iter::once(*class).chain(words) {
                let u = array_uses.entry(array_of(class)).or_default();
                u.read |= h.uses.read;
                u.write |= h.uses.write;
                u.atomic |= h.uses.atomic;
            }
        }
    }
    // A slot's texture is an element of its class's array too, so a load through a slot may meet
    // a store through any slot or group of that array.
    for (index, d) in &decls {
        let (Some(class), Some(s)) = (identity_class(d), cx.families.texture.slots.get(index))
        else {
            continue;
        };
        let u = array_uses.entry(array_of(class)).or_default();
        u.read |= s.uses.read;
        u.write |= s.uses.write;
        u.atomic |= s.uses.atomic;
    }
    let volatile_arrays: Vec<ImageHandleClass> = array_uses
        .iter()
        .filter(|(array, u)| forwards(cx, u, array.dim == SymDim::Buffer))
        .map(|(array, _)| *array)
        .collect();
    let in_volatile_array = |class: ImageHandleClass| volatile_arrays.contains(&array_of(class));
    for (group, (class, decl), atomic, levels, (padded, aliased)) in heap {
        if let Some(h) = cx.families.texture.heap.get_mut(&group) {
            h.decl = Some(decl);
            h.atomic = atomic;
            h.padded = padded;
            h.aliased = aliased;
            h.levels = levels;
            h.volatile = in_volatile_array(class)
                || (padded.iter().chain(&aliased).chain(&atomic))
                    .any(|(c, _)| in_volatile_array(*c));
        }
    }
    for (index, d) in decls {
        // A write of an 8-bit sRGB format's codes encodes by the device's conversion
        // (`emit::srgb_codes`, `pack::pack`'s `unorm4x8_srgb`), where Metal encodes through its
        // twelve-bit table; a read's decode records its own note.
        let srgb = matches!(
            d.class,
            StorageImageClass::SrgbEncode | StorageImageClass::SrgbEncodeBgra
        );
        let written = cx
            .families
            .texture
            .slots
            .get(&index)
            .is_some_and(|s| s.uses.write);
        if srgb && written {
            cx.precision.insert(PrecisionNote::DevicePackConversion);
        }
        let volatile = identity_class(&d).is_some_and(in_volatile_array);
        if let Some(s) = cx.families.texture.slots.get_mut(&index) {
            s.decl = Some(d);
            s.volatile = volatile;
        }
    }
    if !volatile_arrays.is_empty() {
        crate::lower::sync::memory_model::volatile_images(cx);
    }
    // Which slots are rows-capable, now that each one's uses and declaration are whole; under
    // `LoweringInputs::texture_rows` each pushes its rows (`PushField::TextureRows`).
    let capable: Vec<u32> = (cx.families.texture.slots.iter())
        .filter(|(index, s)| rows_capable(cx, **index, s))
        .map(|(index, _)| *index)
        .collect();
    for index in capable {
        let Some(s) = cx.families.texture.slots.get_mut(&index) else {
            continue;
        };
        s.rows = true;
        if cx.inputs.texture_rows {
            push.push(PushField::TextureRows(s.slot));
            let (texel, uses) = (s.texel, (s.uses.read, s.uses.write, s.storage()));
            super::rows::plan_slot(&mut cx.families.texture.rows, texel, uses);
        }
    }
    cx.facts.extend(facts);
    cx.push.extend(push);
    // A slot's texture is the element of the set-1 array of its declaration's class
    // ([`identity_class`]) at the index its resource ID holds, which the slot's push field
    // carries: the slot binds no descriptor of its own.
    for s in cx.families.texture.slots.values() {
        cx.push.insert(PushField::SlotGuestBase(s.slot));
    }
    Ok(())
}

/// Whether slot `s` (at `index`), its uses and declaration whole, is rows-capable
/// (`TextureSlot::rows`): a plain 2D slot that is read, written or queried, never sampled,
/// gathered, compared, updated by an atomic, read through a sampler, merged with an argument
/// buffer's texture, or accessed at a level other than the constant 0 through level views, whose texels keep their
/// own form (its declaration's class `Identity`, with no extended range, RGBX channel, level
/// views, 4:2:2 decode, two planes or in-place read), of a `float`, `int` or `uint` texel class
/// where it has one; and a storage slot the device reads and writes without a format as it does
/// (`DeviceProfile::accesses_without_format`), as its rows are a storage texel buffer declared
/// without one.
fn rows_capable(cx: &SelectCx<'_>, index: u32, s: &SlotPlan) -> bool {
    let u = &s.uses;
    let plain = s.shape.is_some_and(|shape| {
        shape.dim == ImageDim::D2 && !shape.array && !shape.ms && !shape.depth
    });
    let accessed = u.read || u.write || u.query;
    let image_only = u.sample
        || u.compare
        || u.atomic
        || u.level_views
        || u.dynamic_level
        || u.faces
        || u.through
        || u.slice;
    let own_form = s.decl.is_some_and(|d| {
        d.class == StorageImageClass::Identity
            && d.extended.is_none()
            && !d.x_channel
            && d.level_views.is_none()
    }) && !s.chroma
        && !s.two_plane
        && !cx.families.texture.in_place.contains_key(&index);
    // A merge with an argument buffer's texture reaches the slot's image.
    let merged = s.merged != Uses::default();
    let texel = !matches!(s.texel, Some(TexelClass::Uint64));
    let arrays = super::rows::arrays_held(cx.profile, s.storage(), (u.read, u.write));
    plain && accessed && !image_only && !merged && own_form && texel && arrays
}

impl SlotPlan {
    /// Whether the identity domains lower the slot: its declaration has an identity array class
    /// ([`identity_class`]), or it has none (a slot that is only tested for presence), and it reads
    /// no state of the bound texture but its resource ID's (its presence, its format's missing
    /// alpha and its border texels). A conversion by the bound format reads a constant or a binding
    /// the slot does not have there yet.
    pub(crate) fn identity_lowered(&self) -> bool {
        (self.decl.as_ref()).is_none_or(|d| identity_class(d).is_some())
    }

    /// The sampler use whose set-1 array's element 0 the slot's reads sample through, where the
    /// slot is a sampled cube or cube array that is read ([`samples_cube_element`]): its
    /// declaration is then its cube element, and nothing else declares a cube read.
    pub(crate) fn face_sampler(&self) -> Option<crate::metal::sampler::SamplerUse> {
        read_by_face(self.uses, self.decl.as_ref())
    }
}

/// The sampler use of a slot's or heap group's reads by face, of `uses` and declaration `decl`.
fn read_by_face(uses: Uses, decl: Option<&ImageDecl>) -> Option<crate::metal::sampler::SamplerUse> {
    let d = decl?;
    (uses.read && d.dim == Dim::Cube && d.usage == ImageUsage::Sampled).then(|| face_sampler_use(d))
}

/// Under the identity domains, the class of the set-1 array whose elements texture slot
/// declaration `decl` takes: its shape, numeric type and depth comparison, sampled, or a storage
/// image without a format (the floor's `shaderStorageImageWriteWithoutFormat`), of a texture
/// atomic's `R32ui` / `R32i` ([`atomic_format`]) or of a `ulong` texture's `Rg32ui`
/// ([`ulong_format`]), each the format Metal requires of the bound texture there, whose storage
/// element is of that format. A `ulong` slot is an `RG32` unsigned image whose two words the
/// shader joins and splits, so its class is the unsigned integer one of its shape; one a texture
/// atomic updates is of its texture's `R64_UINT` views, a class of its own. A texture
/// buffer's is a texel buffer's, uniform where the slot reads and storage where it writes, the
/// element its resource ID holds in the texel-buffer arrays. A storage cube or cube array is
/// declared as the 2D array of its faces (layer `6 · cube + face`), which is its storage element:
/// the runtime holds a cube's storage view as that 2D array. A storage slot's level views are
/// elements of the same array, the run its `PushField::TextureLevelBase` names. A sampled cube or
/// cube array, read by face or not, is its cube view's ([`samples_cube_element`]). `None` for a
/// declaration the identity arrays hold no element of yet: a sampled cube viewed as an array (a
/// cube whose faces an emulated filter fetches), a texture buffer's parts, or a storage image of
/// an extended-range or RGBX form or a conversion that does not read its run of level elements. A
/// storage slot that declares its texture's own format, as one read on a device that reads the
/// format under no other declaration does, is of that format's class, at the element its resource
/// ID holds. A storage slot that holds its texture through a view of the texture's storage
/// alias ([`aliased`]) always reads that run, whose elements hold views of the alias's format: its
/// class is the array's of the alias's format, declared or without one.
pub(crate) fn identity_class(decl: &ImageDecl) -> Option<ImageHandleClass> {
    let storage = decl.usage == ImageUsage::Storage;
    let run = storage && decl.level_views.is_some();
    // Linear padded planes are sampled through the unsigned image array.
    // The shader knows the channel count and padding from its slot variant.
    use crate::metal::format::ExtendedRange;
    let plane = !storage
        && decl.dim == Dim::D2
        && !decl.arrayed
        && !decl.multisampled
        && decl
            .extended
            .is_some_and(ExtendedRange::linear_padded_plane);
    let plain = !(decl.cube_as_array && !storage)
        && (run
            || ((plane || decl.extended.is_none())
                && !decl.x_channel
                && decl.class == StorageImageClass::Identity));
    let dim = match decl.dim {
        Dim::D1 => SymDim::D1,
        Dim::D2 => SymDim::D2,
        Dim::D3 => SymDim::D3,
        Dim::Cube => SymDim::Cube,
        Dim::Buffer => SymDim::Buffer,
        _ => return None,
    };
    let format = match (storage, decl.format) {
        (false, _) => StorageFormatClass::NotStorage,
        (true, crate::spv::ImageFormat::Unknown) => StorageFormatClass::Unknown,
        (true, crate::spv::ImageFormat::R32ui) => StorageFormatClass::Format(vk::Format::R32_UINT),
        (true, crate::spv::ImageFormat::R32i) => StorageFormatClass::Format(vk::Format::R32_SINT),
        (true, crate::spv::ImageFormat::Rg32ui) => {
            StorageFormatClass::Format(vk::Format::R32G32_UINT)
        }
        (true, crate::spv::ImageFormat::R64ui) => StorageFormatClass::Format(vk::Format::R64_UINT),
        (true, format) => {
            StorageFormatClass::Format(crate::metal::format::image_format_vk(format)?)
        }
    };
    if !plain {
        return None;
    }
    Some(ImageHandleClass {
        dim,
        arrayed: decl.arrayed,
        multisampled: decl.multisampled,
        sampled_type: match decl.texel {
            TexelClass::Uint64 if !decl.whole_words() => SampledType::Uint,
            texel => texel.sampled_type(),
        },
        depth_compare: decl.depth,
        access: match storage {
            true => ImageAccess::Storage,
            false => ImageAccess::Sampled,
        },
        format,
    })
}
