//! The render vocabulary: a render target, a vertex-and-fragment pipeline, and the work one
//! command buffer holds.
//!
//! The mesh families reach the device through [`crate::case::MeshStep`], which says nothing about a
//! load action, a clear color, a blend or a resolve, because a mesh case needs none of them. The
//! families where Metal's float rules live need all four: what a target stores turns on the pass's
//! load action and clear value, on the pipeline's blend, and on whether the samples are resolved.
//! So this is a second vocabulary beside that one rather than a widening of it, and it keeps the
//! mesh cases' shape untouched.
//!
//! Four things a case states, and nothing else:
//!
//! - **A target** ([`TargetSpec`]) is private by default, because that is what a render target of
//!   one of Apple's extended-range or bfloat formats is made with, and because Metal's clear route
//!   reads the texture's usage and extent rather than where it lives. A private target is read back
//!   with [`RenderWork::ReadTexture`], the blit every host can run.
//! - **A pipeline** ([`RenderPipelineSpec`]) names its two functions, the format, **write mask**
//!   and blend of each color attachment, the depth and stencil formats, and its sample count.
//! - **A depth and stencil state** ([`crate::case::Side::depth_stencil_state`]) is Metal's
//!   `MTLDepthStencilDescriptor` as the translator already names it, so there is no second
//!   spelling of a compare function or a stencil operation either.
//! - **The work** ([`RenderWork`]) is a list, and the whole list goes into **one** command buffer,
//!   committed and waited for once. That is deliberate: the clear sweeps ask Metal hundreds of
//!   one-texel questions, and one command buffer a question would cost hundreds of round trips on
//!   both sides. A case that wants several command buffers calls [`crate::case::Side::render`] more
//!   than once, so the batching is the case's to state rather than the vocabulary's to assume.
//!
//! A pass ([`RenderPass`]) holds its color attachments, its **depth** and **stencil** attachments
//! and its **visibility-result buffer**, and its steps ([`RenderStep`]) are the encoder's own
//! calls, in the order the case lists them:
//!
//! - the **pipeline** and the **depth-stencil state**;
//! - the **fixed-function state** a draw is decided by: the viewport and the viewports, the
//!   scissor rectangle and the scissor rectangles, the cull mode, the front-facing winding, the
//!   triangle fill mode, the depth clip mode, the depth bias with its slope scale and clamp, the
//!   blend color, and the stencil reference, both faces together or apart;
//! - the **bindings** each stage reads: a buffer, its offset alone, a range of buffers, inline
//!   bytes, a texture, a range of textures, a sampler state with or without its lod clamps, and a
//!   range of either;
//! - the **visibility-result mode**;
//! - the **barriers** between two draws of one pass, by scope or by resource;
//! - the **residency** a draw's functions may reach a resource through, by resource or by heap,
//!   with the stages it names or in Metal's deprecated form that names them all;
//! - and the **draws**: direct, indexed and indirect.
//!
//! **A multisampled attachment is read one sample at a time through a kernel**, not through a
//! call of its own: neither side can `getBytes` of a multisample texture, and the runtime's blit
//! copies none of a colour format to a buffer (`Gap::TextureBytes`), so a case makes the target
//! `shader_read` as well ([`TargetSpec::multisampled`] beside
//! [`TargetSpec::read`]), binds it to a [`Dispatch`] in the same command buffer, and the kernel
//! writes each sample's texels into a buffer. A resolve is the other half of that question and is
//! the descriptor's ([`PassColor::resolving`]).
//!
//! Every enumeration here is Metal's own as the translator and the runtime name it, so a value a
//! case writes reaches `MTLBlendFactor`, `MTLBlendOperation`, `MTLColorWriteMask`, `MTLLoadAction`,
//! `MTLStoreAction`, `MTLPrimitiveType`, `MTLIndexType`, `MTLVisibilityResultMode` and the
//! multisample resolve filters by its raw ordinal on the Metal side, and reaches the runtime's
//! descriptor unchanged. There is no second spelling to keep in step.

use crate::case::{Answer, ArgumentSlot, Failure, Handle};
use crate::compute_pass::{ComputeStep, Dispatching};
use crate::function_facts::ConstantValue;
use crate::steps::{calls, steps};
use crate::values::{
    LoadAction, MultisampleDepthResolveFilter, MultisampleStencilResolveFilter, SamplePosition,
    StoreAction, StoreActionOptions, VisibilityResultMode, VisibilityResultType,
};
use metal2vulkan::metal::format::block_extent;
use metal2vulkan::metal::{
    BarrierScope, BlendFactor, BlendOperation, ColorWriteMask, CullMode, DepthClipMode, IndexType,
    PixelFormat, PrimitiveTopologyClass, PrimitiveType, RenderStages, ResourceUsage,
    TessellationControlPointIndexType, TessellationFactorFormat, TessellationFactorStepFunction,
    TessellationPartitionMode, TextureType, TriangleFillMode, VertexFormat, VertexStepFunction,
    Winding,
};

/// The `MTLBlitOption` a texture read takes, which the suite states in one place
/// ([`crate::work::Plane`]) for every copy that names one. Re-exported here because
/// [`RenderWork::ReadTexture`] is a render case's own copy and states it beside the rest of this
/// module's vocabulary.
pub use crate::work::Plane;

/// A render target a case makes: `MTLTextureDescriptor`'s facts a render case states.
///
/// The usage is part of what the case means, not a detail: Metal clears a `BGR10_XR` target
/// straight from the `float` for a plain private target and through `half` for one of
/// `ShaderWrite` usage, so a case that let the side choose its usage would be asking a different
/// question on each side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetSpec {
    pub format: PixelFormat,
    pub size: [u32; 2],
    /// `sampleCount`: 1, or the samples of a multisampled target.
    pub samples: u32,
    /// `MTLTextureUsageRenderTarget`: every target's but one a case makes without it, which a pass
    /// renders or resolves into all the same.
    pub rendered: bool,
    /// `MTLTextureUsageShaderRead` beside `MTLTextureUsageRenderTarget`.
    pub shader_read: bool,
    /// `MTLTextureUsageShaderWrite` beside `MTLTextureUsageRenderTarget`.
    pub shader_write: bool,
    /// `MTLTextureUsageUnknown` in place of the usages the two fields above name: the target made
    /// with usage 0, which Metal takes as every usage.
    pub unknown_usage: bool,
    /// Whether the target is of shared storage rather than private.
    ///
    /// Private is the default and what an extended-range target is normally made with. A case says
    /// shared when the host has to put **arbitrary raw codes** into the target before the pass:
    /// a blend's destination texels are random codes, and neither a clear nor a kernel write can
    /// set an arbitrary code, so they go in through `replaceRegion:`, which no private texture
    /// takes.
    pub shared: bool,
    /// Whether the target is of managed storage (`MTLStorageModeManaged`) rather than shared or
    /// private: a texture of its own memory that keeps a CPU copy beside the GPU's, the storage a
    /// program names for a render target it also reaches from the CPU.
    pub managed: bool,
    /// Whether the target is of memoryless storage (`MTLStorageModeMemoryless`) rather than any
    /// other: it holds nothing once its pass ends, and no blit, view or shader access reaches it.
    pub memoryless: bool,
    /// `MTLTextureUsagePixelFormatView` beside the usages above: the target may be viewed as
    /// another pixel format of its texel size.
    pub pixel_format_view: bool,
    /// A **framebuffer-only texture over one plane of an IOSurface**, rather than a texture of its
    /// own memory ([`crate::surface::PlaneSpec`]).
    ///
    /// This is the one target shape that is not a plain descriptor: `framebufferOnly` and a
    /// rotation are Apple SPI on the descriptor, and Metal makes such a texture over an IOSurface
    /// alone. A side that cannot make one answers its own typed refusal.
    pub surface: Option<crate::surface::PlaneSpec>,
    /// A **texture over a buffer the case made**, rather than a texture of its own memory
    /// ([`OverBuffer`]).
    ///
    /// Such a target's texels are a buffer's bytes, so the case reads the buffer back and sees
    /// both what the pass wrote and what it left between the rows. The buffer is the case's own
    /// object, from [`Side::buffer`](crate::case::Side::buffer), so the case states its contents
    /// and reads them with [`Side::read_buffer`](crate::case::Side::read_buffer).
    pub over_buffer: Option<OverBuffer>,
    /// A **texture placed in a heap the case made**, at an offset the case states, rather than a
    /// texture of its own memory ([`HeapPlace`]).
    pub heap: Option<HeapPlace>,
    /// The target's shape past a plain single-level 2D texture ([`TargetShape`]): `None` for the
    /// one every other family makes, which is one level of one slice.
    pub shape: Option<TargetShape>,
}

/// Where a target lies in a placement heap the case made: `newTextureWithDescriptor:offset:`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapPlace {
    /// The heap, from [`Side::heap`](crate::case::Side::heap). A handle never reaches a
    /// fingerprint, so this field is not in [`TargetSpec::words`].
    pub heap: Handle,
    /// `offset`: the target's first byte in the heap.
    pub offset: u64,
}

/// Where a target's texels lie in a buffer the case made:
/// `newTextureWithDescriptor:offset:bytesPerRow:`.
///
/// The row in bytes is **stated** rather than derived from the pixel format, for the reason the
/// buffer-backed texture cases state theirs: `MTLTexture` answers no bytes-per-texel, and a format
/// table of ours would be a second spelling of Metal's to keep in step. It is here because a
/// pitch below the row is the one shape of this call that ends Metal's process rather than
/// refusing ([`OverBuffer::unsafe_stride`]), and the number the guard compares against has to come
/// from the case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverBuffer {
    /// The buffer the target lies over. A handle never reaches a fingerprint, so this field is not
    /// in [`OverBuffer::words`].
    pub buffer: Handle,
    /// `offset`: the target's first row's first byte in the buffer.
    pub offset: u64,
    /// `bytesPerRow`: how far apart the target's rows lie in the buffer.
    pub bytes_per_row: u64,
    /// One row of the target in bytes, which the case states.
    pub row_bytes: u64,
    /// The plane, where the buffer stands for a surface of one plane
    /// (`newTextureWithDescriptor:iosurface:plane:`): Metal's side makes one surface of the buffer's
    /// bytes for every texture over it, and the runtime's keeps the buffer.
    pub plane: Option<PlaneTexels>,
    /// The surface and the plane of it, where the buffer stands for a surface of two planes. Metal's
    /// side makes one surface of the buffer's bytes for every texture over either plane.
    pub video: Option<VideoPlane>,
}

/// One plane of a 4:2:0 surface of two planes, luma first, that a buffer stands for from byte 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoPlane {
    /// The surface's four-character OSType.
    pub ostype: [u8; 4],
    /// The picture's width and height, both even. Chroma has half of each.
    pub size: [u32; 2],
    /// The bytes of one code: 1, or 2 for a 10-bit surface.
    pub code: u32,
    /// Each plane's first byte and its `bytesPerRow`.
    pub planes: [(u64, u64); 2],
    /// The plane the texture lies over, 0 or 1.
    pub plane: u32,
}

/// The plane of the surface a buffer stands for: its texels, which a texture over it need not be of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneTexels {
    /// The plane's width and height in its own texels.
    pub size: [u32; 2],
    /// `kIOSurfaceBytesPerElement`.
    pub texel: u32,
}

impl OverBuffer {
    /// The target over `buffer` at `offset`, its rows `bytes_per_row` apart and `row_bytes` wide.
    pub const fn new(buffer: Handle, offset: u64, bytes_per_row: u64, row_bytes: u64) -> Self {
        Self {
            buffer,
            offset,
            bytes_per_row,
            row_bytes,
            plane: None,
            video: None,
        }
    }

    /// The target over the plane `plane` of the surface the buffer stands for.
    #[must_use]
    pub const fn of_a_surface(mut self, plane: PlaneTexels) -> Self {
        self.plane = Some(plane);
        self
    }

    /// The target over plane `video.plane` of the two-plane surface `buffer` stands for, whole.
    pub const fn of_a_video_surface(buffer: Handle, video: VideoPlane) -> Self {
        let (offset, bytes_per_row) = video.planes[video.plane as usize];
        // A row of luma has a code for each of the picture's columns, and one of chroma half as many
        // pairs: the same bytes.
        let row_bytes = (video.size[0] * video.code) as u64;
        let mut over = Self::new(buffer, offset, bytes_per_row, row_bytes);
        over.video = Some(video);
        over
    }

    /// Why handing this backing to Metal would end the process, where it would.
    ///
    /// A `bytesPerRow` below the texture's own row fails AGX's assertion
    /// `bytes_per_row >= used_bytes_per_row`, which ends the process rather than answering nil, so
    /// no side may make the call and no case may ask for it. It is decided from the backing's own
    /// numbers, so a side reaches the refusal without a device.
    pub fn unsafe_stride(&self) -> Option<String> {
        (self.bytes_per_row < self.row_bytes).then(|| {
            format!(
                "bytesPerRow {} is below the target's own row of {} bytes, which fails AGX's \
                 assertion `bytes_per_row >= used_bytes_per_row` and ends Metal's process",
                self.bytes_per_row, self.row_bytes
            )
        })
    }

    /// The words a case's input fingerprint covers: the call's three numbers and the stated row.
    /// The buffer's handle is not among them.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = b"newTextureWithDescriptor:offset:bytesPerRow:".to_vec();
        bytes.extend(self.offset.to_le_bytes());
        bytes.extend(self.bytes_per_row.to_le_bytes());
        bytes.extend(self.row_bytes.to_le_bytes());
        if let Some(plane) = &self.plane {
            bytes.extend(b"newTextureWithDescriptor:iosurface:plane:");
            for word in [plane.size[0], plane.size[1], plane.texel] {
                bytes.extend(word.to_le_bytes());
            }
        }
        if let Some(video) = &self.video {
            bytes.extend(b"newTextureWithDescriptor:iosurface:plane:");
            bytes.extend(video.ostype);
            for word in [video.size[0], video.size[1], video.code, video.plane] {
                bytes.extend(word.to_le_bytes());
            }
            for (offset, row) in video.planes {
                bytes.extend(offset.to_le_bytes());
                bytes.extend(row.to_le_bytes());
            }
        }
        bytes
    }
}

/// The name the shape's four fields fingerprint under, so a target that states a shape cannot
/// collide with one that states a surface plane or a buffer backing.
pub const TARGET_SHAPE_FIELDS: &str = "textureType:mipmapLevelCount:arrayLength:depth";

/// A render target's shape past a plain single-level 2D texture: `textureType`,
/// `mipmapLevelCount`, `arrayLength` and `depth`, which is what an attachment's `level`, `slice`
/// or `depthPlane` ([`AttachmentPlace`]) needs there to be more than one of.
///
/// The four are one value rather than four fields of [`TargetSpec`] because Metal's descriptor
/// refuses most of the combinations a case could otherwise state: an `arrayLength` above 1 wants
/// an array type, a `depth` above 1 wants `Type3D`, and `Type3D` takes no `arrayLength`. A case
/// names the shape it means and the type comes with it, so no case can state a type and a count
/// that disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetShape {
    /// `textureType`.
    pub texture_type: TextureType,
    /// `mipmapLevelCount`: 1, or the levels of a mip chain. Level `n` of a target of `size` has
    /// the extent `size >> n` ([`TargetShape::level_size`]), which is what an attachment at that
    /// level renders into and what a read of it copies.
    pub levels: u32,
    /// `arrayLength`: 1, or the slices of an array texture.
    pub array_length: u32,
    /// `depth`: 1, or the planes of a 3D texture.
    pub depth: u32,
}

impl TargetShape {
    /// An array texture of `slices`, single-level.
    pub const fn array(slices: u32) -> Self {
        Self {
            texture_type: TextureType::Type2DArray,
            levels: 1,
            array_length: slices,
            depth: 1,
        }
    }

    /// A multisampled array texture of `slices`, which is what a resolve of a slice past the
    /// first renders out of. The samples are [`TargetSpec::multisampled`]'s, as they are for a
    /// single-slice multisampled target.
    pub const fn multisample_array(slices: u32) -> Self {
        Self {
            texture_type: TextureType::Type2DMultisampleArray,
            levels: 1,
            array_length: slices,
            depth: 1,
        }
    }

    /// A 3D texture of `planes`, whose planes an attachment's `depthPlane` chooses between.
    pub const fn volume(planes: u32) -> Self {
        Self {
            texture_type: TextureType::Type3D,
            levels: 1,
            array_length: 1,
            depth: planes,
        }
    }

    /// A plain 2D texture of a mip chain of `levels`.
    pub const fn chain(levels: u32) -> Self {
        Self {
            texture_type: TextureType::Type2D,
            levels,
            array_length: 1,
            depth: 1,
        }
    }

    /// The shape with a mip chain of `levels` as well.
    #[must_use]
    pub const fn leveled(mut self, levels: u32) -> Self {
        self.levels = levels;
        self
    }

    /// The extent of level `level` of a target of `size`: each axis halved once a level, never
    /// below 1, as Metal sizes a mip chain.
    pub fn level_size(size: [u32; 2], level: u32) -> [u32; 2] {
        size.map(|axis| (axis >> level).max(1))
    }

    /// The words a case's input fingerprint covers: the descriptor's own field names, then the
    /// type and the three counts.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = TARGET_SHAPE_FIELDS.as_bytes().to_vec();
        bytes.extend(self.texture_type.as_raw().to_le_bytes());
        bytes.extend(self.levels.to_le_bytes());
        bytes.extend(self.array_length.to_le_bytes());
        bytes.extend(self.depth.to_le_bytes());
        bytes
    }
}

/// The name an attachment's place fingerprints under, for the reason
/// [`TARGET_SHAPE_FIELDS`] is a name rather than a marker byte.
pub const ATTACHMENT_PLACE_FIELDS: &str = "level:slice:depthPlane";

/// Where in its texture an attachment renders, and where it resolves: `level`, `slice` and
/// `depthPlane`, and `resolveLevel`, `resolveSlice` and `resolveDepthPlane`.
///
/// One value shared by the colour, depth and stencil attachments, because Metal states the six
/// fields identically on all three descriptors and a side that reads one attachment's place for
/// another's is the mistake a case over them is looking for. [`AttachmentPlace::BASE`] is Metal's
/// own default -- the first level of the first slice -- and is what every family that states no
/// place carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttachmentPlace {
    /// `level`: the mipmap level the attachment renders into.
    pub level: u32,
    /// `slice`: the array slice the attachment renders into; under a layered pass
    /// ([`RenderPass::array_length`]), the slice the shader's layer 0 reaches.
    pub slice: u32,
    /// `depthPlane`: the plane of a 3D texture the attachment renders into.
    pub depth_plane: u32,
    /// `resolveLevel`: the mipmap level of the resolve texture a resolving store writes.
    pub resolve_level: u32,
    /// `resolveSlice`: the slice of the resolve texture a resolving store writes.
    pub resolve_slice: u32,
    /// `resolveDepthPlane`: the plane of a 3D resolve texture a resolving store writes.
    pub resolve_depth_plane: u32,
}

impl AttachmentPlace {
    /// Metal's own default: the first level of the first slice, resolving into the same.
    pub const BASE: Self = Self {
        level: 0,
        slice: 0,
        depth_plane: 0,
        resolve_level: 0,
        resolve_slice: 0,
        resolve_depth_plane: 0,
    };

    /// The place at `slice` of an array texture.
    pub const fn slice(slice: u32) -> Self {
        Self {
            slice,
            ..Self::BASE
        }
    }

    /// The place at mipmap `level`.
    pub const fn level(level: u32) -> Self {
        Self {
            level,
            ..Self::BASE
        }
    }

    /// The place at `plane` of a 3D texture.
    pub const fn plane(plane: u32) -> Self {
        Self {
            depth_plane: plane,
            ..Self::BASE
        }
    }

    /// The place with the resolve texture's `level` and `slice` as well.
    #[must_use]
    pub const fn resolving_into(mut self, level: u32, slice: u32) -> Self {
        self.resolve_level = level;
        self.resolve_slice = slice;
        self
    }

    /// The words a case's input fingerprint covers, **empty** at Metal's own default so an
    /// attachment that states no place fingerprints to exactly the bytes it always had and every
    /// recording already committed still reads. A place that IS stated reaches the key in full,
    /// keyed by the descriptor's field names, so a recording taken without it cannot read as
    /// fresh for a case that now states one.
    pub fn words(&self) -> Vec<u8> {
        if *self == Self::BASE {
            return Vec::new();
        }
        let mut bytes = ATTACHMENT_PLACE_FIELDS.as_bytes().to_vec();
        for number in [
            self.level,
            self.slice,
            self.depth_plane,
            self.resolve_level,
            self.resolve_slice,
            self.resolve_depth_plane,
        ] {
            bytes.extend(number.to_le_bytes());
        }
        bytes
    }
}

impl TargetSpec {
    /// A single-sampled target of `format` and `size` a shader also reads.
    pub const fn read(format: PixelFormat, size: [u32; 2]) -> Self {
        Self {
            format,
            size,
            samples: 1,
            rendered: true,
            shader_read: true,
            shader_write: false,
            unknown_usage: false,
            shared: false,
            managed: false,
            memoryless: false,
            pixel_format_view: false,
            surface: None,
            over_buffer: None,
            heap: None,
            shape: None,
        }
    }

    /// A single-sampled target of `format` and `size` of `MTLTextureUsageRenderTarget` **alone**,
    /// which is how the lanes of the tile-store and visibility families make theirs.
    ///
    /// The usage is part of the question, not a detail: Metal refuses a depth texture of
    /// shader-write usage, and a target a shader may read is a different texture to the driver, so
    /// a case that asks what a pass leaves in a plain render target says so here.
    pub const fn plain(format: PixelFormat, size: [u32; 2]) -> Self {
        Self {
            format,
            size,
            samples: 1,
            rendered: true,
            shader_read: false,
            shader_write: false,
            unknown_usage: false,
            shared: false,
            managed: false,
            memoryless: false,
            pixel_format_view: false,
            surface: None,
            over_buffer: None,
            heap: None,
            shape: None,
        }
    }

    /// The target as a framebuffer-only texture over one plane of an IOSurface, of `plane`'s
    /// rotation and stride. Such a texture is of shared storage, as the surface's bytes are.
    #[must_use]
    pub const fn over_plane(mut self, plane: crate::surface::PlaneSpec) -> Self {
        self.surface = Some(plane);
        self.shared = true;
        self.managed = false;
        self
    }

    /// The target as a texture over `backing`'s buffer. Such a texture holds the buffer's own
    /// bytes, so it is of shared storage as the buffer is, and its contents are the case's to
    /// state and to read back.
    #[must_use]
    pub const fn over_buffer(mut self, backing: OverBuffer) -> Self {
        self.over_buffer = Some(backing);
        self.shared = true;
        self.managed = false;
        self
    }

    /// The target placed at `offset` of the placement heap `heap`, whose storage it takes: private,
    /// unless the target says shared.
    #[must_use]
    pub const fn placed(mut self, heap: Handle, offset: u64) -> Self {
        self.heap = Some(HeapPlace { heap, offset });
        self
    }

    /// The target without `MTLTextureUsageRenderTarget`, of the other usages it states.
    #[must_use]
    pub const fn unrendered(mut self) -> Self {
        self.rendered = false;
        self
    }

    /// The target of shared storage, so the host may write its texels with `replaceRegion:`.
    #[must_use]
    pub const fn shared(mut self) -> Self {
        self.shared = true;
        self.managed = false;
        self
    }

    /// The target of managed storage (`MTLStorageModeManaged`), a texture of its own memory.
    #[must_use]
    pub const fn managed(mut self) -> Self {
        self.managed = true;
        self.shared = false;
        self
    }

    /// The target of memoryless storage (`MTLStorageModeMemoryless`).
    #[must_use]
    pub const fn memoryless(mut self) -> Self {
        self.memoryless = true;
        self.managed = false;
        self.shared = false;
        self
    }

    /// The target with `MTLTextureUsagePixelFormatView` as well.
    #[must_use]
    pub const fn viewed(mut self) -> Self {
        self.pixel_format_view = true;
        self
    }

    /// The target at `samples` samples.
    #[must_use]
    pub const fn multisampled(mut self, samples: u32) -> Self {
        self.samples = samples;
        self
    }

    /// The target of `shape`: an array texture, a 3D texture or a mip chain, rather than the one
    /// level of one slice every other family makes ([`TargetShape`]).
    #[must_use]
    pub const fn shaped(mut self, shape: TargetShape) -> Self {
        self.shape = Some(shape);
        self
    }

    /// The target with `MTLTextureUsageShaderWrite` as well.
    #[must_use]
    pub const fn written(mut self) -> Self {
        self.shader_write = true;
        self
    }

    /// The target made with `MTLTextureUsageUnknown`, usage 0, which Metal takes as every usage.
    #[must_use]
    pub const fn unknown_usage(mut self) -> Self {
        self.unknown_usage = true;
        self
    }

    /// The words a case's input fingerprint covers: every field, so a target that moves is a
    /// change to the case's inputs rather than a quiet pass against another target's answer.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = self.format.as_raw().to_le_bytes().to_vec();
        for axis in self.size {
            bytes.extend(axis.to_le_bytes());
        }
        bytes.extend(self.samples.to_le_bytes());
        bytes.push(u8::from(self.shader_read));
        bytes.push(u8::from(self.shader_write));
        bytes.push(u8::from(self.shared));
        // Written **only where the target states it**, keyed by its name, for the reasons the
        // optional fields below are: every target of a stated usage fingerprints to exactly the
        // bytes it always had, so every recording already committed still reads.
        if self.unknown_usage {
            bytes.extend(b"usage:unknown");
        }
        if self.pixel_format_view {
            bytes.extend(b"usage:pixelFormatView");
        }
        if self.managed {
            bytes.extend(b"storageMode:managed");
        }
        if self.memoryless {
            bytes.extend(b"storageMode:memoryless");
        }
        // Written **only where the target has one**, as a pass writes its optional attachments:
        // a target of its own memory then fingerprints to exactly the bytes it always has, so
        // adding this field left every existing render case's recording valid. Writing a 0 here
        // for `None` did not, and the whole-set replay caught it as 62 cases of other streams'
        // going unrecorded.
        if let Some(plane) = &self.surface {
            bytes.push(1);
            bytes.extend(plane.words());
        }
        // Written **only where the target has one**, for the reason the surface plane above is:
        // a target of its own memory fingerprints to exactly the bytes it always has, so adding
        // this field leaves every existing render case's recording valid. A `0` for `None` would
        // not, and that mistake cost 62 of other families' cases a verdict once already.
        if let Some(over) = &self.over_buffer {
            bytes.push(1);
            bytes.extend(over.words());
        }
        // Written **only where the target states a shape**, and keyed by the descriptor's own
        // field names rather than by a marker byte, for two reasons: a target of one level of one
        // slice -- every other family's -- fingerprints to exactly the bytes it always had, so
        // every recording already committed still reads; and a `1` here could not be told from
        // the `1` a surface plane or a buffer backing pushes, which is the collision the two
        // comments above were written about.
        if let Some(shape) = &self.shape {
            bytes.extend(shape.words());
        }
        // These two only where the target states them, keyed by name, for the same reason.
        if !self.rendered {
            bytes.extend(b"usage:notRenderTarget");
        }
        if let Some(place) = &self.heap {
            bytes.extend(b"newTextureWithDescriptor:offset:");
            bytes.extend(place.offset.to_le_bytes());
        }
        bytes
    }
}

/// A color attachment's blend: `MTLRenderPipelineColorAttachmentDescriptor`'s six fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blend {
    pub source_rgb: BlendFactor,
    pub destination_rgb: BlendFactor,
    pub rgb: BlendOperation,
    pub source_alpha: BlendFactor,
    pub destination_alpha: BlendFactor,
    pub alpha: BlendOperation,
}

impl Blend {
    /// The blend that adds the source times `source` to the destination times `destination`, on
    /// the color channels and the alpha channel alike.
    pub const fn added(source: BlendFactor, destination: BlendFactor) -> Self {
        Self {
            source_rgb: source,
            destination_rgb: destination,
            rgb: BlendOperation::Add,
            source_alpha: source,
            destination_alpha: destination,
            alpha: BlendOperation::Add,
        }
    }

    /// The color channels' blend and the alpha channel's, stated apart.
    pub const fn separate(
        rgb: (BlendFactor, BlendFactor, BlendOperation),
        alpha: (BlendFactor, BlendFactor, BlendOperation),
    ) -> Self {
        Self {
            source_rgb: rgb.0,
            destination_rgb: rgb.1,
            rgb: rgb.2,
            source_alpha: alpha.0,
            destination_alpha: alpha.1,
            alpha: alpha.2,
        }
    }

    /// The words a case's input fingerprint covers.
    pub fn words(&self) -> Vec<u8> {
        [
            self.source_rgb.as_raw(),
            self.destination_rgb.as_raw(),
            self.rgb.as_raw(),
            self.source_alpha.as_raw(),
            self.destination_alpha.as_raw(),
            self.alpha.as_raw(),
        ]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
    }
}

/// One color attachment of a render pipeline: its format, and its blend where blending is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorState {
    pub format: PixelFormat,
    /// `writeMask`: which of the attachment's channels a fragment writes.
    ///
    /// Metal's default is every channel, and a mask of **none** is a question of its own: a draw
    /// that writes no texel still makes the pass a drawing pass, which is how the tile-store
    /// family asks what Metal's store leaves behind in the texels nothing wrote.
    pub write_mask: ColorWriteMask,
    /// `blendingEnabled` and the six factors, `None` for blending off.
    pub blend: Option<Blend>,
}

impl ColorState {
    /// An attachment of `format` with Metal's defaults: every channel written, blending off.
    pub const fn new(format: PixelFormat) -> Self {
        Self {
            format,
            write_mask: ColorWriteMask::ALL,
            blend: None,
        }
    }

    /// The attachment with `writeMask` set to `mask`.
    #[must_use]
    pub const fn masked(mut self, mask: ColorWriteMask) -> Self {
        self.write_mask = mask;
        self
    }

    /// The attachment with `blend` enabled.
    #[must_use]
    pub const fn blended(mut self, blend: Blend) -> Self {
        self.blend = Some(blend);
        self
    }

    /// The words a case's input fingerprint covers.
    ///
    /// The write mask is written **only where it is not Metal's default**, so an attachment that
    /// writes every channel fingerprints to the bytes it always has. Every widening here keeps
    /// that property: a recording is invalidated by a case's own inputs moving, never by a field
    /// another family needed being added beside them.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = self.format.as_raw().to_le_bytes().to_vec();
        if self.write_mask != ColorWriteMask::ALL {
            bytes.extend(self.write_mask.as_raw().to_le_bytes());
        }
        match &self.blend {
            Some(blend) => {
                bytes.push(1);
                bytes.extend(blend.words());
            }
            None => bytes.push(0),
        }
        bytes
    }
}

/// One stage of a render pipeline: the function's entry name, and the library it comes from when
/// the pipeline's two stages do not share one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageFunction<'a> {
    /// The library the function comes from, when that is not the one the call to
    /// [`crate::case::Side::render_pipeline`] names.
    pub library: Option<Handle>,
    pub entry: &'a str,
    /// The values the function is made with
    /// (`newFunctionWithName:constantValues:error:`), which may be none; `None` for a function
    /// made by its name alone.
    pub constants: Option<&'a [ConstantValue]>,
}

impl<'a> StageFunction<'a> {
    /// A function of the library the call names.
    #[must_use]
    pub const fn named(entry: &'a str) -> Self {
        Self {
            library: None,
            entry,
            constants: None,
        }
    }

    /// The function made with `constants`.
    #[must_use]
    pub const fn specialized(mut self, constants: &'a [ConstantValue]) -> Self {
        self.constants = Some(constants);
        self
    }

    /// A function of `library`, whichever library the call names.
    #[must_use]
    pub const fn of(library: Handle, entry: &'a str) -> Self {
        Self {
            library: Some(library),
            entry,
            constants: None,
        }
    }

    /// The words a case's input fingerprint covers: the entry, the library only where the stage
    /// names one of its own, and the function constants only where it is made with some, so a
    /// pipeline of one library and no constant fingerprints as it always has.
    fn words(&self) -> Vec<u8> {
        let mut bytes = self.entry.as_bytes().to_vec();
        bytes.push(0);
        if let Some(library) = self.library {
            bytes.extend(library.0.to_le_bytes());
        }
        if let Some(constants) = self.constants {
            bytes.extend(b"constants");
            bytes.extend((constants.len() as u32).to_le_bytes());
            bytes.extend(constants.iter().flat_map(ConstantValue::words));
        }
        bytes
    }
}

/// One entry of `MTLVertexDescriptor`'s `attributes`:
/// `MTLVertexAttributeDescriptor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    /// The `[[attribute(n)]]` the vertex function declares.
    pub index: u32,
    pub format: VertexFormat,
    /// `offset`, in bytes from the start of the buffer layout's element.
    pub offset: u32,
    /// `bufferIndex`: which vertex buffer the attribute is fetched from.
    pub buffer: u32,
}

impl VertexAttribute {
    /// The attribute `index` of `format` at `offset` of buffer `buffer`.
    pub const fn new(index: u32, format: VertexFormat, offset: u32, buffer: u32) -> Self {
        Self {
            index,
            format,
            offset,
            buffer,
        }
    }

    /// The words a case's input fingerprint covers.
    fn words(&self) -> Vec<u8> {
        let mut bytes = self.index.to_le_bytes().to_vec();
        bytes.extend(self.format.as_raw().to_le_bytes());
        bytes.extend(self.offset.to_le_bytes());
        bytes.extend(self.buffer.to_le_bytes());
        bytes
    }
}

/// What a vertex buffer layout's `stride` says: a number of bytes, or Metal's sentinel that moves
/// the stride off the descriptor and onto whoever binds the buffer.
///
/// An enum and not a wider integer. `MTLBufferLayoutStrideDynamic` is `NSUIntegerMax`, so holding
/// it in the field would mean widening `stride` to `u64` — and the field is in every render case's
/// input fingerprint, so eight bytes where there were four moves the fingerprint of every one of
/// them and reads every committed recording as stale. The sentinel is a different *request* rather
/// than a larger number, so it gets its own variant, and this type's own `words` keeps the plain
/// one's four bytes exactly as they were.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexStride {
    /// `stride` bytes between elements.
    Bytes(u32),
    /// `MTLBufferLayoutStrideDynamic`: the descriptor states no stride, and each draw reads the
    /// buffer at the stride the command binding it gave
    /// (`setVertexBuffer:offset:attributeStride:atIndex:`). A buffer bound without a stride is
    /// read at 0, so every vertex fetches the same element.
    Dynamic,
}

impl VertexStride {
    /// The words a case's input fingerprint covers.
    ///
    /// [`VertexStride::Bytes`] is the four bytes the field always was, so every recording already
    /// committed fingerprints to exactly the bytes it did before a dynamic stride could be
    /// stated. [`VertexStride::Dynamic`] is its own word, because it is a different request to
    /// Metal and a recording of one must never read as a recording of the other.
    fn words(&self) -> Vec<u8> {
        match self {
            VertexStride::Bytes(stride) => stride.to_le_bytes().to_vec(),
            VertexStride::Dynamic => b"MTLBufferLayoutStrideDynamic".to_vec(),
        }
    }
}

/// One entry of `MTLVertexDescriptor`'s `layouts`: `MTLVertexBufferLayoutDescriptor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBufferLayout {
    /// Which vertex buffer the layout describes.
    pub index: u32,
    /// `stride`: the bytes between elements, or Metal's dynamic sentinel ([`VertexStride`]).
    pub stride: VertexStride,
    /// `stepFunction`.
    pub step: VertexStepFunction,
    /// `stepRate`.
    pub rate: u32,
}

impl VertexBufferLayout {
    /// Buffer `index` of `stride` bytes, stepped once per vertex.
    pub const fn per_vertex(index: u32, stride: u32) -> Self {
        Self {
            index,
            stride: VertexStride::Bytes(stride),
            step: VertexStepFunction::PerVertex,
            rate: 1,
        }
    }

    /// Buffer `index` of `stride` bytes, fetched from the same element for every vertex: Metal's
    /// constant step, whose rate is 0.
    pub const fn constant(index: u32, stride: u32) -> Self {
        Self {
            index,
            stride: VertexStride::Bytes(stride),
            step: VertexStepFunction::Constant,
            rate: 0,
        }
    }

    /// Buffer `index` under `MTLBufferLayoutStrideDynamic`, stepped once per vertex: the one
    /// layout a command's `setVertexBuffer:offset:attributeStride:atIndex:` is for.
    pub const fn dynamic_stride(index: u32) -> Self {
        Self {
            index,
            stride: VertexStride::Dynamic,
            step: VertexStepFunction::PerVertex,
            rate: 1,
        }
    }

    /// The words a case's input fingerprint covers.
    fn words(&self) -> Vec<u8> {
        let mut bytes = self.index.to_le_bytes().to_vec();
        bytes.extend(self.stride.words());
        bytes.extend(self.step.as_raw().to_le_bytes());
        bytes.extend(self.rate.to_le_bytes());
        bytes
    }
}

/// A pipeline's `vertexDescriptor`: how the fixed-function stage fetches each attribute the vertex
/// function declares.
///
/// Borrowed rather than owned, so a case states one in a `const` beside its other tables and the
/// spec stays [`Copy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexLayout<'a> {
    pub attributes: &'a [VertexAttribute],
    pub layouts: &'a [VertexBufferLayout],
}

impl<'a> VertexLayout<'a> {
    pub const fn new(attributes: &'a [VertexAttribute], layouts: &'a [VertexBufferLayout]) -> Self {
        Self {
            attributes,
            layouts,
        }
    }

    /// The words a case's input fingerprint covers: every attribute and every layout, in the order
    /// the case states them, since that order is the case's own statement.
    fn words(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for attribute in self.attributes {
            bytes.extend(attribute.words());
        }
        for layout in self.layouts {
            bytes.extend(layout.words());
        }
        bytes
    }
}

/// The tessellation fields of `MTLRenderPipelineDescriptor`, which a pipeline whose vertex stage is
/// a post-tessellation vertex function states: what the synthesized control stage does with a
/// patch's factors, and how the tessellator places the points it generates from them.
///
/// Every field is Metal's own, and so is every default: `maxTessellationFactor` 16, `pow2`
/// partitioning, `half` factors, the constant factor step, clockwise output and no control-point
/// index type. The struct carries the defaults rather than `Option`s so a case states the one axis
/// it sweeps and says nothing about the rest, and so a field this suite forgets to forward is a
/// difference in an answer rather than an absence nobody looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TessellationState {
    /// `maxTessellationFactor`: the ceiling every edge and inside factor is clamped to.
    pub max_factor: u32,
    /// `tessellationPartitionMode`.
    pub partition: TessellationPartitionMode,
    /// `tessellationFactorFormat`.
    pub factor_format: TessellationFactorFormat,
    /// `tessellationFactorStepFunction`: which patch's and which instance's factors a patch reads.
    pub factor_step: TessellationFactorStepFunction,
    /// `tessellationOutputWindingOrder`.
    pub winding: Winding,
    /// `tessellationControlPointIndexType`, which a `drawIndexedPatches:…` draw reads its
    /// control-point indices as.
    pub control_point_index_type: TessellationControlPointIndexType,
    /// `tessellationFactorScaleEnabled`.
    pub factor_scale_enabled: bool,
}

impl Default for TessellationState {
    fn default() -> Self {
        Self {
            max_factor: 16,
            partition: TessellationPartitionMode::Pow2,
            factor_format: TessellationFactorFormat::Half,
            factor_step: TessellationFactorStepFunction::Constant,
            winding: Winding::Clockwise,
            control_point_index_type: TessellationControlPointIndexType::None,
            factor_scale_enabled: false,
        }
    }
}

impl TessellationState {
    /// Metal's own defaults, every field as a descriptor that states none of them answers.
    pub fn new() -> Self {
        Self::default()
    }

    /// The state under `partition`.
    #[must_use]
    pub const fn partitioned(mut self, partition: TessellationPartitionMode) -> Self {
        self.partition = partition;
        self
    }

    /// The state whose factors step by `step`.
    #[must_use]
    pub const fn stepping(mut self, step: TessellationFactorStepFunction) -> Self {
        self.factor_step = step;
        self
    }

    /// The state whose ceiling is `max_factor`.
    #[must_use]
    pub const fn clamped_to(mut self, max_factor: u32) -> Self {
        self.max_factor = max_factor;
        self
    }

    /// The state whose control-point indices are read as `index_type`.
    #[must_use]
    pub const fn indexed_by(mut self, index_type: TessellationControlPointIndexType) -> Self {
        self.control_point_index_type = index_type;
        self
    }

    /// The state whose tessellator winds its output `winding`.
    #[must_use]
    pub const fn wound(mut self, winding: Winding) -> Self {
        self.winding = winding;
        self
    }

    /// The state with `tessellationFactorScaleEnabled`, whose factors the encoder's
    /// [`RenderStep::TessellationFactorScale`] multiplies.
    #[must_use]
    pub const fn scaled(mut self) -> Self {
        self.factor_scale_enabled = true;
        self
    }

    /// The words a case's input fingerprint covers: every field, so any one of them moving moves
    /// the case's key.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = self.max_factor.to_le_bytes().to_vec();
        bytes.extend(self.partition.as_raw().to_le_bytes());
        bytes.extend(self.factor_format.as_raw().to_le_bytes());
        bytes.extend(self.factor_step.as_raw().to_le_bytes());
        bytes.extend(self.winding.as_raw().to_le_bytes());
        bytes.extend(self.control_point_index_type.as_raw().to_le_bytes());
        bytes.push(u8::from(self.factor_scale_enabled));
        bytes
    }
}

/// A vertex-and-fragment render pipeline a case makes:
/// `newRenderPipelineStateWithDescriptor:error:`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderPipelineSpec<'a> {
    pub vertex: StageFunction<'a>,
    /// The fragment stage, or `None` for a pipeline that rasterizes without one.
    pub fragment: Option<StageFunction<'a>>,
    /// The color attachments by index; `None` at an index of `MTLPixelFormatInvalid`, which is how
    /// a pipeline that writes attachment 1 alone is stated.
    pub colors: &'a [Option<ColorState>],
    /// `depthAttachmentPixelFormat`; `None` is `MTLPixelFormatInvalid`, a pipeline without one.
    pub depth_format: Option<PixelFormat>,
    /// `stencilAttachmentPixelFormat`; `None` is `MTLPixelFormatInvalid`.
    pub stencil_format: Option<PixelFormat>,
    /// `rasterSampleCount`.
    pub samples: u32,
    /// `vertexDescriptor`, where the vertex function takes a stage input the fixed-function stage
    /// fetches; `None` for a function that reads its buffers itself.
    pub vertex_layout: Option<VertexLayout<'a>>,
    /// `rasterizationEnabled`. A `vertex void` function has no position to rasterize, so its
    /// pipeline must disable it and must carry no fragment stage.
    pub rasterization: bool,
    /// `label`, which the made state answers back as its own `label`; `None` is Metal's nil.
    pub label: Option<&'a str>,
    /// `supportIndirectCommandBuffers`: an indirect command buffer's render commands may set the
    /// state, which the made state answers back.
    pub support_indirect_command_buffers: bool,
    /// The tessellation fields, where the pipeline's vertex stage is a post-tessellation vertex
    /// function; `None` leaves every one of them at Metal's default, which is what a pipeline of an
    /// ordinary vertex function states.
    pub tessellation: Option<TessellationState>,
    /// `alphaToCoverageEnabled`: the fragment's alpha at attachment 0 narrows the coverage the
    /// rasterizer gave the pixel, to `floor(alpha * rasterSampleCount)` or `ceil(...)` of its
    /// samples on this M3 Max, by the pixel's place in a 2x2 ordered dither (at one sample, one
    /// above an alpha of 1/2). Metal reads the alpha **before** the attachment's write mask, and
    /// ANDs the result with a sample mask the fragment writes; a first output with no alpha
    /// component leaves the coverage as rasterized. [`super::cases::alpha_coverage_pairs`] is
    /// where each of those is measured.
    pub alpha_to_coverage: bool,
    /// `alphaToOneEnabled`: the fragment's alpha becomes 1 before the blend reads it and before it
    /// is stored, which the attachment's write mask can still stop from being stored.
    pub alpha_to_one: bool,
    /// `inputPrimitiveTopology`. Metal's default is `Unspecified`, and a pipeline that states a
    /// class is only told from one that does not where its **vertex function writes
    /// `[[point_size]]`**: Metal refuses such a function under `Line` and `Triangle` and accepts it
    /// under `Point` and `Unspecified` ([`super::cases::topology_classes`]). Nothing else this
    /// suite has measured depends on the class, the drawn primitive type included.
    pub input_primitive_topology: PrimitiveTopologyClass,
    /// The descriptor's private fixed-function state ([`PrivateState`]).
    pub private: PrivateState,
    /// Whether the Metal side writes the descriptor's arrays by `setObject:atIndexedSubscript:`
    /// ([`RenderPipelineSpec::assigning_arrays`]). The runtime's descriptor is a struct a caller
    /// fills, so this moves only Metal's leg: both ways must make one pipeline.
    pub assigned_arrays: bool,
    /// `maxVertexAmplificationCount`: 1 is Metal's default.
    pub amplification: u32,
    /// `vertexLinkedFunctions` with `maxVertexCallStackDepth`, and `fragmentLinkedFunctions` with
    /// `maxFragmentCallStackDepth`; `None` leaves a stage's two at Metal's defaults.
    pub linked: [Option<StageLinked<'a>>; 2],
}

/// The visible functions of a stage's own library that its pipeline links, and how deep the stage's
/// calls go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageLinked<'a> {
    pub functions: &'a [&'a str],
    pub depth: u32,
}

/// The private fixed-function state of `MTLRenderPipelineDescriptor` OpenGL on Metal sets: Apple
/// SPI, each `None` or `false` where the descriptor is left at its default and the setter is never
/// sent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrivateState {
    /// `setSampleMask:`.
    pub sample_mask: Option<u64>,
    /// `setSampleCoverage:` of the `f32` of these bits.
    pub sample_coverage: Option<u32>,
    /// `setSampleCoverageInvert:`.
    pub sample_coverage_invert: bool,
    /// `setAlphaTestEnabled:` with `setAlphaTestFunction:` of this raw `MTLCompareFunction`. The
    /// reference is the encoder's ([`RenderStep::AlphaTestReference`]).
    pub alpha_test: Option<u64>,
    /// `setLogicOperationEnabled:` with `setLogicOperation:` of this raw operation.
    pub logic_operation: Option<u64>,
    /// `setOpenGLModeEnabled:`.
    pub open_gl_mode: bool,
    /// `setDepthStencilWriteDisabled:`.
    pub depth_stencil_write_disabled: bool,
    /// `setClipDistanceEnableMask:`.
    pub clip_distance_enable_mask: Option<u8>,
    /// `setPointCoordLowerLeft:`.
    pub point_coord_lower_left: bool,
    /// `setPointSizeOutputVS:`.
    pub point_size_output_vs: bool,
    /// `setTwoSideEnabled:`.
    pub two_side: bool,
    /// `setFragmentDepthCompareClampMask:`.
    pub fragment_depth_compare_clamp_mask: Option<u32>,
}

impl PrivateState {
    /// The descriptor's defaults.
    pub const NONE: Self = Self {
        sample_mask: None,
        sample_coverage: None,
        sample_coverage_invert: false,
        alpha_test: None,
        logic_operation: None,
        open_gl_mode: false,
        depth_stencil_write_disabled: false,
        clip_distance_enable_mask: None,
        point_coord_lower_left: false,
        point_size_output_vs: false,
        two_side: false,
        fragment_depth_compare_clamp_mask: None,
    };

    /// The words a case's input fingerprint covers: the name of each setter sent, and its value.
    fn words(&self) -> Vec<u8> {
        let Self {
            sample_mask,
            sample_coverage,
            sample_coverage_invert,
            alpha_test,
            logic_operation,
            open_gl_mode,
            depth_stencil_write_disabled,
            clip_distance_enable_mask,
            point_coord_lower_left,
            point_size_output_vs,
            two_side,
            fragment_depth_compare_clamp_mask,
        } = *self;
        let set = |flag: bool| flag.then_some(1);
        let mut bytes = Vec::new();
        for (name, value) in [
            ("setSampleMask:", sample_mask),
            ("setAlphaTestFunction:", alpha_test),
            ("setLogicOperation:", logic_operation),
            ("setOpenGLModeEnabled:", set(open_gl_mode)),
            ("setSampleCoverage:", sample_coverage.map(u64::from)),
            ("setSampleCoverageInvert:", set(sample_coverage_invert)),
            (
                "setDepthStencilWriteDisabled:",
                set(depth_stencil_write_disabled),
            ),
            (
                "setClipDistanceEnableMask:",
                clip_distance_enable_mask.map(u64::from),
            ),
            ("setPointCoordLowerLeft:", set(point_coord_lower_left)),
            ("setPointSizeOutputVS:", set(point_size_output_vs)),
            ("setTwoSideEnabled:", set(two_side)),
            (
                "setFragmentDepthCompareClampMask:",
                fragment_depth_compare_clamp_mask.map(u64::from),
            ),
        ] {
            if let Some(value) = value {
                bytes.extend(name.as_bytes());
                bytes.extend(value.to_le_bytes());
            }
        }
        bytes
    }
}

impl<'a> RenderPipelineSpec<'a> {
    /// A single-sampled pipeline of `vertex` and `fragment`, both of the library the call names,
    /// over `colors`.
    pub const fn new(vertex: &'a str, fragment: &'a str, colors: &'a [Option<ColorState>]) -> Self {
        Self::of(
            StageFunction::named(vertex),
            Some(StageFunction::named(fragment)),
            colors,
        )
    }

    /// A single-sampled pipeline of stages that may each name their own library, and whose fragment
    /// stage may be absent.
    pub const fn of(
        vertex: StageFunction<'a>,
        fragment: Option<StageFunction<'a>>,
        colors: &'a [Option<ColorState>],
    ) -> Self {
        Self {
            vertex,
            fragment,
            colors,
            depth_format: None,
            stencil_format: None,
            samples: 1,
            vertex_layout: None,
            rasterization: true,
            label: None,
            support_indirect_command_buffers: false,
            tessellation: None,
            alpha_to_coverage: false,
            alpha_to_one: false,
            input_primitive_topology: PrimitiveTopologyClass::Unspecified,
            private: PrivateState::NONE,
            assigned_arrays: false,
            amplification: 1,
            linked: [None; 2],
        }
    }

    /// The pipeline whose colour attachments and vertex descriptor are made as objects of their
    /// own and assigned: `colorAttachments[i] = attachment`, `attributes[i] = attribute` and
    /// `layouts[i] = layout`.
    ///
    /// Metal's headers say an assignment copies its object and that nil puts the entry back to its
    /// defaults, so every entry is first given another value, then nil, then its object, which is
    /// changed after it is assigned; an entry the spec leaves unattached stops at nil. The vertex
    /// descriptor is given entries the function does not read and `reset` before any of its own.
    #[must_use]
    pub const fn assigning_arrays(mut self) -> Self {
        self.assigned_arrays = true;
        self
    }

    /// The pipeline whose vertex and fragment stages link these functions.
    #[must_use]
    pub const fn linking(mut self, vertex: StageLinked<'a>, fragment: StageLinked<'a>) -> Self {
        self.linked = [Some(vertex), Some(fragment)];
        self
    }

    /// The pipeline whose descriptor holds the private state `private`.
    #[must_use]
    pub const fn with_private(mut self, private: PrivateState) -> Self {
        self.private = private;
        self
    }

    /// The pipeline whose descriptor carries `label`, which the made state answers back.
    #[must_use]
    pub const fn labelled(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    /// The pipeline whose descriptor sets `supportIndirectCommandBuffers`.
    #[must_use]
    pub const fn for_indirect_commands(mut self) -> Self {
        self.support_indirect_command_buffers = true;
        self
    }

    /// The pipeline of a `vertex void` function that writes its answer through a buffer: its stage
    /// input fetched under `layout`, rasterization disabled and no fragment stage, which is the
    /// one shape Metal accepts for such a function.
    #[must_use]
    pub const fn converting(vertex: StageFunction<'a>, layout: VertexLayout<'a>) -> Self {
        let mut spec = Self::of(vertex, None, &[]);
        spec.vertex_layout = Some(layout);
        spec.rasterization = false;
        spec
    }

    /// The pipeline of a `vertex void` **post-tessellation** vertex function that writes its answer
    /// through a buffer: [`RenderPipelineSpec::converting`] with the tessellation fields `state`
    /// names, which is the shape a patch draw of such a function needs.
    #[must_use]
    pub const fn tessellating(
        vertex: StageFunction<'a>,
        layout: VertexLayout<'a>,
        state: TessellationState,
    ) -> Self {
        let mut spec = Self::converting(vertex, layout);
        spec.tessellation = Some(state);
        spec
    }

    /// The pipeline at `samples` samples.
    #[must_use]
    pub const fn multisampled(mut self, samples: u32) -> Self {
        self.samples = samples;
        self
    }

    /// The pipeline with `alphaToCoverageEnabled`.
    #[must_use]
    pub const fn covering_by_alpha(mut self) -> Self {
        self.alpha_to_coverage = true;
        self
    }

    /// The pipeline with `alphaToOneEnabled`.
    #[must_use]
    pub const fn alpha_to_one(mut self) -> Self {
        self.alpha_to_one = true;
        self
    }

    /// The pipeline whose `inputPrimitiveTopology` is `class`.
    #[must_use]
    pub const fn topology_class(mut self, class: PrimitiveTopologyClass) -> Self {
        self.input_primitive_topology = class;
        self
    }

    /// The pipeline whose depth and stencil attachment formats are `depth` and `stencil`. A
    /// pipeline that tests or writes either must name its format, as Metal's descriptor must.
    #[must_use]
    pub const fn depth_stencil(
        mut self,
        depth: Option<PixelFormat>,
        stencil: Option<PixelFormat>,
    ) -> Self {
        self.depth_format = depth;
        self.stencil_format = stencil;
        self
    }

    /// The words a case's input fingerprint covers: the functions, every attachment, the depth and
    /// stencil formats where the pipeline names them, the sample count, and the label and the
    /// indirect-command support where it states them.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = self.vertex.words();
        match &self.fragment {
            Some(fragment) => bytes.extend(fragment.words()),
            None => bytes.push(0xff),
        }
        for color in self.colors {
            match color {
                Some(state) => bytes.extend(state.words()),
                None => bytes.push(0xff),
            }
        }
        for format in [self.depth_format, self.stencil_format]
            .into_iter()
            .flatten()
        {
            bytes.extend(format.as_raw().to_le_bytes());
        }
        bytes.extend(self.samples.to_le_bytes());
        // Appended, and only where the pipeline states them, so a pipeline that names neither
        // fingerprints to the bytes it always has and every recording already committed still
        // reads.
        if !self.rasterization {
            bytes.push(0xfe);
        }
        if let Some(layout) = &self.vertex_layout {
            bytes.extend(layout.words());
        }
        if let Some(label) = self.label {
            bytes.push(0xfd);
            bytes.extend(label.as_bytes());
        }
        if self.support_indirect_command_buffers {
            bytes.push(0xfc);
        }
        if let Some(state) = &self.tessellation {
            bytes.push(0xfb);
            bytes.extend(state.words());
        }
        // Appended, and each only where the pipeline moves it away from Metal's own default, for
        // the reason the fields above are: a pipeline that states none of the three fingerprints to
        // the bytes it always had, so every recording already committed still reads. A field that
        // IS stated must reach the key, or a recording taken without it would read as fresh for a
        // case that now sets it, which is worse than the field being missing -- so each has its
        // own marker byte and none of the three can collide with another.
        if self.alpha_to_coverage {
            bytes.push(0xfa);
        }
        if self.alpha_to_one {
            bytes.push(0xf9);
        }
        if self.input_primitive_topology != PrimitiveTopologyClass::Unspecified {
            bytes.push(0xf8);
            bytes.extend(self.input_primitive_topology.as_raw().to_le_bytes());
        }
        if self.private != PrivateState::NONE {
            bytes.push(0xf7);
            bytes.extend(self.private.words());
        }
        if self.assigned_arrays {
            bytes.push(0xf6);
        }
        if self.amplification != 1 {
            bytes.push(0xf5);
            bytes.extend(self.amplification.to_le_bytes());
        }
        for (marker, linked) in [0xf4, 0xf3].into_iter().zip(self.linked) {
            let Some(linked) = linked else { continue };
            bytes.push(marker);
            bytes.extend(linked.depth.to_le_bytes());
            for name in linked.functions {
                bytes.extend(name.as_bytes());
                bytes.push(0);
            }
        }
        bytes
    }
}

/// A mesh render pipeline a case describes in [`RenderPipelineSpec`]'s terms, for a state
/// [`crate::case::MeshFunctions`] cannot state: its functions may come from several libraries, each
/// under constants of its own, and its attachments are of any format. Every other field is Metal's
/// default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshPipelineSpec<'a> {
    pub object: Option<StageFunction<'a>>,
    pub mesh: StageFunction<'a>,
    pub fragment: Option<StageFunction<'a>>,
    /// The color attachments by index.
    pub colors: &'a [ColorState],
    /// `maxVertexAmplificationCount`, 1 by default.
    pub max_amplification: u32,
    /// `isRasterizationEnabled`: false for functions whose answer is what they write.
    pub rasterization: bool,
    /// `supportIndirectCommandBuffers`.
    pub indirect_commands: bool,
    /// `rasterSampleCount`.
    pub samples: u32,
    /// `depthAttachmentPixelFormat`, where the state has one.
    pub depth_format: Option<PixelFormat>,
    /// `stencilAttachmentPixelFormat`, where it has one.
    pub stencil_format: Option<PixelFormat>,
}

impl<'a> MeshPipelineSpec<'a> {
    /// The pipeline of `mesh` and `fragment` over `colors`.
    pub const fn new(
        mesh: StageFunction<'a>,
        fragment: StageFunction<'a>,
        colors: &'a [ColorState],
    ) -> Self {
        Self {
            object: None,
            mesh,
            fragment: Some(fragment),
            colors,
            max_amplification: 1,
            rasterization: true,
            indirect_commands: false,
            samples: 1,
            depth_format: None,
            stencil_format: None,
        }
    }

    /// The pipeline of `mesh` alone, whose draws rasterize nothing.
    pub const fn writing(mesh: StageFunction<'a>) -> Self {
        Self {
            object: None,
            mesh,
            fragment: None,
            colors: &[],
            max_amplification: 1,
            rasterization: false,
            indirect_commands: false,
            samples: 1,
            depth_format: None,
            stencil_format: None,
        }
    }

    /// The pipeline whose state a command of an indirect command buffer may draw with.
    #[must_use]
    pub const fn for_indirect_commands(mut self) -> Self {
        self.indirect_commands = true;
        self
    }

    /// The pipeline with the object function `object`.
    #[must_use]
    pub const fn launched_by(mut self, object: StageFunction<'a>) -> Self {
        self.object = Some(object);
        self
    }

    /// The pipeline of `samples` samples over the depth and stencil attachments of these formats.
    #[must_use]
    pub const fn over(
        mut self,
        samples: u32,
        depth: Option<PixelFormat>,
        stencil: Option<PixelFormat>,
    ) -> Self {
        self.samples = samples;
        self.depth_format = depth;
        self.stencil_format = stencil;
        self
    }

    /// The pipeline whose draws amplify by up to `count`.
    #[must_use]
    pub const fn amplified(mut self, count: u32) -> Self {
        self.max_amplification = count;
        self
    }

    /// The pipeline's functions, in the order of their stages.
    pub fn stages(&self) -> impl Iterator<Item = StageFunction<'a>> {
        [self.object, Some(self.mesh), self.fragment]
            .into_iter()
            .flatten()
    }

    /// The words a case's input fingerprint covers.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for stage in [self.object, Some(self.mesh), self.fragment] {
            match stage {
                Some(stage) => bytes.extend(stage.words()),
                None => bytes.push(0xff),
            }
        }
        for color in self.colors {
            bytes.extend(color.words());
        }
        bytes.extend(self.max_amplification.to_le_bytes());
        // A pipeline of the defaults keeps the words its recordings hold.
        if !self.rasterization || self.indirect_commands {
            bytes.push(u8::from(self.rasterization) | u8::from(self.indirect_commands) << 1);
        }
        if self.samples != 1 || self.depth_format.is_some() || self.stencil_format.is_some() {
            bytes.extend(b"rasterSampleCount");
            bytes.extend(self.samples.to_le_bytes());
            for format in [self.depth_format, self.stencil_format] {
                bytes.extend(format.map_or(0, PixelFormat::as_raw).to_le_bytes());
            }
        }
        bytes
    }
}

/// The depth attachment of a render pass: `MTLRenderPassDepthAttachmentDescriptor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassDepth {
    pub texture: Handle,
    pub load: LoadAction,
    pub store: StoreAction,
    /// `clearDepth`, as `f64`, since Metal's is a double.
    pub clear: f64,
    /// `resolveTexture`.
    pub resolve: Option<Handle>,
    /// `depthResolveFilter`.
    pub filter: MultisampleDepthResolveFilter,
    /// `storeActionOptions`: Metal's default is none, and
    /// `MTLStoreActionOptionCustomSamplePositions` is the one option it defines.
    pub options: StoreActionOptions,
    /// Where in its texture the attachment renders, and where it resolves
    /// ([`AttachmentPlace`]): [`AttachmentPlace::BASE`], the first level of the first slice, is
    /// Metal's own default and what every family that states no place carries.
    pub place: AttachmentPlace,
}

impl PassDepth {
    /// `texture` cleared to `clear` and stored.
    pub const fn cleared(texture: Handle, clear: f64) -> Self {
        Self {
            texture,
            load: LoadAction::Clear,
            store: StoreAction::Store,
            clear,
            resolve: None,
            filter: MultisampleDepthResolveFilter::Sample0,
            options: StoreActionOptions::NONE,
            place: AttachmentPlace::BASE,
        }
    }

    /// The attachment with `storeAction` set to `store`.
    #[must_use]
    pub const fn stored(mut self, store: StoreAction) -> Self {
        self.store = store;
        self
    }

    /// The attachment resolved into `resolve` through `filter`, stored and resolved.
    #[must_use]
    pub const fn resolving(
        mut self,
        resolve: Handle,
        filter: MultisampleDepthResolveFilter,
    ) -> Self {
        self.resolve = Some(resolve);
        self.filter = filter;
        self.store = StoreAction::StoreAndMultisampleResolve;
        self
    }

    /// The attachment with `storeActionOptions` set to `options`.
    #[must_use]
    pub const fn with_options(mut self, options: StoreActionOptions) -> Self {
        self.options = options;
        self
    }

    /// The attachment at `place` of its texture ([`AttachmentPlace`]).
    #[must_use]
    pub const fn placed(mut self, place: AttachmentPlace) -> Self {
        self.place = place;
        self
    }

    /// The words a case's input fingerprint covers. Nothing of a handle is fingerprinted: a
    /// side's handle numbers are its own.
    ///
    /// The store-action options are written **only where they are not Metal's default**, so an
    /// attachment that states none fingerprints to the bytes it always has.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = vec![u8::from(self.resolve.is_some())];
        bytes.extend(self.load.raw().to_le_bytes());
        bytes.extend(self.store.raw().to_le_bytes());
        bytes.extend(self.clear.to_bits().to_le_bytes());
        bytes.extend(self.filter.raw().to_le_bytes());
        if self.options != StoreActionOptions::NONE {
            bytes.extend(self.options.raw().to_le_bytes());
        }
        // Empty at Metal's own default, so an attachment that states no place fingerprints to the
        // bytes it always had ([`AttachmentPlace::words`]).
        bytes.extend(self.place.words());
        bytes
    }
}

/// The stencil attachment of a render pass: `MTLRenderPassStencilAttachmentDescriptor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassStencil {
    pub texture: Handle,
    pub load: LoadAction,
    pub store: StoreAction,
    /// `clearStencil`; Metal clears its low 8 bits.
    pub clear: u32,
    /// `resolveTexture`.
    pub resolve: Option<Handle>,
    /// `stencilResolveFilter`.
    pub filter: MultisampleStencilResolveFilter,
    /// `storeActionOptions`. **The stencil attachment is the one Metal checks**: its validation
    /// stops `CustomSamplePositions` here without positions, or under a store action that keeps no
    /// samples, where a color or a depth attachment's options change nothing.
    pub options: StoreActionOptions,
    /// Where in its texture the attachment renders, and where it resolves
    /// ([`AttachmentPlace`]): [`AttachmentPlace::BASE`], the first level of the first slice, is
    /// Metal's own default and what every family that states no place carries.
    pub place: AttachmentPlace,
}

impl PassStencil {
    /// `texture` cleared to `clear` and stored.
    pub const fn cleared(texture: Handle, clear: u32) -> Self {
        Self {
            texture,
            load: LoadAction::Clear,
            store: StoreAction::Store,
            clear,
            resolve: None,
            filter: MultisampleStencilResolveFilter::Sample0,
            options: StoreActionOptions::NONE,
            place: AttachmentPlace::BASE,
        }
    }

    /// The attachment with `storeAction` set to `store`.
    #[must_use]
    pub const fn stored(mut self, store: StoreAction) -> Self {
        self.store = store;
        self
    }

    /// The attachment resolved into `resolve` through `filter`, stored and resolved.
    #[must_use]
    pub const fn resolving(
        mut self,
        resolve: Handle,
        filter: MultisampleStencilResolveFilter,
    ) -> Self {
        self.resolve = Some(resolve);
        self.filter = filter;
        self.store = StoreAction::StoreAndMultisampleResolve;
        self
    }

    /// The attachment with `storeActionOptions` set to `options`.
    #[must_use]
    pub const fn with_options(mut self, options: StoreActionOptions) -> Self {
        self.options = options;
        self
    }

    /// The attachment at `place` of its texture ([`AttachmentPlace`]).
    #[must_use]
    pub const fn placed(mut self, place: AttachmentPlace) -> Self {
        self.place = place;
        self
    }

    /// The words a case's input fingerprint covers; the options only where they are not Metal's
    /// default.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = vec![u8::from(self.resolve.is_some())];
        bytes.extend(self.load.raw().to_le_bytes());
        bytes.extend(self.store.raw().to_le_bytes());
        bytes.extend(self.clear.to_le_bytes());
        bytes.extend(self.filter.raw().to_le_bytes());
        if self.options != StoreActionOptions::NONE {
            bytes.extend(self.options.raw().to_le_bytes());
        }
        // Empty at Metal's own default, so an attachment that states no place fingerprints to the
        // bytes it always had ([`AttachmentPlace::words`]).
        bytes.extend(self.place.words());
        bytes
    }
}

/// One color attachment of a render pass: `MTLRenderPassColorAttachmentDescriptor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassColor {
    /// The texture the attachment renders into; `None` leaves the index unattached, which is how a
    /// pass that attaches color 1 alone is stated.
    pub texture: Option<Handle>,
    pub load: LoadAction,
    pub store: StoreAction,
    /// `clearColor`'s four channels, as `f64`, since Metal's clear color is a double and the
    /// double a case names is part of what the clear route rounds.
    pub clear: [f64; 4],
    /// `resolveTexture`: the single-sampled texture a resolving store action writes.
    pub resolve: Option<Handle>,
    /// `storeActionOptions`: Metal's default is none, and
    /// `MTLStoreActionOptionCustomSamplePositions` is the one option it defines.
    pub options: StoreActionOptions,
    /// Where in its texture the attachment renders, and where it resolves
    /// ([`AttachmentPlace`]): [`AttachmentPlace::BASE`], the first level of the first slice, is
    /// Metal's own default and what every family that states no place carries.
    pub place: AttachmentPlace,
}

impl PassColor {
    /// An attachment that is not there.
    pub const fn none() -> Self {
        Self {
            texture: None,
            load: LoadAction::DontCare,
            store: StoreAction::Store,
            clear: [0.0, 0.0, 0.0, 1.0],
            resolve: None,
            options: StoreActionOptions::NONE,
            place: AttachmentPlace::BASE,
        }
    }

    /// `texture` cleared to `clear` and stored.
    pub const fn cleared(texture: Handle, clear: [f64; 4]) -> Self {
        Self {
            texture: Some(texture),
            load: LoadAction::Clear,
            store: StoreAction::Store,
            clear,
            resolve: None,
            options: StoreActionOptions::NONE,
            place: AttachmentPlace::BASE,
        }
    }

    /// `texture` loaded and stored, the shape a blend draws over.
    pub const fn loaded(texture: Handle) -> Self {
        Self {
            texture: Some(texture),
            load: LoadAction::Load,
            store: StoreAction::Store,
            clear: [0.0, 0.0, 0.0, 1.0],
            resolve: None,
            options: StoreActionOptions::NONE,
            place: AttachmentPlace::BASE,
        }
    }

    /// `texture` whose texels the pass does not read and does not keep: the attachment a routes
    /// case draws into beside the one it is asking about.
    pub const fn discarded(texture: Handle) -> Self {
        Self {
            texture: Some(texture),
            load: LoadAction::DontCare,
            store: StoreAction::Store,
            clear: [0.0, 0.0, 0.0, 1.0],
            resolve: None,
            options: StoreActionOptions::NONE,
            place: AttachmentPlace::BASE,
        }
    }

    /// The attachment with `storeAction` set to `store`: a multisampled attachment a pass does
    /// not keep says `DontCare` here, since Metal stores no multisample texture a host reads.
    #[must_use]
    pub const fn stored(mut self, store: StoreAction) -> Self {
        self.store = store;
        self
    }

    /// The attachment with `resolve` as its resolve texture, stored and resolved.
    #[must_use]
    pub const fn resolving(mut self, resolve: Handle) -> Self {
        self.resolve = Some(resolve);
        self.store = StoreAction::StoreAndMultisampleResolve;
        self
    }

    /// The attachment with `storeActionOptions` set to `options`.
    #[must_use]
    pub const fn with_options(mut self, options: StoreActionOptions) -> Self {
        self.options = options;
        self
    }

    /// The attachment at `place` of its texture ([`AttachmentPlace`]).
    #[must_use]
    pub const fn placed(mut self, place: AttachmentPlace) -> Self {
        self.place = place;
        self
    }

    /// The words a case's input fingerprint covers: the actions and the clear color's bits, so a
    /// clear value that moves by one `f64` step is a change to the case's inputs. Nothing of a
    /// handle is fingerprinted: a side's handle numbers are its own.
    pub fn words(&self) -> Vec<u8> {
        let mut bytes = vec![
            u8::from(self.texture.is_some()),
            u8::from(self.resolve.is_some()),
        ];
        bytes.extend(self.load.raw().to_le_bytes());
        bytes.extend(self.store.raw().to_le_bytes());
        for channel in self.clear {
            bytes.extend(channel.to_bits().to_le_bytes());
        }
        // Only where they are not Metal's default, so an attachment that states none fingerprints
        // to the bytes it always has.
        if self.options != StoreActionOptions::NONE {
            bytes.extend(self.options.raw().to_le_bytes());
        }
        // Empty at Metal's own default, for the same reason ([`AttachmentPlace::words`]).
        bytes.extend(self.place.words());
        bytes
    }
}

/// One viewport: `MTLViewport`'s six numbers.
///
/// The depths are kept beside the rectangle because `znear` and `zfar` are part of the same Metal
/// call, and a case that sets a viewport without saying what it does to depth would be two
/// questions in one.
///
/// Two viewports are the same viewport when their six numbers hold the same bits, which is how the
/// input fingerprint reads them too ([`ViewportRect::words`]). Comparing the bits rather than the
/// numbers keeps the equality reflexive, so the type is honestly [`Eq`] despite holding `f64`s, and
/// it is what a case wants: a viewport edge one `f64` step away is a different viewport.
#[derive(Clone, Copy, Debug)]
pub struct ViewportRect {
    /// `originX` and `originY`, in pixels.
    pub origin: [f64; 2],
    /// `width` and `height`, in pixels; a negative extent mirrors the draw, as Metal's does.
    pub size: [f64; 2],
    /// `znear` and `zfar`.
    pub depth: [f64; 2],
}

impl PartialEq for ViewportRect {
    fn eq(&self, other: &Self) -> bool {
        self.words() == other.words()
    }
}

impl Eq for ViewportRect {}

impl ViewportRect {
    /// A viewport of `origin` and `size` over the whole depth range.
    pub const fn new(origin: [f64; 2], size: [f64; 2]) -> Self {
        Self {
            origin,
            size,
            depth: [0.0, 1.0],
        }
    }

    /// The words a case's input fingerprint covers: every number by its bits, so a viewport edge
    /// that moves by one `f64` step is a change to the case's inputs.
    pub fn words(&self) -> Vec<u8> {
        self.origin
            .iter()
            .chain(&self.size)
            .chain(&self.depth)
            .flat_map(|number| number.to_bits().to_le_bytes())
            .collect()
    }
}

/// `setBlendColor:green:blue:alpha:`'s four channels, which a `BlendColor` or `BlendAlpha` blend
/// factor reads.
///
/// Its own type for the same reason [`ViewportRect`] is: two blend colours are the same blend
/// colour when their four numbers hold the same bits, which is how the input fingerprint reads them
/// too ([`BlendColorChannels::words`]). Comparing the bits rather than the numbers keeps the
/// equality reflexive, so the type is honestly [`Eq`] despite holding `f32`s -- and [`RenderStep`]
/// keeps its `Eq` derive, which a bare `[f32; 4]` in a variant would have cost it.
#[derive(Clone, Copy, Debug)]
pub struct BlendColorChannels(pub [f32; 4]);

impl PartialEq for BlendColorChannels {
    fn eq(&self, other: &Self) -> bool {
        self.words() == other.words()
    }
}

impl Eq for BlendColorChannels {}

impl BlendColorChannels {
    /// The four channels, red first.
    pub const fn new(channels: [f32; 4]) -> Self {
        Self(channels)
    }

    /// The words a case's input fingerprint covers: every channel by its bits, so a blend colour
    /// that moves by one `f32` step is a change to the case's inputs.
    pub fn words(&self) -> Vec<u8> {
        self.0
            .iter()
            .flat_map(|channel| channel.to_bits().to_le_bytes())
            .collect()
    }
}

/// `MTLScissorRect`: the pixels of the target a draw may write, origin at the top left.
///
/// Four whole pixels, so the type is honestly [`Eq`] and the fingerprint reads exactly what the
/// case wrote ([`ScissorBox::words`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScissorBox {
    /// `x`, in pixels.
    pub x: u64,
    /// `y`, in pixels.
    pub y: u64,
    /// `width`, in pixels.
    pub width: u64,
    /// `height`, in pixels.
    pub height: u64,
}

impl ScissorBox {
    /// The rectangle of these four numbers.
    pub const fn new(x: u64, y: u64, width: u64, height: u64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Whether the rectangle reaches past a target of `size` texels, which is the one shape of
    /// `setScissorRect:` Metal's own validation calls a programming error.
    ///
    /// Decided from the case's own numbers, so a side reaches the answer without a device. The
    /// suite never hands Metal such a rectangle: what plain Metal's driver programs for one is
    /// unmeasured and it reaches the rasterizer's own clip, which is not a thing a committed case
    /// finds out by trying.
    pub fn past(&self, size: [u32; 2]) -> bool {
        self.x + self.width > u64::from(size[0]) || self.y + self.height > u64::from(size[1])
    }

    /// The words a case's input fingerprint covers.
    pub fn words(&self) -> Vec<u8> {
        [self.x, self.y, self.width, self.height]
            .iter()
            .flat_map(|number| number.to_le_bytes())
            .collect()
    }
}

/// `setDepthBias:slopeScale:clamp:`'s three numbers.
///
/// Its own type for the reason [`BlendColorChannels`] is: two biases are the same bias when their
/// three numbers hold the same bits, which is how the input fingerprint reads them too, so the
/// type is honestly [`Eq`] despite holding `f32`s and [`RenderStep`] keeps its `Eq` derive.
#[derive(Clone, Copy, Debug)]
pub struct DepthBiasValues {
    /// `depthBias`: the constant offset, in the depth format's own minimum resolvable difference.
    pub bias: f32,
    /// `slopeScale`: what the primitive's largest depth slope is multiplied by.
    pub slope_scale: f32,
    /// `clamp`: the bound the whole offset is held to, or 0 for no bound.
    pub clamp: f32,
}

impl PartialEq for DepthBiasValues {
    fn eq(&self, other: &Self) -> bool {
        self.words() == other.words()
    }
}

impl Eq for DepthBiasValues {}

impl DepthBiasValues {
    /// The bias of these three numbers.
    pub const fn new(bias: f32, slope_scale: f32, clamp: f32) -> Self {
        Self {
            bias,
            slope_scale,
            clamp,
        }
    }

    /// The words a case's input fingerprint covers: every number by its bits, so a bias one `f32`
    /// step away is a different input.
    pub fn words(&self) -> Vec<u8> {
        [self.bias, self.slope_scale, self.clamp]
            .iter()
            .flat_map(|number| number.to_bits().to_le_bytes())
            .collect()
    }
}

/// The `lodMinClamp` and `lodMaxClamp` a sampler binding carries at an encoder slot.
///
/// Its own type for the reason [`DepthBiasValues`] is: the pair compares by its bits, so a step
/// that carries one is honestly [`Eq`].
#[derive(Clone, Copy, Debug)]
pub struct LodClamp {
    pub min: f32,
    pub max: f32,
}

impl PartialEq for LodClamp {
    fn eq(&self, other: &Self) -> bool {
        self.words() == other.words()
    }
}

impl Eq for LodClamp {}

impl LodClamp {
    /// The clamps `min` to `max`.
    pub const fn new(min: f32, max: f32) -> Self {
        Self { min, max }
    }

    /// The words a case's input fingerprint covers, each by its bits.
    pub fn words(&self) -> Vec<u8> {
        [self.min, self.max]
            .iter()
            .flat_map(|number| number.to_bits().to_le_bytes())
            .collect()
    }
}

/// A resource a residency or a barrier step names: which pool the handle belongs to.
///
/// `useResource:usage:stages:` and `memoryBarrierWithResources:count:afterStages:beforeStages:`
/// take an `MTLResource`, which a buffer and a texture both are, and a handle alone cannot say
/// which pool it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepResource {
    Buffer(Handle),
    Texture(Handle),
    /// An indirect command buffer a function of the pass encodes.
    Commands(Handle),
}

impl StepResource {
    /// The word the fingerprint carries for the pool, so a buffer handle and a texture handle of
    /// the same number are two different inputs.
    pub fn word(&self) -> u8 {
        match self {
            StepResource::Buffer(_) => 0,
            StepResource::Texture(_) => 1,
            StepResource::Commands(_) => 2,
        }
    }
}

steps! {
/// One command a case encodes into a render pass, in the order it lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RenderStep {
    /// `setRenderPipelineState:`.
    Pipeline(value: Handle) => "setRenderPipelineState",
    /// `setDepthStencilState:` of a state from
    /// [`Side::depth_stencil_state`](crate::case::Side::depth_stencil_state).
    DepthStencilState(value: Handle) => "setDepthStencilState",
    /// `setStencilReferenceValue:`.
    StencilReference(value: u32) => "setStencilReferenceValue",
    /// `setVertexBuffer:offset:atIndex:`.
    VertexBuffer {
        buffer: Handle,
        offset: u64,
        index: u32,
    } => "setVertexBuffer",
    /// `setFragmentBuffer:offset:atIndex:`.
    FragmentBuffer {
        buffer: Handle,
        offset: u64,
        index: u32,
    } => "setFragmentBuffer",
    /// `setFragmentTexture:atIndex:`.
    FragmentTexture { texture: Handle, index: u32 } => "setFragmentTexture",
    /// `setFragmentSamplerState:atIndex:`.
    FragmentSampler { sampler: Handle, index: u32 } => "setFragmentSamplerState",
    /// `setVertexBytes:length:atIndex:`: a vertex binding whose bytes the call copies.
    ///
    /// A case uses this where the binding is a handful of bytes that change every draw — a point's
    /// two coordinates — because a buffer a draw would be hundreds of allocations saying the same
    /// thing, and because the inline binding is its own Metal path.
    VertexBytes { bytes: Vec<u8>, index: u32 } => "setVertexBytes",
    /// `setViewport:`.
    Viewport(value: ViewportRect) => "setViewport",
    /// `setBlendColor:green:blue:alpha:`, the four channels a `BlendColor` or `BlendAlpha` factor
    /// reads. An encoder call rather than a field of the pass, so a case states it where it makes
    /// it.
    BlendColor(value: BlendColorChannels) => "setBlendColor",
    /// `setVisibilityResultMode:offset:`. A pass that sets one needs a visibility-result buffer
    /// ([`RenderPass::counting_into`]); setting it without one is a refusal a case may be asking
    /// about.
    VisibilityResultMode {
        mode: VisibilityResultMode,
        offset: u64,
    } => "setVisibilityResultMode",
    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`, whose base instance
    /// is 0.
    Draw {
        primitive: PrimitiveType,
        first: u32,
        count: u32,
        instances: u32,
    } => "drawPrimitives",
    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:
    /// instanceCount:baseVertex:baseInstance:`.
    DrawIndexed {
        primitive: PrimitiveType,
        count: u32,
        index_type: IndexType,
        indices: Handle,
        offset: u64,
        instances: u32,
        base_vertex: i32,
        base_instance: u32,
    } => "drawIndexedPrimitives",
    /// `drawPrimitives:indirectBuffer:indirectBufferOffset:`, whose buffer holds the draw's four
    /// 32-bit arguments.
    DrawIndirect {
        primitive: PrimitiveType,
        arguments: Handle,
        offset: u64,
    } => "drawPrimitivesWithIndirectBuffer",
    /// `drawPrimitives:vertexStart:vertexCount:`, the form that names no instance count at all.
    ///
    /// Metal's shortest draw. It is a call of its own rather than [`RenderStep::Draw`] with one
    /// instance: the two selectors are two entry points of the driver, and a case that asks what
    /// the short form does may not ask it through the long one.
    DrawPlain {
        primitive: PrimitiveType,
        first: u32,
        count: u32,
    } => "drawPrimitivesPlain",
    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:`, which names the instances and
    /// leaves the base instance to Metal's own 0, where [`RenderStep::Draw`] passes it.
    DrawInstanced {
        primitive: PrimitiveType,
        first: u32,
        count: u32,
        instances: u32,
    } => "drawPrimitivesInstanced",
    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:`, the shortest
    /// indexed draw: no instance count, no base vertex and no base instance.
    DrawIndexedPlain {
        primitive: PrimitiveType,
        count: u32,
        index_type: IndexType,
        indices: Handle,
        offset: u64,
    } => "drawIndexedPrimitivesPlain",
    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:`,
    /// which names the instances and leaves the base vertex and base instance at Metal's 0.
    DrawIndexedInstanced {
        primitive: PrimitiveType,
        count: u32,
        index_type: IndexType,
        indices: Handle,
        offset: u64,
        instances: u32,
    } => "drawIndexedPrimitivesInstanced",
    /// `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:
    /// indirectBufferOffset:`, whose argument buffer holds the draw's five 32-bit arguments:
    /// `indexCount`, `instanceCount`, `indexStart`, `baseVertex` (signed) and `baseInstance`.
    DrawIndexedIndirect {
        primitive: PrimitiveType,
        index_type: IndexType,
        indices: Handle,
        /// `indexBufferOffset`: where the draw's indices start, which is the encoder's parameter
        /// rather than the argument buffer's.
        index_offset: u64,
        arguments: Handle,
        offset: u64,
    } => "drawIndexedPrimitivesWithIndirectBuffer",
    /// `useResource:usage:stages:` of a buffer, which is how a resource an **indirect** command's
    /// functions reach is made resident: a command's buffer bindings are addresses, so Metal
    /// tracks nothing for them and the pass must say what they are.
    UseBuffer {
        buffer: Handle,
        /// `MTLResourceUsageWrite` beside `MTLResourceUsageRead`.
        write: bool,
        /// The raw `MTLRenderStages` bits ([`crate::case::STAGE_VERTEX`] and the rest).
        stages: u64,
    } => "useResource",
    /// `executeCommandsInBuffer:withRange:` of `count` commands from `first`.
    ExecuteCommands {
        commands: Handle,
        first: u64,
        count: u64,
    } => "executeCommandsInBuffer",
    /// `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:` of the range `range` holds at
    /// `offset`, an `MTLIndirectCommandBufferExecutionRange`.
    ExecuteCommandsOfRange {
        commands: Handle,
        range: Handle,
        offset: u64,
    } => "executeCommandsInBufferWithIndirectBuffer",
    /// `setScissorRect:`.
    Scissor(value: ScissorBox) => "setScissorRect",
    /// `setScissorRects:count:`. A draw reads the rectangle its `[[viewport_array_index]]` names,
    /// and 0 from a vertex function that writes none, which is the fact a case with one such
    /// function can state.
    Scissors(value: Vec<ScissorBox>) => "setScissorRects",
    /// `setViewports:count:`, read as [`RenderStep::Scissors`] is.
    Viewports(value: Vec<ViewportRect>) => "setViewports",
    /// `setCullMode:`.
    Cull(value: CullMode) => "setCullMode",
    /// `setFrontFacingWinding:`.
    FrontFacing(value: Winding) => "setFrontFacingWinding",
    /// `setTriangleFillMode:`.
    FillMode(value: TriangleFillMode) => "setTriangleFillMode",
    /// `setDepthClipMode:`.
    DepthClip(value: DepthClipMode) => "setDepthClipMode",
    /// `setDepthBias:slopeScale:clamp:`.
    DepthBias(value: DepthBiasValues) => "setDepthBias",
    /// `setStencilFrontReferenceValue:backReferenceValue:`, the two faces' references apart,
    /// which [`RenderStep::StencilReference`] sets together.
    StencilReferences { front: u32, back: u32 } => "setStencilFrontReferenceValue",
    /// `setVertexBufferOffset:atIndex:`: the offset of whatever is bound at the index, with the
    /// binding itself left alone.
    VertexBufferOffset { offset: u64, index: u32 } => "setVertexBufferOffset",
    /// `setFragmentBufferOffset:atIndex:`.
    FragmentBufferOffset { offset: u64, index: u32 } => "setFragmentBufferOffset",
    /// `setFragmentBytes:length:atIndex:`: a fragment binding whose bytes the call copies.
    FragmentBytes { bytes: Vec<u8>, index: u32 } => "setFragmentBytes",
    /// `setVertexBuffers:offsets:withRange:`: each buffer and its offset, from `first`.
    VertexBuffers {
        buffers: Vec<(Handle, u64)>,
        first: u32,
    } => "setVertexBuffers",
    /// `setFragmentBuffers:offsets:withRange:`.
    FragmentBuffers {
        buffers: Vec<(Handle, u64)>,
        first: u32,
    } => "setFragmentBuffers",
    /// `setVertexTexture:atIndex:`.
    VertexTexture { texture: Handle, index: u32 } => "setVertexTexture",
    /// `setVertexTextures:withRange:`.
    VertexTextures { textures: Vec<Handle>, first: u32 } => "setVertexTextures",
    /// `setFragmentTextures:withRange:`.
    FragmentTextures { textures: Vec<Handle>, first: u32 } => "setFragmentTextures",
    /// `setVertexSamplerState:atIndex:`.
    VertexSampler { sampler: Handle, index: u32 } => "setVertexSamplerState",
    /// `setVertexSamplerStates:withRange:`.
    VertexSamplers { samplers: Vec<Handle>, first: u32 } => "setVertexSamplerStates",
    /// `setFragmentSamplerStates:withRange:`.
    FragmentSamplers { samplers: Vec<Handle>, first: u32 } => "setFragmentSamplerStates",
    /// `setVertexSamplerState:lodMinClamp:lodMaxClamp:atIndex:`.
    VertexSamplerClamped {
        sampler: Handle,
        clamp: LodClamp,
        index: u32,
    } => "setVertexSamplerStateWithLodClamps",
    /// `setFragmentSamplerState:lodMinClamp:lodMaxClamp:atIndex:`.
    FragmentSamplerClamped {
        sampler: Handle,
        clamp: LodClamp,
        index: u32,
    } => "setFragmentSamplerStateWithLodClamps",
    /// `setVertexSamplerStates:lodMinClamps:lodMaxClamps:withRange:`.
    VertexSamplersClamped {
        samplers: Vec<(Handle, LodClamp)>,
        first: u32,
    } => "setVertexSamplerStatesWithLodClamps",
    /// `setFragmentSamplerStates:lodMinClamps:lodMaxClamps:withRange:`.
    FragmentSamplersClamped {
        samplers: Vec<(Handle, LodClamp)>,
        first: u32,
    } => "setFragmentSamplerStatesWithLodClamps",
    /// `waitForFence:beforeStages:`.
    WaitForFence {
        fence: Handle,
        before: RenderStages,
    } => "waitForFence",
    /// `updateFence:afterStages:`.
    UpdateFence {
        fence: Handle,
        after: RenderStages,
    } => "updateFence",
    /// `memoryBarrierWithScope:afterStages:beforeStages:`.
    BarrierScope {
        scope: BarrierScope,
        after: RenderStages,
        before: RenderStages,
    } => "memoryBarrierWithScope",
    /// `memoryBarrierWithResources:count:afterStages:beforeStages:`.
    BarrierResources {
        resources: Vec<StepResource>,
        after: RenderStages,
        before: RenderStages,
    } => "memoryBarrierWithResources",
    /// `setFragmentTexture:atTextureIndex:samplerState:atSamplerIndex:`, private: a texture and a
    /// sampler bound by one call.
    FragmentTextureSampled {
        texture: Handle,
        texture_index: u32,
        sampler: Handle,
        sampler_index: u32,
    } => "setFragmentTexture:atTextureIndex:samplerState:atSamplerIndex:",
    /// `setDepthClipModeSPI:`, private.
    DepthClipPrivately(value: DepthClipMode) => "setDepthClipModeSPI",
    /// `setTileBuffer:offset:atIndex:`.
    TileBuffer {
        buffer: Handle,
        offset: u64,
        index: u32,
    } => "setTileBuffer",
    /// `setTileTexture:atIndex:`.
    TileTexture { texture: Handle, index: u32 } => "setTileTexture",
    /// `setTileVisibleFunctionTable:atBufferIndex:` of a table `state` makes for its tile stage,
    /// one entry a function of `names`, which it links of `library`.
    TileFunctionTable {
        state: Handle,
        library: Handle,
        names: Vec<String>,
        index: u32,
    } => "setTileVisibleFunctionTable",
    /// `setThreadgroupMemoryLength:offset:atIndex:`: where in the memory the pass gives each tile
    /// a `[[threadgroup(n)]]` argument of its tile and fragment functions lies.
    TileThreadgroupMemory {
        length: u32,
        offset: u32,
        index: u32,
    } => "setThreadgroupMemoryLength",
    /// `dispatchThreadsPerTile:` of the tile pipeline set last ([`RenderStep::Pipeline`]).
    DispatchThreadsPerTile(value: [u32; 3]) => "dispatchThreadsPerTile",
    /// `setVertexAmplificationCount:viewMappings:`: a mapping an amplification, its viewport and
    /// its render target slice added to those the vertex function chooses.
    VertexAmplification(value: Vec<[u32; 2]>) => "setVertexAmplificationCount",
    /// `useResource:usage:`, Metal's deprecated form, which names every render stage.
    UseResource {
        resource: StepResource,
        usage: ResourceUsage,
    } => "useResource",
    /// `useResource:usage:stages:`.
    UseResourceInStages {
        resource: StepResource,
        usage: ResourceUsage,
        stages: RenderStages,
    } => "useResourceWithStages",
    /// `useResources:count:usage:`, Metal's deprecated form.
    UseResources {
        resources: Vec<StepResource>,
        usage: ResourceUsage,
    } => "useResources",
    /// `useResources:count:usage:stages:`.
    UseResourcesInStages {
        resources: Vec<StepResource>,
        usage: ResourceUsage,
        stages: RenderStages,
    } => "useResourcesWithStages",
    /// `useHeap:`, Metal's deprecated form.
    UseHeap(value: Handle) => "useHeap",
    /// `useHeap:stages:`.
    UseHeapInStages { heap: Handle, stages: RenderStages } => "useHeapWithStages",
    /// `useHeaps:count:`, Metal's deprecated form.
    UseHeaps(value: Vec<Handle>) => "useHeaps",
    /// `useHeaps:count:stages:`.
    UseHeapsInStages {
        heaps: Vec<Handle>,
        stages: RenderStages,
    } => "useHeapsWithStages",
    /// `setTessellationFactorBuffer:offset:instanceStride:`, the buffer a patch draw of a
    /// tessellation pipeline reads its edge and inside factors from. `None` is Metal's nil.
    TessellationFactorBuffer {
        buffer: Option<Handle>,
        offset: u64,
        instance_stride: u64,
    } => "setTessellationFactorBuffer",
    /// `setTessellationFactorScale:`, which every factor of a pipeline with
    /// `tessellationFactorScaleEnabled` is multiplied by. An encoder that never makes the call
    /// holds no scale, which is its own shape: Metal culls every patch of such a draw.
    ///
    /// The scale is held as its `f32` bits, so a case can state one NaN payload rather than
    /// whichever `f32::NAN` is, and two steps compare and fingerprint by those bits.
    TessellationFactorScale { bits: u32 } => "setTessellationFactorScale",
    /// `drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:
    /// baseInstance:`: `count` patches of `control_points` control points from `first`, `instances`
    /// instances from `base_instance`, each patch's index taken from `patch_indices` where one is
    /// given and from its own position where it is nil.
    DrawPatches {
        control_points: u32,
        first: u32,
        count: u32,
        patch_indices: Option<Handle>,
        patch_index_offset: u64,
        instances: u32,
        base_instance: u32,
    } => "drawPatches",
    /// `drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:
    /// controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:`, which
    /// reads control point `k` of patch `p` at position `p · control_points + k` of the
    /// control-point index buffer, as the index type the pipeline states.
    DrawIndexedPatches {
        control_points: u32,
        first: u32,
        count: u32,
        patch_indices: Option<Handle>,
        patch_index_offset: u64,
        control_point_indices: Handle,
        control_point_index_offset: u64,
        instances: u32,
        base_instance: u32,
    } => "drawIndexedPatches",
    /// `drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:`,
    /// whose argument buffer holds the draw's four 32-bit arguments: the patches, the instances,
    /// the first patch and the first instance.
    DrawPatchesIndirect {
        control_points: u32,
        patch_indices: Option<Handle>,
        patch_index_offset: u64,
        arguments: Handle,
        offset: u64,
    } => "drawPatchesWithIndirectBuffer",
    /// `drawIndexedPatches:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:
    /// controlPointIndexBufferOffset:indirectBuffer:indirectBufferOffset:`, of the same four
    /// arguments.
    DrawIndexedPatchesIndirect {
        control_points: u32,
        patch_indices: Option<Handle>,
        patch_index_offset: u64,
        control_point_indices: Handle,
        control_point_index_offset: u64,
        arguments: Handle,
        offset: u64,
    } => "drawIndexedPatchesWithIndirectBuffer",
    /// `setColorStoreAction:atIndex:`, of an attachment whose action is `MTLStoreActionUnknown`.
    ColorStoreAction { action: StoreAction, index: u32 } => "setColorStoreAction",
    /// `setDepthStoreAction:`, likewise.
    DepthStoreAction(value: StoreAction) => "setDepthStoreAction",
    /// `setStencilStoreAction:`, likewise.
    StencilStoreAction(value: StoreAction) => "setStencilStoreAction",
    /// `setVertexBuffer:offset:attributeStride:atIndex:`: a vertex binding the draws after it read
    /// at `stride` through a layout of `MTLBufferLayoutStrideDynamic`.
    VertexBufferWithStride {
        buffer: Handle,
        offset: u64,
        stride: u64,
        index: u32,
    } => "setVertexBufferAttributeStride",
    /// `setVertexBytes:length:attributeStride:atIndex:`: inline vertex bytes the draws after it
    /// read at `stride` through a layout of `MTLBufferLayoutStrideDynamic`.
    VertexBytesWithStride {
        bytes: Vec<u8>,
        stride: u64,
        index: u32,
    } => "setVertexBytesAttributeStride",
    /// `setVertexBuffers:offsets:attributeStrides:withRange:`: each buffer with its offset and its
    /// stride, from `first`; a binding no dynamic layout reads takes `MTLAttributeStrideStatic`,
    /// as the header asks.
    VertexBuffersWithStrides {
        buffers: Vec<(Handle, u64, u64)>,
        first: u32,
    } => "setVertexBuffersAttributeStrides",
    /// `setVertexBufferOffset:attributeStride:atIndex:`: a new offset and a new stride for the
    /// buffer already bound at `index`.
    VertexBufferOffsetWithStride {
        offset: u64,
        stride: u64,
        index: u32,
    } => "setVertexBufferOffsetAttributeStride",
    /// `setColorAttachmentMap:` of a map that sends output `at` to `attachments[at]`, or of nil where
    /// there is none. The runtime has no such call: a map changes nothing for the pipelines it makes.
    ColorAttachmentMap { attachments: Vec<u8> } => "setColorAttachmentMap",
    /// `setLineWidth:`, Apple SPI: the width of the encoder's later lines, by its `f32` bits.
    LineWidth { bits: u32 } => "setLineWidth",
    /// `setProvokingVertexMode:`, Apple SPI: the vertex the flat inputs of the encoder's later draws
    /// are read from, 0 a primitive's first and 1 its last.
    ProvokingVertexMode(value: u64) => "setProvokingVertexMode",
    /// `setPrimitiveRestartEnabled:index:` with `YES`, Apple SPI: the index the encoder's later
    /// indexed strips restart at, and its lists in a pass of [`RenderPass::opengl_mode`].
    PrimitiveRestartIndex(value: u64) => "setPrimitiveRestartEnabledIndex",
    /// `setPrimitiveRestartEnabled:index:` with `NO` and this index, Apple SPI, in a pass of
    /// [`RenderPass::opengl_mode`], where the encoder's later draws then restart nowhere. In any
    /// other pass the answer is the device's, so no case sends it there.
    PrimitiveRestartOff(value: u64) => "setPrimitiveRestartDisabledIndex",
    /// `setPrimitiveRestartEnabled:`, Apple SPI: the all-ones index of either `BOOL`, but in a pass of
    /// [`RenderPass::opengl_mode`], where the encoder's later draws restart nowhere after a `NO`.
    PrimitiveRestart(value: bool) => "setPrimitiveRestartEnabled",
    /// `setAlphaTestReferenceValue:`, Apple SPI: what a state of [`PrivateState::alpha_test`]
    /// compares color 0's alpha with, by its `f32` bits.
    AlphaTestReference { bits: u32 } => "setAlphaTestReferenceValue",
    /// `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:` of a state of
    /// [`Side::mesh_pipeline`](crate::case::Side::mesh_pipeline) without an object function.
    DrawMeshThreadgroups { groups: [u32; 3], mesh: [u32; 3] } => "drawMeshThreadgroups",
    /// [`RenderStep::DrawMeshThreadgroups`] of a state with an object function: `groups` object
    /// threadgroups of `object` threads, which launch mesh threadgroups of `mesh`.
    DrawObjectThreadgroups {
        groups: [u32; 3],
        object: [u32; 3],
        mesh: [u32; 3],
    } => "drawMeshThreadgroupsWithObjects",
    /// `setObjectThreadgroupMemoryLength:atIndex:`: the bytes of a `[[threadgroup(n)]]` argument of
    /// the object function.
    ObjectThreadgroupMemory {
        length: u32,
        index: u32,
    } => "setObjectThreadgroupMemoryLength",
    /// `drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`.
    DrawObjectThreads {
        threads: [u32; 3],
        object: [u32; 3],
        mesh: [u32; 3],
    } => "drawMeshThreads",
    /// `drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:
    /// threadsPerMeshThreadgroup:`.
    DrawObjectThreadgroupsIndirect {
        buffer: Handle,
        offset: u64,
        object: [u32; 3],
        mesh: [u32; 3],
    } => "drawMeshThreadgroupsWithIndirectBuffer",
    /// `setObjectBytes:length:atIndex:`.
    ObjectBytes { bytes: Vec<u8>, index: u32 } => "setObjectBytes",
    /// `setMeshBytes:length:atIndex:`.
    MeshBytes { bytes: Vec<u8>, index: u32 } => "setMeshBytes",
    /// `setObjectBufferOffset:atIndex:`.
    ObjectBufferOffset { offset: u64, index: u32 } => "setObjectBufferOffset",
    /// `setMeshBufferOffset:atIndex:`.
    MeshBufferOffset { offset: u64, index: u32 } => "setMeshBufferOffset",
    /// `setObjectBuffer:offset:atIndex:`.
    ObjectBuffer {
        buffer: Handle,
        offset: u64,
        index: u32,
    } => "setObjectBuffer",
    /// `setMeshBuffer:offset:atIndex:`.
    MeshBuffer {
        buffer: Handle,
        offset: u64,
        index: u32,
    } => "setMeshBuffer",
    /// `setObjectTexture:atIndex:`.
    ObjectTexture { texture: Handle, index: u32 } => "setObjectTexture",
    /// `setMeshTexture:atIndex:`.
    MeshTexture { texture: Handle, index: u32 } => "setMeshTexture",
}
}

impl RenderStep {
    /// The fullscreen triangle every fill fixture here draws: three vertices of one instance.
    pub const fn triangle() -> Self {
        Self::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3,
            instances: 1,
        }
    }

    /// A vertex buffer bound at `index`, from its start.
    pub const fn vertex_buffer(buffer: Handle, index: u32) -> Self {
        Self::VertexBuffer {
            buffer,
            offset: 0,
            index,
        }
    }

    /// A fragment buffer bound at `index`, from its start.
    pub const fn fragment_buffer(buffer: Handle, index: u32) -> Self {
        Self::FragmentBuffer {
            buffer,
            offset: 0,
            index,
        }
    }
}

/// The Metal call a pass's custom sample positions are keyed by in a case's input fingerprint:
/// `MTLRenderPassDescriptor`'s own selector, so the positions key by their call's name rather than
/// by a place in the words.
pub const SAMPLE_POSITIONS_CALL: &str = "setSamplePositions";

/// The name `renderTargetArrayLength` fingerprints under ([`RenderPass::words`]).
pub const RENDER_TARGET_ARRAY_LENGTH: &str = "renderTargetArrayLength";

/// The name `visibilityResultType` fingerprints under ([`RenderPass::words`]).
pub const VISIBILITY_RESULT_TYPE: &str = "visibilityResultType";

/// The two sample-position shapes the **Metal leg** must never encode, refused before anything is
/// made, decided from the positions themselves and the pass's sample count alone.
///
/// Both come from a measurement rather than from caution, and both are shapes a case is forbidden
/// to hand Metal:
///
/// - **More positions than the pass's samples.** Measured on an Apple M3 Max: plain Metal ends the
///   process past the pass's samples. There is no safe way to
///   ask Metal this, so there is no answer to record and the shape may not be built.
/// - **A coordinate outside `[0, 1)`.** Metal documents the range and its API validation asserts on
///   another coordinate; what plain Metal's driver programs for one is unmeasured, and the value
///   reaches the rasterizer's own sample grid. The suite does not find that out by trying it.
///
/// It refuses **nothing** where the limit does not apply: no positions at all is Metal's default,
/// and a count at or below the pass's samples with every coordinate inside the pixel is a shape the
/// probes behind this family already ran on plain Metal. Fewer positions than samples is one of
/// those: Metal puts the samples past them at the pixel's corner, which is a recorded answer rather
/// than a hazard.
///
/// Our own leg is not guarded here and must not be: the runtime refuses both shapes typed, and that
/// typed refusal is what a case compares.
pub fn forbidden_positions(positions: &[SamplePosition], samples: u32) -> Option<Failure> {
    if positions.len() as u64 > u64::from(samples) {
        return Some(Failure::named(
            "MorePositionsThanSamples",
            format!(
                "{} custom sample positions in a pass of {samples} sample(s), past which plain \
                 Metal ends the process",
                positions.len()
            ),
        ));
    }
    if let Some((at, position)) = positions
        .iter()
        .enumerate()
        .find(|(_, p)| !(0.0..1.0).contains(&p.x) || !(0.0..1.0).contains(&p.y))
    {
        return Some(Failure::named(
            "SamplePositionOutsideThePixel",
            format!(
                "sample position {at} at ({}, {}), outside the [0, 1) Metal documents and asserts \
                 on",
                position.x, position.y
            ),
        ));
    }
    None
}

/// One render pass: its color attachments by index, and the commands encoded into it.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderPass {
    pub colors: Vec<PassColor>,
    /// `depthAttachment`, where the pass has one.
    pub depth: Option<PassDepth>,
    /// `stencilAttachment`, where the pass has one: the same texture as the depth attachment's,
    /// or another one.
    pub stencil: Option<PassStencil>,
    /// `visibilityResultBuffer`: the buffer the pass's visibility results are written into.
    pub visibility: Option<Handle>,
    /// `visibilityResultType`: whether the pass's results replace the buffer's words (`Reset`,
    /// Metal's default) or are taken into them (`Accumulate`).
    pub visibility_type: VisibilityResultType,
    /// `renderTargetWidth` and `renderTargetHeight`, where the pass states them. A pass with no
    /// attachment at all must, because Metal takes the extent from the attachments otherwise and a
    /// pass without one has none to take it from.
    pub size: Option<[u32; 2]>,
    /// `renderTargetArrayLength`: the layers a layered pass renders, **0** for Metal's own
    /// default.
    ///
    /// 0 and 1 both render each attachment's own slice alone, measured on this M3 Max: a vertex
    /// function's `[[render_target_array_index]]` is then ignored and every primitive lands in
    /// the attachment's `slice`. Two or more renders the slices `slice` up, so the shader's layer
    /// `i` reaches slice `place.slice + i`, and the load and store actions cover every one of
    /// them.
    pub array_length: u32,
    /// The commands, in order. **A pass of none is a pass with no draw call**, which is one of the
    /// facts Metal's clear route reads, so the empty list is a case rather than an oversight.
    pub steps: Vec<RenderStep>,
    /// `setSamplePositions:count:`: where each sample lies in its pixel, or **empty** for the
    /// device's own positions, which is Metal's default.
    ///
    /// It is the pass descriptor's field and not an encoder step, because that is where Metal puts
    /// it: `MTLRenderPassDescriptor` takes the positions and `MTLRenderCommandEncoder` has no such
    /// call, so a pass cannot move its samples once it is open.
    pub positions: Vec<SamplePosition>,
    /// `defaultRasterSampleCount` of a pass that states its `size`, whose samples it is where the
    /// pass has no attachment.
    pub raster_samples: u32,
    /// `setOpenGLModeEnabled:` of the pass's descriptor, Apple SPI, sent where it is true: the
    /// indexed lists of its encoder restart as its strips do, and a `NO` turns restart off.
    pub opengl_mode: bool,
    /// `supportColorAttachmentMapping`.
    pub color_mapping: bool,
    /// The pass's tiles, where it states them.
    pub tiles: Option<Tiles>,
    /// `rasterizationRateMap`.
    pub rate_map: Option<Handle>,
    /// Where the steps are those of the children of an `MTLParallelRenderCommandEncoder`: how many
    /// each child has, in the order the children are made. Empty for a pass of one encoder.
    ///
    /// Metal's side encodes the last child first. The runtime has no such encoder and its consumer
    /// joins the children, so its side runs the steps in order; each child sets all its draws need.
    pub children: Vec<usize>,
}

/// What a pass states of its tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    /// `tileWidth` and `tileHeight`.
    pub size: [u32; 2],
    /// `imageblockSampleLength`, in bytes.
    pub imageblock_sample_length: u32,
    /// `threadgroupMemoryLength`, in bytes.
    pub threadgroup_memory_length: u32,
}

impl RenderPass {
    /// A pass over `colors` that encodes nothing: a clear, stored, with no draw call.
    pub fn clearing(colors: Vec<PassColor>) -> Self {
        Self {
            colors,
            depth: None,
            stencil: None,
            visibility: None,
            visibility_type: VisibilityResultType::Reset,
            size: None,
            array_length: 0,
            steps: Vec::new(),
            positions: Vec::new(),
            raster_samples: 1,
            opengl_mode: false,
            color_mapping: false,
            tiles: None,
            rate_map: None,
            children: Vec::new(),
        }
    }

    /// A pass of `size` with no attachment of any kind: how a case runs a vertex stage that writes
    /// its answer through a buffer rather than into a target.
    pub fn sized(size: [u32; 2]) -> Self {
        let mut pass = Self::clearing(Vec::new());
        pass.size = Some(size);
        pass
    }

    /// The pass of `samples` samples where it has no attachment (`defaultRasterSampleCount`),
    /// which a pass that states its size alone sends.
    #[must_use]
    pub fn sampled(mut self, samples: u32) -> Self {
        self.raster_samples = samples;
        self
    }

    /// The pass that asks for color attachment mapping (`supportColorAttachmentMapping`).
    #[must_use]
    pub fn mapping_colors(mut self) -> Self {
        self.color_mapping = true;
        self
    }

    /// The pass of the children of a parallel encoder, each with its steps ([`RenderPass::children`]).
    #[must_use]
    pub fn drawing_in_children(mut self, children: Vec<Vec<RenderStep>>) -> Self {
        self.children = children.iter().map(Vec::len).collect();
        self.steps = children.into_iter().flatten().collect();
        self
    }

    /// The pass in OpenGL mode.
    #[must_use]
    pub fn in_opengl_mode(mut self) -> Self {
        self.opengl_mode = true;
        self
    }

    /// The pass with `steps` encoded into it.
    #[must_use]
    pub fn drawing(mut self, steps: Vec<RenderStep>) -> Self {
        self.steps = steps;
        self
    }

    /// The pass with `depth` as its depth attachment.
    #[must_use]
    pub fn with_depth(mut self, depth: PassDepth) -> Self {
        self.depth = Some(depth);
        self
    }

    /// The pass with `stencil` as its stencil attachment.
    #[must_use]
    pub fn with_stencil(mut self, stencil: PassStencil) -> Self {
        self.stencil = Some(stencil);
        self
    }

    /// The pass whose visibility results are written into `buffer`.
    #[must_use]
    pub fn counting_into(mut self, buffer: Handle) -> Self {
        self.visibility = Some(buffer);
        self
    }

    /// The pass whose visibility results are of `kind` (`visibilityResultType`).
    #[must_use]
    pub fn typed(mut self, kind: VisibilityResultType) -> Self {
        self.visibility_type = kind;
        self
    }

    /// The pass that renders `layers` layers (`renderTargetArrayLength`).
    #[must_use]
    pub fn layered(mut self, layers: u32) -> Self {
        self.array_length = layers;
        self
    }

    /// The pass that states `positions` as its samples' places in the pixel
    /// (`setSamplePositions:count:`).
    ///
    /// A case may state fewer positions than the pass has samples, which is a question of its own:
    /// Metal puts the samples past them at the pixel's corner. It may state **more** only through
    /// the field, never through this method, because the guard that keeps the suite off Metal's
    /// fatal shapes ([`forbidden_positions`]) is the one place that decides it.
    #[must_use]
    pub fn at(mut self, positions: Vec<SamplePosition>) -> Self {
        self.positions = positions;
        self
    }

    /// Whether the depth and the stencil are both resolved and one of them alone is stored, by the
    /// actions the pass states or its encoder sets last.
    fn stores_one_resolved_aspect(&self) -> bool {
        let [mut depth, mut stencil] = [
            self.depth.map(|depth| depth.store),
            self.stencil.map(|stencil| stencil.store),
        ];
        for step in &self.steps {
            match step {
                RenderStep::DepthStoreAction(late) => depth = Some(*late),
                RenderStep::StencilStoreAction(late) => stencil = Some(*late),
                _ => {}
            }
        }
        use StoreAction::{MultisampleResolve as Resolve, StoreAndMultisampleResolve as Both};
        matches!(
            (depth, stencil),
            (Some(Resolve), Some(Both)) | (Some(Both), Some(Resolve))
        )
    }

    /// The words a case's input fingerprint covers: every attachment's actions and clear color,
    /// the depth, stencil and visibility attachments **where the pass has them**, and the shape of
    /// every step. A pipeline or a buffer a step names is fingerprinted by the case through the
    /// pipeline's own words and the buffer's own bytes.
    ///
    /// A pass that attaches no depth, no stencil and no visibility buffer writes none of those
    /// three, so a color-only pass fingerprints to the bytes it always has.
    ///
    /// # Panics
    ///
    /// Where the pass resolves its depth and its stencil and stores one of them alone. Metal's
    /// validation calls that mix of `MTLStoreActionMultisampleResolve` and
    /// `MTLStoreActionStoreAndMultisampleResolve` not allowed, so without it Metal's answer is no
    /// oracle: an Apple M3 Max leaves NaNs in such a depth.
    pub fn words(&self) -> Vec<u8> {
        assert!(
            !self.stores_one_resolved_aspect(),
            "a pass resolves its depth and its stencil and stores one alone, which Metal does not allow"
        );
        let mut bytes = Vec::new();
        for color in &self.colors {
            bytes.extend(color.words());
        }
        if let Some(depth) = &self.depth {
            bytes.push(1);
            bytes.extend(depth.words());
        }
        if let Some(stencil) = &self.stencil {
            bytes.push(2);
            bytes.extend(stencil.words());
        }
        if self.visibility.is_some() {
            bytes.push(3);
        }
        if let Some(size) = self.size {
            bytes.push(4);
            bytes.extend(size[0].to_le_bytes());
            bytes.extend(size[1].to_le_bytes());
        }
        for step in &self.steps {
            bytes.extend(step.call().as_bytes());
            bytes.extend(step.parameters());
        }
        // Appended, keyed by the Metal call's own name and written **only where the pass states
        // positions**, so a pass at the device's own positions fingerprints to the bytes it always
        // has and every recording already committed still reads. Each coordinate by its bits: a
        // position one `f32` step away is a different input, and Metal rounds it to a sixteenth of
        // a pixel, so two positions that round alike are still two inputs.
        if !self.positions.is_empty() {
            bytes.extend(SAMPLE_POSITIONS_CALL.as_bytes());
            for position in &self.positions {
                bytes.extend(position.x.to_bits().to_le_bytes());
                bytes.extend(position.y.to_bits().to_le_bytes());
            }
        }
        // Appended, keyed by the property's own name and written **only where the pass states a
        // layer count**, so a pass at Metal's default of 0 fingerprints to the bytes it always had
        // and every recording already committed still reads.
        if self.array_length != 0 {
            bytes.extend(RENDER_TARGET_ARRAY_LENGTH.as_bytes());
            bytes.extend(self.array_length.to_le_bytes());
        }
        // Appended the same way, **only where the pass accumulates**, so a pass at Metal's default
        // `Reset` fingerprints to the bytes it always had.
        if self.visibility_type != VisibilityResultType::Reset {
            bytes.extend(VISIBILITY_RESULT_TYPE.as_bytes());
            bytes.extend(self.visibility_type.raw().to_le_bytes());
        }
        if self.raster_samples != 1 {
            bytes.extend(b"defaultRasterSampleCount");
            bytes.extend(self.raster_samples.to_le_bytes());
        }
        if self.opengl_mode {
            bytes.extend(b"openGLModeEnabled");
        }
        if self.color_mapping {
            bytes.extend(b"supportColorAttachmentMapping");
        }
        if let Some(tiles) = self.tiles {
            let lengths = [
                tiles.imageblock_sample_length,
                tiles.threadgroup_memory_length,
            ];
            bytes.extend(
                tiles
                    .size
                    .into_iter()
                    .chain(lengths)
                    .flat_map(u32::to_le_bytes),
            );
        }
        if self.rate_map.is_some() {
            bytes.extend(b"rasterizationRateMap");
        }
        if !self.children.is_empty() {
            bytes.extend(b"parallelRenderCommandEncoder");
            for &steps in &self.children {
                bytes.extend((steps as u32).to_le_bytes());
            }
        }
        bytes
    }
}

/// One compute dispatch inside a render program's command buffer, so the kernel that reads a
/// target reads it in the command buffer that drew it and one wait covers both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub pipeline: Handle,
    /// The buffers bound at Metal buffer index 0 up: each buffer and the offset its binding starts
    /// at, because a sweep writes each answer at its own place in one buffer.
    pub buffers: Vec<(Handle, u64)>,
    /// The textures bound at Metal texture index 0 up.
    pub textures: Vec<Handle>,
    /// `dispatchThreads:threadsPerThreadgroup:`.
    pub grid: [u32; 3],
    pub threads: [u32; 3],
}

/// Which level, slice and plane of a texture a read copies: the `sourceLevel`, `sourceSlice`
/// and the `sourceOrigin`'s `z` of
/// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:...`.
///
/// [`ReadAt::BASE`] is the first level of the first slice, which is what every family that reads
/// a plain target carries and what the call has always made. The plane is the origin's `z` rather
/// than a slice because that is how Metal addresses a 3D texture: its `sourceSlice` is 0 whatever
/// plane is wanted, and a case reading a plane of a volume target says so here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadAt {
    /// `sourceLevel`.
    pub level: u32,
    /// `sourceSlice`.
    pub slice: u32,
    /// The `sourceOrigin`'s `z`: the plane of a 3D texture.
    pub depth_plane: u32,
}

impl ReadAt {
    /// The first level of the first slice: what the call has always made.
    pub const BASE: Self = Self {
        level: 0,
        slice: 0,
        depth_plane: 0,
    };

    /// Level `level` of slice `slice`.
    pub const fn new(level: u32, slice: u32) -> Self {
        Self {
            level,
            slice,
            depth_plane: 0,
        }
    }

    /// Plane `depth_plane` of a 3D texture's first level, at slice 0.
    pub const fn depth_plane(depth_plane: u32) -> Self {
        Self {
            level: 0,
            slice: 0,
            depth_plane,
        }
    }

    /// The words a case's input fingerprint covers, **empty** at the first level of the first
    /// slice, so a case that reads a plain target fingerprints its read as it always did.
    pub fn words(&self) -> Vec<u8> {
        if *self == Self::BASE {
            return Vec::new();
        }
        let mut bytes = b"sourceLevel:sourceSlice:sourceOrigin".to_vec();
        for number in [self.level, self.slice, self.depth_plane] {
            bytes.extend(number.to_le_bytes());
        }
        bytes
    }
}

/// One blit encoder: the fences it waits for ahead of its commands, the commands in their order, and
/// the fence it updates behind them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlitPass {
    pub waits: Vec<Handle>,
    pub steps: Vec<BlitStep>,
    pub updates: Option<Handle>,
}

impl BlitPass {
    /// The encoder of `steps` beside no fence.
    pub const fn new(steps: Vec<BlitStep>) -> Self {
        Self {
            waits: Vec::new(),
            steps,
            updates: None,
        }
    }

    /// The words a case's input fingerprint covers.
    pub fn words(&self) -> Vec<u8> {
        let mut words = vec![self.waits.len() as u8, u8::from(self.updates.is_some())];
        for step in &self.steps {
            words.extend(step.words());
        }
        words
    }
}

/// Where a copy stands in a texture: the level, slice and plane, and the first texel of each row and
/// column in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelPlace {
    pub at: ReadAt,
    pub origin: [u32; 2],
}

impl TexelPlace {
    /// The first texel of `at`.
    pub const fn first(at: ReadAt) -> Self {
        Self { at, origin: [0, 0] }
    }

    fn words(&self) -> Vec<u8> {
        let ReadAt {
            level,
            slice,
            depth_plane,
        } = self.at;
        [level, slice, depth_plane, self.origin[0], self.origin[1]]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

/// The bytes a copy of `size` texels of the format `format` takes from `offset` on in a buffer that
/// holds `held` bytes, each of its rows `row_pitch` bytes behind the last. A row of a compressed
/// format is one of blocks. Both sides ask before they copy, so that a case whose buffer is short ends
/// on each of them.
///
/// Err: `PastTheBuffer` where the buffer does not hold every row whole.
pub fn copied_bytes(
    format: u32,
    size: [u32; 2],
    row_pitch: u32,
    offset: u64,
    held: u64,
) -> Answer<u64> {
    let block = PixelFormat::try_from(format).ok().and_then(block_extent);
    let [_, down] = block.unwrap_or([1, 1]);
    let bytes = u64::from(row_pitch) * u64::from(size[1].div_ceil(down));
    match offset.checked_add(bytes) {
        Some(end) if end <= held => Ok(bytes),
        _ => Err(Failure::named(
            "PastTheBuffer",
            format!("{bytes} bytes at {offset} of a buffer of {held}"),
        )),
    }
}

/// The texels of a copy that lie in a buffer: where they start, and the bytes from one row to the
/// next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferRows {
    pub buffer: Handle,
    pub offset: u64,
    pub row_pitch: u32,
}

impl BufferRows {
    fn words(&self) -> Vec<u8> {
        let mut words = self.offset.to_le_bytes().to_vec();
        words.extend(self.row_pitch.to_le_bytes());
        words
    }
}

/// One command of a [`BlitPass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlitStep {
    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:
    /// destinationLevel:destinationOrigin:`.
    Across {
        from: Handle,
        from_place: TexelPlace,
        size: [u32; 2],
        into: Handle,
        into_place: TexelPlace,
    },
    /// `copyFromBuffer:...:toTexture:...:options:`.
    In {
        from: BufferRows,
        size: [u32; 2],
        into: Handle,
        into_place: TexelPlace,
        plane: Plane,
    },
    /// `copyFromTexture:...:toBuffer:...:options:`.
    Out {
        from: Handle,
        from_place: TexelPlace,
        size: [u32; 2],
        into: BufferRows,
        plane: Plane,
    },
    /// `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`.
    Bytes {
        from: Handle,
        from_offset: u64,
        into: Handle,
        into_offset: u64,
        length: u64,
    },
    /// `fillBuffer:range:value:`.
    Fill {
        buffer: Handle,
        offset: u64,
        length: u64,
        value: u8,
    },
    /// `generateMipmapsForTexture:`.
    Mipmaps(Handle),
    /// `synchronizeResource:` of a managed buffer or texture.
    Synchronize(StepResource),
}

impl BlitStep {
    /// The words a case's input fingerprint covers: the call's name and its numbers.
    fn words(&self) -> Vec<u8> {
        let numbers = |numbers: &[u64]| numbers.iter().flat_map(|n| n.to_le_bytes()).collect();
        let size = |size: &[u32; 2]| size.map(u32::to_le_bytes).concat();
        let (call, parts): (&str, Vec<Vec<u8>>) = match self {
            BlitStep::Across {
                from: _,
                from_place,
                size: extent,
                into: _,
                into_place,
            } => (
                "copyFromTextureToTexture",
                vec![from_place.words(), size(extent), into_place.words()],
            ),
            BlitStep::In {
                from,
                size: extent,
                into: _,
                into_place,
                plane,
            } => (
                "copyFromBufferToTexture",
                vec![
                    from.words(),
                    size(extent),
                    into_place.words(),
                    format!("{plane:?}").into_bytes(),
                ],
            ),
            BlitStep::Out {
                from: _,
                from_place,
                size: extent,
                into,
                plane,
            } => (
                "copyFromTextureToBuffer",
                vec![
                    from_place.words(),
                    size(extent),
                    into.words(),
                    format!("{plane:?}").into_bytes(),
                ],
            ),
            BlitStep::Bytes {
                from: _,
                from_offset,
                into: _,
                into_offset,
                length,
            } => (
                "copyFromBufferToBuffer",
                vec![numbers(&[*from_offset, *into_offset, *length])],
            ),
            BlitStep::Fill {
                buffer: _,
                offset,
                length,
                value,
            } => (
                "fillBuffer",
                vec![numbers(&[*offset, *length, u64::from(*value)])],
            ),
            BlitStep::Mipmaps(_) => ("generateMipmapsForTexture", Vec::new()),
            BlitStep::Synchronize(_) => ("synchronizeResource", Vec::new()),
        };
        let mut words = call.as_bytes().to_vec();
        words.extend(parts.concat());
        words
    }
}

/// One command buffer of [`crate::case::Side::render_on_queues`]: its work, and whether it is of the
/// device's other queue ([`crate::case::Side::other_queue`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Queued {
    pub other: bool,
    pub work: Vec<RenderWork>,
}

impl Queued {
    /// The same, as the sides take it.
    pub fn on_queue(&self) -> OnQueue<'_> {
        OnQueue {
            queue: usize::from(self.other),
            work: &self.work,
        }
    }
}

/// One command buffer of [`crate::case::Side::render_on_queues`]: the number of its queue, of which 0
/// is the device's own, and its work.
#[derive(Clone, Copy, Debug)]
pub struct OnQueue<'a> {
    pub queue: usize,
    pub work: &'a [RenderWork],
}

impl OnQueue<'_> {
    /// How many shared events the work of `queued` names, one at least.
    pub fn events(queued: &[Self]) -> usize {
        let named = queued
            .iter()
            .flat_map(|queued| queued.work)
            .map(|piece| match piece {
                RenderWork::WaitForEventAt { event, .. }
                | RenderWork::SignalEventAt { event, .. } => event + 1,
                _ => 1,
            });
        named.max().unwrap_or(1)
    }
}

/// When a call of several command buffers commits them ([`crate::case::Side::render_on_queues`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitsAt {
    /// Once the last is encoded, so that the host's own writes among their work come before any runs.
    AfterTheLast,
    /// Each as soon as it is encoded, so that the next is encoded, and what the host writes for it
    /// written, while the ones before may run.
    AsEncoded,
    /// All take their places first, by `enqueue` in their order; then the last is encoded and
    /// committed, and so each up to the first, which runs first: what the host writes among the work
    /// of one is written behind the commits of those that run after it, which wait for its own.
    FromTheLast,
}

/// A command whose encoder waits for a fence, updates it, or both ([`RenderWork::Fenced`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Fenced {
    /// The fence, from [`crate::case::Side::fence`].
    pub fence: Handle,
    /// Whether the encoder waits for it ahead of the command.
    pub waits: bool,
    /// Whether it updates it behind the command.
    pub updates: bool,
    pub command: Box<RenderWork>,
}

impl Fenced {
    /// Whether the sides encode `command` beside a fence: a dispatch and the three copies between a
    /// buffer and a buffer or a texture's first texel.
    pub const fn takes(command: &RenderWork) -> bool {
        matches!(
            command,
            RenderWork::Dispatch(_)
                | RenderWork::CopyBuffer { .. }
                | RenderWork::ReadTexture { .. }
                | RenderWork::WriteTexture { .. }
        )
    }

    /// Why a side encodes no such command beside a fence.
    pub fn refusal(&self) -> Failure {
        Failure::named(
            "NotFenced",
            format!("{} beside a fence", self.command.call()),
        )
    }
}

/// An object a program lets go of ([`RenderWork::Release`]). Its handle then names a new object of
/// the side's, which takes the memory the old one left where a device gives that out again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Released {
    /// A shared buffer: the new one is as long, every byte 0xff.
    Buffer(Handle),
    /// A 2D texture of one level: the new one is of its size, format, usage and storage, with
    /// nothing loaded.
    Texture(Handle),
    /// A sampler state: the new one is a default descriptor's.
    Sampler(Handle),
    /// A depth/stencil state: the new one is a default descriptor's.
    DepthState(Handle),
    /// A render pipeline state: the handle then names `other`, one the case made.
    Pipeline { released: Handle, other: Handle },
}

/// Pipelines a program makes between the commands of a command buffer
/// ([`RenderWork::MakePipelines`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewPipelines {
    /// Each made on a thread of its own, all of them at once; else one behind the other.
    pub at_once: bool,
    pub pipelines: Vec<NewPipeline>,
}

/// One pipeline of [`NewPipelines`]. Its handle names it from then on, and the program lets go of the
/// pipeline the handle named before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NewPipeline {
    /// One of the case's pipelines of the same kind.
    pub into: Handle,
    pub library: Handle,
    /// The functions but a vertex one are made with this as their constant 0, a `uint`.
    pub constant: u32,
    pub functions: NewFunctions,
}

/// The functions of a [`NewPipeline`], which declare no sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewFunctions {
    Render {
        vertex: &'static str,
        fragment: &'static str,
        color: ColorState,
    },
    Kernel(&'static str),
}

impl NewPipelines {
    /// The words a case's input fingerprint covers.
    pub fn words(&self) -> Vec<u8> {
        let mut words = vec![u8::from(self.at_once)];
        for new in &self.pipelines {
            words.extend(new.constant.to_le_bytes());
            match &new.functions {
                NewFunctions::Render {
                    vertex,
                    fragment,
                    color,
                } => {
                    for entry in [vertex, fragment] {
                        words.extend(entry.as_bytes());
                        words.push(0);
                    }
                    words.extend(color.words());
                }
                NewFunctions::Kernel(entry) => words.extend(entry.as_bytes()),
            }
        }
        words
    }
}

/// What each of `makers` answers: each on a thread of its own where `at_once`, else in order.
pub(crate) fn all_made<T: Send>(
    at_once: bool,
    makers: Vec<impl FnOnce() -> Answer<T> + Send>,
) -> Answer<Vec<T>> {
    if !at_once {
        return makers.into_iter().map(|make| make()).collect();
    }
    std::thread::scope(|scope| {
        let threads: Vec<_> = (makers.into_iter()).map(|make| scope.spawn(make)).collect();
        (threads.into_iter())
            .map(|thread| {
                (thread.join())
                    .unwrap_or_else(|_| Err(Failure::named("ThreadPanicked", String::new())))
            })
            .collect()
    })
}

/// The object `handle` names in `pool`, whose last object takes its place and its handle.
pub(crate) fn let_go<T>(pool: &mut Vec<T>, handle: Handle) -> Answer<T> {
    let at = handle.0 as usize;
    if at + 1 >= pool.len() {
        return Err(Failure::named("NoSuchHandle", format!("object {at}")));
    }
    Ok(pool.swap_remove(at))
}

calls! {
/// One piece of the work a command buffer holds.
#[derive(Clone, Debug, PartialEq)]
pub enum RenderWork {
    /// One render pass, opened with its descriptor and ended.
    Pass(value: RenderPass) => "renderCommandEncoder",
    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:
    /// destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:` of `size` at `at`,
    /// which is how a private target's texels reach the host.
    ///
    /// `size` is the extent the read copies, which for a level past the first is that **level's**
    /// own extent ([`TargetShape::level_size`]) and not the target's: a case that renders to a
    /// level reads it at the extent it rendered.
    ReadTexture {
        texture: Handle,
        into: Handle,
        offset: u64,
        row_pitch: u32,
        size: [u32; 2],
        /// Which plane of a combined depth/stencil texture the read moves, as the
        /// `MTLBlitOption` the copy takes ([`Plane`]).
        ///
        /// [`Plane::Whole`] is Metal's own default (`MTLBlitOptionNone`) and is what a read of a
        /// single-aspect texture states. It is here because a `Depth32Float_Stencil8` texture's
        /// stencil cannot be read back at all without
        /// `MTLBlitOptionStencilFromDepthStencil`, and a combined attachment is the only shape in
        /// which Metal takes
        /// [`MultisampleStencilResolveFilter::DepthResolvedSample`].
        ///
        /// A case fingerprints it **only where it is not `Whole`**, so every recording taken
        /// before the field existed still reads as fresh.
        plane: Plane,
        /// Which level, slice and plane of the texture the read copies ([`ReadAt`]).
        at: ReadAt,
    } => "copyFromTextureToBuffer",
    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:
    /// destinationSlice:destinationLevel:destinationOrigin:` of `size` texels to the origin of the
    /// texture's first level and slice, every sample of each where it is a multisample one.
    WriteTexture {
        from: Handle,
        offset: u64,
        row_pitch: u32,
        size: [u32; 2],
        texture: Handle,
    } => "copyFromBufferToTexture",
    /// [`RenderWork::WriteTexture`] with the region's origin in the texture.
    WriteTextureAt {
        from: Handle,
        offset: u64,
        row_pitch: u32,
        size: [u32; 2],
        texture: Handle,
        origin: [u32; 2],
    } => "copyFromBufferToTextureAt",
    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:
    /// destinationSlice:destinationLevel:destinationOrigin:options:` of `size` texels to the origin
    /// of the texture's level and slice `at`: the whole texel, or one plane of a combined
    /// depth/stencil texture.
    WriteTexturePlane {
        from: Handle,
        offset: u64,
        row_pitch: u32,
        size: [u32; 2],
        texture: Handle,
        plane: Plane,
        at: ReadAt,
    } => "copyFromBufferToTextureWithOptions",
    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:
    /// destinationLevel:destinationOrigin:` of `size` texels between the first levels and slices of
    /// two textures, which may be one where the two regions share no texel.
    CopyTexture {
        from: Handle,
        from_origin: [u32; 2],
        size: [u32; 2],
        into: Handle,
        into_origin: [u32; 2],
    } => "copyFromTextureToTexture",
    /// One blit encoder of several commands ([`BlitPass`]).
    Blit(value: BlitPass) => "blitCommandEncoder",
    /// `encodeWaitForEvent:value:` of the shared event [`crate::case::Side::render_on_queues`]
    /// makes.
    WaitForEvent(value: u64) => "encodeWaitForEvent",
    /// `encodeSignalEvent:value:` of the same event.
    SignalEvent(value: u64) => "encodeSignalEvent",
    /// `setSignaledValue:` of the same event by the host, made at this place of the list, as
    /// [`RenderWork::EncodeCommand`]'s calls are.
    SetEvent(value: u64) => "setSignaledValue",
    /// `encodeWaitForEvent:value:` of the call's shared event of that number, of which
    /// [`RenderWork::WaitForEvent`] takes the first.
    WaitForEventAt { event: usize, value: u64 } => "encodeWaitForEvent",
    /// `encodeSignalEvent:value:` of the same.
    SignalEventAt { event: usize, value: u64 } => "encodeSignalEvent",
    /// One compute dispatch.
    Dispatch(value: Dispatch) => "dispatchThreads",
    /// `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`.
    ///
    /// It is here so that a case can ask what a **read of a buffer taken on the GPU** sees, as
    /// against what the CPU sees through the buffer's own contents. For memory whose GPU writes
    /// are dropped those two differ, and they differ again between a copy taken in the same
    /// command buffer as the write and one taken in a later command buffer: one Metal program's
    /// own measured behaviour. A whole [`RenderWork`] list is one command buffer, so a case states
    /// the same-command-buffer read by putting this after the write in one list, and the
    /// later-command-buffer read by calling [`Side::render`](crate::case::Side::render) again.
    CopyBuffer {
        from: Handle,
        from_offset: u64,
        into: Handle,
        into_offset: u64,
        length: u64,
    } => "copyFromBufferToBuffer",
    /// One blit encoder holding `fillBuffer:range:value:` of `length` bytes from `offset`.
    FillBuffer {
        buffer: Handle,
        offset: u64,
        length: u64,
        value: u8,
    } => "fillBuffer",
    /// `bytes` written by the host into a buffer's `contents` from `offset`, and a managed buffer's
    /// range of them named by `didModifyRange:`, at this place of the list: after the pieces before it
    /// are encoded and before the command buffer is committed.
    ModifyBuffer {
        buffer: Handle,
        offset: u64,
        bytes: Vec<u8>,
    } => "didModifyRange",
    /// The arguments `slots` written by the host into a buffer from its first byte, as
    /// [`RenderWork::ModifyBuffer`] writes bytes: a resource ID or an address is that of the object
    /// its handle names here, behind each [`RenderWork::Release`] before it.
    WriteArguments {
        buffer: Handle,
        slots: Vec<ArgumentSlot>,
    } => "gpuResourceID",
    /// `replaceRegion:mipmapLevel:withBytes:bytesPerRow:` of `size` texels at `origin` of a 2D
    /// texture's level 0, called at this place of the list: after the pieces before it are encoded
    /// and before the command buffer is committed.
    ReplaceRegion {
        texture: Handle,
        origin: [u32; 2],
        size: [u32; 2],
        row_pitch: u32,
        bytes: Vec<u8>,
    } => "replaceRegion",
    /// [`RenderWork::ReplaceRegion`] of the first `size` texels of the level and slice `at` names, as
    /// `replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:`.
    ReplaceSlice {
        texture: Handle,
        at: ReadAt,
        size: [u32; 2],
        row_pitch: u32,
        bytes: Vec<u8>,
    } => "replaceRegionOfSlice",
    /// One blit encoder holding `synchronizeResource:` of a managed texture: the host reads what the
    /// GPU wrote there once the command buffer completes.
    SynchronizeTexture(value: Handle) => "synchronizeResource",
    /// `command` with `waitForFence:` ahead of it in its encoder, `updateFence:` behind it, or both:
    /// one of [`Fenced::takes`]. A pass states its own, in its steps
    /// ([`RenderStep::WaitForFence`]).
    Fenced(value: Fenced) => "fenced",
    /// The program lets go of its one reference to an object the pieces before this one encoded,
    /// before the command buffer is committed ([`Released`]).
    Release(value: Released) => "release",
    /// The program makes pipelines here, behind the commands before this one and ahead of those
    /// that use them ([`NewPipelines`]).
    MakePipelines(value: NewPipelines) => "newRenderPipelineState",
    /// One compute encoder that makes every buffer of `used` resident (`useResource:usage:`) and
    /// then runs `count` of an indirect command buffer's commands from `first`
    /// (`executeCommandsInBuffer:withRange:`).
    ///
    /// The render half of the same question is two steps of a pass ([`RenderStep::UseBuffer`] and
    /// [`RenderStep::ExecuteCommands`]), because a render pass has attachments and a load action
    /// to state and a compute encoder has nothing. Each buffer says whether the commands write
    /// it.
    ComputeCommands {
        commands: Handle,
        first: u64,
        count: u64,
        /// The buffers the commands' functions reach, and whether they are written.
        used: Vec<(Handle, bool)>,
    } => "executeCommandsInBuffer",
    /// One compute encoder of `steps`, ended.
    Compute {
        dispatching: Dispatching,
        steps: Vec<ComputeStep>,
    } => "computeCommandEncoder",
    /// One compute encoder that sets `pipeline` and binds `buffers` from index 0, and then runs
    /// `count` of an indirect command buffer's commands from `first`, which inherit both.
    InheritedComputeCommands {
        pipeline: Handle,
        buffers: Vec<(Handle, u64)>,
        commands: Handle,
        first: u64,
        count: u64,
    } => "executeCommandsInBufferInheriting",
    /// [`RenderWork::ComputeCommands`] of the commands an `MTLIndirectCommandBufferExecutionRange`
    /// at `offset` of `range` names as the command buffer runs
    /// (`executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`).
    ComputeCommandsOfRange {
        commands: Handle,
        range: Handle,
        offset: u64,
        /// As [`RenderWork::ComputeCommands`]'s.
        used: Vec<(Handle, bool)>,
    } => "executeCommandsInBufferIndirectBuffer",
    /// The host's calls on command `at` of an indirect command buffer
    /// (`indirectComputeCommandAtIndex:` or `indirectRenderCommandAtIndex:`), made at this place of
    /// the list: after the pieces before it are encoded and before the command buffer is committed.
    EncodeCommand {
        commands: Handle,
        at: u64,
        command: crate::indirect_commands::EncodedCommand,
    } => "indirectCommandAtIndex",
    /// One blit encoder holding `resetCommandsInBuffer:withRange:` over `count` of an indirect
    /// command buffer's commands from `first`, which puts them back as a fresh buffer's **as the
    /// command buffer runs**.
    ///
    /// It is the GPU-timeline twin of `resetWithRange:`
    /// ([`Side::reset_indirect_commands`](crate::case::Side::reset_indirect_commands)), which the
    /// host runs at once. A case tells them apart by where it puts this: a reset encoded before an
    /// execution of the same command buffer resets commands the execution then runs, so the words
    /// a reset command's function would have written stay as the case made them.
    ResetCommands {
        commands: Handle,
        first: u64,
        count: u64,
    } => "resetCommandsInBuffer",
    /// One blit encoder holding `copyIndirectCommandBuffer:sourceRange:destination:
    /// destinationIndex:`: `count` commands from `first` of one buffer become the commands from
    /// `into_index` of another, as the command buffer runs.
    CopyCommands {
        from: Handle,
        first: u64,
        count: u64,
        into: Handle,
        into_index: u64,
    } => "copyIndirectCommandBuffer",
    /// One blit encoder holding `generateMipmapsForTexture:`: every level past the first made again
    /// from the one before it, in every slice.
    GenerateMipmaps(value: Handle) => "generateMipmapsForTexture",
    /// One blit encoder holding `optimizeIndirectCommandBuffer:withRange:` over `count` of a
    /// buffer's commands from `first`.
    ///
    /// Stated plainly: **nothing Metal's optimize changes is observable**, so a case over it asks
    /// whether encoding it leaves every command's own answer alone, which is what a consumer that
    /// optimizes its buffers needs to hold.
    OptimizeCommands {
        commands: Handle,
        first: u64,
        count: u64,
    } => "optimizeIndirectCommandBuffer",
}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of a copy are rows of blocks for a compressed format and of texels for any other, and a
    /// buffer a byte short of them is refused.
    #[test]
    fn a_copy_takes_a_row_of_blocks_a_time() {
        for (format, rows) in [
            (PixelFormat::RGBA8Unorm, 17),
            (PixelFormat::Depth32Float, 17),
            (PixelFormat::BC1RGBA, 5),
            (PixelFormat::BC7RGBAUnormSRGB, 5),
            (PixelFormat::EACR11Unorm, 5),
            (PixelFormat::ETC2RGB8, 5),
            (PixelFormat::ASTC4x4LDR, 5),
            (PixelFormat::ASTC4x2LDR, 9),
            (PixelFormat::ASTC6x5LDR, 4),
            (PixelFormat::ASTC12x12SRGB, 2),
        ] {
            let bytes = 144 * rows;
            let copied = |held| copied_bytes(format.as_raw(), [29, 17], 144, 16, held);
            assert_eq!(copied(16 + bytes).ok(), Some(bytes), "{format:?}");
            assert_eq!(
                refused_as(&copied(15 + bytes).expect_err("a byte short")),
                "PastTheBuffer",
                "{format:?}"
            );
        }
    }

    /// A pass that resolves its depth and its stencil stores both or neither, by the actions it
    /// states and by the ones its encoder sets late.
    #[test]
    fn a_pass_stores_both_aspects_it_resolves_or_neither() {
        use StoreAction::{MultisampleResolve as Resolve, StoreAndMultisampleResolve as Both};
        let pass = |depth, stencil, steps| {
            RenderPass::clearing(Vec::new())
                .with_depth(PassDepth::cleared(Handle(0), 1.0).stored(depth))
                .with_stencil(PassStencil::cleared(Handle(0), 0).stored(stencil))
                .drawing(steps)
        };
        let late = || vec![RenderStep::StencilStoreAction(Both)];
        for (depth, stencil, steps, mixed) in [
            (Resolve, Resolve, Vec::new(), false),
            (Both, Both, Vec::new(), false),
            (Both, StoreAction::DontCare, Vec::new(), false),
            (StoreAction::Store, Resolve, Vec::new(), false),
            (Resolve, Both, Vec::new(), true),
            (Both, Resolve, Vec::new(), true),
            (Both, StoreAction::Unknown, late(), false),
            (Resolve, StoreAction::Unknown, late(), true),
        ] {
            let pass = pass(depth, stencil, steps);
            assert_eq!(pass.stores_one_resolved_aspect(), mixed, "{pass:?}");
        }
    }

    /// A texture read at Metal's own `MTLBlitOptionNone` fingerprints to **nothing** for its
    /// plane, so every recording taken before [`RenderWork::ReadTexture`] grew the field still
    /// reads as fresh, and a read that states an aspect fingerprints the option's own name.
    ///
    /// The same invariant the target's backing learned the hard way, in the one place a case
    /// reaches it: a fingerprint that missed the new field would make a stale recording read as a
    /// fresh one, and a `Whole` that wrote a discriminant would move all 1080-odd recordings at
    /// once.
    #[test]
    fn a_read_of_the_whole_texture_fingerprints_as_it_always_did() {
        assert!(Plane::Whole.words().is_empty());
        for plane in [Plane::Depth, Plane::Stencil, Plane::RowLinearPvrtc] {
            assert!(!plane.words().is_empty(), "{plane:?}");
        }
    }

    /// A target of its own memory fingerprints to exactly the bytes it did before a backing could
    /// be stated, and a target over a buffer appends its backing's words after them.
    ///
    /// This is the invariant the surface plane beside it learned the hard way: a `None` that wrote
    /// a discriminant moved every render case's recording, and only a whole-set replay caught it.
    /// Stated as the whole target's words rather than the field's, so the test fails if the field
    /// is ever written anywhere but at the end, or when the target has no backing at all.
    #[test]
    fn a_target_over_no_buffer_fingerprints_as_it_always_did() {
        let plain = TargetSpec::plain(PixelFormat::RGBA8Unorm, [4, 4]);
        // The format, the two axes, the samples and the three flags: what a target always has.
        assert_eq!(plain.words().len(), 4 + 2 * 4 + 4 + 3);
        assert_eq!(
            plain.words(),
            TargetSpec::plain(PixelFormat::RGBA8Unorm, [4, 4]).words()
        );
        let over = OverBuffer::new(handle(), 256, 32, 16);
        // A backing is of shared storage, so the storage flag moves with it; everything the
        // backing itself adds comes after every byte a plain target has.
        let mut expected = plain.shared().words();
        expected.push(1);
        expected.extend(over.words());
        assert_eq!(plain.over_buffer(over).words(), expected);
    }

    /// A target without the render target usage and one placed in a heap fingerprint apart from the
    /// target that states neither, each by bytes after every byte that target has.
    #[test]
    fn a_target_without_its_usage_or_in_a_heap_fingerprints_past_the_plain_one() {
        let plain = TargetSpec::read(PixelFormat::RGBA8Unorm, [4, 4]);
        let words = plain.words();
        let others = [
            plain.unrendered().words(),
            plain.placed(handle(), 0).words(),
            plain.placed(handle(), 4096).words(),
        ];
        for (at, other) in others.iter().enumerate() {
            assert!(other.starts_with(&words) && other.len() > words.len());
            assert!(others[at + 1..].iter().all(|next| next != other));
        }
    }

    /// A backing whose rows lie closer together than a row is wide is refused, and one at or above
    /// its row is not.
    ///
    /// Such a call ends Metal's process instead of answering nil, so the refusal has to be decided
    /// from the backing's own numbers and reached without a device. Its failure mode was exercised
    /// while writing it: comparing with `<=` makes the second half fail, naming the pitch.
    #[test]
    fn a_backing_below_its_own_row_is_refused_and_nothing_at_or_above_it() {
        let row = 16;
        for pitch in 0..row {
            let over = OverBuffer::new(handle(), 256, pitch, row);
            assert!(
                over.unsafe_stride().is_some(),
                "a pitch of {pitch} under a row of {row} is not refused, so a case could hand \
                 Metal the call that ends its process"
            );
        }
        for pitch in [row, row + 1, row * 2, 4096] {
            let over = OverBuffer::new(handle(), 256, pitch, row);
            assert_eq!(
                over.unsafe_stride(),
                None,
                "a pitch of {pitch} at or above a row of {row} is refused, which would refuse a \
                 target Metal makes"
            );
        }
    }

    /// A handle to name in a step. Which handle a step holds never reaches the fingerprint, so any
    /// one will do here.
    fn handle() -> Handle {
        Handle(0)
    }

    /// A viewport's six numbers all reach its words, and two viewports are equal exactly when
    /// those words are: `-0.0` is not `0.0` here, which is the bit-exact equality the type claims.
    #[test]
    fn a_viewport_compares_and_fingerprints_by_its_bits() {
        let rect = ViewportRect::new([4.5, 0.0], [1.0, 8.0]);
        assert_eq!(rect.words().len(), 6 * 8);
        assert_eq!(rect, rect);
        for moved in [
            ViewportRect::new([4.5f64.next_up(), 0.0], [1.0, 8.0]),
            ViewportRect::new([4.5, -0.0], [1.0, 8.0]),
            ViewportRect::new([4.5, 0.0], [-1.0, 8.0]),
            ViewportRect {
                depth: [0.0, 0.5],
                ..rect
            },
        ] {
            assert_ne!(rect, moved, "{moved:?}");
            assert_ne!(rect.words(), moved.words(), "{moved:?}");
        }
    }

    /// A viewport step's every number reaches its parameters, so a case whose viewport moved reads
    /// as `Unrecorded` rather than comparing against the old viewport's answer.
    #[test]
    fn a_viewport_step_s_numbers_are_its_parameters() {
        let rect = ViewportRect::new([4.25, 0.0], [1.5, 8.0]);
        assert_eq!(RenderStep::Viewport(rect).parameters(), rect.words());
        let moved = ViewportRect {
            depth: [0.25, 1.0],
            ..rect
        };
        assert_ne!(
            RenderStep::Viewport(rect).parameters(),
            RenderStep::Viewport(moved).parameters()
        );
    }

    /// An inline vertex binding's bytes and its index are both its parameters: the bytes are the
    /// case's own values, not a handle, so a draw whose position moved is a different input.
    #[test]
    fn inline_vertex_bytes_and_their_index_are_its_parameters() {
        let step =
            |bytes: Vec<u8>, index: u32| RenderStep::VertexBytes { bytes, index }.parameters();
        assert_eq!(step(vec![1, 2, 3, 4], 0), vec![1, 2, 3, 4, 0, 0, 0, 0]);
        assert_ne!(step(vec![1, 2, 3, 4], 0), step(vec![1, 2, 3, 5], 0));
        assert_ne!(step(vec![1, 2, 3, 4], 0), step(vec![1, 2, 3, 4], 1));
    }

    /// A fragment texture's and a fragment sampler's binding index is its one parameter, and the
    /// handle is not: the case fingerprints the texels and the sampler's descriptor itself. The two
    /// are told apart by their call names, as every step is.
    #[test]
    fn a_fragment_texture_and_sampler_fingerprint_by_their_index() {
        let texture = |index| {
            RenderStep::FragmentTexture {
                texture: handle(),
                index,
            }
            .parameters()
        };
        let sampler = |index| {
            RenderStep::FragmentSampler {
                sampler: handle(),
                index,
            }
            .parameters()
        };
        assert_eq!(texture(0), 0u32.to_le_bytes());
        assert_ne!(texture(0), texture(1));
        assert_ne!(sampler(0), sampler(1));
        assert_eq!(texture(3), sampler(3));
    }

    /// The variant name of the guard's refusal, so a test names the shape rather than the words.
    fn refused_as(failure: &Failure) -> String {
        match &failure.recorded() {
            crate::transcript::Value::Variant { name, payload } if name == "Err" => {
                match payload.as_ref() {
                    crate::transcript::Value::Variant { name, .. } => name.clone(),
                    other => panic!("not an error variant: {other:?}"),
                }
            }
            other => panic!("not an error: {other:?}"),
        }
    }

    /// A position at `(x, y)`, as a case states one.
    fn at(x: f32, y: f32) -> SamplePosition {
        SamplePosition { x, y }
    }

    /// Four positions at `(x, 0.5)`, the shape the coverage family states.
    fn four(x: f32) -> Vec<SamplePosition> {
        vec![at(x, 0.5); 4]
    }

    /// **Invariant 1 for the pass's positions**: a pass at the device's own positions writes none
    /// of them, so every recording of a pass already committed still reads.
    ///
    /// Stated as the whole pass's words rather than one field's: the positions are appended after
    /// the steps, and a pass that states none must end at its last step's parameters.
    #[test]
    fn a_pass_at_the_devices_own_positions_fingerprints_as_it_always_did() {
        let steps = vec![
            RenderStep::fragment_buffer(handle(), 1),
            RenderStep::triangle(),
        ];
        let mut expected = PassColor::cleared(handle(), [0.0; 4]).words();
        for step in &steps {
            expected.extend(step.call().as_bytes());
            expected.extend(step.parameters());
        }
        let pass = RenderPass::clearing(vec![PassColor::cleared(handle(), [0.0; 4])])
            .drawing(steps.clone());
        assert!(pass.positions.is_empty());
        assert_eq!(pass.words(), expected);
        // And stating the empty list is the same pass, not a pass with a sentinel in it.
        assert_eq!(pass.clone().at(Vec::new()).words(), expected);
        // While stating positions appends, and appends only at the end.
        let moved = pass.at(four(0.25));
        assert!(moved.words().starts_with(&expected));
        assert!(moved.words().len() > expected.len());
    }

    /// The positions are keyed by their Metal call's own name and then their bits, so no place in
    /// the words is load-bearing and a coordinate one `f32` step away is a different input.
    #[test]
    fn positions_are_keyed_by_their_call_name_and_their_bits() {
        let words =
            |positions: Vec<SamplePosition>| RenderPass::clearing(Vec::new()).at(positions).words();
        let four_at_a_quarter = words(four(0.25));
        assert!(four_at_a_quarter.starts_with(SAMPLE_POSITIONS_CALL.as_bytes()));
        assert_eq!(
            four_at_a_quarter.len(),
            SAMPLE_POSITIONS_CALL.len() + 4 * 2 * 4
        );
        // Two coordinates Metal rounds to the same sixteenth are still two inputs.
        assert_ne!(words(four(0.53)), words(four(0.5625)));
        assert_ne!(words(four(0.25)), words(four(0.25f32.next_up())));
        // The order the case states them in is the case's own statement.
        assert_ne!(
            words(vec![at(0.25, 0.5), at(0.75, 0.5)]),
            words(vec![at(0.75, 0.5), at(0.25, 0.5)])
        );
        // And a count that moved is a different input, not the same positions.
        assert_ne!(words(four(0.25)), words(vec![at(0.25, 0.5); 2]));
    }

    /// **Invariant 1 for the store-action options**: an attachment that states Metal's default
    /// writes nothing of them, and one that states the option appends exactly its word.
    #[test]
    fn store_action_options_are_written_only_where_an_attachment_states_them() {
        let custom = StoreActionOptions::CUSTOM_SAMPLE_POSITIONS;
        let color = PassColor::cleared(handle(), [0.0; 4]);
        let depth = PassDepth::cleared(handle(), 1.0);
        let stencil = PassStencil::cleared(handle(), 0x11);
        for (plain, optioned) in [
            (color.words(), color.with_options(custom).words()),
            (depth.words(), depth.with_options(custom).words()),
            (stencil.words(), stencil.with_options(custom).words()),
        ] {
            assert_eq!(optioned.len(), plain.len() + 8, "the option's one word");
            assert!(optioned.starts_with(&plain), "appended, nothing shifted");
        }
        assert_eq!(
            color.with_options(StoreActionOptions::NONE).words(),
            color.words()
        );
    }

    /// The Metal leg's guard refuses exactly the two shapes it names, and refuses nothing where the
    /// limit does not apply.
    ///
    /// Each refusal is reached with **no device**: the decision is the positions' own shape and the
    /// pass's sample count, so the shape that ends Metal's process is never built to watch the
    /// guard hold.
    #[test]
    fn the_guard_refuses_more_positions_than_samples_and_a_coordinate_outside_the_pixel() {
        // Nothing to refuse: the device's own positions, and a count at or below the samples with
        // every coordinate inside the pixel.
        assert!(forbidden_positions(&[], 1).is_none());
        assert!(forbidden_positions(&[], 4).is_none());
        assert!(forbidden_positions(&four(0.25), 4).is_none());
        assert!(forbidden_positions(&four(0.9375), 4).is_none());
        // Fewer positions than samples is a recorded answer, not a hazard.
        assert!(forbidden_positions(&[at(0.75, 0.5); 2], 4).is_none());
        assert!(forbidden_positions(&[at(0.5, 0.5)], 4).is_none());
        // One past the pass's samples, which is where plain Metal ends the process.
        let refusal = forbidden_positions(&[at(0.25, 0.5); 5], 4)
            .expect("five positions in a pass of four samples");
        assert_eq!(refused_as(&refusal), "MorePositionsThanSamples");
        assert!(forbidden_positions(&four(0.25), 2).is_some());
        assert!(forbidden_positions(&[at(0.5, 0.5)], 0).is_some());
        // A coordinate outside [0, 1), on either axis and at either end.
        for outside in [
            at(1.0, 0.5),
            at(-0.1, 0.5),
            at(0.5, 1.0),
            at(0.5, 0.0f32.next_down()),
            at(f32::NAN, 0.5),
        ] {
            let refusal = forbidden_positions(&[outside; 4], 4)
                .unwrap_or_else(|| panic!("({}, {}) is outside the pixel", outside.x, outside.y));
            assert_eq!(
                refused_as(&refusal),
                "SamplePositionOutsideThePixel",
                "({}, {})",
                outside.x,
                outside.y
            );
        }
        // The count is read first, because a shape that is both is the fatal one.
        let refusal = forbidden_positions(&[at(1.0, 0.5); 5], 4).expect("both");
        assert_eq!(refused_as(&refusal), "MorePositionsThanSamples");
    }

    /// A pass keys each step by its call name and then its parameters, so adding a variant
    /// renumbers nothing: a pass of the steps the other cases use fingerprints to the same bytes
    /// whether or not this module's four variants exist.
    #[test]
    fn a_step_contributes_its_name_and_its_parameters_and_no_discriminant() {
        let steps = vec![
            RenderStep::fragment_buffer(handle(), 1),
            RenderStep::triangle(),
        ];
        let mut expected = Vec::new();
        for step in &steps {
            expected.extend(step.call().as_bytes());
            expected.extend(step.parameters());
        }
        let pass = RenderPass::clearing(Vec::new()).drawing(steps);
        assert!(pass.words().ends_with(&expected));
    }
}
