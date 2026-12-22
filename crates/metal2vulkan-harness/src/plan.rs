//! A workload as data: what a [`Session`](crate::run::Session) makes, the calls of one run, what
//! the first run must leave in the buffers, and which buffers runtimes compare.

use crate::{Result, Size, Storage};
use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
use metal2vulkan::metal::{
    DataType, PixelFormat, SamplerAddressMode, SamplerMinMagFilter, TextureType, TextureUsage,
};
use metal2vulkan::pipeline::{FunctionDescriptor, LinkedFunction, LinkedFunctions};
use std::ops::Range;
use std::path::PathBuf;

/// One workload.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Its name in reports.
    pub name: String,
    /// The library its kernels are in.
    pub library: Source,
    /// The buffers it makes, in order; dispatches, expectations and outputs name them by index.
    pub buffers: Vec<BufferPlan>,
    /// The textures it makes, in order; dispatches and expectations name them by index.
    pub textures: Vec<TexturePlan>,
    /// The dispatches of one run, in order, cut into command buffers ([`per_command_buffer`]) and
    /// those into compute encoders ([`per_encoder`]).
    ///
    /// [`per_command_buffer`]: Self::per_command_buffer
    /// [`per_encoder`]: Self::per_encoder
    pub dispatches: Vec<Dispatch>,
    /// How many dispatches each command buffer of a run holds, its command buffers committed in
    /// order; `None`: one command buffer holds them all.
    pub per_command_buffer: Option<usize>,
    /// How many dispatches each compute encoder of a command buffer holds, its encoders ended in
    /// order; `None`: one encoder holds the command buffer's. A binding stays set for the
    /// dispatches after it in its encoder, not in the next.
    pub per_encoder: Option<usize>,
    /// Whether each command buffer of its timed runs takes a completed handler
    /// (`addCompletedHandler:`) that times it from just before its `commit` until the handler
    /// runs: its commit-to-complete time ([`Report::commit_us`]). The others take no handler.
    ///
    /// [`Report::commit_us`]: crate::run::Report::commit_us
    pub commit_to_complete: bool,
    /// Whether its runs are a program's frames, timed as a program sees them (with
    /// [`commit_to_complete`](Self::commit_to_complete)): their throughput, two runs in flight,
    /// from one run's last completed handler to the next's ([`Report::throughput_us`]), is its
    /// matrix time ([`run::matrix_time`]), and their latency from idle, one run in flight, from
    /// its first `commit` to its last completed handler ([`Report::from_idle_us`]), is a row of
    /// its own.
    ///
    /// [`Report::throughput_us`]: crate::run::Report::throughput_us
    /// [`Report::from_idle_us`]: crate::run::Report::from_idle_us
    /// [`run::matrix_time`]: crate::run::matrix_time
    pub frames: bool,
    /// Where set, the device decides the plan's size: this plan is the workload at its base size,
    /// which the harness times first on the first runtime that runs it, then runs on every
    /// runtime at the size [`Scaled`] chooses from that time ([`run::run_each`]).
    ///
    /// [`run::run_each`]: crate::run::run_each
    pub scaled: Option<Scaled>,
    /// What the first run must leave in its buffers: a CPU reference.
    pub expect: Vec<Expect>,
    /// What the first run must leave in its textures: a CPU reference.
    pub expect_textures: Vec<TextureExpect>,
    /// The buffers whose contents after the first run each runtime's must match the first
    /// runtime's, for a workload with no CPU reference.
    pub outputs: Vec<Output>,
}

/// A workload whose size follows the device: `build(size)` is the workload at `size` (a count of
/// rounds, or anything its time grows in proportion to). Timed at `base`, it runs at `base`
/// times the power of two, at most [`Scaled::MOST_DOUBLINGS`] doublings, that brings one command
/// buffer's GPU time nearest `target_us` by ratio: a rule of the time it measured alone, the same
/// on every device.
#[derive(Clone, Copy, Debug)]
pub struct Scaled {
    /// The workload at a size.
    pub build: fn(u32) -> Plan,
    /// The size timed first.
    pub base: u32,
    /// The GPU time of one command buffer to size it to, in microseconds.
    pub target_us: f64,
}

impl Scaled {
    /// The most doublings of `base` [`Scaled::size`] takes.
    pub const MOST_DOUBLINGS: u32 = 10;

    /// The size for a command buffer that took `base_us` of GPU time at `base`: `base` times
    /// 2^k, k the nearest whole number to log2(`target_us` / `base_us`) within 0 and
    /// [`Scaled::MOST_DOUBLINGS`]; `base` where no time was measured (`base_us` not above 0).
    pub fn size(&self, base_us: f64) -> u32 {
        if base_us.is_nan() || base_us <= 0.0 {
            return self.base;
        }
        let doublings = (self.target_us / base_us).log2().round();
        self.base << (doublings.clamp(0.0, f64::from(Self::MOST_DOUBLINGS)) as u32)
    }
}

/// Where a plan's kernels are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The authored workloads' library (`crate::authored`).
    Authored,
    /// The render library (`crate::authored::render_library_air`): `colored_vertex` and
    /// `colored_fragment`.
    Render,
    /// A metallib file.
    Metallib(PathBuf),
}

/// One buffer of a plan.
#[derive(Clone, Debug)]
pub struct BufferPlan {
    /// Its length in bytes: a multiple of 16, the harness's transfer unit.
    pub length: u64,
    /// Its storage mode.
    pub storage: Storage,
    /// The bytes it starts with, `length` of them: for `Shared` storage written through
    /// `contents`, for `Private` copied in from a `Shared` buffer by the harness's own kernel.
    /// `None`: as `newBufferWithLength:` made it.
    pub contents: Option<Vec<u8>>,
    /// The range the CPU writes again before each run, with the buffer's starting bytes there
    /// (zero where it has none), and marks with `didModifyRange:` where `Managed`: a program's
    /// update of a buffer before each frame. A `Shared` or `Managed` buffer's alone.
    pub modified: Option<Range<u64>>,
}

impl BufferPlan {
    /// What is wrong with its modified range, if anything.
    pub fn modify_problem(&self) -> Option<String> {
        let range = self.modified.as_ref()?;
        if self.storage == Storage::Private {
            return Some("the CPU writes no private buffer".to_owned());
        }
        if range.is_empty() || range.end > self.length {
            return Some(format!(
                "its modified range {range:?} is not within its {} bytes",
                self.length
            ));
        }
        None
    }
}

/// `function` with `private` linked as its private functions
/// (`linkedFunctions.privateFunctions`), each with its constants and specialized as it was made.
pub(crate) fn with_private(
    function: FunctionDescriptor,
    private: &[FunctionDescriptor],
) -> FunctionDescriptor {
    let linked = private.iter().fold(LinkedFunctions::new(), |linked, made| {
        let mut function = LinkedFunction::new(made.function.clone());
        function.constants = made.constants.clone();
        function.specialized = made.specialized;
        linked.with_private_function(function)
    });
    function.with_linked(linked)
}

/// One texture of a plan: its `MTLTextureDescriptor` (one level, the default swizzle and CPU
/// cache mode), what makes it, and what it starts with.
#[derive(Clone, Debug)]
pub struct TexturePlan {
    /// `textureType`: 2D, or a 2D array.
    pub texture_type: TextureType,
    /// `pixelFormat`: one of those whose element size the harness knows ([`element_bytes`]).
    pub pixel_format: PixelFormat,
    /// Its width in texels.
    pub width: u32,
    /// Its height in texels.
    pub height: u32,
    /// `arrayLength`: 1 for a 2D texture.
    pub array_length: u32,
    /// `sampleCount`: 1, or more for a `Type2DMultisample` texture, which only a draw renders
    /// into and only its pass's resolve reads ([`Grid::Draw`]).
    pub sample_count: u32,
    /// `usage`.
    pub usage: TextureUsage,
    /// `storageMode`.
    pub storage: Storage,
    /// What makes it.
    pub source: TextureSource,
    /// The texels it starts with, row by row, four `float`s each, written in by the harness's own
    /// kernel (`texels_in`) from a `Shared` buffer: a texture of the authored shape alone
    /// ([`TexturePlan::rgba16_float`]).
    pub texels: Option<Vec<f32>>,
    /// The bytes it starts with, slice by slice, rows tightly packed, written by
    /// `replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:`: a `Shared` or
    /// `Managed` texture's alone, as the CPU writes no `Private` one. With neither `texels` nor
    /// `bytes`, it is as made: Metal leaves a new texture's contents undefined.
    pub bytes: Option<Vec<u8>>,
}

impl TexturePlan {
    /// The authored workloads' texture: 2D, `RGBA16Float`, `Private`, of `ShaderRead |
    /// ShaderWrite` usage, made by the device, starting with `texels` where given. Its width and
    /// height are multiples of 16, the harness's texel kernels' threadgroups.
    pub fn rgba16_float(width: u32, height: u32, texels: Option<Vec<f32>>) -> TexturePlan {
        TexturePlan {
            texture_type: TextureType::Type2D,
            pixel_format: PixelFormat::RGBA16Float,
            width,
            height,
            array_length: 1,
            sample_count: 1,
            usage: TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
            storage: Storage::Private,
            source: TextureSource::Plain,
            texels,
            bytes: None,
        }
    }

    /// The bytes of one row of its texels, rows tightly packed; `None` for a format whose element
    /// size the harness does not know.
    pub fn row_bytes(&self) -> Option<u64> {
        element_bytes(self.pixel_format).map(|element| u64::from(element) * u64::from(self.width))
    }

    /// The bytes of all its texels, slice by slice, rows tightly packed: `bytes`' length.
    pub fn byte_length(&self) -> Option<u64> {
        self.row_bytes()
            .map(|row| row * u64::from(self.height) * u64::from(self.array_length))
    }

    /// What is wrong with it, if anything; `texels_move` where the harness's texel kernels move
    /// its texels in or out (its `texels`, or an expectation of the plan's).
    pub fn problem(&self, texels_move: bool) -> Option<String> {
        let (width, height, slices) = (self.width, self.height, self.array_length);
        if width == 0 || height == 0 || slices == 0 {
            return Some(format!("its size {width}x{height}x{slices} is empty"));
        }
        let over_buffer = matches!(self.source, TextureSource::Buffer { .. });
        if over_buffer || self.texture_type == TextureType::TextureBuffer {
            let moved = texels_move || self.texels.is_some() || self.bytes.is_some();
            let one_row = (height, slices, self.sample_count) == (1, 1, 1);
            if !(over_buffer && self.texture_type == TextureType::TextureBuffer && one_row)
                || moved
                || self.row_bytes().is_none()
            {
                return Some(
                    "a texture buffer is a view of a plan buffer's bytes of a format whose \
                     element size the harness knows, one row of one slice and sample, whose \
                     texels the buffer's contents hold"
                        .to_owned(),
                );
            }
            return None;
        }
        match (self.texture_type, slices, self.sample_count) {
            (TextureType::Type2D, 1, 1) | (TextureType::Type2DArray, _, 1) => {}
            (TextureType::Type2DMultisample, 1, 2..) => {
                if texels_move || self.texels.is_some() || self.bytes.is_some() {
                    return Some(
                        "a multisample texture's texels are a draw's alone: no kernel or CPU \
                         write moves them"
                            .to_owned(),
                    );
                }
                return None;
            }
            (kind, _, samples) => {
                return Some(format!(
                    "a {kind:?} texture of {slices} slices and {samples} samples: the harness \
                     makes 2D textures and 2D arrays of one sample, and 2D multisample textures \
                     of more"
                ))
            }
        }
        if self.source == TextureSource::OverBuffer && self.texture_type != TextureType::Type2D {
            return Some("a texture over a buffer is 2D, as Metal requires".to_owned());
        }
        let Some(length) = self.byte_length() else {
            return Some(format!(
                "format {:?} is not one the harness knows the size of",
                self.pixel_format
            ));
        };
        if let Some(bytes) = &self.bytes {
            if self.storage == Storage::Private || self.texels.is_some() {
                return Some(
                    "its bytes are written by the CPU, which writes no private texture and none \
                     the texel kernel writes"
                        .to_owned(),
                );
            }
            if bytes.len() as u64 != length {
                return Some(format!("it has {} bytes, not {length}", bytes.len()));
            }
        }
        if !(texels_move || self.texels.is_some()) {
            return None;
        }
        if width % 16 != 0 || height % 16 != 0 {
            return Some(format!(
                "its size {width}x{height} is not in whole 16x16 tiles"
            ));
        }
        let authored = TexturePlan::rgba16_float(width, height, None);
        if (self.texture_type, self.pixel_format, slices, self.source)
            != (
                authored.texture_type,
                authored.pixel_format,
                1,
                authored.source,
            )
            || !self.usage.contains(authored.usage)
        {
            return Some(
                "its texels move through the harness's texel kernels, which take a 2D \
                 RGBA16Float texture of ShaderRead and ShaderWrite usage that the device made"
                    .to_owned(),
            );
        }
        match &self.texels {
            Some(texels) if texels.len() as u64 != 4 * u64::from(width) * u64::from(height) => {
                Some(format!(
                    "it has {} floats of texels for {width}x{height}",
                    texels.len()
                ))
            }
            _ => None,
        }
    }
}

/// What makes a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureSource {
    /// `newTextureWithDescriptor:` of the device.
    Plain,
    /// `newTextureWithDescriptor:` of an automatic heap of its own, of its storage mode, as large
    /// as `heapTextureSizeAndAlignWithDescriptor:` says.
    Heap,
    /// `newTextureWithDescriptor:offset:bytesPerRow:` of a buffer of its own, of its storage
    /// mode, at offset 0, its rows `minimumLinearTextureAlignmentForPixelFormat:` apart: 2D.
    OverBuffer,
    /// `newTextureWithDescriptor:offset:bytesPerRow:` of the plan's buffer `buffer`, by index, at
    /// offset 0, its row its width's bytes: a texture buffer (`MTLTextureTypeTextureBuffer`), a
    /// view of the buffer's bytes, of the buffer's storage.
    Buffer {
        /// The buffer, by index.
        buffer: usize,
    },
    /// `newTextureViewWithPixelFormat:textureType:levels:slices:` of an earlier texture of the
    /// plan, `parent` by index: its format, its one level, and its slices from `slice`, as many
    /// as the view's array length. The view's format, extent, usage and storage are its parent's.
    View {
        /// The parent, by index.
        parent: usize,
        /// The view's first slice in the parent.
        slice: u32,
    },
}

/// The bytes of one element of `pixel_format`, for the formats a description takes, Metal's
/// sizes: the uncompressed color formats recorded workloads bind.
pub fn element_bytes(pixel_format: PixelFormat) -> Option<u32> {
    use PixelFormat as F;
    Some(match pixel_format {
        F::R8Unorm => 1,
        F::R16Unorm | F::B5G6R5Unorm => 2,
        F::R32Uint | F::RG16Unorm | F::RGBA8Unorm | F::RGBA8UnormSRGB | F::RGBA8Uint => 4,
        F::BGRA8Unorm => 4,
        F::RGBA16Float | F::RGBA16Unorm => 8,
        F::RGBA32Float => 16,
        _ => return None,
    })
}

/// A sampler state's filter: its `minFilter` and `magFilter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// `MTLSamplerMinMagFilterNearest`.
    Nearest,
    /// `MTLSamplerMinMagFilterLinear`.
    Linear,
}

/// A sampler state's descriptor: its `minFilter` and `magFilter`, one address mode on every axis,
/// and whether its coordinates are normalized; the rest Metal's defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerPlan {
    /// Its min and mag filter.
    pub filter: Filter,
    /// `sAddressMode`, `tAddressMode` and `rAddressMode`.
    pub address: SamplerAddressMode,
    /// `normalizedCoordinates`.
    pub normalized: bool,
}

impl SamplerPlan {
    /// The authored workloads' sampler state: `filter`, normalized coordinates, each address
    /// mode clamped to the edge.
    pub fn clamped(filter: Filter) -> SamplerPlan {
        SamplerPlan {
            filter,
            address: SamplerAddressMode::ClampToEdge,
            normalized: true,
        }
    }

    /// Its descriptor, as the runtime takes it.
    pub(crate) fn descriptor(self) -> SamplerDescriptor {
        let filter = match self.filter {
            Filter::Nearest => SamplerMinMagFilter::Nearest,
            Filter::Linear => SamplerMinMagFilter::Linear,
        };
        let mut descriptor = SamplerDescriptor::new();
        descriptor.min_filter = filter;
        descriptor.mag_filter = filter;
        descriptor.s_address_mode = self.address;
        descriptor.t_address_mode = self.address;
        descriptor.r_address_mode = self.address;
        descriptor.normalized_coordinates = self.normalized;
        descriptor
    }
}

/// One dispatch: the calls an encoder makes for it. The pipeline state is set where it differs
/// from the dispatch before's; bindings stay set for the dispatches after, as Metal's do.
#[derive(Clone, Debug)]
pub struct Dispatch {
    /// The kernel's name in the plan's library.
    pub function: String,
    /// The values of the kernel's function constants, by index; none where it declares none.
    pub constants: Vec<Constant>,
    /// The functions its pipeline links as private functions (`linkedFunctions.privateFunctions`),
    /// by name in the plan's library, each made with `constants` as the kernel is.
    pub linked: Vec<String>,
    /// The blit commands before the dispatch and its bindings, in order, in a blit encoder of
    /// their own: the compute encoder before them ends there, so no binding before them reaches
    /// the dispatch.
    pub blits: Vec<Blit>,
    /// The binding calls before the dispatch, in order.
    pub bindings: Vec<Binding>,
    /// The dispatch call.
    pub grid: Grid,
}

/// A blit command before a dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Blit {
    /// `copyFromTexture:...toTexture:...`.
    Texture(TextureCopy),
    /// `copyFromBuffer:...toTexture:...`.
    FromBuffer(BufferCopy),
    /// `copyFromTexture:...toBuffer:...`.
    ToBuffer(BufferCopy),
    /// `fillBuffer:range:value:`.
    Fill(Fill),
    /// `synchronizeResource:` of one of the plan's buffers, by index.
    Synchronize(usize),
}

impl Blit {
    /// Why the command is not one Metal takes among `buffers` and `textures`, if it is not.
    pub fn problem(&self, buffers: &[BufferPlan], textures: &[TexturePlan]) -> Option<String> {
        match self {
            Blit::Texture(copy) => copy.problem(textures),
            Blit::FromBuffer(copy) | Blit::ToBuffer(copy) => copy.problem(buffers, textures),
            Blit::Fill(fill) => fill.problem(buffers),
            &Blit::Synchronize(buffer) => match buffers.get(buffer) {
                None => Some(format!("buffer {buffer} is not made before it")),
                Some(made) if made.storage != Storage::Managed => Some(format!(
                    "buffer {buffer} is not managed, and Metal's validation stops a synchronize \
                     of it"
                )),
                Some(_) => None,
            },
        }
    }
}

/// Why `size` texels at `origin` of `slice` of `texture` are not inside it, if they are not: a
/// texture the plan lacks, a slice past its array, or a region outside it.
fn region_problem(
    textures: &[TexturePlan],
    texture: usize,
    slice: u32,
    origin: [u32; 2],
    size: [u32; 2],
) -> Option<String> {
    let Some(made) = textures.get(texture) else {
        return Some(format!("texture {texture} is not made before it"));
    };
    if slice >= made.array_length {
        return Some(format!(
            "texture {texture} has {} slices, not slice {slice}",
            made.array_length
        ));
    }
    let fits =
        |at: u32, size: u32, extent: u32| at.checked_add(size).is_some_and(|end| end <= extent);
    (!(fits(origin[0], size[0], made.width) && fits(origin[1], size[1], made.height)))
        .then(|| format!("the region at {origin:?} of {size:?} is outside texture {texture}"))
}

/// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:`
/// `destinationSlice:destinationLevel:destinationOrigin:` or `copyFromTexture:sourceSlice:`
/// `sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:`
/// `destinationBytesPerImage:` between one of the plan's buffers and level 0 of one of its
/// textures, a region one texel deep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferCopy {
    /// The buffer, by index.
    pub buffer: usize,
    /// The region's first byte in it.
    pub offset: u64,
    /// From one row's first byte to the next's.
    pub bytes_per_row: u64,
    /// From one image's first byte to the next's, as the call passes it.
    pub bytes_per_image: u64,
    /// The texture, by index.
    pub texture: usize,
    /// Its slice.
    pub slice: u32,
    /// The region's origin in it, x and y.
    pub origin: [u32; 2],
    /// The region's width and height.
    pub size: [u32; 2],
}

impl BufferCopy {
    /// Why the copy is not one Metal takes between `buffers` and `textures`, if it is not: a
    /// buffer or texture the plan lacks, a slice or region outside the texture, an empty region,
    /// an offset or a row stride of no whole texels, rows closer than the region's, or a region
    /// past the buffer's end, as Metal's validation stops them.
    pub fn problem(&self, buffers: &[BufferPlan], textures: &[TexturePlan]) -> Option<String> {
        if let Some(problem) =
            region_problem(textures, self.texture, self.slice, self.origin, self.size)
        {
            return Some(problem);
        }
        let Some(buffer) = buffers.get(self.buffer) else {
            return Some(format!("buffer {} is not made before it", self.buffer));
        };
        if self.size.contains(&0) {
            return Some("the region is empty".to_owned());
        }
        let format = textures[self.texture].pixel_format;
        let Some(element) = element_bytes(format) else {
            return Some(format!("the harness knows no element size of {format:?}"));
        };
        let element = u64::from(element);
        let row = u64::from(self.size[0]) * element;
        let rows = u64::from(self.size[1]);
        if !self.offset.is_multiple_of(element)
            || (rows > 1
                && (!self.bytes_per_row.is_multiple_of(element) || self.bytes_per_row < row))
        {
            return Some(format!(
                "an offset of {} and rows {} bytes apart are not whole rows of {row} bytes of \
                 {format:?} texels",
                self.offset, self.bytes_per_row
            ));
        }
        let end = self.offset + (rows - 1) * self.bytes_per_row + row;
        (end > buffer.length).then(|| {
            format!(
                "the region's bytes end at {end}, past buffer {}'s {}",
                self.buffer, buffer.length
            )
        })
    }
}

/// `fillBuffer:range:value:` of one of the plan's buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fill {
    /// The buffer, by index.
    pub buffer: usize,
    /// The bytes filled.
    pub range: Range<u64>,
    /// The byte.
    pub value: u8,
}

impl Fill {
    /// Why the fill is not one Metal takes in `buffers`, if it is not: a buffer the plan lacks,
    /// an empty range, or one past the buffer's end.
    pub fn problem(&self, buffers: &[BufferPlan]) -> Option<String> {
        let Some(buffer) = buffers.get(self.buffer) else {
            return Some(format!("buffer {} is not made before it", self.buffer));
        };
        let Range { start, end } = self.range;
        (start >= end || end > buffer.length).then(|| {
            format!(
                "a fill of {start}..{end} is empty or past buffer {}'s {} bytes",
                self.buffer, buffer.length
            )
        })
    }
}

/// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:`
/// `destinationSlice:destinationLevel:destinationOrigin:` between level 0 of two of the plan's
/// textures (each has one level), a region one texel deep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureCopy {
    /// The source texture, by index.
    pub source: usize,
    /// Its slice.
    pub source_slice: u32,
    /// The region's origin in it, x and y.
    pub source_origin: [u32; 2],
    /// The region's width and height.
    pub size: [u32; 2],
    /// The destination texture, by index.
    pub destination: usize,
    /// Its slice.
    pub destination_slice: u32,
    /// Where the region lands in it, x and y.
    pub destination_origin: [u32; 2],
}

impl TextureCopy {
    /// Why the copy is not one Metal takes between `textures`, if it is not: a texture the plan
    /// lacks, two pixel formats (Metal's validation requires one), or a slice or region outside
    /// either texture.
    pub fn problem(&self, textures: &[TexturePlan]) -> Option<String> {
        let sides = [
            (self.source, self.source_slice, self.source_origin),
            (
                self.destination,
                self.destination_slice,
                self.destination_origin,
            ),
        ];
        for (texture, slice, origin) in sides {
            if let Some(problem) = region_problem(textures, texture, slice, origin, self.size) {
                return Some(problem);
            }
        }
        let formats = (
            textures[self.source].pixel_format,
            textures[self.destination].pixel_format,
        );
        (formats.0 != formats.1).then(|| {
            format!(
                "a copy from {:?} to {:?}: Metal copies between textures of one pixel format",
                formats.0, formats.1
            )
        })
    }
}

/// A function constant's value, as `setConstantValue:type:atIndex:` takes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constant {
    /// The constant's index.
    pub index: u32,
    /// Its `MTLDataType`, raw.
    pub data_type: u32,
    /// Its bytes.
    pub value: Vec<u8>,
}

/// `constants` as the translator's `MTLFunctionConstantValues`, which the runtime takes.
pub(crate) fn values(constants: &[Constant]) -> Result<FunctionConstantValues> {
    let mut values = FunctionConstantValues::defaults();
    for constant in constants {
        let data_type = DataType::try_from(constant.data_type)?;
        let value = FunctionConstantValue::new(data_type, constant.value.as_slice());
        values = values.with_index(constant.index, value);
    }
    Ok(values)
}

/// A binding call.
#[derive(Clone, Debug)]
pub enum Binding {
    /// `setBuffer:offset:atIndex:` of the plan's buffer `buffer`.
    Buffer {
        /// The argument table index.
        index: u32,
        /// The plan's buffer.
        buffer: usize,
        /// The offset in it.
        offset: u64,
    },
    /// `setBytes:length:atIndex:`.
    Bytes {
        /// The argument table index.
        index: u32,
        /// The bytes.
        bytes: Vec<u8>,
    },
    /// `setTexture:atIndex:` of the plan's texture `texture`.
    Texture {
        /// The texture table index.
        index: u32,
        /// The plan's texture.
        texture: usize,
    },
    /// An argument buffer that holds the resource ID of the plan's texture `texture` alone, bound
    /// at `index`, and what makes the texture resident: `useHeap:` of the heap the plan's buffer
    /// `heap` lies in, the texture's bytes, or `useResource:usage:` of the texture, read, where it
    /// is none.
    TextureHandle {
        /// The buffer table index of the argument buffer.
        index: u32,
        /// The plan's texture.
        texture: usize,
        /// The plan's buffer whose heap is declared.
        heap: Option<usize>,
    },
    /// `setSamplerState:atIndex:` of a sampler state of `sampler`, made once per plan.
    Sampler {
        /// The sampler table index.
        index: u32,
        /// Its descriptor.
        sampler: SamplerPlan,
    },
    /// `setThreadgroupMemoryLength:atIndex:`.
    ThreadgroupMemory {
        /// The threadgroup memory index.
        index: u32,
        /// Its length in bytes: a multiple of 16, as Metal requires.
        length: u32,
    },
}

/// A dispatch call, or a draw.
#[derive(Clone, Copy, Debug)]
pub enum Grid {
    /// `dispatchThreadgroups:threadsPerThreadgroup:`.
    Threadgroups {
        /// Threadgroups per grid.
        groups: Size,
        /// Threads per threadgroup.
        threads: Size,
    },
    /// `dispatchThreads:threadsPerThreadgroup:`.
    Threads {
        /// Threads per grid.
        threads: Size,
        /// Threads per threadgroup.
        per_group: Size,
    },
    /// `drawPrimitives:vertexStart:vertexCount:` of triangles from vertex 0, in a render encoder
    /// whose one colour attachment is the plan's texture `target`, cleared to zero as the pass
    /// starts, and stored as it ends, or resolved into the plan's texture `resolve` where given
    /// (`MTLStoreActionMultisampleResolve`): consecutive draws into one target share one pass. The
    /// step's function is the vertex function, its render pipeline state `fragment`'s too, drawing
    /// into `target`'s format and sample count with Metal's defaults otherwise; its bindings are
    /// the vertex function's buffers
    /// (`setVertexBuffer:offset:atIndex:`) and the fragment function's textures
    /// (`setFragmentTexture:atIndex:`), and a draw binds nothing else.
    Draw {
        /// The fragment function's name in the plan's library.
        fragment: &'static str,
        /// The plan's texture it draws into, of `RenderTarget` usage.
        target: usize,
        /// The plan's texture the pass resolves `target` into: of `RenderTarget` usage, one
        /// sample, and `target`'s format and size, where `target` has more than one sample.
        resolve: Option<usize>,
        /// Its vertices.
        vertex_count: u32,
    },
}

impl Grid {
    /// Threadgroups of 256 threads in one dimension.
    pub fn groups_of_256(groups: u64) -> Grid {
        Grid::Threadgroups {
            groups: [groups, 1, 1],
            threads: [256, 1, 1],
        }
    }
}

/// What a buffer must hold after the first run.
#[derive(Clone, Debug)]
pub struct Expect {
    /// The plan's buffer.
    pub buffer: usize,
    /// Its contents from its start.
    pub values: Values,
}

/// What a texture must hold after the first run.
#[derive(Clone, Debug)]
pub struct TextureExpect {
    /// The plan's texture.
    pub texture: usize,
    /// Its texels from its first, row by row, four `float`s each, as the harness's own kernel
    /// reads them out (`texels_out`).
    pub values: Values,
}

/// A buffer whose contents after the first run runtimes compare.
#[derive(Clone, Copy, Debug)]
pub struct Output {
    /// The plan's buffer.
    pub buffer: usize,
    /// How its contents compare.
    pub comparison: Comparison,
}

/// How two runtimes' contents of a buffer compare.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Comparison {
    /// Each 32-bit word exactly.
    Exact,
    /// Each 32-bit word as a `float`, within `tolerance`; NaN matches NaN.
    Floats {
        /// The largest difference allowed.
        tolerance: f32,
    },
}

impl Comparison {
    /// The values `bytes` (little-endian) hold, as this comparison reads them.
    pub fn values(self, bytes: &[u8]) -> Values {
        let words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w));
        match self {
            Comparison::Exact => Values::Words(words.collect()),
            Comparison::Floats { tolerance } => Values::Floats {
                values: words.map(f32::from_bits).collect(),
                tolerance,
            },
        }
    }
}

/// Expected contents.
#[derive(Clone, Debug)]
pub enum Values {
    /// 32-bit words, each exactly.
    Words(Vec<u32>),
    /// `float`s, each within `tolerance` of its value, a NaN matching a NaN: the device's own
    /// arithmetic may differ from the CPU's, or another runtime's code, in its last bits.
    Floats {
        /// The values.
        values: Vec<f32>,
        /// The largest difference allowed.
        tolerance: f32,
    },
}

impl Values {
    /// The bytes the values cover.
    pub fn length(&self) -> u64 {
        let count = match self {
            Values::Words(words) => words.len(),
            Values::Floats { values, .. } => values.len(),
        };
        4 * count as u64
    }

    /// `Ok` where `bytes` (little-endian) holds the values; else how many differ and the first.
    pub fn compare(&self, bytes: &[u8]) -> Result<()> {
        let words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w));
        let (mut differ, mut first) = (0usize, None);
        let mut note = |index: usize, got: String, want: String| {
            differ += 1;
            first.get_or_insert((index, got, want));
        };
        match self {
            Values::Words(want) => {
                for (index, (got, &want)) in words.zip(want).enumerate() {
                    if got != want {
                        note(index, format!("{got:#x}"), format!("{want:#x}"));
                    }
                }
            }
            Values::Floats { values, tolerance } => {
                for (index, (got, &want)) in words.map(f32::from_bits).zip(values).enumerate() {
                    // The difference is false for a NaN on either side.
                    let within =
                        (got - want).abs() <= *tolerance || (got.is_nan() && want.is_nan());
                    if !within {
                        note(index, format!("{got}"), format!("{want} +- {tolerance}"));
                    }
                }
            }
        }
        match first {
            None => Ok(()),
            Some((index, got, want)) => Err(format!(
                "{differ} values differ; the first, [{index}], is {got}, not {want}"
            )
            .into()),
        }
    }
}

impl Plan {
    /// The command buffers of one run.
    pub fn command_buffers(&self) -> usize {
        (self.per_command_buffer).map_or(1, |per| self.dispatches.len().div_ceil(per))
    }

    /// Whether the harness's texel kernels move texels of the plan's: into a texture that starts
    /// with texels, or out of one the plan expects texels in.
    pub(crate) fn moves_texels(&self) -> bool {
        !self.expect_textures.is_empty() || self.textures.iter().any(|t| t.texels.is_some())
    }

    /// `Ok` where every index it names exists and every length is whole and agrees, and where
    /// its runs are frames only with their commit-to-complete times timed.
    pub fn validate(&self) -> Result<()> {
        let name = &self.name;
        if self.frames && !self.commit_to_complete {
            return Err(format!("{name}: its runs are frames, timed by their completed handlers, but its command buffers take none").into());
        }
        for (i, buffer) in self.buffers.iter().enumerate() {
            if buffer.length == 0 || buffer.length % 16 != 0 {
                return Err(format!(
                    "{name}: buffer {i}'s length {} is not a positive multiple of 16",
                    buffer.length
                )
                .into());
            }
            if let Some(problem) = buffer.modify_problem() {
                return Err(format!("{name}: buffer {i}: {problem}").into());
            }
            if let Some(contents) = &buffer.contents {
                if contents.len() as u64 != buffer.length {
                    return Err(format!(
                        "{name}: buffer {i} has {} bytes of contents for {}",
                        contents.len(),
                        buffer.length
                    )
                    .into());
                }
            }
        }
        for (i, texture) in self.textures.iter().enumerate() {
            let expected = self
                .expect_textures
                .iter()
                .any(|expect| expect.texture == i);
            if let Some(problem) = texture.problem(expected) {
                return Err(format!("{name}: texture {i}: {problem}").into());
            }
            if let TextureSource::Buffer { buffer } = texture.source {
                let fits = (self.buffers.get(buffer).zip(texture.row_bytes()))
                    .is_some_and(|(b, row)| row <= b.length);
                if !fits {
                    return Err(format!(
                        "{name}: texture {i} views buffer {buffer}, which the plan lacks or \
                         which is shorter than its texels"
                    )
                    .into());
                }
            }
        }
        let known = |buffer: usize| buffer < self.buffers.len();
        for (i, dispatch) in self.dispatches.iter().enumerate() {
            if let Grid::Draw {
                target, resolve, ..
            } = dispatch.grid
            {
                let renders = |t: &TexturePlan| t.usage.contains(TextureUsage::RENDER_TARGET);
                let Some(samples) = self.textures.get(target).filter(|t| renders(t)) else {
                    return Err(format!(
                        "{name}: dispatch {i} draws into texture {target}, which the plan lacks \
                         or made without RenderTarget usage"
                    )
                    .into());
                };
                if let Some(into) = resolve {
                    let fits = (self.textures.get(into)).is_some_and(|t| {
                        renders(t)
                            && t.sample_count == 1
                            && samples.sample_count > 1
                            && (t.pixel_format, t.width, t.height)
                                == (samples.pixel_format, samples.width, samples.height)
                    });
                    if !fits {
                        return Err(format!(
                            "{name}: dispatch {i} resolves texture {target} into texture {into}, \
                             which the plan lacks, or which is not a 1-sample RenderTarget \
                             texture of a multisample target's format and size"
                        )
                        .into());
                    }
                }
                let drawn = (dispatch.bindings.iter()).all(|binding| {
                    matches!(binding, Binding::Buffer { .. } | Binding::Texture { .. })
                });
                if !dispatch.blits.is_empty() || !drawn {
                    return Err(format!(
                        "{name}: dispatch {i} is a draw, which binds vertex buffers and fragment \
                         textures alone and takes no blit"
                    )
                    .into());
                }
            }
            for blit in &dispatch.blits {
                if let Some(problem) = blit.problem(&self.buffers, &self.textures) {
                    return Err(format!("{name}: dispatch {i}'s blit: {problem}").into());
                }
            }
            for binding in &dispatch.bindings {
                let (kind, at, count) = match binding {
                    Binding::Buffer { buffer, .. } => ("buffer", *buffer, self.buffers.len()),
                    Binding::TextureHandle {
                        heap: Some(buffer), ..
                    } if *buffer >= self.buffers.len() => ("buffer", *buffer, self.buffers.len()),
                    Binding::Texture { texture, .. } | Binding::TextureHandle { texture, .. } => {
                        ("texture", *texture, self.textures.len())
                    }
                    Binding::ThreadgroupMemory { length, .. } if length % 16 != 0 => {
                        return Err(format!(
                            "{name}: dispatch {i} sets a threadgroup memory length of {length}, \
                             not a multiple of 16"
                        )
                        .into());
                    }
                    Binding::Bytes { .. }
                    | Binding::Sampler { .. }
                    | Binding::ThreadgroupMemory { .. } => continue,
                };
                if at >= count {
                    return Err(format!(
                        "{name}: dispatch {i} binds {kind} {at}, which the plan lacks"
                    )
                    .into());
                }
            }
        }
        for expect in &self.expect {
            if !known(expect.buffer) {
                return Err(format!(
                    "{name}: an expectation names buffer {}, which the plan lacks",
                    expect.buffer
                )
                .into());
            }
            if expect.values.length() > self.buffers[expect.buffer].length {
                return Err(format!(
                    "{name}: buffer {} is shorter than its expected values",
                    expect.buffer
                )
                .into());
            }
        }
        for expect in &self.expect_textures {
            let Some(texture) = self.textures.get(expect.texture) else {
                return Err(format!(
                    "{name}: an expectation names texture {}, which the plan lacks",
                    expect.texture
                )
                .into());
            };
            if expect.values.length() > 16 * u64::from(texture.width) * u64::from(texture.height) {
                return Err(format!(
                    "{name}: texture {} is smaller than its expected values",
                    expect.texture
                )
                .into());
            }
        }
        for output in &self.outputs {
            if !known(output.buffer) {
                return Err(format!(
                    "{name}: an output names buffer {}, which the plan lacks",
                    output.buffer
                )
                .into());
            }
        }
        if self.scaled.is_some() && !self.outputs.is_empty() {
            return Err(format!(
                "{name}: a scaled plan checks by its expectations alone: its runtimes can run it at \
                 two sizes"
            )
            .into());
        }
        if self.dispatches.is_empty()
            || self.per_command_buffer == Some(0)
            || self.per_encoder == Some(0)
        {
            return Err(format!("{name}: its command buffers or encoders hold no dispatch").into());
        }
        Ok(())
    }
}

/// `count` words of SplitMix64 from `seed`, the low half of each output: the harness's inputs.
pub fn seeded_words(seed: u64, count: usize) -> Vec<u32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as u32
        })
        .collect()
}
