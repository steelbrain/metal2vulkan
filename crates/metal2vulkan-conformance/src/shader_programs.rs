//! Kernels whose shapes the translator once refused or answered wrongly, each compared with
//! Metal's own answer.
//!
//! A row may also run its functions by turns, each in a pass of its own of one command buffer, some of
//! them as the vertex or the fragment function of a draw ([`Turn`]).
//!
//! A case is a list of rows of one kind ([`crate::cases::shader_handles`],
//! [`crate::cases::shader_words`]), and a row is one compute pass: a
//! fixture's kernels in order over the row's buffers, textures and samplers, then the bytes of
//! each buffer and texture the row compares. A row states everything a run reads: the bytes of
//! each buffer, the words of each argument buffer (a texture, a sampler, an address or plain
//! bytes), what is bound where, the function constants and the grid. Metal makes nothing an
//! argument buffer names resident, so the pass declares each such resource (`useResource:`).
//!
//! **The textures** ([`Image`]) hold integers a `half` holds exactly, so that every device's read,
//! nearest sample, sum and product is exact and every answer compares byte for byte. **The
//! samplers** ([`State`]) are nearest, and differ in their address mode or coordinates.
//!
//! Nothing here can fault a GPU: small dispatches, bounded loops, every pointer and handle a
//! kernel follows one the row supplied, and words a kernel leaves undefined are cleared before
//! they are recorded ([`Buffer::except`]).

use crate::allowance::Allowance;
use crate::case::{
    made, Abort, ArgumentSlot, Case, Failure, Handle, Input, Linking, MetalSource, SamplerSpec,
    Side, StageInput,
};
use crate::cases::textures_by_lot::textured;
use crate::cases::textures_written_by_lot::stored;
use crate::compute_pass::{
    ComputePass, ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::function_facts::ConstantValue;
use crate::recording::ShaderRef;
use crate::render::{
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, StepResource,
};
use crate::replay::notice_allowance;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, RenderStages, ResourceUsage, SamplerAddressMode, TextureType,
    TextureUsage,
};

/// One case: its rows, and the notices the runtime announces for them.
#[derive(Clone, Copy)]
pub struct ShaderPrograms {
    pub name: &'static str,
    pub rows: fn() -> Vec<Row>,
    pub allowances: fn() -> Vec<Allowance>,
}

/// The notice of a kernel whose threads meet again behind a branch or a loop, on a device without
/// maximal reconvergence.
pub fn reconvergence_notice() -> Vec<Allowance> {
    vec![notice_allowance(Degradation::DeviceReconvergence.code())]
}

/// One compute pass, and what is compared after it.
#[derive(Clone, Debug)]
pub struct Row {
    /// The row's site.
    pub name: String,
    /// The fixture, by the name [`Fixture::name`] takes.
    fixture: &'static str,
    /// The kernels, dispatched in order under the same bindings.
    entries: &'static [&'static str],
    /// The visible functions the kernels call, where they call any.
    linked: Option<Linked>,
    /// The functions of a second library they call.
    also_linked: Option<Linked>,
    /// The fixture of the dynamic library the kernels' own was linked against, where it was, and the
    /// pipeline's `maxCallStackDepth`.
    dynamic: Option<(&'static str, u32)>,
    /// The values the kernels are specialized with, which may be none; `None` for kernels without a
    /// function constant.
    constants: Option<Vec<ConstantValue>>,
    stage_input: Option<StageInput>,
    buffers: Vec<Buffer>,
    textures: Vec<(u32, Image)>,
    samplers: Vec<(u32, State)>,
    /// The bytes of `[[threadgroup(0)]]`, or 0 for a kernel without it.
    threadgroup: u32,
    /// `setImageblockWidth:height:`, for a kernel with an imageblock.
    imageblock: Option<[u32; 2]>,
    grid: [u32; 3],
    threads: [u32; 3],
    /// The passes of a row that has several, in order; none for one whose kernels one pass runs.
    turns: Vec<Turn>,
    /// How many common cases' time the row takes, where it takes more than one's ([`Case::cost`]).
    cost: u32,
}

/// The stage whose function a turn runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// A vertex function that answers nothing: a vertex a thread of the row, drawn as points and not
    /// rasterized.
    Vertex,
    /// A fragment function that answers nothing: a pixel a thread, eight a row, covered by the two
    /// triangles of the fixture's vertex function `covers`.
    Fragment,
    Kernel,
}

/// One pass of a row: a function, and what it is bound, which is what it uses alone, as Metal's
/// validation stops a program that binds more.
#[derive(Clone, Debug)]
pub struct Turn {
    pub stage: Stage,
    pub entry: &'static str,
    /// The indices, each one a buffer of the row is bound at.
    pub buffers: Vec<u32>,
    pub textures: Vec<(u32, Image)>,
    pub samplers: Vec<(u32, State)>,
}

/// The vertex function that covers a target, which a fixture whose fragment functions a row runs has.
const COVERS: &str = "covers";
/// The pixels of a row of a target, and the threads they stand for.
const ACROSS: u32 = 8;

/// A resource a turn is bound, or told of.
enum Bound {
    Buffer(Handle, u64, u32),
    Texture(Handle, u32),
    Sampler(Handle, u32),
    Used(PassResource, bool),
}

impl Bound {
    /// The call that binds it to a kernel.
    fn of_kernel(self) -> ComputeStep {
        match self {
            Bound::Buffer(buffer, offset, index) => ComputeStep::Buffer {
                buffer,
                offset,
                index,
            },
            Bound::Texture(texture, index) => ComputeStep::Texture { texture, index },
            Bound::Sampler(sampler, index) => ComputeStep::Sampler { sampler, index },
            Bound::Used(resource, written) => ComputeStep::UseResource {
                resource,
                usage: match written {
                    true => USAGE_READ | USAGE_WRITE,
                    false => USAGE_READ,
                },
            },
        }
    }

    /// The call that binds it to the function of a draw.
    fn of_draw(self, vertex: bool) -> RenderStep {
        match (self, vertex) {
            (Bound::Buffer(buffer, offset, index), true) => RenderStep::VertexBuffer {
                buffer,
                offset,
                index,
            },
            (Bound::Buffer(buffer, offset, index), false) => RenderStep::FragmentBuffer {
                buffer,
                offset,
                index,
            },
            (Bound::Texture(texture, index), true) => RenderStep::VertexTexture { texture, index },
            (Bound::Texture(texture, index), false) => {
                RenderStep::FragmentTexture { texture, index }
            }
            (Bound::Sampler(sampler, index), true) => RenderStep::VertexSampler { sampler, index },
            (Bound::Sampler(sampler, index), false) => {
                RenderStep::FragmentSampler { sampler, index }
            }
            (Bound::Used(resource, written), _) => RenderStep::UseResourceInStages {
                resource: match resource {
                    PassResource::Buffer(buffer) => StepResource::Buffer(buffer),
                    PassResource::Texture(texture) => StepResource::Texture(texture),
                    PassResource::Commands(commands) => StepResource::Commands(commands),
                },
                usage: match written {
                    true => ResourceUsage::READ | ResourceUsage::WRITE,
                    false => ResourceUsage::READ,
                },
                stages: match vertex {
                    true => RenderStages::VERTEX,
                    false => RenderStages::FRAGMENT,
                },
            },
        }
    }
}

impl Row {
    /// `threads` threads of `entries` in one threadgroup.
    pub fn new(
        name: impl Into<String>,
        fixture: &'static str,
        entries: &'static [&'static str],
        threads: u32,
    ) -> Self {
        Self {
            name: name.into(),
            fixture,
            entries,
            linked: None,
            also_linked: None,
            dynamic: None,
            constants: None,
            stage_input: None,
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            threadgroup: 0,
            imageblock: None,
            grid: [threads, 1, 1],
            threads: [threads, 1, 1],
            turns: Vec::new(),
            cost: 0,
        }
    }

    /// The row with the functions of another fixture, of the same names.
    pub fn of_fixture(mut self, fixture: &'static str) -> Self {
        self.fixture = fixture;
        self
    }

    /// The row whose functions run by `turns`, each in a pass of its own.
    pub fn turns(mut self, turns: impl IntoIterator<Item = Turn>) -> Self {
        self.turns.extend(turns);
        self
    }

    /// The row with these buffers.
    pub fn buffers(mut self, buffers: impl IntoIterator<Item = Buffer>) -> Self {
        self.buffers.extend(buffers);
        self
    }

    /// The row with these textures bound, each at its slot.
    pub fn textures(mut self, textures: impl IntoIterator<Item = (u32, Image)>) -> Self {
        self.textures.extend(textures);
        self
    }

    /// The row with these samplers bound, each at its slot.
    pub fn samplers(mut self, samplers: impl IntoIterator<Item = (u32, State)>) -> Self {
        self.samplers.extend(samplers);
        self
    }

    /// The row with its kernels' calls linked.
    pub fn linking(mut self, linked: Linked) -> Self {
        self.linked = Some(linked);
        self
    }

    /// The row with its kernels' calls linked, some of them of a second library; the first's depth
    /// holds.
    pub fn linking_both(mut self, [linked, also]: [Linked; 2]) -> Self {
        (self.linked, self.also_linked) = (Some(linked), Some(also));
        self
    }

    /// The row with the dynamic library `fixture`, whose kernel is its own name, loaded, and its
    /// pipeline's calls `call_stack` frames deep.
    pub fn loading(mut self, fixture: &'static str, call_stack: u32) -> Self {
        self.dynamic = Some((fixture, call_stack));
        self
    }

    /// The row with its kernels specialized.
    pub fn constants(mut self, constants: impl IntoIterator<Item = ConstantValue>) -> Self {
        self.constants = Some(constants.into_iter().collect());
        self
    }

    /// The row with a stage input, whose region is the grid.
    pub fn stage_input(mut self, input: StageInput) -> Self {
        self.stage_input = Some(input);
        self
    }

    /// The row with `bytes` bytes of `[[threadgroup(0)]]`.
    pub fn threadgroup_memory(mut self, bytes: u32) -> Self {
        self.threadgroup = bytes;
        self
    }

    /// The row with an imageblock of `size`.
    pub fn imageblock(mut self, size: [u32; 2]) -> Self {
        self.imageblock = Some(size);
        self
    }

    /// The row over `grid` threads, in threadgroups of `threads`.
    pub fn over(mut self, grid: [u32; 3], threads: [u32; 3]) -> Self {
        (self.grid, self.threads) = (grid, threads);
        self
    }

    /// The row that takes as long as `cost` common cases ([`Case::cost`]).
    pub fn costing(mut self, cost: u32) -> Self {
        self.cost = cost;
        self
    }

    /// The row as a case's input fingerprint covers it: its kernels and their constants, every
    /// buffer with its bytes and binds, the textures and samplers by name, and the grid.
    fn words(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut text = |of: &str, value: &dyn AsRef<[u8]>| {
            let value = value.as_ref();
            out.extend(of.as_bytes());
            out.extend((value.len() as u64).to_le_bytes());
            out.extend(value);
        };
        for entry in self.entries {
            text("entry", &format!("{}:{entry}", self.fixture));
        }
        if let Some(linked) = &self.also_linked {
            for function in linked.functions {
                text("also-linked", &format!("{}:{function}", linked.fixture));
            }
        }
        if let Some(linked) = &self.linked {
            for function in linked.functions {
                text("linked", &format!("{}:{function}", linked.fixture));
            }
            text("depth", &linked.depth.to_le_bytes());
        }
        if let Some((fixture, call_stack)) = self.dynamic {
            text("dynamic", &fixture);
            text("dynamic call stack", &call_stack.to_le_bytes());
        }
        for value in self.constants.iter().flatten() {
            text("constant", &value.words());
        }
        if self.constants.is_some() {
            text("specialized", &[]);
        }
        if let Some(input) = &self.stage_input {
            for of in &input.attributes {
                let raw = [of.index, of.format.as_raw(), of.offset, of.buffer_index];
                text("attribute", &u32s(raw));
            }
            for of in &input.layouts {
                let stride = of.stride.unwrap_or(u32::MAX);
                let step = of.step_function.as_raw();
                let raw = [of.buffer_index, stride, step, of.step_rate];
                text("layout", &u32s(raw));
            }
        }
        for buffer in &self.buffers {
            for (index, offset) in &buffer.at {
                text("bind", &format!("{index}+{offset}"));
            }
            match &buffer.holds {
                Holds::Bytes(bytes) => text("bytes", bytes),
                Holds::Argument(words) => {
                    for word in words {
                        match word {
                            Word::Texture(image) => text("texture", &format!("{image:?}")),
                            Word::Sampler(state) => text("sampler", &format!("{state:?}")),
                            Word::Address(of, offset) => {
                                text("address", &format!("{of}+{offset}"));
                            }
                            Word::Plain(word) => text("plain", &word.to_le_bytes()),
                        }
                    }
                }
            }
            for word in &buffer.undefined {
                text("undefined", &word.to_string());
            }
        }
        for (index, image) in &self.textures {
            text("texture", &format!("{index}:{image:?}"));
        }
        for (index, state) in &self.samplers {
            text("sampler", &format!("{index}:{state:?}"));
        }
        text("threadgroup", &self.threadgroup.to_le_bytes());
        if let Some(size) = self.imageblock {
            text("imageblock", &u32s(size));
        }
        text("grid", &u32s(self.grid.into_iter().chain(self.threads)));
        for turn in &self.turns {
            text("turn", &format!("{turn:?}"));
        }
        out
    }

    /// Every image the row binds or names, each once, in order.
    fn images(&self) -> Vec<Image> {
        let named = self.buffers.iter().flat_map(|buffer| match &buffer.holds {
            Holds::Bytes(_) => Vec::new(),
            Holds::Argument(words) => (words.iter())
                .filter_map(|word| match word {
                    Word::Texture(image) => Some(*image),
                    _ => None,
                })
                .collect(),
        });
        let bound = (self.textures.iter()).chain(self.turns.iter().flat_map(|turn| &turn.textures));
        let mut images: Vec<Image> = Vec::new();
        for image in bound.map(|(_, image)| *image).chain(named) {
            if !images.contains(&image) {
                images.push(image);
            }
        }
        images
    }
}

/// The fixture of a dynamic library: its kernel is the fixture's own name.
fn exporter(name: &'static str) -> Fixture {
    let entry = name.rsplit('/').next().unwrap_or(name);
    Fixture { name, entry }
}

/// The visible functions a row's kernels call.
#[derive(Clone, Copy, Debug)]
pub struct Linked {
    /// The fixture that defines them, whose kernel is its own name.
    pub fixture: &'static str,
    pub functions: &'static [&'static str],
    /// How deep the calls go.
    pub depth: u32,
}

/// One buffer of a row.
#[derive(Clone, Debug)]
pub struct Buffer {
    /// Where it is bound: each buffer index, and the offset it is bound at. A buffer bound nowhere
    /// is reached through its address alone.
    at: Vec<(u32, u64)>,
    holds: Holds,
    /// The element the bytes are compared as after the pass; `None` compares nothing.
    compared: Option<Element>,
    /// Whether a kernel writes it.
    written: bool,
    /// The 32-bit words a kernel leaves undefined, cleared before the bytes are recorded.
    undefined: Vec<usize>,
}

/// What a buffer starts from.
#[derive(Clone, Debug)]
enum Holds {
    Bytes(Vec<u8>),
    Argument(Vec<Word>),
}

/// Eight bytes of an argument buffer.
#[derive(Clone, Copy, Debug)]
pub enum Word {
    Texture(Image),
    Sampler(State),
    /// The address of byte `.1` of the row's buffer `.0`, one listed before this one.
    Address(usize, u64),
    Plain(u64),
}

impl Buffer {
    fn new(holds: Holds) -> Self {
        Self {
            at: Vec::new(),
            holds,
            compared: None,
            written: false,
            undefined: Vec::new(),
        }
    }

    /// A buffer of `bytes`, reached through its address until it is bound ([`Buffer::at`]).
    pub fn of(bytes: impl Into<Vec<u8>>) -> Self {
        Self::new(Holds::Bytes(bytes.into()))
    }

    /// An argument buffer of `words`, each naming only buffers listed before this one.
    pub fn argument(words: impl Into<Vec<Word>>) -> Self {
        Self::new(Holds::Argument(words.into()))
    }

    /// The buffer bound at `index`, from byte `offset`.
    pub fn at(mut self, index: u32, offset: u64) -> Self {
        self.at.push((index, offset));
        self
    }

    /// The buffer as one a kernel writes and the row does not compare.
    pub fn scratch(mut self) -> Self {
        self.written = true;
        self
    }

    /// The buffer as one a kernel writes and the row compares, as `element`s.
    pub fn compared(mut self, element: Element) -> Self {
        self.compared = Some(element);
        self.scratch()
    }

    /// The buffer with the 32-bit words `words` left out of the comparison: what a kernel stores
    /// there is undefined, or a vector's padding.
    pub fn except(mut self, words: impl IntoIterator<Item = usize>) -> Self {
        self.undefined.extend(words);
        self
    }
}

/// `words` as bytes.
pub fn u32s(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// `values` as bytes.
pub fn f32s(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

/// A buffer of `words` read at `index`.
pub fn given(index: u32, words: impl IntoIterator<Item = u32>) -> Buffer {
    Buffer::of(u32s(words)).at(index, 0)
}

/// A buffer of `words` zero 32-bit words at `index`, written and compared as `element`s.
pub fn answer(index: u32, words: usize, element: Element) -> Buffer {
    (Buffer::of(vec![0; 4 * words]).at(index, 0)).compared(element)
}

/// A texture of a row. One a kernel writes is made anew for the row; the others a case makes once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Image {
    /// 2 by 1 `RGBA16Float`: channel `c` of texel `x` of image `n` holds `1 + c + 4 x + 8 n`.
    Colour(u32),
    /// 4 by 4 `RGBA16Float`: channel `c` of texel `(x, y)` holds `1 + c + 4 x + 16 y`.
    Square,
    /// 2 by 1 `Depth32Float`: texel `x` holds `(1 + x) / 4`.
    Depth,
    /// 4 by 4 `R32Uint`: texel `k` of image `n` holds `(k + 11 + 64 n) · 0x165667b1`.
    Words(u32),
    /// 4 by 4 `RGBA32Float` of zeros, written, and compared after the pass.
    Written(u32),
    /// 4 by 4 `RGBA8Sint` and `RGBA8Uint` of zeros, written, and compared after the pass.
    WrittenSigned,
    WrittenUnsigned,
    /// 4 by 4 `R32Uint` of zeros, read, written and updated atomically.
    Counted,
    /// Two slices of 4 by 4 `R32Uint`, read, written and updated atomically: slice 0 holds the
    /// texel's place, slice 1 the largest word.
    Stacked,
    /// The same of `R32Sint`, slice 1 holding the smallest value.
    StackedSigned,
    /// A texture buffer of 32 `R32Uint` texels, read, written and updated atomically: texel `x`
    /// holds `100 + x`.
    Line,
    /// `R32Uint` of 8 by 8 and three levels, read and written.
    FlatLevels,
    /// Two slices of `R32Uint` of 8 by 8 and two levels, read and written.
    StackedLevels,
    /// `R32Uint` of 8 by 8 by 8 and four levels, read and written.
    DeepLevels,
    /// A texture of `cases::textures_by_lot`'s table, read.
    Lot(u32),
    /// A texture of `cases::textures_written_by_lot`'s table, read and written.
    Stored(u32),
    /// `R32Uint` of this type, its size alone asked: 16 by 8 by 4, a cube's faces 16 by 16, a
    /// texture buffer 32 texels, of two levels, and of 3 slices or 2 cubes; half as wide where
    /// `narrow`. Its usage is shader writes, and shader reads where `read`.
    Sized {
        of: TextureType,
        read: bool,
        narrow: bool,
    },
}

/// The `half` bits of integer `v` of 1 to 2047.
pub fn half_bits(v: u32) -> u16 {
    let exponent = v.ilog2();
    (((exponent + 15) << 10) | ((v - (1 << exponent)) << (10 - exponent))) as u16
}

impl Image {
    /// Whether a kernel writes it.
    fn written(self) -> bool {
        !matches!(
            self,
            Image::Colour(_) | Image::Square | Image::Depth | Image::Words(_) | Image::Lot(_)
        )
    }

    /// The image's texels, slice after slice, as [`Image::made`] loads them.
    fn texels(self) -> Vec<u8> {
        let square = |of: fn(u32, u32, u32) -> u32, width: u32, height: u32| -> Vec<u8> {
            (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .flat_map(|(x, y)| (0..4).map(move |c| half_bits(of(x, y, c))))
                .flat_map(u16::to_le_bytes)
                .collect()
        };
        match self {
            Image::Colour(n) => (0..8)
                .flat_map(|k| half_bits(1 + k + 8 * n).to_le_bytes())
                .collect(),
            Image::Square => square(|x, y, c| 1 + c + 4 * x + 16 * y, 4, 4),
            Image::Depth => f32s([0.25, 0.5]),
            Image::Words(n) => u32s((0..16).map(|k| (k + 11 + 64 * n).wrapping_mul(0x1656_67b1))),
            Image::Written(_) => vec![0; 4 * 4 * 16],
            Image::WrittenSigned | Image::WrittenUnsigned | Image::Counted => vec![0; 4 * 4 * 4],
            Image::Stacked => u32s((0..16).chain([u32::MAX; 16])),
            Image::StackedSigned => u32s((0..16).chain([1 << 31; 16])),
            Image::Line => u32s(100..132),
            Image::FlatLevels
            | Image::StackedLevels
            | Image::DeepLevels
            | Image::Lot(_)
            | Image::Stored(_) => Vec::new(),
            Image::Sized { .. } => vec![0; 128],
        }
    }

    /// What a compared image is compared as: its number, a channel, and a row's bytes.
    fn compared(self) -> Option<(u32, Element, u32)> {
        match self {
            Image::Written(n) => Some((n, Element::F32, 64)),
            Image::WrittenSigned => Some((0, Element::I8, 16)),
            Image::WrittenUnsigned => Some((1, Element::U8, 16)),
            _ => None,
        }
    }

    /// The image on `side`.
    fn made(self, side: &mut dyn Side, sites: &mut Sites, at: &str) -> Result<Handle, Abort> {
        let bytes = self.texels();
        let read = TextureUsage::SHADER_READ;
        let updated = read
            .union(TextureUsage::SHADER_WRITE)
            .union(TextureUsage::SHADER_ATOMIC);
        let whole =
            |size: [u32; 2], texel: u32| [Upload::level_0(size, size[0] * texel, size[1], &bytes)];
        let levels = |texture_type, size, levels, slices| TextureRequest {
            texture_type,
            size,
            levels,
            slices,
            usage: read.union(TextureUsage::SHADER_WRITE),
            ..TextureRequest::read_2d(PixelFormat::R32Uint.as_raw(), 1, 1)
        };
        let answered = match self {
            Image::Colour(_) => side.texture(
                &TextureRequest::read_2d(PixelFormat::RGBA16Float.as_raw(), 2, 1)
                    .loaded(&whole([2, 1], 8)),
            ),
            Image::Square => side.texture(
                &TextureRequest::read_2d(PixelFormat::RGBA16Float.as_raw(), 4, 4)
                    .loaded(&whole([4, 4], 8)),
            ),
            Image::Depth => side.texture(
                &TextureRequest::read_2d(PixelFormat::Depth32Float.as_raw(), 2, 1)
                    .loaded(&whole([2, 1], 4)),
            ),
            Image::Words(_) => side.texture(
                &TextureRequest::read_2d(PixelFormat::R32Uint.as_raw(), 4, 4)
                    .loaded(&whole([4, 4], 4)),
            ),
            Image::Written(_) => side.texture(
                &TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), 4, 4)
                    .used(TextureUsage::SHADER_WRITE)
                    .loaded(&whole([4, 4], 16)),
            ),
            Image::WrittenSigned | Image::WrittenUnsigned => {
                let format = match self {
                    Image::WrittenSigned => PixelFormat::RGBA8Sint,
                    _ => PixelFormat::RGBA8Uint,
                };
                side.texture(
                    &TextureRequest::read_2d(format.as_raw(), 4, 4)
                        .used(TextureUsage::SHADER_WRITE)
                        .loaded(&whole([4, 4], 4)),
                )
            }
            Image::Counted => side.texture(
                &TextureRequest::read_2d(PixelFormat::R32Uint.as_raw(), 4, 4)
                    .used(updated)
                    .loaded(&whole([4, 4], 4)),
            ),
            Image::Stacked | Image::StackedSigned => {
                let format = match self {
                    Image::Stacked => PixelFormat::R32Uint,
                    _ => PixelFormat::R32Sint,
                };
                let slice = |slice: u32| Upload {
                    slice,
                    ..Upload::level_0([4, 4], 16, 4, &bytes[64 * slice as usize..][..64])
                };
                side.texture(&TextureRequest {
                    texture_type: TextureType::Type2DArray,
                    slices: 2,
                    usage: updated,
                    uploads: &[slice(0), slice(1)],
                    ..TextureRequest::read_2d(format.as_raw(), 4, 4)
                })
            }
            Image::Line => {
                let buffer = made(sites, &format!("{at}/buffer"), side.buffer(&bytes))?;
                side.texture(
                    &TextureRequest::texel_buffer(
                        PixelFormat::R32Uint.as_raw(),
                        32,
                        buffer,
                        0,
                        128,
                    )
                    .used(updated),
                )
            }
            Image::FlatLevels => side.texture(&levels(TextureType::Type2D, [8, 8, 1], 3, 1)),
            Image::StackedLevels => {
                side.texture(&levels(TextureType::Type2DArray, [8, 8, 1], 2, 2))
            }
            Image::Lot(at) => textured(at, |request| side.texture(request)),
            Image::Stored(at) => stored(side, at),
            Image::DeepLevels => side.texture(&levels(TextureType::Type3D, [8, 8, 8], 4, 1)),
            Image::Sized { of, read, narrow } => {
                let used = match read {
                    true => TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE),
                    false => TextureUsage::SHADER_WRITE,
                };
                let wide = if narrow { 8 } else { 16 };
                let (size, mips, slices) = match of {
                    TextureType::Type1D => ([wide, 1, 1], 1, 1),
                    TextureType::Type1DArray => ([wide, 1, 1], 1, 3),
                    TextureType::Type2DArray => ([wide, 8, 1], 2, 3),
                    TextureType::Type3D => ([wide, 8, 4], 2, 1),
                    TextureType::Cube => ([wide, wide, 1], 2, 1),
                    TextureType::CubeArray => ([wide, wide, 1], 2, 2),
                    _ => ([wide, 8, 1], 2, 1),
                };
                match of {
                    TextureType::TextureBuffer => {
                        let buffer = made(sites, &format!("{at}/buffer"), side.buffer(&bytes))?;
                        let format = PixelFormat::R32Uint.as_raw();
                        side.texture(
                            &TextureRequest::texel_buffer(
                                format,
                                2 * wide,
                                buffer,
                                0,
                                u64::from(8 * wide),
                            )
                            .used(used),
                        )
                    }
                    _ => side.texture(&levels(of, size, mips, slices).used(used)),
                }
            }
        };
        made(sites, at, answered)
    }
}

/// A nearest sampler of a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Repeats along both axes.
    Repeat,
    /// Clamps to the edge along both axes.
    Clamp,
}

impl State {
    fn spec(self) -> SamplerSpec {
        let mode = match self {
            State::Repeat => SamplerAddressMode::Repeat,
            State::Clamp => SamplerAddressMode::ClampToEdge,
        };
        let mut spec = SamplerSpec::new().for_argument_buffer();
        (spec.s_address_mode, spec.t_address_mode) = (mode, mode);
        spec
    }
}

/// What a case's rows share: each library, pipeline, read-only image and sampler, made once.
#[derive(Default)]
struct Bench {
    libraries: Vec<(&'static str, Handle)>,
    pipelines: Vec<(String, Handle)>,
    images: Vec<(Image, Handle)>,
    states: Vec<(State, Handle)>,
}

/// The value `held` keeps under `key`.
fn kept<K: PartialEq>(held: &[(K, Handle)], key: &K) -> Option<Handle> {
    (held.iter())
        .find(|(of, _)| of == key)
        .map(|(_, handle)| *handle)
}

impl Bench {
    /// The library of the fixture `name`, which has the function `entry`.
    fn library(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        name: &'static str,
        entry: &'static str,
    ) -> Result<Handle, Abort> {
        if let Some(library) = kept(&self.libraries, &name) {
            return Ok(library);
        }
        let fixture = Fixture { name, entry };
        let library = fixture.library(side, sites, &format!("library/{name}"))?;
        self.libraries.push((name, library));
        Ok(library)
    }

    /// The pipeline of `entry` as `row` specializes it.
    fn pipeline(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        row: &Row,
        entry: &'static str,
    ) -> Result<Handle, Abort> {
        let of = (row.fixture, entry, &row.constants, &row.stage_input);
        let key = format!("{of:?}/{:?}", (row.linked, row.also_linked, row.dynamic));
        if let Some(pipeline) = kept(&self.pipelines, &key) {
            return Ok(pipeline);
        }
        let at = format!("{}/pipeline/{entry}", row.name);
        if let Some((dynamic, call_stack)) = row.dynamic {
            let loaded = |fixture: Fixture| {
                fixture.loaded().map_err(|why| Abort {
                    at: at.clone(),
                    failure: Failure::named("FixtureNotRead", why),
                })
            };
            let name = row.fixture;
            let (caller, exporter) = (loaded(Fixture { name, entry })?, loaded(exporter(dynamic))?);
            let answered =
                side.compute_pipeline_loading(&caller.source(), &exporter.source(), call_stack);
            let pipeline = made(sites, &at, answered)?;
            self.pipelines.push((key, pipeline));
            return Ok(pipeline);
        }
        let library = self.library(side, sites, row.fixture, row.entries[0])?;
        let answered = match (&row.linked, &row.stage_input, &row.constants) {
            (Some(linked), ..) => {
                let mut held = |linked: &Linked| {
                    let first = linked.functions[0];
                    let library = self.library(side, sites, linked.fixture, first)?;
                    Ok::<_, Abort>((library, linked.functions))
                };
                let (library_of, functions) = held(linked)?;
                let linking = Linking {
                    library: library_of,
                    functions,
                    and: row.also_linked.as_ref().map(held).transpose()?,
                    depth: linked.depth,
                    constants: row.constants.as_deref(),
                };
                side.compute_pipeline_linking(library, entry, &linking)
            }
            (None, Some(input), _) => side.compute_pipeline_with_stage_input(library, entry, input),
            (None, None, Some(values)) => {
                side.compute_pipeline_with_constants(library, entry, values)
            }
            (None, None, None) => side.compute_pipeline(library, entry),
        };
        let pipeline = made(sites, &at, answered)?;
        self.pipelines.push((key, pipeline));
        Ok(pipeline)
    }

    fn state(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        state: State,
    ) -> Result<Handle, Abort> {
        if let Some(held) = kept(&self.states, &state) {
            return Ok(held);
        }
        let made = made(
            sites,
            &format!("sampler/{state:?}"),
            side.sampler(&state.spec()),
        )?;
        self.states.push((state, made));
        Ok(made)
    }

    /// `row`'s images, those a kernel writes made for it alone.
    fn images(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        row: &Row,
    ) -> Result<Vec<(Image, Handle)>, Abort> {
        let mut images = Vec::new();
        for image in row.images() {
            let held = match kept(&self.images, &image) {
                Some(held) => held,
                None if image.written() => {
                    image.made(side, sites, &format!("{}/texture/{image:?}", row.name))?
                }
                None => {
                    let held = image.made(side, sites, &format!("texture/{image:?}"))?;
                    self.images.push((image, held));
                    held
                }
            };
            images.push((image, held));
        }
        Ok(images)
    }

    /// `row`'s buffers, in the row's order.
    fn buffers(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        row: &Row,
        images: &[(Image, Handle)],
    ) -> Result<Vec<Handle>, Abort> {
        let mut buffers: Vec<Handle> = Vec::new();
        for (n, buffer) in row.buffers.iter().enumerate() {
            let at = format!("{}/buffer/{n}", row.name);
            let answered = match &buffer.holds {
                Holds::Bytes(bytes) => side.buffer(bytes),
                Holds::Argument(words) => {
                    let mut slots = Vec::new();
                    for word in words {
                        slots.push(match word {
                            Word::Texture(image) => ArgumentSlot::Texture(
                                kept(images, image).expect("a row's images hold each it names"),
                            ),
                            Word::Sampler(state) => {
                                ArgumentSlot::Sampler(self.state(side, sites, *state)?)
                            }
                            Word::Address(of, offset) => ArgumentSlot::Address {
                                buffer: buffers[*of],
                                offset: *offset,
                            },
                            Word::Plain(word) => ArgumentSlot::Plain(*word),
                        });
                    }
                    side.argument_buffer(&slots)
                }
            };
            buffers.push(made(sites, &at, answered)?);
        }
        Ok(buffers)
    }

    /// The pipeline of a turn's function.
    fn turning(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        row: &Row,
        turn: &Turn,
    ) -> Result<Handle, Abort> {
        let own = StageFunction::named(turn.entry);
        let mut spec = match turn.stage {
            Stage::Kernel => return self.pipeline(side, sites, row, turn.entry),
            Stage::Vertex => RenderPipelineSpec::of(own, None, &[]),
            Stage::Fragment => RenderPipelineSpec::of(StageFunction::named(COVERS), Some(own), &[]),
        };
        spec.rasterization = turn.stage == Stage::Fragment;
        let library = self.library(side, sites, row.fixture, turn.entry)?;
        made(
            sites,
            &format!("{}/pipeline/{}", row.name, turn.entry),
            side.render_pipeline(library, &spec),
        )
    }

    /// Run the turns of `row` in one command buffer, and its status.
    fn turns(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        row: &Row,
        images: &[(Image, Handle)],
        buffers: &[Handle],
    ) -> Result<Value, Abort> {
        let held = |image: &Image| kept(images, image).expect("a row's images hold each it binds");
        let mut work = Vec::new();
        for turn in &row.turns {
            let pipeline = self.turning(side, sites, row, turn)?;
            let mut bound = Vec::new();
            let mut led = false;
            for (buffer, handle) in row.buffers.iter().zip(buffers) {
                for (index, offset) in &buffer.at {
                    if turn.buffers.contains(index) {
                        bound.push(Bound::Buffer(*handle, *offset, *index));
                        led |= matches!(buffer.holds, Holds::Argument(_));
                    }
                }
            }
            for (index, image) in &turn.textures {
                bound.push(Bound::Texture(held(image), *index));
            }
            for (index, state) in &turn.samplers {
                bound.push(Bound::Sampler(self.state(side, sites, *state)?, *index));
            }
            // What an argument buffer leads to, which nothing else names to the pass.
            let words = (row.buffers.iter()).flat_map(|buffer| match &buffer.holds {
                Holds::Bytes(_) => &[][..],
                Holds::Argument(words) => words.as_slice(),
            });
            let mut told: Vec<PassResource> = Vec::new();
            for word in words.filter(|_| led) {
                let (resource, written) = match word {
                    Word::Texture(image) => (PassResource::Texture(held(image)), image.written()),
                    Word::Address(of, _) => {
                        (PassResource::Buffer(buffers[*of]), row.buffers[*of].written)
                    }
                    _ => continue,
                };
                if !told.contains(&resource) {
                    told.push(resource);
                    bound.push(Bound::Used(resource, written));
                }
            }
            let threads = row.grid[0];
            let (primitive, count, size) = match turn.stage {
                Stage::Kernel => {
                    let mut steps = vec![ComputeStep::Pipeline(pipeline)];
                    steps.extend(bound.into_iter().map(Bound::of_kernel));
                    steps.push(ComputeStep::DispatchThreads {
                        grid: row.grid,
                        threads: row.threads,
                    });
                    work.push(RenderWork::Compute {
                        dispatching: Dispatching::Serial,
                        steps,
                    });
                    continue;
                }
                Stage::Vertex => (PrimitiveType::Point, threads, [1, 1]),
                Stage::Fragment => (PrimitiveType::TriangleStrip, 4, [ACROSS, threads / ACROSS]),
            };
            let vertex = turn.stage == Stage::Vertex;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            steps.extend(bound.into_iter().map(|one| one.of_draw(vertex)));
            steps.push(RenderStep::Draw {
                primitive,
                first: 0,
                count,
                instances: 1,
            });
            work.push(RenderWork::Pass(RenderPass::sized(size).drawing(steps)));
        }
        let outcome = made(sites, &format!("{}/passes", row.name), side.render(&work))?;
        if let Some((at, failure)) = (outcome.refused.iter().enumerate())
            .find_map(|(at, refused)| Some((at, refused.as_ref()?)))
        {
            return Err(Abort {
                at: format!("{}/pass/{at}/{}", row.name, row.turns[at].entry),
                failure: failure.clone(),
            });
        }
        match outcome.error {
            Some(error) => Err(Abort {
                at: format!("{}/passes", row.name),
                failure: Failure::named("CommandBufferError", format!("{error:?}")),
            }),
            None => Ok(outcome.status),
        }
    }

    /// Run `row`, and emit what it left.
    fn run(&mut self, side: &mut dyn Side, sites: &mut Sites, row: &Row) -> Result<(), Abort> {
        if !row.turns.is_empty() {
            let images = self.images(side, sites, row)?;
            let buffers = self.buffers(side, sites, row, &images)?;
            let status = self.turns(side, sites, row, &images, &buffers)?;
            return left(side, sites, row, status, &images, &buffers);
        }
        let mut pipelines = Vec::new();
        for entry in row.entries {
            pipelines.push(self.pipeline(side, sites, row, entry)?);
        }
        let images = self.images(side, sites, row)?;
        let buffers = self.buffers(side, sites, row, &images)?;
        let mut steps = vec![ComputeStep::Pipeline(pipelines[0])];
        for (buffer, held) in row.buffers.iter().zip(&buffers) {
            for (index, offset) in &buffer.at {
                steps.push(ComputeStep::Buffer {
                    buffer: *held,
                    offset: *offset,
                    index: *index,
                });
            }
        }
        for (index, image) in &row.textures {
            steps.push(ComputeStep::Texture {
                texture: kept(&images, image).expect("a row's images hold each it binds"),
                index: *index,
            });
        }
        for (index, state) in &row.samplers {
            steps.push(ComputeStep::Sampler {
                sampler: self.state(side, sites, *state)?,
                index: *index,
            });
        }
        if row.threadgroup != 0 {
            steps.push(ComputeStep::ThreadgroupMemory {
                length: row.threadgroup,
                index: 0,
            });
        }
        if let Some([width, height]) = row.imageblock {
            steps.push(ComputeStep::ImageblockSize { width, height });
        }
        // Every resource an argument buffer names, or whose address one holds.
        let named = |written| match written {
            true => USAGE_READ | USAGE_WRITE,
            false => USAGE_READ,
        };
        for (n, held) in buffers.iter().enumerate() {
            let addressed = row.buffers.iter().any(|buffer| match &buffer.holds {
                Holds::Bytes(_) => false,
                Holds::Argument(words) => {
                    (words.iter()).any(|word| matches!(word, Word::Address(of, _) if *of == n))
                }
            });
            if addressed {
                steps.push(ComputeStep::UseResource {
                    resource: PassResource::Buffer(*held),
                    usage: named(row.buffers[n].written),
                });
            }
        }
        // An image a kernel is bound, and another reads through an argument buffer, is both.
        let through = |image: &Image| {
            row.buffers.iter().any(|buffer| match &buffer.holds {
                Holds::Bytes(_) => false,
                Holds::Argument(words) => {
                    (words.iter()).any(|word| matches!(word, Word::Texture(of) if of == image))
                }
            })
        };
        for (image, held) in &images {
            if through(image) || !row.textures.iter().any(|(_, bound)| bound == image) {
                steps.push(ComputeStep::UseResource {
                    resource: PassResource::Texture(*held),
                    usage: match image {
                        _ if image.compared().is_some() => USAGE_WRITE,
                        _ => named(image.written()),
                    },
                });
            }
        }
        if row.stage_input.is_some() {
            steps.push(ComputeStep::StageInRegion {
                origin: [0; 3],
                size: row.grid,
            });
        }
        for (n, pipeline) in pipelines.iter().enumerate() {
            if n != 0 {
                steps.push(ComputeStep::Pipeline(*pipeline));
            }
            steps.push(ComputeStep::DispatchThreads {
                grid: row.grid,
                threads: row.threads,
            });
        }
        let outcome = made(
            sites,
            &format!("{}/pass", row.name),
            side.compute_pass(&ComputePass {
                dispatching: Dispatching::Serial,
                steps: &steps,
            }),
        )?;
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(Abort {
                at: format!("{}/step/{at}/{}", row.name, steps[at].call()),
                failure: failure.clone(),
            });
        }
        // No row has an error to record, so one ends the case: no later row runs after it.
        if let Some(error) = outcome.error {
            return Err(Abort {
                at: format!("{}/pass", row.name),
                failure: Failure::named("CommandBufferError", format!("{error:?}")),
            });
        }
        left(side, sites, row, outcome.status, &images, &buffers)
    }
}

/// Emit what `row` left: its command buffer's status, and the buffers and images it compares.
fn left(
    side: &mut dyn Side,
    sites: &mut Sites,
    row: &Row,
    status: Value,
    images: &[(Image, Handle)],
    buffers: &[Handle],
) -> Result<(), Abort> {
    let mut node = Node::branch(row.name.clone(), Vec::new())
        .with(Node::leaf("status", Observed::value(status)));
    for (n, (buffer, held)) in row.buffers.iter().zip(buffers).enumerate() {
        let (Some(element), Holds::Bytes(bytes)) = (buffer.compared, &buffer.holds) else {
            continue;
        };
        let mut left = made(
            sites,
            &format!("{}/read-back/{n}", row.name),
            side.read_buffer(*held, 0, bytes.len()),
        )?;
        for word in &buffer.undefined {
            left[4 * word..][..4].fill(0);
        }
        let layout = ByteLayout::buffer(0, left.len() as u64, element);
        node = node.with(Node::leaf(
            format!("buffer/{n}"),
            Observed::bytes(left, layout),
        ));
    }
    for (image, held) in images {
        if let Some((n, element, pitch)) = image.compared() {
            let left = made(
                sites,
                &format!("{}/read-back/written-{n}", row.name),
                side.read_texture(*held, [4, 4], pitch),
            )?;
            let layout = ByteLayout::rows(4, element, 16, pitch, Gaps::Compared);
            node = node.with(Node::leaf(
                format!("written/{n}"),
                Observed::bytes(left, layout),
            ));
        }
    }
    sites.push(node);
    Ok(())
}

impl Case for ShaderPrograms {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut seen: Vec<(&str, &str)> = Vec::new();
        let mut shaders = Vec::new();
        for row in (self.rows)() {
            let linked = row.linked.iter().chain(&row.also_linked);
            let linked = linked.flat_map(|of| of.functions.iter().map(|name| (of.fixture, *name)));
            let covers = (row.turns.iter()).any(|turn| turn.stage == Stage::Fragment);
            let covers = covers.then_some((row.fixture, COVERS));
            let own = (row.entries.iter().map(|entry| (row.fixture, *entry))).chain(covers);
            let dynamic = (row.dynamic.iter()).map(|(name, _)| (*name, exporter(name).entry));
            for (name, entry) in own.chain(linked).chain(dynamic) {
                if !seen.contains(&(name, entry)) {
                    seen.push((name, entry));
                    shaders.extend(Fixture { name, entry }.shaders(&[entry])?);
                }
            }
        }
        Ok(shaders)
    }

    fn allowances(&self) -> Vec<Allowance> {
        (self.allowances)()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let rows = (self.rows)();
        let mut inputs = Vec::new();
        let mut images: Vec<Image> = Vec::new();
        for row in &rows {
            inputs.push(Input::bytes(format!("row:{}", row.name), &row.words()));
            for image in row.images() {
                if !images.contains(&image) {
                    images.push(image);
                    inputs.push(Input::bytes(format!("texture:{image:?}"), &image.texels()));
                }
            }
        }
        for state in [State::Repeat, State::Clamp] {
            inputs.push(Input::bytes(
                format!("sampler:{state:?}"),
                &state.spec().words(),
            ));
        }
        Ok(inputs)
    }

    fn cost(&self) -> u32 {
        (self.rows)().iter().map(|row| row.cost).sum::<u32>().max(1)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let mut bench = Bench::default();
        for row in (self.rows)() {
            bench.run(side, sites, &row)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::call_frames::{Library, LinkedName, Pipeline, PAST};

    /// Each row whose kernels call functions of other libraries states a stack that holds the calls;
    /// one that loads a dynamic library states its own. [`PAST`] lists the others.
    #[test]
    fn every_stack_holds_its_calls() {
        let library = |fixture: Fixture| {
            let bitcode = fixture.bitcode().expect("a fixture that assembles");
            Library::of(&bitcode).unwrap_or_else(|why| panic!("{}: {why}", fixture.name))
        };
        use crate::cases::{seldom_forms, shader_calls, shader_linked};
        let (calls, linked) = (shader_calls::all(), shader_linked::all());
        let rows = calls.iter().chain(&linked).map(|case| case.rows);
        let mut counted = 0;
        for rows in rows.chain(seldom_forms::PROGRAMS.map(|(_, rows)| rows)) {
            for row in rows() {
                let lists = || row.linked.iter().chain(&row.also_linked);
                if lists().next().is_none() && row.dynamic.is_none() {
                    continue;
                }
                let of: Vec<Library> = (lists().map(|linked| Fixture::new(linked.fixture)))
                    .chain(row.dynamic.map(|(name, _)| exporter(name)))
                    .map(library)
                    .collect();
                let mut linked: Vec<LinkedName<'_>> = (lists().zip(&of))
                    .flat_map(|(linked, of)| {
                        let names = linked.functions.iter();
                        names.map(move |name| LinkedName::of(Some(of), name))
                    })
                    .collect();
                if row.dynamic.is_some() {
                    linked.extend(of.last().into_iter().flat_map(Library::exports));
                }
                let caller = library(Fixture::new(row.fixture));
                let linked_depth = row.linked.map(|linked| linked.depth);
                let stated = linked_depth.or(row.dynamic.map(|(_, depth)| depth));
                let stated = stated.expect("a row that links or loads");
                let mut linked = Some(linked);
                for &entry in row.entries {
                    let pipeline = Pipeline {
                        library: &caller,
                        entry,
                        linked: linked.take().expect("a row that links has one kernel"),
                        levels: None,
                    };
                    let frames = pipeline.frames().unwrap_or_else(|why| panic!("{why}"));
                    let frames = frames.expect("a kernel that calls what its row links");
                    let past = frames > stated;
                    assert_eq!(past, PAST.contains(&entry), "{entry}: {frames} of {stated}");
                    counted += 1;
                }
            }
        }
        assert!(counted > 0, "no row links a function");
    }
}
